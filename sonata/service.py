"""Serve portable text models using the authenticated Sonata loopback API."""

import argparse
import contextlib
import math
import os
import re
import secrets
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from .sampling import Sampler, sample

try:
    from .nano.worker import Scheduler, Vocabulary, listen
except ModuleNotFoundError:
    from systems.nano.worker import Scheduler, Vocabulary, listen


def key_file(path):
    """Create the local key once. The HTTP server validates existing credentials and permissions."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return path
        with os.fdopen(fd, "w", encoding="ascii") as out:
            out.write(secrets.token_urlsafe(40) + "\n")
    return path


def native_tokenizer(root):
    return next(
        (
            root / name
            for name in (
                "tekken.json",
                "tokenizer.model.v7m1",
                "tokenizer.model.v3",
                "tokenizer.model",
            )
            if (root / name).is_file()
        ),
        None,
    )


class TextVocab(Vocabulary):
    def __init__(self, source):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.encoder = MistralTokenizer.from_file(str(source))
        self.raw = self.encoder.instruct_tokenizer.tokenizer
        self.size, self.eos = self.raw.n_words, self.raw.eos_id
        self.enter = self.leave = -1
        with contextlib.suppress(KeyError, ValueError, AssertionError):
            self.enter, self.leave = (
                self.raw.get_special_token(t) for t in ("[THINK]", "[/THINK]")
            )

    def chat(self, messages, effort):
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        try:
            req = ChatCompletionRequest.model_validate({"messages": messages})
            return list(self.encoder.encode_chat_completion(req).tokens)
        except Exception as exc:
            raise ValueError("invalid text chat") from exc

    def bytes(self, token):
        if token in (self.eos, self.enter, self.leave):
            return b""
        if hasattr(self.raw, "id_to_byte_piece"):
            return self.raw.id_to_byte_piece(token)
        return sentencepiece_bytes(self.raw.id_to_piece(token))


def sentencepiece_bytes(piece):
    if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", piece):
        return bytes.fromhex(piece[3:5])
    return piece.replace("▁", " ").encode("utf8")


class CodeVocab(Vocabulary):
    """Mamba-Codestral uses the HF tokenizer's BOS and SentencePiece byte fallback."""

    def __init__(self, root):
        from tokenizers import Tokenizer

        self.raw = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.size = self.raw.get_vocab_size()
        self.eos = self.raw.token_to_id("</s>")
        if self.eos is None or self.raw.token_to_id("<s>") is None:
            raise ValueError("expected a Mamba-Codestral tokenizer with BOS and EOS")
        self.enter = self.leave = -1

    def chat(self, messages, effort):
        raise ValueError("Mamba-Codestral is a completion model. Use /v1/completions.")

    def encode(self, text, bos=True):
        if not isinstance(text, str):
            raise TypeError("expected text")
        return self.raw.encode(text, add_special_tokens=bos).ids

    def bytes(self, token):
        if token == self.eos:
            return b""
        return sentencepiece_bytes(self.raw.id_to_token(token))


class Admission(Scheduler):
    """Assign a request to a free slot. Each device owner wakes only for its own rows."""

    def __init__(self, *args, replicas, **kwargs):
        super().__init__(*args, **kwargs)
        self.replicas = replicas

    def assign(self, job):
        with self.cond:
            if job.index == -1:
                load = [
                    sum(j is not None for j in self.jobs[i :: self.replicas])
                    for i in range(self.replicas)
                ]
                free = [i for i, j in enumerate(self.jobs) if j is None]
                if not free:
                    return False
                job.index = min(free, key=lambda i: (load[i % self.replicas], i))
            result = super().assign(job)
            self.cond.notify_all()
            return result

    def next_jobs(self, lane):
        def rows():
            return self.jobs[lane :: self.replicas]

        with self.cond:
            self.cond.wait_for(lambda: not self.online or any(rows()))
            if (
                self.online
                and self.join_s
                and None in rows()
                and all(not j or j.prev is None and not j.prompt_cursor for j in rows())
            ):
                self.cond.wait_for(lambda: not self.online or None not in rows(), self.join_s)
            return [j for j in rows() if j] if self.online else []


def deliver(app, jobs, scores, sampler=sample):
    for j, t in zip(jobs, sampler(scores, jobs), strict=True):
        if j.canceled.is_set() or j.accept(t, time.perf_counter()):
            app.finish(j)


def warm(runner):
    """Run captured paths and both sampler branches before announcing readiness."""
    import torch

    inputs = [1] * min(32, runner.capacity - 1)
    runner.prefill(0, inputs, reset=True)
    runner.step([(0, 1)])
    if not runner.model.head.is_cuda:
        return
    for width in runner.prompts:
        runner.start_all([[1] * width for _ in range(runner.count)])
    # Uniform logits force the exact fallback when top-p extends beyond the shortlist.
    # Only dummy jobs and dummy tokens are used. No prompt or user RNG is reused.
    device = runner.model.head.device
    scores = torch.zeros(runner.count, runner.model.config.vocab, device=device)
    jobs = [
        SimpleNamespace(seed=i, temperature=0.6, top_p=0.95, generator=None)
        for i in range(runner.count)
    ]
    sample(scores, jobs)
    scores[:, 0] = 50.0
    sample(scores, jobs)
    torch.cuda.synchronize(device)


def own(app, lane, runner, chunk, stop, ready, sampler=sample):
    import torch

    try:
        with torch.inference_mode():
            if not runner.model.config.recurrent:
                # Server warm-up uses a synthetic repeated ID, never train the placement on it.
                for tier in runner.model.hot:
                    tier.enabled = False
                try:
                    warm(runner)
                finally:
                    for tier in runner.model.hot:
                        tier.enabled = True
            ready.set()
            while True:
                jobs = app.next_jobs(lane)
                if not jobs:
                    return
                live = []
                fresh = []
                for job in jobs:
                    if job.canceled.is_set():
                        app.finish(job)
                    elif job.prev is not None:
                        live.append(job)
                    else:
                        fresh.append(job)
                if (
                    runner.prompts
                    and len(fresh) == runner.count
                    and all(
                        not j.prompt_cursor and len(j.prompt) <= min(chunk, max(runner.prompts))
                        for j in fresh
                    )
                ):
                    scores = runner.start_all([j.prompt for j in fresh])
                    for j in fresh:
                        j.prompt_cursor = len(j.prompt)
                    deliver(app, fresh, scores, sampler)
                    continue
                if live:
                    items = [(j.index // app.replicas, j.prev) for j in live]
                    deliver(app, live, runner.step(items), sampler)
                for j in fresh:
                    begin = j.prompt_cursor
                    end = min(len(j.prompt), begin + chunk)
                    scores = runner.prefill(
                        j.index // app.replicas, j.prompt[begin:end], reset=begin == 0
                    )
                    j.prompt_cursor = end
                    if end == len(j.prompt):
                        deliver(app, [j], scores, sampler)
    finally:
        ready.set()
        stop.set()


def run(args):
    import torch

    from .mistral import TextConfig, classify, read_config
    from .slots import PipelineSlots, Slots
    from .text import TextModel
    from .text_plan import choose

    root = args.checkpoint
    src = native_tokenizer(root)
    cfg = read_config(root)
    info = classify(cfg)
    if info["route"] != "text":
        raise ValueError(info.get("reason", "serve-text requires a text decoder"))
    c = TextConfig(cfg).with_latent_kv(args.latent_kv).with_mla_scale(args.mla_scale)
    if c.recurrent:
        vocab = CodeVocab(root)
    elif src:
        vocab = TextVocab(src)
    else:
        raise ValueError("serve-text requires the official tekken.json or tokenizer.model file")
    if vocab.size != c.vocab:
        raise ValueError("tokenizer vocabulary size does not match text weights")
    if (
        args.join_ms < 0
        or (args.layers and args.devices == "auto")
        or not 1 <= args.slots <= 128
        or not 2 <= args.capacity <= c.context
        or args.chunk < 1
        or not args.model.strip()
        or args.threads < 1
    ):
        raise ValueError("invalid server settings. Layer counts require explicit devices")
    if args.expanded_w4_mib and not (args.fast_prefill and args.w4):
        raise ValueError("--expanded-w4-mib requires --fast-prefill and --w4")
    if not 1 <= args.pipeline_groups <= args.slots or (
        args.pipeline_groups > 1 and (args.eager or args.replicas or args.prompt_buckets)
    ):
        raise ValueError(
            "pipeline groups require parallel slots, CUDA graphs and one sharded model"
        )
    torch.set_num_threads(args.threads)
    devices = args.devices.split(",") if args.replicas else [args.devices]
    if args.replicas and (
        "auto" in devices
        or args.layers
        or len(set(devices)) != len(devices)
        or len(devices) > args.slots
    ):
        raise ValueError(
            "replicas need distinct explicit devices, no cuts and at least one slot each"
        )
    key = key_file(args.key_file)
    count = len(devices)
    runners = []
    samplers = []
    for i, d in enumerate(devices):
        width = len(range(i, args.slots, count))
        dtype, parts = choose(
            c,
            d,
            args.dtype,
            args.layers,
            width if c.recurrent else (args.capacity + 1) * width,
            args.w4,
            args.expert_cache_mib,
            args.cpu_experts,
            sequences=width,
            expanded_w4_mib=args.expanded_w4_mib,
            hot_experts=args.hot_experts,
            refine_head=args.refine_head,
        )
        model = TextModel.load(
            root,
            devices=[s.device for s in parts],
            counts=[s.end - s.begin for s in parts],
            dtype=dtype,
            w4=args.w4,
            expert_cache_mib=args.expert_cache_mib,
            cpu_experts=args.cpu_experts,
            hot_experts=args.hot_experts,
            refine_head=args.refine_head,
            routed_w4=args.routed_w4,
            latent_kv=args.latent_kv,
            mla_scale=args.mla_scale,
            fast_prefill=args.fast_prefill,
        )
        if args.expanded_w4_mib:
            from .w4 import retain_expansions

            allocated = retain_expansions(model, args.expanded_w4_mib)
            print("expanded W4 bytes", allocated, flush=True)
        runner = (
            PipelineSlots(model, width, args.capacity, args.pipeline_groups, split_kv=args.split_kv)
            if args.pipeline_groups > 1
            else Slots(
                model,
                width,
                args.capacity,
                capture=not args.eager,
                prompt_buckets=args.prompt_buckets,
                split_kv=args.split_kv,
            )
        )
        runners.append(runner)
        # Finish graph capture sequentially before starting any concurrent service workers.
        samplers.append(
            Sampler(model.head.device, model.dtype, c.vocab, width)
            if args.capture_sampling
            else sample
        )
        print(
            "placement",
            i,
            [(p.device, p.begin, p.end) for p in parts],
            width,
            str(dtype),
            flush=True,
        )
    app = Admission(
        args.slots, args.capacity, vocab, args.model, join_ms=args.join_ms, replicas=count
    )
    stop = threading.Event()

    def terminate(*_):
        stop.set()

    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, terminate)
    with ThreadPoolExecutor(max_workers=count) as pool, listen(app, args.port, key):
        ready = [threading.Event() for _ in runners]
        jobs = [
            pool.submit(own, app, i, runner, args.chunk, stop, ready[i], samplers[i])
            for i, runner in enumerate(runners)
        ]
        for signal_ready in ready:
            signal_ready.wait()
        for future in jobs:
            if future.done():
                future.result()
        print(
            "ready",
            args.model,
            args.slots,
            args.capacity,
            f"http://127.0.0.1:{args.port}/v1",
            flush=True,
        )
        stop.wait()
    for runner in runners:
        runner.model.close()
    for job in jobs:
        job.result()


def main(argv=None):
    p = argparse.ArgumentParser(prog="sonata serve-text", description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--model", default="sonata")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--key-file", type=Path, default=Path.home() / ".sonata" / "access.key")
    p.add_argument("--slots", type=int, default=4)
    p.add_argument(
        "--pipeline-groups",
        type=int,
        default=1,
        help="pipeline independent decode groups through layer-sharded CUDA graphs",
    )
    p.add_argument("--capacity", type=int, default=2048)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--join-ms", type=float, default=3)
    p.add_argument(
        "--capture-sampling",
        action="store_true",
        help="capture the CUDA shortlist for one active request and full batches",
    )
    p.add_argument(
        "--mla-scale",
        choices=["base", "yarn"],
        help="Mistral 4 attention scaling. Base (default) for Transformers 5.7, yarn for 5.27.1.",
    )
    p.add_argument("--devices", default="auto")
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--replicas", action="store_true", help="one model copy per explicit device")
    p.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
    p.add_argument(
        "--hot-experts",
        type=int,
        default=0,
        metavar="N",
        help="with CPU experts, keep up to N frequent experts per CUDA layer after first use",
    )
    p.add_argument(
        "--expert-cache-mib",
        type=int,
        help="limit routed experts per stage and load selected weights on demand",
    )
    p.add_argument(
        "--latent-kv",
        action="store_true",
        help="keep compact Mistral 4 key/value states between steps",
    )
    p.add_argument(
        "--cpu-experts",
        choices=["float32", "bfloat16", "packed", "bf16-fma"],
        help="compute experts in RAM. packed (FP4) and bf16-fma (Mixtral) require Linux and g++",
    )
    p.add_argument("--w4", type=int, choices=(32, 64, 128, 256), default=0)
    p.add_argument(
        "--expanded-w4-mib",
        type=int,
        default=0,
        help="reserve up to this much per GPU for expanded W4 prompt matrices in serve-text (requires --fast-prefill)",
    )
    p.add_argument(
        "--refine-head",
        type=int,
        default=0,
        metavar="K",
        help="experimental approximate output with --w4. Rescore K candidates in BF16 and retain the BF16 head (0 disables)",
    )
    p.add_argument(
        "--routed-w4",
        action="store_true",
        help="device-side W4 expert dispatch for up to 16 decode rows (Triton)",
    )
    p.add_argument(
        "--fast-prefill", action="store_true", help="optional CUDA W4 prompt kernels (Triton)"
    )
    p.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument(
        "--split-kv",
        action="store_true",
        help="parallel Triton decode on CUDA BF16 with 128-wide grouped heads",
    )
    p.add_argument("--eager", action="store_true", help="disable dense CUDA graphs")
    p.add_argument(
        "--prompt-buckets",
        type=int,
        nargs="+",
        default=(),
        help="precompile dense single-stage prefill for batches of fresh requests",
    )
    opts = p.parse_args(argv)
    if not math.isfinite(opts.join_ms) or not 1024 <= opts.port <= 65535:
        p.error("invalid join timeout or port")
    try:
        run(opts)
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Missing {exc.name}. Install the chat extra for serve-text.") from exc
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise SystemExit(f"sonata serve-text: {exc}") from exc
