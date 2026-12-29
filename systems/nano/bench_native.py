"""Run fixed-work decode on a batch of different chat prompts, without an HTTP server.

Generate all steps even after EOS. This is an engine benchmark, not a score
of answer quality. Save timing, lengths and a digest of deterministic generated ids for comparison.
Routing counts are optional.
"""

import argparse
import hashlib
import itertools
import json
import os
import statistics
import time
from pathlib import Path

import torch
from engine import Model, Profile, memory, plan_profile
from source import require


def groups(s):
    return [int(i) for i in s.split(",")]


def encode(snapshot, path, kind, batch):
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(str(snapshot / "tekken.json"))
    prompts = json.loads(path.read_text(encoding="utf-8"))[kind][:batch]
    require(len(prompts) == batch, "insufficient prompts")
    return [
        tok.encode_chat_completion(
            ChatCompletionRequest(messages=[UserMessage(content=text)], reasoning_effort="low")
        ).tokens
        for text in prompts
    ]


def emit(*args):
    print(*args, flush=True)


def timed(ctx, prompts, count, width, graphs, details=False):
    ctx.reset()
    n = len(prompts)
    first = []
    lengths = [len(a) for a in prompts]
    for gpu in ctx.model.devices:
        torch.cuda.synchronize(gpu)
    started = time.perf_counter()
    for i, ids in enumerate(prompts):
        out = ctx.prefill(torch.tensor([ids], dtype=torch.long), start=i)
        if details:
            if not torch.isfinite(out).all():
                raise ValueError("invalid logits")
            emit("logits", i, round(out.float().std().item(), 4), round(out.max().item(), 4))
        first.append(out.argmax(-1).cpu())
    x = torch.stack(first)
    generated = [x]
    ready = time.perf_counter()
    stamps = [ready]
    for step in range(1, count):
        out = ctx.run(x, capture=graphs, width=width)
        x = out.argmax(-1, keepdim=True).cpu()
        stamps.append(time.perf_counter())
        generated.append(x)
    if not torch.isfinite(out).all():
        raise ValueError("invalid final logits")
    for part in ctx.parts:
        require(part.pos.tolist() == [a + count - 1 for a in lengths], "wrong GPU positions")
    duration = stamps[-1] - ready
    gaps = [1000 * (b - a) for a, b in itertools.pairwise(stamps)]
    record = {
        "prompts": lengths,
        "generated_sha256": hashlib.sha256(
            torch.stack(generated).numpy().astype("<i8", copy=False).tobytes()
        ).hexdigest(),
        "generated": [count] * n,
        "batch": n,
        "context_bucket": width,
        "prefill_all_s": ready - started,
        "decode_s": duration,
        "each_decode_tps": (count - 1) / duration,
        "batch_decode_tps": n * (count - 1) / duration,
        "batch_e2e_tps": n * count / (stamps[-1] - started),
        "gap_median_ms": statistics.median(gaps),
        "gap_p95_ms": sorted(gaps)[int(0.95 * (len(gaps) - 1))],
        "peak_gap_ms": max(gaps),
        "gaps_ms": gaps,
    }
    return record


def run_group(model, prompts, o, profile=None):
    b = len(prompts)
    hot = o.hot
    width = max(max(len(a) for a in prompts) + o.steps, 128)
    width = min(o.capacity, 1 << (width - 1).bit_length())
    require(max(map(len, prompts)) + o.steps - 1 <= o.capacity, "prompt too long")
    data = []
    before = [s.team.stats() if s.team else {} for s in model.stages]
    if profile is not None:
        model.record(profile)
    try:
        with model.context(b, o.capacity, hot) as ctx:
            warm = timed(ctx, prompts, 5, width, not o.eager, True)
            emit(
                "warm",
                b,
                round(warm["prefill_all_s"], 4),
                round(warm["decode_s"], 4),
                memory(model.devices),
            )
            for r in range(o.trials):
                item = timed(ctx, prompts, o.steps, width, not o.eager)
                data.append(item)
                emit(
                    "trial",
                    b,
                    r,
                    *(
                        round(item[k], 4)
                        for k in (
                            "each_decode_tps",
                            "batch_decode_tps",
                            "prefill_all_s",
                            "batch_e2e_tps",
                            "gap_p95_ms",
                        )
                    ),
                )
            snapshot = memory(model.devices)
    finally:
        model.record(None)
    after = [s.team.stats() if s.team else {} for s in model.stages]
    cpu = [{k: v - a[k] for k, v in b.items()} for a, b in zip(before, after, strict=True)]
    require(all(not a.get("bind_errors") for a in after), "CPU binding failed")
    return {"warm": warm, "steady": data, "devices": snapshot, "cpu_including_warmup": cpu}


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(data, allow_nan=False, indent=2), file=f)


def configure(o):
    if o.result.exists() or (o.collect and o.collect.exists()):
        raise FileExistsError("choose new paths")
    if o.profile and o.collect:
        raise ValueError("separate calibration and evaluation runs")
    if not 8 <= o.steps <= 65536 or not 1 <= o.trials <= 50 or not 1 <= o.batch <= 4:
        raise ValueError("expected 1..4 clients, 8..65536 tokens and 1..50 repeats")
    cores = {} if not o.cores else dict(zip(o.devices, o.cores, strict=True))
    if o.profile is None and (o.cold_counts is not None or o.keep is not None or o.mapped):
        raise ValueError("offload policy requires --profile")
    if o.profile:
        record = json.loads(o.profile.read_text(encoding="utf-8"))
        require(record["kind"] != o.kind, "use held-out requests")
        place = plan_profile(
            o.snapshot, record["counts"], o.keep, o.devices, o.cuts, o.cold_counts, o.relay
        )
    else:
        place = {}
    return place, cores


@torch.inference_mode()
def main(o):
    os.umask(0o077)
    torch.backends.cuda.matmul.allow_tf32 = False
    place, cores = configure(o)
    fingerprint = None
    if o.kind == "code":
        from corpus import make_prompts
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        tokenizer = MistralTokenizer.from_file(str(o.snapshot / "tekken.json"))
        prompt, fingerprint = make_prompts(tokenizer, o.source_tokens, o.batch)
    else:
        prompt = encode(o.snapshot, o.questions, o.kind, o.batch)
    profile = Profile() if o.collect else None
    emit("begin", o.kind, list(map(len, prompt)), memory(o.devices))
    model = Model(
        o.snapshot,
        o.archive,
        o.library,
        o.devices,
        o.cuts,
        o.cap,
        place,
        cores,
        not o.serial,
        not o.trust_verified_files,
        progress=emit,
        mapped=o.mapped,
        relay=o.relay,
        fused=o.fused,
        dense_bits=o.dense_bits,
        head_bits=o.head_bits,
        relay_router=o.relay_router,
    )
    try:
        data = run_group(model, prompt, o, profile)
        if profile is not None:
            write(o.collect, {"kind": o.kind, "counts": profile.result()})
        record = {
            "kind": o.kind,
            "capacity": o.capacity,
            "hot": o.hot,
            "cap": o.cap,
            "keep": (o.keep or 496)
            if place and o.cold_counts is None
            else (None if place else 512),
            "cold_counts": o.cold_counts,
            "cold_by_block": {str(k): 512 - len(v) for k, v in place.items()},
            "asynchronous": not o.serial,
            "graphs": not o.eager,
            "stages": [len(s.blocks) for s in model.stages],
            "cpu_threads": [len(cores.get(i, [])) for i in o.devices],
            "relay": o.relay,
            "relay_router": o.relay_router,
            "fused": o.fused,
            "dense_bits": o.dense_bits,
            "head_bits": o.head_bits or o.dense_bits,
            "mapped": o.mapped,
            "profile_collection": bool(profile),
            "corpus": fingerprint,
            "source_tokens": o.source_tokens if fingerprint else None,
            "run": data,
        }
        write(o.result, record)
        emit(
            "done",
            o.kind,
            round(statistics.median(r["each_decode_tps"] for r in data["steady"]), 3),
            data["cpu_including_warmup"],
        )
    finally:
        model.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument(
        "--questions",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime/questions.json",
    )
    p.add_argument("--devices", type=groups, default=[0])
    p.add_argument("--cuts", type=groups)
    p.add_argument("--cap", type=int, default=128)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--kind", choices=["fresh", "chat", "stagger", "code"], default="chat")
    p.add_argument(
        "--source-tokens",
        type=int,
        default=4096,
        help="actual source tokens before chat framing for --kind code",
    )
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--capacity", type=int, default=4096)
    p.add_argument("--hot", type=int)
    p.add_argument(
        "--relay-router",
        action="store_true",
        help="dispatch the normalized input and select experts on the peer GPU",
    )
    p.add_argument(
        "--dense-bits", type=int, choices=(4, 8), default=8, help="dense matrix weight precision"
    )
    p.add_argument(
        "--head-bits", type=int, choices=(4, 8), help="override dense bits for output vocabulary"
    )
    p.add_argument(
        "--fused", action="store_true", help="use fused CUDA operations during small-batch decode"
    )
    p.add_argument("--serial", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument(
        "--trust-verified-files",
        action="store_true",
        help="skip repeated digests only for a previously checked immutable snapshot and archive",
    )
    p.add_argument("--collect", type=Path, help="write aggregate routing counts")
    p.add_argument("--profile", type=Path, help="load routing counts from a separate prompt set")
    p.add_argument(
        "--relay", action="store_true", help="execute the routed projections on the next GPU"
    )
    p.add_argument(
        "--mapped",
        action="store_true",
        help="stage cold weights over PCIe instead of using the CPU pool",
    )
    subset = p.add_mutually_exclusive_group()
    subset.add_argument(
        "--keep", type=int, help="GPU experts per block, default 496 with a profile"
    )
    subset.add_argument(
        "--cold-counts", type=groups, help="cold expert count per GPU across all its blocks"
    )
    p.add_argument(
        "--cores", type=groups, action="append", help="one core list per device, for host routing"
    )
    main(p.parse_args())
