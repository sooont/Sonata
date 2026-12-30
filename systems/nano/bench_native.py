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
from core_plan import options, prepare
from engine import Model, Profile, memory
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


def timed(ctx, prompts, count, width, graphs, details=False, observation=None, pipeline=False):
    ctx.reset()
    n = len(prompts)
    first = []
    if pipeline:
        from decode_pipe import DecodePipeline, greedy

        pipe = DecodePipeline(ctx, profile=details)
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
    if pipeline:
        generated, stamps, out = greedy(pipe, x, count, width, ready)
    else:
        for step in range(1, count):
            out = ctx.run(x, capture=graphs, width=width)
            x = out.argmax(-1, keepdim=True).cpu()
            stamps.append(time.perf_counter())
            generated.append(x)
            if observation is not None:
                observation.collect(step)
    if not torch.isfinite(out).all():
        raise ValueError("invalid final logits")
    for part in ctx.parts:
        require(part.pos.tolist() == [a + count - 1 for a in lengths], "wrong GPU positions")
    duration = stamps[-1] - ready
    gaps = [1000 * (b - a) for a, b in itertools.pairwise(stamps)]
    record = {
        "prompts": lengths,
        "generated_sha256": hashlib.sha256(
            (generated if pipeline else torch.stack(generated))
            .numpy()
            .astype("<i8", copy=False)
            .tobytes()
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
    if pipeline and details:
        record["stage_ms"] = pipe.timings()
        emit("pipeline stage ms", record["stage_ms"])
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
        with model.context(b, o.capacity, hot, o.remember) as ctx:
            warm = timed(
                ctx, prompts, 9 if o.pipeline else 5, width, not o.eager, True, pipeline=o.pipeline
            )
            emit(
                "warm",
                b,
                round(warm["prefill_all_s"], 4),
                round(warm["decode_s"], 4),
                memory(model.devices),
            )
            for r in range(o.trials):
                item = timed(ctx, prompts, o.steps, width, not o.eager, pipeline=o.pipeline)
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
    return prepare(o, o.batch)


@torch.inference_mode()
def main(o):
    os.umask(0o077)
    torch.backends.cuda.matmul.allow_tf32 = False
    if o.precise_prefill:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    batches = o.sweep if o.sweep else [o.batch]
    require(
        batches and len(set(batches)) == len(batches) and min(batches) > 0 and max(batches) <= 4,
        "invalid batch sweep",
    )
    require(not (o.sweep and o.collect), "profile a single batch")
    paths = (
        [o.result.with_name(o.result.stem + f"-b{n}.json") for n in batches]
        if o.sweep
        else [o.result]
    )
    require(not any(p.exists() for p in paths), "result exists")
    o.batch = max(batches)
    if o.pipeline:
        require(
            not o.trace_joins and not o.collect and not o.eager,
            "pipeline requires ordinary graph replay",
        )
    place, cores = configure(o)
    fingerprint = None
    if o.kind == "code" and o.fixed_corpus:
        corpus = json.loads(o.questions.read_text(encoding="utf-8"))
        fingerprint = corpus["corpus"]
        require(
            o.source_tokens == corpus["source_tokens"] and len(fingerprint) == 64,
            "unexpected fixed corpus",
        )
        prompt = encode(o.snapshot, o.questions, o.kind, o.batch)
    elif o.kind == "code":
        from corpus import make_prompts
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        tokenizer = MistralTokenizer.from_file(str(o.snapshot / "tekken.json"))
        prompt, fingerprint = make_prompts(tokenizer, o.source_tokens, o.batch)
    else:
        prompt = encode(o.snapshot, o.questions, o.kind, o.batch)
    profile = Profile() if o.collect else None
    require(not o.order_from or o.collect_groups, "--order-from requires --collect-groups")
    if o.collect_groups:
        from cohorts import Cohorts

        require(
            o.collect
            and o.eager
            and not place
            and not o.mx_hot
            and o.batch == 4
            and o.trials == 1
            and o.steps <= 8189
            and min(map(len, prompt)) > 4
            and max(map(len, prompt)) <= o.cap,
            "use one eager resident four-way run with unchunked prompts for co-selection",
        )
        profile = Cohorts()
    if o.collect_errors or o.score_upgrades:
        from precision_fit import ErrorProfile

        require(
            o.collect
            and o.eager
            and not place
            and not o.mx_hot
            and not o.trace_layers
            and not o.trace_joins
            and o.trials == 1
            and sum(map(len, prompt)) * 2 + (o.steps + 3) * o.batch <= 8192,
            "expert calibration needs one eager, resident IQ2 run and up to 8192 trace rows",
        )
        profile = ErrorProfile()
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
        group_prefill=o.group_prefill,
        lanes=o.lanes,
        wide_rows=o.wide_rows,
        direct_cold=o.direct_cold,
        prefetch_cold=o.prefetch_cold,
        overlap_cold=o.overlap_cold,
        transfer_modes=o.transfer_modes,
        mx_ids=o.mx_ids,
        assignment=o.assignment,
        selectors=o.selectors,
        phase_offload=o.phase_offload,
        share_experts=o.share_experts,
    )
    try:
        verification = None
        prefix = None
        if o.check_prefix:
            from verify_prefix import verify_prefix

            require(not o.sweep and not o.collect, "verify one held-out batch")
            prefix = verify_prefix(model, prompt, o)
            emit("prefix verification", prefix)
        if o.check_prefill:
            from verify_prefill import verify

            require(not o.sweep and not o.collect, "verify one held-out batch")
            verification = verify(model, prompt, o)
            emit("prefill verification", verification)
        for batch, dest in zip(batches, paths, strict=True):
            data = run_group(model, prompt[:batch], o, profile)
            if profile is not None and not (o.collect_errors or o.score_upgrades):
                if o.collect_groups:
                    from source import MANIFEST

                    order = (
                        json.loads(o.order_from.read_text(encoding="ascii"))
                        if o.order_from
                        else None
                    )
                    write(o.collect, profile.finish(o.kind, o.steps, MANIFEST["revision"], order))
                else:
                    write(o.collect, {"kind": o.kind, "counts": profile.result()})
            record = {
                "kind": o.kind,
                "core_plan": o.core_plan,
                "pipeline": o.pipeline,
                "precise_prefill": o.precise_prefill,
                "prefill_check": verification,
                "prefix_check": prefix,
                "capacity": o.capacity,
                "hot": o.hot,
                "remember": o.remember,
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
                "group_prefill": o.group_prefill,
                "lanes": o.lanes,
                "wide_rows": o.wide_rows,
                "fused": o.fused,
                "dense_bits": o.dense_bits,
                "head_bits": o.head_bits or o.dense_bits,
                "mapped": o.mapped,
                "profile_collection": bool(profile),
                "corpus": fingerprint,
                "source_tokens": o.source_tokens if fingerprint else None,
                "run": data,
            }
            if o.trace_joins:
                from join_trace import Observation

                width = data["steady"][0]["context_bucket"]
                with (
                    Observation(model) as observation,
                    model.context(batch, o.capacity, o.hot, o.remember) as ctx,
                ):
                    probe = timed(
                        ctx,
                        prompt[:batch],
                        min(37, o.steps),
                        width,
                        not o.eager,
                        observation=observation,
                    )
                    record["join_trace"] = observation.summary()
                    emit("trace", batch, record["join_trace"]["median_sums"])
                    del probe
            if o.trace_layers:
                from layer_trace import LayerTrace

                require(
                    not o.pipeline and not o.eager and not o.collect,
                    "trace independent local groups",
                )
                with (
                    LayerTrace(model) as trace,
                    model.context(batch, o.capacity, o.hot, o.remember) as ctx,
                ):
                    width = data["steady"][0]["context_bucket"]
                    timed(ctx, prompt[:batch], min(37, o.steps), width, True, observation=trace)
                    record["layer_trace"] = trace.summary()
                    emit("measured", len(record["layer_trace"]["block_ns"]), "blocks")
            write(dest, record)
            emit(
                "done",
                o.kind,
                round(statistics.median(r["each_decode_tps"] for r in data["steady"]), 3),
                data["cpu_including_warmup"],
            )
    finally:
        model.close()
    if o.collect_errors or o.score_upgrades:
        write(o.collect, profile.fit(o))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument(
        "--questions",
        type=Path,
        default=Path(__file__).resolve().parent / "data/prompts.json",
    )
    p.add_argument("--devices", type=groups)
    p.add_argument("--cuts", type=groups)
    p.add_argument("--cap", type=int, default=128)
    p.add_argument(
        "--fixed-corpus", action="store_true", help="read prebuilt code prompts from --questions"
    )
    p.add_argument(
        "--trace-joins",
        action="store_true",
        help="separate pass to measure overlapping work and exposed join waits",
    )
    p.add_argument(
        "--sweep", type=groups, help="run multiple widths on one model, for example 1,2,4"
    )
    p.add_argument(
        "--check-prefill",
        action="store_true",
        help="check independent positions, padding and continuation logits",
    )
    p.add_argument("--batch", type=int, default=4)
    p.add_argument(
        "--check-prefix",
        action="store_true",
        help="compare every logit on exact prefix reuse vs fresh changed continuations",
    )
    p.add_argument(
        "--trace-layers",
        action="store_true",
        help="measure complete resident block timings for a pipeline split",
    )
    p.add_argument(
        "--prompt-window",
        type=int,
        default=0,
        help="replay one fresh prompt at a time in --check-prefill",
    )
    p.add_argument(
        "--prompt-pipeline",
        action="store_true",
        help="use unpadded pipelined prompts in the --check-prefill verification pass",
    )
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
        "--precise-prefill",
        action="store_true",
        help="disable reduced-precision FP16 GEMM reductions",
    )
    p.add_argument(
        "--remember",
        action="store_true",
        help="cache the last sparse selection in the hot window when it fits",
    )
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
    p.add_argument(
        "--lanes",
        action="store_true",
        help="separate IQ2 scales and interleave signs with grid ids in full GPU banks",
    )
    p.add_argument(
        "--group-prefill",
        action="store_true",
        help="reuse resident expert rows across prefill jobs",
    )
    p.add_argument(
        "--pipeline",
        action="store_true",
        help="interleave one decode group per locally resident stage",
    )
    p.add_argument("--serial", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument(
        "--trust-verified-files",
        action="store_true",
        help="skip repeated digests only for a previously checked immutable snapshot and archive",
    )
    p.add_argument("--collect", type=Path, help="write aggregate routing counts")
    p.add_argument(
        "--order-from", type=Path, help="evaluate a previous cold order on a different workload"
    )
    target = p.add_mutually_exclusive_group()
    target.add_argument(
        "--collect-groups",
        action="store_true",
        help="include aggregate miss and reuse histograms for four-stream calibration",
    )
    target.add_argument(
        "--collect-errors",
        action="store_true",
        help="also fit upgrade orders from transient routed activations",
    )
    target.add_argument(
        "--score-upgrades",
        type=Path,
        help="evaluate an existing precision ranking on a separate trace",
    )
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
    return options(p)


if __name__ == "__main__":
    main(parser().parse_args())
