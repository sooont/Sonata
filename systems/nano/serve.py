"""Serve the native PocketRoute Nano graph on one authenticated loopback port."""

import argparse
import json
import os
import signal
import threading
import time
from pathlib import Path

import torch
from bench_native import groups
from engine import Model, memory, plan_profile
from sampling import Nucleus
from worker import Scheduler, Vocabulary, listen


def pick(logits, jobs):
    if all(j.temperature == 0 for j in jobs):
        return logits.argmax(-1).tolist()
    result = []
    for row, job in zip(logits, jobs, strict=True):
        if job.temperature == 0:
            result.append(row.argmax())
            continue
        if job.generator is None:
            job.generator = torch.Generator(device=row.device).manual_seed(job.seed)
        scores = row / job.temperature
        if job.top_p < 1:
            scores, rank = torch.sort(scores, descending=True)
            prob = scores.softmax(-1)
            # Keep the first id that reaches the nucleus threshold too.
            prob.masked_fill_(prob.cumsum(-1) - prob >= job.top_p, 0)
        else:
            prob = scores.softmax(-1)
        z = torch.multinomial(prob, 1, generator=job.generator)
        if job.top_p < 1:
            z = rank.index_select(0, z)
        result.append(z.squeeze(0))
    return torch.stack(result).tolist()


def adjacent(jobs):
    start = 0
    for i in range(1, len(jobs)):
        if jobs[i].index != jobs[i - 1].index + 1:
            yield jobs[start:i]
            start = i
    if jobs:
        yield jobs[start:]


def bucket(length, capacity):
    if length > capacity:
        raise ValueError("context limit exceeded")
    return min(capacity, 1 << max(9, (length - 1).bit_length()))


def deliver(scheduler, jobs, logits):
    tokens = (scheduler.sampler or pick)(logits, jobs)
    now = time.perf_counter()
    for job, token in zip(jobs, tokens, strict=True):
        done = job.accept(token, now)
        if done or job.canceled.is_set():
            scheduler.finish(job)


def tick(scheduler, ctx, jobs, chunk):
    # At most one bounded prefill chunk per request per iteration.
    # Existing decode requests are advanced before any new prompt.
    running = []
    arriving = []
    for job in jobs:
        if job.canceled.is_set():
            scheduler.finish(job)
        elif job.prev is not None:
            running.append(job)
        else:
            arriving.append(job)
    for group in adjacent(running):
        start = group[0].index
        width = bucket(1 + max(ctx.lengths[j.index] for j in group), ctx.capacity)
        ids = torch.tensor([[j.prev] for j in group], dtype=torch.long)
        logits = ctx.run(ids, start=start, capture=True, width=width)
        deliver(scheduler, group, logits)
    for job in arriving:
        if job.canceled.is_set():
            scheduler.finish(job)
            continue
        if job.prompt_cursor == 0:
            ctx.reset(job.index)
        end = min(job.prompt_cursor + chunk, len(job.prompt))
        ids = torch.tensor([job.prompt[job.prompt_cursor : end]], dtype=torch.long)
        last = end == len(job.prompt)
        logits = ctx.run(ids, start=job.index, output=last)
        job.prompt_cursor = end
        if last:
            deliver(scheduler, [job], logits)


def prime(ctx, n):
    ids = torch.ones((n, 1), dtype=torch.long)
    width = bucket(1, ctx.capacity)
    ctx.reset()
    for _ in range(3):
        logits = ctx.run(ids, width=width, capture=True)
        if not torch.isfinite(logits).all():
            raise RuntimeError("warmup failed")
    ctx.reset()


@torch.inference_mode()
def serve(o):
    os.umask(0o077)
    torch.backends.cuda.matmul.allow_tf32 = False
    if (
        not 1 <= o.slots <= 16
        or not 8 <= o.chunk <= o.cap <= 4096
        or not 512 <= o.capacity <= 2**20
    ):
        raise ValueError("invalid slot or chunk dimensions")
    if not o.devices or o.slots > o.cap:
        raise ValueError("unsupported capacity")
    cores = {} if not o.cores else dict(zip(o.devices, o.cores, strict=True))
    profiles = {}
    if o.profile is None and (o.cold_counts is not None or o.keep is not None or o.mapped):
        raise ValueError("offload policy requires --profile")
    if o.profile:
        profiles = plan_profile(
            o.snapshot,
            json.loads(o.profile.read_text(encoding="utf-8"))["counts"],
            o.keep,
            o.devices,
            o.cuts,
            o.cold_counts,
            o.relay,
        )
    vocabulary = Vocabulary(o.snapshot / "tekken.json")
    model = Model(
        o.snapshot,
        o.archive,
        o.library,
        o.devices,
        o.cuts,
        o.cap,
        profiles,
        cores,
        check=not o.trust_verified_files,
        progress=print,
        mapped=o.mapped,
        relay=o.relay,
        fused=o.fused,
        dense_bits=o.dense_bits,
        head_bits=o.head_bits,
        relay_router=o.relay_router,
    )
    sampler = Nucleus(o.shortlist) if o.shortlist else None
    app = Scheduler(
        o.slots, o.capacity, vocabulary, o.alias, o.reasoning_budget, sampler, o.join_ms
    )

    def stop(*args):
        # Do not take a scheduler lock from the signal handler.
        threading.Thread(target=app.stop, daemon=True).start()

    try:
        with model.context(o.slots, o.capacity, o.hot) as ctx:
            for n in sorted({1, o.slots}):
                prime(ctx, n)
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            with listen(app, o.port, o.key_file):
                print("ready", o.slots, o.capacity, memory(o.devices), flush=True)
                while jobs := app.batch():
                    tick(app, ctx, jobs, o.chunk)
                if sampler:
                    print("nucleus", sampler.rows, "full sorts", sampler.fallbacks, flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--alias", default="mistral-5-nano")
    p.add_argument("--devices", type=groups, default=[0])
    p.add_argument("--cuts", type=groups)
    p.add_argument("--capacity", type=int, default=4096)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument(
        "--join-ms", type=float, default=0, help="initial coalescing window in milliseconds"
    )
    p.add_argument(
        "--shortlist",
        type=int,
        default=0,
        help="batched top-p prefix, 0 for original multinomial path",
    )
    p.add_argument(
        "--reasoning-budget",
        type=int,
        default=-1,
        help="optional cap on low-effort reasoning, -1 preserves model behavior",
    )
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
    p.add_argument("--cap", type=int, default=128)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument(
        "--trust-verified-files",
        action="store_true",
        help="only for an immutable previously authenticated snapshot and archive",
    )
    p.add_argument("--profile", type=Path)
    subset = p.add_mutually_exclusive_group()
    subset.add_argument(
        "--keep", type=int, help="GPU experts per block, default 496 with a profile"
    )
    subset.add_argument(
        "--cold-counts", type=groups, help="cold expert count per GPU across all its blocks"
    )
    p.add_argument("--mapped", action="store_true")
    p.add_argument("--relay", action="store_true")
    p.add_argument("--cores", type=groups, action="append")
    serve(p.parse_args())
