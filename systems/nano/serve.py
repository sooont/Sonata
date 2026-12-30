"""Serve the native Sonata Nano graph on one authenticated loopback port."""

import argparse
import os
import signal
import threading
import time
from pathlib import Path

import torch
from bench_native import groups
from core_plan import options, prepare
from engine import Model, memory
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


class Outbox(list):
    """Let HTTP writers run while the next stage is busy.

    Keep at most one nonterminal event per active slot. The first and final
    tokens, partial batches, prompt arrivals and cancellations bypass this
    handoff. A slot is never reused with an event still pending.
    """

    def flush(self):
        for job, item in self:
            if not job.canceled.is_set():
                job.send(item)
        self.clear()


def deliver(scheduler, jobs, logits, outbox=None):
    tokens = (scheduler.sampler or pick)(logits, jobs)
    now = time.perf_counter()
    for job, token in zip(jobs, tokens, strict=True):
        done = job.accept(token, now, outbox)
        if done or job.canceled.is_set():
            scheduler.finish(job)


def together(scheduler, ctx, group, chunk):
    """Use one matrix when adjacent slots have similarly sized prompts."""
    if len(group) < 2 or any(j.canceled.is_set() for j in group):
        return False
    cursors = [j.prompt_cursor for j in group]
    lengths = [min(chunk, len(j.prompt) - c) for j, c in zip(group, cursors, strict=True)]
    last = [c + n == len(j.prompt) for j, c, n in zip(group, cursors, lengths, strict=True)]
    t = max(lengths)
    if (
        len(group) * t > ctx.model.cap
        or len(set(cursors)) != 1
        or len(set(last)) != 1
        or min(lengths) <= 4
        or sum(lengths) * 4 < len(group) * t * 3
    ):
        return False
    ragged = min(lengths) != t
    if ragged and (cursors[0] or t > ctx.ragged_limit or not last[0]):
        return False
    prompts = []
    for j, c, n in zip(group, cursors, lengths, strict=True):
        if not c:
            ctx.reset(j.index)
        prompts.append(j.prompt[c : c + n] + [0] * (t - n))
    ids = torch.tensor(prompts, dtype=torch.long)
    logits = ctx.run(ids, start=group[0].index, output=last[0], lengths=lengths if ragged else None)
    for job, n in zip(group, lengths, strict=True):
        job.prompt_cursor += n
    if last[0]:
        deliver(scheduler, group, logits)
    return True


def prompt_tick(scheduler, ctx, jobs, chunk, pipe):
    items = []
    for job in jobs:
        a = job.prompt_cursor
        if a == 0:
            ctx.reset(job.index)
        end = min(len(job.prompt), a + chunk)
        items.append((job.index, job.prompt[a:end], end == len(job.prompt)))
    scores = pipe.run(items)
    for job, (slot, ids, final) in zip(jobs, items, strict=True):
        job.prompt_cursor += len(ids)
        if final:
            deliver(scheduler, [job], scores[slot])


def bridge(ctx, jobs):
    """Keep an interrupted group on one graph while all intervening slots are idle.

    A padding step only appends beyond the idle slot's last position. Its
    saved prefix stays immutable and the next admission resets or rewinds it.
    No response, token usage or sampler state is generated for idle rows.
    """
    if len(jobs) < 2:
        return None
    start, stop = jobs[0].index, jobs[-1].index + 1
    n = stop - start
    if n == len(jobs) or n > min(ctx.model.cap, 4):
        return None
    width = bucket(1 + max(ctx.lengths[j.index] for j in jobs), ctx.capacity)
    # Never enlarge the attention window or write beyond a full idle slot.
    if max(ctx.lengths[start:stop]) >= width:
        return None
    ids = [[0] for _ in range(n)]
    for j in jobs:
        ids[j.index - start][0] = j.prev
    options = {}
    if getattr(ctx, "skip_idle_experts", False):
        active = {j.index - start for j in jobs}
        options["idle"] = tuple(i for i in range(n) if i not in active)
    scores = ctx.run(
        torch.tensor(ids, dtype=torch.long), start=start, capture=True, width=width, **options
    )
    return torch.stack([scores[j.index - start] for j in jobs])


def tick(
    scheduler,
    ctx,
    jobs,
    chunk,
    coalesce=False,
    outbox=None,
    prompt_pipe=None,
    fixed=None,
    checkpoints=None,
    merge_gaps=False,
    stream_prompts=False,
):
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
    if outbox is not None and len(running) != ctx.b:
        outbox.flush()
        outbox = None
    bridged = bridge(ctx, running) if merge_gaps and not arriving else None
    if bridged is not None:
        deliver(scheduler, running, bridged)
        running = []
    for group in adjacent(running):
        start = group[0].index
        width = bucket(1 + max(ctx.lengths[j.index] for j in group), ctx.capacity)
        ids = torch.tensor([[j.prev] for j in group], dtype=torch.long)
        logits = ctx.run(ids, start=start, capture=True, width=width)
        deliver(scheduler, group, logits, outbox)
    if prompt_pipe is not None and len(arriving) > 1 and not running:
        prompt_tick(scheduler, ctx, arriving, chunk, prompt_pipe)
        return
    if coalesce and arriving and not running:
        pending = []
        for group in adjacent(arriving):
            if not together(scheduler, ctx, group, chunk):
                pending.extend(group)
        arriving = pending
    windows = []
    for job in arriving:
        if job.canceled.is_set():
            scheduler.finish(job)
            continue
        if job.prompt_cursor == 0:
            if checkpoints is None:
                ctx.reset(job.index)
            else:
                job.cached, job.checkpoint_at = checkpoints.begin(
                    job.index, job.cache_scope, job.prompt
                )
                job.prompt_cursor = job.cached
            if (
                fixed is not None
                and not job.cached
                and job.checkpoint_at is None
                and 4 < len(job.prompt) <= fixed.size
            ):
                if fixed.overlap:
                    windows.append(job)
                    continue
                logits = fixed.run(job.index, job.prompt)
                job.prompt_cursor = len(job.prompt)
                deliver(scheduler, [job], logits)
                continue
        end = min(job.prompt_cursor + chunk, len(job.prompt))
        ids = torch.tensor([job.prompt[job.prompt_cursor : end]], dtype=torch.long)
        last = end == len(job.prompt)
        logits = ctx.run(ids, start=job.index, output=last)
        job.prompt_cursor = end
        if checkpoints is not None and end == job.checkpoint_at:
            checkpoints.commit(job.index, job.prompt, end)
        if last:
            deliver(scheduler, [job], logits)
    if windows:
        rows = [(job.index, job.prompt) for job in windows]
        if stream_prompts:
            pending = {job.index: job for job in windows}

            def ready(slot, logits):
                job = pending.pop(slot)
                job.prompt_cursor = len(job.prompt)
                deliver(scheduler, [job], logits)

            fixed.run_many(rows, on_ready=ready)
            if pending:
                raise RuntimeError("incomplete prompt wave")
        else:
            logits = fixed.run_many(rows)
            for job in windows:
                job.prompt_cursor = len(job.prompt)
            deliver(scheduler, windows, logits)


def pipeline_tick(scheduler, ctx, jobs, pipe, outbox=None):
    """Advance one wave, or drain before accepting new prompts and resets."""
    steady = len(jobs) == ctx.b and all(
        j.index == i and j.prev is not None and not j.canceled.is_set() for i, j in enumerate(jobs)
    )
    if outbox is not None and not steady:
        outbox.flush()
        outbox = None
    if steady:
        start, count = pipe.groups[pipe.cursor]
        group = jobs[start : start + count]
        width = bucket(1 + max(ctx.lengths[j.index] for j in group), ctx.capacity)
        ids = torch.tensor([[j.prev] for j in group], dtype=torch.long)
        done = pipe.step(ids, width, group)
    elif pipe.pipe.occupied:
        done = pipe.step()
        if not pipe.pipe.occupied:
            pipe.cursor = 0
    else:
        return False
    if outbox is not None:
        outbox.flush()
    if done is not None:
        logits, _, group = done.payload
        deliver(scheduler, group, logits, outbox)
    return True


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
    if o.precise_prefill:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if (
        not 1 <= o.slots <= 16
        or not 8 <= o.chunk <= o.cap <= 4096
        or not 512 <= o.capacity <= 2**20
    ):
        raise ValueError("invalid slot or chunk dimensions")
    if o.slots > o.cap:
        raise ValueError("unsupported capacity")
    if o.filter_candidates and not o.shortlist:
        raise ValueError("--filter-candidates requires --shortlist")
    if sum(bool(x) for x in [o.prompt_pipeline, o.coalesce_prefill, o.prompt_window]) > 1:
        raise ValueError("choose one prefill strategy")
    if o.prefix_checkpoints and (o.coalesce_prefill or o.prompt_pipeline):
        raise ValueError("checkpoint slots require independent prefill chunks")
    profiles, cores = prepare(o, o.slots)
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
        asynchronous=not getattr(o, "serial", False),
        check=not o.trust_verified_files,
        progress=print,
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
    library = model.stages[-1].dev.lib if o.filter_candidates else None
    sampler = Nucleus(o.shortlist, library) if o.shortlist else None
    app = Scheduler(
        o.slots,
        o.capacity,
        vocabulary,
        o.alias,
        o.reasoning_budget,
        sampler,
        o.join_ms,
        bool(o.prefix_checkpoints),
    )

    def stop(*args):
        # Do not take a scheduler lock from the signal handler.
        threading.Thread(target=app.stop, daemon=True).start()

    try:
        with model.context(o.slots, o.capacity, o.hot, o.remember) as ctx:
            ctx.skip_idle_experts = o.skip_idle_experts
            outbox = Outbox() if o.overlap_io else None
            if outbox is not None:
                ctx.after_submit = outbox.flush
            pipe = None
            prompt_pipe = None
            fixed = None
            checkpoints = None
            if o.prefix_checkpoints:
                from checkpoint import Checkpoints

                checkpoints = Checkpoints(ctx, o.prefix_checkpoints, o.chunk)
                print("checkpoint host bytes", checkpoints.host_bytes, flush=True)
            if o.prompt_window:
                from prompt_graph import PromptGraph

                fixed = PromptGraph(ctx, o.prompt_window, o.skip_pad_experts, o.overlap_prompts)
            if o.prompt_pipeline:
                from prompt_pipe import PromptPipeline

                prompt_pipe = PromptPipeline(ctx, o.chunk)
            if o.pipeline:
                from decode_pipe import DecodePipeline

                pipe = DecodePipeline(ctx)
            for n in sorted({1, o.slots}):
                prime(ctx, n)
            before = model.offload_stats()
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            with listen(app, o.port, o.key_file):
                print("ready", o.slots, o.capacity, memory(o.devices), flush=True)
                while jobs := app.batch():
                    if pipe is None or not pipeline_tick(app, ctx, jobs, pipe, outbox):
                        tick(
                            app,
                            ctx,
                            jobs,
                            o.chunk,
                            o.coalesce_prefill,
                            outbox,
                            prompt_pipe,
                            fixed,
                            checkpoints,
                            o.merge_gaps,
                            o.stream_prompts,
                        )
                if any(before):
                    counters = [
                        {k: v - prev.get(k, 0) for k, v in now.items()}
                        for prev, now in zip(before, model.offload_stats(), strict=True)
                    ]
                    print("offload counters", counters, flush=True)
                if sampler:
                    print("nucleus", sampler.rows, "full sorts", sampler.fallbacks, flush=True)
                    if sampler.filter:
                        print(
                            "covered", sampler.filter.hits, "of", sampler.filter.calls, flush=True
                        )
    finally:
        model.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--alias", default="mistral-5-nano")
    p.add_argument("--devices", type=groups)
    p.add_argument("--cuts", type=groups)
    p.add_argument("--capacity", type=int, default=4096)
    p.add_argument(
        "--pipeline", action="store_true", help="interleave full decode groups across local stages"
    )
    p.add_argument(
        "--overlap-io",
        action="store_true",
        help="overlap HTTP token delivery with the next decode step",
    )
    p.add_argument("--slots", type=int, default=4)
    p.add_argument(
        "--merge-gaps",
        action="store_true",
        help="use a single decode graph across idle interior rows, up to four slots",
    )
    p.add_argument(
        "--prefix-checkpoints",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="pinned recurrent snapshots per slot for explicit prompt_cache_key requests",
    )
    p.add_argument(
        "--join-ms", type=float, default=0, help="initial coalescing window in milliseconds"
    )
    p.add_argument(
        "--filter-candidates", action="store_true", help="filter a proven prefix before full top-k"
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
    p.add_argument("--cap", type=int, default=128)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument(
        "--prompt-window",
        type=int,
        default=0,
        help="capture a bounded fresh prefill graph per slot",
    )
    p.add_argument(
        "--prompt-pipeline",
        action="store_true",
        help="overlap distinct prompts across model stages without padding",
    )
    p.add_argument(
        "--coalesce-prefill",
        action="store_true",
        help="combine similarly sized adjacent prompts when no other job is decoding",
    )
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
    p.add_argument(
        "--lanes",
        action="store_true",
        help="separate IQ2 scales and interleave signs with grid ids in full GPU banks",
    )
    p.add_argument(
        "--group-prefill",
        action="store_true",
        help="reuse each resident expert row for up to four prefill jobs",
    )
    p.add_argument("--relay", action="store_true")
    p.add_argument("--cores", type=groups, action="append")
    return options(p)


if __name__ == "__main__":
    serve(parser().parse_args())
