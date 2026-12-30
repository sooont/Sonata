"""Validate grouped prompt ingestion and several teacher-forced continuation steps."""

import statistics
import time

import torch
from source import require


def check_idle(ctx):
    """Replay each interior gap. Compare every logit that could reach a client."""
    width = min(512, ctx.capacity)
    cases = 0
    for count in range(3, ctx.b + 1):
        for start in range(ctx.b + 1 - count):
            for bits in range(1, 1 << (count - 2)):
                holes = tuple(j + 1 for j in range(count - 2) if bits & (1 << j))
                live = [i for i in range(count) if i not in holes]

                def run(mask, count=count, start=start, live=live):
                    ctx.reset()
                    output = []
                    for step in range(3):
                        ids = (torch.arange(count) + step + 1).view(-1, 1)
                        y = ctx.run(ids, start=start, width=width, capture=True, idle=mask)
                        output.append(y[live].clone())
                    return torch.stack(output)

                ref = run(())
                masked = run(holes)
                require(torch.equal(ref, masked), "inactive decode row influenced a live request")
                cases += 1
    ctx.reset()
    return cases


def verify(model, prompts, o, depth=8):
    lengths = list(map(len, prompts))
    n, t = len(lengths), max(lengths)
    independent = getattr(o, "prompt_window", 0) or getattr(o, "prompt_pipeline", False)
    require(
        n >= 2
        and (t if independent else n * t) <= o.cap
        and min(lengths) > 4
        and min(lengths) != t,
        "expected uneven prompts within the combined token cap",
    )
    require(t + depth <= o.capacity, "insufficient capacity")
    with model.context(n, o.capacity, o.hot, o.remember) as ctx:
        piped = getattr(o, "prompt_pipeline", False)
        overlap = getattr(o, "overlap_prompts", False)
        window = getattr(o, "prompt_window", 0)
        if window:
            from prompt_graph import PromptGraph

            require(not piped and t <= window, "incompatible prompt policy")
            fixed = PromptGraph(ctx, window, getattr(o, "skip_pad_experts", False), overlap)
        if piped:
            from prompt_pipe import PromptPipeline

            pipeline = PromptPipeline(ctx, t)

        def take(fill, forced, program=None):
            ctx.reset()
            for i in model.devices:
                torch.cuda.synchronize(i)
            before = time.perf_counter()
            if fill is None:
                logits = torch.cat(
                    [ctx.prefill(torch.tensor([p]), start=i).clone() for i, p in enumerate(prompts)]
                )
            elif window:
                program = fixed if program is None else program
                if getattr(o, "stream_prompts", False) and program.overlap:
                    released = {}

                    def ready(slot, scores):
                        require(slot not in released, "duplicate first-token event")
                        released[slot] = scores.clone()

                    original = program.run_many(enumerate(prompts), fill, on_ready=ready)
                    logits = torch.cat([released[i] for i in range(n)])
                    require(torch.equal(original, logits), "output read before ready")
                else:
                    logits = program.run_many(enumerate(prompts), fill)
            elif piped:
                rows = pipeline.run([(i, p, True) for i, p in enumerate(prompts)])
                logits = torch.cat([rows[i] for i in range(n)])
            else:
                x = torch.full((n, t), fill, dtype=torch.long)
                for i, p in enumerate(prompts):
                    x[i, : len(p)] = torch.tensor(p)
                logits = ctx.run(x, lengths=lengths)
            out = [logits.clone()]
            predictions = [logits.argmax(-1, keepdim=True).cpu()]
            elapsed = time.perf_counter() - before
            for k in range(depth):
                x = predictions[-1] if forced is None else forced[k]
                y = ctx.run(x, capture=False)
                out.append(y.clone())
                predictions.append(y.argmax(-1, keepdim=True).cpu())
            ends = [v + depth for v in lengths]
            require(
                ctx.lengths == ends and all(s.pos.tolist() == ends for s in ctx.parts),
                "incorrect logical position",
            )
            result = torch.stack(out)
            require(torch.isfinite(result).all(), "invalid scores")
            return result, torch.stack(predictions), elapsed

        # The same continuation ids go into every trajectory. Changing only
        # the value in padded cells must have no effect on any valid logit.
        ref, ids, _ = take(None, None)
        actual, pred, _ = take(0, ids)
        check, _, _ = take(model.vocab - 1, ids)
        require(torch.equal(actual, check), "repeat or padded token affected an output")
        masked = window and getattr(o, "skip_pad_experts", False)
        if overlap:
            fixed.overlap = False
            serial, _, _ = take(0, ids)
            fixed.overlap = True
            require(torch.equal(actual, serial), "pipelining window graphs changed logits")
        if masked:
            ctx.reset()
            baseline = PromptGraph(ctx, window)
            complete, _, _ = take(0, ids, baseline)
            require(torch.equal(actual, complete), "skipping padded experts changed logits")
            del baseline
        if piped:
            require(torch.equal(actual, ref), "overlapping prompts changed valid logits")
        rel = (actual - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-9)
        a, b = ((value.float() / 0.45).softmax(-1) for value in (actual, ref))
        tv = 0.5 * (a - b).abs().sum(-1)
        timings = {False: [], True: []}
        for combined in (True, False, False, True, True, False):
            _, _, elapsed = take(0 if combined else None, ids)
            timings[combined].append(elapsed)
        spans = []
        if piped:
            pipeline.trace = []
            take(0, ids)
            for stage, slot, seconds, begin, end in pipeline.trace:
                spans.append(
                    {
                        "stage": stage,
                        "slot": slot,
                        "host_ms": 1e3 * seconds,
                        "device_span_ms": begin.elapsed_time(end),
                    }
                )
        idle = check_idle(ctx) if getattr(o, "skip_idle_experts", False) else 0
        return {
            **({"idle_patterns_equal": idle} if idle else {}),
            "prompt_spans": spans,
            "lengths": lengths,
            "continuation": depth,
            "mode": "window" if window else "pipeline" if piped else "coalesce",
            "window": window,
            **({"masked_logits_equal": True} if masked else {}),
            **({"overlap_logits_equal": True} if overlap else {}),
            **({"release_equal": True} if getattr(o, "stream_prompts", False) else {}),
            "all_pad_logits_equal": None if piped else True,
            "full_logits_equal": torch.equal(actual, ref),
            "greedy_equal": int((pred == ids).sum()),
            "predictions": ids.numel(),
            "relative_l2_max": float(rel.max()),
            "relative_l2_by_step": rel.max(-1).values.tolist(),
            "relative_l2_by_slot": rel.max(0).values.tolist(),
            "probability_tv_max_at_045": float(tv.max()),
            "probability_tv_mean_at_045": float(tv.mean()),
            "max_abs": float((actual - ref).abs().max()),
            "separate_s": statistics.median(timings[False]),
            "coalesced_s": statistics.median(timings[True]),
            "separate_trials_s": timings[False],
            "coalesced_trials_s": timings[True],
        }
