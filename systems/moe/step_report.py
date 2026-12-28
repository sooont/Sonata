"""Check and summarize the full CPU graph ABBA / BAAB experiment."""
import argparse
import csv
from pathlib import Path
import math
from statistics import median, mean

if __package__:
    from .report import check, p95
    from .steps import BLOCKS
else:
    from report import check, p95
    from steps import BLOCKS


def read(path):
    with path.open(newline="", encoding="ascii") as src:
        return list(csv.DictReader(src))


def summarize(rows, warmup=4):
    copies = {}
    copy_experiment = bool(rows) and "copy_lane" in rows[0]
    copied_lanes = set()
    trials = {}
    shape = set()
    for row in rows:
        b, r, op, lane, i, n, th, skew, v = [int(row[key]) for key in (
            "block", "run", "flow", "lane", "iteration", "batch",
            "threads", "start_offset_ns", "logits_per_token")]
        elapsed = float(row["total_us"])
        check(0 <= b < 2 and 0 <= r < 4, "bad block or run")
        treatment = BLOCKS[b][r]
        if copy_experiment:
            replica, size, us = (int(row[k]) for k in ("copy_lane","copy_bytes","copy_us"))
            check(op == 1 and (replica in (0,1) if treatment else replica == -1), "bad copy policy")
            if treatment:
                copied_lanes.add(replica)
            if replica == lane:
                check(size > 0 and us > 0, "missing copy measurement")
                check(copies.setdefault((b,r),(size,us)) == (size,us), "metadata drift")
            else:
                check(size == us == 0, "unexpected copy")
        else:
            check(op == treatment, "bad counterbalancing")
        check(lane in (0, 1) and i >= 0 and n == 2 and th > 0 and v > 0, "bad shape")
        check(math.isfinite(elapsed) and elapsed > 0 and skew >= 0, "bad timer")
        shape.add((th, v))
        check((b, r, lane, i) not in trials, "duplicate step")
        trials[b, r, lane, i] = (elapsed/1000, skew/1e6)
    check(trials and len(shape) == 1 and len(trials)%16 == 0, "incomplete data")
    if copy_experiment:
        check(len(copied_lanes) == 1 and len(copies) == 4, "missing copy trial")
        check(len({v[0] for v in copies.values()}) == 1, "copy size drift")
    count = len(trials)//16
    check(0 <= warmup < count and max(key[3] for key in trials) == count-1, "unexpected step count")
    threads, vocab = shape.pop()
    detail, summary, offsets = [], [], []
    for block, order in enumerate(BLOCKS):
        case = [[], []]
        for r, op in enumerate(order):
            span, x0, x1 = [], [], []
            for i in range(count):
                (t0, s0), (t1, s1) = [trials[block, r, lane, i] for lane in (0, 1)]
                check(min(s0, s1) == 0, "invalid paired start")
                if i < warmup:
                    continue
                offsets.append(max(s0, s1)*1000)
                span.append(max(t0+s0, t1+s1))
                x0.append(t0)
                x1.append(t1)
            case[op].append(span)
            detail.append((block,r,op,median(x0),median(x1),median(span),p95(span)))
        # Pool observed paired durations within the same block and treatment.
        base, flow = ([d for run in group for d in run] for group in case)
        wins = sum(mean(b) < mean(a) for a, b in zip(zip(*case[0]), zip(*case[1])))
        summary.append((block,median(base),median(flow),p95(base),p95(flow),wins))
    return dict(rows=len(trials), steps=count, threads=threads, vocab=vocab, warmup=warmup,
                treatment="socket_copy" if copy_experiment else "flow",
                copy_GiB=(next(iter(copies.values()))[0]/2**30 if copies else 0),
                copy_median_s=(median(us for _,us in copies.values())/1e6 if copies else 0),
                offset_p95_us=p95(offsets), offset_max_us=max(offsets), detail=detail, summary=summary)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--warmup", type=int, default=4)
    args = cli.parse_args()
    result = summarize(read(args.path), args.warmup)
    print(" ".join(f"{k}={v}" for k,v in result.items() if k not in ("detail","summary")))
    print("block run treatment lane0_p50 lane1_p50 pair_p50 pair_p95 (ms)")
    for b,r,op,*values in result["detail"]:
        print(b,r,op,*(f"{n:.3f}" for n in values))
    for b, t, f, t95, f95, n in result["summary"]:
        print(f"block {b} paired p50 {t:.3f} -> {f:.3f} ms ({100*(f/t-1):+.2f}%), "
              f"p95 {t95:.3f} -> {f95:.3f} ms, faster steps {n}/{result['steps']-args.warmup}")


if __name__ == "__main__":
    main()
