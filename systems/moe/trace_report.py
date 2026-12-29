"""Summarize kernel activity from an isolated Nsight Systems SQLite export.

This is an instrumentation run, separate from the HTTP request timings.
Gaps include CPU work, launch latency, synchronization and any operations
outside the kernel table. They do not isolate time spent in the CPU kernel.
"""

import argparse
import bisect
import csv
import sqlite3
import statistics
from pathlib import Path


def merge(intervals):
    spans = []
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError("negative interval")
        if not spans or start > spans[-1][1]:
            spans.append((start, stop))
        else:
            spans[-1] = (spans[-1][0], max(stop, spans[-1][1]))
    return spans


def covered(intervals):
    return sum(b - a for a, b in merge(intervals))


def analyze(t0, t1, kernels, *, layers=40):
    if t1 <= t0:
        raise ValueError("invalid decode range")
    spans = []
    gaps = []
    current = None
    resident = []
    for start, stop, name in sorted(kernels):
        if not t0 <= start <= stop <= t1:
            raise ValueError("kernel outside decode range")
        spans.append((start, stop))
        if "host_call_store" in name:
            if current is not None:
                raise ValueError("overlapping host requests")
            current = stop
        elif "pr_join_kernel" in name:
            if current is None or current > start:
                raise ValueError("join missing its host ticket")
            gaps.append((current, start))
            current = None
            resident.append(stop - start)
    if len(gaps) != layers or current is not None:
        raise ValueError(f"expected {layers} complete branches, got {len(gaps)}")
    busy = merge(spans)
    between = covered(gaps)
    exposed = 0
    for start, stop in gaps:
        exposed += (
            stop
            - start
            - sum(
                max(0, min(b, stop) - max(a, start))
                for a, b in busy
                if a < stop and b > start
            )
        )
    total = t1 - t0
    active = covered(busy)
    if not 0 <= exposed <= total - active:
        raise ValueError("inconsistent kernel coverage")
    return {
        "ns": total,
        "kernels": len(kernels),
        "kernel_ns": active,
        "branches": len(gaps),
        "branch_ns": between,
        "no_kernel_in_branch_ns": exposed,
        "join_ns": sum(resident),
        "other_gap_ns": total - active - exposed,
    }


def extract(db):
    ranges = list(
        db.execute(
            "SELECT start, end FROM NVTX_EVENTS WHERE text='PocketRoute.step' AND end>start ORDER BY start"
        )
    )
    kernels = list(
        db.execute(
            "SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON k.shortName=s.id ORDER BY k.start"
        )
    )
    if not kernels or not ranges:
        raise ValueError("need a CUDA node trace with NVTX decode ranges")
    starts = [k[0] for k in kernels]
    for idx, (a, b) in enumerate(ranges):
        events = kernels[bisect.bisect_left(starts, a) : bisect.bisect_left(starts, b)]
        yield {"step": idx, **analyze(a, b, events)}


def summarize(data):
    if not data:
        raise ValueError("no observations")
    for i, r in enumerate(data):
        if (
            r["step"] != i
            or r["branches"] != 40
            or r["kernels"] < 80
            or r["ns"]
            != r["kernel_ns"] + r["other_gap_ns"] + r["no_kernel_in_branch_ns"]
            or r["no_kernel_in_branch_ns"] > r["branch_ns"]
            or r["branch_ns"] + r["join_ns"] > r["ns"]
            or min(r.values()) < 0
        ):
            raise ValueError("invalid step accounting")
    total = sum(r["ns"] for r in data)
    result = {
        k: round(100 * sum(r[k] for r in data) / total, 3)
        for k in ("kernel_ns", "no_kernel_in_branch_ns", "other_gap_ns", "join_ns")
    }
    return len(data), statistics.median(r["ns"] for r in data) / 1e6, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--csv", type=Path, help="write anonymous counts and nanoseconds")
    args = p.parse_args()
    if args.input.suffix == ".csv":
        with args.input.open(encoding="utf8") as f:
            rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    else:
        with sqlite3.connect(
            args.input.resolve().as_uri() + "?mode=ro", uri=True
        ) as db:
            rows = list(extract(db))
    n, ms, pct = summarize(rows)
    print(f"{n} steps, {ms:.3f} ms median, shares of total time (%)", pct)
    if args.csv:
        with args.csv.open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
