"""Check and summarize paired FFN trials. Requires only Python 3.10+."""
import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def check(yes, why):
    if not yes:
        raise ValueError(why)


def summarize(rows, *, strict=False):
    check(rows and len(rows) % 2 == 0, "expected complete paired runs")
    per_cell = defaultdict(dict)
    shape, offsets = {}, defaultdict(list)
    labels = set()
    err, oracle_delta = 0., 0.
    for a, b in zip(rows[0::2], rows[1::2]):
        check(a["lane"] == "0" and b["lane"] == "1" and a["device"] != b["device"],
              "missing or interchanged lane")
        check(all(a.get(k) == b.get(k) for k in
                  ("iteration", "layer", "batch", "mode", "layout", "host_plan")), "unpaired case")
        layer, i = int(a["layer"]), int(a["iteration"])
        check(0 <= layer < 40 and i >= 0, "invalid layer or repetition")
        starts = [int(r["start_offset_ns"]) for r in (a, b)]
        check(min(starts) == 0, "unaligned start metadata")
        offsets[layer//10].append(max(starts)/1000)
        combo = (a["layout"], a["mode"], a.get("host_plan", "graph"))
        labels.add(combo)
        for lane, r in enumerate((a, b)):
            n, m, u, h = map(int, [r["batch"], r["host_rows"], r["unique"], r["host_experts"]])
            check(1 <= n <= 8 and 0 <= h <= u <= 6*n and h <= m <= 6*n and u-h <= 6*n-m,
                  "inconsistent expert counts")
            wanted = (n, m, u, h, r["threads"], r["device"])
            check(shape.setdefault((lane, layer), wanted) == wanted, "placement drift")
            nr = 6*n if m and r["layout"] in ("dense", "direct") else m
            check(int(r["reply_bytes"]) == nr*5120*4, "inconsistent reply size")
            check(float(r["max_schedule_delta"]) == 0, "schedule changed output")
            ref, delta = float(r["rel_l2"]), float(r["oracle_rel_l2"])
            check(0 <= ref <= .10 and 0 <= delta <= 2e-6, "failed numerical check")
            err, oracle_delta = max(err, ref), max(oracle_delta, delta)
            cell = per_cell[(combo, lane, layer)]
            check(i not in cell, "duplicate trial")
            elapsed, cpu = float(r["total_us"]), float(r["cpu_us"])
            check(0 <= cpu <= elapsed and 0 < elapsed < math.inf, "bad timing")
            cell[i] = (elapsed, cpu)
    layers = sorted({k[2] for k in per_cell})
    reps = len(next(iter(per_cell.values())))
    check(len(per_cell) == 2*len(labels)*len(layers), "missing lane/layer/case")
    if strict:
        check(layers == list(range(40)) and reps == 31, "expected 40 layers and 31 timed repetitions")
        for skew in offsets.values():
            check(median(skew) <= 2 and p95(skew) <= 5, "start alignment check failed")
    for cell in per_cell.values():
        check(set(cell) == set(range(reps)), "missing repetition")
    tables = []
    for layout, mode, host in sorted(labels):
        times, cpus, tails = [], [], []
        for lane in range(2):
            group = [per_cell[((layout, mode, host), lane, l)] for l in layers]
            times.append(sum(median(t for t, _ in g.values()) for g in group)/1000)
            cpus.append(sum(median(t for _, t in g.values()) for g in group)/1000)
            tails.append(p95([t for g in group for t, _ in g.values()]))
        tables.append((layout, mode, host, *times, max(times), *cpus, *tails))
    skew = [v for block in offsets.values() for v in block]
    return dict(cases=tables, layers=len(layers), reps=reps, rows=len(rows),
                assignments=sum(x[0]*6 for x in shape.values()), cpu_rows=sum(x[1] for x in shape.values()),
                max_rel_l2=err, max_oracle_delta=oracle_delta, skew_p95=p95(skew), skew_max=max(skew))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", nargs="+", type=Path)
    cli.add_argument("--strict", action="store_true", help="enforce published shape and start checks")
    args = cli.parse_args()
    for path in args.input:
        result = summarize(read(path), strict=args.strict)
        print(path.name, " ".join(f"{k}={v}" for k, v in result.items() if k != "cases"))
        print("path     mode      host    lane0_ms  lane1_ms   slow_ms   cpu0_ms   cpu1_ms  layer_p95_0_us layer_p95_1_us")
        for layout, mode, host, *numbers in result["cases"]:
            print(f"{layout:<8} {mode:<9} {host:<6}", " ".join(f"{v:9.3f}" for v in numbers))


if __name__ == "__main__":
    main()
