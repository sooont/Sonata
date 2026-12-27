"""Validate complete runs and report within-round ratios. No third-party packages."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

KERNELS = ("scalar_fp32", "scalar_w4", "simd_fp32", "simd_w4")
ROWS = (8, 32, 512, 1536, 2304, 6912, 13824)
ZOOM = tuple(range(640, 1536, 128))
COLS = 5120


def parse(filename):
    values = defaultdict(dict)
    order = defaultdict(set)
    cpus = set()
    with Path(filename).open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            cpus.add(tuple(int(row[k]) for k in ("compute_cpu", "touch_cpu", "cpu_node", "weight_node")))
            size = int(row["rows"])
            key = size, int(row["round"])
            kernel = row["kernel"]
            ns = float(row["ns"])
            count = size * COLS
            if (size not in ROWS+ZOOM or int(row["cols"]) != COLS or kernel not in KERNELS
                    or kernel in values[key] or not math.isfinite(ns) or ns <= 0
                    or int(row["passes"]) != math.ceil(2**24/count)
                    or int(row["bytes"]) != count*(1 if kernel.endswith("w4") else 4)):
                raise ValueError(f"invalid measurement in {filename}")
            values[key][kernel] = ns
            order[key].add(int(row["order"]))
    if len(cpus) != 1:
        raise ValueError(f"expected a single configuration in {filename}")
    rounds = max(key[1] for key in values)
    rows = ROWS if (ROWS[0], 1) in values else ZOOM
    if set(values) != {(n,r) for n in rows for r in range(1, rounds+1)}:
        raise ValueError(f"incomplete sweep in {filename}")
    if any(len(item) != 4 or order[k] != {1,2,3,4} for k,item in values.items()):
        raise ValueError(f"incomplete round in {filename}")
    return cpus.pop(), values


def summarize(files):
    samples = defaultdict(list)
    for path in files:
        config, timings = parse(path)
        for (size, _), result in timings.items():
            samples[(config, size)].append(result)
    print("compute,touch,cpu_node,weight_node,rows,rounds,scalar_fp32_us,scalar_w4_us,"
          "simd_fp32_us,simd_w4_us,scalar_ratio,simd_ratio,p25,p75,w4_wins")
    for (config, size), results in sorted(samples.items()):
        def ratios(prefix):
            return [r[prefix+"_fp32"]/r[prefix+"_w4"] for r in results]
        speeds = ratios("simd")
        lo, hi = (quantiles(speeds, n=4, method="inclusive")[::2] if len(speeds) > 1
                  else (speeds[0], speeds[0]))
        times = [median(r[k] for r in results)/1000 for k in KERNELS]
        print(*config, size, len(results), *(f"{t:.3f}" for t in times),
              f"{median(ratios('scalar')):.4f}", f"{median(speeds):.4f}",
              f"{lo:.4f}", f"{hi:.4f}", sum(x > 1 for x in speeds), sep=",")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python report.py FILE.csv [FILE.csv ...]")
    summarize(sys.argv[1:])
