"""Aggregate identical endpoints within each process round before comparing rounds."""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys


def aggregate(source):
    groups = defaultdict(lambda: defaultdict(list))
    rounds = defaultdict(Counter)
    with source.open(encoding="ascii", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["op"],r["src"],r["dst"],int(r["host_node"]),int(r["bytes"]),int(r["reply_bytes"]))
            i = int(r["round"])
            timings = [float(r[k]) for k in ("min_us","p50_us","p95_us","p99_us")]
            if not (0 < timings[0] <= timings[1] <= timings[2] <= timings[3] < math.inf):
                raise ValueError("invalid sample quantiles")
            if int(r["samples"]) <= 0 or i < 0 or min(key[-2:]) < 0:
                raise ValueError("incomplete measurement")
            groups[key][i].append(timings[1])
            rounds[i][key] += 1
    if not rounds or set(rounds) != set(range(len(rounds))):
        raise ValueError("incomplete rounds")
    if any(v != rounds[0] for v in rounds.values()):
        raise ValueError("inconsistent endpoint set")
    for key in sorted(groups):
        by_round = [median(v) for v in groups[key].values()]
        yield (*key,len(by_round),rounds[0][key],median(by_round),min(by_round),max(by_round))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    args = p.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("op","src","dst","host_node","bytes","reply_bytes","rounds",
                     "rows_per_round","median_us","min_round_us","max_round_us"))
    writer.writerows(aggregate(args.input))


if __name__ == "__main__":
    main()
