"""Summarize PocketRoute --bench --csv files with the Python standard library."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median, quantiles

METRICS = ("request_ns", "prefill_ns", "decode_ns", "expert_pair_ns")


def parse(path):
    data = path.read_bytes()
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    rounds = {}
    storage_bytes = {}
    counts = set()
    for row in csv.DictReader(data.decode(encoding).splitlines()):
        run = rounds.setdefault(int(row["round"]), {})
        key = (row["storage"], row["prefix"])
        if key in run:
            raise ValueError(f"duplicate {key} in round {row['round']}")
        counts.add(int(row["requests"]))
        size = int(row["expert_bytes"])
        if size <= 0 or storage_bytes.setdefault(key[0], size) != size:
            raise ValueError("inconsistent expert payload")
        values = {m: float(row[m]) for m in METRICS}
        if any(not math.isfinite(x) or x <= 0 for x in values.values()):
            raise ValueError("invalid or unresolved timing, try more requests")
        run[key] = dict(values, order=int(row["order"]))
    if not rounds or set(rounds) != set(range(1, len(rounds)+1)):
        raise ValueError("expected consecutive rounds starting at one")
    layouts = ["packed", "expanded"] if "packed" in storage_bytes else ["fp32"]
    keys = [(s, p) for s in layouts for p in ("full", "kv")]
    for run in rounds.values():
        if set(run) != set(keys) or {r["order"] for r in run.values()} != set(range(1, len(keys)+1)):
            raise ValueError("missing, mixed or unordered variants")
    if len(counts) != 1 or min(counts) < 1:
        raise ValueError("inconsistent request counts")
    if len(layouts) == 2 and storage_bytes["expanded"] != 4 * storage_bytes["packed"]:
        raise ValueError("unexpected expansion ratio")
    return list(rounds.values()), keys, storage_bytes, counts.pop()


def summarize(path):
    rows, keys, sizes, requests = parse(path)
    print(f"\n{path.name} | {len(rows)} rounds x {requests} requests | median ns per unit")
    if len(rows) % len(keys):
        print("Note: incomplete rotation of measurement order")
    print(f"{'storage/prefix':17s} {'bytes':>6s}" + "".join(f"{m:>16s}" for m in METRICS))
    for key in keys:
        stats = [median(r[key][m] for r in rows) for m in METRICS]
        print(f"{'/'.join(key):17s} {sizes[key[0]]:6d}" + "".join(f"{t:16.2f}" for t in stats))
    comparisons = [(0, 1), (0, 2), (1, 3), (0, 3)] if len(keys) == 4 else [(0, 1)]
    for a, b in comparisons:
        before, after = keys[a], keys[b]
        ratio = [r[before]["request_ns"] / r[after]["request_ns"] for r in rows]
        msg = f"{'/'.join(before)} -> {'/'.join(after)}: {median(ratio):.4f}x"
        if len(rows) >= 4:
            lo, _, hi = quantiles(ratio, n=4, method="inclusive")
            msg += f" [p25 {lo:.4f}, p75 {hi:.4f}]"
        print(f"{msg}, {sum(t > 1 for t in ratio)}/{len(rows)} faster")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        try:
            summarize(path)
        except (OSError, UnicodeError, csv.Error, ValueError, TypeError, KeyError) as exc:
            parser.error(f"{path}: {exc}")
