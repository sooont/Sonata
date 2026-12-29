"""Recompute the public endpoint and multi-device FFN experiments offline."""

import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import compare

ROOT = Path(__file__).resolve().parent
MODEL = "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def service():
    total = requests = tokens = 0
    print("experiment,pairs,control_e2e,pool_e2e,change_percent,pairs_faster")
    # Full-model traces use a separate schema and are checked by graph_report.
    paths = [
        p for p in (ROOT / "data").glob("*.ndjson.gz")
        if p.name.startswith(("compare-", "direct_", "manual-"))
    ]
    for path in sorted(paths):
        spec, groups = compare.read_report(path)
        require(spec["first_shard_sha256"] == MODEL, "wrong GGUF")
        require(path.name.startswith("manual-") == (spec.get("control") == "replicas"), "wrong control")
        workers = spec["inventory"]["workers"]
        cores = [cpu for w in workers for cpu in w["cpus"]]
        devices = [gpu for w in workers for gpu in w["gpus"]]
        require(len(set(cores)) == len(cores) == 6, "unexpected core budget")
        require(len(set(devices)) == len(devices), "GPU reused across replicas")
        require([w["slots"] for w in workers] == spec["capacities"], "invalid slot partition")
        result = compare.summarize(groups, spec)
        for n, g in enumerate(groups):
            require((n % 4 in (0, 3)) == (g["tag"] == "direct"), "expected alternating order")
            require(g["seed"] == 746 + n // 2, "unexpected seed")
            total += 1
            requests += len(g["rows"])
            tokens += sum(x["n"] for x in g["rows"])
        a = result["direct"]["e2e_total"]
        b = result["pool"]["e2e_total"]
        wins = sum(
            (x["aggregate_e2e"] < y["aggregate_e2e"]) == (x["tag"] == "direct")
            for x, y in zip(groups[::2], groups[1::2])
            if x["aggregate_e2e"] != y["aggregate_e2e"]
        )
        print(
            f"{path.name.split('.')[0]},{spec['rounds']},{a:.2f},{b:.2f},{100 * (b / a - 1):+.2f},{wins}"
        )
    require((total, requests, tokens) == (88, 368, 78848), "incomplete service data")


def fanout():
    groups = defaultdict(list)
    with gzip.open(ROOT.parent / "moe/data/fanout.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[(row["experiment"], int(row["round"]), row["mode"])].append(row)
    durations, layouts, errors = defaultdict(dict), {}, {}
    for (name, idx, mode), rows in groups.items():
        require(mode in ("serial", "parallel"), "unknown schedule")
        require([int(r["team"]) for r in rows] == list(range(len(rows))), "missing team")
        require(sum(int(r["rows"]) for r in rows) == 12, "lost routed row")
        signature = tuple(
            tuple(r[k] for k in ("device", "threads", "share", "experts", "rows")) for r in rows
        )
        require(layouts.setdefault(name, signature) == signature, "placement changed within a pair")
        time = float(rows[0]["total_us"])
        previous = 0.0
        for r in rows:
            start, stop, joined = (float(r[k]) for k in ("start_us", "end_us", "join_us"))
            require(0 <= start <= stop <= joined < time, "overlapping or invalid time bounds")
            require(
                time == float(r["total_us"])
                and math.isclose(time, joined + float(r["reduce_us"]), abs_tol=1e-4),
                "inconsistent group timing",
            )
            if mode == "serial":
                require(previous <= start, "overlap in serial mode")
            previous = stop
            error = float(r["relative_l2"])
            require(0 <= error < 0.10 and float(r["schedule_l2"]) == 0, "output mismatch")
            errors[name] = max(errors.get(name, 0), error)
            gpu = int(r["device"]) >= 0
            require(int(r["upload_bytes"]) == (41008 if gpu else 0), "unexpected inputs")
            require(
                int(r["return_bytes"]) == (20480 * int(r["rows"]) if gpu else 0), "wrong return size"
            )
        durations[name][idx, mode] = time
    changes = []
    wanted = {f"repeat{x}-{i}" for x in ("A", "B") for i in (0, 9, 18, 27, 39)}
    require(set(durations) == wanted | {"fan18-cpu", "fan18-all", "fan18-gpus"}, "missing experiment")
    print("experiment,pairs,serial_us,parallel_us,latency_reduction_percent,relative_l2")
    for name, times in sorted(durations.items()):
        count = 21 if name in wanted else 15
        require(len(times) == 2 * count, "wrong number of rounds")
        a, b = [median(times[i, mode] for i in range(count)) for mode in ("serial", "parallel")]
        reduction = 100 * (1 - b / a)
        if name in wanted:
            changes.append(reduction)
        print(f"{name},{count},{a:.3f},{b:.3f},{reduction:.2f},{errors[name]:.6f}")
    print(f"Median latency reduction across {len(changes)} layer/input pairs = {median(changes):.2f}%")


if __name__ == "__main__":
    service()
    fanout()
