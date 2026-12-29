"""Separate GPU and process CPU samples by stage of the measured requests."""

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

from graph_report import HERE, read


def seconds(value):
    return datetime.fromisoformat(value).timestamp()


def stages(trials, warmup):
    windows = defaultdict(list)
    last = defaultdict(float)
    for g in trials:
        k = (g["block"], g["tag"])
        start = seconds(g["utc"])
        a, b = g["window"]
        if g["kind"] == "review":
            # Up to the first visible response from ANY of the four clients.
            first = min(r["first"] for r in g["rows"])
            windows[k].append(("review-input", start, start + first))
        windows[k].append((g["kind"] + "-decode", start + a, start + b))
        last[k] = max(last[k], start + g["elapsed"])
    for k, end in last.items():
        if k in warmup:
            windows[k].append(("load", 0, warmup[k]))
        windows[k].append(("teardown", end, float("inf")))
    return windows


def summarize(trials, telemetry, warmup):
    windows = stages(trials, warmup)
    groups = defaultdict(list)
    for s in telemetry:
        if len(s["gpu"]) != 2 or not 0 < s["dt"] < 3:
            continue
        when = s["utc"]
        for phase, begin, end in windows[s["block"], s["tag"]]:
            # UTC request starts have one second of rounding uncertainty. Keep
            # a complete sampling period inside the window on both time axes.
            if begin + 1 + max(1, s["dt"]) <= when <= end - 0.05:
                groups[s["tag"], phase].append(s)
    result = {}
    for key, samples in groups.items():
        result[key] = {
            "n": len(samples),
            "cpu": median(sum(s["cores"]) for s in samples),
            "gpu": [median(s["gpu"][i][1] for s in samples) for i in range(2)],
            "power": [median(s["gpu"][i][3] for s in samples) for i in range(2)],
            "wait": max(s["max_wait"] for s in samples),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=str, default=str(HERE / "data"))
    args = p.parse_args()
    root = Path(args.data)
    logs = list(read(root / "graph-devices.ndjson.gz"))
    warmup = {
        (s["block"], s["tag"]): seconds(s["warmup"]) for s in logs if "warmup" in s
    }
    values = summarize(
        read(root / "graph.ndjson.gz"),
        (s for s in logs if "gpu" in s),
        warmup,
    )
    print("arm     stage          samples   cores      GPU %       GPU W")
    for (name, phase), d in sorted(values.items()):
        print(
            f"{name:7} {phase:14} {d['n']:7d} {d['cpu']:7.1f} "
            f"{d['gpu'][0]:5.1f} {d['gpu'][1]:5.1f} "
            f"{d['power'][0]:6.1f} {d['power'][1]:6.1f}"
        )


if __name__ == "__main__":
    main()
