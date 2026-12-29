"""Read per-request CPU clock diagnostics, keeping traced runs separate."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def table(path):
    groups = defaultdict(list)
    with path.open(encoding="utf8") as f:
        for record in csv.DictReader(f):
            name = record.pop("test")
            row = {k: int(v) for k, v in record.items()}
            if min(row.values()) < 0 or row["source"] not in (0, 1, 2):
                raise ValueError("invalid callback timing")
            if name.startswith("a") and row["source"] == 1:
                raise ValueError("control used early polling")
            groups[name].append(row)
    return groups


def summarize(root):
    decode, prefill = (table(root / f) for f in ("clock.csv", "input.csv"))
    with (root / "comparison.ndjson").open(encoding="utf8") as f:
        comparisons = [json.loads(line) for line in f]
    names = ["a1", "b1", "b2", "a2"]
    if len(decode) == 6:
        names.extend(["a-trace", "b-trace"])
    if (
        list(decode) != names
        or list(prefill) != names
        or [r["test"] for r in comparisons] != names
    ):
        raise ValueError("incomplete ABBA or trace comparison")
    out = {}
    steps = len(decode["a1"]) // 40
    for q in comparisons:
        name = q["test"]
        rows, prompts = decode[name], prefill[name]
        if (
            not steps
            or q["different"]
            or q["values"] != steps * 2 * 129280
            or len(rows) != steps * 40
        ):
            raise ValueError("incorrect row or logit coverage")
        if [p["index"] for p in prompts] != list(range(len(prompts))):
            raise ValueError("missing input measurements")
        previous = 0
        for i, r in enumerate(rows):
            if (r["step"], r["layer"]) != divmod(i, 40):
                raise ValueError("wrong step or layer")
            if i % 40 == 0:
                previous = 0
            end = r["queued_ns"] + r["wait_ns"] + r["work_ns"]
            if (
                not previous <= r["queued_ns"] <= end <= r["step_ns"] + 1
                or r["step_ns"] != rows[i - i % 40]["step_ns"]
            ):
                raise ValueError("overlapping or inconsistent callback")
            previous = end
        first = rows[::40]
        later = [r for r in rows if r["layer"]]
        out[name] = {
            "steps": steps,
            "step_ms": statistics.median(r["step_ns"] for r in first) / 1e6,
            "first_wait_us": statistics.median(r["wait_ns"] for r in first) / 1000,
            "later_wait_us": statistics.median(r["wait_ns"] for r in later) / 1000,
            "work_us": statistics.median(r["work_ns"] for r in rows) / 1000,
            "work_ms_per_step": sum(r["work_ns"] for r in rows) / steps / 1e6,
            "wait_ms_per_step": sum(r["wait_ns"] for r in rows) / steps / 1e6,
            "early": sum(r["source"] == 1 for r in rows),
            "input_timeouts": sum(r["source"] == 2 for r in prompts),
            "decode_timeouts": sum(r["source"] == 2 for r in rows),
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "directory", nargs="?", type=Path, default=Path(__file__).parent / "data/clock"
    )
    print("test   step ms     wait us     work       ms per step    early  timeouts")
    print("                 first  later    us       work   wait          in decode")
    for name, s in summarize(p.parse_args().directory).items():
        print(
            f"{name:8} {s['step_ms']:6.3f} {s['first_wait_us']:7.2f} "
            f"{s['later_wait_us']:5.2f} {s['work_us']:6.2f} "
            f"{s['work_ms_per_step']:7.3f} {s['wait_ms_per_step']:6.3f} "
            f"{s['early']:5d} {s['input_timeouts']:4d} {s['decode_timeouts']:5d}"
        )


if __name__ == "__main__":
    main()
