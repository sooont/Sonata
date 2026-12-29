"""Clock the CUDA host handoff with and without extra polling.

Requires a dedicated live build with PR_POLL_BUILD=1. The last 40 callbacks
of each decode step are identified by their CPU steady-clock timestamps.
Run in ABBA order. Optional Nsight passes are separate from normal launches.
"""

import csv
import json
import re
import statistics
import tempfile
from pathlib import Path

import hybrid


def extract(text, count, prefill=None):
    steps = re.findall(r"(?m)^(\d+),2,\d+,(\d+),([.\deE+-]+)$", text)
    calls = re.findall(r"(?m)^PR_CLOCK (\d+) (\d+) (\d+) (\d+) (\d+)$", text)
    if len(steps) != count or not 40 * count <= len(calls) < 32768:
        raise ValueError("missing steps, clock support, or complete callback events")
    prior = 0
    j = 0
    events = []
    for i, row in enumerate(calls):
        serial, a, b, c, source = map(int, row)
        if serial != i or not prior <= a <= b <= c or source not in (0, 1, 2):
            raise ValueError("overlap or missing callback")
        prior = c
        if c <= int(steps[0][1]):
            if prefill is not None:
                prefill.append(
                    {"index": i, "wait_ns": b - a, "work_ns": c - b, "source": source}
                )
            continue
        if j >= count:
            raise ValueError("unexpected decode callback")
        index, start, duration = steps[j]
        start = int(start)
        total = round(float(duration) * 1000)
        if j != int(index) or not start <= a <= c <= start + total + 1:
            raise ValueError("callback outside step")
        events.append(
            {
                "step": j,
                "layer": len(events) % 40,
                "step_ns": total,
                "queued_ns": a - start,
                "wait_ns": b - a,
                "work_ns": c - b,
                "source": source,
            }
        )
        j = len(events) // 40
    if len(events) != 40 * count:
        raise ValueError("incomplete coverage")
    return events


def main():
    args, ids = hybrid.parse(__doc__)
    plan = [("a1", False), ("b1", True), ("b2", True), ("a2", False)]
    if args.trace:
        plan += [("a-trace", False), ("b-trace", True)]
    baseline = None
    with (
        tempfile.TemporaryDirectory(dir=args.out) as tmp,
        (args.out / "clock.csv").open("x", encoding="utf8", newline="") as f,
        (args.out / "input.csv").open("x", encoding="utf8", newline="") as prompts,
        (args.out / "comparison.ndjson").open("x", encoding="utf8") as results,
    ):
        writer = None
        inputs = csv.DictWriter(
            prompts,
            fieldnames=["test", "index", "wait_ns", "work_ns", "source"],
            lineterminator="\n",
        )
        inputs.writeheader()
        for label, poll in plan:
            dest = args.out / label
            temp = Path(tmp) / label
            dest.mkdir()
            temp.mkdir()
            mode = "graph-trace" if label.endswith("-trace") else "graph"
            out, _ = hybrid.run(args, dest, mode, temp, ids, clock=True, poll=poll)
            if baseline is None:
                baseline = out
            rows = hybrid.compare(baseline, out, args.steps)
            differences = sum(r["different"] for r in rows)
            print(
                json.dumps(
                    {
                        "test": label,
                        "different": differences,
                        "values": len(rows) * 129280,
                    }
                ),
                file=results,
                flush=True,
            )
            if differences:
                raise ValueError("polling altered logits")
            initial = []
            events = extract(
                (dest / (mode + ".log")).read_text(encoding="utf8", errors="replace"),
                args.steps,
                initial,
            )
            inputs.writerows({"test": label, **v} for v in initial)
            prompts.flush()
            if writer is None:
                writer = csv.DictWriter(
                    f, fieldnames=["test", *events[0]], lineterminator="\n"
                )
                writer.writeheader()
            writer.writerows({"test": label, **v} for v in events)
            f.flush()
            first = [v for v in events if v["layer"] == 0]
            print(
                label,
                "median wait us at layer 0",
                statistics.median(r["wait_ns"] for r in first) / 1000,
                "median step ms",
                statistics.median(r["step_ns"] for r in first) / 1e6,
                "extra polls claimed",
                sum(r["source"] == 1 for r in events),
                "input/decode timeouts",
                sum(r["source"] == 2 for r in initial),
                sum(r["source"] == 2 for r in events),
                flush=True,
            )


if __name__ == "__main__":
    main()
