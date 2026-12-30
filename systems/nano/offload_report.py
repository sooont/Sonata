"""Reduce a four-client HTTP run plus its startup log to portable numbers.

Use trusted local outputs. The JSON record excludes the service URL, process
metadata, filesystem paths, user messages, completions and access credentials.
"""

import argparse
import ast
import json
from pathlib import Path

from report import http, median, rounded
from source import require


def summary(record):
    """Take the worst client per group first, then the median across groups."""
    rows = record["trials"]

    def slowest(key):
        return [min(r[key]) if None not in r[key] else None for r in rows]

    return {
        "slowest_median": median(slowest("e2e_tps")),
        "worst": min(slowest("e2e_tps")),
        "passed": sum(g["all_four_e2e_100_with_body_overlap"] for g in rows),
        "overlap_median": median(slowest("overlap_tps")),
        "body_overlap_median": median(slowest("body_overlap_tps")),
        "body_e2e_median": median(slowest("body_e2e_tps")),
        "last_first_token_s": median(max(g["ttft_s"]) for g in rows),
        "last_first_body_s": median(max(g["first_content_s"]) for g in rows),
        "output_tokens": sum(sum(g["completion"]) for g in rows),
        "forced": sum(sum(g["forced_close"]) for g in rows),
    }


def logged(text, prefix, optional=False):
    rows = [line.removeprefix(prefix) for line in text.splitlines() if line.startswith(prefix)]
    if optional and not rows:
        return None
    require(len(rows) == 1, f"expected one {prefix} line")
    return rows[0]


def reduce_run(raw, log, window):
    record = http(raw)
    require(
        record["set"] == "daily"
        and not record["fixed"]
        and not record["pinned"]
        and record["limit"] == 2048
        and len(record["trials"]) == 8
        and not record["delays"]
        and all(t["visible"] == 4 for t in record["trials"]),
        "require eight groups of four independent, simultaneous daily requests",
    )
    for r, group in zip(record["trials"], raw["runs"], strict=True):
        r["elapsed_s"] = [round(x["end"] - x["sent"], 9) for x in group["rows"]]
        r["seeds"] = [x["seed"] for x in group["rows"]]
        r["maximum_gap_ms"] = [rounded(x["max_gap_ms"]) for x in group["rows"]]
    plan = json.loads(logged(log, "core plan "))
    devices = ast.literal_eval(logged(log, "ready 4 16384 "))
    counts = logged(log, "offload counters ", optional=True)
    require(
        plan["batch"] == 4
        and plan["assignment"] == [[1, "early"], [0, "early"]]
        and [d["device"] for d in devices] == [0, 1]
        and len(plan["paths"]) == 2
        and plan["paths"][0]["spill"] == plan["paths"][1]["spill"]
        and plan.get("prompt_window", window) == window
        and type(window) is int
        and 8 <= window <= 256,
        "unexpected device order, prompt window, assignment or budget",
    )
    offload = plan["paths"][0]["spill"]
    record["configuration"] = {
        "each": offload,
        "strategy": "phase" if plan["phase_offload"] else ("mapped" if offload else "resident"),
        "window": window,
        "skip_pad_experts": plan.get("skip_pad_experts", False),
        "overlap_prompts": plan.get("overlap_prompts", False),
        "stream_prompts": plan.get("stream_prompts", False),
        "skip_idle_experts": plan.get("skip_idle_experts", False),
        "group_prefill": plan.get("group_prefill", False),
        "reuse_cold": plan.get("reuse_cold", False),
        "miss_workload": plan.get("miss_workload"),
        "transfer_modes": plan.get("transfer_modes", {}),
        "live_mib": [v["live_mib"] for v in devices],
        "host_threads": [row[2] for team in plan["helpers"].values() for row in team],
        "counters": ast.literal_eval(counts) if counts is not None else None,
    }
    record["summary"] = summary(record)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("--window", type=int, required=True, help="recorded --prompt-window size")
    args = p.parse_args()
    data = json.loads(args.results.read_bytes())
    record = reduce_run(data, args.log.read_text(encoding="utf-8"), args.window)
    print(json.dumps(record, allow_nan=False, separators=(",", ":")))
