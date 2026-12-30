"""Audit and aggregate numeric records from bench_native.py and bench_http.py.

One trial is a single four-request workload. Per-client medians never pool
tokens across streams. No prompt, response, path or authentication data
is included in the reduced records. Use local, trusted benchmark output.
"""

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path

from bench_http import rate
from source import require


def same(a, b):
    if a is None or b is None:
        require(a is b, "unexpected missing value")
    else:
        require(math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-8), "inconsistent timing")


def rounded(x):
    if x is None:
        return None
    require(math.isfinite(x), "bad value")
    return round(x, 5)


def median(xs):
    xs = list(xs)
    return rounded(statistics.median(xs)) if xs and None not in xs else None


def http(d):
    rows = []
    for run in d["runs"]:
        streams = run["rows"]
        require(
            len(streams) == 4 and [x["client"] for x in streams] == list(range(4)),
            "expected four clients",
        )
        start = max(x["first"] for x in streams)
        stop = min(x["last"] for x in streams)
        first_body = [x["first_content_s"] for x in streams]
        visible_start = max(
            x["sent"] + t if t is not None else math.inf
            for x, t in zip(streams, first_body, strict=True)
        )
        common = max(0, stop - start)
        visible = max(0, stop - visible_start)
        same(common, run["overlap_s"])
        if "visible_overlap_s" in run:
            same(visible, run["visible_overlap_s"])
        elapsed = max(x["end"] for x in streams) - min(x["sent"] for x in streams)
        same(elapsed, run["elapsed_s"])
        sums = sum(x["completion"] for x in streams)
        same(sums / elapsed, run["aggregate_e2e"])
        ok = run["peak"] == 4 and common > 0
        require(ok == run["overlap_valid"], "wrong concurrency flag")
        overlap = []
        body = []
        for x in streams:
            events = x["events"]
            require(
                x["finish"] in ("stop", "length") and 1 < x["completion"] <= d["limit"],
                "invalid termination",
            )
            require(
                events[-1][1] == x["completion"]
                and x["sent"] <= x["first"] < x["last"] <= x["end"],
                "invalid count or clock",
            )
            require(
                all(a[0] < b[0] and a[1] < b[1] for a, b in itertools.pairwise(events)),
                "non-increasing events",
            )
            same(events[0][0], x["first"])
            same(events[-1][0], x["last"])
            same(x["first"] - x["sent"], x["ttft_s"])
            same(rate(events, start, stop), x["overlap_tps"])
            same(rate(events, x["first"], x["last"]), x["decode_tps"])
            same(x["completion"] / (x["end"] - x["sent"]), x["e2e_tps"])
            overlap.append(x["overlap_tps"])
            v = rate(events, visible_start, stop)
            if "visible_overlap_tps" in x:
                same(v, x["visible_overlap_tps"])
            body.append(v)
            if "body_events" in x:
                be = x["body_events"]
                require(
                    len(be) == len(events)
                    and be[-1][1] == x["body_n"]
                    and all(
                        u[0] == z[0] and 0 <= u[1] <= z[1] for u, z in zip(be, events, strict=True)
                    )
                    and all(a[1] <= b[1] for a, b in itertools.pairwise(be))
                    and 0 <= x["cache_n"] < x["prompt"]
                    and 0 <= x["thinking_n"] <= x["completion"] - x["body_n"],
                    "inconsistent visible token counters",
                )
                same(rate(be, visible_start, stop), x["body_overlap_tps"])
                same(x["body_n"] / (x["end"] - x["sent"]), x["body_e2e_tps"])
        passed = ok and min(overlap) >= 100
        require(passed == run["all_four_100"], "invalid speed claim")
        rows.append(
            {
                "peak": run["peak"],
                "overlap_s": rounded(common),
                "after_all_bodies_s": rounded(visible),
                "aggregate_e2e": rounded(sums / elapsed),
                "visible": sum(t is not None for t in first_body),
                "passed": passed,
                "all_four_e2e_100": ok and all(x["e2e_tps"] >= 100 for x in streams),
                "all_four_e2e_100_with_body_overlap": ok
                and visible > 0
                and all(x["e2e_tps"] >= 100 for x in streams),
                "effective_budget": [x.get("reasoning_budget") for x in streams],
                "prompt": [x["prompt"] for x in streams],
                "completion": [x["completion"] for x in streams],
                "finish": [x["finish"] for x in streams],
                "forced_close": [x.get("forced_close") for x in streams],
                **(
                    {
                        k: [rounded(x[k]) for x in streams]
                        for k in (
                            "body_n",
                            "cache_n",
                            "thinking_n",
                            "body_e2e_tps",
                            "body_overlap_tps",
                        )
                    }
                    if "body_n" in streams[0]
                    else {}
                ),
                "after_all_bodies_tps": [rounded(v) for v in body],
                **{
                    k: [rounded(x[k]) for x in streams]
                    for k in (
                        "overlap_tps",
                        "decode_tps",
                        "e2e_tps",
                        "ttft_s",
                        "p95_gap_ms",
                        "first_content_s",
                    )
                },
            }
        )
    require(
        rows and d["kind"] in ("chat", "fresh", "stagger", "code", "routine", "daily"),
        "missing trials",
    )
    metrics = {
        k: [median(r[k][i] for r in rows) for i in range(4)]
        for k in (
            "overlap_tps",
            "after_all_bodies_tps",
            "decode_tps",
            "e2e_tps",
            "ttft_s",
            "first_content_s",
        )
    }
    if "body_n" in rows[0]:
        for key in ("body_e2e_tps", "body_overlap_tps"):
            metrics[key] = [median(r[key][i] for r in rows) for i in range(4)]
    return {
        "type": "http",
        **({"turn": d["turn"]} if "turn" in d else {}),
        **({"prompts_sha256": d["prompts_sha256"]} if d["kind"] == "daily" else {}),
        "set": d["kind"],
        "limit": d["limit"],
        "source_tokens": d.get("source_tokens"),
        "corpus": d.get("corpus"),
        "fixed": d["fixed"],
        "pinned": d["pin"],
        "delays": d.get("delays"),
        "requested_budget": d.get("requested_budget"),
        "trials": rows,
        "median": metrics,
    }


def native(d):
    r = d["run"]
    plan = d.get("core_plan") or {}
    rows = []
    batch = r["steady"][0]["batch"]
    require(1 <= batch <= 4, "unexpected batch size")
    for x in r["steady"]:
        count = x["generated"][0]
        require(
            x["batch"] == batch
            and x["generated"] == [count] * batch
            and len(x["gaps_ms"]) == count - 1
            and len(x["prompts"]) == batch,
            "invalid batch",
        )
        same(sum(x["gaps_ms"]) * 0.001, x["decode_s"])
        same((count - 1) / x["decode_s"], x["each_decode_tps"])
        same(x["each_decode_tps"] * batch, x["batch_decode_tps"])
        same(count * batch / (x["prefill_all_s"] + x["decode_s"]), x["batch_e2e_tps"])
        rows.append(
            {
                "prompts": x["prompts"],
                "generated_sha256": x.get("generated_sha256"),
                "context_bucket": x.get("context_bucket"),
                "steps": count,
                **{
                    k: rounded(x[k])
                    for k in (
                        "each_decode_tps",
                        "batch_decode_tps",
                        "batch_e2e_tps",
                        "prefill_all_s",
                        "decode_s",
                        "gap_p95_ms",
                    )
                },
            }
        )
    require(rows and d["kind"] in ("chat", "fresh", "stagger", "code"), "missing trials")
    require(not any(x.get("bind_errors") for x in r["cpu_including_warmup"]), "bad affinity")
    keys = (
        "kind",
        "capacity",
        "hot",
        "keep",
        "asynchronous",
        "graphs",
        "stages",
        "cpu_threads",
        "relay",
        "mapped",
        "profile_collection",
    )
    return {
        "type": "native",
        "batch": batch,
        "cap": d.get("cap"),
        "join_trace": d.get("join_trace"),
        "layer_trace": d.get("layer_trace"),
        "balance": plan.get("balance"),
        "core_assignment": plan.get("assignment"),
        "cost_source": plan.get("source"),
        "selector_replica_bytes": plan.get("selector_replica_bytes"),
        "conditional": plan.get("conditional"),
        "cold_selection": plan.get("cold_selection"),
        "phase_offload": plan.get("phase_offload", False),
        **({"mx_ranking": plan.get("mx_ranking", "frequency")} if plan.get("mx_hot") else {}),
        **({"mx_widths": plan["mx_widths"]} if plan.get("mx_widths") else {}),
        **({"direct_cold": True} if plan.get("direct_cold") else {}),
        **({"prefetch_cold": True} if plan.get("prefetch_cold") else {}),
        **({"overlap_cold": True} if plan.get("overlap_cold") else {}),
        **({"transfer_modes": plan["transfer_modes"]} if plan.get("transfer_modes") else {}),
        **({"miss_workload": plan["miss_workload"]} if plan.get("miss_workload") else {}),
        **{
            k: True
            for k in (
                "skip_pad_experts",
                "overlap_prompts",
                "stream_prompts",
                "skip_idle_experts",
                "reuse_cold",
            )
            if plan.get(k)
        },
        **(
            {k: plan[k] for k in ("mx_hot", "mx_profile_mass", "mx_additional_bytes")}
            if plan.get("mx_hot")
            else {}
        ),
        "share_experts": plan.get("share_experts", 0),
        "prefill_check": d.get("prefill_check"),
        **({"prefix_check": d["prefix_check"]} if d.get("prefix_check") else {}),
        "pipeline": d.get("pipeline", False),
        "precise_prefill": d.get("precise_prefill", False),
        "stage_warm_ms": r.get("warm", {}).get("stage_ms"),
        **{k: d[k] for k in keys},
        "relay_router": d.get("relay_router", False),
        "group_prefill": d.get("group_prefill", False),
        "lanes": d.get("lanes", False),
        "wide_rows": d.get("wide_rows", False),
        "remember": d.get("remember", False),
        "source_tokens": d.get("source_tokens"),
        "corpus": d.get("corpus"),
        "dense_bits": d.get("dense_bits", 8),
        "head_bits": d.get("head_bits", 8),
        "fused": d.get("fused", False),
        "cold_counts": d.get("cold_counts"),
        "cold_by_block": d.get("cold_by_block"),
        "trials": rows,
        "live_mib": [v["live_mib"] for v in r["devices"]],
        "cpu_including_warmup": r["cpu_including_warmup"],
        "median_each_decode_tps": median(x["each_decode_tps"] for x in rows),
    }


def read(p):
    d = json.loads(p.read_text(encoding="utf-8"))
    return http(d) if "runs" in d else native(d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps([read(p) for p in args.records], indent=2, allow_nan=False))
