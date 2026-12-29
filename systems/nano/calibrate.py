"""Build relative path costs from separate, matched timing passes.

Every input should come from the same machine and visible device order.
Only the measured stage spans enter the assignment objective. The file
uses stage indices so that hardware identifiers never need to leave a host.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

from source import MANIFEST, require

FORMAT = "sonata.nano.costs.v1"


def describe(d):
    return {
        "revision": MANIFEST["revision"],
        "batch": d["run"]["steady"][0]["batch"],
        "blocks": d["stages"],
        "dense_bits": d["dense_bits"],
        "head_bits": d["head_bits"],
        "lanes": d["lanes"],
        **({"wide_rows": True} if d.get("wide_rows") else {}),
        "fused": d["fused"],
    }


def calibrate(records):
    groups = {}
    first = None
    for d in records:
        plan = d.get("core_plan") or {}
        require(
            not plan.get("share_experts") and not plan.get("conditional") and not d.get("pipeline"),
            "measure one fixed, complete bank path at a time",
        )
        trace = d["join_trace"]
        medians = {int(i): row["span_ms"] for i, row in trace["block_medians"].items()}
        require(
            len(medians) == 28
            and min(medians) >= 0
            and max(medians) < 40
            and all(math.isfinite(t) and t > 0 for t in medians.values())
            and trace["steps"] >= 1,
            "incomplete or invalid trace",
        )
        require(
            not d["cold_by_block"] and not d["profile_collection"] and d["graphs"],
            "collect costs with resident banks and graph capture",
        )
        spec = describe(d)
        samples = {
            k: d[k] for k in ("capacity", "hot", "remember", "kind", "corpus", "group_prefill")
        }
        rows = d["run"]["steady"]
        item = rows[0]
        samples.update(
            {
                k: item[k]
                for k in ("prompts", "generated", "batch", "context_bucket", "generated_sha256")
            }
        )
        require(
            all(all(row[k] == samples[k] for k in item if k in samples) for row in rows),
            "inconsistent workload or token ids within run",
        )
        match_key = spec, samples, sorted(medians)
        if first is None:
            first = match_key
        require(match_key == first, "mismatched load, precision or generated token ids")
        n = len(d["stages"])
        require(n > 0 and min(d["stages"]) > 0 and sum(d["stages"]) == 40, "bad layer split")
        if d.get("core_plan"):
            paths = d["core_plan"]["assignment"]
        else:
            mode = (
                "early"
                if d["relay_router"]
                else "late"
                if d["relay"]
                else "local"
                if d["asynchronous"]
                else "serial"
            )
            paths = [[(i + int(d["relay"])) % n, mode] for i in range(n)]
        require(sorted(x for x, _ in paths) == list(range(n)), "invalid workers")
        start = 0
        for i, (length, (worker, mode)) in enumerate(zip(d["stages"], paths, strict=True)):
            require(
                mode in (("serial", "local") if i == worker else ("early", "late")),
                "invalid routing mode",
            )
            stop = start + length
            ns = sum(round(1_000_000 * ms) for k, ms in medians.items() if start <= k < stop)
            groups.setdefault((i, worker, mode), []).append(ns)
            start = stop
    if first is None:
        raise ValueError("expected at least one trace")
    return {
        "format": FORMAT,
        "spec": first[0],
        "bucket": first[1]["context_bucket"],
        "workload": first[1]["kind"],
        "costs_ns": [[*k, round(statistics.median(v))] for k, v in sorted(groups.items())],
    }


def load_costs(data, spec, owners):
    require(
        data["format"] == FORMAT and data["spec"] == spec,
        "wrong adapter, device split, precision or concurrency for calibration",
    )
    result = {}
    for i, j, mode, t in data["costs_ns"]:
        require(
            type(i) is int
            and type(j) is int
            and 0 <= i < len(owners)
            and 0 <= j < len(owners)
            and type(t) is int
            and t >= 0
            and mode in (("serial", "local") if i == j else ("early", "late")),
            "invalid costs",
        )
        key = owners[i], owners[j], mode
        require(key not in result, "duplicate calibrated path")
        result[key] = t
    return result


CONDITIONAL = "sonata.nano.conditional.v1"


def conditional(records):
    """Keep the per-layer measurements used for shape-dependent routing."""
    groups = {}
    for record in records:
        groups.setdefault(describe(record)["batch"], []).append(record)
    require(len(groups) >= 2, "a conditional policy needs multiple measured widths")
    spec = None
    rows = []
    common = None
    for n, group in sorted(groups.items()):
        data = calibrate(group)
        check_spec = data["spec"].copy()
        check_spec.pop("batch")
        if spec is not None:
            require(spec == check_spec, "inconsistent model layouts")
        spec = check_spec
        # The same set of placements must have been measured at every width.
        keys = [item[:3] for item in data["costs_ns"]]
        require(common is None or common == keys, "incomplete set of candidate paths")
        common = keys
        for d in group:
            parts = calibrate([d])["costs_ns"]
            samples = d["join_trace"]["block_medians"]
            start = 0
            for i, j, mode, _ in parts:
                stop = start + spec["blocks"][i]
                times = {
                    int(k): round(1e6 * v["span_ms"])
                    for k, v in samples.items()
                    if start <= int(k) < stop
                }
                rows.append([n, i, j, mode, times])
                start = stop
    return {
        "format": CONDITIONAL,
        "spec": spec,
        "widths": sorted(groups),
        "observations": rows,
        "workloads": sorted({d["kind"] for group in groups.values() for d in group}),
    }


def load_conditional(data, spec, owners, stages, blocks, budget, margin, weights=None):
    from sonata import by_shape

    expected = spec.copy()
    batch = expected.pop("batch")
    widths = data["widths"]
    require(
        data["format"] == CONDITIONAL
        and data["spec"] == expected
        and len(widths) > 1
        and sorted(set(widths)) == widths
        and all(type(w) is int and 1 <= w <= batch for w in widths)
        and batch in widths,
        "wrong shape for conditional calibration",
    )
    if weights is None:
        weights = dict.fromkeys(widths, 1)
    require(
        set(weights) == set(widths) and all(type(w) is int and w > 0 for w in weights.values()),
        "use positive weights for every profiled width",
    )
    groups = {}
    for n, i, j, mode, values in data["observations"]:
        require(
            n in widths
            and type(i) is int
            and type(j) is int
            and 0 <= i < len(owners)
            and 0 <= j < len(owners)
            and mode in (("local", "serial") if i == j else ("early", "late")),
            "invalid path",
        )
        keys = {k for k in blocks if stages[i].start <= k < stages[i].stop}
        require(
            len(values) == len(keys)
            and {int(k) for k in values} == keys
            and all(type(t) is int and t > 0 for t in values.values()),
            "invalid measurements",
        )
        for k, t in values.items():
            groups.setdefault((i, j), {}).setdefault(int(k), {}).setdefault(n, {}).setdefault(
                mode, []
            ).append(t)
    costs, rules = {}, {}
    for (i, j), items in groups.items():
        a, b = owners[i], owners[j]
        for cases in items.values():
            require(set(cases) == set(widths), "incomplete shape")
            for w, table in cases.items():
                cases[w] = {k: round(statistics.median(v)) for k, v in table.items()}
        if i == j:
            for mode in ("serial", "local"):
                if all(mode in table for cases in items.values() for table in cases.values()):
                    price = sum(
                        weights[w] * t[mode] for cases in items.values() for w, t in cases.items()
                    )
                    costs[a, b, mode] = round(price / sum(weights.values()))
        else:
            # Use the early path's conservative reservation. It covers both
            # selectors on every block, even if the plan keeps only one.
            policy = by_shape(items, budget, weights=weights, margin_ppm=margin)
            costs[a, b, "early"] = round(
                sum(p.weighted_ns for p in policy.values()) / sum(weights.values())
            )
            rules[a, b] = policy
    return costs, rules


def main(args=None):
    p = argparse.ArgumentParser(prog="sonata calibrate", description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument(
        "--conditional", action="store_true", help="keep block spans for multiple batch widths"
    )
    o = p.parse_args(args)
    collect = conditional if o.conditional else calibrate
    data = collect(json.loads(f.read_text(encoding="utf-8")) for f in o.traces)
    with o.output.open("x", encoding="ascii", newline="\n") as f:
        print(json.dumps(data, allow_nan=False, indent=2), file=f)
    print(json.dumps({k: v for k, v in data.items() if k != "observations"}))


if __name__ == "__main__":
    main()
