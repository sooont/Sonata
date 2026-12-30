"""Assign four-row IQ2 banks from per-device measurements and a co-routing profile."""

import math
import statistics

from source import MANIFEST, require

from sonata.offload import ServiceCurve, place_banks

MODES = ("resident", "stage", "prefetch", "overlap")


def measured(data):
    require(
        data["format"] == "sonata.cold.v1"
        and data["batch"] == 4
        and data["top"] == 10
        and type(data["repeats"]) is int
        and 8 <= data["repeats"] <= 256,
        "wrong four-way timing format",
    )
    points = {name: {} for name in MODES}
    for case in data["cases"]:
        misses, different = case["misses"], case["distinct"]
        require(
            case["equal"] is True
            and set(case["timings"]) == set(MODES)
            and (misses, different) not in points["resident"]
            and different <= misses <= min(40, 4 * different),
            "unchecked or duplicate measurement",
        )
        for name in MODES:
            record = case["timings"][name]
            samples = record["samples_us"]
            require(
                len(samples) == data["repeats"]
                and all(math.isfinite(x) and x > 0 for x in samples)
                and statistics.median(samples) == record["median_us"]
                and sorted(samples)[math.ceil(len(samples) * 0.95) - 1] == record["p95_us"],
                "inconsistent timing statistics",
            )
            points[name][misses, different] = record["median_us"]
    require((40, 40) in points["resident"] and (0, 0) in points["resident"], "incomplete timing")
    # Resident always reads 40 independent expert projections. Use the
    # median of the runs without cross-request reuse as a common baseline.
    resident = statistics.median(t for (m, u), t in points.pop("resident").items() if m == u)
    curves = {name: ServiceCurve(costs, reuse=name == "overlap") for name, costs in points.items()}
    return resident, curves


def fit(profile, stage_groups, timings):
    """Return the retained indices and the transfer strategy in each nonresident bank."""
    require(
        profile["format"] == "sonata.nano.misses.v1"
        and profile["revision"] == MANIFEST["revision"]
        and 0 < profile["samples"] <= 8192,
        "invalid four-stream calibration profile",
    )
    counts = profile["counts"]
    keys = {str(k) for group, _, _ in stage_groups for k in group}
    require(
        keys == set(counts) == set(profile["histogram"])
        and len(keys) == sum(len(group) for group, _, _ in stage_groups)
        and len({sum(row) for row in counts.values()}) == 1,
        "inconsistent placement layers or counts",
    )
    for row in counts.values():
        require(
            len(row) == 512
            and all(type(x) is int and 0 <= x < 10**12 for x in row)
            and sum(row) >= (1 if "observed_on" in profile else profile["samples"] * 40),
            "invalid visit counts",
        )
    chosen, retained = {}, {}
    for layers, worker, budget in stage_groups:
        resident, curves = measured(timings[worker])
        tables = []
        for k in layers:
            row = profile["histogram"][str(k)]
            require(set(row) == {str(i) for i in range(0, 512, 16)}, "unexpected capacity grid")
            tables.append({int(k): v for k, v in row.items()})
        values = place_banks(tables, budget, resident, curves, profile["samples"], 16)
        for k, choice in zip(layers, values, strict=True):
            if choice.entries:
                views = counts[str(k)]
                ids = sorted(range(512), key=views.__getitem__, reverse=True)
                retained[k] = sorted(ids[: 512 - choice.entries])
                chosen[k] = choice.policy
    require(
        sum(512 - len(r) for r in retained.values()) == sum(u for _, _, u in stage_groups),
        "incorrect calibrated residency",
    )
    return retained, chosen
