"""Cross-check the published benchmark files with only the standard library.

Portable records retain stream timestamps. Native and HTTP run summaries
retain rounded metrics. The checker cannot reconstruct missing timing traces.
"""

import hashlib
import json
import math
import statistics
from pathlib import Path

from bench_portable import reduce_trial, summary
from paired import validate
from report import median
from source import require

ROOT = Path(__file__).resolve().parent / "data"


def distinct(pairs):
    result = {}
    for name, value in pairs:
        require(name not in result, "repeated JSON key")
        result[name] = value
    return result


def read(name):
    data = json.loads((ROOT / name).read_bytes(), object_pairs_hook=distinct)
    json.dumps(data, allow_nan=False)
    return data


def portable(d, prompts):
    n = d["clients"]
    require(d["format"] == "sonata.sse.v1" and n in (1, 4) and d["runs"], "bad workload")
    count = n * len(d["runs"]) if d["kind"] == "daily" else n
    raw = json.dumps(prompts[d["kind"]][:count], ensure_ascii=False).encode("utf-8")
    require(d["prompts_sha256"] == hashlib.sha256(raw).hexdigest(), "wrong prompt set")
    for i, run in enumerate(d["runs"]):
        rows = run["rows"]
        require(len(rows) == n and run == reduce_trial(rows), "wrong portable timing")
        for j, r in enumerate(rows):
            require(
                r["finish"] in ("length", "stop")
                and 0 < r["completion"] <= d["limit"]
                and r["prompt"] > 0
                and r["pieces"] > 0
                and r["seed"] == 770 + 4 * i + j
                and r["first_piece_s"] == r["first"] - r["sent"]
                and r["body_s"]
                == (None if r["first_body"] is None else r["first_body"] - r["sent"]),
                "invalid stream accounting",
            )
    require(d["summary"] == summary(d["runs"]), "wrong portable medians")
    return n * len(d["runs"])


def http(d):
    trials = d["trials"]
    for r in trials:
        common = r["peak"] == 4 and r["overlap_s"] > 0
        visible = r["after_all_bodies_s"] > 0
        require(
            0 <= r["after_all_bodies_s"] <= r["overlap_s"]
            and (not visible or r["visible"] == 4)
            and r["visible"] == sum(t is not None for t in r["first_content_s"])
            and len(r["completion"]) == len(r["e2e_tps"]) == 4
            and all(1 < n <= d["limit"] for n in r["completion"])
            and all(t > 0 for t in r["e2e_tps"]),
            "inconsistent HTTP workload",
        )
        require(r["passed"] == (common and min(r["overlap_tps"]) >= 100), "wrong decode pass")
        if "body_n" in r:
            for i, n in enumerate(r["body_n"]):
                total = r["completion"][i]
                require(
                    type(n) is int
                    and 0 <= n <= total
                    and 0 <= r["thinking_n"][i] <= total - n
                    and 0 <= r["cache_n"][i] < r["prompt"][i]
                    and abs(n * r["e2e_tps"][i] / total - r["body_e2e_tps"][i]) < 1.1e-5,
                    "invalid cached, visible or reasoning token counts",
                )
                if "turn" in d:
                    require((r["cache_n"][i] > 0) == (d["turn"] == "follow"), "wrong prefix hit")
        hit = common and min(r["e2e_tps"]) >= 100
        require(
            r["all_four_e2e_100"] == hit
            and r["all_four_e2e_100_with_body_overlap"] == (hit and visible),
            "wrong end-to-end pass",
        )
    for k, values in d["median"].items():
        require(len(values) == 4, "invalid client count")
        for i, m in enumerate(values):
            expected = median(r[k][i] for r in trials)
            require(
                m == expected
                or (m is not None and expected is not None and abs(m - expected) < 1.1e-5),
                "incorrect per-client median",
            )


def native(d):
    rows = d["trials"]
    if "prefix_check" in d:
        c = d["prefix_check"]
        require(
            c["full_logits_equal"] is True
            and c["host_bytes"] == d["batch"] * 2 * 32 * (3 * 16896 + 24 * 64 * 128) * 4
            and c["logits_checked"] == 262144 * c["predictions"]
            and len(c["cached_n"]) == d["batch"]
            and all(k > 0 and k % c["chunk"] == 0 for k in c["cached_n"])
            and min(c["restored_s"], c["cold_s"]) > 0,
            "invalid prefix verification",
        )
    require(
        sum(d["stages"]) == 40 and not any(p.get("bind_errors") for p in d["cpu_including_warmup"]),
        "bad native layout or affinity",
    )
    for x in rows:
        n = d["batch"]
        t = x["decode_s"]
        rate = x["each_decode_tps"]
        steps = x["steps"]
        require(
            rate > 0 and t > 0 and x["prefill_all_s"] > 0 and len(x["prompts"]) == n,
            "invalid native trial",
        )
        # Propagate the maximum absolute error of two factors rounded to 5 places.
        require(abs(t * rate - (steps - 1)) <= (t + rate + 1) * 5.1e-6, "bad native rate")
        require(
            math.isclose(n * rate, x["batch_decode_tps"], abs_tol=(n + 1) * 5.1e-6),
            "bad total rate",
        )
        duration = t + x["prefill_all_s"]
        total = x["batch_e2e_tps"]
        require(
            abs(total * duration - n * steps) < (duration + 2 * total + 1) * 5.1e-6,
            "bad end-to-end rate",
        )
    require(
        abs(statistics.median(x["each_decode_tps"] for x in rows) - d["median_each_decode_tps"])
        < 1.1e-5,
        "bad native median",
    )


def precision(calibration, held):
    """Check aggregate losses, rank permutations and exact per-stage budgets."""
    # Also works directly from the source checkout without an installation.
    import sys

    sys.path.insert(0, str(ROOT.parents[2]))
    from sonata.precision import allocate_widths

    methods = ("frequency", "energy", "greedy")
    widths = [0, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256]
    settings = calibration["settings"]
    fmt = "sonata.nano.precision.v1"
    require(
        (calibration["format"], held["format"]) == (fmt, fmt + ".evaluation")
        and calibration["kind"] == held["trained_on"] != held["kind"]
        and settings == held["settings"]
        and settings["revision"] == read("../source.json")["revision"]
        and settings["archive"] == "IQ2_XXS"
        and settings["reference"] == "MXFP4",
        "wrong calibration settings",
    )
    counts = calibration["counts"]
    layers = sorted(counts, key=int)
    groups = [[k for k in layers if int(k) // 20 == stage] for stage in range(2)]
    require(len(layers) == 28 and sum(map(len, groups)) == 28 and all(groups), "wrong stages")
    for k, values in counts.items():
        require(
            len(values) == 512 and all(type(v) is int and v >= 0 for v in values) and sum(values),
            "bad visit counts",
        )
        for m in methods:
            ids = calibration["orders"][m][k]
            require(
                all(type(i) is int for i in ids) and sorted(ids) == list(range(512)),
                "bad upgrade order",
            )
            if m == "frequency":
                require(
                    ids == sorted(range(512), key=values.__getitem__, reverse=True),
                    "unexpected frequency ranking",
                )
    require(len({sum(v) for v in counts.values()}) == 1, "inconsistent trace lengths")
    for record in (calibration, held):
        score = record["score"]
        detail = score["by_layer"]
        total = score["initial"]
        require(
            sorted(detail, key=int) == layers
            and score["widths"] == widths
            and math.isclose(total, math.fsum(t["initial"] for t in detail.values())),
            "inconsistent local losses",
        )
        for m in methods:
            for row in detail.values():
                require(
                    row["initial"] > 0
                    and math.isclose(row[m][0], row["initial"])
                    and len(row[m]) == len(widths)
                    and all(math.isfinite(x) and x >= 0 for x in row[m]),
                    "bad layer losses",
                )
            summary = score["residual_fraction"][m]
            require(
                len(summary) == len(widths)
                and all(
                    math.isclose(t, math.fsum(r[m][i] for r in detail.values()) / total)
                    for i, t in enumerate(summary)
                ),
                "inconsistent residual fractions",
            )
    results = {}
    train, test = (r["score"]["by_layer"] for r in (calibration, held))
    for m in methods:
        for alloc in (False, True):
            plan = {}
            for group in groups:
                curves = [
                    dict(zip(widths, (v / train[k]["initial"] for v in train[k][m]), strict=True))
                    for k in group
                ]
                budget = 32 * len(group)
                selected = allocate_widths(curves, budget) if alloc else [32] * len(group)
                require(sum(selected) == budget, "stage budget changed")
                plan.update(zip(group, selected, strict=True))

            def fractions(rows, plan=plan, m=m):
                errors = [rows[k][m][widths.index(plan[k])] for k in layers]
                mass = [rows[k]["initial"] for k in layers]
                return (
                    statistics.mean(e / s for e, s in zip(errors, mass, strict=True)),
                    math.fsum(errors) / math.fsum(mass),
                )

            results[m, alloc] = plan, fractions(train), fractions(test)
    return results


def main():
    prompts = read("prompts.json")
    cases = read("runs.json")
    for name, d in cases.items():
        try:
            require(d["type"] in ("http", "native") and d["trials"], "unknown trial")
            (http if d["type"] == "http" else native)(d)
            if d.get("set") == "daily":
                count = 4 * len(d["trials"])
                questions = prompts["daily"][:count]
                raw = json.dumps(questions, ensure_ascii=False).encode("utf-8")
                require(
                    len(set(questions)) == count
                    and hashlib.sha256(raw).hexdigest() == d["prompts_sha256"],
                    "wrong set of daily prompts",
                )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid record {name}") from exc
    print("Run summaries", len(cases))
    fitted = read("precision.json")
    results = precision(fitted, read("precision_holdout.json"))
    for (method, varying), (_, train, held) in results.items():
        print("Residual", method, "allocated" if varying else "fixed", train, held)
    for name, run in cases.items():
        if run.get("type") != "native" or not run.get("mx_hot"):
            continue
        n = run["mx_hot"]
        method = run["mx_ranking"]
        counts = fitted["counts"]
        widths = run.get("mx_widths", dict.fromkeys(counts, n))
        if "mx_widths" in run and n == 32:
            require(widths == results[method, True][0], f"wrong widths in {name}")
        seen = sum(sum(row) for row in counts.values())
        hits = sum(
            sum(row[i] for i in fitted["orders"][method][k][: widths[k]])
            for k, row in counts.items()
        )
        require(
            sum(widths.values()) == 28 * n
            and run["mx_additional_bytes"] == 28 * n * 1720320
            and math.isclose(hits / seen, run["mx_profile_mass"]),
            f"wrong byte count or coverage in {name}",
        )
    seen = set()
    requests = 0
    for filename in ("portable.json", "portable_io.json"):
        for name, pair in read(filename).items():
            require(name not in seen, "duplicate server name")
            seen.add(name)
            for key, n in (("single", 1), ("four", 4)):
                d = pair[key]
                require(d["clients"] == n, "bad stream count")
                requests += portable(d, prompts)
            s = pair["four"]["summary"]
            print(
                name,
                round(s["median_slowest_tps"], 2),
                "token/s",
                s["body_overlapped"],
                "trials with overlapping bodies",
            )
    for name, d in read("portable_daily.json").items():
        require(
            d["kind"] == "daily"
            and d["effort"] == "low"
            and d["requested_budget"] is None
            and d["clients"] == 4
            and d["limit"] == 2048
            and len(d["runs"]) == 8,
            "different daily workload",
        )
        requests += portable(d, prompts)
        hits = sum(
            trial["all_four_e2e_100"] and (trial["body_overlap_s"] or 0) > 0 for trial in d["runs"]
        )
        print("Daily", name, round(d["summary"]["median_slowest_tps"], 2), hits, "passes")
    verification = read("window.json")
    for record in verification["uncapped"]:
        require(record["requested_budget"] == -1, "expected uncapped thinking")
        requests += portable(record, prompts)
    print("Portable requests", requests)
    scores = len(validate(verification["numeric"]))
    require(len(verification["prompt_lengths_in_sample_order"]) == 1319, "missing lengths")
    for filename in ("numeric.json", "full_numeric.json"):
        for record in read(filename):
            scores += len(validate(record))
    print("Scored observations", scores)


if __name__ == "__main__":
    main()
