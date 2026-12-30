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


def cold(cases):
    """Recreate the host placement from counts, co-routing histograms and timings."""
    from cold_fit import fit

    profiles = [
        read(name)
        for name in ("cohorts.json", "cohorts_calibration.json", "cohorts_evaluation.json")
    ]
    timing = read("cold_timings.json")
    profile = profiles[0]
    require(
        all(p["counts"] == profile["counts"] and p["kind"] == profile["kind"] for p in profiles)
        and [p.get("observed_on", p["kind"]) for p in profiles] == ["fresh", "stagger", "chat"]
        and profile["counts"] == read("precision.json")["counts"]
        and len(timing) == 2,
        "different calibration input",
    )
    keys = sorted(map(int, profile["counts"]))
    for profile in profiles:
        for k in keys:
            for width, bins in profile["histogram"][str(k)].items():
                require(
                    all(0 <= u <= m <= min(4 * u, 40) for m, u, _ in bins)
                    and sum(n for _, _, n in bins) == profile["samples"]
                    and 0 <= int(width) < 512,
                    "invalid joint miss histogram",
                )
    profile = read("route_profile.json")
    pilot = read("route_pilot.json")
    texts = read("route_prompts.json")
    daily = read("prompts.json")["daily"]
    transfer = read("transfer_prompts.json")["daily"]
    corpus = [*texts["rank"], *texts["validate"], *daily, *transfer]
    require(
        [len(x) for x in (texts["rank"], texts["validate"], daily)] == [48, 16, 32]
        and len({t.strip() for t in corpus}) == len(corpus) == 128
        and profile["kind"] == "route_rank"
        and profile["observed_on"] == "route_validation"
        and pilot["kind"] == "daily",
        "route calibration and test prompts must be disjoint",
    )
    for label in ("rank", "validate"):
        split = profile["splits"][label]
        data = json.dumps(texts[label], ensure_ascii=False).encode()
        require(
            hashlib.sha256(data).hexdigest() == split["prompts_sha256"]
            and len(split["steps"]) * 4 == len(texts[label])
            and all(type(x) is int and 0 < x <= 512 for x in split["steps"]),
            "calibration prompts or step counts changed",
        )
    total = sum(profile["splits"]["rank"]["steps"])
    require(
        all(sum(a) == 40 * total for a in profile["counts"].values())
        and profile["samples"] == sum(profile["splits"]["validate"]["steps"]),
        "wrong route sample counts",
    )
    joint = read("route_joint.json")
    require(
        joint["kind"] == "route_joint_rank"
        and joint["observed_on"] == "route_joint_validation"
        and joint["samples"] == profile["samples"],
        "joint route profile mismatch",
    )
    for label in ("rank", "validate"):
        split = joint["splits"][label]
        baseline = profile["splits"][label]
        counts = joint["prefill"][label]
        require(
            all(split[k] == v for k, v in baseline.items())
            and set(counts) == set(profile["counts"])
            and split["prefill_tokens"] > 0
            and all(
                len(row) == 512
                and all(type(v) is int and v >= 0 for v in row)
                and sum(row) == split["prefill_tokens"] * 10
                for row in counts.values()
            ),
            "incorrect prefill visit counts",
        )
    for k, row in profile["counts"].items():
        require(
            joint["counts"][k]
            == [a + b for a, b in zip(row, joint["prefill"]["rank"][k], strict=True)],
            "joint ranking may use only rank prompts",
        )
    sources = {
        "fresh": profiles[0],
        "stagger": profiles[1],
        "route_validation": profile,
        "route_joint_validation": joint,
    }

    def placement(source, counts):
        groups = [
            ([k for k in keys if k // 20 == stage], 1 - stage, counts[1 - stage])
            for stage in range(2)
        ]
        return fit(source, groups, timing)

    for name, item in cases.items():
        if not item.get("transfer_modes"):
            continue
        require(
            item["batch"] == 4
            and item["phase_offload"] != item["mapped"]
            and item["kind"] == "chat"
            and item["stages"] == [20, 20]
            and item["core_assignment"] == [[1, "early"], [0, "early"]],
            "unexpected calibration target",
        )
        workload = item.get("miss_workload", "fresh")
        require(workload in sources, "invalid split")
        indices, modes = placement(sources[workload], item["cold_counts"])
        require(
            {str(k): 512 - len(v) for k, v in indices.items()} == item["cold_by_block"]
            and {str(k): v for k, v in modes.items()} == item["transfer_modes"],
            f"incorrect placement in {name}",
        )
        if name in ("c69gpu", "c69phase") or item.get("skip_pad_experts"):
            ref = cases["basehot64"]["trials"][0]
            require(
                all(
                    row["generated_sha256"] == ref["generated_sha256"]
                    and row["steps"] == ref["steps"]
                    and row["prompts"] == ref["prompts"]
                    for row in item["trials"]
                ),
                "a fixed-work trial changed",
            )
        if item.get("skip_pad_experts"):
            check = item["prefill_check"]
            require(
                check["masked_logits_equal"]
                and check["all_pad_logits_equal"]
                and (not item.get("overlap_prompts") or check["overlap_logits_equal"]),
                "prompt graph changed logits",
            )
        if item.get("skip_idle_experts"):
            require(item["prefill_check"]["idle_patterns_equal"] == 5, "missing idle replay")
        if item.get("stream_prompts"):
            require(item["prefill_check"]["release_equal"], "missing prompt release check")
        print("Timed placement", name, sum(item["cold_counts"]), len(modes), "banks")

    sources["daily"] = pilot  # Four test prompts were used in this exploratory fit.
    records = read("offload_daily.json")
    fitted = {}
    digests = [
        hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
        for texts in (daily, transfer)
    ]
    for name, record in records.items():
        http(record)
        holdout = name.startswith("holdout")
        control = records["holdout_resident" if holdout else "resident"]
        daily_report(record, control["trials"], digests[int(holdout)])
        conf = record["configuration"]
        budget, key = conf["each"], conf["miss_workload"]
        if budget:
            if (key, budget) not in fitted:
                _, modes = placement(sources[key], [budget, budget])
                fitted[key, budget] = {str(k): v for k, v in modes.items()}
            require(conf["transfer_modes"] == fitted[key, budget], "incorrect transfer policy")
        else:
            require(not conf["transfer_modes"] and not key, "expected resident placement")
    print("Offload reports", len(records), "with", len(records) * 32, "requests")


def daily_report(record, original, digest):
    from offload_report import summary as offload_summary

    conf = record["configuration"]
    phase = conf["strategy"] == "phase"
    require(
        record["set"] == "daily"
        and record["prompts_sha256"] == digest
        and len(record["trials"]) == 8
        and record["limit"] == 2048
        and not record["fixed"]
        and not record["pinned"]
        and not record["delays"]
        and (conf["strategy"] == "resident") == (conf["each"] == 0)
        and conf["strategy"] in ("resident", "phase", "mapped")
        and len(conf["live_mib"]) == 2
        and min(conf["live_mib"]) > 0
        and conf["host_threads"] == ([18, 18] if phase else [])
        and 8 <= conf["window"] <= 256
        and not conf["reuse_cold"]
        and (not conf["stream_prompts"] or conf["overlap_prompts"])
        and record["summary"] == offload_summary(record),
        "inconsistent daily benchmark",
    )
    if conf["counters"]:
        require(
            phase
            and len(conf["counters"]) == 2
            and all(
                c["calls"] > 0 and c["cold"] >= 0 and c["bind_errors"] == 0
                for c in conf["counters"]
            ),
            "invalid CPU expert counters",
        )
    for i, row in enumerate(record["trials"]):
        require(
            row["prompt"] == original[i]["prompt"]
            and row["peak"] == 4
            and row["seeds"] == list(range(770 + 4 * i, 774 + 4 * i))
            and row["cache_n"] == [0] * 4
            and row["effective_budget"] == [256] * 4
            and row["finish"] == ["stop"] * 4
            and row["after_all_bodies_s"] > 0,
            "not the same concurrent, cold-prefix workload",
        )
        require(len(row["elapsed_s"]) == 4, "incomplete durations")
        for j, seconds in enumerate(row["elapsed_s"]):
            require(
                0 < row["ttft_s"][j] <= row["first_content_s"][j] < seconds
                and abs(row["completion"][j] / seconds - row["e2e_tps"][j]) < 5.1e-6
                and 0 < row["p95_gap_ms"][j] <= row["maximum_gap_ms"][j],
                "inconsistent duration or token rate",
            )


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
    cold(cases)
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
