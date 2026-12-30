"""Recompute the published summaries from measurements. Standard library only."""

import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from long_prompts import workloads

HERE = Path(__file__).resolve().parent
NANO = HERE.parent / "nano"
CATALOG = {
    row["id"]: row
    for row in json.loads((HERE.parents[1] / "sonata/mistral_models.json").read_bytes())
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((HERE / "data" / (name + ".json")).read_bytes())


def records(name):
    for model, entry in read(name).items():
        require(CATALOG[model]["revision"] == entry["revision"], model)
        yield model, entry["runs"]


def check_http(name, entry):
    model = entry["model"]
    require(
        CATALOG[model]["revision"] == entry["revision"]
        and CATALOG[model]["evidence"] == "generation",
        name,
    )
    groups = []
    for dataset in entry["sets"]:
        kind = dataset["source"]
        questions = (
            workloads(NANO)
            if kind == "code"
            else json.loads((NANO / "data" / (kind + ".json")).read_bytes())
        )["daily"]
        count = 4 * len(dataset["batches"])
        blob = json.dumps(questions[:count], ensure_ascii=False).encode()
        require(hashlib.sha256(blob).hexdigest() == dataset["sha256"], name + " input hash")
        for j, b in enumerate(dataset["batches"]):
            rows = b["rows"]
            peak = b["peak"] == 4 and b["overlap_valid"] and b["overlap_s"] > 0
            require(sorted(r["client"] for r in rows) == list(range(4)), name + " clients")
            for r in rows:
                t = r["end"] - r["sent"]
                n = r["completion"]
                require(r["seed"] == 770 + 4 * j + r["client"], name + " seed")
                require(
                    0 < r["ttft_s"] <= t and 0 < r["body_n"] <= n <= dataset["limit"],
                    name + " lengths",
                )
                require(0 < r["prompt"] and r["prompt"] + n <= entry["capacity"], name + " context")
                require(
                    r["body_n"] + r["thinking_n"] <= n and r["finish"] in ("stop", "length"),
                    name + " accounting",
                )
                require(r["finish"] != "length" or n == dataset["limit"], name + " cap")
                decode = (n - r["initial_count"]) / (r["last"] - r["ttft_s"] - r["sent"])
                for v, k in (
                    (r["body_n"] / t, "body_e2e_tps"),
                    (n / t, "e2e_tps"),
                    (decode, "decode_tps"),
                ):
                    require(math.isclose(v, r[k], rel_tol=1e-7), name + " " + k)
            groups.append((peak, rows))
    rates = [min(r["body_e2e_tps"] for r in rows) for _, rows in groups]
    passes = sum(active and v >= 100 for (active, _), v in zip(groups, rates, strict=True))
    clean = sum(
        active and v >= 100 and all(r["finish"] == "stop" for r in rows)
        for (active, rows), v in zip(groups, rates, strict=True)
    )
    service = [min(r["e2e_tps"] for r in rows) for _, rows in groups]
    ttft = statistics.median(r["ttft_s"] for _, rows in groups for r in rows)
    capped = sum(r["finish"] == "length" for _, rows in groups for r in rows)
    print(
        f"{name:22} {passes:2}/{len(rates):2}  body {statistics.median(rates):6.2f}  min {min(rates):6.2f}  all {statistics.median(service):6.2f}  TTFT {1000 * ttft:7.2f} ms  capped {capped}/{len(rates) * 4}  all stopped at target {clean}/{len(rates)}"
    )


def check_results():
    print("catalog", dict(Counter(v["evidence"] for v in CATALOG.values())))
    full = set()
    for model, runs in records("parity"):
        for trial in runs:
            matched = trial["reference_ids"] == trial["sonata_ids"]
            require(
                trial["greedy_equal"] == matched and len(trial["reference_ids"]) == trial["steps"],
                model,
            )
            require(
                0 <= trial["teacher_forced_top1"] <= trial["steps"] and 0 <= trial["max_tv"] <= 1,
                model,
            )
            require(sum(trial["layers"]) == CATALOG[model]["layers"], model + " layers")
            if matched and trial["teacher_forced_top1"] == trial["steps"]:
                full.add(model)
            print(
                model.split("/")[1],
                trial["dtype"],
                trial["layers"],
                trial["teacher_forced_top1"],
                trial["steps"],
                matched,
            )
    for model, runs in records("batch"):
        for r in runs:
            for mode in ["batch", "graph"]:
                require(
                    r[mode]["masked_storage_equal"] and r[mode]["positions"] == 4 * r["tokens"],
                    model + " masked output",
                )
                print(r["dtype"], mode, len(r[mode]["changes"]), "changes in", r[mode]["positions"])
    for model, runs in records("cuda"):
        for r in runs:
            for micro in r.get("micro", []):
                times = []
                for mode in ("baseline", "split"):
                    require(micro[mode + "_max_abs"] <= 0.01, model + " CUDA error")
                    raw = micro[mode + "_us"]
                    require(len(raw) == 15 and min(raw) > 0, model + " CUDA timing")
                    times.append(round(statistics.median(raw), 3))
                print("KV capacity", micro["capacity"], "baseline, split us", times)
            slots = r["slots"]
            require(
                slots["masked_storage_equal"] and slots["positions"] == 4 * slots["tokens"],
                model + " slot replay",
            )
            for row in slots["changes"]:
                require(
                    0 <= row["lane"] < 4
                    and 1 <= row["step"] <= slots["tokens"]
                    and row["actual"] != row["reference"],
                    model + " top choice",
                )
            print(
                model.split("/")[1],
                "split",
                len(slots["changes"]),
                "changes in",
                slots["positions"],
            )
    for model, runs in records("offline"):
        for key, record in runs.items():
            rates = []
            for trial in record["runs"]:
                require(len(trial["rows"]) == 4, model)
                for row in trial["rows"]:
                    require(
                        math.isclose(row["tokens"] / row["elapsed"], row["tps"]), model + " rate"
                    )
                rates.append(min(row["tps"] for row in trial["rows"]))
            print(key, round(statistics.median(rates), 2))
    for model, runs in records("w4"):
        for result in runs:
            for variant in result["runs"]:
                rows = variant["rows"]
                totals = {k: sum(x[k] for x in rows) for k in rows[0]}
                n = totals["tokens"]
                stats = variant["summary"]
                require(
                    len(rows) == result["documents"] and n == stats["tokens"], model + " corpus"
                )
                checks = {
                    "agreement": totals["same"] / n,
                    "perplexity_ref": math.exp(totals["nll_ref"] / n),
                    "perplexity_w4": math.exp(totals["nll_w4"] / n),
                    "kl": totals["kl"] / n,
                    "tv": totals["tv"] / n,
                }
                require(
                    all(math.isclose(v, stats[k]) for k, v in checks.items()), model + " W4 metrics"
                )
                print("W4", variant["group"], n, stats["same"], round(stats["perplexity_w4"], 3))
    slices = read("nvfp4")["runs"]
    for r in slices:
        require(
            CATALOG[r["id"]]["weights"] == "nvfp4-expand"
            and math.prod(r["shape"]) == r["values"]
            and r["mismatches"] == r["max_abs"] == 0,
            "NVFP4 slices",
        )
    print("NVFP4 sampled weights", sum(r["values"] for r in slices))
    for model, runs in records("experts"):
        for key, rec in runs.items():
            for row in rec["measurements"]:
                require(
                    math.isclose(statistics.median(row["times_ms"]), row["median_ms"]),
                    model + " expert times",
                )
                if isinstance(row["slots"], int):
                    end = row["end"]
                    require(
                        end["resident"] <= row["slots"] and row["max_abs"] == 0, model + " cache"
                    )
                    require(
                        math.isclose(
                            end["misses"] * rec["expert_mib"], end["source_bytes"] / 2**20
                        ),
                        model + " transfers",
                    )
                    warm = row["cold_start"]
                    calls = sum(
                        len({v for token in batch for v in token}) for batch in rec["routes"]
                    )
                    require(
                        calls == sum(end[k] - warm[k] for k in ("hits", "misses")),
                        key + " cache counts",
                    )
            print("expert layer", key, [round(x["median_ms"], 2) for x in rec["measurements"]])
        require(runs["in_order"]["routes"] == runs["hits_first"]["routes"], "control routes")
    for name, r in read("http").items():
        check_http(name, r)
        if CATALOG[r["model"]]["route"] == "nano":
            full.add(r["model"])
    require(
        full == {k for k, v in CATALOG.items() if v["evidence"] == "generation"},
        "missing generation evidence",
    )


if __name__ == "__main__":
    check_results()
