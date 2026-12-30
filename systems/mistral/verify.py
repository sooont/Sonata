"""Recompute the published summaries from measurements. Standard library only."""

import hashlib
import itertools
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


def check_completion():
    r = read("completion")
    require(
        CATALOG[r["model"]]["decoder"] == "mamba2" and r["slots"] == len(r["rows"]) == 4,
        "Mamba HTTP",
    )
    for row in r["rows"]:
        require(
            0 < row["generated"] <= r["max_new_tokens"]
            and row["seconds"] > 0
            and row["characters"] > 0,
            "completion lengths",
        )
        require(
            row["finish"] == "stop"
            or (row["finish"] == "length" and row["generated"] == r["max_new_tokens"]),
            "completion stop",
        )
    print(
        "Mamba HTTP",
        len(r["rows"]),
        "min rate",
        round(min(x["generated"] / x["seconds"] for x in r["rows"]), 3),
    )


def check_probe(model, result):
    """A completed prompt is evidence of generation. It cannot certify numerical parity."""
    record = CATALOG[model]
    require(
        result["decoder"] == record["decoder"] and sum(result["layers"]) == record["layers"], model
    )
    require(
        len(result["layers"]) == len(result["devices"]) and result["load_s"] > 0,
        model + " placement",
    )
    for r in result["runs"]:
        ids = r["sonata_ids"]
        times = r["seconds"]
        require(
            0 < len(ids) == len(times) <= result["steps"]
            and all(type(i) is int and i >= 0 for i in ids),
            model + " completion",
        )
        require(times[0] > 0 and all(a < b for a, b in itertools.pairwise(times)), model + " clock")
        require(r["ended"] or len(ids) == result["steps"], model + " cap")
        for cache in r["expert_cache"]:
            require(
                0 <= cache["resident"] <= cache["slots"]
                and cache["misses"] >= cache["resident"]
                and cache["source_bytes"] >= 0,
                model + " expert slots",
            )
        print(
            model.split("/")[1],
            result["devices"],
            r["chunk"],
            len(ids),
            "first",
            round(times[0], 3),
            "total",
            round(times[-1], 3),
        )
    if len(result["runs"]) > 1:
        print(
            "chunk choices agree",
            all(r["sonata_ids"] == result["runs"][0]["sonata_ids"] for r in result["runs"]),
        )
    return any(r["characters"] > 0 for r in result["runs"])


def check_images():
    for model, runs in records("images"):
        require(CATALOG[model]["vision_checked"] > 0, model + " image graph")
        for trial in runs:
            a, b = trial["runs"]
            require(
                a["input_ids"] == b["input_ids"] and a["rgb"] != b["rgb"], model + " RGB control"
            )
            require(
                trial["different_outputs"] == (a["sonata_ids"] != b["sonata_ids"]),
                model + " fixture response",
            )
            for r in (a, b):
                require(
                    r["positions"] == len(r["input_ids"])
                    and r["image_tokens"] == r["input_ids"].count(10) > 0
                    and r["sonata_ids"],
                    model + " image tokens",
                )
                if "top1_equal" in r:
                    require(
                        0 <= r["top1_equal"] <= r["positions"]
                        and 0 <= r["mean_abs"] <= r["max_abs"],
                        model + " image comparison",
                    )
            print(
                "image",
                model.split("/")[1],
                a["image_tokens"],
                trial["different_outputs"],
                [r.get("top1_equal") for r in (a, b)],
            )


def check_forecast():
    checked = set()
    for model, trials in records("forecast"):
        require(CATALOG[model]["route"] == "forecast", "forecast ID")
        for trial in trials:
            require(
                trial["reference_commit"] == "a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff",
                "forecast reference",
            )
            require(
                [(r["context"], r["horizon"]) for r in trial["runs"]]
                == [(33, 8), (353, 96), (353, 72), (130, 32), (14, 1056)],
                "forecast cases",
            )
            for r in trial["runs"]:
                require(
                    r["shape"] == [3 if r["horizon"] == 72 else 1, r["horizon"], 21]
                    and r["monotone"],
                    model + " forecast quantiles",
                )
                require(
                    0 <= r["median_max_abs"] <= 1e-5
                    and 0
                    <= r["mean_abs"]
                    <= r["max_abs"]
                    <= (0.01 if r["horizon"] > 1024 else 1e-5),
                    model + " forecast numerical envelope",
                )
            checked.add(model)
            print("forecast", model.split("/")[1], max(r["max_abs"] for r in trial["runs"]))
    require(
        checked == {n for n, r in CATALOG.items() if r["evidence"] == "forecast-run"},
        "forecast evidence",
    )


def check_projection_kernels():
    res = read("kernels")
    cpu = res["cpu_fp4"]
    require(cpu["width"] in (1, 16) and 0 <= cpu["flash_max_abs"] < 2e-5, "CPU FP4")
    require(
        {(row["group"], row["k"]) for row in cpu["runs"]}
        == set(itertools.product((16, 32), (96, 1536, 4096))),
        "CPU FP4 shapes",
    )
    for row in cpu["runs"]:
        require(
            len(row["relative_l2"]) == 9 and all(0 <= v < 3e-6 for v in row["relative_l2"]),
            "CPU FP4 error",
        )
    runs = res["cuda_routed"]["runs"]
    require({r["group"] for r in runs} == {32, 64, 128, 256}, "routed group sizes")
    for run in runs:
        require(
            len(run["errors"]) == 7
            and all(0 <= o["rel_l2"] < 0.008 and o["max_abs"] >= 0 for o in run["errors"]),
            "Varying CUDA routes",
        )
    for bench in res["dispatch"]:
        rows = bench["runs"]
        require(
            len(rows) == 5
            and all(r["equal"] and min(r["baseline_us"], r["dispatch_us"]) > 0 for r in rows),
            "eager routing",
        )
    graph = res["synthetic_graph"]
    for slots in (1, 4):
        for mode in ("routed", "graph"):
            row = graph["runs"][f"{slots}_{mode}"]
            require(
                row["positions"] == slots * (graph["steps"] + 1) and row["changes"] == [],
                "random model graph replay",
            )
            require(0 <= row["mean_tv"] <= row["max_tv"] <= 1, "valid TV")
        verify_replay(graph, slots)
    print("validated CPU FP4, GPU W4, expert dispatch and synthetic graph replay")


def verify_replay(report, slots):
    variants = report["runs"]
    for label in ("eager", "routed", "graph"):
        row = variants[f"{slots}_{label}"]
        times = row["replay_tps_per_lane"]
        require(
            row["slots"] == slots
            and min(times) > 0
            and math.isclose(row["median"], statistics.median(times)),
            "replay rates",
        )
    for key in ("max_abs", "mean_abs", "mean_tv", "max_tv", "changes", "positions"):
        require(
            variants[f"{slots}_routed"][key] == variants[f"{slots}_graph"][key],
            "CUDA replay vs direct",
        )


def check_image_parity():
    for name, runs in records("image_parity"):
        require(CATALOG[name]["vision_checked"] > 0, "vision layout")
        for run in runs:
            rows = run["runs"]
            require(len(rows) == 6 and run["dtype"] == "float32", "image parity scope")
            for row in rows:
                require(
                    row["first_equal"]
                    and row["first"] == row["reference"]
                    and row["first_label"] == row["reference_label"],
                    "image parity",
                )
                require(
                    0 <= row["max_tv"] <= 1e-5
                    and 0 <= row["logit_mean_abs"] <= row["logit_max_abs"] < 1e-3,
                    "image logits",
                )
                require(
                    row["patches"] > 0 and row["patches"] < row["positions"], "image patch count"
                )
            require(
                rows[0]["first_label"] == rows[1]["first_label"] == "White"
                and rows[0]["rgb"] != rows[1]["rgb"],
                "keep both counterexamples",
            )
            require(
                [row["first_label"] for row in rows if row["pattern"] == "circle"]
                == ["Red", "Blue"],
                "circle colors",
            )
            print("image parity", name, len(rows), max(row["max_tv"] for row in rows))


def check_packed_reports(model, runs):
    controls = [
        r for r in runs if r["devices"] == ["cpu"] and r["dtype"] == "float32" and not r["chat"]
    ]
    for packed in (r for r in controls if r["cpu_experts"] == "packed"):
        ref = next(
            r
            for r in controls
            if r["expert_cache_mib"] is not None
            and all(r[k] == packed[k] for k in ("input_ids", "steps", "threads", "torch", "layers"))
        )
        for a, b in zip(ref["runs"], packed["runs"], strict=True):
            require(
                a["chunk"] == b["chunk"] and a["sonata_ids"] == b["sonata_ids"],
                "packed expert output",
            )
            print(
                "packed",
                model.split("/")[1],
                b["chunk"],
                round(a["seconds"][-1] / b["seconds"][-1], 3),
                "x for",
                len(b["seconds"]),
                "tokens",
            )


def check_encodings():
    rows = read("tokenizers")
    require(
        set(rows) == {k for k, v in CATALOG.items() if v["route"] == "text"},
        "text tokenizer coverage",
    )
    tables = json.loads((HERE.parents[1] / "sonata/mistral_memory.json").read_bytes())
    require(set(tables) == set(rows), "planning coverage")
    previous = chat = 0
    for key, row in rows.items():
        model = CATALOG[key]
        dims = tables[key]
        require(
            model["config_sha256"] == row["files"][model["config"]] == dims["config_sha256"],
            key + " config",
        )
        require(
            model["revision"] == row["revision"] and row["source"] in row["files"],
            key + " tokenizer revision",
        )
        require(
            row["valid_ids"]
            and row["eos_in_stops"]
            and 0
            <= row["eos"]
            < row["vocabulary"]
            == row["model_vocabulary"]
            == dims["shape"]["vocab"],
            key + " token range",
        )
        for k in ("raw_equal", "raw_roundtrip", "bytes_roundtrip"):
            require(row[k] == [True] * 4, key + " " + k)
        if "chat_equal" in row:
            require(
                row["chat_equal"] == [True] * 4
                and row["multi_length"] > 0
                and len(row["chat_sha256"]) == 64,
                key + " chat",
            )
            chat += 1
        if "previous_raw_equal" in row:
            require(row["previous_raw_sha256"] != row["raw_sha256"], key + " tokenizer correction")
            previous += row["previous_raw_equal"].count(False)
    require(chat == 46 and previous == 12, "tokenizer regression cases")
    print(
        "tokenizers",
        len(rows),
        "raw tests",
        len(rows) * 4,
        "chat tests",
        chat * 4,
        "multi-turn encodings",
        chat,
    )


def check_results():
    print("catalog", dict(Counter(v["evidence"] for v in CATALOG.values())))
    full = set()
    check_completion()
    check_images()
    check_forecast()
    check_image_parity()
    check_projection_kernels()
    check_encodings()
    for model, runs in records("probes"):
        check_packed_reports(model, runs)
        for r in runs:
            if check_probe(model, r):
                full.add(model)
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
        if CATALOG[r["model"]]["decoder"] == "mistral5-nano":
            full.add(r["model"])
    require(
        full == {k for k, v in CATALOG.items() if v["evidence"] == "generation"},
        "missing generation evidence",
    )


if __name__ == "__main__":
    check_results()
