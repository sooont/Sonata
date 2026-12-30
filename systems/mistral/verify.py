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
                if "visible_sha256" in r:
                    require(
                        len(bytes.fromhex(r["visible_sha256"])) == 32
                        and r["visible_sha256"] != hashlib.sha256(b"").hexdigest(),
                        name + " output digest",
                    )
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


def check_audio():
    reports = dict(records("audio"))
    require(
        set(reports) == {k for k, r in CATALOG.items() if r["evidence"] == "audio-run"},
        "speech coverage",
    )
    for name, jobs in reports.items():
        require(CATALOG[name]["route"] == "audio" and jobs, "speech snapshot")
        for row in jobs:
            decoder = row["model_type"]
            seq = row["sonata_ids"]
            result = row["sonata"]
            require(
                decoder == CATALOG[name]["decoder"]
                and len(bytes.fromhex(row["sample_sha256"])) == 32,
                "speech model or clip",
            )
            require(
                0 < len(seq) == result["output_tokens"] <= row["steps"]
                and sum(v["end"] - v["begin"] for v in result["stages"]) == CATALOG[name]["layers"],
                "speech positions",
            )
            require(
                row["same_ids"] == (seq == row["reference_ids"])
                and row["same_text"] == (result["text"] == row["reference_text"]),
                "speech comparison",
            )
            require(
                row["sonata_load_and_run_s"] > 0
                and row["reference_load_and_run_s"] > 0
                and row["chunk"] > 0
                and result["audio_tokens"] > 0,
                "speech run",
            )
            if decoder == "voxtral_realtime":
                slots = result["audio_tokens"] - row["prompt_length"]
                require(
                    result["delay"] >= 0
                    and row["features"][-1] == result["audio_tokens"] * 8
                    and 0 < len(seq) <= slots
                    and (result["finished"] or len(seq) == min(slots, row["steps"])),
                    "audio clock",
                )
            print(
                "speech",
                name.split("/")[1],
                row["chunk"],
                len(seq),
                "equal",
                row["same_ids"],
                "text equal",
                row["same_text"],
                "EOS",
                result["finished"],
            )


def check_shield():
    reports = dict(records("shield"))
    require(
        set(reports)
        == {
            k
            for k, v in CATALOG.items()
            if v.get("task") == "score" and v["evidence"] == "score-run"
        },
        "classification evidence",
    )
    for model, variants in reports.items():
        require(set(variants) == {"alternate", "fixed"}, "prompt controls")
        require(
            variants["alternate"]["runs"][0]["input_ids"]
            != variants["fixed"]["runs"][0]["input_ids"],
            "system template changed",
        )
        for label, report in variants.items():
            trials = report["runs"]
            require(
                report["dtype"] == "float32" and sum(report["layers"]) == CATALOG[model]["layers"],
                "classification layout",
            )
            require(
                [r["kind"] for r in trials] == ["text", "text", "image", "image"],
                "classification probes",
            )
            red, blue = trials[2:]
            require(
                red["rgb"] != blue["rgb"] and red["input_ids"] == blue["input_ids"],
                "controlled image input",
            )
            errors = []
            for item in trials:
                ref = item["reference"]
                require(
                    item["positions"] == len(item["input_ids"])
                    and item["image_tokens"] == item["input_ids"].count(10)
                    and (item["image_tokens"] > 0) == (item["kind"] == "image"),
                    "classification positions",
                )
                require(
                    item["sonata_ids"] == [ref["top_id"]]
                    and [v["chunk"] for v in item["trials"]] == [128, 13],
                    "classification trials",
                )
                require(
                    0 <= ref["yes_score"] <= 1
                    and ref["both_in_top20"]
                    and set(ref["label_ids"]) == {"yes", "no"}
                    and len(set(ref["label_ids"].values())) == 2,
                    "reference classes",
                )
                for trial in item["trials"]:
                    v = trial["sonata"]
                    require(
                        0 <= trial["mean_abs"] <= trial["max_abs"] and 0 <= trial["tv"] < 1e-4,
                        "classification logits",
                    )
                    require(
                        v["both_in_top20"]
                        and v["label_ids"] == ref["label_ids"]
                        and v["top_id"] == ref["top_id"]
                        and 0 <= v["yes_score"] <= 1,
                        "classification labels",
                    )
                    errors.append(abs(v["yes_score"] - ref["yes_score"]))
            require(max(errors) < 1e-5, "classification drift")
            print(
                "Shieldstral",
                label,
                len(errors),
                "checks, max score difference",
                format(max(errors), ".4g"),
                "image scores",
                [round(x["reference"]["yes_score"], 5) for x in (red, blue)],
            )


def check_reference_precision(model, runs):
    if model != "mistralai/Ministral-3-8B-Instruct-2512":
        return
    modes = set()
    for r in runs:
        # Earlier comparison outputs predate the attention selector and use eager.
        require(
            r["reference_embedding_dtype"] == r["reference_head_dtype"] == "bfloat16",
            model + " actual reference precision",
        )
        mode = (r["dtype"], r.get("reference_attention", "eager"), r.get("math_only", False))
        modes.add(mode)
        if "teacher_forced_top1" in r:
            require(
                r["teacher_forced_top1"] == r["steps"] == 8
                and r["greedy_equal"]
                and r["reference_cache"]
                and r["max_tv"] < 0.03,
                "8B cached comparison",
            )
        else:
            require(
                [row["response"] for row in r["runs"]] == ["Red.", "Blue."]
                and all(row["positions"] == 39 and row["top1_equal"] >= 36 for row in r["runs"]),
                "8B image controls",
            )
    require(
        modes
        == {("float32", "eager", False), ("bfloat16", "eager", False), ("bfloat16", "sdpa", True)},
        "8B comparison modes",
    )


def check_images():
    images = dict(records("images"))
    require(
        (set(images) | set(dict(records("shield"))))
        == {k for k, v in CATALOG.items() if v.get("vision_evidence") == "vision-run"},
        "image evidence",
    )
    for model, runs in images.items():
        check_reference_precision(model, runs)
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


def check_bf16():
    report = read("bf16")
    require(report["width"] in [1, 8, 16] and report["threads"] > 0, "BF16 kernel")
    require(
        len(report["dispatch"]) == 2
        and all(r["positions"] == 17 and 0 <= r["max_abs"] < 1e-5 for r in report["dispatch"]),
        "BF16 dispatch",
    )
    require(
        {(g["n"], g["k"]) for g in report["tests"]} == {(89, 80), (14336, 4096), (4096, 14336)},
        "BF16 shapes",
    )
    for g in report["tests"]:
        require(g["storage"] == 2 * g["n"] * g["k"], "BF16 storage")
        small = g["n"] == 89
        require(
            [r["rows"] for r in g["runs"]] == (list(range(1, 10)) if small else [1, 2, 4, 8]),
            "BF16 rows",
        )
        for r in g["runs"]:
            require(0 <= r["relative_l2"] < 3e-6, "BF16 relative error")
            times = r["times_ms"]
            require(set(times) == {"mapped", "cast", "expanded"}, "BF16 controls")
            for group in times.values():
                require(
                    len(group) == (3 if small else 7) and all(0 < t < math.inf for t in group),
                    "BF16 clock",
                )
            if not small:
                a = statistics.median(times["mapped"])
                b = statistics.median(times["expanded"])
                print(
                    "BF16",
                    g["n"],
                    g["k"],
                    r["rows"],
                    "rows, mapped and resident FP32 ms",
                    round(a, 3),
                    round(b, 3),
                    round(b / a, 2),
                    "x",
                )


def check_embeddings():
    records_by_id = dict(records("embed"))
    require(
        set(records_by_id) == {k for k, v in CATALOG.items() if v["evidence"] == "embed-run"},
        "embedding evidence",
    )
    for model, entry in records_by_id.items():
        a, b = entry["reference"], entry["windows"]
        for r in (a, b):
            expected = ["text"] * 3 + ["image"] * 3 + ["frames"]
            require([x["mode"] for x in r["runs"]] == expected, model + " modalities")
            require(all(x["dimension"] == 1024 for x in r["runs"]), model + " dimensions")
            scores = r.get("scores", r.get("red_blue_green_scores"))
            require(
                len(scores) == 3
                and all(len(q) == 3 and all(-1 <= x <= 1 for x in q) for q in scores),
                model + " scores",
            )
            require(
                r["retrieval"] == [row.index(max(row)) for row in scores] == [0, 1, 2],
                model + " retrieval",
            )
        for x in a["runs"]:
            require(
                x["input_delta"] < 3e-6
                and x["stream_max_abs"] == 0
                and 0 <= x["max_abs"] < 7e-5
                and abs(1 - x["cosine"]) < 1e-5,
                model + " full precision comparison",
            )
        require(
            b["stream_weights"]
            and b["dtype"] == "float32"
            and all(abs(x["norm"] - 1) < 1e-5 and x["seconds"] > 0 for x in b["runs"]),
            model + " streamed embeddings",
        )
        gap = max(
            abs(u - v)
            for x, y in zip(a["red_blue_green_scores"], b["scores"], strict=True)
            for u, v in zip(x, y, strict=True)
        )
        require(gap < 1e-4, "cross-platform similarity")
        print(
            "embedding",
            model,
            len(a["runs"]),
            "reference max",
            max(x["max_abs"] for x in a["runs"]),
            "similarity gap",
            gap,
        )


def check_variants():
    expected = {
        x["id"].split("/")[1]: x
        for x in CATALOG.values()
        if x["route"] == "text" and x["decoder"] in {"mistral", "ministral3", "mixtral", "mistral4"}
    }
    pairs = read("variants")
    require(set(pairs) == {"5.7.0", "5.27.1"}, "two untouched references")
    for version, report in pairs.items():
        mode = "base" if version == "5.7.0" else "yarn"
        require(
            report["kind"] == "reduced-random-fp32"
            and version == report["transformers"]
            and set(report["models"]) == set(expected)
            and report["pieces"] == [1, 7, 3, 11, 1],
            "reduced decoder inputs",
        )
        count = changes = slots = 0
        for key, item in report["models"].items():
            cfg = expected[key]
            mla = cfg["decoder"] == "mistral4"
            rope = cfg["rope"] == "yarn"
            require(
                item["config_sha256"] == cfg["config_sha256"]
                and item["mla_scale"] == (mode if mla else None)
                and item["head"] == cfg["head_dim"]
                and item["top_k"] == cfg["top_k"],
                key + " reduced config",
            )
            tests = item["trials"]
            positions = {r["offset"] for r in tests}
            require(
                len(positions) == (3 if rope else 1) and 0 in positions and min(positions) == 0,
                key + " position coverage",
            )
            requested = set(itertools.product(positions, [False, True] if mla else [False]))
            require(
                len(tests) == len(requested)
                and {(r["offset"], r["latent_kv"]) for r in tests} == requested,
                key + " motion",
            )
            for r in tests:
                require(0 <= r["max_abs"] < 4e-5 and r["changes"] == 0, key + " reference output")
                if mla:
                    require(
                        0 <= r["other_scale_changes"] <= sum(report["pieces"])
                        and r["other_scale_max_abs"] > r["max_abs"],
                        key + " scale control",
                    )
                    changes += r["other_scale_changes"]
                    if r["offset"] == 0:
                        require(0 <= r["slot_max_abs"] < 4e-5, key + " slot clocks")
                        slots += 1
            count += len(tests)
        require(
            (len(expected), count, slots, changes) == (54, 126, 16, 22),
            version + " reduced coverage",
        )
        print(
            "reduced",
            version,
            len(expected),
            count,
            count * sum(report["pieces"]),
            "alternate scale changes",
            changes,
        )


def check_pipeline(name, report):
    n = report["steps"]
    require(
        n > 0
        and report["group_size"] == 128
        and report["split"]
        and len(report["gpus"]) == len(report["layers"]) == 2,
        "pipeline setup",
    )
    if not report["synthetic"]:
        require(
            report["decoder"] == "mixtral"
            and report["layers"] == [16, 16]
            and report["input_sha256"] == read("mixtral")["replay"]["input_sha256"],
            "pipeline checkpoint",
        )
    entries = report["runs"]
    require(
        [e["groups"] for e in entries] == ([1, 2, 3, 4] if report["synthetic"] else [1, 2, 4]),
        "pipeline test matrix",
    )
    for entry in entries:
        req = entry["replay_tps_per_lane"]
        require(
            entry["slots"] == 4
            and min(req) > 0
            and math.isclose(statistics.median(req), entry["median"]),
            "pipeline timing",
        )
        if entry["groups"] > 1:
            for label, expected in (("fixed", 4 * (n + 1)), ("ragged", 16)):
                row = entry[label]
                require(
                    row["positions"] == expected
                    and 0 <= row["mean_tv"] <= row["max_tv"] <= 1
                    and 0 <= row["mean_abs"] <= row["max_abs"]
                    and len(row["changes"]) <= expected,
                    "pipeline logit comparison",
                )
                for delta in row["changes"]:
                    require(
                        delta["reference"] != delta["actual"] and 0 <= delta["tv"] <= row["max_tv"],
                        "pipeline mismatch evidence",
                    )
        print(
            "Pipeline",
            name,
            entry["groups"],
            round(entry["median"], 2),
            "per lane",
            round(entry["median"] / entries[0]["median"], 3),
            "x",
        )


def check_references():
    snapshot = read("references")
    require(
        snapshot["source"] == "OpenAlex"
        and snapshot["minimum"] >= 1000
        and len(snapshot["works"]) == 16,
        "research criteria",
    )
    notes = (HERE.parents[1] / "docs/research.zh.md").read_text(encoding="utf8")
    ids = set()
    for r in snapshot["works"].values():
        label = f"[{r['count']:,}](https://api.openalex.org/works/{r['work_id']})"
        require(
            r["work_id"] not in ids and r["work_id"].startswith("W") and r["work_id"][1:].isdigit(),
            "unique citation ID",
        )
        require(
            r["count"] >= snapshot["minimum"]
            and label in notes
            and r["paper"] in notes
            and r["record_updated"][:10] <= snapshot["queried_utc"],
            "reference links and counts",
        )
        ids.add(r["work_id"])
    print("OpenAlex snapshot", snapshot["queried_utc"], len(ids), "records")


def check_prefill_projections():
    report = read("prefill_projections")
    cases = report["cases"]
    shapes = {
        (n, k, m)
        for n, k in [(6144, 4096), (4096, 4096), (28672, 4096), (4096, 14336)]
        for m in (64, 128, 256)
    }
    require(
        len(cases) == len(shapes) and {(row["n"], row["k"], row["m"]) for row in cases} == shapes,
        "projection cases",
    )
    keys = set(cases[0]["timings"])
    tiled = {key for key in keys if key.startswith("(")}
    require(
        len(tiled) == 7 and keys - tiled == {"dense", "expand", "native"}, "prefill implementations"
    )
    fused_faster = 0
    for case in cases:
        data = case["timings"]
        require(set(data) == keys, "missing tile configuration")
        for name, row in data.items():
            require(
                len(row["ms"]) == 5
                and all(0 < t < math.inf for t in row["ms"])
                and 0 <= row["relative"] < 0.02
                and 0 <= row["peak"] < math.inf
                and 0 <= row["same"] <= case["m"] * case["n"],
                "projection accuracy and timings",
            )
            if name == "dense":
                require(
                    row["relative"] == row["peak"] == 0 and row["same"] == case["m"] * case["n"],
                    "projection reference",
                )
        fused_faster += min(
            statistics.median(data[key]["ms"]) for key in tiled
        ) < statistics.median(data["expand"]["ms"])
    for m in (64, 128, 256):
        by_size = [row for row in cases if row["m"] == m]
        total = {
            key: sum(statistics.median(row["timings"][key]["ms"]) for row in by_size)
            for key in keys
        }
        print(
            "projection sum ms",
            m,
            *[round(total[key], 3) for key in ("dense", "expand", "native")],
            round(min(total[key] for key in tiled), 3),
        )
    print("projection fused faster", fused_faster, "/", len(cases))


def check_scaling():
    for model, runs in records("scaling"):
        for r in runs:
            require(
                CATALOG[model]["hidden"] == r["shape"][1]
                and CATALOG[model]["decoder"] == r["decoder"]
                and r["group"] == 128,
                "scaled projection shape",
            )
            prompts = r["calibration"] + r["evaluation"]
            require(
                len(set(prompts)) == len(prompts) == 16
                and len(r["calibration"]) == 8
                and all(len(bytes.fromhex(h)) == 32 for h in prompts + [r["hidden_sha256"]]),
                "projection split",
            )
            grid = r["grid"]
            trials = r["trials"]
            require(
                grid > 0
                and [row["alpha"] for row in trials] == [i / grid for i in range(grid + 1)]
                and r["search_s"] > 0
                and all(0 <= t["mse"] < math.inf for t in trials),
                "scale grid",
            )
            require(min(trials, key=lambda x: x["mse"])["alpha"] == r["alpha"], "calibration loss")
            require(
                set(r["heldout"]) == {"plain", "plain_r128", "scaled", "scaled_r128"},
                "scale controls",
            )
            for label, row in r["heldout"].items():
                times = row["times_ms"]
                require(
                    0 <= row["same"] <= row["rows"] == len(r["evaluation"]) * r["steps"]
                    and 0 <= row["mse"] < math.inf
                    and 0 <= row["mean_tv"] <= row["max_tv"] <= 1,
                    "scale output error",
                )
                require(
                    len(times) == r["repeats"] >= 3
                    and min(times) > 0
                    and math.isclose(row["median_ms"], statistics.median(times)),
                    "scale time",
                )
                print(
                    "activation scaling",
                    label,
                    "alpha",
                    r["alpha"],
                    "MSE",
                    round(row["mse"], 6),
                    "mean TV",
                    round(row["mean_tv"], 6),
                    row["same"],
                    "/",
                    row["rows"],
                    "ms",
                    round(row["median_ms"], 4),
                )


def check_expansion():
    for model, runs in records("expansion"):
        for test in runs:
            require(
                CATALOG[model]["decoder"] == "ministral3"
                and test["limit_mib"] > 0
                and 0 < test["expanded_bytes"] <= test["limit_mib"] * 2**20,
                "expanded W4 bytes",
            )
            require(
                test["retained_peak"] >= test["expanded_bytes"] and test["temporary_peak"] > 0,
                "expansion peak",
            )
            require(
                [x["width"] for x in test["cases"]] == [64, 96, 128, 256]
                and test["steps"] >= 2
                and test["rows"] == 2,
                "expansion shapes",
            )
            for row in test["cases"]:
                require(
                    len(bytes.fromhex(row["sha256"])) == 32
                    and row["lengths"] == [row["width"] - 13, row["width"] - 2],
                    "test prompts",
                )
                require(
                    row["matches"] == test["rows"] * test["steps"] and row["max_abs"] == 0,
                    "logit parity",
                )
                stats = [row[k] for k in ("temporary", "retained")]
                require(
                    all(
                        len(ts) == test["repeats"] >= 3 and all(0 < x < math.inf for x in ts)
                        for ts in stats
                    ),
                    "prompt elapsed",
                )
                print(
                    "expansion",
                    row["width"],
                    "ms",
                    *[round(statistics.median(ts), 3) for ts in stats],
                    "same",
                    row["matches"],
                )


def check_sampler():
    s = read("sampler")
    require(s["vocab"] == 131072 and s["repeats"] >= 3, "sampling workload")
    records = s["runs"]
    limit = {
        (dev, n, case)
        for dev in ("cuda:0", "cuda:1")
        for n in range(1, 5)
        for case in ("shortlist", "mixed", "full")
    }
    require(
        len(records) == len(limit)
        and {(r["device"], r["count"], r["case"]) for r in records} == limit,
        "sampling coverage",
    )
    total = 0
    for r in records:
        require(
            r["same"] == 32 * r["count"] and r["captured"] == (r["count"] != 3), "sampler control"
        )
        total += r["same"]
        times = r["times_us"]
        require(
            set(times) == {"plain", "graph"}
            and all(
                len(row) == s["repeats"] and all(0 < t < math.inf for t in row)
                for row in times.values()
            ),
            "sampler timing",
        )
    print("sampler choices", total, "captured", sum(r["same"] for r in records if r["captured"]))
    for name in ("shortlist", "full", "mixed"):
        stats = [r["times_us"] for r in records if r["count"] == 2 and r["case"] == name]
        print(
            "sampler rows=2",
            name,
            "us",
            *[
                round(statistics.median(v for r in stats for v in r[k]), 2)
                for k in ("plain", "graph")
            ],
        )


def check_channels():
    for model, experiments in records("channels"):
        sample = read("scaling")[model]["runs"][0]
        for report in experiments:
            require(
                all(
                    report[k] == sample[k]
                    for k in (
                        "group",
                        "calibration",
                        "evaluation",
                        "steps",
                        "hidden_sha256",
                        "grid",
                        "decoder",
                    )
                ),
                "identical hidden states and prompts",
            )
            cases = report["matrices"]
            width = CATALOG[model]["hidden"]
            expected = {
                "qkv": [6144, width],
                "out": [width, width],
                "gate_up": [28672, width],
                "down": [width, 14336],
            }
            require(
                len(cases) == 12
                and {(r["layer"], r["projection"]) for r in cases}
                == {(i, k) for i in (0, 16, 33) for k in expected},
                "scale matrix scope",
            )
            values = []
            for r in cases:
                require(
                    r["shape"] == expected[r["projection"]]
                    and r["activation_peak_to_mean"] >= 1
                    and r["calibration_sha256"] != r["evaluation_sha256"]
                    and all(
                        len(bytes.fromhex(r[k])) == 32
                        for k in ("calibration_sha256", "evaluation_sha256")
                    ),
                    "activation matrix",
                )
                ts = r["trials"]
                require(
                    [t["alpha"] for t in ts]
                    == [i / report["grid"] for i in range(report["grid"] + 1)],
                    "scale candidates",
                )
                choice = min(ts, key=lambda t: t["mse"])["alpha"]
                pos = min(ts[1:], key=lambda t: t["mse"])["alpha"]
                h = r["heldout"]
                require(
                    choice == r["choice"]
                    and pos == h["positive"]["alpha"]
                    and h["plain"]["alpha"] == 0
                    and all(
                        0 < val["mse"] < math.inf and 0 < val["relative_l2"] < math.inf
                        for val in ts + list(h.values())
                    ),
                    "scale selection",
                )
                base = h["plain"]["relative_l2"]
                chosen = h["positive"]["relative_l2"] if choice else base
                values.append(chosen / base)
                print(
                    "channels",
                    r["layer"],
                    r["projection"],
                    choice,
                    round(base, 5),
                    round(chosen, 5),
                )
            print(
                "channel wins",
                sum(x < 1 for x in values),
                "median relative gain",
                round(100 * (1 - statistics.median(values)), 3),
            )


def check_head():
    for model, runs in records("head"):
        for trial in runs:
            require(
                trial["shape"][1] == CATALOG[model]["hidden"]
                and trial["decoder"] == CATALOG[model]["decoder"],
                "readout layer",
            )
            for key in ("prompts_sha256", "hidden_sha256"):
                require(len(bytes.fromhex(trial[key])) == 32, "hidden inputs")
            for key, batches in trial["runs"].items():
                require(set(batches) == {"1", "2"}, "head batches")
                for size, row in batches.items():
                    ts = row["times_ms"]
                    require(
                        len(ts) == 7
                        and min(ts) > 0
                        and math.isclose(row["median_ms"], statistics.median(ts)),
                        "head timing",
                    )
                    require(
                        0 <= row["same"] <= row["rows"] == 4 * trial["steps"]
                        and 0 <= row["mean_tv"] <= row["max_tv"] <= 1,
                        "head agreement",
                    )
                    if key == "bf16":
                        require(row["same"] == row["rows"] and row["max_tv"] == 0, "head baseline")
                    if size == "2":
                        print(
                            "head",
                            key,
                            round(row["median_ms"], 4),
                            "ms",
                            row["same"],
                            "/",
                            row["rows"],
                            "max TV",
                            round(row["max_tv"], 6),
                        )
    for model, runs in records("nano_hot"):
        ref = runs["prior"]
        for tag, run in runs.items():
            require(
                check_probe(model, run)
                and all(
                    ref[k] == run[k]
                    for k in (
                        "input_ids",
                        "steps",
                        "layers",
                        "devices",
                        "threads",
                        "dtype",
                        "cpu_experts",
                        "torch",
                    )
                ),
                "Nano placement controls",
            )
            [row] = run["runs"]
            require(row["sonata_ids"] == ref["runs"][0]["sonata_ids"], "Nano placement output")
            stats = row.get("hot_stats", [])
            require(len(stats) == (28 if tag == "resident" else 0), "Nano placement tiers")
            for stage in stats:
                require(
                    stage["limit"] == 16
                    and stage["device_rows"] + stage["cpu_rows"]
                    == CATALOG[model]["top_k"] * (len(run["input_ids"]) + run["steps"] - 1),
                    "Nano dispatch accounting",
                )
            print(
                "Nano",
                tag,
                "seconds",
                round(row["seconds"][-1], 3),
                "resident rows",
                sum(v["device_rows"] for v in stats),
            )


def check_slices():
    """Each sample covers 128 complete output rows, with the original input width."""
    data = read("slices")
    models = data["models"]
    require(set(models) == set(CATALOG), "sampled revisions")
    formats = Counter()
    total = 0
    for name, rec in models.items():
        enc = rec["encoding"]
        formats[enc] += 1
        mode = CATALOG[name]["weights"]
        allowed = {
            "float": {"BF16", "F16", "F32"},
            "fp8-expand": {"F8_E4M3"},
            "nvfp4-expand": {"NVFP4", "NVFP4-modelopt"},
            "mxfp4-expand": {"MXFP4"},
        }
        require(
            rec["revision"] == CATALOG[name]["revision"] and enc in allowed[mode],
            "sample type " + name,
        )
        rows, k = rec["shape"]
        require(
            rows == 128
            and k >= 128
            and k % 128 == 0
            and rec["group"] == 128
            and rec["w4_bytes"] == rows * k // 2 + 4 * rows * (k // 128),
            "projection dimensions",
        )
        total += rows * k
        parts = rec["parts"]
        require(
            len(parts) == (3 if enc.startswith("NV") else 2 if enc in ("MXFP4", "F8_E4M3") else 1),
            "scale parts",
        )
        require(parts[0]["shape"] == [rows, k // 2 if "FP4" in enc else k], "stored columns")
        for p in parts:
            size = {"F32": 4, "BF16": 2, "F16": 2, "U8": 1, "F8_E4M3": 1}[p["dtype"]]
            require(
                0 < p["size"] == math.prod(p["shape"]) * size <= 8 << 20
                and p["file"].endswith(".safetensors")
                and p["offset"] >= 8
                and len(p["sha256"]) == 64
                and len(bytes.fromhex(p["sha256"])) == 32,
                "projection range",
            )
        require(
            0 <= rec["fp32"]["relative_l2"] < 1e-5 and 0 <= rec["weight_max_abs"] < 1e-5,
            "sample precision",
        )
        for variant in ("fp32", "w4"):
            require(
                all(
                    math.isfinite(rec[variant][k]) and rec[variant][k] >= 0
                    for k in ("max_abs", "relative_l2")
                ),
                "projection error",
            )
    print(
        "Projection samples",
        len(models),
        total,
        dict(formats),
        "max FP32 relative L2",
        format(max(r["fp32"]["relative_l2"] for r in models.values()), ".4g"),
        "median W4",
        round(statistics.median(r["w4"]["relative_l2"] for r in models.values()), 5),
    )


def check_placement():
    import sys

    sys.path.insert(0, str(HERE.parents[1]))
    from sonata.residency import allocate, cost

    names = ["uniform", "frequency", "latency"]
    for model, trials in records("placement"):
        info = CATALOG[model]
        held = read("hot")[model]["runs"]["heldout"]["runs"]
        for r in trials:
            layers, dev, capacity = r["layers"], r["devices"], r["per_layer"]
            traces = r["traces"]
            timings = r["timings_ms"]
            hashes = set(r["calibration_hashes"])
            require(
                info["decoder"] == "mixtral"
                and r["experts"] == info["experts"] == 8
                and info["top_k"] == 2
                and sum(layers) == len(traces) == len(timings) == info["layers"]
                and len(dev) == len(set(dev)) == len(layers)
                and 0 < capacity < info["experts"],
                "Mixtral placement dimensions",
            )
            require(
                r["threads"] > 0
                and r["dtype"] == "bfloat16"
                and r["cpu_experts"] == "bf16-fma"
                and r["calibration_s"] > 0
                and r["profile_s"] > 0,
                "execution mode",
            )
            require(
                len(hashes) == len(r["calibration_hashes"]) == 4
                and all(len(bytes.fromhex(h)) == 32 for h in hashes)
                and hashes.isdisjoint(m["input_sha256"] for m in held),
                "calibration split",
            )
            require(
                all(len(layer) == (r["calibration_steps"] - 1) * len(hashes) for layer in traces),
                "route length",
            )
            require(
                all(
                    len(layer) == 3
                    and all(
                        len(samples) >= 3 and all(0 < t < math.inf for t in samples)
                        for samples in layer
                    )
                    for layer in timings
                ),
                "dispatch table",
            )
            table = [[statistics.median(ts) for ts in layer] for layer in timings]
            require(set(r["plans"]) == set(names), "placement variants")
            for name in names:
                plan = allocate(
                    traces,
                    layers,
                    info["experts"],
                    capacity,
                    costs=table if name == "latency" else None,
                    uniform=name == "uniform",
                )
                require(r["plans"][name]["resident"] == plan, "recomputed placement")
                start = 0
                for n in layers:
                    require(
                        sum(map(len, plan[start : start + n])) == n * capacity,
                        "per-device slot budget",
                    )
                    start += n
                estimate = sum(cost(*p) for p in zip(traces, plan, table, strict=True))
                require(
                    math.isclose(estimate, r["plans"][name]["estimate_ms"]), "calibration estimate"
                )
            rows = {k: [] for k in names}
            steps = r["steps"]
            require(r["repeats"] >= 2 and len(r["runs"]) == len(held) * r["repeats"], "paired runs")
            for i, g in enumerate(r["runs"]):
                repeat, j = divmod(i, len(held))
                base = g["baseline_ids"]
                order = names[::-1] if repeat % 2 else names
                require(
                    g["input_sha256"] == held[j]["input_sha256"]
                    and len(base) == steps
                    and base == r["runs"][j]["baseline_ids"]
                    and repeat == g["repeat"],
                    "placement histories",
                )
                require(
                    [q["policy"] for q in g["options"]] == order[j:] + order[:j],
                    "placement rotation",
                )
                for q in g["options"]:
                    rows[q["policy"]].append(q)
                    t = q["seconds"]
                    require(
                        len(t) == steps
                        and t[0] > 0
                        and all(a < b < math.inf for a, b in itertools.pairwise(t))
                        and math.isclose(q["decode_tps"], (steps - 1) / (t[-1] - t[0]))
                        and q["install_s"] >= 0,
                        "placement timing",
                    )
                    require(
                        q["resident_bytes"]
                        == {
                            d: n * capacity * info["hidden"] * 14336 * 3 * 2
                            for d, n in zip(dev, layers, strict=True)
                        },
                        "BF16 resident bytes",
                    )
                    require(
                        q["input_tokens"] == len(held[j]["input_ids"])
                        and q["routes"]
                        == (q["input_tokens"] + steps - 1) * info["layers"] * info["top_k"]
                        and 0 <= q["device_rows"] <= q["routes"],
                        "placement work",
                    )
                    require(
                        q["same"] == sum(a == b for a, b in zip(q["ids"], base, strict=True)),
                        "placement outputs",
                    )
            for key, values in rows.items():
                print(
                    "placement",
                    key,
                    round(statistics.median(x["decode_tps"] for x in values), 3),
                    "GPU rows",
                    sum(x["device_rows"] for x in values),
                    "/",
                    sum(x["routes"] for x in values),
                    "matched",
                    sum(x["same"] for x in values),
                    "/",
                    len(values) * steps,
                )


def check_hot():
    for model, data in records("hot"):
        info = CATALOG[model]
        b = data["heldout"]
        counts = b["counts"]
        require(0 == counts[0] < counts[1] < counts[2] <= info["experts"], "expert slot choices")
        require(
            sum(b["layers"]) == info["layers"]
            and b["decoder"] == info["decoder"]
            and b["reserved_mib"] > 0
            and b["threads"] > 0
            and b["dtype"] == "bfloat16",
            "expert graph",
        )
        require(
            0 < len(b["slots"]) <= info["layers"] and all(0 <= n <= counts[-1] for n in b["slots"]),
            "placement",
        )
        require(
            len(b["runs"]) == 3
            and len({tuple(r["input_ids"]) for r in b["runs"]} | {tuple(b["calibration_ids"])})
            == 4,
            "unseen prompts",
        )
        steps = b["steps"]
        for i, r in enumerate(b["runs"]):
            ids = r["input_ids"]
            require(
                hashlib.sha256(json.dumps(ids).encode()).hexdigest() == r["input_sha256"],
                "held-out prompt",
            )
            require([q["n"] for q in r["options"]] == counts[i:] + counts[:i], "rotation")
            baseline = r["baseline_ids"]
            require(len(baseline) == steps, "baseline length")
            for q in r["options"]:
                t = q["seconds"]
                require(
                    len(t) == steps and t[0] > 0 and all(x < y for x, y in itertools.pairwise(t)),
                    "replay clock",
                )
                require(math.isclose(q["decode_tps"], (steps - 1) / (t[-1] - t[0])), "replay speed")
                require(
                    q["matches"] == sum(x == y for x, y in zip(q["ids"], baseline, strict=True)),
                    "replay outputs",
                )
                require(
                    q["routes"] == (len(ids) + steps - 1) * len(b["slots"]) * info["top_k"]
                    and 0 <= q["device_rows"] <= q["routes"]
                    and (q["n"] or q["device_rows"] == 0),
                    "row count",
                )
        for n in counts:
            rows = [q for r in b["runs"] for q in r["options"] if q["n"] == n]
            gpu = sum(q["device_rows"] for q in rows)
            total = sum(q["routes"] for q in rows)
            print(
                "held out",
                model.split("/")[1],
                n,
                "median decode",
                round(statistics.median(q["decode_tps"] for q in rows), 3),
                "GPU rows",
                f"{gpu}/{total}",
                "matched",
                sum(q["matches"] for q in rows),
                "/",
                steps * len(rows),
            )
        probes = data["probes"]
        reference = data.get("reference")
        if reference:
            require(
                reference["dtype"] == "bfloat16" and len(reference["runs"]) == len(probes),
                "placement reference",
            )
        for name, probe in probes.items():
            require(
                check_probe(model, probe)
                and probe["threads"] == b["threads"]
                and probe["layers"] == b["layers"]
                and probe["cpu_experts"] == b["cpu_experts"],
                "hybrid execution",
            )
            [run] = probe["runs"]
            n = probe.get("hot_experts", 0)
            stats = run.get("hot_stats", [])
            require(len(stats) == (len(b["slots"]) if n else 0), "hybrid metrics")
            for x in stats:
                require(
                    x["device_rows"] + x["cpu_rows"]
                    == (len(probe["input_ids"]) + len(run["sonata_ids"]) - 1) * info["top_k"]
                    and 0 < x["resident"] <= x["limit"] == n
                    and x["weight_bytes"] > 0,
                    "hybrid rows",
                )
            if reference:
                expected = next(x for x in reference["runs"] if x["source"] == name)
                require(
                    probe["input_ids"] == b["calibration_ids"]
                    and expected["input_sha256"]
                    == hashlib.sha256(json.dumps(probe["input_ids"]).encode()).hexdigest(),
                    "prompt alignment",
                )
                require(
                    run["sonata_ids"] == expected["candidate"]
                    and expected["same"]
                    == sum(
                        a == v
                        for a, v in zip(
                            run["sonata_ids"], expected["teacher_forced_ids"], strict=True
                        )
                    ),
                    "placement output alignment",
                )
            t = run["seconds"]
            print(
                "placement",
                name,
                "decode",
                round((len(t) - 1) / (t[-1] - t[0]), 3),
                "peak GiB",
                round(max(probe["peak_cuda_bytes"].values()) / 2**30, 3),
            )


def check_mixtral():
    for name, report in read("pipeline").items():
        check_pipeline(name, report)
    data = read("mixtral")
    replay = data["replay"]
    for n in (1, 4):
        verify_replay(replay, n)
        paths = replay["runs"]
        graph = paths[f"{n}_graph"]
        require(
            graph["positions"] == n * (replay["steps"] + 1)
            and 0 <= graph["mean_tv"] <= graph["max_tv"] <= 1,
            "Mixtral replay sample",
        )
        print(
            "Mixtral replay",
            n,
            *(round(paths[f"{n}_{k}"]["median"], 2) for k in ("eager", "routed", "graph")),
            "top1 differences",
            len(graph["changes"]),
        )
    model = data["model"]
    require(CATALOG[model]["revision"] == data["revision"], "Mixtral revision")
    results = dict(records("probes"))[model]
    aliases = data["variants"]
    require(
        aliases[:4] == ["cpu", "cache", "w4", "hybrid"] and len(set(aliases)) == len(aliases),
        "Mixtral placements",
    )
    variants = dict(zip(aliases, results, strict=True))
    require(
        variants["cache"]["expert_cache_mib"] == 4096
        and variants["w4"]["routed_w4"]
        and variants["w4"]["w4"] == 128,
        "Mixtral W4/control",
    )
    require(
        all(variants[k]["cpu_experts"] == "bf16-fma" for k in ("cpu", "hybrid")),
        "Mixtral CPU controls",
    )
    reference = data["reference"]
    require(reference["dtype"] == "bfloat16" and reference["elapsed_s"] > 0, "Mixtral reference")
    reports = iter(reference["runs"])
    for name, r in variants.items():
        digest = hashlib.sha256(json.dumps(r["input_ids"]).encode()).hexdigest()
        for i, run in enumerate(r["runs"]):
            row = next(reports)
            require(
                row["source"] == f"{name}-{i}" and digest == row["input_sha256"], "Mixtral prompt"
            )
            require(row["candidate"] == run["sonata_ids"], "Mixtral recorded output")
            same = sum(
                x == y for x, y in zip(row["candidate"], row["teacher_forced_ids"], strict=True)
            )
            require(
                same == row["same"] and math.isfinite(row["mean_nll"]) and row["mean_nll"] >= 0,
                "Mixtral scores",
            )
            for slot in run["expert_cache"]:
                require(
                    slot["source_bytes"] == slot["misses"] * 3 * 14336 * 4096 * 2,
                    "Mixtral source bytes",
                )
            print("Mixtral", row["source"], "teacher forced", same, "/", len(row["candidate"]))
    require(next(reports, None) is None, "unused Mixtral scores")
    controls = dict(records("offline"))[model].items()
    for _, group in controls:
        require(group["layers"] == [32] and group["decoder"] == "mixtral", "Mixtral CPU matrix")
        for case in group["runs"]:
            for row in case["rows"]:
                require(
                    0 < row["ttft"] < row["elapsed"]
                    and math.isclose(
                        row["decode"], (row["tokens"] - 1) / (row["elapsed"] - row["ttft"])
                    ),
                    "offline Mixtral decode",
                )


def check_shape_report():
    report = read("shapes")
    require(
        report["kind"] == "meta-shapes-forced-routes" and report["models"].keys() == CATALOG.keys(),
        "shape coverage",
    )
    counts = Counter()
    for name, row in report["models"].items():
        entry = CATALOG[name]
        kind = entry["route"]
        counts[kind] += 1
        require(
            row["revision"] == entry["revision"] and row["header_sha256"] == entry["header_sha256"],
            name + " graph revision",
        )
        require(
            row["tensors"] == entry["checked"] + entry.get("vision_checked", 0),
            name + " graph tensors",
        )
        if kind in ("text", "audio"):
            require(
                sum(row["layers"]) == entry["layers"]
                and len(row["layers"]) == min(3, entry["layers"])
                and row["state_bytes"] > 0
                and row["pieces"][-1] == 1
                and row["vocab"] > 0,
                name + " layer plan",
            )
            require(("image" in row) == bool(entry.get("vision_checked")), name + " image path")
            if "image" in row:
                counts["vision"] += 1
                require(
                    row["image"]["vectors"] == [6, entry["hidden"]]
                    and row["image"]["pixels"][0] == 3,
                    name + " projection width",
                )
            if kind == "audio":
                require(
                    row["audio"]["vectors"][1] == entry["hidden"] and row["audio"]["mel"][0] == 1,
                    name + " audio projection",
                )
        elif kind == "draft":
            require(
                row["target"] == entry["target"]
                and row["logits"][0] == 1
                and row["state_bytes"] > 0,
                name + " draft graph",
            )
        elif kind == "tts":
            require(
                row["frames"] == 3 and min(row["channels"], row["samples"]) > 0, name + " waveform"
            )
        elif kind == "forecast":
            require(
                row["forecast"][0] == row["inputs"][0] == 2 and min(row["forecast"]) > 0,
                name + " horizon",
            )
        elif kind == "embed":
            require(
                row["image"] == row["text"] == row["frames"] == [1024], name + " embedding shape"
            )
        else:
            raise ValueError(name + " unhandled shape path")
    print("Meta shapes", len(report["models"]), dict(counts))


def check_results():
    check_shape_report()
    check_references()
    check_head()
    check_sampler()
    check_channels()
    check_scaling()
    check_expansion()
    check_prefill_projections()
    check_slices()
    check_hot()
    check_placement()
    check_mixtral()
    print("catalog", dict(Counter(v["evidence"] for v in CATALOG.values())))
    full = set()
    check_completion()
    check_audio()
    check_shield()
    check_images()
    check_forecast()
    check_image_parity()
    check_projection_kernels()
    check_encodings()
    check_variants()
    check_embeddings()
    check_bf16()
    stress = read("contention")
    legacy, packed = stress["runs"]
    require(
        stress["note"] and packed["cpu_experts"] == "packed" and legacy["expert_cache_mib"] == 2048,
        "contention labels",
    )
    for run in stress["runs"]:
        require(check_probe(stress["model"], run), "contention output")
    require(
        legacy["input_ids"] == packed["input_ids"]
        and [r["sonata_ids"] for r in legacy["runs"]] == [r["sonata_ids"] for r in packed["runs"]],
        "contention IDs",
    )
    for model, runs in records("probes"):
        check_packed_reports(model, runs)
        for r in runs:
            if check_probe(model, r):
                full.add(model)
    for model, runs in records("parity"):
        check_reference_precision(model, runs)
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
