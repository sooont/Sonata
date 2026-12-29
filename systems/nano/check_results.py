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
    raw = json.dumps(prompts[d["kind"]][:n], ensure_ascii=False).encode("utf-8")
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


def main():
    prompts = read("prompts.json")
    cases = read("runs.json")
    for name, d in cases.items():
        try:
            require(d["type"] in ("http", "native") and d["trials"], "unknown trial")
            (http if d["type"] == "http" else native)(d)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid record {name}") from exc
    print("Run summaries", len(cases))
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
