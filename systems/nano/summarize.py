"""Validate a 28-layer numerical study and separate the three pilot sublayers."""

import argparse
import json
import math
from pathlib import Path

from source import MANIFEST, require

PILOT = {12, 14, 16}


def score(rows):
    def total(k):
        x = math.fsum(row[k] for row in rows)
        require(math.isfinite(x) and x > 0, "missing positive metric")
        return x

    def improvement(new, ref):
        return round(100 * (1 - total(new) / total(ref)), 5)

    return {
        "sublayers": len({r["sublayer"] for r in rows}),
        "expert_pairs": len(rows) // 2,
        "weights": sum(r["weight_count"] for r in rows),
        "packed_bytes": sum(r["bytes"] for r in rows),
        "relative_l2": round(math.sqrt(total("fit_sq") / total("source_sq")), 7),
        "baseline_relative_l2": round(math.sqrt(total("ggml_sq") / total("source_sq")), 7),
        "squared_error_reduction_percent": improvement("fit_sq", "ggml_sq"),
        "weighted_error_reduction_percent": improvement("fit_weighted", "ref_weighted"),
        "random_projection_error_reduction_percent": improvement("fit_output_sq", "ref_output_sq"),
        "better_projections": sum(r["fit_sq"] < r["ggml_sq"] for r in rows),
        "total_projections": len(rows),
    }


def study(data):
    headers = json.loads(
        (Path(__file__).resolve().parent / "data" / "headers.json").read_text(encoding="utf-8")
    )
    layers = sorted(map(int, headers["expert_sublayer_to_block"]))
    require(data["source"] == headers["revision"] == MANIFEST["revision"], "revision mismatch")
    require(data["layers"] == layers and len(layers) == 28, "need all routed sublayers")
    require(1 <= data["samples"] <= 512 and 1 <= data["stride"] <= 768, "invalid sampling")
    seen = set()
    rows = data["records"]
    expected = {
        (sl, (17 + 137 * i + 43 * sl) % 512, p)
        for sl in layers
        for i in range(data["samples"])
        for p in (1, 2)
    }
    for r in rows:
        key = r["sublayer"], r["expert"], r["projection"]
        require(key in expected and key not in seen, "duplicate or unexpected projection")
        seen.add(key)
        n, k = (4096, 768) if key[2] == 1 else (768, 4096)
        require(
            r["columns"] == k
            and 0 <= r["row"] <= n - r["count"]
            and r["count"] == max(n // data["stride"], 1),
            "invalid sample",
        )
        require(
            r["weight_count"] == k * r["count"] and r["bytes"] * 256 == r["weight_count"] * 66,
            "bad size",
        )
    require(seen == expected, "missing samples")
    return {
        "all": score(rows),
        "pilot_layers": score([r for r in rows if r["sublayer"] in PILOT]),
        "held_out_layers": score([r for r in rows if r["sublayer"] not in PILOT]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    print(json.dumps(study(json.loads(args.study.read_text(encoding="utf-8"))), indent=2))
