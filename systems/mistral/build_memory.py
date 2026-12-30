"""Derive the offline text planning table from pinned, previously audited configurations."""

import argparse
import hashlib
import json
from pathlib import Path

from sonata.local import catalog
from sonata.mistral import TextConfig

FIELDS = [
    "context",
    "family",
    "layers",
    "vocab",
    "dim",
    "tied",
    "heads",
    "head",
    "value",
    "width",
    "recurrent",
    "hybrid",
    "indexed",
    "latent_kv",
    "dense",
    "experts",
    "top",
    "expert_width",
    "shared",
    "kv",
    "kv_rank",
    "q_rank",
    "plain",
    "rotary",
    "nvfp4",
    "conv_dim",
    "conv_bias",
    "state",
    "kernel",
    "streams",
    "latent",
    "blocks",
    "g_heads",
    "g_dim",
    "g_value",
    "updates",
    "index_dim",
    "index_heads",
    "sources",
    "use_rope",
    "indexers",
]


def build(cache):
    result = {}
    for item in catalog():
        if item["route"] != "text":
            continue
        name = item["id"].split("/")[1]
        raw = (cache / (name + "-" + item["config"])).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["config_sha256"]:
            raise ValueError(name + " configuration hash")
        model = TextConfig(json.loads(raw))
        entry = {k: getattr(model, k) for k in FIELDS if hasattr(model, k)}
        entry["full_attention"] = (
            model.family == "mistral4" and not model.indexed and not any(model.windows)
        )
        result[item["id"]] = {"config_sha256": item["config_sha256"], "shape": entry}
    return json.dumps(result, indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    text = build(args.cache)
    target = Path(__file__).resolve().parents[2] / "sonata/mistral_memory.json"
    if args.write:
        target.write_text(text, encoding="utf8", newline="\n")
    elif json.loads(target.read_bytes()) != json.loads(text):
        raise ValueError("text memory table is out of date")
    print("verified", len(json.loads(text)), "text configurations")
