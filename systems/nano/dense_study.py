"""Measure W4 and W8 reconstruction directly against released BF16 text tensors.

The score excludes the router, GDP gates that the engine leaves in FP32,
input embeddings, expert matrices, vision and MTP. No generated text is scored.
"""

import argparse
import json
import os
import re
from pathlib import Path

import torch
from graph import Store
from native import Device, Linear
from source import MANIFEST, require

NAMES = {
    "attention.indexer.wk",
    "attention.indexer.wq_b",
    "attention.wk",
    "attention.wq",
    "attention.wv",
    "attention.wo",
    "attention.wo_gate",
    "ffn.ffn.w1",
    "ffn.ffn.w2",
    "routed_expert_down_proj",
    "routed_expert_up_proj",
    "shared_experts.w1",
    "shared_experts.w2",
}


def eligible(key):
    if key == "output.weight":
        return "output"
    m = re.fullmatch(r"layers\.\d+\.(.*)\.weight", key)
    if m and m.group(1) in NAMES:
        return m.group(1)
    return None


def errors(dev, data):
    x = data.float().reshape(-1, 32)
    q4 = Linear(dev, data, bits=4)
    chunk = q4.weights.reshape(-1, 4)
    ints = torch.cat([chunk & 15, chunk >> 4], dim=-1).reshape(-1, 32).float() - 8
    restored = ints * q4.scale.view(-1, 1)
    top = x.amax(-1, keepdim=True)
    bot = x.amin(-1, keepdim=True)
    d = (-torch.where(bot.abs() > top.abs(), bot, top) / 8).half().float()
    q = (x / torch.where(d == 0, 1, d)).round_().clamp_(-8, 7)
    q8 = Linear(dev, data, bits=8)
    eight = q8.weights.reshape(-1, 32) * q8.scale.float().view(-1, 1)
    return torch.stack(
        [r.square().sum(dtype=torch.float64) for r in (x, x - d * q, x - restored, x - eight)]
    )


@torch.inference_mode()
def run(o):
    os.umask(0o077)
    require(
        2 <= o.tile <= 8192
        and o.tile % 2 == 0
        and o.result.suffix == ".json"
        and not o.result.exists(),
        "invalid tile or destination",
    )
    torch.cuda.set_device(o.device)
    dev = Device(o.library, o.device)
    store = Store(o.snapshot, check=not o.trust_verified_files)
    groups = {}
    stats = {}
    for key in sorted(store.table):
        kind = eligible(key)
        if kind is None:
            continue
        raw = store.tensor(key)
        require(
            raw.dtype == torch.bfloat16 and raw.ndim == 2 and raw.shape[1] % 256 == 0,
            "unexpected storage",
        )
        record = groups.setdefault(kind, {"tensors": 0, "parameters": 0})
        record["tensors"] += 1
        record["parameters"] += raw.numel()
        if kind not in stats:
            stats[kind] = torch.zeros(4, device=dev.device, dtype=torch.float64)
        for part in raw.split(o.tile):
            stats[kind] += errors(dev, part.to(dev.device))
    require(
        set(groups) == NAMES | {"output"} and sum(d["tensors"] for d in groups.values()) == 329,
        "missing projection",
    )
    keys = ["reference_sq", "initial_w4_sq", "fitted_w4_sq", "w8_sq"]
    total = torch.stack(list(stats.values())).sum(0)
    for k, values in stats.items():
        groups[k].update(dict(zip(keys, values.tolist(), strict=True)))
        require(groups[k]["initial_w4_sq"] * 1.00001 >= groups[k]["fitted_w4_sq"], "fit regressed")
    result = {
        "revision": MANIFEST["revision"],
        "parameters": sum(x["parameters"] for x in groups.values()),
        "tensors": sum(x["tensors"] for x in groups.values()),
        "groups": groups,
        "sums": dict(zip(keys, total.tolist(), strict=True)),
    }
    with o.result.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(result, indent=2, allow_nan=False), file=f)
    print("checked", result["tensors"], result["parameters"])
    print("sums", result["sums"])
    print(
        "relative_l2",
        (total[1:] / total[0]).sqrt().tolist(),
        "fitted_sse_change",
        float(total[2] / total[1] - 1),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tile", type=int, default=512)
    p.add_argument(
        "--trust-verified-files",
        action="store_true",
        help="only for previously verified unchanged snapshots",
    )
    run(p.parse_args())
