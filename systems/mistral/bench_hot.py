"""Counterbalanced expert placement replay with one prompt for placement and three unseen inputs."""

import argparse
import gc
import hashlib
import json
import time
from copy import copy
from pathlib import Path

import torch
from bench import PROMPTS

from sonata.local import tokenize
from sonata.mistral import TextConfig, read_config
from sonata.text import TextModel
from sonata.text_plan import choose

CALIBRATION = "Explain why the sky looks blue in one short sentence."


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


def assign(owners, n):
    for w, pool in owners:
        if n == 0:
            w.pop("hot", None)
        else:
            active = copy(pool)
            active.entries = dict(list(pool.entries.items())[:n])
            # Never admit an unobserved expert using the held-out requests.
            active.limit = len(active.entries)
            active.weight_bytes = sum(
                mat.numel() * mat.element_size()
                for matrices in active.entries.values()
                for mat in matrices
            )
            active.cpu_rows = active.device_rows = 0
            w["hot"] = active


def replay(net, ids, steps, forced=None):
    cache = net.cache(len(ids) + steps - 1)
    output = []
    times = []
    begin = time.perf_counter()
    x = ids
    for i in range(steps):
        logits = net.forward(x, cache, last_only=True)
        output.append(int(logits[-1].argmax()))
        times.append(time.perf_counter() - begin)
        x = [output[-1] if forced is None else forced[i]]
    return output, times


@torch.inference_mode()
def main(a):
    if len(a.counts) != 3 or a.counts[0] != 0 or not a.counts[2] > a.counts[1] > 0 or a.steps < 2:
        raise ValueError("supply zero and two increasing positive counts")
    torch.set_num_threads(a.threads)
    cfg = TextConfig(read_config(a.path))
    inputs, _, _ = tokenize(a.path, [CALIBRATION] + PROMPTS[:3], True)
    n = a.counts[-1]
    dtype, stage = choose(
        cfg,
        a.devices,
        a.dtype,
        a.layers,
        max(map(len, inputs)) + a.steps,
        0,
        None,
        a.cpu_experts,
        hot_experts=n,
    )
    net = TextModel.load(
        a.path,
        devices=[s.device for s in stage],
        counts=[s.end - s.begin for s in stage],
        dtype=dtype,
        cpu_experts=a.cpu_experts,
        hot_experts=n,
    )
    owners = [(w, w["hot"]) for w in net.layers if "hot" in w]
    report = {
        "torch": torch.__version__,
        "layers": [len(span) for _, span in net.stages],
        "devices": a.devices,
        "decoder": cfg.family,
        "dtype": a.dtype,
        "cpu_experts": a.cpu_experts,
        "threads": a.threads,
        "counts": a.counts,
        "steps": a.steps,
        "calibration_ids": inputs[0],
        "runs": [],
    }
    try:
        replay(net, inputs[0], 1)
        report["slots"] = [len(h.entries) for _, h in owners]
        report["reserved_mib"] = sum(h.weight_bytes for _, h in owners) / 2**20
        print("fixed slots", report["slots"], report["reserved_mib"], flush=True)
        for i, ids in enumerate(inputs[1:]):
            assign(owners, 0)
            reference, _ = replay(net, ids, a.steps)
            section = {
                "input_ids": ids,
                "input_sha256": digest(ids),
                "baseline_ids": reference,
                "options": [],
            }
            report["runs"].append(section)
            for k in a.counts[i:] + a.counts[:i]:
                assign(owners, k)
                gc.collect()
                result, t = replay(net, ids, a.steps, reference)
                layers = [w["hot"] for w, p in owners if "hot" in w]
                device = sum(h.device_rows for h in layers)
                routes = (
                    sum(h.cpu_rows + h.device_rows for h in layers)
                    if k
                    else (len(ids) + a.steps - 1) * len(owners) * cfg.top
                )
                r = {
                    "n": k,
                    "seconds": t,
                    "device_rows": device,
                    "routes": routes,
                    "decode_tps": (len(t) - 1) / (t[-1] - t[0]),
                    "ids": result,
                    "matches": sum(x == y for x, y in zip(result, reference, strict=True)),
                }
                section["options"].append(r)
                print(
                    i,
                    k,
                    round(t[0], 2),
                    round(r["decode_tps"], 4),
                    device,
                    r["matches"],
                    flush=True,
                )
                a.output.write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
                )
    finally:
        for w, h in owners:
            w["hot"] = h
        net.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--counts", type=int, nargs=3, default=[0, 1, 2])
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--devices", default="cuda:0,cuda:1")
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    p.add_argument(
        "--cpu-experts", choices=["packed", "bf16-fma", "bfloat16", "float32"], default="bf16-fma"
    )
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
