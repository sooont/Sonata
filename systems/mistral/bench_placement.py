"""Equal-memory Mixtral expert placement, calibrated on prompts disjoint from evaluation.

The three policies share BF16 source weights and a fixed number of GPU expert
slots per stage. Calibration and placement changes are timed outside decode.
"""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from bench import PROMPTS
from bench_hot import replay

from sonata.experts import HotExperts, dispatch
from sonata.local import tokenize
from sonata.mistral import TextConfig, read_config
from sonata.residency import allocate, cost
from sonata.text import TextModel
from sonata.text_ops import swiglu
from sonata.text_plan import choose

CALIBRATION = [
    "Why does rain fall from clouds? Give a short answer.",
    "用一句话解释为什么有时会听见回声。",
    "Write a Python function that returns the largest odd number in a list.",
    "Translate into English: 收到文件后请先核对总页数。",
]
NAMES = ("uniform", "frequency", "latency")


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


class Trace:
    """Observe only decode selections. Returning no hits keeps all experts on the CPU."""

    def __init__(self):
        self.rows = []

    def select(self, _, picks):
        if len(picks) == 1:
            self.rows.append(picks[0].tolist())
        return {}


def load_selection(w, tier, selection):
    for old in list(tier.entries):
        if old not in selection:
            del tier.entries[old]
    tier.limit = len(selection)
    tier.select(w["experts"], torch.tensor([selection], dtype=torch.long))
    if sorted(tier.entries) != sorted(selection):
        raise ValueError("incomplete placement")
    tier.weight_bytes = sum(v.nbytes for t in tier.entries.values() for v in t)
    tier.cpu_rows = tier.device_rows = 0
    w["hot"] = tier


def profile(net, layer, tier, row, repeats):
    """Use the same two real experts throughout the local 0/1/2-hit timing trial."""
    k = net.config.top
    dev = tier.device
    x = torch.randn(1, net.config.dim, dtype=layer["host_dtype"])
    active = x.to(dev, net.dtype)
    picks = torch.tensor([row])
    weights = x.new_full((1, k), 1 / k)
    pools = []
    for hits in range(k + 1):
        part = HotExperts(dev, net.dtype, hits)
        load_selection(layer, part, row[:hits])
        pools.append(part)
    torch.cuda.synchronize(dev)
    samples = [[] for _ in pools]
    for i in range(repeats + 2):
        for j in range(len(pools)):
            h = (j + i) % len(pools)
            layer["hot"] = pools[h]
            t = time.perf_counter()
            value = dispatch(layer, x, picks, weights, swiglu, device_x=active)
            torch.cuda.synchronize(dev)
            ms = (time.perf_counter() - t) * 1000
            if not torch.isfinite(value).all():
                raise ValueError("nonfinite expert")
            if i >= 2:
                samples[h].append(ms)
    layer.pop("hot")
    return samples


def sync(net):
    for device, _ in net.stages:
        torch.cuda.synchronize(device)


def install(net, owners, plan):
    sync(net)
    begin = time.perf_counter()
    for (_, tier), group in zip(owners, plan, strict=True):
        for key in list(tier.entries):
            if key not in group:
                del tier.entries[key]
    for (w, tier), group in zip(owners, plan, strict=True):
        load_selection(w, tier, group)
    sync(net)
    return time.perf_counter() - begin


@torch.inference_mode()
def main(a):
    if min(a.steps, a.calibration_steps) < 2 or a.repeats < 1 or a.timings < 3:
        raise ValueError("at least two steps, one repeat and three timing samples required")
    torch.manual_seed(43)
    torch.set_num_threads(a.threads)
    cfg = TextConfig(read_config(a.path))
    if cfg.family != "mixtral" or cfg.top != 2:
        raise ValueError("this benchmark assumes two-route Mixtral")
    prompts, _, _ = tokenize(a.path, CALIBRATION + PROMPTS[:3], True)
    if min(map(len, prompts)) < 2 or len({digest(p) for p in prompts}) != len(prompts):
        raise ValueError("calibration and evaluation prompts must be disjoint")
    dtype, stages = choose(
        cfg,
        a.devices,
        "bfloat16",
        a.layers,
        max(map(len, prompts)) + max(a.steps, a.calibration_steps),
        0,
        None,
        "bf16-fma",
        hot_experts=a.per_layer,
    )
    devices = [s.device for s in stages]
    depth = [s.end - s.begin for s in stages]
    if not all(d.startswith("cuda") for d in devices):
        raise ValueError("use explicit CUDA stages")
    net = TextModel.load(
        a.path,
        devices=devices,
        counts=depth,
        dtype=dtype,
        cpu_experts="bf16-fma",
        hot_experts=a.per_layer,
    )
    owners = [(w, w["hot"]) for w in net.layers]
    report = {
        "torch": torch.__version__,
        "layers": depth,
        "devices": devices,
        "experts": cfg.experts,
        "per_layer": a.per_layer,
        "steps": a.steps,
        "repeats": a.repeats,
        "threads": a.threads,
        "cpu_experts": "bf16-fma",
        "dtype": "bfloat16",
        "calibration_steps": a.calibration_steps,
        "calibration_hashes": [digest(p) for p in prompts[: len(CALIBRATION)]],
        "runs": [],
    }
    try:
        for w, _ in owners:
            w["hot"] = Trace()
        begin = time.perf_counter()
        for ids in prompts[: len(CALIBRATION)]:
            replay(net, ids, a.calibration_steps)
        traces = [w.pop("hot").rows for w, _ in owners]
        if any(len(g) != (a.calibration_steps - 1) * len(CALIBRATION) for g in traces):
            raise ValueError("decode trace shape")
        report.update(calibration_s=time.perf_counter() - begin, traces=traces)
        print("calibration", report["calibration_s"], flush=True)
        profile_start = time.perf_counter()
        raw = [
            profile(net, w, tier, obs[0], a.timings)
            for (w, tier), obs in zip(owners, traces, strict=True)
        ]
        table = [[statistics.median(sample) for sample in layer] for layer in raw]
        report.update(profile_s=time.perf_counter() - profile_start, timings_ms=raw)
        plans = {}
        for name in NAMES:
            plan = allocate(
                traces,
                depth,
                cfg.experts,
                a.per_layer,
                costs=table if name == "latency" else None,
                uniform=name == "uniform",
            )
            estimate = sum(cost(*parts) for parts in zip(traces, plan, table, strict=True))
            plans[name] = {"resident": plan, "estimate_ms": estimate}
            print(name, list(map(len, plan)), round(estimate, 2), flush=True)
        report["plans"] = plans
        held = prompts[len(CALIBRATION) :]
        targets = [replay(net, ids, a.steps)[0] for ids in held]
        for rep in range(a.repeats):
            for index, ids in enumerate(held):
                order = list(NAMES if rep % 2 == 0 else reversed(NAMES))
                group = {
                    "input_sha256": digest(ids),
                    "baseline_ids": targets[index],
                    "repeat": rep,
                    "options": [],
                }
                report["runs"].append(group)
                for name in order[index:] + order[:index]:
                    setup = install(net, owners, plans[name]["resident"])
                    reserved = {
                        d: sum(h.weight_bytes for _, h in owners if str(h.device) == d)
                        for d in devices
                    }
                    actual, seconds = replay(net, ids, a.steps, targets[index])
                    rates = (a.steps - 1) / (seconds[-1] - seconds[0])
                    rows = sum(h.device_rows for _, h in owners)
                    total = rows + sum(h.cpu_rows for _, h in owners)
                    same = sum(x == y for x, y in zip(actual, targets[index], strict=True))
                    entry = {
                        "policy": name,
                        "install_s": setup,
                        "resident_bytes": reserved,
                        "input_tokens": len(ids),
                        "ids": actual,
                        "same": same,
                        "seconds": seconds,
                        "decode_tps": rates,
                        "device_rows": rows,
                        "routes": total,
                    }
                    group["options"].append(entry)
                    print(
                        rep, index, name, round(rates, 3), rows, total, same, reserved, flush=True
                    )
                    a.output.write_text(
                        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
                    )
    finally:
        net.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--devices", default="cuda:0,cuda:1")
    p.add_argument("--layers", nargs="+", type=int)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--calibration-steps", type=int, default=13)
    p.add_argument("--timings", type=int, default=5)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--per-layer", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
