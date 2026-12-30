"""Test AWQ-style channel scaling on one W4 output projection with held-out states.

The quantizer, grid, prompt split and CUDA operators belong to this experiment.
See https://arxiv.org/html/2306.00978v5 for the published objective.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from bench import PROMPTS
from bench_head import assess
from torch.nn import functional as F

from sonata.local import tokenize
from sonata.text import TextModel
from sonata.w4 import Packed, refine

CALIBRATION = [
    "用一句话说明为什么潮汐每天出现的时间会变。",
    "Write an example of a Python generator that returns squares.",
    "Translate the following sentence to French. The train is due at noon.",
    "A bike travels 12 km in 45 minutes. How far in 90 minutes at this speed?",
    "周六下午要和同事讨论项目延期，拟一封简短邀请。",
    "What is the difference between a process and a thread?",
    "列出三个容易混淆的英语介词，并各举一例。",
    "Explain RAM to a child who has just used a computer for the first time.",
]
EVALUATION = PROMPTS + [
    "一条河上游下了一夜雨，为什么下游第二天才涨水？",
    "Return a JSON array of four common tools and their uses.",
    "Write a bash command to print the five longest lines of a file.",
    "翻译成英文。为方便来访者，请把路标放到街角。",
]


def encode(arr):
    return hashlib.sha256(json.dumps(arr).encode()).hexdigest()


def collect(net, questions, steps):
    states = []
    for tokens in questions:
        cache = net.cache(len(tokens) + steps)
        cache.capture_hidden = True
        x = tokens
        for _ in range(steps):
            logits = net.forward(x, cache, last_only=True)
            states.append(cache.hidden[-1:].clone())
            x = [int(logits[-1].argmax())]
    return torch.cat(states).contiguous()


class Projection:
    def __init__(self, w, magnitude, alpha):
        self.scale = None
        if alpha:
            scale = magnitude.clamp_min(1e-5).pow(alpha)
            scale = scale / (scale.max() * scale.min()).sqrt()
            self.scale = scale
            scaled = torch.empty_like(w)
            for a, b in zip(w.split(512), scaled.split(512), strict=True):
                b.copy_(a.float() * scale)
            w = scaled
        self.packed = Packed(w, 128)

    def __call__(self, x):
        if self.scale is not None:
            x = (x.float() / self.scale).bfloat16()
        return self.packed(x)


@torch.inference_mode()
def main(a):
    if a.steps < 2 or a.repeats < 3 or a.grid < 1:
        raise ValueError("increase the number of steps, timing repeats or grid intervals")
    torch.set_num_threads(4)
    torch.cuda.set_device(a.device)
    prompts, _, _ = tokenize(a.path, CALIBRATION + EVALUATION, True)
    keys = [encode(q) for q in prompts]
    if len(set(keys)) != len(prompts):
        raise ValueError("prompts must be disjoint")
    net = TextModel.load(a.path, devices=[a.device], dtype=torch.bfloat16, w4=128)
    try:
        w = net.head
        report = {
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(a.device),
            "decoder": net.config.family,
            "shape": list(w.shape),
            "group": 128,
            "steps": a.steps,
            "grid": a.grid,
            "repeats": a.repeats,
            "calibration": keys[: len(CALIBRATION)],
            "evaluation": keys[len(CALIBRATION) :],
            "trials": [],
            "heldout": {},
        }

        def scores(fn, x):
            return torch.cat([fn(z) for z in x.split(2)]).float()

        def dense(x):
            return F.linear(x, w)

        x = collect(net, prompts[: len(CALIBRATION)], a.steps)
        truth = scores(dense, x)
        magnitudes = x.float().abs().mean(0)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for i in range(a.grid + 1):
            alpha = i / a.grid
            fn = Projection(w, magnitudes, alpha)
            mse = float((scores(fn, x) - truth).square().mean())
            report["trials"].append({"alpha": alpha, "mse": mse})
            print("calibrate", alpha, mse, flush=True)
            del fn
        choice = min(report["trials"], key=lambda r: r["mse"])["alpha"]
        report["search_s"] = time.perf_counter() - begin
        report["alpha"] = choice
        # No held-out input participates in the scale choice.
        y = collect(net, prompts[len(CALIBRATION) :], a.steps)
        report["hidden_sha256"] = hashlib.sha256(
            y.view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()
        expected = scores(dense, y)
        for tag, alpha in [("plain", 0.0), ("scaled", choice)]:
            projection = Projection(w, magnitudes, alpha)

            def corrected(z, view=projection):
                return refine(z, view(z), w, 128)

            for key, fn in [(tag, projection), (tag + "_r128", corrected)]:
                row = assess(fn, y, expected, 2, a.repeats)
                row["mse"] = float((scores(fn, y) - expected).square().mean())
                report["heldout"][key] = row
                print(key, row["mse"], row["same"], row["mean_tv"], row["median_ms"], flush=True)
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    finally:
        net.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--grid", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
