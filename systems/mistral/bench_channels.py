"""Select W4 channel scales on calibration states and test on other, fixed states.

This projection-level experiment keeps the W4 decoder and its token histories
fixed. It cannot estimate quality changes accumulated across multiple layers.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from bench_calibrate import CALIBRATION, EVALUATION, Projection, collect, encode
from torch.nn import functional as F

from sonata.local import tokenize
from sonata.text import TextModel
from sonata.text_weights import Weights, checkpoint

NAMES = ("qkv", "out", "gate_up", "down")


class Tap:
    def __init__(self, projection):
        self.op = projection
        self.samples = []

    def __call__(self, x):
        self.samples.append(x[-1:].clone())
        return self.op(x)


def fingerprint(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def measure(w, x, y, grid):
    truth = F.linear(x, w).float()
    ref = F.linear(y, w).float()
    magnitudes = x.float().abs().mean(0)

    def error(op, states, target):
        predicted = op(states).float()
        mse = (predicted - target).square().mean()
        return {"mse": float(mse), "relative_l2": float((mse / target.square().mean()).sqrt())}

    trials = []
    for i in range(grid + 1):
        alpha = i / grid
        q = Projection(w, magnitudes, alpha)
        results = error(q, x, truth)
        trials.append({"alpha": alpha, **results})
        del q
    choice = min(trials, key=lambda r: r["mse"])["alpha"]
    nonzero = min(trials[1:], key=lambda r: r["mse"])["alpha"]
    heldout = {}
    # Retain the best positive candidate even when the best overall is zero.
    for label, alpha in [("plain", 0.0), ("positive", nonzero)]:
        q = Projection(w, magnitudes, alpha)
        heldout[label] = {"alpha": alpha, **error(q, y, ref)}
    return {
        "shape": list(w.shape),
        "calibration_sha256": fingerprint(x),
        "evaluation_sha256": fingerprint(y),
        "trials": trials,
        "choice": choice,
        "heldout": heldout,
        "activation_peak_to_mean": float(magnitudes.max() / magnitudes.mean()),
    }


@torch.inference_mode()
def main(a):
    if a.steps < 2 or a.grid < 1 or len(set(a.inspect)) != len(a.inspect):
        raise ValueError("choose distinct layers, positive grid intervals and at least two steps")
    torch.cuda.set_device(a.device)
    torch.set_num_threads(4)
    prompts, _, _ = tokenize(a.path, CALIBRATION + EVALUATION, True)
    hashes = [encode(q) for q in prompts]
    if len(set(hashes)) != len(prompts):
        raise ValueError("prompt overlap")
    model = TextModel.load(a.path, devices=[a.device], dtype=torch.bfloat16, w4=128)
    try:
        if min(a.inspect) < 0 or max(a.inspect) >= len(model.layers):
            raise ValueError("layer is outside model")
        for idx in a.inspect:
            layer = model.layers[idx]
            if not all(n in layer for n in NAMES):
                raise ValueError("this diagnostic needs dense grouped W4 projections")
            for name in NAMES:
                layer[name] = Tap(layer[name])
        n = len(CALIBRATION)
        collect(model, prompts[:n], a.steps)
        final = collect(model, prompts[n:], a.steps)
        info = {
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(a.device),
            "decoder": model.config.family,
            "group": 128,
            "grid": a.grid,
            "steps": a.steps,
            "calibration": hashes[:n],
            "evaluation": hashes[n:],
            "hidden_sha256": fingerprint(final),
            "matrices": [],
        }
        start = time.perf_counter()
        with checkpoint(a.path) as source:
            weights = Weights(source, model.config, torch.bfloat16)
            for idx in a.inspect:
                raw = weights.layer(idx, a.device)
                gate, up, down = raw["ffn"]
                dense = {
                    "qkv": torch.cat([raw[k] for k in ("q", "k", "v")]),
                    "gate_up": torch.cat((gate, up)),
                    "down": down,
                    "out": raw["out"],
                }
                for key in NAMES:
                    samples = model.layers[idx][key].samples
                    if len(samples) != len(prompts) * a.steps:
                        raise ValueError("missing samples")
                    train = torch.cat(samples[: n * a.steps])
                    test = torch.cat(samples[n * a.steps :])
                    result = measure(dense[key], train, test, a.grid)
                    result.update(layer=idx, projection=key)
                    info["matrices"].append(result)
                    ratios = [v["relative_l2"] for v in result["heldout"].values()]
                    print(
                        idx,
                        key,
                        result["choice"],
                        round(result["activation_peak_to_mean"], 3),
                        *[round(v, 6) for v in ratios],
                        flush=True,
                    )
                    a.output.write_text(
                        json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8"
                    )
                del dense, raw, gate, up, down
        info["search_and_test_s"] = time.perf_counter() - start
        a.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8")
    finally:
        model.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--grid", type=int, default=8)
    p.add_argument("--inspect", type=int, nargs="+", default=[0, 16, 33])
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
