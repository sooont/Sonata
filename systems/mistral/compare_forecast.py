"""Compare local Timestral weights with the independently installed publisher package."""

import argparse
import json
from pathlib import Path

import torch
from timestral import TimestralForecaster

from sonata.forecast import ForecastModel


@torch.inference_mode()
def compare(path, devices):
    torch.set_num_threads(6)
    reference = TimestralForecaster.from_pretrained(path, device="cpu", local_files_only=True)
    model = ForecastModel.load(path, devices)
    torch.manual_seed(111)
    t = torch.arange(353, dtype=torch.float32)
    signal = 12 + torch.sin(t * 0.2) + 0.002 * t
    gap = signal.clone()
    gap[62:97] = torch.nan
    matrix = torch.stack((gap, torch.cos(0.08 * t), 0.01 * torch.randn(len(t))))
    matrix[2, :73] = torch.nan
    samples = [
        (signal[:33], 8),
        (signal, 96),
        (matrix, 72),
        (t[:130] * 0 - 2, 32),
        (t[:14] * 0.01, 1056),
    ]
    report = {
        "torch": torch.__version__,
        "devices": devices,
        "reference_commit": "a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff",
        "runs": [],
    }
    for series, horizon in samples:
        expected = (
            reference.forecast(series.reshape(1, -1, series.shape[-1]), prediction_length=horizon)
            .quantiles[0]
            .cpu()
        )
        y = model.forecast(series, horizon).cpu()
        delta = (y - expected).abs()
        r = {
            "shape": list(y.shape),
            "context": series.shape[-1],
            "horizon": horizon,
            "max_abs": float(delta.max()),
            "mean_abs": float(delta.mean()),
            "median_max_abs": float(delta[..., 10].max()),
            "monotone": bool((y.diff(dim=-1) >= 0).all()),
        }
        print(r, flush=True)
        assert torch.isfinite(y).all() and r["monotone"]
        report["runs"].append(r)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--devices", default="cpu")
    opt = p.parse_args()
    result = compare(opt.path, opt.devices.split(","))
    opt.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
