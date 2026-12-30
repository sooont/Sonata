"""Timestral inference for numeric targets with no external covariates."""

import argparse
import itertools
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .mistral import read_config
from .text import partition
from .text_ops import norm, rotate
from .text_weights import checkpoint


def stats(x, valid):
    """Causal sample moments accumulated in FP64, including missing measurements."""
    x = x.double().masked_fill(~valid, 0)
    count = valid.cumsum(-1)
    mean = x.cumsum(-1) / count.clamp_min(1)
    previous = F.pad(mean[:, :-1], (1, 0))
    var = ((x - mean) * (x - previous) * valid).cumsum(-1) / (count - 1).clamp_min(1)
    return mean, var.clamp_min(0).sqrt()


def finite_tails(x):
    """Clip overflowing tail probabilities to the last finite quantile for this time."""
    bad = ~x.isfinite()
    low = x.masked_fill(bad, float("inf")).amin(-1, keepdim=True)
    high = x.masked_fill(bad, -float("inf")).amax(-1, keepdim=True)
    edge = torch.where(x > 0, high, low)
    return torch.where(x.isinf(), edge.masked_fill(edge.isinf(), 0), x)


def project(x, block):
    a, b, r = block
    return F.linear(F.silu(F.linear(x, *a)), *b) + F.linear(x, *r)


class ForecastModel:
    """One context and any number of synchronized target variables per request."""

    @classmethod
    def load(cls, path, devices=("cpu",)):
        with checkpoint(path) as data:
            return cls(read_config(path), data, devices)

    def __init__(self, p, source, devices):
        from .mistral import forecast_spec

        forecast_spec(p)
        self.config = p
        d = self.dim = p["d_model"]
        self.heads = p["num_heads"]
        self.head = d // self.heads
        self.levels = p["quantile_knots"]
        self.mid = self.levels.index(0.5)
        self.eps = p["norm_eps"]
        self.patch = p["patch_size"]
        self.start, self.end = devices[0], devices[-1]

        def get(key, device, *shape):
            tensor = source[key]
            if tensor.shape != tuple(shape) or tensor.dtype != torch.float32:
                raise ValueError(f"unexpected Timestral tensor {key}")
            return tensor.to(device)

        def mlp(name, ins, outs, bias, device):
            def pair(op, m, n):
                key = f"{name}.{op}_layer."
                return get(key + "weight", device, m, n), get(
                    key + "bias", device, m
                ) if bias else None

            return (
                pair("hidden", 4 * d, ins),
                pair("output", outs, 4 * d),
                pair("residual", outs, ins),
            )

        self.stem = mlp("representation.patch_proj", 2 * self.patch, d, True, self.start)
        self.query = get("representation.forecast_query", self.start, d)
        self.output = mlp("head.projection", d, self.patch * len(self.levels), False, self.end)
        self.final = get("transformer.out_norm.scale", self.end, d)
        self.stages = []
        schedule = p["block_schedule"]
        hidden = p["mlp_hidden_dim"]
        for device, ids in partition(len(schedule), devices):
            group = []
            for i in ids:
                prefix = f"transformer.layers.{i}."
                mixers = []
                for j, axis in enumerate(schedule[i].split("_")):
                    base = prefix + f"attns.{j}."
                    mixers.append(
                        (
                            axis,
                            get(prefix + f"attn_norms.{j}.scale", device, d),
                            get(base + "wQKV.weight", device, 3 * d, d),
                            get(base + "_gate.weight", device, d, d),
                            get(base + "wO.weight", device, d, d),
                        )
                    )
                group.append(
                    (
                        mixers,
                        get(prefix + "mlp_norm.scale", device, d),
                        get(prefix + "mlp.w12.weight", device, 2 * hidden, d),
                        get(prefix + "mlp.w3.weight", device, d, hidden),
                    )
                )
            self.stages.append((device, group))

    def transform(self, x, used):
        length = x.size(1)
        first = used.any(0).int().argmax()
        visible = F.pad(used.cummax(1).values, (0, length - used.size(1)), value=True)
        h = self.head
        for device, blocks in self.stages:
            x = x.to(device)
            ok = visible.to(device)
            ids = torch.arange(length, device=device)
            time_mask = ids[:, None] >= ids
            time_mask = (time_mask & ok[:, None, :]) | torch.eye(
                length, dtype=torch.bool, device=device
            )
            across = ok.T[:, None, :] | torch.eye(len(x), dtype=torch.bool, device=device)
            width = int(h * self.config["rope_partial_factor"])
            freq = 1.0 / (
                self.config["rope_theta"]
                ** (torch.arange(0, width, 2, device=device).float() / width)
            )
            phase = torch.outer(
                (ids - first.to(device)).float(), F.pad(freq, (0, (h - width) // 2))
            )
            table = phase.cos(), phase.sin(), None
            for attns, scale, up, down in blocks:
                for axis, weight, proj, gate, out in attns:
                    z = norm(x, weight, self.eps)
                    temporal = axis == "time"
                    if not temporal:
                        z = z.transpose(0, 1)
                    # Timestral's fused projection stores the head number as the innermost index.
                    q, k, v = (
                        F.linear(z.contiguous(), proj)
                        .view(*z.shape[:2], 3, h, self.heads)
                        .permute(2, 0, 1, 4, 3)
                        .contiguous()
                        .transpose(2, 3)
                        .unbind()
                    )
                    attend = F.scaled_dot_product_attention
                    if temporal:
                        q, k = rotate(q, table, False), rotate(k, table, False)
                        n = used.size(1)
                        prefix = attend(
                            q[:, :, :n], k[:, :, :n], v[:, :, :n], time_mask[:, None, :n, :n]
                        )
                        suffix = attend(q[:, :, n:], k, v, time_mask[:, None, n:])
                        y = torch.cat((prefix, suffix), dim=2)
                    else:
                        y = attend(q, k, v, across[:, None])
                    y = y.transpose(1, 2).reshape_as(z) * F.linear(z, gate).sigmoid()
                    x = x + F.linear(y if temporal else y.transpose(0, 1), out)
                a, b = F.linear(norm(x, scale, self.eps), up).chunk(2, -1)
                x = x + F.linear(a * F.silu(b), down)
        return norm(x, self.final, self.eps)

    def spread(self, z):
        p = self.levels
        mid = self.mid
        center = z[..., mid : mid + 1]
        width = (
            z.new_tensor([b - a for a, b in itertools.pairwise(p)])
            * self.config["quantile_width_factor"]
        )
        lower = F.softplus(z[..., :mid]) * width[:mid]
        upper = F.softplus(z[..., mid + 1 :]) * width[mid:]
        return torch.cat(
            (center - lower.flip(-1).cumsum(-1).flip(-1), center, center + upper.cumsum(-1)), -1
        )

    def predict(self, x, mask, steps):
        k = self.patch
        p = self.config
        end = slice(k - 1, None, k)
        loc, scale = stats(x, mask)
        means = loc[:, end].float().unsqueeze(-1)
        std = scale[:, end].clamp_min(p["minimum_scale"]).float().unsqueeze(-1)
        valid = mask.unflatten(1, (-1, k))
        patches = ((x.unflatten(1, (-1, k)) - means) / std).asinh().masked_fill(~valid, 0)
        tokens = project(torch.cat([patches, (~valid).float()], -1), self.stem)
        query = self.query.expand(len(x), steps, -1)
        hidden = self.transform(torch.cat((tokens, query), 1), valid.any(-1))
        logits = project(hidden[:, -steps:], self.output)
        relative = self.spread(logits.view(len(x), steps, k, -1)).sinh().to(self.start)
        origin, base = means[:, -1:, :, None], std[:, -1:, :, None]
        anchor = finite_tails(relative * base + origin)
        if steps == 1:
            return anchor[:, 0]
        # Feed only the median back into the moments. Merge an entire patch at
        # once, so the work after the transformer is linear in the horizon.
        z = (anchor - origin) / base
        med = (anchor[..., self.mid].double() - origin[..., 0]) / base[..., 0]
        mass = mask.sum(1, keepdim=True).double()
        center = loc[:, -1:]
        m2 = (x.double() - center).masked_fill(~mask, 0).square().sum(1, keepdim=True)
        limit = math.sqrt(torch.finfo(torch.float32).max) / 1000
        location, units = [origin[:, 0, :, 0]], [base[:, 0, :, 0]]
        initial = center
        for j in range(steps - 1):
            sigma = (m2 / (mass - 1).clamp_min(1)).sqrt().clamp_min(p["minimum_scale"])
            feedback = (med[:, j] * sigma + center - initial).clamp(-limit, limit) + initial
            group = feedback.mean(-1, keepdim=True)
            delta = group - center
            m2 = (
                m2
                + (feedback - group).square().sum(-1, keepdim=True)
                + delta.square() * mass * k / (mass + k)
            )
            mass = mass + k
            center = center + delta * k / mass
            location.append(center.float())
            units.append((m2 / (mass - 1)).sqrt().clamp_min(p["minimum_scale"]).float())
        relative = z * torch.stack(units, 1)[..., None] + torch.stack(location, 1)[..., None]
        return finite_tails(relative).flatten(1, 2)

    def raw(self, x, valid, horizon):
        minimum, maximum = (
            x.masked_fill(~valid, torch.inf).amin(1),
            x.masked_fill(~valid, -torch.inf).amax(1),
        )
        radius = stats(x, valid)[1][:, -1].float().clamp_min(self.config["minimum_scale"]) * 1e4
        results = []
        left = math.ceil(horizon / self.patch)
        while left:
            count = min(left, self.config["block_size"])
            y = self.predict(x, valid, count)
            results.append(y)
            left -= count
            if left:
                keep = self.config["context_length"]
                median = y[..., self.mid]
                x = torch.cat((x, median.masked_fill(median.abs() >= 1e30, 0)), 1)[:, -keep:]
                valid = F.pad(valid, (0, y.size(1)), value=True)[:, -keep:]
        return torch.cat(results, 1)[:, :horizon].clamp(
            (minimum - radius)[:, None, None], (maximum + radius)[:, None, None]
        )

    @torch.inference_mode()
    def forecast(self, series, horizon, symmetric=True):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon must be positive")
        x = torch.as_tensor(series, dtype=torch.float32, device=self.start)
        if x.ndim == 1:
            x = x[None]
        if x.ndim != 2 or min(x.shape) == 0 or x.isinf().any():
            raise ValueError("expected nonempty arrays of measurements")
        x = x[:, -self.config["context_length"] :]
        valid = x.isfinite()
        if not valid.any(1).all():
            raise ValueError("each target needs an observed measurement")
        nonnegative = ~(x < 0).any(1)
        pad = (-x.size(1)) % self.patch
        x = F.pad(torch.nan_to_num(x), (pad, 0))
        valid = F.pad(valid, (pad, 0))
        y = self.raw(x, valid, horizon)
        if symmetric:
            y = 0.5 * (y - self.raw(-x, valid, horizon).flip(-1))
        if not torch.isfinite(y).all():
            raise ValueError("forecast outside numeric range")
        return torch.where(nonnegative[:, None, None], y.clamp_min(0), y)


def main(argv):
    p = argparse.ArgumentParser(prog="sonata forecast", description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument(
        "--series",
        type=Path,
        required=True,
        help="JSON vector or variables by time, null marks a missing point",
    )
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--devices", default="cpu")
    p.add_argument("--threads", type=int)
    p.add_argument("--all-quantiles", action="store_true")
    a = p.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    try:
        values = json.loads(a.series.read_bytes())
        if values and not isinstance(values[0], list):
            values = [values]
        series = [[float("nan") if z is None else float(z) for z in row] for row in values]
        model = ForecastModel.load(a.checkpoint, a.devices.split(","))
        result = model.forecast(series, a.horizon)
        out = {"median": result[..., model.mid].tolist()}
        if a.all_quantiles:
            out.update(levels=model.levels, quantiles=result.tolist())
        print(json.dumps(out, allow_nan=False))
    except (ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError) as error:
        p.error(str(error))
