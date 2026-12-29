"""Offline per-expert output error calibration at fixed IQ2 activations.

Keep bounded calibration activations in RAM only. Load a single pair of
banks at a time after releasing the inference graph. Use the publisher's
MXFP4 payload, the production IQ2 archive and the same activation kernel
for the two sides of each projection comparison.
"""

import json
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch
from cuda_exec import Bank, CUDAExperts
from engine import Profile, counts_by_block
from graph import Store
from mixed import native, select
from pack import K
from source import MANIFEST, blocks, require

from sonata.precision import allocate_widths, upgrade_order

FORMAT = "sonata.nano.precision.v1"
METHODS = ("frequency", "energy", "greedy")
WIDTHS = (0, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def signature(o):
    return {
        "revision": MANIFEST["revision"],
        "dense_bits": o.dense_bits,
        "head_bits": o.head_bits or o.dense_bits,
        "fused": o.fused,
        "archive": "IQ2_XXS",
        "reference": "MXFP4",
    }


def trained(data, o):
    require(
        data.get("format") == FORMAT and data.get("settings") == signature(o),
        "incompatible error profile",
    )
    require(data["kind"] != getattr(o, "kind", None), "use a disjoint precision calibration set")
    orders = data["orders"]
    require(set(orders) == set(METHODS), "missing rankings")
    for method in METHODS:
        select(data["counts"], 1, orders[method])
    return orders


def allocate(score, groups, method, number):
    require(
        score["widths"] == list(WIDTHS) and number in WIDTHS,
        "stage allocation requires a calibrated width",
    )
    out = {}
    for layers in groups:
        curves = []
        for k in layers:
            detail = score["by_layer"][str(k)]
            require(detail["initial"] > 0, "missing calibration energy")
            # Normalize each layer by its error at zero upgrades so a large
            # output norm in one layer cannot dominate a different layer.
            curves.append(
                {n: v / detail["initial"] for n, v in zip(WIDTHS, detail[method], strict=True)}
            )
        widths = allocate_widths(curves, len(layers) * number)
        out.update(zip(layers, widths, strict=True))
    return out


def accumulate(gram, ids, delta):
    """For each token add only the co-selected top-k row pairs."""
    d = delta.double()
    products = torch.bmm(d, d.transpose(1, 2)).cpu().numpy()
    index = ids.cpu().numpy()
    np.add.at(gram, (index[:, :, None], index[:, None, :]), products)


def residual(gram, order, widths=WIDTHS):
    """Sum the submatrix for the remaining low-bit experts."""
    g = gram[np.ix_(order, order)]
    return [float(g[n:, n:].sum()) for n in widths]


def rank(gram, counts):
    # Tiny accumulation asymmetries must not drive a tie.
    g = (gram + gram.T) * 0.5
    return {
        "frequency": np.argsort(-np.asarray(counts), kind="stable").tolist(),
        "energy": np.argsort(-g.diagonal(), kind="stable").tolist(),
        "greedy": upgrade_order(g),
    }


def reference_bank(store, layer, device):
    # This bank is used one layer at a time with per-route output enabled.
    # No IQ2 entry can be selected, so its payload pointers may be null.
    empty = torch.empty(0, dtype=torch.uint8, device=device)
    return SimpleNamespace(
        device=device,
        table=torch.arange(512, 1024, device=device, dtype=torch.int32),
        up=empty,
        down=empty,
        cold_count=0,
        lanes=True,
        shard=False,
        pinned=[],
        mx=[native(store, layer, range(512), p).to(device) for p in K],
    )


def compare_bank(store, layer, block, o, queue, rows):
    device = queue.device
    baseline = Bank(o.archive, block, device, check=False)
    baseline.repack_lanes(o.library)
    reference = reference_bank(store, layer, device)
    gram = np.zeros((512, 512), np.float64)
    total = 0.0
    for start in range(0, len(rows[0]), queue.capacity):
        z, ids, coef = (t[start : start + queue.capacity].to(device) for t in rows)
        a = queue.project(baseline, z, ids, coef, per_route=True)
        b = queue.project(reference, z, ids, coef, per_route=True)
        delta = (b.double() - a.double()) * coef.double().unsqueeze(2)
        accumulate(gram, ids, delta)
        total += float(delta.sum(1).square().sum())
    require(
        np.isfinite(gram).all()
        and total > 0
        and np.isclose(total, gram.sum(), rtol=1e-9, atol=1e-12),
        "inconsistent reconstruction energy",
    )
    return gram


class ErrorProfile(Profile):
    def __init__(self):
        super().__init__()
        self.inputs = defaultdict(list)

    def observe(self, block, latent, ids, coef):
        # Static relay buffers are overwritten by the next layer.
        self.inputs[block].append((latent.clone(), ids.clone(), coef.clone()))

    def fit(self, o):
        counts = self.result()
        calibrated = None
        if o.score_upgrades:
            data = json.loads(o.score_upgrades.read_text(encoding="utf-8"))
            calibrated = trained(data, o)
        orders = {m: {} for m in METHODS} if calibrated is None else calibrated
        cfg = json.loads((o.snapshot / "params.json").read_text(encoding="utf-8"))
        mapping = blocks(cfg["hybrid_layer_pattern"])
        require(
            set(mapping.values()) == set(self.inputs) == set(counts_by_block(counts)),
            "missing inputs",
        )
        for d in o.devices:
            torch.cuda.synchronize(d)
        # Clone into host storage before releasing device-side activations.
        saved = {}
        for k in sorted(self.inputs):
            saved[k] = tuple(torch.cat(z).cpu() for z in zip(*self.inputs.pop(k), strict=True))
            hits = torch.bincount(saved[k][1].long().flatten(), minlength=512).tolist()
            require(hits == counts[str(k)], "route count mismatch")
        torch.cuda.empty_cache()
        dev = torch.device("cuda", o.devices[0])
        store = Store(o.snapshot, check=False)
        queue = CUDAExperts(o.library, dev, max_tokens=128)
        queue.wide_rows = True
        total = 0.0
        summary = {m: np.zeros(len(WIDTHS)) for m in METHODS}
        per_layer = {}
        try:
            with torch.cuda.device(dev):
                for layer, block in mapping.items():
                    gram = compare_bank(store, layer, block, o, queue, saved.pop(block))
                    entry = str(block)
                    if calibrated is None:
                        for method, indices in rank(gram, counts[entry]).items():
                            orders[method][entry] = indices
                    initial = float(gram.sum())
                    total += initial
                    per_layer[entry] = {"initial": initial}
                    for method in METHODS:
                        values = residual(gram, orders[method][entry])
                        summary[method] += values
                        per_layer[entry][method] = values
                    print(
                        "calibrated" if calibrated is None else "evaluated",
                        block,
                        round(initial, 3),
                        flush=True,
                    )
        finally:
            queue.close()
        score = {
            "initial": total,
            "widths": list(WIDTHS),
            "residual_fraction": {k: (v / total).tolist() for k, v in summary.items()},
            "by_layer": per_layer,
        }
        report = {"kind": o.kind, "settings": signature(o), "score": score}
        if calibrated is None:
            report.update(format=FORMAT, counts=counts, orders=orders)
        else:
            report.update(format=FORMAT + ".evaluation", trained_on=data["kind"])
        print(
            "residual fractions at 32",
            {k: round(float(v[WIDTHS.index(32)] / total), 5) for k, v in summary.items()},
            flush=True,
        )
        return report
