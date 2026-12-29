"""Validate the CUDA fit against ggml on disjoint, deterministic expert slices.

This measures reconstruction and linear algebra, never answer quality.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from codec import Encoder, Reference, repack, unpack
from source import MANIFEST, read, require, verify


def read_rows(root, table, name, count, start):
    tensors = [table[name + suffix] for suffix in (".weight", ".weight_scale")]
    require(count > 0 and 0 <= start <= tensors[0].shape[0] - count, "out of bounds")
    out = []
    for t in tensors:
        size = t.shape[1] * count
        with (root / t.file).open("rb") as f:
            f.seek(t.start + t.shape[1] * start)
            a = f.read(size)
        require(len(a) == size, "short source row")
        out.append(np.frombuffer(a, np.uint8).reshape(count, -1))
    return out


def squared(x):
    return float(np.square(x, dtype=np.float64).sum())


def sample(o, table, layer, eid, project, enc, ref):
    key = f"layers.{layer}.experts.{eid}.w{project}"
    m, k = table[key + ".weight"].shape
    n = m // o.stride
    row = 0 if n == m else (layer * 119 + eid * 31 + project * 61) % (m - n + 1)
    p, s = read_rows(o.snapshot, table, key, n, row)
    x = unpack(p, s)
    require(np.array_equal(x, ref.decode(repack(p, s), "mxfp4")), "MXFP4 repack mismatch")
    require(np.isfinite(x).all(), "nonfinite sample")
    std = ref.fit(x)
    initial = enc.encode(p, s, o.rounds, 0.0, 0)
    t = time.perf_counter_ns()
    own = enc.encode(p, s, o.rounds, o.blend, o.refinements)
    dt = time.perf_counter_ns() - t
    require(
        np.array_equal(own, enc.encode(p, s, o.rounds, o.blend, o.refinements)),
        "nondeterministic encoding",
    )
    require(std.shape == initial.shape == own.shape, "wrong output shape")
    b0 = ref.decode(std)
    b1 = ref.decode(initial)
    b2 = ref.decode(own)
    require(np.isfinite(b2).all(), "invalid fit")
    e0 = squared(b0 - x)
    e1 = squared(b1 - x)
    e2 = squared(b2 - x)
    require(np.isfinite(e2) and e2 > 0, "incorrect reconstruction")
    # A separate, fixed numerical test. Uses independent isotropic activations.
    rng = np.random.default_rng(9101 + 104729 * layer + eid)
    v = rng.standard_normal((x.shape[1], 16)).astype(np.float32)
    y = x @ v
    ew = np.sqrt(
        np.square(x, dtype=np.float64)
        + np.square(x, dtype=np.float64).reshape(-1, 256).mean(1).repeat(256).reshape(x.shape)
    )
    w0 = float(np.sum((b1 - x) ** 2 * ew))
    w2 = float(np.sum((b2 - x) ** 2 * ew))
    # Directly check the objective actually optimized, including the
    # per-block normalization used during weighted refinement.
    sigma = np.sqrt(np.square(x, dtype=np.float64).reshape(-1, 256).mean(1))
    w = 1 - o.blend + o.blend * ew / np.maximum(sigma, 1.0e-18).repeat(256).reshape(x.shape)
    a = float(np.sum((b1 - x) ** 2 * w))
    b = float(np.sum((b2 - x) ** 2 * w))
    require(b <= a * (1 + 1.0e-6) + 1e-18, "weighted refinement regressed")
    return {
        "initial_weighted": w0,
        "fit_weighted": w2,
        "sublayer": layer,
        "expert": eid,
        "projection": project,
        "row": row,
        "count": n,
        "columns": 2 * k,
        "weight_count": x.size,
        "bytes": own.size,
        "source_sq": squared(x),
        "ggml_sq": e0,
        "initial_sq": e1,
        "fit_sq": e2,
        "ref_weighted": float(np.sum((b0 - x) ** 2 * ew)),
        "output_sq": squared(y),
        "ref_output_sq": squared(b0 @ v - y),
        "fit_output_sq": squared(b2 @ v - y),
        "elapsed_ns": dt,
        "sha256": hashlib.sha256(own.tobytes()).hexdigest(),
    }


def run(o):
    if o.result.exists():
        raise FileExistsError(o.result)
    if not 1 <= o.stride <= 768 or not 0 <= o.rounds <= 16 or not 1 <= o.samples <= 512:
        raise ValueError("invalid sample size")
    table, layout = read(o.snapshot)
    layers = sorted(layout) if not o.layers else sorted(set(o.layers))
    require(set(layers).issubset(layout), "unexpected expert layer")
    files = {
        t.file
        for t in table.values()
        if t.name.startswith(tuple(f"layers.{i}.experts." for i in layers))
    }
    verify(o.snapshot, sorted(files))
    ref = Reference(o.ggml)
    with Encoder(o.library, o.gpu) as enc:
        data = []
        for layer in layers:
            for i in range(o.samples):
                eid = (17 + 137 * i + 43 * layer) % 512
                for j in (1, 2):
                    data.append(sample(o, table, layer, eid, j, enc, ref))
            current = data[-2 * o.samples :]
            print(
                "sublayer",
                layer,
                len(data),
                round(
                    100
                    * (1 - sum(x["fit_sq"] for x in current) / sum(x["ggml_sq"] for x in current)),
                    3,
                ),
                flush=True,
            )
    meta = {
        "source": MANIFEST["revision"],
        "rounds": o.rounds,
        "blend": o.blend,
        "refinements": o.refinements,
        "stride": o.stride,
        "samples": o.samples,
        "layers": layers,
        "records": data,
    }
    with o.result.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(meta, separators=(",", ":"), allow_nan=False), file=f)
    for a, b in (
        ("fit_sq", "ggml_sq"),
        ("fit_weighted", "ref_weighted"),
        ("fit_output_sq", "ref_output_sq"),
    ):
        print(
            a,
            "reduction %",
            round(100 * (1 - sum(x[a] for x in data) / sum(x[b] for x in data)), 5),
        )
    print("weights", sum(x["weight_count"] for x in data), "bytes", sum(x["bytes"] for x in data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--ggml", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--blend", type=float, default=0.75)
    p.add_argument("--refinements", type=int, default=3)
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--stride", type=int, default=8, help="use 1/N of each matrix's rows")
    p.add_argument("--gpu", type=int, default=0)
    run(p.parse_args())
