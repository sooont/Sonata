"""Prompt projection timing with W4 weights and BF16 activations. Synthetic inputs."""

import argparse
import json
import statistics
from functools import partial
from pathlib import Path

import torch
import triton
import triton.language as tl

from sonata.int4tiles import _read, expand, project, validate
from sonata.w4 import Packed


@triton.jit
def _tiled(
    X,
    Q,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    REORDER: tl.constexpr,
):
    # Adjacent blocks share one tile of weights in L2.
    pid = tl.program_id(0)
    groups = tl.cdiv(M, BM)
    rows = pid % groups * BM + tl.arange(0, BM)
    cols = pid // groups * BN + tl.arange(0, BN)
    kk = tl.arange(0, 128)
    words = tl.arange(0, 16)
    nibble = tl.arange(0, 8)
    # Map the 8 nibbles in each of 16 physical words to logical K.
    order = (kk // 8 % 4) * 32 + kk // 32 * 2 + (kk % 4) * 8 + kk % 8 // 4
    accum = tl.full((BM, BN), 0, tl.float32)
    for block in range(K // 128):
        if REORDER:
            xx = tl.load(
                X + rows[:, None] * K + block * 128 + order[None, :],
                mask=rows[:, None] < M,
                other=0.0,
            )
            ptr = ((cols // 8) * (K // 128) + block) * 128 + cols % 8 * 16
            raw = tl.load(Q + ptr[:, None] + words[None, :])
            code = tl.reshape(
                ((raw[:, :, None] >> (nibble[None, None, :] * 4)) & 15) - 8, (BN, 128)
            )
            scale = tl.load(S + 2 * (block * N + cols)).to(tl.float32)
            center = tl.load(S + 2 * (block * N + cols) + 1).to(tl.float32)
            ww = (code.to(tl.float32) * scale[:, None] + center[:, None]).to(tl.bfloat16)
        else:
            ix = block * 128 + kk
            xx = tl.load(X + rows[:, None] * K + ix[None, :], mask=rows[:, None] < M, other=0.0)
            ww = _read(Q, S, cols[:, None], ix[None, :], N, K, 128)
        accum = tl.dot(xx, tl.trans(ww), acc=accum)
    tl.store(Y + rows[:, None] * N + cols[None, :], accum.to(tl.bfloat16), mask=rows[:, None] < M)


def tiled(x, pack, config=(64, 64, 4, 2, True)):
    m, k = x.shape
    n = pack.meta.shape[1]
    bm, bn, warps, stages, reorder = config
    if (
        pack.group != 128
        or k != pack.meta.shape[0] * 128
        or n % bn
        or x.device != pack.meta.device
        or x.dtype != torch.bfloat16
        or max(n * k, m * k, m * n) > 2**31 - 1
    ):
        raise ValueError("unsupported W4 tiled geometry")
    out = x.new_empty(m, n)
    with torch.cuda.device(x.device):
        _tiled[(triton.cdiv(m, bm) * (n // bn),)](
            x.contiguous(),
            pack.data,
            pack.meta,
            out,
            m,
            n,
            k,
            bm,
            bn,
            reorder,
            num_warps=warps,
            num_stages=stages,
        )
    return out


def time_call(fn, rep):
    for _ in range(3):
        fn()
    samples = []
    for _ in range(rep):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(10):
            fn()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) / 10)
    return samples


@torch.inference_mode()
def main(a):
    validate(torch.device("cuda", 0), 128)
    torch.manual_seed(818)
    report = {"torch": torch.__version__, "device": torch.cuda.get_device_name(), "cases": []}
    for n, k in [(6144, 4096), (4096, 4096), (28672, 4096), (4096, 14336)]:
        w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * (k**-0.5)
        pack = Packed(w, 128)
        dense = expand(pack)
        for m in a.tokens:
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            expected = torch.nn.functional.linear(x, dense).float()
            options = {
                "dense": partial(torch.nn.functional.linear, x, dense),
                "expand": partial(project, x, pack),
                "native": partial(pack, x),
            }
            for cfg in [
                (64, 64, 4, 2, False),
                (64, 64, 4, 2, True),
                (64, 128, 4, 2, True),
                (128, 64, 4, 2, True),
                (64, 32, 4, 3, True),
                (64, 64, 4, 3, True),
                (128, 64, 8, 2, True),
            ]:
                options[str(cfg)] = partial(tiled, x, pack, cfg)
            case = {"m": m, "n": n, "k": k, "timings": {}}
            report["cases"].append(case)
            for name, fn in options.items():
                y = fn().float()
                diff = y - expected
                rel = float(diff.norm() / expected.norm())
                peak = float(diff.abs().max())
                if not rel < 0.02:
                    raise ValueError((n, k, m, name, peak, rel))
                t = time_call(fn, a.repeat)
                case["timings"][name] = {
                    "ms": t,
                    "relative": rel,
                    "peak": peak,
                    "same": int((diff == 0).sum()),
                }
            print(
                [m, n, k],
                [round(statistics.median(z["ms"]), 4) for z in case["timings"].values()],
                flush=True,
            )
            a.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
