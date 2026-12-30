"""Cooperative CUDA decode over non-overlapping KV tiles. One row per live query head."""

import torch
import triton
import triton.language as tl


@triton.jit
def _split(
    Q,
    K,
    V,
    Valid,
    Part,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    M0: tl.constexpr,
    H: tl.constexpr,
    KV: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
):
    # A KV head is shared by a group of queries. Keep its tile on chip for both products.
    part = tl.program_id(0)
    group = tl.program_id(1)
    row = group // KV
    h = group % KV
    g: tl.constexpr = H // KV
    qi = tl.arange(0, 16)
    s = part * T + tl.arange(0, T)
    d = tl.arange(0, D)
    j = (row * H + h * g + qi) * N + part
    active = tl.load(Valid + row * M0 + s)
    if tl.max(active.to(tl.int32), 0) > 0:
        q = tl.load(Q + row * Q0 + (h * g + qi[:, None]) * Q1 + d[None, :], qi[:, None] < g, 0.0)
        k = tl.load(K + row * K0 + h * K1 + s[None, :] * D + d[:, None])
        score = tl.dot(q, k) * SCALE
        score = tl.where(active[None, :], score, -float("inf"))
        m = tl.max(score, axis=1)
        p = tl.exp2(score - m[:, None])
        denom = tl.sum(p, axis=1)
        v = tl.load(V + row * V0 + h * V1 + s[:, None] * D + d[None, :])
        z = tl.dot(p.to(v.dtype), v)
        tl.store(Part + j[:, None] * (D + 2) + d[None, :], z, qi[:, None] < g)
        tl.store(Part + j * (D + 2) + D, m, qi < g)
        tl.store(Part + j * (D + 2) + D + 1, denom, qi < g)
    else:
        tl.store(Part + j * (D + 2) + D, -float("inf"), qi < g)
        tl.store(Part + j * (D + 2) + D + 1, 0.0, qi < g)


@triton.jit
def _merge(Part, Y, N: tl.constexpr, D: tl.constexpr, PAD: tl.constexpr):
    i = tl.program_id(0)
    p = tl.arange(0, PAD)
    d = tl.arange(0, D)
    off = (i * N + p) * (D + 2)
    m = tl.load(Part + off + D, p < N, -float("inf"))
    l = tl.load(Part + off + D + 1, p < N, 0.0)
    high = tl.max(m, 0)
    scale = tl.where(l > 0.0, tl.exp2(m - high), 0.0)
    divisor = tl.sum(l * scale, 0)
    z = tl.load(Part + off[:, None] + d[None, :], l[:, None] > 0.0, 0.0)
    tl.store(Y + i * D + d, tl.sum(z * scale[:, None], 0) / tl.maximum(divisor, 1.0))


def decode(q, k, v, valid, tile=64):
    """Split the context across thread blocks, then combine the local softmax numerators."""
    b, h, seq, d = q.shape
    kv, size = k.shape[1:3]
    if (
        seq != 1
        or d != 128
        or not b
        or not kv
        or h % kv
        or not 1 <= h // kv <= 16
        or tile not in (64, 128, 256)
        or not 0 < size <= 8192
        or size % tile
        or valid.shape != (b, 1, 1, size)
        or valid.dtype != torch.bool
        or valid.stride(-1) != 1
        or not q.is_cuda
        or any(x.device != q.device for x in (k, v, valid))
        or q.stride(-1) != 1
        or any(x.dtype != torch.bfloat16 for x in (q, k, v))
        or any(x.shape != (b, kv, size, d) or x.stride()[-2:] != (d, 1) for x in (k, v))
        or any(x.shape[0] * x.stride(0) >= 2**31 for x in (q, k, v))
    ):
        raise ValueError("unsupported split KV layout")
    n = size // tile
    part = torch.empty((b, h, n, d + 2), dtype=torch.float32, device=q.device)
    y = torch.empty((b, h, 1, d), device=q.device, dtype=q.dtype)
    with torch.cuda.device(q.device):
        _split[(n, b * kv)](
            q,
            k,
            v,
            valid,
            part,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            valid.stride(0),
            h,
            kv,
            n,
            tile,
            d,
            1.4426950408889634 * d**-0.5,
            num_warps=4,
        )
        _merge[(b * h,)](part, y, n, d, triton.next_power_of_2(n), num_warps=4)
    return y
