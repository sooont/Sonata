"""Optional W4 prompt projection for CUDA. Validate the installed int4pack layout first."""

from functools import cache

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _read(Q, S, r, k, N: tl.constexpr, K: tl.constexpr, G: tl.constexpr):
    # PyTorch inner_k_tiles=8 on CUDA. Each 8 x 128 tile has 128 packed words.
    block = (r // 8) * (K // 128) + k // 128
    word = (r % 8) * 16 + ((k % 8) // 2) * 4 + (k % 128) // 32
    shift = 4 * ((k // 8) % 4) + 16 * (k % 2)
    bits = tl.load(Q + block * 128 + word)
    code = ((bits >> shift) & 15) - 8
    m = 2 * ((k // G) * N + r)
    scale = tl.load(S + m).to(tl.float32)
    offset = tl.load(S + m + 1).to(tl.float32)
    return (code.to(tl.float32) * scale + offset).to(tl.bfloat16)


@triton.jit
def _expand(Q, S, W, N: tl.constexpr, K: tl.constexpr, G: tl.constexpr):
    p = tl.program_id(0)
    r = (p // (K // 128)) * 8 + tl.arange(0, 8)[:, None]
    k = (p % (K // 128)) * 128 + tl.arange(0, 128)[None, :]
    vals = _read(Q, S, r, k, N, K, G)
    tl.store(W + r * K + k, vals)


def expand(pack):
    n, k = pack.meta.shape[1], pack.meta.shape[0] * pack.group
    if (
        tuple(pack.data.shape) != (n // 8, k // 128, 32, 4)
        or pack.data.dtype != torch.int32
        or not pack.data.is_contiguous()
        or not pack.meta.is_contiguous()
        or n * k > 2**31 - 1
    ):
        raise ValueError("unsupported int4pack tensor layout")
    y = torch.empty(n, k, device=pack.data.device, dtype=torch.bfloat16)
    with torch.cuda.device(y.device):
        _expand[(n * k // 1024,)](pack.data, pack.meta, y, n, k, pack.group, num_warps=4)
    return y


@cache
def validate(device, group):
    from .w4 import Packed, quantize, unpack

    with torch.cuda.device(device), torch.inference_mode():
        gen = torch.Generator(device=device).manual_seed(4501)
        w = torch.randn(64, 512, device=device, dtype=torch.bfloat16, generator=gen)
        pack = Packed(w, group)
        dense = unpack(*quantize(w, group)).bfloat16()
        if not torch.equal(expand(pack), dense):
            raise RuntimeError("unsupported int4pack permutation. Disable fast prefill.")


def project(x, pack):
    return F.linear(x, expand(pack))
