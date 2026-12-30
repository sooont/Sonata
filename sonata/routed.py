"""Device-resident W4 expert dispatch for small decode batches.

Rows are (token, top-k slot), not expert IDs. Each program reads the
current choice from the device, including during CUDA graph replay.
"""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _selected(
    X,
    Q,
    S,
    Picks,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    TOP: tl.constexpr,
    P: tl.constexpr,
    ROWS: tl.constexpr,
    WORDS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    slot = tl.program_id(1)
    branch = tl.program_id(2)
    matrix = tl.load(Picks + slot).to(tl.int64) * P + branch
    data = Q + matrix * (N * K // 8)
    meta = S + matrix * (2 * N * (K // G))
    x = X + (slot // TOP) * K
    # Invert inner_k_tiles=8 once per word. Each word contains four
    # adjacent pairs spaced 8 apart. The whole word uses the same scale.
    acc = tl.full((ROWS, WORDS), 0.0, tl.float32)
    for i in range(0, K // 8, WORDS):
        t = i + tl.arange(0, WORDS)
        first = (t // 16) * 128 + (t % 4) * 32 + ((t // 4) % 4) * 2
        offset = (
            (row // 8)[:, None] * K
            + (t // 16)[None, :] * 128
            + (row % 8)[:, None] * 16
            + (t % 16)[None, :]
        )
        words = tl.load(data + offset)
        m = 2 * ((first // G)[None, :] * N + row[:, None])
        scale = tl.load(meta + m).to(tl.float32)
        center = tl.load(meta + m + 1).to(tl.float32)
        for j in tl.static_range(4):
            for parity in tl.static_range(2):
                q = ((words >> (4 * j + 16 * parity)) & 15) - 8
                w = (q.to(tl.float32) * scale + center).to(tl.bfloat16)
                a = tl.load(x + first + j * 8 + parity)
                acc += w.to(tl.float32) * a.to(tl.float32)[None, :]
    tl.store(Y + (slot * P + branch) * N + row, tl.sum(acc, axis=1))


class _Bank:
    """Keep each packed matrix once, with contiguous views for eager prefill."""

    def __init__(self, count, parts, example):
        self.parts = parts
        self.n = example.meta.size(1)
        self.k = example.meta.size(0) * example.group
        self.group = example.group
        self.q = example.data.new_empty((count, parts, *example.data.shape))
        self.s = example.meta.new_empty((count, parts, *example.meta.shape))

    def insert(self, i, parts):
        for j, matrix in enumerate(parts):
            matrix.data = self.q[i, j].copy_(matrix.data)
            matrix.meta = self.s[i, j].copy_(matrix.meta)

    def project(self, x, picks, top):
        count = picks.numel()
        y = x.new_empty((count, self.parts, self.n))
        words = min(64, (self.k & -self.k) // 8)
        _selected[(self.n, count, self.parts)](
            x,
            self.q,
            self.s,
            picks,
            y,
            self.n,
            self.k,
            self.group,
            top,
            self.parts,
            1,
            words,
            num_warps=2 if words >= 64 else 1,
        )
        return y


class Routed:
    """Stack experts as they are packed. No CPU read of router results."""

    def __init__(self, experts, count):
        first = next(experts)
        self.pair = _Bank(count, 2, first[0])
        self.proj = _Bank(count, 1, first[2])
        self.views = []
        self._add(first)
        for parts in experts:
            self._add(parts)

    def _add(self, parts):
        i = len(self.views)
        self.pair.insert(i, parts[:2])
        self.proj.insert(i, parts[2:])
        self.views.append(parts)

    def __call__(self, x, picks, weights):
        rows, top = picks.shape
        ids = picks.contiguous()
        with torch.cuda.device(x.device):
            gate, up = self.pair.project(x.contiguous(), ids, top).unbind(1)
            h = F.silu(gate) * up
            y = self.proj.project(h, ids, 1).view(rows, top, -1)
            parts = y * weights[..., None]
            # Preserve expert-ID order and BF16 rounding of the eager sum.
            if top == 2:
                return parts[:, 0] + parts[:, 1]
            indices = picks.argsort(-1)[..., None].expand_as(parts)
            ordered = parts.gather(1, indices)
            total = ordered[:, 0]
            for j in range(1, top):
                total = total + ordered[:, j]
            return total
