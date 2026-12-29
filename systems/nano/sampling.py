"""Batched nucleus sampling with a complete-distribution fallback.

Only take the short path if the leading candidates cover the requested
probability. The cutoff is still based on the whole vocabulary. Use one
independent seeded stream per request for both paths.
"""

import random

import numpy as np
import torch


def choose(cumulative, indices, p, quantile):
    """Inverse CDF over the smallest prefix whose total mass reaches p."""
    last = min(len(cumulative) - 1, int(cumulative.searchsorted(p, side="left")))
    mass = cumulative[last]
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("invalid probability mass")
    selected = min(last, int(cumulative.searchsorted(quantile * mass, side="right")))
    return int(indices[selected])


class Nucleus:
    def __init__(self, shortlist=128):
        if type(shortlist) is not int or not 2 <= shortlist <= 4096:
            raise ValueError("invalid shortlist size")
        self.shortlist = shortlist
        self.calls = self.rows = self.fallbacks = 0

    def __call__(self, logits, jobs):
        if logits.ndim != 2 or logits.size(0) != len(jobs) or logits.dtype != torch.float32:
            raise ValueError("expected one FP32 row per request")
        if all(j.temperature == 0 for j in jobs):
            return logits.argmax(-1).tolist()
        temps = [j.temperature for j in jobs]
        if min(temps) < 1e-7:
            # Explicit greedy rows also work in a mixed batch.
            out = []
            for row, j in zip(logits, jobs, strict=True):
                if j.temperature == 0:
                    out.append(int(row.argmax()))
                elif j.temperature < 1e-7:
                    centered = row - row.max()
                    # Below the FP32 range only the maximum has finite mass.
                    values = centered.double().div(j.temperature).softmax(-1).float()
                    out.append(self.sample(values[None, :], [j])[0])
                else:
                    out.append(self(row[None, :], [j])[0])
            return out
        div = temps[0] if all(v == temps[0] for v in temps) else logits.new_tensor(temps)[:, None]
        return self.sample((logits / div).softmax(-1), jobs)

    def sample(self, probs, jobs):
        self.calls += 1
        self.rows += len(jobs)
        n = probs.shape[-1]
        if not 1 <= n <= 2**24:
            raise ValueError("token id exceeds exact FP32 integer range")
        k = min(n, self.shortlist)
        top, ids = probs.topk(k, dim=-1, sorted=True)
        # A single transfer returns both probabilities and exact token ids.
        host = torch.cat((top, ids.float()), -1).cpu().numpy()
        sums = host[:, :k].cumsum(axis=1, dtype=np.float64)
        out = []
        for i, j in enumerate(jobs):
            if j.generator is None:
                j.generator = random.Random(j.seed)
            quantile = j.generator.random()
            p = j.top_p
            # A strict margin rules out a tie at the shortlist boundary.
            # top_p=1 means full support even if rounding pushed mass over 1.
            if k < n and (
                p == 1 or sums[i, -1] < p or host[i, k - 1] >= host[i, int(sums[i].searchsorted(p))]
            ):
                self.fallbacks += 1
                values, indices = probs[i].sort(descending=True, stable=True)
                cumulative = values.cumsum(0, dtype=torch.float64)
                if p == 1:
                    mass = cumulative[-1]
                else:
                    pos = torch.searchsorted(cumulative, p).clamp_max_(n - 1)
                    mass = cumulative.index_select(0, pos.view(1))[0]
                rank = torch.searchsorted(cumulative, mass * quantile, right=True).clamp_max_(n - 1)
                out.append(int(indices.index_select(0, rank.view(1))[0]))
            else:
                out.append(choose(sums[i], host[i, k:], np.inf if p == 1 else p, quantile))
        return out
