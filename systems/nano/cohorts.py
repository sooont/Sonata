"""Collect a joint four-stream miss histogram without storing token sequences.

For each possible prefix of the cold order, count missing projections
and distinct missing experts on each step. The token and expert identities
in a step are discarded. Visit totals still include prompt and warmup.
"""

from collections import defaultdict

import numpy as np
import torch
from engine import Profile
from source import require

FORMAT = "sonata.nano.misses.v1"
GRID = tuple(range(0, 513, 16))[:-1]


def distribution(counts, ids, grid=GRID):
    rows = np.asarray(ids)
    counts = np.asarray(counts)
    require(
        counts.shape == (512,)
        and counts.dtype.kind in "iu"
        and counts.min() >= 0
        and counts.max() < 10**12
        and rows.ndim == 3
        and rows.shape[1:] == (4, 10)
        and rows.dtype.kind in "iu"
        and 0 < len(rows) <= 8192
        and rows.min() >= 0
        and rows.max() < 512
        and np.all(np.diff(np.sort(rows, axis=2).astype(np.int64), axis=2) > 0),
        "invalid expert groups",
    )
    # The hot order breaks ties by smaller expert id, like budget_placement.
    order = np.argsort(-counts.astype(np.int64), kind="stable")[::-1]
    position = np.empty(512, dtype=np.int32)
    position[order] = np.arange(512)
    ranks = np.sort(position[rows].reshape(len(rows), -1), axis=1)
    first = np.diff(ranks, axis=1, prepend=-1) != 0
    result = {}
    for size in grid:
        cold = ranks < size
        total = cold.sum(1)
        distinct = (cold & first).sum(1)
        codes, counts = np.unique(total * 41 + distinct, return_counts=True)
        result[str(size)] = [
            [int(c // 41), int(c % 41), int(n)] for c, n in zip(codes, counts, strict=True)
        ]
    return result


class Cohorts(Profile):
    def __init__(self):
        super().__init__()
        self.rows = defaultdict(list)

    def __call__(self, block, ids):
        super().__call__(block, ids)
        if ids.shape == (4, 10):
            self.rows[block].append(ids.clone())

    def finish(self, kind, steps, revision, order=None):
        if order is None:
            counts = self.result()
        else:
            require(
                order["format"] == FORMAT
                and order["revision"] == revision
                and order["kind"] != kind
                and "observed_on" not in order,
                "rank experts on an independent calibration split",
            )
            counts = order["counts"]
        require(set(counts) == {str(k) for k in self.rows}, "missing groups")
        samples = steps - 1 + 4
        hist = {}
        for block in sorted(self.rows):
            values = torch.stack(self.rows.pop(block)).cpu().numpy()
            require(len(values) == samples, "unexpected four-row group count")
            key = str(block)
            hist[key] = distribution(counts[key], values)
        return {
            "format": FORMAT,
            "revision": revision,
            "kind": kind if order is None else order["kind"],
            **({"observed_on": kind} if order is not None else {}),
            "samples": samples,
            "counts": counts,
            "histogram": hist,
        }
