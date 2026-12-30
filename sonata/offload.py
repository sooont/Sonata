"""Allocate host entries across banks using measured execution times.

No device API is needed. A measurement records the number of missing
jobs, the number of distinct missing entries and the observed service
time. A histogram counts their joint occurrence at a proposed cold size.
"""

import math
from bisect import bisect_left
from collections import namedtuple

from .precision import allocate_widths

Choice = namedtuple("Choice", "entries policy time")


def interpolate(xs, costs, k):
    i = bisect_left(xs, k)
    if i == len(xs) or k < xs[0]:
        raise ValueError("load outside timing curve")
    right = xs[i]
    if k == right:
        return costs[right]
    left = xs[i - 1]
    t = (k - left) / (right - left)
    return costs[left] * (1 - t) + costs[right] * t


class ServiceCurve:
    """Interpolate measured loads, treating deduplication as a property of a path."""

    def __init__(self, points, *, reuse=False):
        values = dict(points)
        if (0, 0) not in values:
            raise ValueError("time the no-miss case too")
        for (jobs, entries), value in values.items():
            if (
                type(jobs) is not int
                or type(entries) is not int
                or not 0 <= entries <= jobs
                or bool(jobs) != bool(entries)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError("invalid measured cost")
        # Purely distinct misses give the ordinary transfer curve. For
        # shared entries, use the best available measured duplicate case.
        base = {a: t for (a, b), t in values.items() if a == b}
        if len(base) < 2:
            raise ValueError("measure at least one nonempty workload")
        self.xs = sorted(base)
        self.base = base
        self.reuse = reuse
        self.measured = values
        slopes = [(t - base[b]) / (a - b) for (a, b), t in values.items() if a != b and b in base]
        # Never infer a negative cost for an extra projection from noise.
        self.additional = max(0.0, sum(slopes) / len(slopes)) if slopes else 0.0

    def __call__(self, jobs, entries):
        if (
            type(jobs) is not int
            or type(entries) is not int
            or not 0 <= entries <= jobs <= self.xs[-1]
            or bool(jobs) != bool(entries)
        ):
            raise ValueError("invalid miss counts")
        if (jobs, entries) in self.measured:
            return self.measured[jobs, entries]
        k = entries if self.reuse else jobs
        return interpolate(self.xs, self.base, k) + (jobs - k) * self.additional


def place_banks(histograms, budget, resident, curves, samples, quantum=1):
    """Return exact-budget choices in the same order as the supplied banks.

    A fixed path per bank keeps the plan replayable without a host decision
    inside the forward pass. All times must be in the same unit. The
    objective is additive for sequential banks. No optimality is claimed
    for overlapped banks or for a change in the request distribution.
    """
    if (
        not curves
        or type(quantum) is not int
        or quantum < 1
        or type(budget) is not int
        or budget < 0
        or budget % quantum
        or not math.isfinite(resident)
        or resident <= 0
        or type(samples) is not int
        or samples < 1
    ):
        raise ValueError("invalid capacity or timing data")
    banks = []
    for table in histograms:
        choices = {}
        for width, bins in table.items():
            if type(width) is not int or width < 0 or width % quantum:
                raise ValueError("unaligned bank size")
            if not bins or sum(count for _, _, count in bins) != samples:
                raise ValueError("mismatched histogram size")
            if any(
                type(count) is not int
                or count < 1
                or type(jobs) is not int
                or type(entries) is not int
                or not 0 <= entries <= min(width, jobs)
                or bool(entries) != bool(jobs)
                for jobs, entries, count in bins
            ):
                raise ValueError("invalid histogram")
            if not width:
                cost, policy = resident, "resident"
            else:
                cost, policy = min(
                    (math.fsum(fn(j, u) * n for j, u, n in bins) / samples, name)
                    for name, fn in curves.items()
                )
            choices[width // quantum] = Choice(width, policy, cost)
        banks.append(choices)
    costs = [{n: choice.time for n, choice in bank.items()} for bank in banks]
    which = allocate_widths(costs, budget // quantum)
    return tuple(bank[i] for bank, i in zip(banks, which, strict=True))
