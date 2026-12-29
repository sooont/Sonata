"""Placement of parallel paths on capability-described execution resources.

This layer does not inspect hardware types or call a compute library.
Every duration is in nanoseconds, and every capacity is in bytes.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Core:
    name: str
    capabilities: frozenset[str]
    capacity: int
    domain: int | None = None
    width: int = 1

    def __post_init__(self):
        if not self.name or self.capacity < 0 or self.width <= 0 or not self.capabilities:
            raise ValueError("invalid core")

    def supports(self, *required):
        return self.capabilities.issuperset(required)


@dataclass(frozen=True)
class Link:
    """Directed, measured latency for a transfer of n bytes."""

    sender: str
    receiver: str
    setup_ns: int
    bytes_per_second: int
    channel: str = ""

    def __post_init__(self):
        if self.setup_ns < 0 or self.bytes_per_second <= 0 or self.sender == self.receiver:
            raise ValueError("invalid link")

    def time(self, nbytes):
        if nbytes < 0:
            raise ValueError("negative size")
        return self.setup_ns + (nbytes * 10**9 + self.bytes_per_second - 1) // self.bytes_per_second


@dataclass(frozen=True)
class Choice:
    owner: str
    worker: str
    mode: str
    ns: int
    resident: int = 0
    spill: int = 0

    def __post_init__(self):
        if (
            not self.owner
            or not self.worker
            or not self.mode
            or min(self.ns, self.resident, self.spill) < 0
        ):
            raise ValueError("invalid choice")


def match(owners: Iterable[str], workers: Iterable[str], choices: Iterable[Choice]):
    """Minimize the sum of serial stage spans with one bank per worker.

    A small rectangular assignment problem. Missing edges are infeasible.
    Use a shortest augmenting path, with stable ties in caller order.
    Matching is exact for the supplied costs and constraints, which may be
    estimates of the runtime. This does not optimize across future requests.
    """
    owners, workers = tuple(owners), tuple(workers)
    n, m = len(owners), len(workers)
    if n == 0 or n > m or len(set(owners)) != n or len(set(workers)) != m:
        raise ValueError("invalid matching dimensions")
    candidates = {}
    for item in choices:
        key = item.owner, item.worker
        if item.owner not in owners or item.worker not in workers:
            raise ValueError("unknown resource")
        if key not in candidates or item.ns < candidates[key].ns:
            candidates[key] = item
    u = [0] * (n + 1)
    v = [0] * (m + 1)
    row = [0] * (m + 1)
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        row[0] = i
        best = [math.inf] * (m + 1)
        seen = set()
        col = 0
        while row[col]:
            seen.add(col)
            a = row[col]
            delta = math.inf
            dest = 0
            for k in range(1, m + 1):
                if k in seen:
                    continue
                offer = candidates.get((owners[a - 1], workers[k - 1]))
                if offer:
                    cost = offer.ns - u[a] - v[k]
                    if cost < best[k]:
                        best[k], prev[k] = cost, col
                if best[k] < delta:
                    delta, dest = best[k], k
            if not dest:
                raise ValueError("no feasible matching of stages to workers")
            for j in range(m + 1):
                if j in seen:
                    u[row[j]] += delta
                    v[j] -= delta
                else:
                    best[j] -= delta
            col = dest
        while col:
            source = prev[col]
            row[col] = row[source]
            col = source
    result = {}
    for j, i in enumerate(row[1:]):
        if i:
            key = owners[i - 1], workers[j]
            result[key[0]] = candidates[key]
    return tuple(result[a] for a in owners)


@dataclass(frozen=True)
class Stage:
    owner: str
    start: int
    stop: int
    main_bytes: int
    banks: int
    cache_bytes: int = 0

    def __post_init__(self):
        if (
            not 0 <= self.start < self.stop
            or min(self.main_bytes, self.banks, self.cache_bytes) < 0
        ):
            raise ValueError("invalid stage")


def allocate_helpers(workers, helpers):
    """Allocate disjoint portions of execution domains in physical proximity.

    Return half-open lane ranges. A domain can serve multiple workers and a
    worker can receive lanes from more than one domain.
    """
    workers, helpers = tuple(workers), tuple(helpers)
    if not workers:
        return {}
    if len({w.name for w in workers}) != len(workers) or len({h.name for h in helpers}) != len(
        helpers
    ):
        raise ValueError("duplicate core")
    used = {h.name: 0 for h in helpers}
    assigned = {w.name: [] for w in workers}
    # Give each worker one lane first, then fill in round-robin order.
    while True:
        changed = False
        for w in workers:
            free = [h for h in helpers if used[h.name] < h.width]
            if not free:
                break
            h = min(
                free,
                key=lambda h: (
                    h.domain is None or h.domain != w.domain,
                    used[h.name] / h.width,
                    h.name,
                ),
            )
            assigned[w.name].append(h.name)
            used[h.name] += 1
            changed = True
        if not changed:
            break
    if any(not x for x in assigned.values()):
        raise ValueError("insufficient helper lanes")
    base = {h.name: 0 for h in helpers}
    out = {}
    for w in workers:
        ranges = []
        for h in helpers:
            n = assigned[w.name].count(h.name)
            if n:
                start = base[h.name]
                base[h.name] += n
                ranges.append((h.name, start, start + n))
        out[w.name] = tuple(ranges)
    return out
