"""Choose where to run a stage's independent branch.

Only supported operations, bytes, adjacency, horizons and measured time
enter placement. An adapter translates core names into runtime objects.
"""

from dataclasses import dataclass
from itertools import pairwise

from .cores import Choice, allocate_helpers, match


@dataclass(frozen=True)
class Shape:
    # These are per routed block. The owner holds fixed trunk state.
    bytes_per_bank: int
    entries: int
    selected: int
    router_bytes: int
    in_bytes: int
    reduced_bytes: int
    out_bytes: int
    # Additional bytes that must stay with a bank, for example the cost
    # of upgrading a subset of resident rows to a higher precision.
    resident_extra: int = 0
    min_resident: int = 1

    def __post_init__(self):
        if (
            not 0 < self.selected <= self.entries
            or type(self.resident_extra) is not int
            or self.resident_extra < 0
            or type(self.min_resident) is not int
            or not 1 <= self.min_resident <= self.entries
            or self.bytes_per_bank % self.entries
            or min(
                self.bytes_per_bank,
                self.in_bytes,
                self.out_bytes,
                self.reduced_bytes,
                self.router_bytes,
            )
            < 1
        ):
            raise ValueError("invalid sparse block")


@dataclass(frozen=True)
class Plan:
    paths: tuple
    helpers: dict
    alternatives: tuple
    free: dict

    @property
    def ns(self):
        return sum(p.ns for p in self.paths)


def solve(
    cores,
    stages,
    shape,
    batch,
    rates,
    links,
    *,
    policy="auto",
    reserve=0,
    offload=0,
    times=None,
    start=None,
    transfer_times=None,
    helper_mode="execute",
    share=0,
):
    """Solve one placement for stages run in order.

    A full bank group may be assigned once to each worker. The estimate
    counts the larger of two simultaneous paths. Measured spans override
    it when supplied. Each worker's feasible spill is rounded to whole
    entries. More than one helper can supply the lanes of a worker.
    """
    cores, stages = tuple(cores), tuple(stages)
    table = {c.name: c for c in cores}
    owners = [p.owner for p in stages]
    if (
        len(table) != len(cores)
        or len(set(owners)) != len(stages)
        or batch < 1
        or policy not in ("auto", "serial", "local", "late", "early")
        or min(reserve, offload) < 0
        or type(offload) is not int
        or type(batch) is not int
        or type(reserve) is not int
        or helper_mode not in ("execute", "stage")
        or type(share) is not int
        or not 0 <= share < shape.entries
        or (
            share
            and (
                policy != "late"
                or offload
                or times is not None
                or shape.resident_extra
                or shape.min_resident > 1
            )
        )
    ):
        raise ValueError("invalid placement inputs")
    if not stages or any(a.stop != b.start for a, b in pairwise(stages)):
        raise ValueError("expected adjacent stages")
    for p in stages:
        if p.owner not in table or not table[p.owner].supports("trunk", "merge"):
            raise ValueError("unsupported trunk assignment")
    workers = [w.name for w in cores if w.supports("bank")]
    helpers = [c for c in cores if c.supports("auxiliary")]
    if any(rates.get(k, 0) <= 0 for k in set(owners + workers)):
        raise ValueError("missing bandwidth estimate")
    unit = shape.bytes_per_bank // shape.entries
    free = {w: table[w].capacity - reserve for w in set(owners + workers)}
    for p in stages:
        if share and not table[p.owner].supports("bank"):
            raise ValueError("local shard needs expert support")
        free[p.owner] -= p.main_bytes + p.cache_bytes + share * p.banks * unit
    if min(free.values(), default=0) < 0:
        raise ValueError("fixed state and scratch exceed capacity")
    timing = times or {}
    paths = transfer_times or {}
    starts = start or {}
    quotes = []

    def ns(key, n):
        return (n * 10**9 + rates[key] - 1) // rates[key]

    for p in stages:
        a = p.owner
        for b in workers:
            total = p.banks * (shape.entries - share)
            if p.banks == 0 and a != b:
                continue
            main = ns(a, p.main_bytes // (p.stop - p.start))
            touched = batch * shape.selected * unit
            touched += (
                batch * shape.selected * shape.resident_extra + shape.entries - 1
            ) // shape.entries
            local = touched * share // shape.entries
            work = ns(b, touched - local)
            main += ns(a, local)
            modes = ("local",) if a == b else ("early", "late")
            if a == b and (policy == "serial" or (a, b, "serial") in timing):
                modes = ("local", "serial")
            for mode in modes:
                if policy != "auto" and mode != policy:
                    continue
                route = b if mode == "early" else a
                if not table[route].supports("select"):
                    continue
                if a != b and ((a, b) not in links or (b, a) not in links):
                    continue
                # The fixed owner reservation includes routing. Reserve an
                # extra copy on a remote selector so independently chosen
                # assignments cannot overcommit memory even during startup.
                extra = p.banks * shape.router_bytes if mode == "early" else 0
                extra += p.banks * shape.resident_extra
                cold = max(offload, total - (free[b] - extra) // unit)
                if cold > total - p.banks * shape.min_resident or (cold and (share or not helpers)):
                    continue
                resident = (total - cold) * unit + extra
                select = ns(route, shape.router_bytes)
                travel = 0
                if a != b:
                    n = shape.in_bytes if mode == "early" else shape.reduced_bytes
                    if share:
                        # Preserve ordered, per-route results until the final reduction.
                        travel = links[a, b].time(n * batch) + links[b, a].time(
                            shape.out_bytes * batch * shape.selected
                        )
                    else:
                        travel = paths.get(
                            (a, b, mode),
                            links[a, b].time(n * batch) + links[b, a].time(shape.out_bytes * batch),
                        )
                # Count a shared memory bottleneck once for colocated branches.
                if a == b:
                    span = main + select + work
                elif mode == "early":
                    span = max(main, travel + select + work)
                else:
                    span = select + max(main, travel + work)
                estimate = span * p.banks
                if cold:
                    # A uniform miss prior until traces for this precise policy exist.
                    payload = batch * shape.selected * unit * cold // total
                    # Helpers can execute or stage the misses. Charge a lower
                    # bound using the fastest admissible path.
                    if helper_mode == "execute":
                        candidates = [
                            ns(h.name, payload) for h in helpers if rates.get(h.name, 0) > 0
                        ]
                    else:
                        candidates = [
                            links[h.name, b].time(payload) for h in helpers if (h.name, b) in links
                        ]
                    if not candidates:
                        continue
                    estimate += min(candidates) * p.banks
                if times is not None and (a, b, mode) not in timing:
                    continue
                duration = timing.get((a, b, mode), estimate)
                if type(duration) != int or duration < 0:
                    raise ValueError("bad duration")
                duration += max(0, starts.get(b, 0) - starts.get(a, 0))
                quotes.append(Choice(a, b, mode, duration, resident, cold))
    chosen = match(owners, workers, quotes)
    for path in chosen:
        free[path.worker] -= path.resident
    if sum(p.spill * unit for p in chosen) > sum(h.capacity for h in helpers):
        raise ValueError("insufficient auxiliary storage")
    active = [table[p.worker] for p in chosen if p.spill and helper_mode == "execute"]
    return Plan(chosen, allocate_helpers(active, helpers), tuple(quotes), free)
