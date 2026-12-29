"""Capacity-constrained partition of an ordered list of stages."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Schedule:
    stops: tuple[int, ...]
    service: tuple[int, ...]
    resident: tuple[int, ...]

    @property
    def latency(self):
        return sum(self.service)

    @property
    def period(self):
        return max(self.service, default=0)

    def makespan(self, groups):
        if type(groups) is not int or groups < 1:
            raise ValueError("expected at least one microbatch")
        return self.latency + (groups - 1) * self.period


def partition_costs(times, sizes, capacity, groups, fixed=None):
    """Choose consecutive nonempty ranges, in the given core order.

    times[j][i] and sizes[j][i] describe block i on core j. Include a
    non-overlapped transfer or other fixed stage cost in fixed[j].
    The objective assumes a stream of independent, equally shaped groups,
    deterministic stage service and no contention between stages.
    """
    m = len(times)
    n = len(times[0]) if m else 0
    if fixed is None:
        fixed = (0,) * m
    if (
        not 1 <= m <= n
        or len(sizes) != m
        or len(capacity) != m
        or len(fixed) != m
        or type(groups) is not int
        or groups < 1
        or any(len(row) != n for row in (*times, *sizes))
        or any(
            type(x) is not int or x < 0 for row in (*times, *sizes, capacity, fixed) for x in row
        )
    ):
        raise ValueError("invalid block cost table")
    # At a fixed endpoint a slower and longer prefix cannot improve
    # any completion. Keep only the frontier in (period,latency).
    frontier = {0: [Schedule((), (), ())]}
    for j in range(m):
        offers = {}
        for start, previous in frontier.items():
            duration = fixed[j]
            occupancy = 0
            for i in range(start, n - (m - j - 1)):
                duration += times[j][i]
                occupancy += sizes[j][i]
                if occupancy > capacity[j]:
                    break
                if j == m - 1 and i + 1 != n:
                    continue
                choices = offers.setdefault(i + 1, {})
                for plan in previous:
                    child = Schedule(
                        (*plan.stops, i + 1), (*plan.service, duration), (*plan.resident, occupancy)
                    )
                    prior = choices.get(child.period)
                    if prior is None or (child.latency, child.stops) < (prior.latency, prior.stops):
                        choices[child.period] = child
        frontier = {}
        for stop, choices in offers.items():
            kept = []
            for peak in sorted(choices):
                p = choices[peak]
                if not kept or p.latency < kept[-1].latency:
                    kept.append(p)
            frontier[stop] = kept
    if n not in frontier:
        raise ValueError("no feasible resident split under these capacities")
    return min(frontier[n], key=lambda p: (p.makespan(groups), p.period, p.stops))
