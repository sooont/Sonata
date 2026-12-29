"""Select reusable implementations for multiple request shapes.

A work item may bind one implementation at no additional cost or keep two
copies of the selector and dispatch by shape. Each extra copy costs one slot
in an adapter-specified memory budget. Durations are measured spans between
the common input and the join, not sums of overlapping operation times.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    fallback: str
    override: tuple[tuple[int, str], ...]
    weighted_ns: int

    def choose(self, width):
        for key, value in self.override:
            if width == key:
                return value
        return self.fallback


def by_shape(observed, budget, *, weights=None, margin_ppm=0):
    """Minimize weighted time under an equal-size selector replica budget.

    observed[item][width] maps the same two implementations to durations.
    Start with each item's best fixed route. The maximum possible reduction
    from an extra slot is independent across items. Grant the largest gains
    first. With zero margin this is exact for the stated problem. With a
    margin, stay on the fixed route at near ties to resist timing noise.
    """
    if (
        type(budget) is not int
        or budget < 0
        or type(margin_ppm) is not int
        or not 0 <= margin_ppm <= 10**6
        or not observed
    ):
        raise ValueError("invalid selection inputs")
    widths = set(next(iter(observed.values())))
    if weights is None:
        weights = dict.fromkeys(widths, 1)
    if (
        not widths
        or set(weights) != widths
        or any(
            type(w) is not int or w <= 0 or type(weights[w]) is not int or weights[w] < 1
            for w in widths
        )
    ):
        raise ValueError("invalid shape weights")
    fixed = {}
    bids = []
    for index, (item, cases) in enumerate(observed.items()):
        if set(cases) != widths:
            raise ValueError("missing measurements")
        names = tuple(sorted(next(iter(cases.values()))))
        if len(names) != 2 or not all(names):
            raise ValueError("expected two paths")
        for table in cases.values():
            if tuple(sorted(table)) != names or any(
                type(t) is not int or t < 0 for t in table.values()
            ):
                raise ValueError("invalid measured paths")

        def total(name, cases=cases):
            return sum(weights[k] * table[name] for k, table in cases.items())

        base = min(names, key=total)
        fixed[item] = Rule(base, (), total(base))
        extra = []
        gain = 0
        for n in sorted(cases):
            table = cases[n]
            opt = min(names, key=table.get)
            diff = table[base] - table[opt]
            if diff * 10**6 > margin_ppm * table[base]:
                extra.append((n, opt))
                gain += weights[n] * diff
        if gain:
            bids.append((-gain, index, item, Rule(base, tuple(extra), total(base) - gain)))
    for _, _, item, rule in sorted(bids)[:budget]:
        fixed[item] = rule
    return fixed
