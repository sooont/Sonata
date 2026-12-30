"""Choose a fixed set of equal-sized routed experts under independent device budgets.

This optimizer works on calibration data only. Each observation contains the
experts selected together for one token. Costs are functions of the number of
hits among those experts. Use measured CPU/GPU timings or a linear miss count.
"""

import math
from collections import Counter
from itertools import combinations


def cost(rows, subset, times):
    """Mean local dispatch cost for one layer, with a fixed set of hot experts."""
    selected = set(subset)
    return math.fsum(times[sum(k in selected for k in picks)] for picks in rows) / len(rows)


def options(rows, experts, times, exact_limit=10):
    """Best subset for each capacity. Above the limit search only frequency prefixes."""
    if not rows or len(times) < 2 or any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("expected routes and a nonnegative cost for every possible hit count")
    k = len(times) - 1
    if k > experts or any(
        len(picks) != k
        or len(set(picks)) != k
        or any(type(i) is not int or not 0 <= i < experts for i in picks)
        for picks in rows
    ):
        raise ValueError("invalid expert route")
    counts = Counter(i for picks in rows for i in picks)
    order = sorted(range(experts), key=lambda i: (-counts[i], i))
    curve = []
    for n in range(experts + 1):
        candidates = (
            combinations(range(experts), n)
            if experts <= exact_limit
            else [tuple(sorted(order[:n]))]
        )
        best = min((cost(rows, subset, times), subset) for subset in candidates)
        curve.append(best)
    return curve


def allocate(routes, layers, experts, per_layer, *, costs=None, uniform=False):
    """Optimize independently per stage. Each slot occupies one expert matrix tuple.

    For a stage with L layers the total is L * per_layer. With costs=None,
    maximize covered expert rows. Otherwise minimize the sum of mean layer
    dispatch costs. A counted hit can still leave the CPU on the critical path.
    """
    if (
        not routes
        or type(experts) is not int
        or experts <= 0
        or type(per_layer) is not int
        or not 0 <= per_layer <= experts
    ):
        raise ValueError("invalid expert budget")
    if not layers or any(type(n) is not int or n < 1 for n in layers) or sum(layers) != len(routes):
        raise ValueError("supply the number of routed layers per stage")
    if not routes[0] or not routes[0][0]:
        raise ValueError("missing calibration tokens")
    k = len(routes[0][0])
    if costs is None:
        costs = [list(range(k, -1, -1)) for _ in routes]
    if len(costs) != len(routes) or any(len(t) != k + 1 for t in costs):
        raise ValueError("expected a hit-cost table per routed layer")
    start = 0
    result = []
    for depth in layers:
        budget = depth * per_layer
        # Extend the cheapest feasible prefix for each number of resident experts.
        dp = {0: (0.0, ())}
        for j in range(depth):
            i = start + j
            choices = options(routes[i], experts, costs[i])
            nxt = {}
            for used, (score, path) in dp.items():
                lower = max(0, budget - used - (depth - j - 1) * experts)
                upper = min(budget - used, experts)
                for n in [per_layer] if uniform else range(lower, upper + 1):
                    local, subset = choices[n]
                    key = used + n
                    candidate = (score + local, path + (subset,))
                    if key not in nxt or candidate < nxt[key]:
                        nxt[key] = candidate
            dp = nxt
        result.extend([list(x) for x in dp[budget][1]])
        start += depth
    return result
