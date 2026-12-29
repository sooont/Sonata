"""Rank equal-cost upgrades by the local output errors they remove.

Columns of a conceptual matrix D are weighted output differences, one per
expert, across a calibration trace. G = D.T @ D is enough to evaluate the
squared error of any fixed subset at these inputs. This module works on
small aggregate tables and does not need a tensor backend.
"""

import math


def upgrade_order(gram, count=None):
    """Greedily remove one error column at a time from the residual.

    If R is the set of remaining low-precision columns, removing i decreases
    the objective by 2 sum(G[i,j] for j in R) - G[i,i]. Update all gains
    in linear time per removal. Negative gains are possible if errors cancel.
    Ties favor the lower index. No global optimality is assumed.
    """
    size = len(gram)
    count = size if count is None else count
    if not size or type(count) is not int or not 0 <= count <= size:
        raise ValueError("invalid number of upgrades")
    rows = [tuple(map(float, row)) for row in gram]
    for i, row in enumerate(rows):
        if len(row) != size or row[i] < 0 or not all(map(math.isfinite, row)):
            raise ValueError("invalid Gram matrix")
        for j in range(i):
            if not math.isclose(row[j], rows[j][i], rel_tol=1e-8, abs_tol=1e-12):
                raise ValueError("asymmetric Gram matrix")
    values = [2 * math.fsum(row) - row[i] for i, row in enumerate(rows)]
    order = []
    for _ in range(count):
        best = max(range(size), key=values.__getitem__)
        order.append(best)
        values[best] = -math.inf
        for j, value in enumerate(rows[best]):
            values[j] -= 2 * value
    return order


def allocate_widths(curves, budget):
    """Minimize total measured loss at an exact integer storage budget.

    Each row maps an available integer width to its nonnegative loss. Rows
    can have different choices. Preserve exact budgets when comparing
    layouts and break ties by the lexicographically first tuple.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("invalid upgrade budget")
    states = {0: (0.0, ())}
    for row in curves:
        options = tuple(row.items())
        if not options or any(
            type(k) is not int or k < 0 or not math.isfinite(v) or v < 0 for k, v in options
        ):
            raise ValueError("invalid upgrade cost curve")
        next_states = {}
        for used, (score, sequence) in states.items():
            for width, loss in options:
                total = used + width
                if total > budget:
                    continue
                candidate = (score + loss, sequence + (width,))
                if total not in next_states or candidate < next_states[total]:
                    next_states[total] = candidate
        states = next_states
    if budget not in states:
        raise ValueError("no feasible allocation at this budget")
    return states[budget][1]
