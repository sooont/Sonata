"""A bounded pipeline for independent, stateful decoding streams.

Submit at most one microbatch to each stage per tick. An item holds its
slots until it leaves the last stage. A backend may enqueue asynchronous
work and return an event plus a view instead of blocking inside a stage.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Batch:
    start: int
    count: int
    payload: object

    @property
    def slots(self):
        return range(self.start, self.start + self.count)


def partition(width, groups):
    """Divide consecutive slots into balanced, nonempty microbatches."""
    if type(width) is not int or type(groups) is not int or not 1 <= groups <= width:
        raise ValueError("need at least one sequence per microbatch")
    size, extra = divmod(width, groups)
    parts = []
    start = 0
    for i in range(groups):
        count = size + int(i < extra)
        parts.append((start, count))
        start += count
    return tuple(parts)


class Pipeline:
    """Each stage implements (Batch) -> payload, preserving the slot range.

    The caller consumes a result before reusing its slots. If a stage fails
    after an earlier one submitted work, the pipeline cannot be reused.
    """

    def __init__(self, stages, slots):
        self.stages = tuple(stages)
        if (
            not self.stages
            or any(not callable(f) for f in self.stages)
            or type(slots) is not int
            or slots <= 0
        ):
            raise ValueError("need stages and a positive slot count")
        self.slots = slots
        self._waiting = [None] * (len(self.stages) - 1)
        self._failed = False

    @property
    def occupied(self):
        return frozenset(i for b in self._waiting if b is not None for i in b.slots)

    def advance(self, batch=None):
        if self._failed:
            raise RuntimeError("a failed pipeline must be rebuilt")
        if batch is not None and (
            not isinstance(batch, Batch)
            or type(batch.start) is not int
            or type(batch.count) is not int
            or batch.start < 0
            or batch.count < 1
            or batch.start + batch.count > self.slots
            or not self.occupied.isdisjoint(batch.slots)
        ):
            raise ValueError("invalid or still occupied slots")
        next_step = []
        try:
            for stage, b in zip(self.stages, (batch, *self._waiting), strict=True):
                next_step.append(None if b is None else Batch(b.start, b.count, stage(b)))
        except BaseException:
            self._failed = True
            raise
        self._waiting = next_step[:-1]
        return next_step[-1]
