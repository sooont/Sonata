"""Native queue adapter for the Sonata dependency compiler.

Operations enqueue work onto streams. Only cross-queue consumers insert
event dependencies. No device synchronization occurs in the submit path.
"""

from dataclasses import dataclass

import torch


@dataclass(slots=True)
class Pending:
    source: object
    value: object
    event: object


class StreamQueue:
    def __init__(self, stream):
        self.stream = stream

    def submit(self, op, parents, inputs, export):
        with torch.cuda.stream(self.stream):
            for p in parents:
                if p.source is not self:
                    self.stream.wait_event(p.event)
            value = op(*(p.value for p in parents), *inputs)
            event = self.stream.record_event() if export else None
        return Pending(self, value, event)


def bind(layer, main, side):
    from sonata.flow import parallel_paths

    holder = StreamQueue(main)
    queues = {"main": holder, "side": StreamQueue(side) if side is not None else holder}

    def initial(x, state, pos, width):
        if layer.trace and x.size(1) == 1:
            layer.trace.start.record()
        return x

    def branch(z, x, state, pos, width):
        out = layer.routed_branch(z)
        if layer.trace and x.size(1) == 1:
            layer.trace.ready.record()
        return out

    def trunk(z, x, state, pos, width):
        result = layer.trunk(z, state, pos, width)
        if layer.trace and x.size(1) == 1:
            layer.trace.main.record()
        return result

    def merge(pair, other, x, state, pos, width):
        if layer.trace and x.size(1) == 1:
            layer.trace.end.record()
        return layer.merge(pair, other)

    return parallel_paths().bind(
        queues, {"input": initial, "trunk": trunk, "branch": branch, "merge": merge}
    )
