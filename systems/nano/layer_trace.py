"""Independent timings of complete blocks and the final output projection."""

import itertools
import statistics

import torch
from source import MANIFEST


def device_class(i):
    p = torch.cuda.get_device_properties(i)
    return [p.name, p.major, p.minor, p.multi_processor_count]


class LayerTrace:
    def __init__(self, model):
        self.stages = model.stages
        self.timers = []
        self.samples = []
        for stage in self.stages:
            if stage.relay or stage.team or stage.branch is None:
                raise ValueError("measure local, resident, concurrent stages")
            with torch.cuda.device(stage.index):
                self.timers.append(
                    [
                        torch.cuda.Event(enable_timing=True, external=True)
                        for _ in range(len(stage.blocks) + 1 + int(stage.head is not None))
                    ]
                )

    def __enter__(self):
        for stage, events in zip(self.stages, self.timers, strict=True):
            stage.boundaries = events
        return self

    def __exit__(self, *args):
        for stage in self.stages:
            stage.boundaries = None

    def collect(self, step):
        if step > 4:
            self.samples.append(
                [
                    round(a.elapsed_time(b) * 1e6)
                    for events in self.timers
                    for a, b in itertools.pairwise(events)
                ]
            )

    def summary(self):
        if not self.samples:
            raise ValueError("empty layer trace")
        values = [round(statistics.median(x)) for x in zip(*self.samples, strict=True)]
        if len(values) != 41 or min(values) <= 0:
            raise ValueError("invalid measured layer duration")
        return {
            "format": "sonata.nano.timing.v1",
            "revision": MANIFEST["revision"],
            "devices": [device_class(s.index) for s in self.stages],
            "steps": len(self.samples),
            "block_ns": values[:-1],
            "head_ns": values[-1],
        }
