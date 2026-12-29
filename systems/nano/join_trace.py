"""Separate timing pass for the two independent paths in each routed block.

Timing events are recorded on the stage device. The branch measurement
includes transfers to the remote execution resource and the return path.
Host-side timing collection never runs in the throughput pass.
"""

import statistics

import torch


class Events:
    def __init__(self, device, concurrent):
        self.device = device
        self.concurrent = concurrent
        with torch.cuda.device(device):
            self.start, self.ready, self.main, self.end = [
                torch.cuda.Event(enable_timing=True, external=True) for _ in range(4)
            ]

    def sample(self):
        branch = self.start.elapsed_time(self.ready)
        trunk = (self.start if self.concurrent else self.ready).elapsed_time(self.main)
        span = self.start.elapsed_time(self.end)
        wait = self.main.elapsed_time(self.end) if self.concurrent else 0.0
        return (trunk, branch, span, wait, max(0.0, trunk + branch - span))


class Observation:
    fields = ("trunk_ms", "expert_path_ms", "span_ms", "exposed_join_ms", "overlap_ms")

    def __init__(self, model):
        self.blocks = {}
        self.samples = []
        for stage in model.stages:
            for layer in stage.blocks:
                if layer.routed:
                    self.blocks[layer.index] = (
                        layer,
                        Events(stage.index, stage.branch is not None),
                    )
        if len(self.blocks) != 28:
            raise ValueError("unexpected number of independent branches")

    def __enter__(self):
        for layer, ev in self.blocks.values():
            layer.trace = ev
        return self

    def __exit__(self, *args):
        for layer, _ in self.blocks.values():
            layer.trace = None

    def collect(self, step):
        if step <= 4:
            return
        # The predicted ids have already arrived on the host, which also
        # implies that the final join on each participating device ran.
        self.samples.append({i: ev.sample() for i, (_, ev) in self.blocks.items()})

    def summary(self):
        def row(records):
            return {
                k: round(statistics.median(xs), 6)
                for k, xs in zip(self.fields, zip(*records, strict=True), strict=True)
            }

        if not self.samples:
            raise ValueError("trace is empty")
        sums = [tuple(sum(x) for x in zip(*d.values(), strict=True)) for d in self.samples]
        return {
            "steps": len(sums),
            "median_sums": row(sums),
            "block_medians": {str(i): row([d[i] for d in self.samples]) for i in self.blocks},
        }
