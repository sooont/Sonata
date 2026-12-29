"""Interleave independent decode groups across contiguous model stages.

The only values crossing a boundary are the three hidden streams. Each
boundary owns a pinned slice for each logical slot. A consumer waits on
the corresponding producer event. The sampling thread consumes the result
before these slots can issue another autoregressive step.
"""

import statistics
import time
from functools import partial

import torch

from sonata.pipeline import Batch, Pipeline, partition


class DecodePipeline:
    def __init__(self, ctx, profile=False):
        self.ctx = ctx
        n = len(ctx.parts)
        if n < 2 or ctx.b < n or any(part.stage.relay for part in ctx.parts):
            raise ValueError("pipeline needs at least one slot per stage and stage-local banks")
        self.groups = partition(ctx.b, n)
        self.buffers = [
            torch.empty((ctx.b, 1, 1 if i == 0 else 3, 3072), pin_memory=True, dtype=torch.float32)
            for i in range(n)
        ]
        self.clocks = [[] for _ in ctx.parts] if profile else None
        self.pipe = Pipeline([partial(self._forward, i) for i in range(n)], ctx.b)
        self.cursor = 0

    def _forward(self, stage, batch):
        part = self.ctx.parts[stage]
        device = part.stage.dev.device
        start, stop = batch.start, batch.start + batch.count
        payload, width, tag = batch.payload
        z = self.buffers[stage][start:stop]
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream()
            if stage == 0:
                z[:, :, 0].copy_(self.ctx.model.embeddings[payload])
            else:
                stream.wait_event(payload)
            if self.clocks is not None:
                before = stream.record_event(torch.cuda.Event(enable_timing=True))
            inp = z.to(device=device, non_blocking=True)
            if stage == 0:
                inp = inp.expand(-1, -1, 3, -1).contiguous()
            out = part.forward(inp, width, capture=True, start=start)
            if stage + 1 < len(self.ctx.parts):
                self.buffers[stage + 1][start:stop].copy_(out, non_blocking=True)
                result = stream.record_event()
            else:
                result = out
            if self.clocks is not None:
                after = stream.record_event(torch.cuda.Event(enable_timing=True))
                self.clocks[stage].append((before, after))
            return result, width, tag

    def step(self, ids=None, width=None, tag=None):
        batch = None
        ctx = self.ctx
        if ids is not None:
            start, count = self.groups[self.cursor]
            if (
                ids.shape != (count, 1)
                or ids.device.type != "cpu"
                or ids.dtype != torch.long
                or type(width) is not int
                or width > ctx.capacity
                or any(v >= width for v in ctx.lengths[start : start + count])
            ):
                raise ValueError("invalid pending token batch or context width")
            # All ids are produced by the model's own sampler. PyTorch indexing
            # accepts negative ids, which are invalid for the vocabulary.
            if any(i < 0 or i >= ctx.model.vocab for i in ids.flatten().tolist()):
                raise ValueError("token outside vocabulary")
            batch = Batch(start, count, (ids, width, tag))
        ready = self.pipe.advance(batch)
        if batch is not None:
            self.cursor = (self.cursor + 1) % len(self.groups)
        if ready is None:
            return None
        for i in ready.slots:
            ctx.lengths[i] += 1
        return ready

    def timings(self):
        if self.clocks is None:
            return None
        return [
            statistics.median(a.elapsed_time(b) for a, b in observations)
            for observations in self.clocks
        ]


def greedy(pipe, first, count, width, begin):
    """Reassemble completed groups in the original request and token order."""
    last = first.clone()
    output = torch.empty((count, *first.shape), dtype=first.dtype)
    output[0] = first
    stamps = [begin]
    groups = pipe.groups
    end = (count - 1) * len(groups)
    for i in range(end + len(groups) - 1):
        if i < end:
            start, n = groups[pipe.cursor]
            done = pipe.step(last[start : start + n], width, 1 + i // len(groups))
        else:
            done = pipe.step()
        if done is not None:
            logits, _, index = done.payload
            dst = slice(done.start, done.start + done.count)
            tokens = logits.argmax(-1, keepdim=True).cpu()
            last[dst] = tokens
            output[index, dst] = tokens
            if done.start + done.count == len(last):
                stamps.append(time.perf_counter())
    if len(stamps) != count or pipe.pipe.occupied or pipe.cursor:
        raise RuntimeError("incomplete pipeline drain")
    return output, stamps, logits
