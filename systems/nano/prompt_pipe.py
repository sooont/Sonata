"""Run unpadded prompt chunks in overlapping contiguous model stages.

Each chunk retains the one-request shape and arithmetic used by the
reference path. Host storage is bounded by the configured chunk size
and slot count. Only the receiving stream waits for a transfer.
"""

import time
from functools import partial

import torch

from sonata.pipeline import Batch, Pipeline


class PromptPipeline:
    def __init__(self, ctx, chunk):
        if len(ctx.parts) < 2 or not 1 <= chunk <= ctx.model.cap or not 2 <= ctx.b <= 16:
            raise ValueError("need multiple stages, two or more slots and a bounded chunk")
        self.ctx = ctx
        self.chunk = chunk
        self.bridge = [
            torch.empty((ctx.b, chunk, 3 if i else 1, 3072), dtype=torch.float32, pin_memory=True)
            for i in range(len(ctx.parts))
        ]
        self.queue = Pipeline([partial(self._forward, i) for i in range(len(ctx.parts))], ctx.b)
        self.safe = [None] * ctx.b
        self.trace = None

    def _forward(self, i, batch):
        part = self.ctx.parts[i]
        slot = batch.start
        data, n, width, output = batch.payload
        device = part.stage.dev.device
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream()
            buf = self.bridge[i][slot : slot + 1, :n]
            if i == 0:
                if self.safe[slot] is not None:
                    self.safe[slot].synchronize()
                buf[:, :, 0].copy_(self.ctx.model.embeddings[data])
            else:
                stream.wait_event(data)
            if self.trace is not None:
                t = time.perf_counter()
                before = stream.record_event(torch.cuda.Event(enable_timing=True))
            z = buf.to(device, non_blocking=True)
            if i == 0:
                z = z.expand(-1, -1, 3, -1).contiguous()
            y = part.forward(z, width, capture=False, output=output, start=slot)
            if i + 1 < len(self.ctx.parts):
                self.bridge[i + 1][slot : slot + 1, :n].copy_(y, non_blocking=True)
                value = stream.record_event()
            else:
                value = y if output else None
                self.safe[slot] = stream.record_event()
            if self.trace is not None:
                after = stream.record_event(torch.cuda.Event(enable_timing=True))
                self.trace.append((i, slot, time.perf_counter() - t, before, after))
            return value, n, width, output

    def run(self, chunks):
        """Consume (slot, list of token ids, request logits) entries."""
        batches = []
        used = set()
        for slot, ids, output in chunks:
            if (
                type(slot) is not int
                or not 0 <= slot < self.ctx.b
                or slot in used
                or not 1 <= len(ids) <= self.chunk
                or type(output) is not bool
                or any(type(v) is not int or not 0 <= v < self.ctx.model.vocab for v in ids)
            ):
                raise ValueError("invalid prompt group")
            width = self.ctx.lengths[slot] + len(ids)
            if width > self.ctx.capacity:
                raise ValueError("context too small")
            used.add(slot)
            batches.append(
                Batch(slot, 1, (torch.tensor([ids], dtype=torch.long), len(ids), width, output))
            )
        ready = {}
        for item in batches + [None] * (len(self.ctx.parts) - 1):
            finished = self.queue.advance(item)
            if finished is not None:
                scores, _, end, _ = finished.payload
                ready[finished.start] = scores
                self.ctx.lengths[finished.start] = end
        if set(ready) != used or self.queue.occupied:
            raise RuntimeError("incomplete prefill")
        return ready
