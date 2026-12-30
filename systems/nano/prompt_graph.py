"""Replay one fresh prompt in a fixed, right-padded window.

Only an empty slot can enter this path. The graph keeps the true length
as a device input. Padding never advances the logical slot position.
All per-slot graphs on a given stage run in order on the same stream and
share a pool. Clone a result before reusing that pool.
"""

from contextlib import contextmanager

import torch
from native import History


@contextmanager
def project_valid_rows(stage, size, enabled):
    """Bind per-router masks only while recording a new prompt graph."""
    layers = [layer for layer in stage.blocks if layer.routed] if enabled else []
    if any(layer.recorder is not None or layer.prompt_masks is not None for layer in layers):
        raise ValueError("padding suppression needs exclusive, unprofiled prompt capture")
    devices = {dev.device for layer in layers for dev in layer.controls}
    masks = {
        dev: (
            torch.arange(size, dtype=torch.int32, device=dev)[:, None],
            torch.zeros((size, 1), device=dev, dtype=torch.bool),
        )
        for dev in devices
    }
    try:
        for layer in layers:
            layer.prompt_masks = masks
        yield masks
    finally:
        for layer in layers:
            layer.prompt_masks = None


class PromptGraph:
    def __init__(self, ctx, size, skip_pad_experts=False, overlap=False):
        if not 8 <= size <= min(ctx.ragged_limit, ctx.model.cap) or not 1 <= ctx.b <= 8:
            raise ValueError("prompt window must fit the initial cache and workspace")
        self.ctx = ctx
        self.size = size
        self.skip_pad_experts = skip_pad_experts
        self.overlap = overlap
        # Each edge has durable pinned buffers. The receiving stage may still
        # read a slot while its predecessor is replaying a different prompt.
        self.bridges = (
            [
                torch.empty((ctx.b, size, 3, 3072), dtype=torch.float32, pin_memory=True)
                for _ in range(len(ctx.parts) - 1)
            ]
            if overlap
            else []
        )
        self.graphs = []
        self.hits = 0
        if any(ctx.lengths):
            raise ValueError("capture before accepting requests")
        dummy = torch.ones((1, size), dtype=torch.long)
        # Initialize dense GEMMs, top-k, and optional transfer staging.
        for _ in range(2):
            ctx.run(dummy, start=0, lengths=[size])
            ctx.reset()
        # A host plan owns the buffers and callback target captured below.
        # Touch every layer at this exact width before capturing any slot.
        for stage in ctx.model.stages:
            if stage.team and not stage.team.cache:
                raise RuntimeError("host expert plans were not warmed up")
        for part in ctx.parts:
            pool = None
            slots = []
            for slot in range(ctx.b):
                state = self._record(part, slot, pool)
                slots.append(state)
                pool = state[-1].pool()
            self.graphs.append(slots)
        for i in range(ctx.b):
            for real in (size, size - 1):
                scores = self.run(i, [1] * real)
                if not torch.isfinite(scores).all():
                    raise RuntimeError("invalid warmup scores")
                ctx.reset(i)
        self.hits = 0

    def _record(self, part, slot, pool):
        t = self.size
        stage = part.stage
        device = stage.dev.device
        rows = slice(slot, slot + 1)
        pos = part.pos[rows]
        with torch.cuda.device(device):
            buf = torch.empty((1, t, 3, 3072), device=device, dtype=torch.float32)
            count = torch.empty(1, device=device, dtype=torch.int32)
            data = [
                (a.slots(slot, 1) if isinstance(a, History) else a[rows], b[rows])
                for a, b in part.cache
            ]
            graph = torch.cuda.CUDAGraph()
            with (
                project_valid_rows(stage, t, self.skip_pad_experts) as masks,
                torch.cuda.graph(graph, stream=stage.compute, pool=pool),
            ):
                pad = (torch.arange(t, device=device)[None, :] >= count[:, None])[:, :, None]
                tail = count.long()[:, None, None] + torch.arange(3, device=device)[None, :, None]
                states = [
                    (a, b) if isinstance(a, History) else (a, b, (pad, tail)) for a, b in data
                ]
                out = stage.run(buf, states, pos, t, True, count)
                pos.add_(count)
            return buf, count, out, masks, graph

    def _validate(self, slot, ids, fill):
        ctx = self.ctx
        if (
            type(slot) is not int
            or not 0 <= slot < ctx.b
            or ctx.lengths[slot]
            or not 1 <= len(ids) <= self.size
            or any(type(i) is not int or not 0 <= i < ctx.model.vocab for i in (*ids, fill))
        ):
            raise ValueError("expected a fresh slot and valid ids within the prompt window")

    def run_many(self, requests, fill=0, on_ready=None):
        """Pipeline distinct prompts, using only per-edge events between stages."""
        rows = list(requests)
        slots = [slot for slot, _ in rows]
        if not rows or len(set(slots)) != len(rows):
            raise ValueError("expected unique prompt slots")
        for slot, ids in rows:
            self._validate(slot, ids, fill)
        if not self.overlap or len(rows) == 1 or not self.bridges:
            replies = []
            for slot, ids in rows:
                result = self.run(slot, ids, fill)
                if on_ready is not None:
                    on_ready(slot, result)
                replies.append(result)
            return torch.cat(replies)

        # A stage owns its graph pool and all forked expert queues. Record
        # readiness once, before enqueueing the next wave, to avoid a default
        # stream wait serializing independent stages. Slot inputs and masks
        # live outside the shared graph pool.
        ctx = self.ctx
        for part in ctx.parts:
            stage = part.stage
            stage.compute.wait_stream(torch.cuda.current_stream(stage.index))
        for slot, ids in rows:
            for part, graphs in zip(ctx.parts, self.graphs, strict=True):
                masks = graphs[slot][3]
                for dev, (pos, mask) in masks.items():
                    stream = torch.cuda.current_stream(dev)
                    stream.wait_stream(part.stage.compute)
                    torch.ge(pos, len(ids), out=mask)
                    part.stage.compute.wait_stream(stream)
        last = ctx.parts[-1].stage
        sample = self.graphs[-1][slots[0]][2]
        scores = sample.new_empty((len(rows), *sample.shape[1:]))
        output = torch.cuda.current_stream(last.index)
        last.compute.wait_stream(output)
        scores.record_stream(last.compute)
        tokens = torch.tensor(
            [ids + [fill] * (self.size - len(ids)) for _, ids in rows], dtype=torch.long
        )
        # A per-call pinned tensor keeps the copies asynchronous, including
        # the CPU embedding conversion and expansion outside the CUDA stream.
        inputs = torch.empty((len(rows), self.size, 3, 3072), dtype=torch.float32, pin_memory=True)
        inputs.copy_(ctx.model.embeddings[tokens].unsqueeze(2))
        events = []
        for j, (slot, ids) in enumerate(rows):
            ready = None
            for i, part in enumerate(ctx.parts):
                s = part.stage
                buf, count, y, _, graph = self.graphs[i][slot]
                with torch.cuda.device(s.index), torch.cuda.stream(s.compute):
                    count.fill_(len(ids))
                    if i == 0:
                        buf.copy_(inputs[j : j + 1], non_blocking=True)
                    else:
                        s.compute.wait_event(ready)
                        buf.copy_(self.bridges[i - 1][slot : slot + 1], non_blocking=True)
                    graph.replay()
                    # Copy before any later replay on this stage can reuse y.
                    if i < len(self.bridges):
                        self.bridges[i][slot : slot + 1].copy_(y, non_blocking=True)
                        ready = s.compute.record_event()
                    else:
                        scores[j : j + 1].copy_(y)
                        if on_ready is not None:
                            events.append(last.compute.record_event())
            ctx.lengths[slot] = len(ids)
        # Submit every stage before the first sample. Waiting on the marker
        # for one output permits its sampling while later replays still run.
        try:
            for j, event in enumerate(events):
                output.wait_event(event)
                on_ready(slots[j], scores[j : j + 1])
        finally:
            # Slot resets and bridge reuse must follow the final consumer.
            for part in ctx.parts:
                torch.cuda.current_stream(part.stage.index).wait_stream(last.compute)
        self.hits += len(rows)
        return scores

    def run(self, slot, ids, fill=0):
        self._validate(slot, ids, fill)
        ctx = self.ctx
        tokens = torch.tensor([ids + [fill] * (self.size - len(ids))], dtype=torch.long)
        z = ctx.model.embeddings[tokens].unsqueeze(2).expand(-1, -1, 3, -1)
        for part, graphs in zip(ctx.parts, self.graphs, strict=True):
            s = part.stage
            buf, count, y, masks, g = graphs[slot]
            with torch.cuda.device(s.index):
                stream = torch.cuda.current_stream()
                z = z.to(buf.device, dtype=torch.float32)
                s.compute.wait_stream(stream)
                # A router may execute on a peer. Order mask updates with
                # respect to both the previous replay and the next fork.
                for dev, (positions, mask) in masks.items():
                    writer = torch.cuda.current_stream(dev)
                    writer.wait_stream(s.compute)
                    torch.ge(positions, len(ids), out=mask)
                    s.compute.wait_stream(writer)
                with torch.cuda.stream(s.compute):
                    buf.copy_(z)
                    count.fill_(len(ids))
                    g.replay()
                stream.wait_stream(s.compute)
                z = y.clone()
        self.hits += 1
        ctx.lengths[slot] = len(ids)
        return z
