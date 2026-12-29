"""Replay one fresh prompt in a fixed, right-padded window.

Only an empty slot can enter this path. The graph keeps the true length
as a device input. Padding never advances the logical slot position.
All per-slot graphs on a given stage run in order on the same stream and
share a pool. Clone a result before reusing that pool.
"""

import torch
from native import History


class PromptGraph:
    def __init__(self, ctx, size):
        if not 8 <= size <= min(ctx.ragged_limit, ctx.model.cap) or not 1 <= ctx.b <= 8:
            raise ValueError("prompt window must fit the initial cache and workspace")
        self.ctx = ctx
        self.size = size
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
            with torch.cuda.graph(graph, stream=stage.compute, pool=pool):
                pad = (torch.arange(t, device=device)[None, :] >= count[:, None])[:, :, None]
                tail = count.long()[:, None, None] + torch.arange(3, device=device)[None, :, None]
                states = [
                    (a, b) if isinstance(a, History) else (a, b, (pad, tail)) for a, b in data
                ]
                out = stage.run(buf, states, pos, t, True, count)
                pos.add_(count)
            return buf, count, out, graph

    def run(self, slot, ids, fill=0):
        ctx = self.ctx
        if (
            type(slot) is not int
            or not 0 <= slot < ctx.b
            or ctx.lengths[slot]
            or not 1 <= len(ids) <= self.size
            or any(type(i) is not int or not 0 <= i < ctx.model.vocab for i in (*ids, fill))
        ):
            raise ValueError("expected a fresh slot and valid ids within the prompt window")
        tokens = torch.tensor([ids + [fill] * (self.size - len(ids))], dtype=torch.long)
        z = ctx.model.embeddings[tokens].unsqueeze(2).expand(-1, -1, 3, -1)
        for part, graphs in zip(ctx.parts, self.graphs, strict=True):
            s = part.stage
            buf, count, y, g = graphs[slot]
            with torch.cuda.device(s.index):
                stream = torch.cuda.current_stream()
                z = z.to(buf.device, dtype=torch.float32)
                s.compute.wait_stream(stream)
                with torch.cuda.stream(s.compute):
                    buf.copy_(z)
                    count.fill_(len(ids))
                    g.replay()
                stream.wait_stream(s.compute)
                z = y.clone()
        self.hits += 1
        ctx.lengths[slot] = len(ids)
        return z
