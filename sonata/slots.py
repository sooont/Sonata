"""Continuous text batches. Admission and completion are independent for every slot."""

import torch

from .batch import _Part


def buckets(capacity):
    width = 256
    while width < capacity:
        yield width
        width *= 2
    yield capacity


class Replay:
    """Static inputs are private to one stage. Only that stage's owner may launch its graphs."""

    def __init__(self, part, capacity):
        self.part = part
        self.graphs = {}
        d = part.device
        if not part.capture:
            return
        with torch.cuda.device(d):
            self.pos = torch.full((part.rows, 1), capacity, dtype=torch.long, device=d)
            self.x = (
                torch.zeros(part.rows, 1, dtype=torch.long, device=d)
                if part.index == 0
                else torch.zeros(
                    part.rows, 1, part.model.config.dim, dtype=part.model.dtype, device=d
                )
            )
            stream = torch.cuda.Stream(device=d)
            for width in buckets(capacity):
                stream.wait_stream(torch.cuda.current_stream(d))
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        part._run(self.x, self.pos, width)
                torch.cuda.current_stream(d).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = part._run(self.x, self.pos, width)
                self.graphs[width] = (graph, output)
            stream.synchronize()

    def run(self, x, pos, width):
        d = self.part.device
        if not self.graphs:
            return self.part._run(x.to(d), pos.to(d), width)
        with torch.cuda.device(d):
            self.x.copy_(x)
            self.pos.copy_(pos)
            graph, out = self.graphs[width]
            graph.replay()
        return out


class PromptReplay:
    """Capture a right-padded prefill when every slot is starting a fresh request."""

    def __init__(self, part, width):
        self.part = part
        self.width = width
        self.graph = None
        if not part.capture:
            return
        d = part.device
        with torch.cuda.device(d):
            self.x = torch.zeros((part.rows, width), device=d, dtype=torch.long)
            self.ends = torch.zeros(part.rows, device=d, dtype=torch.long)
            stream = torch.cuda.Stream(device=d)
            stream.wait_stream(torch.cuda.current_stream(d))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._compute(self.x, self.ends)
            torch.cuda.current_stream(d).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = self._compute(self.x, self.ends)
            stream.synchronize()

    def _compute(self, x, ends):
        return self.part._run(x, self.part.clock[: self.width], self.width, ends)

    def run(self, prompts):
        d = self.part.device
        batch = torch.tensor([p + [0] * (self.width - len(p)) for p in prompts], dtype=torch.long)
        ends = torch.tensor([len(p) - 1 for p in prompts], dtype=torch.long)
        if self.graph is None:
            return self._compute(batch.to(d), ends.to(d))
        with torch.cuda.device(d):
            self.x.copy_(batch)
            self.ends.copy_(ends)
            self.graph.replay()
            return self.output


class Slots:
    """Keep a single copy of KV per stage for arbitrarily interleaved prefill and decode."""

    @torch.inference_mode()
    def __init__(self, model, count, capacity, capture=True, prompt_buckets=(), *, split_kv=False):
        if count < 1 or not 1 <= capacity <= model.config.context:
            raise ValueError("invalid slot count or context")
        c = model.config
        if split_kv and (
            c.individual_cache
            or c.head != 128
            or c.value != 128
            or not 1 < c.heads // c.kv <= 16
            or model.dtype != torch.bfloat16
            or any(
                d.type != "cuda" or torch.cuda.get_device_capability(d)[0] < 8
                for d, _ in model.stages
            )
        ):
            raise ValueError("split KV requires BF16, CUDA SM80+ and grouped 128-wide KV heads")
        self.count = count
        self.model = model
        self.capacity = capacity
        self.widths = list(buckets(capacity))
        self.caches = [model.cache(capacity) for _ in range(count)]
        self.replays = []
        self.prompts = {}
        if prompt_buckets and (
            model.config.recurrent or model.config.experts or len(model.stages) != 1
        ):
            raise ValueError("prompt buckets require one dense stage per replica")
        if any(type(v) is not int or not 1 <= v <= capacity for v in prompt_buckets):
            raise ValueError("invalid prompt bucket")
        if model.config.individual_cache:
            return
        for n, (_, layers) in enumerate(model.stages):
            part = _Part(
                model,
                n,
                count,
                capacity + 1,
                capture and (not model.config.experts or (model.routed_w4 and count <= 16)),
                split_kv=split_kv,
            )
            for i, buf in zip(layers, part.kv, strict=True):
                for slot, cache in enumerate(self.caches):
                    cache.slots[i] = tuple(x[slot] for x in buf)
            self.replays.append(Replay(part, capacity))
        for size in sorted(set(prompt_buckets)):
            self.prompts[size] = PromptReplay(self.replays[0].part, size)

    @torch.inference_mode()
    def start_all(self, prompts):
        """Replace every slot. Live requests must use individual prefill instead."""
        if len(prompts) != self.count:
            raise ValueError("bulk prefill replaces every slot")
        for p in prompts:
            self.model._validate(p, self.model.cache(self.capacity))
        need = max(map(len, prompts))
        chosen = next((k for k in self.prompts if k >= need), None)
        if chosen is None:
            raise ValueError("no prompt bucket fits this batch")
        result = self.prompts[chosen].run(prompts)
        for p, cache in zip(prompts, self.caches, strict=True):
            cache.length = len(p)
        return result

    @torch.inference_mode()
    def prefill(self, slot, ids, *, reset):
        if not 0 <= slot < self.count:
            raise ValueError("invalid slot")
        cache = self.caches[slot]
        if reset:
            cache.length = 0
            if self.model.config.individual_cache:
                cache.slots = [None] * self.model.config.layers
        return self.model.forward(ids, cache, last_only=True)

    @torch.inference_mode()
    def step(self, items):
        """Consume one previous token per active slot. The returned row order follows items."""
        if not items or len({i for i, _ in items}) != len(items):
            raise ValueError("empty batch or duplicate slot")
        positions = [self.capacity] * self.count
        tokens = [0] * self.count
        high = 0
        for i, token in items:
            if not 0 <= i < self.count or not 0 <= token < self.model.config.vocab:
                raise ValueError("invalid slot or token")
            pos = self.caches[i].length
            if not 0 < pos < self.capacity:
                raise ValueError("slot empty or full")
            tokens[i] = token
            positions[i] = pos
            high = max(high, pos + 1)
        if self.model.config.individual_cache:
            return torch.cat(
                [self.model.forward([token], self.caches[i], last_only=True) for i, token in items]
            )
        width = next(n for n in self.widths if n >= high)
        x = torch.tensor(tokens, dtype=torch.long)[:, None]
        pos = torch.tensor(positions, dtype=torch.long)[:, None]
        for replay in self.replays:
            x = replay.run(x, pos, width)
        for i, _ in items:
            self.caches[i].length += 1
        # Consume before the next call, which may reuse the same graph output.
        if all(i == row for row, (i, _) in enumerate(items)):
            return x[: len(items)]
        return torch.stack([x[i] for i, _ in items])
