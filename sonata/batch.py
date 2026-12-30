"""Bounded, reusable text batches with ragged prompts and optional CUDA decode graphs."""

import threading

import torch
from torch.nn import functional as F

from .grouped import grouped_attention
from .text_ops import feed_forward, norm, projections
from .w4 import linear


class _Part:
    """All rows share physical time, but each has a different start offset and rotary position."""

    def __init__(self, model, index, rows, limit, capture, *, split_kv=False):
        if model.config.individual_cache:
            raise ValueError(f"{model.config.family} requires queued inference")
        self.model = model
        self.index = index
        self.split_kv = split_kv
        d, layers = model.stages[index]
        self.device, self.layers = d, layers
        self.rows = rows
        c = model.config
        self.clock = torch.arange(limit, device=d)
        self.offset = torch.zeros(rows, device=d, dtype=torch.long)
        self.table = model.positions[index].table(0, limit, model.dtype)

        def matrix(width):
            return torch.zeros(rows, c.kv, limit, width, device=d, dtype=model.dtype)

        self.kv = [(matrix(c.head), matrix(c.value)) for _ in layers]
        self.capture = capture and d.type == "cuda"
        self.graph = None

    def _attention(self, w, x, buf, pos, table, mask, size):
        c = self.model.config
        q, k, v = projections(c, w, x, table)

        def split(t):
            return t.reshape(t.shape[0], self.rows, -1, t.shape[-1]).transpose(0, 1)

        keys, values = buf
        if pos.ndim == 2:
            # Independent local clocks. Inactive slots write to a reserved column.
            index = pos[:, None, :, None]
            for bank, src in ((keys, k), (values, v)):
                rows = split(src)
                bank.scatter_(2, index.expand_as(rows), rows)
        else:
            keys.index_copy_(2, pos, split(k))
            values.index_copy_(2, pos, split(v))
        q = split(q)
        if mask is not None and q.shape[2] == 1 and c.kv != c.heads:
            kernel = grouped_attention
            if self.split_kv and size % 64 == 0 and size <= 8192:
                from .split_decode import decode

                kernel = decode
            y = kernel(q, keys[:, :, :size], values[:, :, :size], mask)
        else:
            y = F.scaled_dot_product_attention(
                q,
                keys[:, :, :size],
                values[:, :, :size],
                attn_mask=mask,
                is_causal=mask is None,
                enable_gqa=c.kv != c.heads,
                scale=c.attention_scale,
            )
        return linear(y.transpose(1, 2).reshape(x.shape[0], -1), w["out"])

    def _run(self, x, pos, size, ends=None):
        net = self.model
        c = net.config
        if self.index == 0:
            x = F.embedding(x, net.embed)
        x = x.reshape(-1, c.dim)
        idx = (pos - self.offset[:, None]).flatten().clamp_min(0)
        table = tuple(t.index_select(0, idx) if t is not None else None for t in self.table)
        past = self.clock[:size]
        query = pos[:, None] if pos.ndim == 1 else pos[:, None, :, None]
        valid = (past >= self.offset[:, None, None, None]) & (past <= query)
        local = valid & (past > query - c.window) if c.window else None
        for i, buf in zip(self.layers, self.kv, strict=True):
            w = net.layers[i]
            mask = local if c.windows[i] else valid
            if ends is not None and (not c.windows[i] or size <= c.windows[i]):
                mask = None  # right padding cannot affect an earlier causal row
            y = norm(x, w["pre"], c.eps)
            x = x + self._attention(w, y, buf, pos, table, mask, size)
            x = x + feed_forward(c, w, norm(x, w["post"], c.eps))
        x = x.view(self.rows, -1, c.dim)
        if self.index == len(net.stages) - 1:
            if ends is None:
                last = x[:, -1]
            else:
                last = x.gather(1, ends[:, None, None].expand(-1, 1, c.dim)).squeeze(1)
            last = norm(last, net.final, c.eps)
            return net.logits(last)
        return x

    def prefill(self, x, start, end):
        return self._run(x.to(self.device), self.clock[start:end], end)

    def decode(self, x, step):
        d = self.device
        if not self.capture:
            return self._run(x.to(d), self.clock[step : step + 1], step + 1)
        with torch.cuda.device(d):
            if self.graph is None:
                self.inputs = x.to(d).contiguous().clone()
                self.pos = self.clock[step : step + 1].clone()
                # Warm up and capture on a side stream. Only the current KV column changes.
                stream = torch.cuda.Stream(device=d)
                stream.wait_stream(torch.cuda.current_stream(d))
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._run(self.inputs, self.pos, len(self.clock))
                torch.cuda.current_stream(d).wait_stream(stream)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    self.output = self._run(self.inputs, self.pos, len(self.clock))
                self.graph = g
            else:
                self.inputs.copy_(x)
                self.pos.fill_(step)
            self.graph.replay()
            return self.output


class TextBatch:
    """A reusable fixed set of slots. Serializes reuse, never shares a request's visible KV prefix."""

    @torch.inference_mode()
    def __init__(self, model, rows, capacity, *, capture=False):
        if model.config.recurrent:
            raise ValueError("Mamba 2 uses the queued runner")
        if rows < 1 or capacity < 1 or capacity > model.config.context:
            raise ValueError("invalid slot or token capacity")
        if capture and model.config.experts and not (model.routed_w4 and rows <= 16):
            raise ValueError("dynamic expert selection requires eager batches")
        if capture and not any(d.type == "cuda" for d, _ in model.stages):
            raise ValueError("CUDA graph mode requires at least one CUDA stage")
        self.model = model
        self.config = model.config
        self.rows = rows
        self.capacity = capacity
        self.lock = threading.Lock()
        self.parts = [_Part(model, i, rows, capacity, capture) for i in range(len(model.stages))]

    @torch.inference_mode()
    def generate_many(self, prompts, *, max_new_tokens=32, stop=(), chunk_size=256, on_token=None):
        if len(prompts) != self.rows or min(max_new_tokens, chunk_size) < 1:
            raise ValueError("wrong number of prompts or invalid generation length")
        prompts = [list(p) for p in prompts]
        length = max(map(len, prompts))
        if length + max_new_tokens - 1 > self.capacity:
            raise ValueError("batch capacity exceeded")
        for p in prompts:
            self.model._validate(p, self.model.cache(self.capacity))
        with self.lock:
            offsets = [length - len(p) for p in prompts]
            ids = torch.tensor(
                [[0] * n + p for n, p in zip(offsets, prompts, strict=True)], dtype=torch.long
            )
            for part in self.parts:
                part.offset.copy_(torch.tensor(offsets))
            for start in range(0, length, chunk_size):
                end = min(length, start + chunk_size)
                x = ids[:, start:end]
                for part in self.parts:
                    x = part.prefill(x, start, end)
            outputs = [[] for p in prompts]
            active = set(range(self.rows))
            ends = set(stop)
            for j in range(max_new_tokens):
                if j:
                    x = x[:, None]
                    for part in self.parts:
                        x = part.decode(x, length + j - 1)
                x = x.argmax(-1)
                for i, token in enumerate(x.tolist()):
                    if i not in active:
                        continue
                    outputs[i].append(token)
                    if on_token is not None:
                        on_token(i, token)
                    if token in ends:
                        active.remove(i)
                if not active:
                    break
            return outputs
