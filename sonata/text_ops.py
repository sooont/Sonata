"""Portable text operations. Sequence dimension first for MLP, heads first for attention."""

import math

import torch
from torch.nn import functional as F

from .experts import dispatch, host_inputs
from .w4 import linear


class Positions:
    """Precompute a frequency vector once per stage and a phase table once per input chunk."""

    def __init__(self, c, device):
        n = c.rotary // 2
        i = torch.arange(n, dtype=torch.float32, device=device)
        periods = c.theta ** (i / n)
        self.freq = 1 / periods
        self.gain = 1.0
        self.beta = 0.0
        if c.rope == "yarn":
            p = c.rope_args
            scale = p["factor"]
            self.original = p["original_max_position_embeddings"]
            self.beta = p.get("llama_4_scaling_beta", 0)

            def band(turns):
                return n * math.log(self.original / (2 * math.pi * turns)) / math.log(c.theta)

            lo, hi = band(p.get("beta_fast", 32)), band(p.get("beta_slow", 1))
            if p.get("truncate", True):
                lo, hi = math.floor(lo), math.ceil(hi)
            lo, hi = max(lo, 0), min(hi, c.rotary - 1)
            ramp = ((i - lo) / ((hi - lo) or 1e-3)).clamp(0, 1)
            self.freq = self.freq * (1 - ramp) + (1 / (periods * scale)) * ramp
            adjust = 0.1 * math.log(max(1.0, scale))
            self.gain = 1 + adjust
            if p.get("mscale") and p.get("mscale_all_dim"):
                self.gain = (1 + adjust * p["mscale"]) / (1 + adjust * p["mscale_all_dim"])
            if p.get("attention_factor") is not None:
                self.gain = p["attention_factor"]

    def table(self, start, end, dtype):
        pos = torch.arange(start, end, device=self.freq.device)
        phase = pos.float()[:, None] * self.freq
        step = None
        if self.beta and end > self.original:
            step = (1 + self.beta * torch.log1p((pos // self.original).float())).to(dtype)[:, None]
        return (phase.cos() * self.gain).to(dtype), (phase.sin() * self.gain).to(dtype), step


def rotate(x, table, interleave):
    cos, sin, _ = table
    a, b = (x[..., 0::2], x[..., 1::2]) if interleave else x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def norm(x, w, eps):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w


class Cache:
    """Per-sequence storage. Grow geometrically, never allocate the advertised context eagerly."""

    def __init__(self, capacity, depth):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.length = 0
        self.slots = [None] * depth
        self.image = None
        self.capture_hidden = False
        self.hidden = None

    def append(self, idx, k, v):
        start = self.length
        end = start + k.shape[1]
        buf = self.slots[idx]
        if end > self.capacity:
            raise ValueError("context limit exceeded")
        if buf is None or buf[0].shape[1] < end:
            n = min(self.capacity, max(16, 1 << (end - 1).bit_length()))
            new = tuple(x.new_empty(x.shape[0], n, x.shape[2]) for x in (k, v))
            if buf is not None:
                for a, b in zip(new, buf, strict=True):
                    a[:, :start].copy_(b[:, :start])
            buf = self.slots[idx] = new
        for b, x in zip(buf, (k, v), strict=True):
            b[:, start:end].copy_(x)
        return buf[0][:, :end], buf[1][:, :end]


def projections(c, w, x, table):
    t = x.shape[0]

    def heads(y, n):
        return y.reshape(t, n, -1).transpose(0, 1)

    if "qkv" in w:
        q, k, v = linear(x, w["qkv"]).split(
            (c.heads * c.head, c.kv * c.head, c.kv * c.value), dim=-1
        )
        q = rotate(heads(q, c.heads), table, c.interleave)
        k = rotate(heads(k, c.kv), table, c.interleave)
        if table[2] is not None:
            q = q * table[2]
        return q, k, heads(v, c.kv)
    q = x
    if c.q_rank:
        q = norm(linear(q, w["q_a"]), w["q_norm"], c.eps)
    q = heads(linear(q, w["q"]), c.heads)
    if c.kv_rank:
        packed = linear(x, w["kv_a"])
        z, kr = packed.split([c.kv_rank, c.rotary], dim=-1)
        z = linear(norm(z, w["kv_norm"], c.eps), w["kv"])
        k, v = heads(z, c.kv).split([c.plain, c.value], dim=-1)
        kr = rotate(kr, table, c.interleave).expand(c.kv, -1, -1)
        k = torch.cat((k, kr), dim=-1)
        q = torch.cat((q[..., : c.plain], rotate(q[..., c.plain :], table, c.interleave)), dim=-1)
    else:
        k = heads(linear(x, w["k"]), c.kv)
        v = heads(linear(x, w["v"]), c.kv)
        q, k = rotate(q, table, c.interleave), rotate(k, table, c.interleave)
    if table[2] is not None:
        q = q * table[2]
    return q, k, v


def latent_attention(c, w, x, i, cache, table):
    from .indexed import attend

    query = norm(linear(x, w["q_a"]), w["q_norm"], c.eps) if c.q_rank else x
    q = linear(query, w["q"]).view(-1, c.heads, c.head).transpose(0, 1)
    q = torch.cat((q[..., : c.plain], rotate(q[..., c.plain :], table, c.interleave)), -1)
    if table[2] is not None:
        q = q * table[2]
    kv = linear(x, w["kv_a"])
    z = norm(kv[:, : c.kv_rank], w["kv_norm"], c.eps)
    kr = rotate(kv[:, c.kv_rank :], table, c.interleave)
    latent = torch.cat((z, kr), -1)
    bank, _ = cache.append(i, latent[None], x.new_empty(1, len(x), 0))
    y = attend(c, q, bank[0], None, c.rotary, w["kv"])
    return linear(y, w["out"])


def attention(c, w, x, i, cache, table):
    if c.latent_kv:
        return latent_attention(c, w, x, i, cache, table)
    q, k, v = projections(c, w, x, table)
    start = cache.length
    steps = x.shape[0]
    end = start + steps
    k, v = cache.append(i, k, v)
    window = c.windows[i]
    low = max(0, start + 1 - window) if window else 0
    k, v = k[:, low:], v[:, low:]
    # Offset-aware causal masking. For one new token, all retained keys are visible.
    mask = None
    causal = steps > 1 and start == 0 and (not window or steps <= window)
    if (
        steps > 1
        and w.get("fast_prefill")
        and (not window or end <= window)
        and c.head == c.value
        and c.head <= 256
    ):
        from torch.nn.attention.bias import causal_lower_right

        bias = None if causal else causal_lower_right(steps, end)
        y = F.scaled_dot_product_attention(
            q[None],
            k[None],
            v[None],
            attn_mask=bias,
            is_causal=causal,
            enable_gqa=c.kv != c.heads,
            scale=c.attention_scale,
        )
        return linear(y[0].transpose(0, 1).reshape(steps, -1), w["out"])
    if steps > 1 and not causal:
        key = torch.arange(low, end, device=x.device)
        query = torch.arange(start, end, device=x.device)[:, None]
        mask = key <= query
        if window:
            mask &= key > query - window
    # Treat each KV head as a separate batch. Broadcast within each query group.
    q = q.reshape(c.kv, c.heads // c.kv, steps, c.head)
    y = F.scaled_dot_product_attention(
        q, k[:, None], v[:, None], attn_mask=mask, is_causal=causal, scale=c.attention_scale
    )
    y = y.reshape(c.heads, steps, c.value).transpose(0, 1).reshape(steps, -1)
    return linear(y, w["out"])


def swiglu(x, weights):
    gate, up, down = weights
    return linear(F.silu(linear(x, gate)) * linear(x, up), down)


def feed_forward(c, w, x):
    if "gate_up" in w:
        gate, up = linear(x, w["gate_up"]).chunk(2, dim=-1)
        return linear(F.silu(gate) * up, w["down"])
    if "ffn" in w:
        return swiglu(x, w["ffn"])
    scores = F.linear(x.float(), w["gate"].float()) if c.indexed else linear(x, w["gate"])
    if c.family == "mixtral":
        scores = scores.float()
    weights, picks = scores.softmax(-1).topk(c.top, dim=-1, sorted=c.family == "mixtral")
    weights = (weights / weights.sum(-1, keepdim=True) * c.multiplier).to(x.dtype)
    if "routed" in w and x.shape[0] <= 16:
        result = w["routed"](x, picks, weights)
        return result + swiglu(x, w["shared"]) if "shared" in w else result
    # For host execution only activations, selected IDs and scores cross devices.
    # The shared branch can run on the accelerator during the CPU projections.
    original = x
    shared = None
    if "host_dtype" in w:
        x, picks, weights, ready = host_inputs(x, picks, weights, w["host_dtype"])
        if "shared" in w:
            shared = swiglu(original, w["shared"])
        if ready is not None:
            ready.synchronize()
    routed = dispatch(w, x, picks, weights, swiglu, device_x=original)
    routed = routed.to(device=original.device, dtype=original.dtype)
    if "shared" in w:
        routed += shared if shared is not None else swiglu(x, w["shared"])
    return routed


def block(c, i, w, x, cache, table):
    operation = attention
    if c.indexed:
        from .indexed import indexed_attention

        operation = indexed_attention
    x = x + operation(c, w, norm(x, w["pre"], c.eps), i, cache, table)
    h = norm(x, w["post"], c.eps)
    if "delay_gain" in w:
        h = h * w["delay_gain"]
    return x + feed_forward(c, w, h)
