"""Optional CUDA W4A16 path. Quantize each group from the supplied floating-point weights."""

import torch
from torch.nn import functional as F


def quantize(x, group=128):
    """Return packed high-first nibbles and (scale, center) for (code - 8)*scale + center."""
    if x.ndim != 2 or group not in (32, 64, 128, 256) or x.shape[1] % group:
        raise ValueError("invalid W4 matrix or group size")
    if not x.is_floating_point():
        raise ValueError("W4 requires floating-point input")
    n, k = x.shape
    blocks = x.reshape(n, k // group, group).float()
    low, high = torch.aminmax(blocks, dim=-1, keepdim=True)
    # Round metadata before choosing codes. Search a few clipping levels per group.
    center = (low + high) * 0.5
    best = None
    for ratio in (1.0, 0.97, 0.94, 0.90):
        scale = (((high - low) * ratio / 15).clamp_min(1e-12)).bfloat16().float()
        zero = (center + 0.5 * scale).bfloat16().float()
        code = ((blocks - zero) / scale).round().clamp(-8, 7)
        error = (blocks - (code * scale + zero)).square().sum(-1, keepdim=True)
        if best is None:
            best, values, s, z = error, code, scale, zero
        else:
            use = error < best
            best = torch.minimum(error, best)
            values = torch.where(use, code, values)
            s, z = torch.where(use, scale, s), torch.where(use, zero, z)
    q = (values.reshape(n, k) + 8).to(torch.uint8)
    packed = (q[:, 0::2] << 4) | q[:, 1::2]
    meta = torch.cat((s, z), dim=2).transpose(0, 1).bfloat16().contiguous()
    return packed, meta


def unpack(q, meta):
    """Independent, slow reconstruction for debugging and error measurement."""
    values = torch.stack((q >> 4, q & 15), dim=-1).float().reshape(q.shape[0], meta.shape[0], -1)
    s, z = meta.transpose(0, 1).float().unbind(-1)
    return ((values - 8) * s[..., None] + z[..., None]).flatten(1)


class Packed:
    def __init__(self, w, group=128, fast_prefill=False):
        if w.ndim != 2 or w.shape[0] % 8 or w.shape[1] % 128 or w.shape[1] % group:
            raise ValueError(
                "CUDA W4 requires N divisible by 8 and K divisible by 128 and the group"
            )
        if (
            w.device.type != "cuda"
            or w.dtype != torch.bfloat16
            or torch.cuda.get_device_capability(w.device)[0] < 8
            or not hasattr(torch, "_convert_weight_to_int4pack")
            or not hasattr(torch, "_weight_int4pack_mm")
        ):
            raise ValueError("CUDA W4 requires SM80+, BF16 and PyTorch int4pack operators")
        parts = [quantize(piece, group) for piece in w.split(512)]
        packed = torch.cat([a for a, _ in parts], 0)
        self.meta = torch.cat([b for _, b in parts], 1).contiguous()
        self.data = torch._convert_weight_to_int4pack(packed, 8)
        self.group = group
        self.fast_prefill = fast_prefill
        self.expanded = None

    def __call__(self, x):
        if self.fast_prefill and x.shape[0] >= 64:
            if self.expanded is not None:
                return F.linear(x, self.expanded)
            from .int4tiles import project

            return project(x, self)
        return torch._weight_int4pack_mm(x.contiguous(), self.data, self.group, self.meta)


def retain_expansions(model, limit_mib):
    """Precompute the existing prompt path for some W4 matrices before graph capture.

    Keep the identical BF16 expansion, including W4 rounding. Decode always
    reads the packed data. Per-device limits count only the retained weights.
    """
    from .int4tiles import expand

    if type(limit_mib) is not int or limit_mib < 0:
        raise ValueError("expected a nonnegative expansion budget")
    allocated = {}
    pending = []
    for device, indices in model.stages:
        allocated.setdefault(str(device), 0)
        # The largest MLP projections showed the greatest absolute savings.
        for name in ("gate_up", "down", "qkv", "out"):
            for index in indices:
                matrix = model.layers[index].get(name)
                if not isinstance(matrix, Packed) or not matrix.fast_prefill:
                    continue
                size = matrix.meta.shape[0] * matrix.group * matrix.meta.shape[1] * 2
                if size + allocated[str(device)] > limit_mib * 2**20:
                    matrix.expanded = None
                    continue
                if matrix.expanded is None:
                    pending.append(matrix)
                allocated[str(device)] += size
    # A second pre-capture planning pass can lower the budget. Release obsolete
    # matrices before allocating any requested expansions.
    for matrix in pending:
        matrix.expanded = expand(matrix)
    return allocated


def refine(x, estimate, matrix, candidates):
    """Rescore the W4 shortlist using original BF16 rows. Tail logits remain approximate."""
    if (
        x.ndim != 2
        or estimate.shape != (len(x), matrix.shape[0])
        or x.shape[-1] != matrix.shape[-1]
        or not 1 <= candidates <= matrix.shape[0]
    ):
        raise ValueError("invalid vocabulary shortlist dimensions")
    idx = estimate.topk(candidates, dim=-1, sorted=False).indices
    selected = matrix.index_select(0, idx.flatten()).view(*idx.shape, -1)
    accurate = torch.bmm(selected, x[..., None]).squeeze(-1)
    return estimate.scatter(1, idx, accurate)


def linear(x, w):
    return F.linear(x, w) if isinstance(w, torch.Tensor) else w(x)


def pack_layer(w, group, fast_prefill=False, *, routed=False):
    """Preserve norms and router precision. Each layer is packed before reading the next."""

    def pack(x):
        return Packed(x, group, fast_prefill)

    # A single launch reads the same activation for all projections. Quantization is
    # per output row, so concatenation never changes group boundaries.
    if all(key in w for key in ("q", "k", "v")):
        w["qkv"] = pack(torch.cat([w.pop(key) for key in ("q", "k", "v")]))
    if "ffn" in w:
        gate, up, down = w.pop("ffn")
        w["gate_up"] = pack(torch.cat((gate, up)))
        w["down"] = pack(down)
    for k in ("q", "k", "v", "out", "q_a", "kv", "kv_a"):
        if k in w:
            w[k] = pack(w[k])
    if "shared" in w:
        w["shared"] = tuple(map(pack, w["shared"]))
    if "experts" in w:
        # Pack one matrix at a time. The last stage need not fit a BF16
        # copy of an entire expert layer alongside the W4 model.
        from .text_weights import Source

        def expert(matrix):
            if isinstance(matrix, Source):
                matrix = matrix.materialize(w["gate"].device, torch.bfloat16)
            return pack(matrix)

        sources = w.pop("experts")
        stream = (tuple(map(expert, parts)) for parts in sources)
        if routed:
            from .routed import Routed

            w["routed"] = Routed(stream, len(sources))
            w["experts"] = w["routed"].views
        else:
            w["experts"] = list(stream)
    return w
