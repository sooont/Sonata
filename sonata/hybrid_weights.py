"""Tensor-only loading for consolidated Mistral 5 text checkpoints."""

from dataclasses import dataclass
from functools import cache

import torch


@cache
def _mx_lut(device):
    """E8M0 group scale and E2M1 nibble form a 12-bit index. 255 is reserved."""
    levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    values = torch.tensor(levels + [-z for z in levels], device="cpu", dtype=torch.float32)
    powers = torch.tensor([2.0**i for i in range(-127, 128)], device="cpu", dtype=torch.float32)
    # Build once on the host. The blocking copy completes before another stream uses it.
    return (powers[:, None] * values[None, :]).flatten().to(device)


@dataclass(frozen=True)
class MX:
    codes: torch.Tensor
    exponents: torch.Tensor

    @property
    def nbytes(self):
        return self.codes.numel() + self.exponents.numel()

    def materialize(self, device, dtype):
        shape = (self.codes.shape[0], 2 * self.codes.shape[1])
        if self.codes.is_meta:
            return torch.empty(shape, device=device, dtype=dtype)
        packed = self.codes.to(device, non_blocking=True)
        scales = self.exponents.to(device, non_blocking=True)
        if (scales == 255).any():
            raise ValueError("invalid MXFP4 scale")
        grid = _mx_lut(packed.device)
        out = torch.empty(shape, device=device, dtype=dtype)
        for i in range(0, shape[0], 1024):
            raw = packed[i : i + 1024]
            e = scales[i : i + 1024].int() << 4
            ix = torch.stack([raw & 15, raw >> 4], -1).reshape(*e.shape, 32).int()
            ix.add_(e[..., None])
            out[i : i + len(raw)].copy_(grid[ix].flatten(1))
        return out


def mx(data, prefix, rows, cols):
    codes = data[prefix + ".weight"]
    scales = data[prefix + ".weight_scale"]
    if (
        codes.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or codes.shape != (rows, cols // 2)
        or scales.shape != (rows, cols // 32)
    ):
        raise ValueError(f"unexpected MXFP4 layout for {prefix}")
    return MX(codes, scales)


def layer(weights, i, device, pool, cpu_experts):
    c = weights.config
    idx, tag = c.blocks[i]
    data = weights.data.source
    base = f"layers.{idx}."
    d = c.dim

    def read(name, *shape, fp=False):
        key = base + name
        x = data[key]
        if x.shape != tuple(shape) or x.dtype not in (torch.bfloat16, torch.float32, torch.float16):
            raise ValueError(f"unexpected shape or dtype for {key}")
        # Nano's training export includes qscales next to already floating-point weights.
        # Check the auxiliary layout without applying those scales to BF16 again.
        if c.training_scales and name.endswith(".weight"):
            scale_key = key.removesuffix("weight") + "qscale_weight"
            if scale_key in data:
                scale = data[scale_key]
                if (
                    len(shape) != 2
                    or x.dtype != torch.bfloat16
                    or scale.dtype != torch.float32
                    or scale.shape != (shape[0], shape[1] // 32)
                ):
                    raise ValueError(f"unexpected scale layout for {key}")
        return x.to(device=device, dtype=torch.float32 if fp else weights.dtype)

    def connection(which):
        key = which + "_connection."

        def factor(name):
            return read(key + name + ".read_logit", c.streams, fp=True).sigmoid()

        r = factor("reader")
        w = read(key + "writer.write_logit", c.streams, fp=True).sigmoid() * 2
        f = (
            1
            - c.max_forget
            * (-read(key + "writer.discount.retention_logit", c.streams, fp=True)).sigmoid()
        )
        return r, w, f, read(which + "_norm.weight", d, fp=True)

    def attn(name, *shape, fp=False):
        return read("attention." + name, *shape, fp=fp)

    w = {"attn": connection("attention"), "tag": tag}
    if tag[0] == "M":
        h, k, v, j = c.g_heads, c.g_dim, c.g_value, c.updates
        qkv = [h * k, h * j * k, h * j * v]
        w.update(
            conv=torch.cat(
                [attn(p + "_conv1d.weight", r, c.kernel) for p, r in zip("qkv", qkv, strict=True)]
            ),
            gate=attn("wo_gate.weight", h * v, d),
            beta=attn("w_beta.weight", h * j, d, fp=True),
            decay=attn("w_decay.weight", h, d, fp=True),
            dt=attn("decay.dt_bias", h, fp=True),
            rate=-attn("decay.A_log", h, fp=True).exp(),
            norm=attn("o_norm.weight", h * v, fp=True),
            out=attn("wo.weight", d, h * v),
        )
    else:
        qkv = [c.heads * c.head, c.head, c.head]
        h, k = c.index_heads, c.index_dim
        w.update(
            iq=attn("indexer.wq_b.weight", h * k, d),
            ik=attn("indexer.wk.weight", k, d),
            iq_norm=attn("indexer.q_input_norm.weight", d, fp=True),
            iq_bias=attn("indexer.q_input_norm.bias", d, fp=True),
            ik_norm=attn("indexer.k_norm.weight", k, fp=True),
            ik_bias=attn("indexer.k_norm.bias", k, fp=True),
            mixing=attn("indexer.weights_proj.weight", h, d, fp=True),
            out=attn("wo.weight", d, c.heads * c.head),
        )
    w["qkv"] = torch.cat(
        [attn("w" + name + ".weight", r, d) for name, r in zip("qkv", qkv, strict=True)]
    )
    if len(tag) == 1:
        return w
    if tag[1] == "-":
        base = f"layers.{idx + 1}."
        group, width = "ffn.ffn", c.width
    else:
        group, width = "shared_experts", c.expert_width
    w.update(
        ffn=connection("ffn"),
        up=read(group + ".w1.weight", width, d),
        down=read(group + ".w2.weight", d, width),
    )
    if tag[1] == "-":
        return w
    l = c.latent
    w.update(
        shortcut=read("shortcut_moe_reader.read_logit", c.streams, fp=True).sigmoid(),
        pre=read("shortcut_moe_pre_norm.weight", d, fp=True),
        router=read("gate.weight", c.experts, d, fp=True),
        bias=read("router_biases", c.experts, fp=True),
        compress=read("routed_expert_down_proj.weight", l, d),
        expand=read("routed_expert_up_proj.weight", d, l),
        routed_norm=read("routed_expert_norm.weight", l, fp=True),
    )
    w["experts"] = []
    target, kind = device, weights.dtype
    if cpu_experts:
        target, kind = (
            "cpu",
            torch.float32 if cpu_experts == "packed" else getattr(torch, cpu_experts),
        )
        w["host_dtype"] = kind
    if pool is not None:
        w.update(pool=pool, layer_id=i)
    for expert in range(c.experts):
        prefix = base + f"experts.{expert}."
        matrices = (mx(data, prefix + "w1", width, l), mx(data, prefix + "w2", l, width))
        if cpu_experts == "packed":
            from .cpu_fp4 import CPUFP4

            matrices = tuple(CPUFP4(a.codes, a.exponents) for a in matrices)
        elif pool is None:
            matrices = tuple(a.materialize(target, kind) for a in matrices)
        w["experts"].append(matrices)
    return w
