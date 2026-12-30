"""Local, tensor-only loading for the portable text graph."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from .consolidated import Original
from .mistral import local_files


@contextmanager
def checkpoint(source):
    """Open individual shards once. Never import code or deserialize Python objects."""
    from safetensors import safe_open

    with ExitStack() as stack:
        shards = {}
        for name in local_files(source):
            handle = stack.enter_context(
                safe_open(str(Path(source) / name), framework="pt", device="cpu")
            )
            for key in handle.keys():  # noqa: SIM118 - safe_open exposes keys, no iterator
                if key in shards:
                    raise ValueError(f"duplicated tensor {key}")
                shards[key] = handle

        class Reader:
            def __contains__(self, key):
                return key in shards

            def __getitem__(self, key):
                return shards[key].get_tensor(key)

        yield Reader()


def _expand(value, scale):
    """Expand per-tensor or per-expert FP8 weights once. Activation math stays floating point."""
    shape = value.shape
    n = scale.numel()
    if n != 1 and (value.ndim != 3 or n != shape[0]):
        raise ValueError("expected one FP8 scale per matrix")
    if not scale.is_meta and not (torch.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError("invalid FP8 scale")
    return value.float() * scale.float().reshape(n, *([1] * (value.ndim - 1)))


@dataclass(frozen=True)
class Source:
    """A tensor view and any scales. Views keep the local safetensors mapping alive."""

    raw: torch.Tensor
    scale: torch.Tensor | None = None
    global_scale: torch.Tensor | None = None
    block: bool = False

    @property
    def nbytes(self):
        return sum(
            x.numel() * x.element_size()
            for x in (self.raw, self.scale, self.global_scale)
            if x is not None
        )

    def expert(self, i, half=None):
        if self.raw.ndim != 3 or self.global_scale is not None or self.block:
            raise ValueError("only stacked floating-point or per-expert FP8 can be sliced")
        scale = self.scale
        if scale is not None and scale.numel() != 1:
            scale = scale.reshape(-1)[i : i + 1]
        raw = self.raw[i]
        if half is not None:
            raw = raw.chunk(2, dim=0)[half]
        return Source(raw, scale)

    def materialize(self, device, dtype):
        if self.scale is None:
            return self.raw.to(device=device, dtype=dtype, non_blocking=True)
        w = self.raw.to(device=device, non_blocking=True)
        scale = self.scale.to(device=device, non_blocking=True)
        if self.global_scale is not None:
            from .nvfp4 import expand

            size = (w.shape[0], w.shape[1] * 2)
            return expand(
                w, scale, self.global_scale.to(device=device, non_blocking=True), size, dtype
            )
        if self.block:
            if not scale.is_meta and not (torch.isfinite(scale).all() and (scale > 0).all()):
                raise ValueError("invalid FP8 scale")
            grid = scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
            return (w.float() * grid[: w.shape[0], : w.shape[1]]).to(dtype)
        return _expand(w, scale).to(dtype)


class Weights:
    def __init__(self, tensors, config, dtype, *, draft=False):
        if config.original:
            tensors = Original(tensors, config.block_fp8)
        self.data = tensors
        self.config = config
        self.dtype = dtype
        if draft:
            self.root = "model."
            return
        if config.recurrent:
            self.root = "backbone."
            return
        roots = ("model.", "language_model.model.", "model.language_model.")
        found = [p for p in roots if p + "embed_tokens.weight" in tensors]
        if len(found) != 1:
            raise ValueError("expected one HF text embedding in the checkpoint")
        self.root = found[0]

    def source(self, name, shape):
        if self.config.nvfp4 and name not in self.data and name + "_packed" in self.data:
            from .nvfp4 import validate

            if not all(name + ext in self.data for ext in ("_scale", "_global_scale")):
                raise ValueError(f"missing NVFP4 scale for {name}")
            raw, local, g = (
                self.data[name + suffix] for suffix in ("_packed", "_scale", "_global_scale")
            )
            validate(raw, local, g, shape)
            return Source(raw, local, g)
        if name not in self.data:
            raise ValueError(f"missing tensor {name}")
        raw = self.data[name]
        if self.config.modelopt and raw.dtype == torch.uint8:
            from .nvfp4 import validate

            local = self.data[name + "_scale"]
            global_scale = self.data[name + "_scale_2"]
            if global_scale.ndim != 0:
                raise ValueError("expected a scalar ModelOpt scale")
            # ModelOpt stores a multiplicative scale. The packed reader divides.
            g = global_scale.reshape(1).reciprocal()
            validate(raw, local, g, shape)
            return Source(raw, local, g)
        if tuple(raw.shape) != tuple(shape):
            raise ValueError(f"{name} shape {tuple(raw.shape)}, expected {tuple(shape)}")
        if raw.dtype in (torch.float16, torch.bfloat16, torch.float32):
            return Source(raw)
        if raw.dtype != torch.float8_e4m3fn or not self.config.fp8:
            raise ValueError(f"unsupported dtype {raw.dtype} for {name}")
        key = name + "_scale_inv"
        if key not in self.data:
            raise ValueError(f"missing scale {key}")
        scale = self.data[key]
        if self.config.block_fp8:
            if self.config.modelopt and scale.ndim == 4 and scale.shape[1::2] == (1, 1):
                scale = scale[:, 0, :, 0]
            if raw.ndim != 2 or scale.shape != tuple((n + 127) // 128 for n in shape):
                raise ValueError("expected one FP8 scale per 128 x 128 block")
        elif scale.numel() != 1 and (raw.ndim != 3 or scale.numel() != shape[0]):
            raise ValueError("expected one FP8 scale per matrix")
        return Source(raw, scale, block=self.config.block_fp8)

    def read(self, name, shape, device):
        return self.source(name, shape).materialize(device, self.dtype)

    def embedding(self, device):
        c = self.config
        name = "embeddings.weight" if c.recurrent else "embed_tokens.weight"
        return self.read(self.root + name, (c.vocab, c.dim), device)

    def readout(self, device):
        return (
            self.source("archive.wide_residual_readout.read_logit", (self.config.streams,))
            .materialize(device, torch.float32)
            .sigmoid()
        )

    def alpha(self, device):
        return self.source("archive.lerope.alpha", (self.config.rotary // 2,)).materialize(
            device, torch.float32
        )

    def final(self, device, embed):
        c = self.config
        norm = self.read(
            self.root + ("norm_f.weight" if c.recurrent else "norm.weight"), (c.dim,), device
        )
        if c.tied:
            head = embed.to(device=device)
        else:
            name = (
                "language_model.lm_head.weight"
                if self.root == "language_model.model."
                else "lm_head.weight"
            )
            head = self.read(name, (c.vocab, c.dim), device)
        return norm, head

    def layer(self, i, device, pool=None, cpu_experts=None, *, defer_experts=False):
        c = self.config
        if c.hybrid:
            from .hybrid_weights import layer

            return layer(self, i, device, pool, cpu_experts)
        if c.recurrent:
            from .mamba import layer

            return layer(c, i, self.read, device)
        base = self.root + f"layers.{i}."

        def get(name, *shape):
            return self.read(base + name + ".weight", shape, device)

        def att(name, *shape):
            return get("self_attn." + name, *shape)

        def ffn(name, width):
            return (
                get(name + ".gate_proj", width, c.dim),
                get(name + ".up_proj", width, c.dim),
                get(name + ".down_proj", c.dim, width),
            )

        layer = {
            "pre": get("input_layernorm", c.dim),
            "post": get("post_attention_layernorm", c.dim),
            "out": att("o_proj", c.dim, c.heads * c.value),
        }
        if c.delay is not None:
            from .realtime import delay_gain

            layer["delay_gain"] = delay_gain(get, c.dim, c.delay)
        if c.q_rank:
            layer.update(
                q_a=att("q_a_proj", c.q_rank, c.dim),
                q_norm=att("q_a_layernorm", c.q_rank),
                q=att("q_b_proj", c.heads * c.head, c.q_rank),
            )
        else:
            layer["q"] = att("q_proj", c.heads * c.head, c.dim)
        if c.indexed:
            from .indexed import load_layer

            layer.update(load_layer(self, i, device))
        elif c.kv_rank:
            layer.update(
                kv_a=att("kv_a_proj_with_mqa", c.kv_rank + c.rotary, c.dim),
                kv_norm=att("kv_a_layernorm", c.kv_rank),
                kv=att("kv_b_proj", c.heads * (c.plain + c.value), c.kv_rank),
            )
        else:
            layer.update(
                k=att("k_proj", c.kv * c.head, c.dim), v=att("v_proj", c.kv * c.value, c.dim)
            )
        if not c.experts or i < c.dense:
            layer["ffn"] = ffn("mlp", c.width)
            return layer

        e, w, d = c.experts, c.expert_width, c.dim

        expert_device, expert_dtype = device, self.dtype
        if cpu_experts is not None:
            expert_device, expert_dtype = (
                torch.device("cpu"),
                torch.float32
                if cpu_experts in ("packed", "bf16-fma")
                else getattr(torch, cpu_experts),
            )
            layer["host_dtype"] = expert_dtype

        def place_expert(source):
            if cpu_experts == "bf16-fma":
                from .cpu_bf16 import CPUBF16

                if source.scale is not None:
                    raise ValueError("bf16-fma requires unquantized weights")
                return CPUBF16(source.raw)
            if cpu_experts == "packed":
                from .cpu_fp4 import CPUFP4

                if source.global_scale is None:
                    raise ValueError("expected NVFP4 routed expert")
                return CPUFP4(source.raw, source.scale, source.global_scale)
            return (
                source
                if pool is not None or defer_experts
                else source.materialize(expert_device, expert_dtype)
            )

        def expert(name, rows, cols):
            return place_expert(self.source(base + name + ".weight", (rows, cols)))

        if pool is not None:
            layer.update(pool=pool, layer_id=i)
        if base + "block_sparse_moe.gate.weight" in self.data:
            layer["gate"] = get("block_sparse_moe.gate", e, d)

            def split(k):
                p = f"block_sparse_moe.experts.{k}."
                return expert(p + "w1", w, d), expert(p + "w3", w, d), expert(p + "w2", d, w)

            layer["experts"] = [split(k) for k in range(e)]
        else:
            layer["gate"] = get("mlp.gate", e, d)
            p = base + "mlp.experts."
            if p + "gate_up_proj" in self.data:
                pair = self.source(p + "gate_up_proj", (e, 2 * w, d))
                down = self.source(p + "down_proj", (e, d, w))
                if pool is not None or defer_experts or cpu_experts == "bf16-fma":
                    layer["experts"] = [
                        (
                            place_expert(pair.expert(k, 0)),
                            place_expert(pair.expert(k, 1)),
                            place_expert(down.expert(k)),
                        )
                        for k in range(e)
                    ]
                else:
                    gate, up = pair.materialize(expert_device, expert_dtype).chunk(2, dim=1)
                    output = down.materialize(expert_device, expert_dtype)
                    layer["experts"] = list(
                        zip(gate.unbind(), up.unbind(), output.unbind(), strict=True)
                    )
            else:

                def original(k):
                    p = f"mlp.experts.{k}."
                    return (
                        expert(p + "gate_proj", w, d),
                        expert(p + "up_proj", w, d),
                        expert(p + "down_proj", d, w),
                    )

                layer["experts"] = [original(k) for k in range(e)]
        if c.shared:
            layer["shared"] = ffn("mlp.shared_experts", w * c.shared)
        return layer
