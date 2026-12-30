"""Pixtral-family image encoder. Only one vision block is placed on the device at a time."""

from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from .mistral import TextConfig, _integer, _number, read_config
from .text_ops import norm, rotate
from .text_weights import checkpoint


@dataclass(frozen=True)
class ImageFeatures:
    positions: tuple[int, ...]
    vectors: torch.Tensor

    def apply(self, x, offset):
        """Only replace image patch IDs in this chunk. Row separators keep their embeddings."""
        a = bisect_left(self.positions, offset)
        b = bisect_left(self.positions, offset + len(x))
        if b > a:
            rows = torch.tensor(self.positions[a:b], device=x.device) - offset
            x.index_copy_(0, rows, self.vectors[a:b].to(x.device, x.dtype))


class Vision:
    def __init__(self, p, c, source, device, dtype):
        spec = p.get("vision_config") or p.get("vision_encoder")
        if not spec:
            raise ValueError("this checkpoint has no supported vision encoder")
        self.source = source
        self.device = device
        self.dtype = dtype
        self.width = c.dim
        self.eps = c.eps
        self.dim = _integer(spec, "hidden_size")
        self.depth = _integer(spec, "num_hidden_layers")
        self.heads = _integer(spec, "num_attention_heads")
        self.head = self.dim // self.heads
        self.mid = _integer(spec, "intermediate_size")
        self.patch = _integer(spec, "patch_size")
        self.limit = _integer(spec, "image_size")
        self.merge = _integer(spec, "spatial_merge_size", p.get("spatial_merge_size", 1))
        self.token = _integer(spec, "image_token_id", p.get("image_token_index"))
        self.bias = spec.get("adapter_bias", p.get("multimodal_projector_bias", True))
        self.approx = "tanh" if spec.get("projector_gelu_tanh_approximate") else "none"
        self.pre = spec.get("add_pre_mm_projector_layer_norm", self.merge > 1)
        rope = spec.get("rope_parameters") or {}
        self.theta = _number(
            rope.get("rope_theta", spec.get("rope_theta", 10000.0)), "vision theta"
        )
        if (
            self.head * self.heads != self.dim
            or self.head % 4
            or self.merge not in (1, 2)
            or self.token >= c.vocab
            or _integer(spec, "num_channels") != 3
            or spec.get("head_dim", self.head) != self.head
            or spec.get("hidden_act", "silu") != "silu"
            or p.get("projector_hidden_act", "gelu") != "gelu"
            or p.get("vision_feature_layer", -1) != -1
            or rope.get("rope_type", "default") not in ("default", "axial")
            or spec.get("mm_projector_id", "patch_merge") != "patch_merge"
        ):
            raise ValueError("unsupported Pixtral vision encoder")
        self.original = "vision_encoder.patch_conv.weight" in source
        self.root = "model." if "model.vision_tower.patch_conv.weight" in source else ""
        self.tower = "vision_encoder." if self.original else self.root + "vision_tower."

    def get(self, name, *shape):
        if name not in self.source:
            raise ValueError(f"missing vision weight {name}")
        value = self.source[name]
        if value.shape != tuple(shape) or value.dtype not in (
            torch.bfloat16,
            torch.float32,
            torch.float16,
        ):
            raise ValueError(f"unexpected vision weight {name}")
        return value.to(device=self.device, dtype=self.dtype)

    def patches(self):
        return self.get(
            self.tower + "patch_conv.weight", self.dim, 3, self.patch, self.patch
        ), self.get(self.tower + "ln_pre.weight", self.dim)

    def layer(self, i):
        base = f"{self.tower}transformer.layers.{i}."
        d, m = self.dim, self.mid
        q, k, v, o, up, down, gate = (
            ("wq", "wk", "wv", "wo", "w3", "w2", "w1")
            if self.original
            else ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj")
        )
        return (
            self.get(base + "attention_norm.weight", d),
            *(self.get(base + "attention." + op + ".weight", d, d) for op in (q, k, v, o)),
            self.get(base + "ffn_norm.weight", d),
            self.get(base + "feed_forward." + gate + ".weight", m, d),
            self.get(base + "feed_forward." + up + ".weight", m, d),
            self.get(base + "feed_forward." + down + ".weight", d, m),
        )

    def adapter(self):
        d, width = self.dim, self.width
        prefix = "" if self.original else self.root + "multi_modal_projector."
        inp, out, n = (
            (
                "vision_language_adapter.w_in",
                "vision_language_adapter.w_out",
                "pre_mm_projector_norm",
            )
            if self.original
            else ("linear_1", "linear_2", "norm")
        )
        return (
            self.get(prefix + n + ".weight", d) if self.pre else None,
            self.get(prefix + "patch_merger.merging_layer.weight", d, self.merge**2 * d)
            if self.merge > 1
            else None,
            self.get(prefix + inp + ".weight", width, d),
            self.get(prefix + inp + ".bias", width) if self.bias else None,
            self.get(prefix + out + ".weight", width, width),
            self.get(prefix + out + ".bias", width) if self.bias else None,
        )

    def table(self, h, w):
        freq = self.theta ** (
            -torch.arange(0, self.head, 2, dtype=torch.float32, device=self.device) / self.head
        )
        y = torch.outer(torch.arange(h, device=self.device), freq[::2])
        x = torch.outer(torch.arange(w, device=self.device), freq[1::2])
        phase = torch.cat((y.repeat_interleave(w, dim=0), x.repeat(h, 1)), dim=-1)
        return phase.cos().to(self.dtype), phase.sin().to(self.dtype), None

    def block(self, x, table, weights):
        pre, q, k, v, o, post, gate, up, down = weights
        z = norm(x, pre, 1e-5)

        def heads(proj):
            return F.linear(z, proj).view(len(z), self.heads, self.head).transpose(0, 1)

        query = rotate(heads(q), table, self.original)
        key = rotate(heads(k), table, self.original)
        # Keep the non-causal attention within one image.
        y = F.scaled_dot_product_attention(query[None], key[None], heads(v)[None])
        x = x + F.linear(y[0].transpose(0, 1).reshape(len(x), self.dim), o)
        z = norm(x, post, 1e-5)
        return x + F.linear(F.silu(F.linear(z, gate)) * F.linear(z, up), down)

    @torch.inference_mode()
    def encode(self, pixels):
        edge = self.patch * self.merge
        if (
            pixels.ndim != 3
            or pixels.shape[0] != 3
            or any(n % edge or not 0 < n <= self.limit for n in pixels.shape[1:])
        ):
            raise ValueError("image grid and checkpoint patch sizes disagree")
        conv, pre = self.patches()
        z = F.conv2d(pixels.to(device=self.device, dtype=self.dtype)[None], conv, stride=self.patch)
        h, w = z.shape[-2:]
        x = norm(z[0].flatten(1).T, pre, 1e-5)
        table = self.table(h, w)
        for i in range(self.depth):
            x = self.block(x, table, self.layer(i))
        before, merger, first, a, second, b = self.adapter()
        if before is not None:
            x = norm(x, before, self.eps)
        if merger is not None:
            grid = x.T.reshape(1, self.dim, h, w)
            x = F.linear(F.unfold(grid, kernel_size=self.merge, stride=self.merge)[0].T, merger)
        return F.linear(F.gelu(F.linear(x, first, a), approximate=self.approx), second, b)


def image_prompt(root, path, prompt):
    from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from PIL import Image, ImageOps

    from .service import TextVocab, native_tokenizer

    source = native_tokenizer(root)
    if not source:
        raise ValueError("image prompts need the official Mistral tokenizer")
    tok = TextVocab(source)
    with Image.open(path) as raw:
        if raw.width * raw.height > 40_000_000:
            raise ValueError("image is larger than 40 megapixels")
        im = ImageOps.exif_transpose(raw).convert("RGB")
        parts = [ImageChunk(image=im), TextChunk(text=prompt)]
        req = ChatCompletionRequest(messages=[UserMessage(content=parts)])
        value = tok.encoder.encode_chat_completion(req)
    if len(value.images) != 1:
        raise ValueError("expected one processed image")
    return list(value.tokens), torch.tensor(value.images[0]), tok


@torch.inference_mode()
def project(root, ids, pixels, device, dtype):
    p = read_config(Path(root))
    with checkpoint(root) as archive:
        model = Vision(p, TextConfig(p), archive, device, dtype)
        positions = tuple(i for i, t in enumerate(ids) if t == model.token)
        features = model.encode(pixels)
    if len(positions) != len(features):
        raise ValueError("the tokenizer did not produce one image token per projected patch")
    return ImageFeatures(positions, features)
