"""Dual encoder for local Mistral Multimodal Embed text, stills and sampled frames."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .mistral import embed_spec, read_config
from .text import partition
from .text_ops import norm, rotate
from .text_weights import checkpoint


def positions(head, size, theta, device):
    """Paired frequencies for text, axial image positions or a time/row/column grid."""
    coords = torch.meshgrid(*(torch.arange(d, device=device) for d in size), indexing="ij")
    half = head // 2
    if len(size) == 3:
        side = half // 3
        parts = (half - 2 * side, side, side)
        bands = [theta ** (-torch.arange(m, device=device).float() / m) for m in parts]
    else:
        freq = 1.0 / (theta ** (torch.arange(half, device=device).float() / half))
        bands = [freq[i :: len(size)] for i in range(len(size))]
    phase = torch.cat([x.reshape(-1, 1) * f for x, f in zip(coords, bands, strict=True)], -1)
    return phase.cos(), phase.sin(), None


def _project(x, weight, bias=None):
    # A mapped matrix stays in the original dtype until its projection.
    # Already resident matrices reuse the original storage via Tensor.to.
    return F.linear(x, weight.to(x), bias)


class Encoder:
    """Load exactly the towers needed for a query. Optionally stage one matrix at a time."""

    @classmethod
    def load(cls, path, mode, devices=("cpu",), dtype=torch.float32, *, stream_weights=False):
        with checkpoint(path) as source:
            return cls(
                read_config(path), source, mode, devices, dtype, stream_weights=stream_weights
            )

    def __init__(self, p, source, mode, devices, dtype, *, stream_weights=False):
        embed_spec(p)
        if mode not in ("text", "image", "frames"):
            raise ValueError("expected text, image or frames")
        if not devices or not all(devices):
            raise ValueError("choose at least one device")
        self.mode = mode
        self.config = p
        self.dtype = dtype
        self.start, self.end = devices[0], devices[-1]
        self.causal = mode == "text"
        name = "text" if self.causal else "vision"
        root = name + "_model."
        d = self.dim = p[name + "_dim"]
        hidden = p[name + "_intermediate_size"]
        depth = p[name + "_num_hidden_layers"]
        self.heads = p[name + "_num_attention_heads"]
        self.theta = p[name + "_rope_theta"]
        self.eps = p[name + "_norm_eps"]
        self.merge = p["spatial_merge_size"]
        self.patch = p["patch_size"]

        def get(key, dev, *dims):
            weight = source[key]
            if weight.shape != tuple(dims) or weight.dtype not in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            ):
                raise ValueError("invalid embedding weight " + key)
            if stream_weights and weight.ndim > 1:
                return weight
            return weight.to(device=dev, dtype=dtype)

        self.temp = []
        if self.causal:
            self.token = get(root + "embed_tokens.weight", self.start, p["text_vocab_size"], d)
            self.final = get(root + "norm.weight", self.end, d)
            project = "text_projection"
        else:
            self.conv = get(root + "patch_conv.weight", self.start, d, 3, self.patch, self.patch)
            self.pre = get(root + "ln_pre.weight", self.start, d)
            self.reduce = get(root + "pre_mm_projector_norm.weight", self.end, d)
            self.merger = get(
                root + "patch_merger.merging_layer.weight", self.end, d, d * self.merge**2
            )
            self.final = get(root + "contrastive_pre_norm.weight", self.end, d)
            if mode == "frames":
                hidden_t = d * p["temporal_mlp_ratio"]

                def pair(key, n, *shape):
                    return get(key + ".weight", self.end, n, *shape), get(
                        key + ".bias", self.end, n
                    )

                for j in range(p["temporal_num_hidden_layers"]):
                    key = f"temporal_encoder.blocks.{j}."
                    self.temp.append(
                        (
                            pair(key + "norm1", d),
                            *(pair(key + op + "_proj", d, d) for op in ("q", "k", "v", "out")),
                            pair(key + "norm2", d),
                            pair(key + "mlp.c_fc", hidden_t, d),
                            pair(key + "mlp.c_proj", d, hidden_t),
                        )
                    )
                self.last = pair("temporal_encoder.norm", d)
            project = "visual_projection"
        self.project = get(root + project + ".weight", self.end, p["projection_dim"], d)
        self.stages = []
        for device, indices in partition(depth, devices):
            layers = []
            for i in indices:
                key = f"{root}layers.{i}."
                layers.append(
                    (
                        get(key + "input_layernorm.weight", device, d),
                        *(
                            get(key + "self_attn." + op + "_proj.weight", device, d, d)
                            for op in ("q", "k", "v", "o")
                        ),
                        get(key + "post_attention_layernorm.weight", device, d),
                        get(key + "mlp.gate_proj.weight", device, hidden, d),
                        get(key + "mlp.up_proj.weight", device, hidden, d),
                        get(key + "mlp.down_proj.weight", device, d, hidden),
                    )
                )
            self.stages.append((device, layers))

    def attention(self, x, table, params, temporal=False):
        n = self.config["temporal_num_attention_heads"] if temporal else self.heads

        def projection(y, p):
            return _project(y, *p) if temporal else _project(y, p)

        q, k, v = (projection(x, p).unflatten(-1, (n, -1)).transpose(1, 2) for p in params[:3])
        q, k = (rotate(y, table, not temporal).to(x.dtype) for y in (q, k))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return projection(a.transpose(1, 2).reshape_as(x), params[3])

    def temporal(self, x, h, w):
        n = self.config["temporal_num_attention_heads"]
        angles = positions(
            self.dim // n, (len(x), h, w), self.config["temporal_rope_theta"], self.end
        )
        z = x.reshape(1, -1, self.dim)
        for a, *proj, b, up, down in self.temp:
            z = z + self.attention(F.layer_norm(z, (self.dim,), *a), angles, proj, True)
            y = F.layer_norm(z, (self.dim,), *b)
            z = z + _project(F.gelu(_project(y, *up)), *down)
        return F.layer_norm(z, (self.dim,), *self.last)

    @torch.inference_mode()
    def encode(self, inputs):
        if self.causal:
            # Validate the short ID sequence and find EOS before transferring it.
            ids = torch.as_tensor(inputs, device="cpu", dtype=torch.long)
            if ids.ndim != 1 or not len(ids) or ids.min() < 0 or ids.max() >= len(self.token):
                raise ValueError("expected a single sequence of valid token IDs")
            match = (ids == self.config["eos_token_id"]).nonzero()
            if not len(match):
                raise ValueError("text embedding requires an EOS token")
            x = F.embedding(ids[: int(match[0, 0]) + 1].to(self.token.device), self.token)[None].to(
                self.start, self.dtype
            )
            grid = (x.size(1),)
        else:
            x = inputs.to(self.start, self.dtype)
            if self.mode == "image":
                x = x.unsqueeze(0)
            if (
                x.ndim != 4
                or not len(x)
                or x.size(1) != 3
                or any(v == 0 or v % (self.merge * self.patch) for v in x.shape[-2:])
            ):
                raise ValueError("invalid frame or image patch grid")
            x = F.conv2d(x, self.conv.to(x), stride=self.patch)
            grid = x.shape[-2:]
            x = norm(x.flatten(2).transpose(1, 2), self.pre, self.eps)
        for device, blocks in self.stages:
            x = x.to(device)
            table = positions(self.dim // self.heads, grid, self.theta, device)
            for pre, *proj, post, gate, up, down in blocks:
                x = x + self.attention(norm(x, pre, self.eps), table, proj)
                y = norm(x, post, self.eps)
                x = x + _project(F.silu(_project(y, gate)) * _project(y, up), down)
        if self.causal:
            pooled = norm(x[0, -1], self.final, self.eps)
        else:
            y = norm(x, self.reduce, self.eps).transpose(1, 2).reshape(-1, self.dim, *grid)
            patches = F.unfold(y, kernel_size=self.merge, stride=self.merge).transpose(1, 2)
            x = _project(patches, self.merger)
            if self.temp:
                x = self.temporal(x, grid[0] // self.merge, grid[1] // self.merge)
            pooled = norm(x, self.final, self.eps).amax((0, 1))
        return F.normalize(_project(pooled, self.project).float(), dim=-1)


def pixels(path, edge=448):
    import cv2
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        if image.width * image.height > 40_000_000:
            raise ValueError("image is larger than 40 megapixels")
        scale = edge / max(image.size)
        dims = tuple(28 * max(1, math.ceil(round(scale * d) / 28)) for d in image.size)
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    pix = torch.from_numpy(cv2.resize(rgb, dims, interpolation=cv2.INTER_AREA))
    mean = pix.new_tensor([0.48145466, 0.4578275, 0.40821073])
    spread = pix.new_tensor([0.26862954, 0.26130258, 0.27577711])
    return ((pix - mean) / spread).permute(2, 0, 1).contiguous()


def main(argv):
    p = argparse.ArgumentParser(prog="sonata embed", description=__doc__)
    p.add_argument("checkpoint", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--image", type=Path)
    group.add_argument(
        "--frames", type=Path, nargs="+", help="ordered, already sampled frames of one clip"
    )
    p.add_argument("--devices", default="cpu")
    p.add_argument("--threads", type=int)
    p.add_argument(
        "--stream-weights",
        action="store_true",
        help="map source matrices on CPU, casting and transferring one projection at a time",
    )
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    args = p.parse_args(argv)
    try:
        if args.threads:
            torch.set_num_threads(args.threads)
        if args.text is not None:
            from tokenizers import Tokenizer

            mode = "text"
            inputs = (
                Tokenizer.from_file(str(args.checkpoint / "tokenizer.json")).encode(args.text).ids
            )
        elif args.frames:
            mode = "frames"
            inputs = torch.stack([pixels(path, 224) for path in args.frames])
        else:
            mode = "image"
            inputs = pixels(args.image)
        model = Encoder.load(
            args.checkpoint,
            mode,
            args.devices.split(","),
            getattr(torch, args.dtype),
            stream_weights=args.stream_weights,
        )
        vector = model.encode(inputs)
        print(json.dumps({"embedding": vector.tolist()}, allow_nan=False))
    except ModuleNotFoundError as exc:
        p.error(f"Missing {exc.name}. Install sonata-inference[embed].")
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError, OSError) as exc:
        p.error(str(exc))
