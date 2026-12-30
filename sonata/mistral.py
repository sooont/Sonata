"""Inspect a local checkpoint without importing a tensor runtime or executing model code."""

import json
import math
from pathlib import Path

from .consolidated import candidate, convert

DECODERS = {"mistral", "mixtral", "ministral3", "mistral4"}


def _read(path):
    if path.stat().st_size > 32 << 20:
        raise ValueError(f"unexpected JSON size for {path.name}")
    doc = json.loads(path.read_bytes())
    if not isinstance(doc, dict):
        raise ValueError(f"{path.name} must contain a JSON object")  # noqa: TRY004
    return doc


def read_config(source):
    path = Path(source)
    if path.is_dir():
        path = path / ("config.json" if (path / "config.json").is_file() else "params.json")
    return _read(path)


def _integer(data, name, fallback=None):
    v = data.get(name, fallback)
    if type(v) is not int or v <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return v


def _number(v, name, minimum=0):
    if type(v) not in (int, float) or not math.isfinite(v) or v <= minimum:
        raise ValueError(f"invalid {name}")
    return float(v)


class TextConfig:
    """A dimension check shared by the dry-run inspector and the actual loader."""

    def __init__(self, config):
        self.original = bool(candidate(config))
        self.recurrent = config.get("model_type") == "mamba2"
        if self.recurrent:
            self.mamba(config)
            return
        if self.original:
            config = convert(config)
        wrapper = config.get("model_type") == "mistral3"
        t = config.get("text_config") if wrapper else config
        if not isinstance(t, dict) or t.get("model_type") not in DECODERS:
            raise ValueError("no supported text decoder in this configuration")
        self.family = t["model_type"]
        self.wrapped = wrapper
        self.dim = _integer(t, "hidden_size")
        self.layers = _integer(t, "num_hidden_layers")
        self.heads = _integer(t, "num_attention_heads")
        self.kv = _integer(t, "num_key_value_heads", self.heads)
        self.width = _integer(t, "intermediate_size")
        self.vocab = _integer(t, "vocab_size")
        self.context = _integer(t, "max_position_embeddings")
        self.tied = bool(t.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))
        self.eps = _number(t.get("rms_norm_eps", 1e-5), "rms_norm_eps")
        if self.dim % self.heads and not t.get("head_dim"):
            raise ValueError("set head_dim when hidden_size does not divide across heads")
        self.head = _integer(t, "head_dim", self.dim // self.heads)
        if self.heads % self.kv:
            raise ValueError("num_key_value_heads must divide num_attention_heads")
        if t.get("hidden_act", "silu") != "silu" or t.get("attention_bias") or t.get("mlp_bias"):
            raise ValueError("only bias-free attention and SiLU feed-forward layers are supported")
        self.window = _integer(t, "sliding_window") if t.get("sliding_window") is not None else None
        types = t.get("layer_types")
        if types is not None:
            if len(types) != self.layers or any(
                k not in ("full_attention", "sliding_attention") for k in types
            ):
                raise ValueError("invalid attention schedule")
            if "sliding_attention" in types and not self.window:
                raise ValueError("missing sliding_window")
        self.windows = tuple(
            None if types and types[i] == "full_attention" else self.window
            for i in range(self.layers)
        )
        self.experts = self.top = self.shared = self.dense = 0
        self.expert_width = self.width
        self.multiplier = 1.0
        self.rotary = self.value = self.head
        self.q_rank = self.kv_rank = self.plain = 0
        self.interleave = self.original
        if self.family == "mistral4":
            self.rotary = _integer(t, "qk_rope_head_dim")
            self.plain = _integer(t, "qk_nope_head_dim")
            self.head = self.rotary + self.plain
            self.value = _integer(t, "v_head_dim")
            self.kv_rank = _integer(t, "kv_lora_rank")
            self.q_rank = _integer(t, "q_lora_rank") if t.get("q_lora_rank") is not None else 0
            self.interleave = bool(t.get("rope_interleave", True))
            self.experts = _integer(t, "n_routed_experts")
            self.shared = _integer(t, "n_shared_experts")
            self.expert_width = _integer(t, "moe_intermediate_size")
            self.dense = t.get("first_k_dense_replace", 0)
            if type(self.dense) is not int or not 0 <= self.dense <= self.layers:
                raise ValueError("invalid number of initial dense layers")
            if (
                self.heads != self.kv
                or t.get("n_group", 1) != 1
                or t.get("topk_group", 1) != 1
                or not t.get("norm_topk_prob", True)
            ):
                raise ValueError("unsupported Mistral 4 grouped routing or head layout")
            self.multiplier = _number(t.get("routed_scaling_factor", 1), "routed_scaling_factor")
        elif self.family == "mixtral":
            self.experts = _integer(t, "num_local_experts")
        elif t.get("num_local_experts") or t.get("n_routed_experts"):
            raise ValueError("unexpected experts in dense configuration")
        if self.experts:
            self.top = _integer(t, "num_experts_per_tok")
            if self.top > self.experts:
                raise ValueError("routing selects more experts than available")
        if self.rotary % 2:
            raise ValueError("rotary head size must be even")
        rope = t.get("rope_parameters") or t.get("rope_scaling") or {}
        if not isinstance(rope, dict):
            raise ValueError("expected a RoPE configuration object")  # noqa: TRY004
        self.theta = _number(rope.get("rope_theta", t.get("rope_theta", 10000)), "rope_theta", 1)
        self.rope = rope.get("rope_type", rope.get("type", "default"))
        if self.rope not in ("default", "yarn"):
            raise ValueError(f"unsupported RoPE type {self.rope}")
        if not math.isclose(
            rope.get("partial_rotary_factor", self.rotary / self.head), self.rotary / self.head
        ):
            raise ValueError("unexpected partial rotary size")
        self.rope_args = dict(rope)
        if self.rope == "yarn":
            _integer(rope, "original_max_position_embeddings")
            _number(rope.get("factor"), "factor")
            _number(rope.get("beta_fast", 32), "beta_fast")
            _number(rope.get("beta_slow", 1), "beta_slow")
        quant = config.get("quantization_config") or t.get("quantization_config") or {}
        self.block_fp8 = self.original and quant.get("weight_block_size") == [128, 128]
        self.fp8 = quant.get("quant_method") == "fp8" and (
            quant.get("weight_block_size") is None or self.block_fp8
        )
        self.nvfp4 = self.original and quant.get("quant_method") == "nvfp4-expand"
        if quant and not (self.fp8 or self.nvfp4):
            raise ValueError(
                "unsupported quantization, use floating-point or per-tensor FP8 weights"
            )

    def mamba(self, t):
        self.family = "mamba2"
        self.wrapped = self.fp8 = self.block_fp8 = self.nvfp4 = False
        self.dim = _integer(t, "hidden_size")
        self.heads = _integer(t, "num_heads")
        self.head = _integer(t, "head_dim")
        self.layers = _integer(t, "num_hidden_layers")
        self.groups = _integer(t, "n_groups")
        self.width = self.dim * _integer(t, "expand")
        self.vocab = _integer(t, "vocab_size")
        self.tied = bool(t.get("tie_word_embeddings", False))
        self.eps = _number(t.get("layer_norm_epsilon", 1e-5), "layer_norm_epsilon")
        self.kernel = _integer(t, "conv_kernel")
        self.state = _integer(t, "state_size")
        self.conv_bias = bool(t.get("use_conv_bias", True))
        self.conv_dim = self.width + 2 * self.groups * self.state
        self.step_limit = tuple(t.get("time_step_limit", [0.0, float("inf")]))
        self.fp32_residual = bool(t.get("residual_in_fp32", True))
        self.experts = 0
        self.context = _integer(t, "max_position_embeddings", 2**31 - 1)
        if (
            self.head * self.heads != self.width
            or self.heads % self.groups
            or t.get("use_bias", False)
            or t.get("hidden_act", "silu") != "silu"
            or t.get("quantization_config")
            or len(self.step_limit) != 2
            or self.kernel < 2
        ):
            raise ValueError("unsupported Mamba 2 layout")

    def describe(self):
        if self.recurrent:
            return {
                "decoder": self.family,
                "format": "hf",
                "layers": self.layers,
                "hidden": self.dim,
                "heads": self.heads,
                "weights": "float",
                "state_bytes_per_slot_bf16": self.layers
                * (4 * self.width * self.state + 2 * self.conv_dim * (self.kernel - 1)),
            }
        return {
            "decoder": self.family,
            "format": "consolidated" if self.original else "hf",
            "wrapped": self.wrapped,
            "layers": self.layers,
            "hidden": self.dim,
            "heads": self.heads,
            "kv_heads": self.kv,
            "head_dim": self.head,
            "experts": self.experts,
            "top_k": self.top,
            "rope": self.rope,
            "weights": "nvfp4-expand" if self.nvfp4 else ("fp8-expand" if self.fp8 else "float"),
            "kv_bytes_per_token_bf16": self.layers * self.kv * (self.head + self.value) * 2,
        }


def classify(c):
    kind = c.get("model_type")
    if kind in DECODERS or kind in ("mistral3", "mamba2") or candidate(c):
        try:
            info = TextConfig(c).describe()
            return dict(route="text", **info)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            return {"route": "unsupported", "decoder": kind or "consolidated", "reason": str(exc)}
    moe = c.get("moe") or {}
    if not isinstance(moe, dict):
        return {"route": "unsupported", "decoder": "unknown", "reason": "invalid MoE config"}
    if moe.get("expert_latent_dim") and c.get("dsa"):
        dims = (
            c.get("dim"),
            c.get("n_layers"),
            c.get("n_heads"),
            c.get("head_dim"),
            c.get("n_kv_heads"),
            c.get("vocab_size"),
            moe.get("expert_latent_dim"),
            moe.get("expert_hidden_dim"),
            moe.get("num_experts"),
            moe.get("num_experts_per_tok"),
        )
        if dims == (3072, 72, 16, 256, 1, 262144, 768, 4096, 512, 10):
            return {
                "route": "nano",
                "decoder": "mistral5-nano",
                "layers": 72,
                "experts": 512,
                "top_k": 10,
                "reason": "Use only the Nano adapter's pinned source revision and file hashes.",
            }
        return {
            "route": "unsupported",
            "decoder": "latent-moe",
            "reason": "Nano kernels have different dimensions.",
        }
    if kind in {"voxtral", "voxtral_tts", "voxtral_realtime", "mistral_contrastive"} or c.get(
        "quantile_knots"
    ):
        return {"route": "other-task", "decoder": kind or "forecasting"}
    if c.get("kv_lora_rank") and not moe:
        kind = "draft"
    elif c.get("dsa"):
        kind = kind or "indexed-mla"
    elif c.get("kv_lora_rank"):
        kind = "mla-original"
    elif c.get("vision_encoder"):
        kind = "vision-original"
    return {
        "route": "unsupported",
        "decoder": kind or "original",
        "reason": "No validated text loader for this format.",
    }


def local_files(path):
    """Allow only checkpoint shard names within the supplied directory."""
    root = Path(path)
    base = (
        "consolidated"
        if not (root / "config.json").is_file() and (root / "params.json").is_file()
        else "model"
    )
    index = base + ".safetensors.index.json"
    if (root / index).is_file():
        weights = _read(root / index).get("weight_map")
        if not isinstance(weights, dict) or not weights:
            raise ValueError("empty checkpoint index")
        for name in weights.values():
            if (
                not isinstance(name, str)
                or not name.endswith(".safetensors")
                or any(ch in name for ch in ("/", "\\", ":", "\x00"))
            ):
                raise ValueError("invalid checkpoint shard name")
        return sorted(set(weights.values()))
    return [base + ".safetensors"]


def inspect_path(path):
    source = Path(path)
    result = classify(read_config(source))
    if source.is_dir() and result["route"] == "text":
        files = local_files(source)
        result["missing_shards"] = [n for n in files if not (source / n).is_file()]
        result["tokenizer_json"] = (source / "tokenizer.json").is_file()
    return result
