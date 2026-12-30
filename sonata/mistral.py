"""Inspect a local checkpoint without importing a tensor runtime or executing model code."""

import json
import math
from pathlib import Path

from . import draft_config, hybrid_config, indexed_config
from .consolidated import candidate, convert

CHECKPOINT_ROUTES = frozenset({"text", "draft", "forecast", "embed", "audio", "tts"})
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
        self.latent_kv = False
        self.attention_scale = None
        self.delay = None
        self.hybrid = hybrid_config.candidate(config)
        self.indexed = indexed_config.candidate(config)
        self.original = self.indexed or bool(candidate(config))
        self.modelopt = False
        self.recurrent = config.get("model_type") == "mamba2"
        if self.hybrid:
            hybrid_config.configure(self, config)
            return
        if self.recurrent:
            self.mamba(config)
            return
        if self.indexed:
            config = indexed_config.normalize(config)
        elif self.original:
            config = convert(config)
        rt = config.get("model_type") == "voxtral_realtime"
        audio = rt or config.get("model_type") == "voxtral"
        wrapper = audio or config.get("model_type") == "mistral3"
        t = config.get("text_config") if wrapper else config
        if audio:
            expected = "voxtral_realtime_text" if rt else "llama"
            if rt:
                self.delay = _integer(config, "default_num_delay_tokens")
            if not isinstance(t, dict) or t.get("model_type") != expected:
                raise ValueError("unsupported Voxtral text model")
            t = dict(t, model_type="mistral")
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

        if self.indexed:
            indexed_config.configure(self, t)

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

    @property
    def individual_cache(self):
        return self.recurrent or self.indexed or self.hybrid or self.latent_kv

    def with_mla_scale(self, mode):
        """Match either convention used by the Mistral 4 MLA references."""
        if mode is None:
            return self
        if self.indexed or self.family != "mistral4" or mode not in ("base", "yarn"):
            raise ValueError("--mla-scale requires a Mistral 4 decoder and base or yarn")
        from copy import copy

        out = copy(self)
        out.attention_scale = None
        if mode == "yarn":
            amount = self.rope_args.get("mscale_all_dim")
            if self.rope != "yarn" or not amount:
                raise ValueError("--mla-scale yarn needs YaRN and mscale_all_dim")
            factor = self.rope_args["factor"]
            gain = 1 + 0.1 * _number(amount, "mscale_all_dim") * math.log(max(factor, 1))
            out.attention_scale = self.head**-0.5 * gain * gain
        return out

    def with_latent_kv(self, enabled):
        if not enabled:
            return self
        from copy import copy

        if self.family != "mistral4" or self.indexed or any(self.windows):
            raise ValueError("latent KV needs a full-attention Mistral 4 MLA checkpoint")
        out = copy(self)
        out.latent_kv = True
        return out

    def describe(self):
        if self.hybrid:
            return hybrid_config.describe(self)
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
            "kv_bytes_per_token_bf16": 2
            * (
                sum(indexed_config.cache_width(self, i) for i in range(self.layers))
                if self.indexed
                else self.layers
                * (
                    (self.kv_rank + self.rotary)
                    if self.latent_kv
                    else self.kv * (self.head + self.value)
                )
            ),
        }


def forecast_spec(p):
    levels = p["quantile_knots"]
    schedule = p["block_schedule"]
    d = _integer(p, "d_model")
    h = _integer(p, "num_heads")
    if (
        d != h * 64
        or _integer(p, "patch_size") != 32
        or not schedule
        or _integer(p, "block_size") != 32
        or _integer(p, "context_length") % 32
        or p.get("attn_bias")
        or p.get("mlp_bias")
        or not p.get("use_asinh")
        or p.get("stabilize_with_global")
        or not p.get("attend_missing_patches")
        or p["time_attn_gate"] != "sdpa_sigmoid"
        or p["variate_attn_gate"] != "sdpa_sigmoid"
        or any(k not in ("time", "time_variate") for k in schedule)
        or p["rope_partial_factor"] != 0.5
        or len(levels) != 21
        or levels[10] != 0.5
        or sorted(set(levels)) != levels
        or not all(
            0 < q < 1 and abs(q + r - 1) < 1e-8
            for q, r in zip(levels, reversed(levels), strict=True)
        )
    ):
        raise ValueError("unsupported Timestral configuration")
    for key in ("norm_eps", "minimum_scale", "quantile_width_factor", "rope_theta"):
        _number(p[key], key)
    _integer(p, "mlp_hidden_dim")
    return {
        "route": "forecast",
        "decoder": "timestral",
        "layers": len(schedule),
        "hidden": d,
        "format": "hf",
        "weights": "float",
        "reason": "Run sonata forecast with numeric observations.",
    }


def embed_spec(p):
    depths = []
    if (
        p.get("model_type") != "mistral_contrastive"
        or not p.get("ln_pre")
        or _integer(p, "num_channels") != 3
        or _integer(p, "patch_size") != 14
        or _integer(p, "spatial_merge_size") != 2
    ):
        raise ValueError("unsupported embedding checkpoint")
    for name in ("text", "vision", "temporal"):
        depths.append(_integer(p, name + "_num_hidden_layers"))
        _number(p[name + "_rope_theta"], "embedding theta")
        n = _integer(p, name + "_num_attention_heads")
        if name == "temporal":
            if _integer(p, "vision_dim") % (2 * n):
                raise ValueError("invalid temporal head size")
            _integer(p, "temporal_mlp_ratio")
            continue
        h = _integer(p, name + "_head_dim")
        if h % 4 or _integer(p, name + "_dim") != h * n:
            raise ValueError("invalid embedding head size")
        _integer(p, name + "_intermediate_size")
        _number(p[name + "_norm_eps"], "embedding norm")
    if _integer(p, "eos_token_id") >= _integer(p, "text_vocab_size"):
        raise ValueError("invalid embedding EOS")
    return {
        "route": "embed",
        "decoder": "mistral_contrastive",
        "format": "hf",
        "weights": "float",
        "layers": sum(depths),
        "hidden": _integer(p, "projection_dim"),
        "reason": "Run sonata embed with text, an image or a sequence of sampled frames.",
    }


def realtime_spec(p):
    a = p["audio_config"]
    c = TextConfig(p)
    heads = _integer(a, "num_attention_heads")
    rope = a["rope_parameters"]
    if (
        a["model_type"] != "voxtral_realtime_encoder"
        or _integer(a, "num_key_value_heads", heads) != heads
        or _integer(a, "head_dim") % 2
        or _integer(p, "audio_length_per_tok") != 2 * _integer(p, "downsample_factor")
        or a["activation_function"] != "gelu"
        or a["hidden_act"] != "silu"
        or p["projector_hidden_act"] != "gelu"
        or rope["rope_type"] != "default"
        or not c.tied
        or c.dim % 2
    ):
        raise ValueError("unsupported Voxtral Realtime configuration")
    for key in ("hidden_size", "num_mel_bins", "intermediate_size", "sliding_window"):
        _integer(a, key)
    _number(rope["rope_theta"], "audio rotary base")
    _number(a["rms_norm_eps"], "audio RMSNorm epsilon")
    info = c.describe()
    info.update(
        route="audio",
        decoder="voxtral_realtime",
        audio_layers=_integer(a, "num_hidden_layers"),
        reason="Run sonata transcribe on a local recording. Microphone input is not supported.",
    )
    return info


def speech_spec(p):
    if p.get("model_type") == "voxtral_realtime":
        return realtime_spec(p)
    a = p.get("audio_config")
    if (
        p.get("model_type") != "voxtral"
        or not isinstance(a, dict)
        or a.get("model_type") != "voxtral_encoder"
    ):
        raise ValueError("expected offline Voxtral")
    c = TextConfig(p)
    d = _integer(a, "hidden_size")
    n = _integer(a, "num_attention_heads")
    if (
        n != _integer(a, "num_key_value_heads", n)
        or d != n * _integer(a, "head_dim", d // n)
        or _integer(a, "intermediate_size") != 4 * d
        or _integer(a, "max_source_positions") % 4
        or a.get("activation_function") != "gelu"
        or a.get("scale_embedding")
        or _integer(p, "audio_token_id") >= c.vocab
        or p.get("projector_hidden_act") != "gelu"
    ):
        raise ValueError("invalid Voxtral encoder")
    _integer(a, "num_mel_bins")
    info = c.describe()
    info.update(
        route="audio",
        decoder="voxtral",
        audio_layers=_integer(a, "num_hidden_layers"),
        reason="Use sonata transcribe with a local sound file.",
    )
    return info


def classify(c):
    kind = c.get("model_type")
    if kind == "voxtral_tts":
        from .synthesis_config import describe

        try:
            return describe(c)
        except (AttributeError, TypeError, ValueError, KeyError) as e:
            return {"route": "unsupported", "decoder": kind, "reason": str(e)}
    if kind in ("voxtral", "voxtral_realtime") and c.get("audio_config"):
        try:
            return speech_spec(c)
        except (KeyError, ValueError, TypeError, AttributeError) as e:
            return {"route": "unsupported", "decoder": kind, "reason": str(e)}
    if kind == "mistral_contrastive":
        try:
            return embed_spec(c)
        except (KeyError, TypeError, ValueError) as e:
            return {"route": "unsupported", "decoder": kind, "reason": str(e)}
    if c.get("quantile_knots"):
        try:
            return forecast_spec(c)
        except (KeyError, ValueError, TypeError) as e:
            return {"route": "unsupported", "decoder": "timestral", "reason": str(e)}
    if draft_config.target(c):
        try:
            return draft_config.describe(c)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            return {"route": "unsupported", "decoder": "draft", "reason": str(exc)}
    if (
        kind in DECODERS
        or kind in ("mistral3", "mamba2")
        or candidate(c)
        or indexed_config.candidate(c)
        or hybrid_config.candidate(c)
    ):
        try:
            info = TextConfig(c).describe()
            return dict(route="text", **info)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            return {"route": "unsupported", "decoder": kind or "consolidated", "reason": str(exc)}
    moe = c.get("moe") or {}
    if not isinstance(moe, dict):
        return {"route": "unsupported", "decoder": "unknown", "reason": "invalid MoE config"}
    if moe.get("expert_latent_dim") and c.get("dsa"):
        return {
            "route": "unsupported",
            "decoder": "latent-moe",
            "reason": "Unrecognized hybrid mixer or router.",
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
        if (not (root / "config.json").is_file() and (root / "params.json").is_file())
        or (
            (root / "config.json").is_file()
            and read_config(root).get("model_type") == "mistral_large4"
        )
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
    if source.is_dir() and result["route"] in CHECKPOINT_ROUTES:
        files = local_files(source)
        result["missing_shards"] = [n for n in files if not (source / n).is_file()]
        result["tokenizer_json"] = (source / "tokenizer.json").is_file()
    return result
