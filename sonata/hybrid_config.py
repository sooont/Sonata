"""Metadata and memory accounting for Mistral 5's hybrid text graph."""

import re


def candidate(p):
    moe = p.get("moe")
    return bool(
        isinstance(moe, dict)
        and moe.get("expert_latent_dim")
        and p.get("gdp")
        and p.get("dsa")
        and moe.get("router_bias_space") in ("logit", "score")
    )


def configure(c, p):
    from .mistral import _integer, _number

    c.original = True
    c.wrapped = c.fp8 = c.block_fp8 = c.nvfp4 = False
    c.training_scales = p["moe"]["router_bias_space"] == "score"
    c.family = "mistral5-nano" if c.training_scales else "mistral5-flash"
    q = p.get("quantization")
    if c.training_scales:
        if (
            not isinstance(q, dict)
            or q.get("qformat_weight") != "fp8_e4m3"
            or q.get("block_size_in") != 32
            or q.get("block_size_out") != 1
        ):
            raise ValueError("unsupported Mistral 5 auxiliary scales")
    elif q:
        raise ValueError("unsupported Mistral 5 trunk compression")
    c.kv_rank = c.q_rank = 0
    c.recurrent = False
    c.rope = "none"
    c.dim = _integer(p, "dim")
    c.vocab = _integer(p, "vocab_size")
    c.heads = _integer(p, "n_heads")
    c.head = c.value = _integer(p, "head_dim")
    c.kv = _integer(p, "n_kv_heads")
    c.width = _integer(p, "hidden_dim")
    c.context = _integer(p, "max_position_embeddings")
    c.tied = p.get("tied_embeddings", False)
    c.eps = _number(p.get("norm_eps"), "norm_eps")
    c.clamp = _number(p.get("squared_relu_tanh_clamp_scale"), "clamp")
    text = p["hybrid_layer_pattern"]
    c.blocks = tuple((m.start(), m[0]) for m in re.finditer(r"[M*][-E]?", text))
    c.layers = len(c.blocks)
    c.sublayers = _integer(p, "n_layers")
    if len(text) != c.sublayers or "".join(k for _, k in c.blocks) != text:
        raise ValueError("invalid hybrid layer pattern")
    g, moe, dsa = p["gdp"], p["moe"], p["dsa"]
    c.g_heads = _integer(g, "n_qk_heads")
    c.g_dim = _integer(g, "qk_head_dim")
    c.g_value = _integer(g, "v_head_dim")
    c.updates = _integer(g, "num_householder")
    c.kernel = _integer(g, "conv_kernel_size")
    c.decay_floor = g["decay"]["lower_bound"]
    c.streams = _integer(p["residual"]["wide_residual"], "num_residuals")
    c.max_forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
    c.index_dim = _integer(dsa, "head_dim")
    c.index_heads = _integer(dsa, "n_heads")
    c.index_k = _integer(dsa, "topk")
    c.experts = _integer(moe, "num_experts")
    c.top = _integer(moe, "num_experts_per_tok")
    c.expert_width = _integer(moe, "expert_hidden_dim")
    c.latent = _integer(moe, "expert_latent_dim")
    c.multiplier = _number(moe.get("routed_scale"), "routed_scale")
    c.bias_space = moe["router_bias_space"]
    c.shared = _integer(moe, "num_shared_experts")
    c.dense = 0
    c.windows = (None,) * c.layers
    c.window = None
    if (
        c.kv != 1
        or c.tied
        or p["nope"] != "nope"
        or p["ffn_type"] != "squared_relu"
        or p.get("kv_sharing")
        or g["output_gate"] != "mamba2"
        or g["n_v_heads"] != c.g_heads
        or g["decay"]["activation"] != "softplus"
        or c.kernel < 2
        or c.decay_floor not in (-20.0, None)
        or dsa.get("rope_head_dim")
        or dsa.get("ssmax_scaling")
        or dsa["norm_eps"] != 1e-6
        or dsa["sharing"].split(",") != ["full" if t == "*" else "off" for t in text]
        or c.shared != 1
        or c.top > c.experts
        or c.expert_width % 32
        or c.latent % 32
        or moe["experts_fake_quant"] != "mxfp4"
        or moe["renorm_strategy"] != "NORMALIZED_SIGMOID"
        or moe["num_expert_groups"] != 1
        or not moe.get("shortcut_moe_pos1")
        or not moe.get("expert_latent_rms_norm")
        or not moe.get("use_load_balancing_bias")
        or c.bias_space not in ("logit", "score")
        or not 0 < c.max_forget <= 1
        or p["residual"]["wide_residual"]["wide_embedding"]
    ):
        raise ValueError("unsupported Mistral 5 hybrid variant")


def routed(c, i):
    return c.blocks[i][1].endswith("E")


def state_bytes(c, itemsize):
    conv = c.g_heads * (c.g_dim + c.updates * (c.g_dim + c.g_value))
    return 4 * c.g_heads * c.g_dim * c.g_value + itemsize * (c.kernel - 1) * conv


def describe(c):
    m = sum(tag.startswith("M") for _, tag in c.blocks)
    return {
        "decoder": c.family,
        "format": "consolidated",
        "layers": c.layers,
        "sublayers": c.sublayers,
        "hidden": c.dim,
        "heads": c.heads,
        "experts": c.experts,
        "top_k": c.top,
        "weights": "mxfp4-expand",
        "kv_bytes_per_token_bf16": 2 * (c.layers - m) * (2 * c.head + c.index_dim),
        "state_bytes_per_slot_bf16": m * state_bytes(c, 2),
    }


def layer_size(c, i, itemsize, tokens, sequences):
    """Count the resident graph, including all expanded experts before subtracting staged ones."""
    d, h, k, v, j = c.dim, c.g_heads, c.g_dim, c.g_value, c.updates
    tag = c.blocks[i][1]
    fp32 = 3 * c.streams + d
    if tag[0] == "M":
        channels = h * (k + j * (k + v))
        mats = (channels + 2 * h * v) * d + channels * c.kernel
        fp32 += h * (j + 1) * d + 2 * h + h * v
        state = sequences * state_bytes(c, itemsize)
    else:
        a = c.index_dim
        mats = (2 * c.heads + 2) * c.head * d + (c.index_heads * a + a) * d
        fp32 += 2 * a + 2 * d + c.index_heads * d
        state = tokens * itemsize * (2 * c.head + a)
    if len(tag) == 2:
        fp32 += 3 * c.streams + d
        mats += 2 * d * (c.width if tag.endswith("-") else c.expert_width)
    if routed(c, i):
        fp32 += c.streams + d + c.latent + c.experts * (1 + d)
        mats += 2 * d * c.latent + 2 * c.experts * c.latent * c.expert_width
    return itemsize * mats + 4 * fp32 + state
