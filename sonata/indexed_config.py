"""Mistral Large 4 metadata. Both published variants store consolidated, interleaved rows."""


def candidate(config):
    return config.get("model_type") == "mistral_large4" or bool(
        config.get("dsa")
        and config.get("kv_lora_rank")
        and config.get("lerope")
        and config.get("ssmax_scaling")
        and config.get("kv_sharing")
    )


def normalize(data):
    """Keep the attention geometry separate from the schedule of shared layers."""
    if data.get("model_type") == "mistral_large4":
        t = data["text_config"].copy()
        if (
            t.get("model_type") != "mistral_large4_text"
            or t.get("layer_types") != ["indexed_attention"] * t["num_hidden_layers"]
        ):
            raise ValueError("unsupported Large 4 attention schedule")
        first = t["first_k_dense_replace"]
        if t.get("mlp_layer_types") != ["dense"] * first + ["sparse"] * (
            t["num_hidden_layers"] - first
        ):
            raise ValueError("unsupported Large 4 expert schedule")
        q = data.get("quantization_config")
        if q and (q.get("quant_method") != "fp8" or q.get("weight_block_size") != [128, 128]):
            raise ValueError("unknown Large 4 quantization")
        if q:
            t["quantization_config"] = q
    else:
        from .consolidated import convert

        p = data.copy()
        q = p.pop("quantization_config")
        dsa = p.pop("dsa")
        if (
            q.get("quant_method") != "modelopt"
            or q.get("quant_algo") != "MIXED_PRECISION"
            or q.get("group_size") != 16
            or not dsa.get("match_nope")
            or not dsa.get("ssmax_scaling")
            or dsa.get("rope_head_dim") != p["qk_rope_head_dim"]
            or dsa.get("norm_eps") != 1e-6
        ):
            raise ValueError("unsupported ModelOpt layout")
        choices = q.get("quantized_layers", {})
        if not choices or any(
            v.get("quant_algo") not in ("FP8_PB_WO", "NVFP4") for v in choices.values()
        ):
            raise ValueError("unknown ModelOpt projection")
        t = convert(p)
        pattern = p["nope"].split(",")
        if any(v not in ("rope", "nope") for v in pattern):
            raise ValueError("invalid position encoding pattern")
        t.update(
            no_rope_layers=[int(pattern[i % len(pattern)] == "rope") for i in range(p["n_layers"])],
            indexer_types=dsa["sharing"].split(","),
            kv_source_layers=[int(s) for s in p["kv_sharing"]["source_layers_str"].split(",")],
            index_topk=dsa["topk"],
            index_n_heads=dsa["n_heads"],
            index_head_dim=dsa["head_dim"],
            final_logit_softcapping=p["softmax_tanh_gating"],
            quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]},
            modelopt=True,
        )
    t.pop("layer_types", None)
    t["model_type"] = "mistral4"
    return t


def configure(c, t):
    from .mistral import _integer, _number

    c.family = "mistral_large4_text"
    c.use_rope = tuple(t["no_rope_layers"])
    c.sources = tuple(t["kv_source_layers"])
    c.indexers = tuple(t["indexer_types"])
    c.index_heads = _integer(t, "index_n_heads")
    c.index_dim = _integer(t, "index_head_dim")
    c.index_k = _integer(t, "index_topk")
    c.cap = _number(t.get("final_logit_softcapping"), "final_logit_softcapping")
    c.modelopt = t.get("modelopt", False)
    if c.modelopt:
        c.nvfp4 = True
    if (
        any(len(x) != c.layers for x in (c.sources, c.indexers, c.use_rope))
        or c.indexers[0] != "full"
        or c.index_dim < c.rotary
        or c.window
        or c.q_rank
        or c.rope_args.get("mscale_all_dim", 0) not in (0, 1)
        or not c.interleave
        or not c.kv_rank
    ):
        raise ValueError("incompatible Large 4 schedule")
    for i, src in enumerate(c.sources):
        if (
            type(src) is not int
            or not 0 <= src <= i
            or c.sources[src] != src
            or c.use_rope[src] != c.use_rope[i]
            or c.use_rope[i] not in (0, 1)
            or c.indexers[i] not in ("full", "shared")
        ):
            raise ValueError("invalid Large 4 sharing schedule")


def cache_width(c, i):
    latent = (c.kv_rank + c.rotary * c.use_rope[i]) if c.sources[i] == i else 0
    return latent + (c.index_dim if c.indexers[i] == "full" else 0)


def layer_parameters(c, i):
    """Expand neither K nor V in the persistent cache."""
    r = c.rotary * c.use_rope[i]
    kv_out = c.heads * (c.head - r + c.value)
    parameters = c.dim * c.heads * (c.head + c.value) + c.kv_rank * kv_out + 2 * c.heads
    if c.sources[i] == i:
        parameters += c.dim * (c.kv_rank + r) + c.kv_rank
    if c.indexers[i] == "full":
        h, k = c.index_heads, c.index_dim
        parameters += c.dim * (h * k + k + h) + 2 * (c.dim + k + h)
    return parameters
