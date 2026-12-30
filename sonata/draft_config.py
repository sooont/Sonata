"""The EAGLE files share token embeddings and the output matrix with a particular target."""

from .consolidated import convert

# (width, vocabulary, transformer depth, heads, KV heads, head width, KV rank).
MATCHES = {
    (4096, 131072, 2, 32, 32, 128, 256): ("mistral4", 36, "Mistral-Small-4-119B-2603"),
    (7168, 131072, 1, 128, 128, 192, 512): ("mistral4", 61, "Mistral-Large-3-675B-Instruct-2512"),
    (12288, 131072, 2, 96, 8, 128, None): ("ministral3", 88, "Mistral-Medium-3.5-128B"),
}


def target(p):
    if p.get("model_type") or p.get("vision_encoder"):
        return None
    sign = tuple(
        p.get(key)
        for key in (
            "dim",
            "vocab_size",
            "n_layers",
            "n_heads",
            "n_kv_heads",
            "head_dim",
            "kv_lora_rank",
        )
    )
    if any(v is not None and type(v) is not int for v in sign):
        return None
    return MATCHES.get(sign)


def config(p):
    from .mistral import TextConfig, _integer

    match = target(p)
    if (
        not match
        or p.get("tied_embeddings")
        or p.get("quantization", {}).get("qformat_weight") != "fp8_e4m3"
    ):
        raise ValueError("expected a supported Mistral EAGLE checkpoint")
    conf = TextConfig(convert(p, draft=True))
    conf.original = True
    conf.interleave = True
    if p.get("kv_lora_rank") and not p.get("moe"):
        conf.kv_rank = _integer(p, "kv_lora_rank")
        conf.q_rank = _integer(p, "q_lora_rank")
        conf.plain = _integer(p, "qk_nope_head_dim")
        conf.rotary = _integer(p, "qk_rope_head_dim")
        conf.value = _integer(p, "v_head_dim")
        if conf.rotary + conf.plain != conf.head or conf.rotary % 2:
            raise ValueError("invalid EAGLE latent projection")
    return conf


def describe(p):
    c = config(p)
    return {
        "route": "draft",
        "decoder": "eagle",
        "target": "mistralai/" + target(p)[2],
        "format": "consolidated",
        "layers": c.layers,
        "hidden": c.dim,
        "weights": "fp8-expand",
        "reason": "Use this draft with the matching target and --draft.",
    }
