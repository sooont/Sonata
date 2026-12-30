"""Mistral's original consolidated format, limited to known dense and MLA text decoders."""

import re


def candidate(p):
    return (
        not p.get("model_type")
        and not p.get("dsa")
        and p.get("dim")
        and type(p.get("n_layers")) is int
        and p["n_layers"] > 3
        and (
            p.get("vision_encoder")
            or (
                isinstance(p.get("quantization"), dict)
                and p["quantization"].get("qformat_weight") == "fp8_e4m3"
            )
        )
    )


def convert(p, *, draft=False):
    if not draft and not candidate(p):
        raise ValueError("unsupported original checkpoint")
    t = {
        "model_type": "mistral",
        "hidden_size": p["dim"],
        "num_hidden_layers": p["n_layers"],
        "num_attention_heads": p["n_heads"],
        "num_key_value_heads": p["n_kv_heads"],
        "intermediate_size": p["hidden_dim"],
        "rms_norm_eps": p["norm_eps"],
        "head_dim": p["head_dim"],
        "vocab_size": p["vocab_size"],
        "rope_theta": p["rope_theta"],
        "tie_word_embeddings": p.get("tied_embeddings", False),
        "max_position_embeddings": p["max_position_embeddings"],
        "sliding_window": p.get("sliding_window"),
    }
    q = p.get("quantization_config") or {}
    fmt = p.get("quantization") or {}
    if q.get("format") == "nvfp4-pack-quantized":
        groups = q.get("config_groups") or {}
        spec = next(iter(groups.values()), {}).get("weights", {})
        if (
            q.get("quant_method") != "compressed-tensors"
            or len(groups) != 1
            or spec.get("num_bits") != 4
            or spec.get("type") != "float"
            or spec.get("group_size") != 16
            or spec.get("strategy") != "tensor_group"
            or spec.get("symmetric") is not True
        ):
            raise ValueError("unsupported NVFP4 compression")
        t["quantization_config"] = {"quant_method": "nvfp4-expand"}
    elif q:
        block = q.get("config_groups", {}).get("FP8_BLOCK", {}).get("weights", {})
        if (
            q.get("format") != "float-quantized"
            or block.get("block_structure") != [128, 128]
            or block.get("num_bits") != 8
            or block.get("type") != "float"
        ):
            raise ValueError("unsupported consolidated compression")
        t["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    elif fmt:
        if fmt.get("qformat_weight") != "fp8_e4m3":
            raise ValueError("unsupported consolidated precision")
        t["quantization_config"] = {"quant_method": "fp8"}
    moe = p.get("moe")
    if moe:
        if (
            not p.get("kv_lora_rank")
            or moe.get("route_every_n") != 1
            or moe.get("num_expert_groups") != 1
            or moe.get("num_expert_groups_per_tok") != 1
        ):
            raise ValueError("unrecognized original MoE")
        t.update(
            model_type="mistral4",
            kv_lora_rank=p["kv_lora_rank"],
            q_lora_rank=p.get("q_lora_rank"),
            qk_rope_head_dim=p["qk_rope_head_dim"],
            qk_nope_head_dim=p["qk_nope_head_dim"],
            v_head_dim=p["v_head_dim"],
            moe_intermediate_size=moe["expert_hidden_dim"],
            n_routed_experts=moe["num_experts"],
            num_experts_per_tok=moe["num_experts_per_tok"],
            n_shared_experts=moe["num_shared_experts"],
            first_k_dense_replace=moe["first_k_dense_replace"],
            routed_scaling_factor=moe["routed_scale"],
            rope_interleave=True,
        )
    elif p.get("kv_lora_rank") and not draft:
        raise ValueError("unexpected MLA in a dense checkpoint")
    if p.get("yarn"):
        yarn = p["yarn"]
        if not draft and yarn.get("apply_scale") is not False:
            raise ValueError("unsupported YaRN gain")
        t["rope_parameters"] = {
            "rope_type": "yarn",
            "factor": yarn["factor"],
            "beta_fast": yarn["beta"],
            "beta_slow": yarn["alpha"],
            "mscale": 1,
            "mscale_all_dim": 0 if yarn.get("apply_scale") else 1,
            "rope_theta": p["rope_theta"],
            "original_max_position_embeddings": yarn["original_max_position_embeddings"],
            "llama_4_scaling_beta": (p.get("llama_4_scaling") or {}).get("beta", 0),
        }
    return t


# Interleaved query/key rows stay in checkpoint order. The rotary operation uses the pairing.
_DIRECT = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.norm.weight": "norm.weight",
    "lm_head.weight": "output.weight",
}
_LAYER = {
    "input_layernorm": "attention_norm",
    "post_attention_layernorm": "ffn_norm",
    "self_attn.q_proj": "attention.wq",
    "self_attn.k_proj": "attention.wk",
    "self_attn.v_proj": "attention.wv",
    "self_attn.o_proj": "attention.wo",
    "self_attn.kv_a_proj_with_mqa": "attention.wkv_a_with_mqa",
    "self_attn.kv_a_layernorm": "attention.kv_a_norm",
    "self_attn.kv_b_proj": "attention.wkv_b",
    "self_attn.q_a_layernorm": "attention.q_a_norm",
    "self_attn.q_a_proj": "attention.wq_a",
    "self_attn.q_b_proj": "attention.wq_b",
    "mlp.gate": "gate",
}
_PROJ = {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}


def original_name(key):
    if key.startswith("archive."):
        return key.removeprefix("archive.")
    if key in _DIRECT:
        return _DIRECT[key]
    m = re.fullmatch(r"model\.(layers\.\d+\.)(.+)\.weight", key)
    if not m:
        return None
    prefix, op = m.groups()
    if op in _LAYER:
        return prefix + _LAYER[op] + ".weight"
    m = re.fullmatch(r"mlp(?:\.(shared_experts|experts\.\d+))?\.(\w+)", op)
    if m and m[2] in _PROJ:
        return prefix + (m[1] or "feed_forward") + "." + _PROJ[m[2]] + ".weight"
    return None


class Original:
    def __init__(self, data, block):
        self.source = data
        self.block = block

    def key(self, name):
        for suffix in ("_packed", "_global_scale", "_scale", "_scale_2"):
            if name.endswith(".weight" + suffix):
                raw = original_name(name.removesuffix(suffix))
                return raw + suffix if raw else None
        if name.endswith(".weight_scale_inv"):
            raw = original_name(name.removesuffix("_scale_inv"))
            if raw:
                return (
                    raw + "_scale"
                    if self.block and raw + "_scale" in self.source
                    else raw.removesuffix("weight") + "qscale_weight"
                )
        return original_name(name)

    def __contains__(self, name):
        key = self.key(name)
        return key is not None and key in self.source

    def __getitem__(self, name):
        return self.source[self.key(name)]
