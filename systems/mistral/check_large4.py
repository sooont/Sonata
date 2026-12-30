"""Independent tiny Large 4 text comparison. Requires Transformers 5.27.1, no checkpoint."""

import json

import torch
from transformers import MistralLarge4TextConfig
from transformers.models.mistral_large4.modeling_mistral_large4 import MistralLarge4TextModel

from sonata.indexed_config import cache_width
from sonata.text import TextModel
from sonata.text_plan import plan


def archive(model, head):
    """Write SDK-style test tensors in the published consolidated naming scheme."""
    output = {"output.weight": head}
    translate = {
        "embed_tokens": "tok_embeddings",
        "input_layernorm": "attention_norm",
        "post_attention_layernorm": "ffn_norm",
        "rotary_emb.alpha": "lerope.alpha",
        "self_attn": "attention",
        "kv_a_proj_with_mqa": "wkv_a_with_mqa",
        "kv_a_layernorm": "kv_a_norm",
        "kv_b_proj": "wkv_b",
        "q_proj": "wq",
        "o_proj": "wo",
        "softmax_scaling.scale": "ssmax_scaling.s",
        "softmax_scaling.bias": "ssmax_scaling.b",
        "mlp.shared_experts": "shared_experts",
        "mlp.gate.weight": "gate.weight",
        "mlp.": "feed_forward.",
        "gate_proj": "w1",
        "up_proj": "w3",
        "down_proj": "w2",
    }
    for key, value in model.state_dict().items():
        if ".mlp.experts." in key:
            prefix, role = key.split(".mlp.experts.")
            for i, part in enumerate(value):
                name = f"{prefix}.experts.{i}."
                if role == "gate_up_proj":
                    output[name + "w1.weight"], output[name + "w3.weight"] = part.chunk(2, 0)
                else:
                    output[name + "w2.weight"] = part
            continue
        for old, new in translate.items():
            key = key.replace(old, new)
        output[key] = value
    return output


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.manual_seed(320)
    cfg = MistralLarge4TextConfig(
        hidden_size=48,
        intermediate_size=128,
        num_hidden_layers=5,
        vocab_size=127,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=4,
        kv_lora_rank=12,
        qk_rope_head_dim=4,
        qk_nope_head_dim=4,
        v_head_dim=8,
        moe_intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        mlp_layer_types=["dense"] + ["sparse"] * 4,
        index_n_heads=8,
        index_head_dim=8,
        index_topk=5,
        no_rope_layers=[1, 0, 1, 0, 1],
        indexer_types=["full", "full", "shared", "full", "shared"],
        kv_source_layers=[0, 1, 2, 1, 4],
        rope_parameters={
            "rope_type": "yarn",
            "factor": 4.0,
            "rope_theta": 10000.0,
            "original_max_position_embeddings": 16,
            "attention_factor": 1.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        },
        max_position_embeddings=64,
    )
    cfg._attn_implementation = "eager"
    model = MistralLarge4TextModel(cfg).eval()
    for name, parameter in model.named_parameters():
        if name.endswith("softmax_scaling.scale"):
            parameter.uniform_(0.02, 0.12)
        if name.endswith("softmax_scaling.bias"):
            parameter.uniform_(0.8, 1.2)
        if name.endswith("alpha"):
            parameter.uniform_(-0.25, 0.25)
    ids = torch.randint(0, cfg.vocab_size, (1, 29))
    head = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.17
    cap = cfg.final_logit_softcapping
    target = model(ids, use_cache=False).last_hidden_state[0] @ head.T
    reference = (target / cap).tanh() * cap
    data = archive(model, head)
    config = {"model_type": "mistral_large4", "text_config": cfg.to_dict()}
    report = {}
    for label, devices, chunks in [
        ("whole", ["cpu"], [29]),
        ("incremental", ["cpu"], [1] * 29),
        ("split", ["cpu", "cpu"], [2, 3, 1, 12, 11]),
    ]:
        net = TextModel(config, data, devices=devices)
        cache = net.cache(29)
        frames = []
        start = 0
        for n in chunks:
            frames.append(net.forward(ids[0, start : start + n].tolist(), cache))
            start += n
        logits = torch.cat(frames)
        c = net.config
        expected = 29 * sum(cache_width(c, i) for i in range(c.layers))
        if sum(x.numel() for slot in cache.slots for x in slot) != expected:
            raise ValueError("unexpected persistent KV allocation")
        size = plan(c, [("cpu", 2**40)], 4, 29)[0].bytes
        components = sum(t.numel() for k, t in data.items() if k != "lerope.alpha")
        if size != (expected + components) * 4:
            raise ValueError(f"unexpected estimate {size} vs {(expected + components) * 4}")
        report[label] = {
            "max_abs": (logits - reference).abs().max().item(),
            "positions": len(logits),
            "agreement": int((logits.argmax(-1) == reference.argmax(-1)).sum()),
        }
        print(label, report[label], flush=True)
        torch.testing.assert_close(logits, reference, atol=4e-5, rtol=2e-5)
    print(json.dumps(report))


if __name__ == "__main__":
    run()
