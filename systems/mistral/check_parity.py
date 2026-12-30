"""Offline architecture tests. No weights or remote model code required."""

import json
import tempfile
from pathlib import Path

import torch
import transformers as hf
from safetensors.torch import save_file

from sonata.audit import audit_local
from sonata.batch import TextBatch
from sonata.consolidated import original_name
from sonata.slots import PipelineSlots, Slots, wavefront
from sonata.text import TextModel


def reference(name):
    fields = {
        "hidden_size": 48,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "head_dim": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 127,
    }
    if name == "Mistral":
        fields["sliding_window"] = 5
    if name == "Ministral3":
        fields["max_position_embeddings"] = 128
        fields["rope_parameters"] = {
            "rope_type": "yarn",
            "rope_theta": 1000000.0,
            "factor": 16.0,
            "original_max_position_embeddings": 8,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "llama_4_scaling_beta": 0.1,
        }
    if name == "Mixtral":
        fields.update(num_local_experts=4, num_experts_per_tok=2)
    if name == "Mistral4":
        fields.update(
            num_key_value_heads=4,
            moe_intermediate_size=48,
            n_routed_experts=4,
            num_experts_per_tok=2,
            kv_lora_rank=12,
            q_lora_rank=24,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=8,
            first_k_dense_replace=1,
        )
    if name == "Mamba2":
        fields = {
            "vocab_size": 127,
            "hidden_size": 32,
            "num_hidden_layers": 3,
            "head_dim": 8,
            "num_heads": 8,
            "state_size": 16,
            "n_groups": 2,
            "conv_kernel": 4,
            "expand": 2,
            "chunk_size": 8,
            "residual_in_fp32": True,
            "tie_word_embeddings": False,
        }
    config = getattr(hf, name + "Config")(**fields)
    if name != "Mamba2":
        config._attn_implementation = "eager"
    return getattr(hf, name + "ForCausalLM")(config).eval()


def original(cfg, data):
    # Mistral consolidated pairs even/odd coordinates. HF stores the two halves separately.
    model = {
        "dim": cfg["hidden_size"],
        "n_layers": cfg["num_hidden_layers"],
        "n_heads": cfg["num_attention_heads"],
        "n_kv_heads": cfg["num_key_value_heads"],
        "hidden_dim": cfg["intermediate_size"],
        "norm_eps": cfg["rms_norm_eps"],
        "head_dim": cfg["head_dim"],
        "vocab_size": cfg["vocab_size"],
        "rope_theta": cfg["rope_parameters"]["rope_theta"],
        "max_position_embeddings": cfg["max_position_embeddings"],
        "sliding_window": cfg["sliding_window"],
        "vision_encoder": {"dim": 4},
    }
    state = {}
    for key, w in data.items():
        name = original_name(key)
        if not name:
            raise ValueError(key)
        if name.endswith(("wq.weight", "wk.weight")):
            w = (
                w.reshape(-1, 2, model["head_dim"] // 2, w.shape[1])
                .transpose(1, 2)
                .reshape(w.shape)
            )
        state[name] = w.contiguous()
    return model, state


def legacy_mixtral(data):
    state = {}
    for key, weight in data.items():
        if key.endswith("mlp.experts.gate_up_proj"):
            base = key.split("mlp.experts")[0] + "block_sparse_moe.experts."
            for i, expert in enumerate(weight):
                state[base + f"{i}.w1.weight"], state[base + f"{i}.w3.weight"] = expert.chunk(2, 0)
        elif key.endswith("mlp.experts.down_proj"):
            base = key.split("mlp.experts")[0] + "block_sparse_moe.experts."
            for i, expert in enumerate(weight):
                state[base + f"{i}.w2.weight"] = expert
        else:
            state[key.replace("mlp.gate.", "block_sparse_moe.gate.")] = weight
    return state


def save_and_read(config, state, consolidated=False, expert_cache_mib=None):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = "params.json" if consolidated else "config.json"
        basename = "consolidated" if consolidated else "model"
        (root / cfg).write_text(json.dumps(config), encoding="utf8")
        keys = sorted(state)
        index = {}
        for i in range(2):
            name = f"{basename}-{i + 1}.safetensors"
            tensors = {k: state[k].clone().contiguous() for k in keys[i::2]}
            index.update(dict.fromkeys(tensors, name))
            save_file(tensors, root / name)
        (root / f"{basename}.safetensors.index.json").write_text(
            json.dumps({"weight_map": index}), encoding="utf8"
        )
        if audit_local(root)["checked"] != len(state):
            raise AssertionError("unexpected tensor outside the text graph")
        return TextModel.load(root, devices=("cpu", "cpu"), expert_cache_mib=expert_cache_mib)


def same(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)


@torch.inference_mode()
def trial(name):
    model = reference(name)
    ids = [1, 3, 10, 4, 50, 31, 38, 14, 21, 67, 76, 32, 3, 11, 4, 99, 105, 30, 20]
    expected = model(torch.tensor([ids]), use_cache=False).logits[0]
    cfg, state = model.config.to_dict(), model.state_dict()
    net = TextModel(cfg, state)
    full = net.forward(ids)
    same(full, expected)
    piped = save_and_read(cfg, state)
    cache = piped.cache(48)
    pieces = [ids[:6], ids[6:11], ids[11:-1], ids[-1:]]
    chunked = torch.cat([piped.forward(p, cache) for p in pieces])
    same(chunked, expected)
    if name == "Mistral":
        from systems.mistral.compare import dense_reference

        raw, tensors = original(cfg, state)
        same(save_and_read(raw, tensors, consolidated=True).forward(ids), expected)
        converted = dense_reference(raw, tensors, torch.float32)
        same(converted(torch.tensor([ids]), use_cache=False).logits[0], expected)
    if name == "Mistral4":
        compact = TextModel(cfg, state, devices=("cpu", "cpu"), latent_kv=True)
        compact_cache = compact.cache(len(ids))
        joined = torch.cat([compact.forward(p, compact_cache) for p in pieces])
        same(joined, expected)
        compact_slots = Slots(compact, 2, len(ids))
        same(compact_slots.prefill(1, ids[:-1], reset=True), expected[-2:-1])
        same(compact_slots.step([(1, ids[-1])]), expected[-1:])
        expected_bytes = compact.config.describe()["kv_bytes_per_token_bf16"] * len(ids) * 2
        actual_bytes = sum(
            x.numel() * x.element_size() for slot in compact_cache.slots for x in slot
        )
        if actual_bytes != expected_bytes:
            raise AssertionError("unexpected compact KV size")
    if name == "Mixtral":
        same(save_and_read(cfg, legacy_mixtral(state)).forward(ids), expected)
    if net.config.experts:
        host = TextModel(cfg, state, cpu_experts="float32")
        same(host.forward(ids), expected)
        for weights in [state, legacy_mixtral(state)] if name == "Mixtral" else [state]:
            # The source directory is already gone. The mapping must stay alive.
            streamed = save_and_read(cfg, weights, expert_cache_mib=1)
            try:
                for pool in streamed.pools:
                    pool.slots = 2
                same(streamed.forward(ids), expected)
                held = streamed.cache()
                same(torch.cat([streamed.forward(p, held) for p in pieces]), expected)
                for st in streamed.expert_stats():
                    if st["resident"] > 2 or st["misses"] <= 2:
                        raise AssertionError("expected eviction from the expert cache")
            finally:
                streamed.close()
    prompts = [ids, ids[:4], ids[:8], ids[-3:]]
    serial = [net.generate(p, max_new_tokens=4) for p in prompts]
    if piped.generate_many(prompts, max_new_tokens=4, chunk_size=4) != serial:
        raise AssertionError("queued and sequential outputs differ")
    dense = not net.config.recurrent and not net.config.experts
    if not net.config.recurrent:
        batch = TextBatch(piped, 4, 40)
        for length in (1, 4, 16, 40):
            for ps, ys in ((prompts, serial), (prompts[::-1], serial[::-1])):
                if batch.generate_many(ps, max_new_tokens=4, chunk_size=length) != ys:
                    raise AssertionError("left padding or reuse changed a continuation")
    try:
        PipelineSlots(net, 4, 48, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("pipeline should reject a single CPU stage")
    slots = Slots(net, 4, 48, prompt_buckets=[8, 16, 24] if dense else ())
    if dense:
        for ps in (prompts, prompts[::-1], [p[:5] for p in prompts]):
            logits = slots.start_all(ps)
            for j, p in enumerate(ps):
                same(logits[j], net.forward(p)[-1])
            scores = slots.step([(2, 4), (3, 6)])
            for i, j in enumerate([2, 3]):
                same(scores[i], net.forward(ps[j] + [4 + 2 * i])[-1])
    for i, p in enumerate(prompts):
        same(slots.prefill(i, p, reset=True), net.forward(p, last_only=True))
    for items in [
        [(2, 3), (1, 5)],
        [(0, 1), (2, 4), (3, 6)],
        [(0, 10)],
        [(1, 7), (3, 8)],
        [(0, 8), (1, 6), (2, 18), (3, 15)],
    ]:
        scores = slots.step(items)
        for pos, (j, k) in enumerate(items):
            prompts[j] = prompts[j] + [k]
            same(scores[pos], net.forward(prompts[j])[-1])
    return {
        "name": name,
        "positions": len(ids),
        "max_abs": float((expected - full).abs().max()),
        "chunked_max_abs": float((expected - chunked).abs().max()),
        "top1_equal": int((expected.argmax(-1) == chunked.argmax(-1)).sum()),
    }


if __name__ == "__main__":
    for groups in range(1, 10):
        for stages in range(1, 8):
            tasks = list(wavefront(groups, stages))
            assert len(tasks) == groups * stages
            for g in range(groups):
                assert [s for i, s in tasks if i == g] == list(range(stages))
            for s in range(stages):
                assert [g for g, i in tasks if i == s] == list(range(groups))
    torch.manual_seed(731)
    torch.set_num_threads(2)
    for architecture in ("Mistral", "Ministral3", "Mixtral", "Mistral4", "Mamba2"):
        print(json.dumps(trial(architecture)), flush=True)
