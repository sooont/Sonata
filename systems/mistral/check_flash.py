"""Small deterministic hybrid decoder checks, independent of model downloads."""

from types import SimpleNamespace

import torch

from sonata.hybrid import route, scan
from sonata.hybrid_weights import MX
from sonata.mistral import TextConfig
from sonata.slots import Slots
from sonata.text import TextModel
from sonata.text_plan import plan


def fixture():
    return {
        "dim": 32,
        "n_layers": 7,
        "n_heads": 3,
        "n_kv_heads": 1,
        "head_dim": 8,
        "hidden_dim": 48,
        "vocab_size": 64,
        "max_position_embeddings": 96,
        "norm_eps": 1e-5,
        "hybrid_layer_pattern": "M-M*EME",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "nope": "nope",
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 8,
            "v_head_dim": 4,
            "conv_kernel_size": 4,
            "num_householder": 3,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -20.0},
        },
        "dsa": {
            "n_heads": 2,
            "head_dim": 4,
            "topk": 5,
            "norm_eps": 1e-6,
            "sharing": "off,off,off,full,off,off,off",
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
                "wide_embedding": False,
            }
        },
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "routed_scale": 3.16,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "num_expert_groups": 1,
            "use_load_balancing_bias": True,
            "router_bias_space": "logit",
        },
    }


def tensors():
    r = torch.randn
    d = 32
    bank = {
        "tok_embeddings.weight": r(64, d),
        "output.weight": r(64, d) * 0.1,
        "norm.weight": torch.ones(d),
        "wide_residual_readout.read_logit": r(3),
    }

    def put(key, *shape):
        bank[prefix + key] = r(*shape) * 0.1

    def connect(name):
        for key in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            put(name + "_connection." + key, 3)
        bank[prefix + name + "_norm.weight"] = torch.ones(d)

    for i, mode in ((0, "M-"), (2, "M"), (3, "*E"), (5, "ME")):
        prefix = f"layers.{i}."
        connect("attention")
        recurrent = mode[0] == "M"
        sizes = (16, 48, 24) if recurrent else (24, 8, 8)
        for op, n in zip("qkv", sizes, strict=True):
            put("attention.w" + op + ".weight", n, d)
            if recurrent:
                put("attention." + op + "_conv1d.weight", n, 4)
        if recurrent:
            for op, n in (("wo_gate", 8), ("w_beta", 6), ("w_decay", 2)):
                put("attention." + op + ".weight", n, d)
            for op in ("A_log", "dt_bias"):
                put("attention.decay." + op, 2)
            bank[prefix + "attention.o_norm.weight"] = torch.ones(8)
        else:
            for op, n in (("wq_b", 8), ("wk", 4), ("weights_proj", 2)):
                put("attention.indexer." + op + ".weight", n, d)
            for op, n in (("q_input_norm", d), ("k_norm", 4)):
                bank[prefix + "attention.indexer." + op + ".weight"] = torch.ones(n)
                put("attention.indexer." + op + ".bias", n)
        put("attention.wo.weight", d, 8 if recurrent else 24)
        if len(mode) == 1:
            continue
        if mode[1] == "-":
            prefix = f"layers.{i + 1}."
            connect("ffn")
            put("ffn.ffn.w1.weight", 48, d)
            put("ffn.ffn.w2.weight", d, 48)
            continue
        connect("ffn")
        put("shared_experts.w1.weight", 64, d)
        put("shared_experts.w2.weight", d, 64)
        put("shortcut_moe_reader.read_logit", 3)
        bank[prefix + "shortcut_moe_pre_norm.weight"] = torch.ones(d)
        bank[prefix + "routed_expert_norm.weight"] = torch.ones(d)
        put("gate.weight", 4, d)
        put("router_biases", 4)
        for op in ("up", "down"):
            put("routed_expert_" + op + "_proj.weight", d, d)
        for j in range(4):
            for name, n, m in (("w1", 64, d), ("w2", d, 64)):
                key = prefix + f"experts.{j}.{name}.weight"
                bank[key] = torch.randint(0, 256, (n, m // 2), dtype=torch.uint8)
                bank[key + "_scale"] = torch.randint(121, 124, (n, m // 32), dtype=torch.uint8)
    return bank


def check_scan():
    # Independent scalar reference stores the transposed state, updating one value at a time.
    r = torch.randn
    q, k, v = r(7, 2, 8), r(7, 2, 3, 8), r(7, 2, 3, 4)
    beta, decay = r(7, 2, 3).sigmoid(), r(7, 2).sigmoid()
    state = r(2, 4, 8)
    ref = state.double().transpose(1, 2).clone()
    expected = []
    for t in range(7):
        rows = []
        for h in range(2):
            ref[h] *= decay[t, h]
            for j in range(3):
                a = k[t, h, j].double()
                residual = v[t, h, j].double() - a @ ref[h]
                ref[h] += beta[t, h, j] * torch.outer(a, residual)
            rows.append(q[t, h].double() @ ref[h] / 8**0.5)
        expected.append(torch.stack(rows))
    out = scan(q, k, v, beta, decay, state)
    torch.testing.assert_close(out, torch.stack(expected).float(), atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(state, ref.transpose(1, 2).float(), atol=1e-4, rtol=1e-5)


def check_tied_history():
    from sonata.indexed import rank

    c = SimpleNamespace(dim=8, index_heads=2, index_dim=4, index_k=5)
    weights = {
        "mixing": torch.zeros(2, 8),
        "iq": torch.eye(8),
        "iq_norm": torch.ones(8),
        "iq_bias": torch.zeros(8),
    }

    def select(prefix, count):
        return rank(c, weights, torch.ones(count, 8), 0, None, torch.ones(prefix + count, 4), None)

    for length in (6, 19, 31):
        answer = select(0, length)
        for t in range(length):
            n = min(t + 1, 5)
            assert answer[t].tolist() == list(range(n)) + [-1] * (5 - n)
    # Ties spanning two index blocks must obey the same rule.
    assert select(4094, 5).tolist() == [list(range(5))] * 5


def check_codec():
    packed = torch.tensor([list(range(16, 256, 17)) + [0]], dtype=torch.uint8)
    scale = torch.tensor([[128]], dtype=torch.uint8)
    levels = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
    expected = [[v for b in packed[0].tolist() for v in (levels[b % 16], levels[b // 16])]]
    torch.testing.assert_close(
        MX(packed, scale).materialize("cpu", torch.float32), torch.tensor(expected).float()
    )
    # All valid exponent/nibble pairs, including subnormals, signed zeros and overflow.
    all_codes = torch.arange(16, dtype=torch.uint8).repeat(255, 1) * 17
    exponents = torch.arange(255, dtype=torch.uint8)[:, None]
    expected = torch.ldexp(
        torch.tensor(levels, dtype=torch.float64)[None, :].expand(255, -1) * 0.5,
        exponents.int() - 127,
    )
    expected = expected.repeat_interleave(2, dim=1).float()
    for dev in ["cpu", *[f"cuda:{i}" for i in range(torch.cuda.device_count())]]:
        got = MX(all_codes, exponents).materialize(dev, torch.float32).cpu()
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        assert torch.signbit(got[:, 16]).all()
        try:
            MX(all_codes[:1], torch.full_like(exponents[:1], 255)).materialize(dev, torch.float32)
        except ValueError:
            pass
        else:
            raise AssertionError("expected reserved exponent rejection")
    logits, bias = torch.tensor([[2.0, 1.0, 0.0]]), torch.tensor([0.0, 0.3, -0.1])
    cfg = SimpleNamespace(top=1, bias_space="logit", multiplier=3.16)
    assert route(cfg, logits, bias)[0].item() == 0
    cfg.bias_space = "score"
    assert route(cfg, logits, bias)[0].item() == 1


@torch.inference_mode()
def check():
    torch.manual_seed(106)
    torch.set_num_threads(1)
    check_scan()
    check_codec()
    check_tied_history()
    c = TextConfig(fixture())
    bank = tensors()
    ids = torch.randint(0, 64, (31,)).tolist()
    model = TextModel(c, bank)
    expected = model.forward(ids)
    for length in (16, 18, 19, 20, 21, 22):
        torch.testing.assert_close(
            model.forward(ids[:length]), expected[:length], atol=1e-5, rtol=1e-5
        )
    assert torch.isfinite(expected).all()
    cache = model.cache(32)
    single = torch.cat([model.forward([i], cache) for i in ids])
    staged = TextModel(c, bank, devices=["cpu", "cpu"], counts=[2, 2], expert_cache_mib=1)
    s = Slots(staged, 2, 32)
    s.prefill(1, ids[5:12], reset=True)
    s.step([(1, 0)])
    s.prefill(1, ids[:10], reset=True)
    s.prefill(0, ids[:18], reset=True)
    actual = s.step([(1, ids[10]), (0, ids[18])])
    torch.testing.assert_close(actual, expected[[10, 18]], atol=1e-5, rtol=1e-5)
    cache = staged.cache(32)
    tiled = torch.cat([staged.forward(ids[i : i + 3], cache) for i in range(0, len(ids), 3)])
    host = TextModel(c, bank, cpu_experts="float32").forward(ids)
    for x in (single, tiled, host):
        torch.testing.assert_close(x, expected, atol=1e-5, rtol=1e-5)
    assert sum(x["hits"] for x in staged.expert_stats()) > 0
    staged.close()
    info = c.describe()
    base = plan(c, [("cpu", 1 << 30)], 2, 16)[0].bytes
    extra = plan(c, [("cpu", 1 << 30)], 2, 32, sequences=2)[0].bytes - base
    assert extra == info["state_bytes_per_slot_bf16"] + 16 * info["kv_bytes_per_token_bf16"]
    print("Flash synthetic", len(ids), "positions, max abs", float((tiled - expected).abs().max()))


if __name__ == "__main__":
    check()
