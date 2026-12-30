"""Self-contained numeric checks for non-chat paths, including padding and multiple stages."""

import torch

from sonata.embed import Encoder
from sonata.forecast import ForecastModel, finite_tails, stats
from systems.mistral.compare_embed import small_config


def quantile_config():
    return {
        "quantile_knots": [0.01, *[i / 20 for i in range(1, 20)], 0.99],
        "block_schedule": ["time", "time_variate"],
        "patch_size": 32,
        "d_model": 64,
        "num_heads": 1,
        "mlp_hidden_dim": 96,
        "context_length": 128,
        "block_size": 32,
        "rope_partial_factor": 0.5,
        "norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "minimum_scale": 1e-6,
        "quantile_width_factor": 3.0,
        "time_attn_gate": "sdpa_sigmoid",
        "variate_attn_gate": "sdpa_sigmoid",
        "use_asinh": True,
        "attend_missing_patches": True,
        "split_context_horizon_attn": True,
    }


def forecast_fixture():
    cfg = quantile_config()
    d = cfg["d_model"]
    m = cfg["mlp_hidden_dim"]
    shapes = {"representation.forecast_query": (d,), "transformer.out_norm.scale": (d,)}
    for root, ins, outs, bias in (
        ("representation.patch_proj", 64, d, True),
        ("head.projection", d, 672, False),
    ):
        for name, shape in (
            ("hidden", (4 * d, ins)),
            ("output", (outs, 4 * d)),
            ("residual", (outs, ins)),
        ):
            key = f"{root}.{name}_layer."
            shapes[key + "weight"] = shape
            if bias:
                shapes[key + "bias"] = shape[:1]
    for i, block in enumerate(cfg["block_schedule"]):
        key = f"transformer.layers.{i}."
        for j, _ in enumerate(block.split("_")):
            shapes[key + f"attn_norms.{j}.scale"] = (d,)
            for op, r in (("wQKV", 3), ("wO", 1), ("_gate", 1)):
                shapes[key + f"attns.{j}.{op}.weight"] = (d * r, d)
        shapes[key + "mlp_norm.scale"] = (d,)
        shapes[key + "mlp.w12.weight"] = (2 * m, d)
        shapes[key + "mlp.w3.weight"] = (d, m)
    return cfg, {
        k: torch.ones(v) if k.endswith("scale") else torch.randn(v) * 0.015
        for k, v in shapes.items()
    }


def check_forecast():
    cfg, data = forecast_fixture()
    one = ForecastModel(cfg, data, ["cpu"])
    two = ForecastModel(cfg, data, ["cpu", "cpu"])
    signal = torch.arange(73, dtype=torch.float32)
    x = torch.stack([torch.sin(signal), torch.cos(signal), signal])
    x[0, 0:9] = torch.nan
    x[1, 21:24] = torch.nan
    for h in [1, 65, 1025]:
        y = one.forecast(x, h)
        torch.testing.assert_close(y, two.forecast(x, h))
        torch.testing.assert_close(y[:2], -two.forecast(-x, h)[:2].flip(-1))
        assert y.shape == (3, h, 21) and torch.isfinite(y).all()
        assert y[2].min() >= 0 and y.diff(dim=-1).min() >= 0
    mean, sd = stats(torch.tensor([[1.0, 0.0, 3.0]]), torch.tensor([[True, False, True]]))
    assert mean[0, -1] == 2 and abs(sd[0, -1] - 2**0.5) < 1e-12
    test = torch.tensor(
        [[-torch.inf, 1.0, 2.0, torch.inf], [-torch.inf, -torch.inf, torch.inf, torch.inf]]
    )
    assert finite_tails(test).tolist() == [[1.0, 1.0, 2.0, 2.0], [0.0, 0.0, 0.0, 0.0]]
    print("forecast checked", flush=True)


def check_embeddings():
    p = small_config()
    d = {}

    def add(name, *shape):
        d[name] = torch.randn(shape) * 0.05 if len(shape) > 1 else torch.ones(shape)

    for modality in ("text", "vision"):
        key = modality + "_model."
        dim = p[modality + "_dim"]
        m = p[modality + "_intermediate_size"]
        if modality == "text":
            add(key + "embed_tokens.weight", p["text_vocab_size"], dim)
            add(key + "norm.weight", dim)
            add(key + "text_projection.weight", p["projection_dim"], dim)
        else:
            add(key + "patch_conv.weight", dim, 3, 14, 14)
            add(key + "patch_merger.merging_layer.weight", dim, 4 * dim)
            for name in ("ln_pre", "pre_mm_projector_norm", "contrastive_pre_norm"):
                add(key + name + ".weight", dim)
            add(key + "visual_projection.weight", p["projection_dim"], dim)
        for i in range(p[modality + "_num_hidden_layers"]):
            prefix = key + f"layers.{i}."
            for pre in ("input_layernorm", "post_attention_layernorm"):
                add(prefix + pre + ".weight", dim)
            for op in "qkvo":
                add(prefix + "self_attn." + op + "_proj.weight", dim, dim)
            for op in ("up", "gate"):
                add(prefix + "mlp." + op + "_proj.weight", m, dim)
            add(prefix + "mlp.down_proj.weight", dim, m)

    def pair(base, *shape):
        add(base + ".weight", *shape)
        d[base + ".bias"] = torch.zeros(shape[0])

    dim = p["vision_dim"]
    for i in range(p["temporal_num_hidden_layers"]):
        key = f"temporal_encoder.blocks.{i}."
        for n in ("norm1", "norm2"):
            pair(key + n, dim)
        for op in ("q", "k", "v", "out"):
            pair(key + op + "_proj", dim, dim)
        pair(key + "mlp.c_fc", 4 * dim, dim)
        pair(key + "mlp.c_proj", dim, 4 * dim)
    pair("temporal_encoder.norm", dim)
    for mode, src in [
        ("text", [1, 9, 2, 7]),
        ("image", torch.randn(3, 56, 84)),
        ("frames", torch.randn(2, 3, 56, 84)),
    ]:
        model = Encoder(p, d, mode, ["cpu"], torch.float32)
        z = model.encode(src)
        torch.testing.assert_close(
            z, Encoder(p, d, mode, ["cpu", "cpu"], torch.float32).encode(src)
        )
        src_bf = {k: v.bfloat16() for k, v in d.items()}
        resident = Encoder(p, src_bf, mode, ["cpu", "cpu"], torch.float32)
        streamed = Encoder(p, src_bf, mode, ["cpu", "cpu"], torch.float32, stream_weights=True)
        assert streamed.project.dtype == torch.bfloat16 and resident.project.dtype == torch.float32
        assert (
            streamed.project.data_ptr()
            == src_bf[
                (
                    "text_model.text_projection"
                    if mode == "text"
                    else "vision_model.visual_projection"
                )
                + ".weight"
            ].data_ptr()
        )
        torch.testing.assert_close(streamed.encode(src), resident.encode(src), atol=0, rtol=0)
        assert z.shape == (32,) and abs(float(z.norm()) - 1) < 1e-5
        if mode == "text":
            torch.testing.assert_close(z, model.encode([1, 9, 2]))
            try:
                model.encode([1, 9])
            except ValueError:
                pass
            else:
                raise AssertionError("missing EOS must fail")
    print("embedding checked", flush=True)


def check_codec():
    # Exercise the entire controller and waveform decoder with small independent matrices.
    from sonata.synthesis import say

    d = 32
    mlp = 64
    p = {
        "model_type": "voxtral_tts",
        "dim": d,
        "n_layers": 2,
        "head_dim": 4,
        "hidden_dim": mlp,
        "n_heads": 8,
        "n_kv_heads": 4,
        "causal": True,
        "rope_theta": 1e6,
        "norm_eps": 1e-5,
        "vocab_size": 128,
        "tied_embeddings": True,
        "max_seq_len": 256,
        "max_position_embeddings": 256,
    }
    flow = {
        "dim": d,
        "input_dim": d,
        "n_layers": 2,
        "hidden_dim": mlp,
        "head_dim": 4,
        "n_heads": 8,
        "n_kv_heads": 4,
        "use_biases": False,
    }
    voc = {
        "semantic_codebook_size": 28,
        "acoustic_codebook_size": 21,
        "acoustic_dim": 6,
        "semantic_dim": 8,
        "sampling_rate": 800,
        "pretransform_patch_size": 8,
        "dim": d,
        "n_heads": 8,
        "head_dim": 4,
        "n_kv_heads": 8,
        "hidden_dim": mlp,
        "channels": 1,
        "patch_proj_kernel_size": 7,
        "norm_eps": 0.01,
        "qk_norm": True,
        "qk_norm_eps": 1e-6,
        "use_biases": False,
        "layer_scale": True,
        "conv_weight_norm": True,
        "causal": True,
        "half_attn_window_upon_downsampling": True,
        "attn_sliding_window_size": 16,
        "decoder_transformer_lengths_str": "2,2,2,2",
        "decoder_convs_strides_str": "1,2,2,2",
        "decoder_convs_kernels_str": "3,4,4,4",
        "voice": {"neutral_female": 0},
    }
    args = {
        "n_acoustic_codebook": 6,
        "audio_token_id": 24,
        "input_embedding_concat_type": "sum",
        "audio_encoding_args": {
            "frame_rate": 12.5,
            "sampling_rate": 800,
            "num_codebooks": 7,
            "codebook_pattern": "parallel",
        },
        "semantic_codebook_size": 28,
        "acoustic_codebook_size": 21,
        "acoustic_transformer_args": flow,
    }
    p["multimodal"] = {"audio_model_args": args, "audio_tokenizer_args": voc}
    state = {}

    def add(name, *shape):
        state[name] = torch.randn(shape) * 0.04 if len(shape) > 1 else torch.ones(shape)

    def stack(root, codec=False):
        for i in range(2):
            key = f"{root}layers.{i}."
            for n in ("attention_norm", "ffn_norm"):
                add(key + n + ".weight", d)
            for op in "qkvo":
                add(key + "attention.w" + op + ".weight", d if codec or op in "qo" else d // 2, d)
            for j in (1, 2, 3):
                add(key + f"feed_forward.w{j}.weight", *((d, mlp) if j == 2 else (mlp, d)))
            if codec:
                for op in "qk":
                    add(key + "attention." + op + "_norm.weight", d)
                for n in ("ffn", "attention"):
                    add(key + n + "_scale", d)

    stack("")
    stack("acoustic_transformer.")
    add("norm.weight", d)
    add("mm_audio_embeddings.tok_embeddings.weight", 128, d)
    add("mm_audio_embeddings.audio_codebook_embeddings.embeddings.weight", 256, d)
    for name, shape in {
        "norm": (d,),
        "llm_projection": (d, d),
        "input_projection": (d, 6),
        "time_projection": (d, d),
        "semantic_codebook_output": (128, d),
        "acoustic_codebook_output": (6, d),
    }.items():
        add("acoustic_transformer." + name + ".weight", *shape)
    # A duplicate row forces a non-EOS choice in this synthetic controller.
    semantic = state["acoustic_transformer.semantic_codebook_output.weight"]
    semantic[1].zero_()
    semantic[3] = -semantic[2]
    add("audio_tokenizer.quantizer.semantic_codebook.embedding_sum", 28, 8)
    add("audio_tokenizer.quantizer.semantic_codebook.cluster_usage", 28)
    for j in range(1, 8, 2):
        stack(f"audio_tokenizer.decoder_blocks.{j}.", True)
    for j, shape in enumerate([(d, 14, 3), (d, d, 4), (d, d, 4), (d, d, 4), (8, d, 7)]):
        part = f"decoder_blocks.{2 * j}" if j < 4 else "output_proj"
        base = f"audio_tokenizer.{part}.conv.parametrizations.weight.original"
        add(base + "0", shape[0], 1, 1)
        add(base + "1", *shape)
    voice = torch.randn(3, d)
    inp = [1, 25, 24, 24, 24, 12, 14, 25]
    results = [
        say(
            p,
            state,
            "fixture",
            ["cpu"] * n,
            torch.float32,
            voice,
            inp,
            steps=3,
            max_frames=4,
            seed=30,
        )[0]
        for n in [1, 2]
    ]
    assert results[0].shape == (256,)
    torch.testing.assert_close(*results)
    print("waveform graph checked", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(116)
    with torch.inference_mode():
        check_forecast()
        check_embeddings()
        check_codec()
