"""Validated geometry of the original Voxtral TTS checkpoint."""

from .consolidated import convert


def controller(p):
    from .mistral import TextConfig

    if (
        p.get("model_type") != "voxtral_tts"
        or not p.get("tied_embeddings")
        or p.get("use_biases")
        or not p.get("causal")
    ):
        raise ValueError("expected a causal tied Voxtral TTS checkpoint")
    cfg = convert(p, draft=True)
    cfg["max_position_embeddings"] = min(p["max_seq_len"], cfg["max_position_embeddings"])
    c = TextConfig(cfg)
    c.interleave = True
    c.original = True
    return c


def describe(p):
    from .mistral import _integer, _number

    c = controller(p)
    mm = p["multimodal"]
    a = mm["audio_model_args"]
    v = mm["audio_tokenizer_args"]
    codes = a["audio_encoding_args"]
    flow = a["acoustic_transformer_args"]
    if (
        a["input_embedding_concat_type"] != "sum"
        or codes["codebook_pattern"] != "parallel"
        or c.dim != flow["input_dim"]
        or flow["dim"] != c.dim
        or flow["use_biases"]
        or c.dim % 2
        or v["channels"] != 1
        or not v["qk_norm"]
        or v["use_biases"]
        or not v["layer_scale"]
        or not v["causal"]
        or not v["conv_weight_norm"]
        or not v["half_attn_window_upon_downsampling"]
        or v["decoder_transformer_lengths_str"] != "2,2,2,2"
        or v["decoder_convs_kernels_str"] != "3,4,4,4"
        or v["decoder_convs_strides_str"] != "1,2,2,2"
        or v["n_heads"] != v["n_kv_heads"]
        or v["n_heads"] != 8
        or v["head_dim"] * v["n_heads"] != v["dim"]
        or v["attn_sliding_window_size"] != 16
        or a["audio_token_id"] >= c.vocab
        or a["acoustic_codebook_size"] != v["acoustic_codebook_size"]
        or a["semantic_codebook_size"] != v["semantic_codebook_size"]
        or a["n_acoustic_codebook"] != v["acoustic_dim"]
        or codes["num_codebooks"] != 1 + v["acoustic_dim"]
        or v["sampling_rate"] != codes["sampling_rate"]
        or v["sampling_rate"] != codes["frame_rate"] * v["pretransform_patch_size"] * 8
        or "neutral_female" not in v["voice"]
        or flow["n_heads"] % _integer(flow, "n_kv_heads")
    ):
        raise ValueError("unsupported voice or audio codec geometry")
    for name in ("qk_norm_eps", "norm_eps"):
        _number(v[name], name)
    for k in ("dim", "hidden_dim", "head_dim", "n_heads", "n_layers"):
        _integer(flow, k)
    for k in (
        "dim",
        "hidden_dim",
        "head_dim",
        "acoustic_dim",
        "semantic_dim",
        "patch_proj_kernel_size",
        "semantic_codebook_size",
        "pretransform_patch_size",
    ):
        _integer(v, k)
    if _integer(v, "acoustic_codebook_size") < 2:
        raise ValueError("invalid number of acoustic levels")
    return {
        "route": "tts",
        "decoder": "voxtral_tts",
        "format": "consolidated",
        "layers": c.layers,
        "hidden": c.dim,
        "weights": "float",
        "sample_rate": v["sampling_rate"],
        "reason": "Run sonata speak with the publisher's neutral_female preset. The weights are CC BY-NC 4.0.",
    }


class VoiceArchive:
    """Expose the text embedding under the naming scheme used by consolidated models."""

    def __init__(self, data):
        self.source = data

    @staticmethod
    def key(name):
        return "mm_audio_embeddings." + name if name == "tok_embeddings.weight" else name

    def __contains__(self, key):
        return self.key(key) in self.source

    def __getitem__(self, key):
        return self.source[self.key(key)]
