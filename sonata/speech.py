"""Offline Voxtral recognition from a local sound file."""

import argparse
import io
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .mistral import TextConfig, read_config, speech_spec
from .text import TextModel
from .text_plan import choose
from .text_weights import checkpoint
from .vision import ImageFeatures


class Speech:
    """The bidirectional audio encoder is needed only before the first decoder step."""

    def __init__(self, p, source, device, dtype):
        speech_spec(p)
        self.audio = p["audio_config"]
        self.dim = self.audio["hidden_size"]
        self.heads = self.audio["num_attention_heads"]
        self.size = self.audio["max_source_positions"]
        self.hidden = self.audio["intermediate_size"]
        self.target = p["text_config"]["hidden_size"]
        self.source = source
        self.dtype = dtype
        self.device = device

    def get(self, key, *shape, bias=True):
        def value(suffix, dims):
            tensor = self.source[key + "." + suffix]
            if tensor.shape != tuple(dims) or tensor.dtype not in (
                torch.float32,
                torch.bfloat16,
                torch.float16,
            ):
                raise ValueError("invalid audio tensor " + key)
            return tensor.to(
                device=self.device,
                dtype=torch.float32 if key.endswith("embed_positions") else self.dtype,
            )

        return value("weight", shape), value("bias", shape[:1]) if bias else None

    def stem(self):
        d = self.dim
        return (
            self.get("audio_tower.conv1", d, self.audio["num_mel_bins"], 3),
            self.get("audio_tower.conv2", d, d, 3),
            self.get("audio_tower.embed_positions", self.size, d, bias=False)[0],
        )

    def layer(self, index):
        d = self.dim
        key = f"audio_tower.layers.{index}."
        return (
            self.get(key + "self_attn_layer_norm", d),
            *(
                self.get(key + "self_attn." + op + "_proj", d, d, bias=op != "k")
                for op in ("q", "k", "v", "out")
            ),
            self.get(key + "final_layer_norm", d),
            self.get(key + "fc1", self.hidden, d),
            self.get(key + "fc2", d, self.hidden),
        )

    def bridge(self):
        return (
            self.get("audio_tower.layer_norm", self.dim),
            self.get("multi_modal_projector.linear_1", self.target, self.hidden, bias=False),
            self.get("multi_modal_projector.linear_2", self.target, self.target, bias=False),
        )

    def block(self, x, weights):
        pre, q, k, v, out, post, up, down = weights
        z = F.layer_norm(x, (self.dim,), *pre)

        def heads(param):
            return F.linear(z, *param).unflatten(-1, (self.heads, -1)).transpose(1, 2)

        # Scale Q before the attention to preserve Voxtral's reduced-precision ordering.
        query = heads(q) * ((self.dim // self.heads) ** -0.5)
        y = F.scaled_dot_product_attention(query, heads(k), heads(v), scale=1.0)
        x = x + F.linear(y.transpose(1, 2).reshape_as(x), *out)
        z = F.layer_norm(x, (self.dim,), *post)
        return x + F.linear(F.gelu(F.linear(z, *up)), *down)

    @torch.inference_mode()
    def encode(self, features):
        if (
            features.ndim != 3
            or features.shape[1:] != (self.audio["num_mel_bins"], self.size * 2)
            or not len(features)
        ):
            raise ValueError("invalid mel spectrogram shape")
        first, second, absolute = self.stem()
        results = []
        for part in features.split(2):
            x = F.gelu(F.conv1d(part.to(self.device, self.dtype), *first, padding=1))
            x = F.gelu(F.conv1d(x, *second, stride=2, padding=1))
            x = (x.transpose(1, 2) + absolute).to(self.dtype)
            for i in range(self.audio["num_hidden_layers"]):
                x = self.block(x, self.layer(i))
            post, up, down = self.bridge()
            audio = F.layer_norm(x, (self.dim,), *post).reshape(-1, self.hidden)
            results.append(F.linear(F.gelu(F.linear(audio, *up)), *down))
        return torch.cat(results, 0)


def read_audio(path):
    import numpy as np
    import soundfile as sf
    import soxr

    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("audio must contain finite samples")
    mono = samples.mean(axis=1)
    return soxr.resample(mono, rate, 16000) if rate != 16000 else mono


def prompt(root, path, language=None):
    import soundfile as sf
    from mistral_common.protocol.transcription.request import TranscriptionRequest
    from transformers import WhisperFeatureExtractor

    from .service import TextVocab, native_tokenizer

    source = native_tokenizer(root)
    if source is None:
        raise ValueError("the checkpoint needs its local tekken.json")
    tokenizer = TextVocab(source)
    buffer = io.BytesIO()
    sf.write(buffer, read_audio(path), 16000, format="WAV")
    buffer.seek(0)
    request = TranscriptionRequest.from_openai(
        {"file": buffer, "language": language, "model": "voxtral"}
    )
    encoded = tokenizer.encoder.encode_transcription(request)
    if len(encoded.audios) != 1:
        raise ValueError("expected one recording")
    extractor = WhisperFeatureExtractor.from_pretrained(str(root), local_files_only=True)
    x = extractor(
        encoded.audios[0].audio_array,
        sampling_rate=16000,
        padding=True,
        truncation=False,
        pad_to_multiple_of=480000,
        return_tensors="pt",
    ).input_features
    return list(encoded.tokens), x.reshape(128, -1, 3000).transpose(0, 1), tokenizer


def attach(root, ids, mel, device, dtype):
    p = read_config(root)
    with checkpoint(root) as data:
        z = Speech(p, data, device, dtype).encode(mel)
    where = tuple(i for i, token in enumerate(ids) if token == p["audio_token_id"])
    if len(where) != len(z):
        raise ValueError("the number of audio tokens disagrees with the encoder")
    return ImageFeatures(where, z)


def transcribe(a, *, include_ids=False):
    cfg = read_config(a.checkpoint)
    speech_spec(cfg)
    if cfg["model_type"] == "voxtral_realtime":
        from .realtime import recognize

        return recognize(a, cfg, include_ids=include_ids)
    c = TextConfig(cfg)
    ids, mel, vocab = prompt(a.checkpoint, a.audio, a.language)
    length = len(ids) + a.max_new_tokens - 1
    if length > c.context:
        raise ValueError("audio plus output budget exceeds the decoder context")
    dtype, stages = choose(c, a.devices, a.dtype, a.layers, length, a.w4)
    devices = [s.device for s in stages]
    data = attach(a.checkpoint, ids, mel, devices[0], dtype)
    net = TextModel.load(
        a.checkpoint,
        devices=devices,
        counts=[s.end - s.begin for s in stages],
        dtype=dtype,
        w4=a.w4,
    )
    tokens = net.generate(
        ids, max_new_tokens=a.max_new_tokens, stop=[vocab.eos], chunk_size=a.chunk, images=[data]
    )
    return {
        "text": vocab.raw.decode([x for x in tokens if x != vocab.eos]),
        "finished": tokens[-1] == vocab.eos,
        "finish_reason": "eos" if tokens[-1] == vocab.eos else "length",
        "audio_tokens": len(data.positions),
        "output_tokens": len(tokens),
        **({"token_ids": tokens} if include_ids else {}),
        "dtype": str(dtype),
        "stages": [asdict(s) for s in stages],
    }


def main(argv):
    p = argparse.ArgumentParser(prog="sonata transcribe", description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--audio", required=True, type=Path)
    p.add_argument("--language", help="optional two-letter language code")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--threads", type=int)
    p.add_argument("--devices", default="auto")
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    p.add_argument("--w4", type=int, choices=(32, 64, 128, 256), default=0)
    a = p.parse_args(argv)
    if min(a.max_new_tokens, a.chunk, a.threads if a.threads is not None else 1) < 1:
        p.error("all counts must be positive")
    if a.layers and a.devices == "auto":
        p.error("--layers requires explicit --devices")
    try:
        if a.threads:
            torch.set_num_threads(a.threads)
        print(json.dumps(transcribe(a), ensure_ascii=False))
    except ModuleNotFoundError as exc:
        p.error(f"Missing {exc.name}. Install sonata-inference[audio].")
    except (KeyError, TypeError, ValueError, RuntimeError, OSError, IndexError) as exc:
        p.error(str(exc))
