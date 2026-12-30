"""Run a Voxtral Realtime encoder on a recording. The prompt consumes the audio clock too."""

import math
from dataclasses import asdict, dataclass

import torch
from torch.nn import functional as F

from .mistral import TextConfig, speech_spec
from .speech import Speech, read_audio
from .text import TextModel
from .text_ops import norm, rotate
from .text_plan import choose
from .text_weights import checkpoint


def delay_gain(read, dimension, delay):
    """Evaluate the fixed delay MLP once when loading a layer, independent of token count."""
    a = read("ada_rms_norm.linear1", 32, dimension)
    b = read("ada_rms_norm.linear2", dimension, 32)
    freq = torch.arange(dimension // 2, dtype=torch.float32, device=a.device)
    angle = (-math.log(10000.0) * freq / (dimension // 2)).exp().to(a.dtype) * delay
    t = torch.cat((angle.cos(), angle.sin()))
    return 1 + F.linear(F.gelu(F.linear(t, a)), b)


@dataclass(frozen=True)
class AudioClock:
    vectors: torch.Tensor

    def apply(self, x, offset):
        end = offset + len(x)
        if end > len(self.vectors):
            raise ValueError("audio exhausted before the requested token")
        x.add_(self.vectors[offset:end].to(x.device, x.dtype))


class CausalSpeech(Speech):
    def __init__(self, p, source, device, dtype):
        speech_spec(p)
        self.audio = a = p["audio_config"]
        self.dim = a["hidden_size"]
        self.heads = a["num_attention_heads"]
        self.head = a["head_dim"]
        self.eps = a["rms_norm_eps"]
        self.sliding = a["sliding_window"]
        self.hidden = a["intermediate_size"]
        self.target = p["text_config"]["hidden_size"]
        self.source, self.device, self.dtype = source, device, dtype
        self.merge = p["downsample_factor"]
        self.theta = a["rope_parameters"]["rope_theta"]

    def stem(self):
        d = self.dim
        return (
            self.get("audio_tower.embedder.conv1", d, self.audio["num_mel_bins"], 3),
            self.get("audio_tower.embedder.conv2", d, d, 3),
        )

    def layer(self, i):
        d = self.dim
        n = self.head * self.heads
        key = f"audio_tower.layers.{i}."
        return (
            self.get(key + "self_attn_layer_norm", d, bias=False)[0],
            *(
                self.get(key + "self_attn." + op + "_proj", n, d, bias=op != "k")
                for op in ("q", "k", "v")
            ),
            self.get(key + "self_attn.o_proj", d, n),
            self.get(key + "final_layer_norm", d, bias=False)[0],
            self.get(key + "mlp.gate_proj", self.hidden, d, bias=False),
            self.get(key + "mlp.up_proj", self.hidden, d, bias=False),
            self.get(key + "mlp.down_proj", d, self.hidden),
        )

    def bridge(self):
        return (
            self.get("audio_tower.norm", self.dim, bias=False)[0],
            self.get(
                "multi_modal_projector.linear_1", self.target, self.dim * self.merge, bias=False
            ),
            self.get("multi_modal_projector.linear_2", self.target, self.target, bias=False),
        )

    def segment(self, x, weights, angles, old):
        pre, q, k, v, output, post, gate, up, down = weights
        z = norm(x, pre, self.eps)

        def heads(pair):
            return F.linear(z, *pair).view(len(x), self.heads, self.head).transpose(0, 1)

        query = rotate(heads(q), angles, False)
        key = rotate(heads(k), angles, False)
        value = heads(v)
        prefix = 0
        if old is not None:
            prefix = old[0].shape[1]
            key = torch.cat((old[0], key), 1)
            value = torch.cat((old[1], value), 1)
        mask = None
        if prefix or len(x) > self.sliding:
            age = (
                prefix
                + torch.arange(len(x), device=x.device)[:, None]
                - torch.arange(key.size(1), device=x.device)
            )
            mask = (age >= 0) & (age < self.sliding)
        y = F.scaled_dot_product_attention(
            query[None], key[None], value[None], attn_mask=mask, is_causal=mask is None
        )
        x = x + F.linear(y[0].transpose(0, 1).reshape(len(x), -1), *output)
        z = norm(x, post, self.eps)
        x = x + F.linear(F.silu(F.linear(z, *gate)) * F.linear(z, *up), *down)
        keep = max(0, key.size(1) + 1 - self.sliding)
        return x, (key[:, keep:], value[:, keep:])

    @torch.inference_mode()
    def encode(self, features, chunk=512):
        if (
            chunk < 1
            or features.ndim != 3
            or features.size(0) != 1
            or features.size(1) != self.audio["num_mel_bins"]
            or not features.size(2)
            or features.size(2) % (2 * self.merge)
        ):
            raise ValueError("expected a single recording aligned to the audio clock")
        a, b = self.stem()
        x = features.to(self.device, self.dtype)
        x = F.gelu(F.conv1d(F.pad(x, (2, 0)), *a))
        x = F.gelu(F.conv1d(F.pad(x, (1, 0)), *b, stride=2))[0].T
        freq = 1.0 / (
            self.theta
            ** (torch.arange(0, self.head, 2, dtype=torch.float32, device=self.device) / self.head)
        )
        phase = torch.outer(torch.arange(len(x), device=self.device, dtype=torch.float32), freq)
        cos, sin = phase.cos().to(self.dtype), phase.sin().to(self.dtype)
        # Stage a block once, then bound attention by the lookback and a query tile.
        for i in range(self.audio["num_hidden_layers"]):
            params = self.layer(i)
            past = None
            parts = []
            for j in range(0, len(x), chunk):
                ts = slice(j, j + chunk)
                part, past = self.segment(x[ts], params, (cos[ts], sin[ts], None), past)
                parts.append(part)
            x = torch.cat(parts, 0)
            del params
        post, first, last = self.bridge()
        z = norm(x, post, self.eps).reshape(-1, self.dim * self.merge)
        return F.linear(F.gelu(F.linear(z, *first)), *last)


def realtime_prompt(root, path):
    from mistral_common.protocol.instruct.chunk import RawAudio
    from mistral_common.protocol.transcription.request import StreamingMode, TranscriptionRequest
    from mistral_common.tokens.tokenizers.audio import Audio
    from transformers.models.voxtral_realtime.feature_extraction_voxtral_realtime import (
        VoxtralRealtimeFeatureExtractor,
    )

    from .service import TextVocab, native_tokenizer

    src = native_tokenizer(root)
    if src is None:
        raise ValueError("missing local tekken.json")
    tokenizer = TextVocab(src)
    clip = Audio(audio_array=read_audio(path), sampling_rate=16000, format="wav")
    request = TranscriptionRequest(
        audio=RawAudio.from_audio(clip), streaming=StreamingMode.OFFLINE, language=None
    )
    item = tokenizer.encoder.encode_transcription(request)
    settings = tokenizer.encoder.instruct_tokenizer.audio_encoder.audio_config
    front = VoxtralRealtimeFeatureExtractor.from_pretrained(str(root), local_files_only=True)
    mel = front(
        item.audios[0].audio_array,
        sampling_rate=16000,
        padding=True,
        truncation=False,
        return_tensors="pt",
    ).input_features
    return list(item.tokens), mel, tokenizer, settings.num_delay_tokens


def output_budget(frames, per_token, prefix, requested):
    # Offline Voxtral counts the supplied prefix toward the audio token limit.
    if per_token < 1 or frames % per_token:
        raise ValueError("audio must align to the downsampling clock")
    available = frames // per_token
    limit = min(requested, available - prefix)
    if limit < 1:
        raise ValueError("audio is shorter than the transcription prefix")
    return available, limit


def finish_reason(eos, produced, prefix, available):
    """Distinguish an exhausted audio timeline from a short user-supplied cap."""
    if eos:
        return "eos"
    return "audio_end" if prefix + produced == available else "length"


@torch.inference_mode()
def recognize(a, cfg, *, include_ids=False):
    if a.language:
        raise ValueError("Voxtral Realtime uses automatic language detection")
    c = TextConfig(cfg)
    ids, mel, vocab, delay = realtime_prompt(a.checkpoint, a.audio)
    if delay != c.delay:
        raise ValueError("the tokenizer delay differs from the checkpoint")
    available, steps = output_budget(
        mel.shape[-1], cfg["audio_length_per_tok"], len(ids), a.max_new_tokens
    )
    length = len(ids) + steps - 1
    if length > c.context:
        raise ValueError("recording outside the supported decoder window")
    dtype, stages = choose(c, a.devices, a.dtype, a.layers, length, a.w4)
    devices = [s.device for s in stages]
    with checkpoint(a.checkpoint) as data:
        vectors = CausalSpeech(cfg, data, devices[0], dtype).encode(mel)
    net = TextModel.load(
        a.checkpoint,
        devices=devices,
        counts=[s.end - s.begin for s in stages],
        dtype=dtype,
        w4=a.w4,
    )
    tokens = net.generate(
        ids,
        max_new_tokens=steps,
        stop=[vocab.eos],
        chunk_size=a.chunk,
        images=[AudioClock(vectors)],
    )
    return {
        "text": vocab.raw.decode([x for x in tokens if x != vocab.eos]),
        "finished": tokens[-1] == vocab.eos,
        "finish_reason": finish_reason(tokens[-1] == vocab.eos, len(tokens), len(ids), available),
        "audio_tokens": available,
        "delay": delay,
        "output_tokens": len(tokens),
        **({"token_ids": tokens} if include_ids else {}),
        "dtype": str(dtype),
        "stages": [asdict(s) for s in stages],
    }
