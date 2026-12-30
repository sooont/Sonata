"""Voxtral TTS with a verified stock voice. Noncommercial checkpoint, downloaded separately."""

import argparse
import hashlib
import io
import json
import math
import wave
from pathlib import Path

import torch
from torch.nn import functional as F

from .mistral import read_config
from .synthesis_config import VoiceArchive, controller, describe
from .text import TextModel
from .text_ops import norm
from .text_weights import checkpoint
from .vision import ImageFeatures

VOICE = "neutral_female"
VOICE_SHA = "2a03f4008614da7b1505a360a6b0d58d94dd72b0b0f49bf216e39de5eb733c61"


def read_voice(root):
    path = root / "voice_embedding" / (VOICE + ".pt")
    if path.stat().st_size != 1340997:
        raise ValueError("unexpected preset length")
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != VOICE_SHA:
        raise ValueError("unrecognized stock voice")
    x = torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)
    if not isinstance(x, torch.Tensor) or x.shape != (218, 3072) or not x.isfinite().all():
        raise ValueError("invalid voice preset")
    return x


class Stack:
    """Small full-attention flow stack or causal waveform stack with ALiBi."""

    def __init__(self, read, p, root, count, codec=False):
        self.head = p["head_dim"]
        self.heads = p["n_heads"]
        self.eps = p.get("norm_eps", 1e-5)
        self.qk_eps = p.get("qk_norm_eps")
        d = p["dim"]
        h = p["hidden_dim"]
        m = self.heads * self.head
        kv = self.head * p["n_kv_heads"]
        self.ratio = self.heads // p["n_kv_heads"]
        self.layers = []
        for i in range(count):
            key = f"{root}.layers.{i}."
            self.layers.append(
                (
                    read(key + "attention_norm.weight", d),
                    read(key + "attention.wq.weight", m, d),
                    read(key + "attention.wk.weight", kv, d),
                    read(key + "attention.wv.weight", kv, d),
                    read(key + "attention.wo.weight", d, m),
                    read(key + "ffn_norm.weight", d),
                    read(key + "feed_forward.w1.weight", h, d),
                    read(key + "feed_forward.w2.weight", d, h),
                    read(key + "feed_forward.w3.weight", h, d),
                    (
                        (
                            read(key + "attention.q_norm.weight", m),
                            read(key + "attention.k_norm.weight", kv),
                            read(key + "attention_scale", d),
                            read(key + "ffn_scale", d),
                        )
                        if codec
                        else None
                    ),
                )
            )

    def __call__(self, x, window=None):
        # The waveform decoder only attends to a short, causal neighborhood.
        # Tile the query axis so the bias matrix does not grow quadratically.
        for pre, q, k, v, o, post, w1, w2, w3, extra in self.layers:
            y = norm(x, pre, self.eps)
            query, key, value = (F.linear(y, w) for w in (q, k, v))
            if extra:
                query = norm(query, extra[0], self.qk_eps)
                key = norm(key, extra[1], self.qk_eps)
            query, key, value = (
                t.unflatten(-1, (-1, self.head)).transpose(1, 2) for t in (query, key, value)
            )
            if self.ratio != 1:
                key, value = (t.repeat_interleave(self.ratio, 1) for t in (key, value))
            if window is None:
                attended = F.scaled_dot_product_attention(query, key, value)
            else:
                pos = torch.arange(x.shape[1], device=x.device)
                slope = torch.exp2(
                    torch.arange(self.heads, device=x.device).float() * (-8 / self.heads)
                ).to(x.dtype)
                outputs = []
                for start in range(0, len(pos), 256):
                    span = slice(max(0, start - window), start + 256)
                    offset = pos[span][None, :] - pos[start : start + 256, None]
                    bias = (slope[:, None, None] * offset.to(x.dtype)).masked_fill(
                        (offset > 0) | (offset < -window), -torch.inf
                    )
                    outputs.append(
                        F.scaled_dot_product_attention(
                            query[:, :, start : start + 256],
                            key[:, :, span],
                            value[:, :, span],
                            attn_mask=bias,
                        )
                    )
                attended = torch.cat(outputs, 2)
            att = F.linear(attended.transpose(1, 2).flatten(2), o)
            x = x + (att * extra[2] if extra else att)
            z = norm(x, post, self.eps)
            mlp = F.linear(F.silu(F.linear(z, w1)) * F.linear(z, w3), w2)
            x = x + (mlp * extra[3] if extra else mlp)
        return x


def reader(data, device, dtype):
    def read(name, *shape):
        t = data[name]
        if t.shape != tuple(shape) or t.dtype not in (torch.bfloat16, torch.float32, torch.float16):
            raise ValueError("invalid speech weight " + name)
        return t.to(device=device, dtype=dtype)

    return read


class Flow:
    def __init__(self, p, data, device, dtype, steps):
        cfg = p["multimodal"]["audio_model_args"]
        a = cfg["acoustic_transformer_args"]
        d = a["dim"]
        c = self.channels = cfg["n_acoustic_codebook"]
        self.levels = cfg["acoustic_codebook_size"]
        self.vocab = cfg["semantic_codebook_size"]
        self.eps = a.get("norm_eps", 1e-5)
        read = reader(data, device, dtype)
        root = "acoustic_transformer"
        self.net = Stack(read, a, root, a["n_layers"])
        self.final = read(root + ".norm.weight", d)
        self.semantic = read(
            root + ".semantic_codebook_output.weight", math.ceil((self.vocab + 2) / 128) * 128, d
        )
        self.output = read(root + ".acoustic_codebook_output.weight", c, d)
        self.state = read(root + ".llm_projection.weight", d, d)
        self.input = read(root + ".input_projection.weight", d, c)
        self.time = read(root + ".time_projection.weight", d, d)
        # For one utterance the integration mesh and all of its projections are fixed.
        freq = (
            -math.log(10000) * torch.arange(d // 2, dtype=torch.float32, device=device) / (d // 2)
        ).exp()
        times = torch.linspace(0, 1, steps + 1, dtype=torch.float32, device=device).to(dtype)
        phase = times[:-1, None].float() * freq
        self.delta = times.diff()
        self.clock = F.linear(torch.cat((phase.cos(), phase.sin()), 1).to(dtype), self.time)
        self.index = torch.arange(c + 1, device=device, dtype=torch.long)
        self.index = torch.where(
            self.index > 0, self.vocab + 2 + (self.index - 1) * (self.levels + 2), 0
        )
        size = math.ceil((self.vocab + 2 + c * (self.levels + 2)) / 128) * 128
        self.feedback = read(
            "mm_audio_embeddings.audio_codebook_embeddings.embeddings.weight", size, d
        )

    def codes(self, state, noise, alpha):
        state = F.linear(state, self.state)
        cond = torch.cat([state, torch.zeros_like(state)])
        x = noise
        for i in range(len(self.delta)):
            x0 = F.linear(x, self.input)
            z = torch.stack((x0.expand(2, -1), self.clock[i].expand(2, -1), cond), 1)
            h = norm(self.net(z)[:, 0], self.final, self.eps)
            velocity = F.linear(h, self.output)
            x = x + self.delta[i] * (alpha * velocity[0] + (1 - alpha) * velocity[1])
        return ((x.clamp(-1, 1) + 1) * ((self.levels - 1) / 2)).round().long() + 2

    def embed(self, codes):
        return F.embedding(codes + self.index, self.feedback).sum(1)


class Waveform:
    def __init__(self, p, data, device, dtype):
        cfg = p["multimodal"]["audio_tokenizer_args"]
        d = cfg["dim"]
        self.rate = cfg["sampling_rate"]
        read = reader(data, device, dtype)

        def conv(base, n, m, k):
            key = "audio_tokenizer." + base + ".conv.parametrizations.weight.original"
            scale = read(key + "0", n, 1, 1)
            direction = read(key + "1", n, m, k)
            return (
                F.normalize(direction.float().flatten(1), dim=1).reshape_as(direction) * scale
            ).to(dtype)

        root = "audio_tokenizer.quantizer.semantic_codebook."
        n = cfg["semantic_codebook_size"]
        semantic = read(root + "embedding_sum", n, cfg["semantic_dim"])
        usage = read(root + "cluster_usage", n)
        self.dictionary = semantic / usage[:, None].clamp_min(1e-5)
        self.levels = cfg["acoustic_codebook_size"]
        self.layers = []
        for i in range(4):
            name = f"decoder_blocks.{2 * i}"
            conv_weight = (
                conv(name, d, d, 4)
                if i
                else conv(name, d, cfg["semantic_dim"] + cfg["acoustic_dim"], 3)
            )
            stack = Stack(read, cfg, f"audio_tokenizer.decoder_blocks.{2 * i + 1}", 2, True)
            self.layers.append((conv_weight, stack))
        self.final = conv(
            "output_proj", cfg["pretransform_patch_size"], d, cfg["patch_proj_kernel_size"]
        )

    def __call__(self, codes):
        codes = codes - 2
        meaning = F.embedding(codes[:, :1], self.dictionary).squeeze(1)
        timbre = (2 * codes[:, 1:] / (self.levels - 1) - 1).to(meaning.dtype)
        x = torch.cat((meaning, timbre), -1)[None]
        for i, (weight, stack) in enumerate(self.layers):
            x = x.transpose(1, 2)
            if i:
                x = F.conv_transpose1d(x, weight, stride=2)[..., :-2]
            else:
                x = F.conv1d(F.pad(x, (2, 0), mode="replicate"), weight)
            x = stack(x.transpose(1, 2), window=2 << i)
        x = x.transpose(1, 2)
        n = self.final.size(2) - 1
        extra = max(0, n + 1 - x.shape[-1])
        extended = F.pad(F.pad(x, (0, extra)), (n, 0), mode="reflect")
        return (
            F.conv1d(extended[..., : x.shape[-1] + n], self.final).transpose(1, 2).float().flatten()
        )


@torch.inference_mode()
def say(p, data, text, devices, dtype, voice, ids, steps=10, alpha=1.2, seed=0, max_frames=256):
    describe(p)
    c = controller(p)
    token = p["multimodal"]["audio_model_args"]["audio_token_id"]
    slots = tuple(i for i, x in enumerate(ids) if x == token)
    if len(slots) != len(voice) or not len(voice) or voice.size(-1) != c.dim:
        raise ValueError("the preset does not match the prompt")
    if not text.strip() or len(ids) + max_frames > c.context or min(steps, max_frames) < 1:
        raise ValueError("invalid synthesis request or prompt too long")
    net = TextModel(c, VoiceArchive(data), devices=devices, dtype=dtype)
    flow = Flow(p, data, devices[-1], dtype, steps)
    # The feedback sequence uses audio codes. Never project onto the 131K text vocabulary.
    net.head = flow.semantic[1 : flow.vocab + 2]
    cache = net.cache(len(ids) + max_frames)
    cache.capture_hidden = True
    cache.image = ImageFeatures(slots, voice)
    torch_rng = torch.Generator(device=devices[-1]).manual_seed(seed)
    packed = []
    finished = False
    for _ in range(max_frames):
        distribution = net.forward(ids, cache, last_only=True)[-1]
        semantic = distribution.argmax() + 1
        if int(semantic) == 1:
            finished = True
            break
        noise = torch.randn(
            (1, flow.channels), device=devices[-1], dtype=dtype, generator=torch_rng
        )
        codes = flow.codes(cache.hidden[-1:], noise, alpha)
        frame = torch.cat([semantic.view(1, 1), codes], 1)
        packed.append(frame)
        cache.image = ImageFeatures((cache.length,), flow.embed(frame))
        ids = [token]
    if not packed:
        raise ValueError("no audio frames generated")
    del flow, net, cache
    pcm = Waveform(p, data, devices[-1], dtype)(torch.cat(packed)).cpu()
    if not torch.isfinite(pcm).all() or not pcm.abs().max() > 0:
        raise ValueError("invalid waveform")
    return pcm, finished


def synthesize(args):
    from mistral_common.protocol.speech.request import SpeechRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    root = args.checkpoint
    p = read_config(root)
    desc = describe(p)
    voice = read_voice(root)
    tok = MistralTokenizer.from_file(str(root / "tekken.json"))
    req = SpeechRequest(input=args.text, voice=VOICE)
    ids = list(tok.instruct_tokenizer.encode_speech_request(req).tokens)
    with checkpoint(root) as data:
        pcm, ended = say(
            p,
            data,
            args.text,
            args.devices.split(","),
            getattr(torch, args.dtype),
            voice,
            ids,
            args.steps,
            args.guidance,
            args.seed,
            args.max_frames,
        )
    with args.output.open("xb") as raw, wave.open(raw, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(desc["sample_rate"])
        out.writeframes((pcm.clamp(-1, 1) * 32767).round().short().numpy().astype("<i2").tobytes())
    print(
        json.dumps(
            {
                "file": str(args.output),
                "seconds": len(pcm) / desc["sample_rate"],
                "ended": ended,
                "voice": VOICE,
            }
        )
    )


def main(argv):
    p = argparse.ArgumentParser(prog="sonata speak", description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--text", required=True)
    p.add_argument("--output", type=Path, required=True, help="new WAV file")
    p.add_argument("--devices", default="cpu")
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--threads", type=int)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--guidance", type=float, default=1.2)
    p.add_argument("--max-frames", type=int, default=256)
    args = p.parse_args(argv)
    if (
        not math.isfinite(args.guidance)
        or min(args.steps, args.max_frames, args.threads if args.threads is not None else 1) < 1
    ):
        p.error("counts must be positive and guidance must be finite")
    if args.output.exists():
        p.error("output already exists")
    try:
        if args.threads:
            torch.set_num_threads(args.threads)
        synthesize(args)
    except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError) as exc:
        p.error(str(exc))
