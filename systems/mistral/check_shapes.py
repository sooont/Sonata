"""Exercise full-size forward shapes with the pinned header cache.

No weights, logits or timing estimates are produced. PyTorch meta operations
carry only shapes and dtypes. Substitute index values only at the data-dependent
expert dispatch boundary. The router and selected projections still execute as
meta ops. Tests with real values live in check_parity.py and compare.py.
"""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from sonata import hybrid, text_ops
from sonata.audit import metadata
from sonata.experts import dispatch
from sonata.local import catalog
from sonata.mistral import TextConfig
from sonata.text import TextModel
from sonata.vision import ImageFeatures, Vision

DTYPE = torch.bfloat16


def snapshot(row, cache):
    name = row["id"].split("/")[1]
    raw = (cache / (name + "-" + row["config"])).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["config_sha256"]:
        raise ValueError("configuration digest")
    stem = "model" if row["format"] == "hf" else "consolidated"
    n = row["shards"]
    files = (
        [f"{stem}.safetensors"]
        if n == 1
        else [f"{stem}-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)]
    )
    view, digest = metadata(
        {f: (cache / "meta" / (name + "__" + f + ".json")).read_bytes() for f in files}
    )
    if digest != row["header_sha256"]:
        raise ValueError("header digest")
    return json.loads(raw), view


class ForcedRoutes:
    """Only tolist reads expert IDs. Keep index tensors on the same device as the hidden state."""

    def __init__(self, ids):
        self.ids = ids
        self.device = torch.device("meta")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i]

    def tolist(self):
        return self.ids.tolist()


def route(w, x, picks, weights, project, **options):
    rows, top = picks.shape
    count = len(w["experts"])
    assert rows == len(x) and 0 < top <= count and picks.shape == weights.shape and picks.is_meta
    ids = torch.arange(rows * top, device="cpu").view(rows, top)
    return dispatch(w, x, ForcedRoutes((ids + count - 1) % count), weights, project, **options)


def memory(tensors):
    return sum(x.numel() * x.element_size() for pair in tensors if pair for x in pair)


def main_path(row, cfg, src):
    c = TextConfig(cfg)
    pieces = [7, 10, 1]
    prefix = None
    info = {}
    if row.get("vision_checked"):
        enc = Vision(cfg, c, src, "meta", DTYPE)
        edge = enc.patch * enc.merge
        pixels = torch.empty(3, 2 * edge, 3 * edge, device="meta", dtype=DTYPE)
        vectors = enc.encode(pixels)
        assert tuple(vectors.shape) == (6, c.dim)
        prefix = ImageFeatures((2, 3, 4, 6, 7, 8), vectors)
        info["image"] = {"pixels": list(pixels.shape), "vectors": list(vectors.shape)}
    if row["route"] == "audio":
        from sonata.realtime import AudioClock, CausalSpeech
        from sonata.speech import Speech

        realtime = cfg["model_type"] == "voxtral_realtime"
        enc = (CausalSpeech if realtime else Speech)(cfg, src, "meta", DTYPE)
        frames = cfg["audio_length_per_tok"] * 24 if realtime else enc.size * 2
        mel = torch.empty(1, enc.audio["num_mel_bins"], frames, device="meta", dtype=DTYPE)
        vec = enc.encode(mel)
        assert vec.ndim == 2 and vec.size(1) == c.dim
        if realtime:
            prefix = AudioClock(vec)
        else:
            prefix = ImageFeatures(tuple(range(1, len(vec) + 1)), vec)
            pieces = [7, len(vec) - 5, 1]
        info["audio"] = {"mel": list(mel.shape), "vectors": list(vec.shape)}
    net = TextModel(c, src, devices=("meta",) * min(3, c.layers), dtype=DTYPE)
    cache = net.cache(sum(pieces))
    cache.image = prefix
    for width in pieces:
        scores = net.forward([1] * width, cache)
        assert list(scores.shape) == [width, c.vocab] and scores.is_meta
    assert cache.length == sum(pieces) and all(pair is not None for pair in cache.slots)
    info.update(
        layers=[len(span) for d, span in net.stages],
        pieces=pieces,
        vocab=scores.size(-1),
        state_bytes=memory(cache.slots),
    )
    return info


def auxiliary(row, cfg, src, cache):
    mode = row["route"]
    if mode == "draft":
        from sonata.draft import Draft

        target = next(m for m in catalog() if m["id"] == row["target"])
        # The companion must match a real catalog target. Only the shapes of its
        # embedding and LM head enter the draft, not a second target forward.
        raw = (cache / (target["id"].split("/")[1] + "-" + target["config"])).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == target["config_sha256"]
        p = json.loads(raw)
        c = TextConfig(p)
        shape = (c.vocab, c.dim)
        fake = SimpleNamespace(
            config=c,
            embed=torch.empty(shape, dtype=DTYPE, device="meta"),
            head=torch.empty(shape, dtype=DTYPE, device="meta"),
        )
        model = Draft(cfg, src, fake, "meta", DTYPE)
        state = model.cache(18)
        for n in (7, 10, 1):
            hidden = model.advance(
                [1] * n, torch.empty(n, c.dim, dtype=DTYPE, device="meta"), state
            )
            logits = F.linear(hidden, fake.head)
            assert logits.size() == (1, c.vocab)
        assert state.length == 18
        return {
            "target": target["id"],
            "logits": list(logits.shape),
            "state_bytes": memory(state.slots),
        }
    if mode == "forecast":
        from sonata.forecast import ForecastModel

        model = ForecastModel(cfg, src, ("meta", "meta"))
        x = torch.empty(2, 3 * model.patch, device="meta")
        out = model.predict(x, torch.empty_like(x, dtype=torch.bool), 2)
        assert out.size() == (2, 2 * model.patch, len(model.levels))
        return {"inputs": list(x.shape), "forecast": list(out.shape)}
    if mode == "embed":
        from sonata.embed import Encoder

        edge = cfg["patch_size"] * cfg["spatial_merge_size"]
        frames = torch.empty(3, 3, edge * 2, edge * 3, device="meta")
        shapes = {}
        for m, inputs in (
            ("text", [1, 7, 8, cfg["eos_token_id"]]),
            ("image", frames[0]),
            ("frames", frames),
        ):
            result = Encoder(cfg, src, m, ("meta", "meta"), DTYPE).encode(inputs)
            assert result.size() == (cfg["projection_dim"],)
            shapes[m] = list(result.shape)
        assert src["logit_scale"].shape == (1,)
        return shapes
    if mode == "tts":
        from sonata.synthesis import Flow, Waveform
        from sonata.synthesis_config import VoiceArchive, controller

        c = controller(cfg)
        flow = Flow(cfg, src, "meta", DTYPE, 10)
        net = TextModel(c, VoiceArchive(src), devices=("meta", "meta"), dtype=DTYPE)
        net.head = flow.semantic[1 : flow.vocab + 2]
        state = net.cache(32)
        state.capture_hidden = True
        frames = []
        for n in (7, 1, 1):
            scores = net.forward([1] * n, state, last_only=True)
            assert scores.size() == (1, flow.vocab + 1)
            noise = torch.empty(1, flow.channels, dtype=DTYPE, device="meta")
            codes = flow.codes(state.hidden[-1:], noise, 1.2)
            frame = torch.cat([scores.argmax(-1, keepdim=True) + 1, codes], 1)
            frames.append(frame)
            state.image = ImageFeatures((state.length,), flow.embed(frame))
        pcm = Waveform(cfg, src, "meta", DTYPE)(torch.cat(frames))
        assert pcm.numel() > 0 and pcm.ndim == 1
        return {"frames": len(frames), "channels": flow.channels, "samples": pcm.numel()}
    raise ValueError(mode)


@torch.inference_mode()
def trial(row, cache):
    cfg, src = snapshot(row, cache)
    with patch.object(hybrid, "dispatch", route), patch.object(text_ops, "dispatch", route):
        if row["route"] in ("text", "audio"):
            stats = main_path(row, cfg, src)
        else:
            stats = auxiliary(row, cfg, src, cache)
    return {
        **stats,
        "tensors": len(src.used),
        "revision": row["revision"],
        "header_sha256": row["header_sha256"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--match", nargs="+")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = {"kind": "meta-shapes-forced-routes", "torch": str(torch.__version__), "models": {}}
    for row in catalog():
        if a.match and not any(x.lower() in row["id"].lower() for x in a.match):
            continue
        result = trial(row, a.cache)
        report["models"][row["id"]] = result
        print(row["id"], result["tensors"], flush=True)
        if a.output:
            a.output.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8"
            )
    if not report["models"]:
        raise ValueError("no models selected")


if __name__ == "__main__":
    main()
