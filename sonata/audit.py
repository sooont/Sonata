"""Validate text tensor names and dimensions from safetensors headers, without model payloads."""

import hashlib
import json
import struct

import torch

from .mistral import TextConfig, local_files, read_config
from .text_weights import Weights

DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "U8": torch.uint8,
    "F32": torch.float32,
    "F8_E4M3": torch.float8_e4m3fn,
}


class Metadata:
    """An adapter that exercises the loader without allocating or reading any weight values."""

    def __init__(self, entries):
        self.entries = entries
        self.used = set()

    def __contains__(self, name):
        return name in self.entries

    def __getitem__(self, name):
        spec = self.entries[name]
        self.used.add(name)
        t = torch.empty(spec["shape"], dtype=DTYPES[spec["dtype"]], device="meta")
        start, end = spec["data_offsets"]
        if end - start != t.numel() * t.element_size():
            raise ValueError(f"inconsistent tensor size for {name}")
        return t


def metadata(headers):
    """Decode tensor descriptors, preserving the digest of original header bytes."""
    full = {}
    sha = hashlib.sha256()
    for name, raw in sorted(headers.items()):
        sha.update(name.encode("utf-8") + b"\0" + hashlib.sha256(raw).digest())
        this = json.loads(raw)
        this.pop("__metadata__", None)
        if full.keys() & this.keys():
            raise ValueError("duplicate tensor across shards")
        full.update(this)
    return Metadata(full), sha.hexdigest()


def audit(config, headers):
    """headers maps each checkpoint basename to just its raw JSON header bytes."""
    from .draft_config import target

    view, digest = metadata(headers)
    full = view.entries
    if config.get("model_type") == "voxtral_tts":
        from .synthesis import Flow, Waveform
        from .synthesis_config import VoiceArchive, controller, describe

        describe(config)
        c = controller(config)
        reader = Weights(VoiceArchive(view), c, torch.float32)
        embed = reader.embedding("meta")
        for i in range(c.layers):
            reader.layer(i, "meta")
        reader.final("meta", embed)
        Flow(config, view, "meta", torch.float32, 10)
        Waveform(config, view, "meta", torch.float32)
        if view.used != full.keys():
            raise ValueError("unused synthesis weights")
        return {"shards": len(headers), "checked": len(view.used), "header_sha256": digest}
    if config.get("model_type") == "mistral_contrastive":
        from .embed import Encoder

        for mode in ("text", "frames"):
            Encoder(config, view, mode, ("meta",), torch.float32)
        gain = view["logit_scale"]
        if view.used != full.keys() or gain.shape != (1,) or gain.dtype != torch.float32:
            raise ValueError("unexpected contrastive tensors")
        return {"shards": len(headers), "checked": len(view.used), "header_sha256": digest}
    if config.get("quantile_knots"):
        from .forecast import ForecastModel

        ForecastModel(config, view, ("meta",))
        if view.used != full.keys():
            raise ValueError("unused forecasting tensors")
        return {"shards": len(headers), "checked": len(view.used), "header_sha256": digest}
    if target(config):
        from .draft import Draft

        Draft(config, view, None, "meta", torch.float32)
        unused = [k for k in full.keys() - view.used if not k.endswith(".qscale_act")]
        if unused:
            raise ValueError(f"unused EAGLE tensors: {sorted(unused)[:3]}")
        return {"shards": len(headers), "checked": len(view.used), "header_sha256": digest}
    c = TextConfig(config)
    w = Weights(view, c, torch.float32)
    if c.hybrid:
        w.readout("meta")
    if c.indexed:
        w.alpha("meta")
    embedding = w.embedding("meta")
    for i in range(c.layers):
        w.layer(i, "meta")
    w.final("meta", embedding)
    extras = [
        k
        for k in full.keys() - view.used
        if k.startswith("layers." if c.original else w.root)
        and not k.endswith(("activation_scale", "inv_freq", "qscale_act", ".input_global_scale"))
        and not (c.modelopt and k.endswith(".input_scale"))
    ]
    if extras:
        raise ValueError(f"unused tensors in decoder: {sorted(extras)[:3]}")
    report = {"shards": len(headers), "checked": len(view.used), "header_sha256": digest}
    if config.get("model_type") in ("voxtral", "voxtral_realtime"):
        from .realtime import CausalSpeech
        from .speech import Speech

        factory = CausalSpeech if config["model_type"] == "voxtral_realtime" else Speech
        encoder = factory(config, view, "meta", torch.float32)
        encoder.stem()
        for i in range(encoder.audio["num_hidden_layers"]):
            encoder.layer(i)
        encoder.bridge()
        if view.used != full.keys():
            raise ValueError("unused audio tensors")
        report["audio_checked"] = len(view.used) - report["checked"]
        report["checked"] = len(view.used)
    vision = config.get("vision_config") or config.get("vision_encoder")
    if vision and vision.get("hidden_size"):
        from .vision import Vision

        tower = Vision(config, c, view, "meta", torch.float32)
        tower.patches()
        for i in range(tower.depth):
            tower.layer(i)
        tower.adapter()
        report["vision_checked"] = len(view.used) - report["checked"]
    return report


def read_header(path):
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated header length")
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size <= 32 << 20:
            raise ValueError("invalid header size")
        header = stream.read(size)
        if len(header) != size:
            raise ValueError("truncated header")
        return header


def audit_local(root):
    return audit(read_config(root), {n: read_header(root / n) for n in local_files(root)})
