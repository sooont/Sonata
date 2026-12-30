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


def audit(config, headers):
    """headers maps each checkpoint basename to just its raw JSON header bytes."""
    c = TextConfig(config)
    full = {}
    sha = hashlib.sha256()
    for name, raw in sorted(headers.items()):
        sha.update(name.encode("utf-8") + b"\0" + hashlib.sha256(raw).digest())
        this = json.loads(raw)
        this.pop("__metadata__", None)
        if full.keys() & this.keys():
            raise ValueError("duplicate tensor across shards")
        full.update(this)
    view = Metadata(full)
    w = Weights(view, c, torch.float32)
    embedding = w.embedding("meta")
    for i in range(c.layers):
        w.layer(i, "meta")
    w.final("meta", embedding)
    extras = [
        k
        for k in full.keys() - view.used
        if k.startswith("layers." if c.original else w.root)
        and not k.endswith(("activation_scale", "inv_freq", "qscale_act", ".input_global_scale"))
    ]
    if extras:
        raise ValueError(f"unused tensors in decoder: {sorted(extras)[:3]}")
    return {"shards": len(headers), "checked": len(view.used), "header_sha256": sha.hexdigest()}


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
