"""Verify the published Nano snapshot and inspect the actual tensor storage.

This module reads the native Mistral safetensors files. The precision census
requires only the four header ranges and small configuration files. A full
audit also reads and hashes every byte of the pinned snapshot.
"""

import argparse
import hashlib
import json
import math
import re
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_name("source.json").read_text(encoding="utf-8"))
FILES = MANIFEST["files"]
HEADERS = MANIFEST["headers"]
INDEX = "consolidated.safetensors.index.json"
ROUTED = re.compile(r"(layers|mtp_layers)\.(\d+)\.experts\.(\d+)\.(w[12])\.weight(_scale)?")
ITEM_BYTES = {"U8": 1, "F32": 4, "BF16": 2}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify(root, names=None):
    def validate(name):
        path = root / name
        n, tag = FILES[name]
        require(
            path.is_file() and path.stat().st_size == n and digest(path) == tag,
            "snapshot mismatch: " + name,
        )

    # Feed independent SHA-256 states concurrently on hosts with enough I/O.
    # Do not split a single file into digests or skip an existing download.
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(validate, FILES if names is None else names))


def blocks(pattern):
    layout = re.findall(r"[M*][-E]?", pattern)
    require("".join(layout) == pattern and len(layout) == 40, "unexpected mixer pattern")
    out = {}
    i = 0
    for j, s in enumerate(layout):
        if s.endswith("E"):
            out[i] = j
        i += len(s)
    require(i == 72 and len(out) == 28, "unexpected expert count")
    return out


@dataclass(frozen=True)
class Tensor:
    name: str
    file: str
    dtype: str
    shape: tuple
    start: int
    end: int

    @property
    def size(self):
        return self.end - self.start


def header(path, name):
    with path.open("rb") as f:
        prefix = f.read(8)
        require(len(prefix) == 8, "short length field")
        n = struct.unpack("<Q", prefix)[0]
        require(0 < n <= 8 << 20, "invalid header length")
        data = f.read(n)
    require(hashlib.sha256(prefix + data).hexdigest() == HEADERS[name], "wrong header " + name)
    x = json.loads(data)
    x.pop("__metadata__", None)
    position = 0
    for key, meta in sorted(x.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        start, end = meta["data_offsets"]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        require(start == position and start < end and dtype in ITEM_BYTES, "bad offset or dtype")
        require(math.prod(shape) * ITEM_BYTES[dtype] == end - start, "bad shape")
        yield Tensor(key, name, dtype, shape, n + 8 + start, n + 8 + end)
        position = end
    require(position + 8 + n == FILES[name][0], "wrong shard size")


def read(root, headers=None):
    verify(root, [INDEX, "params.json"])
    params = json.loads((root / "params.json").read_text(encoding="utf-8"))
    layout = blocks(params["hybrid_layer_pattern"])
    index = json.loads((root / INDEX).read_text(encoding="utf-8"))["weight_map"]
    result = {}
    for i, name in enumerate(HEADERS, 1):
        file = root / name if headers is None else headers / f"{i}.bin"
        for t in header(file, name):
            require(index[t.name] == t.file and t.name not in result, "inconsistent tensor map")
            result[t.name] = t
    require(result.keys() == index.keys() and len(result) == 60861, "incomplete snapshot")
    return result, layout


def census(table, layout):
    sizes = Counter()
    counts = Counter()
    rows = set()
    for t in table.values():
        group = (
            "mtp"
            if t.name.startswith("mtp_")
            else "vision"
            if t.name.startswith(("vision_", "pre_mm_projector_norm.", "patch_merger."))
            else "text"
        )
        key = ROUTED.fullmatch(t.name)
        if key:
            root, layer, expert, proj, is_scale = key.groups()
            draft = root == "mtp_layers"
            require(
                int(layer) in ({0} if draft else layout) and 0 <= int(expert) < 512, "expert index"
            )
            r, c = (4096, 768) if proj == "w1" else (768, 4096)
            require(t.dtype == "U8" and t.shape == (r, c // (32 if is_scale else 2)), "MXFP4 size")
            rows.add((root, int(layer), int(expert), proj, bool(is_scale)))
            dtype = "scale_u8" if is_scale else "packed_e2m1"
        else:
            require(t.dtype in ("BF16", "F32") and ".experts." not in t.name, "unknown tensor")
            dtype = t.dtype
        k = group + "/" + dtype
        sizes[k] += t.size
        counts[k] += 1
    require(len(rows) == 29 * 512 * 4, "missing expert matrices")
    raw = sizes["text/packed_e2m1"]
    scale = sizes["text/scale_u8"]
    require(2 * raw == 28 * 512 * 2 * 4096 * 768 == 32 * scale, "wrong parameter count")
    return {
        "repo": MANIFEST["repo"],
        "revision": MANIFEST["revision"],
        "snapshot_bytes": sum(n for n, _ in FILES.values()),
        "safetensors_bytes": sum(FILES[k][0] for k in HEADERS),
        "payload_bytes": sum(sizes.values()),
        "tensor_count": len(table),
        "matrices": 28 * 512 * 2,
        "routed_parameters": 2 * raw,
        "routed_bits_per_weight": 8 * (raw + scale) / (2 * raw),
        "groups": {k: {"bytes": v, "tensors": counts[k]} for k, v in sorted(sizes.items())},
        "expert_sublayer_to_block": layout,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--headers", type=Path, help="metadata-only mode using 1.bin to 4.bin")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.headers is None:
        verify(args.snapshot)
    result = census(*read(args.snapshot, args.headers))
    result["verification"] = "headers" if args.headers else "full"
    data = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="ascii", newline="\n") as f:
            print(data, file=f)
    print(data)
