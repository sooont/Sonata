"""Encode native routed matrices into a layer-indexed, memory-mappable archive.

Each record covers one projection of one complete layer. The logical order is
[expert, output row, input block, 66]. The same bytes can be inserted into a
GGUF without requantization or read by the PocketRoute executor directly.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from codec import Encoder, Reference, repack, unpack
from source import HEADERS, INDEX, MANIFEST, blocks, digest, header, require, verify

FORM = "pocketroute.nano.iq2_xxs.v1"
K = {"w1": (4096, 768), "w2": (768, 4096)}
EXPERTS = 512


def name(layer, proj):
    return f"blk-{layer:02d}-{proj}"


def dimensions(proj):
    rows, cols = K[proj]
    return EXPERTS, rows, cols // 256 * 66


def describe(path, layer, proj, rounds, blend=0.75, refinements=3):
    tag = name(layer, proj)
    raw = path / (tag + ".iq2")
    data = json.loads((path / (tag + ".json")).read_text(encoding="ascii"))
    require(
        data["format"] == FORM
        and data["source"] == MANIFEST["revision"]
        and (data["block"], data["projection"], data["rounds"]) == (layer, proj, rounds)
        and (data["blend"], data["refinements"]) == (blend, refinements)
        and data["shape"] == list(dimensions(proj)),
        "unexpected archive record",
    )
    require(
        raw.stat().st_size == int(np.prod(dimensions(proj))) and digest(raw) == data["sha256"],
        "wrong projection bytes",
    )
    return data


def load_slice(table, files, layer, eid, proj):
    prefix = f"layers.{layer}.experts.{eid}.{proj}.weight"
    rows, cols = K[proj]

    def get(suffix, cols):
        t = table[prefix + suffix]
        require(t.dtype == "U8" and t.shape == (rows, cols), "wrong source layout")
        return np.ndarray(t.shape, dtype=np.uint8, buffer=files[t.file], offset=t.start)

    return get("", cols // 2), get("_scale", cols // 32)


def layer_fit(o, table, files, layout, enc, ref, sl, proj):
    layer = layout[sl]
    tag = name(layer, proj)
    raw = o.output / (tag + ".iq2")
    entry = o.output / (tag + ".json")
    if entry.is_file():
        info = describe(o.output, layer, proj, o.rounds, o.blend, o.refinements)
        require(info["sublayer"] == sl, "wrong sublayer")
        return info
    require(not raw.exists(), "unpaired archive file")
    partial = raw.with_suffix(".part")
    start = time.perf_counter()
    shape = dimensions(proj)
    checksum = hashlib.sha256()
    samples = []

    # Lexicographic source order is different from expert order. A random
    # read per expert is avoided even if the shard is on a spinning disk.
    def order(eid):
        t = table[f"layers.{sl}.experts.{eid}.{proj}.weight"]
        return t.file, t.start

    with partial.open("xb+") as f:
        f.truncate(int(np.prod(shape)))
        out = np.memmap(f, mode="r+", dtype=np.uint8, shape=shape)
        for eid in sorted(range(EXPERTS), key=order):
            p, s = load_slice(table, files, sl, eid, proj)
            out[eid] = enc.encode(p, s, o.rounds, o.blend, o.refinements)
            if eid in (0, 113, 271, 511):
                expected = unpack(p, s)
                refmx = ref.decode(repack(p, s), "mxfp4")
                require(np.array_equal(expected, refmx), "invalid MXFP4 decode")
                decoded = ref.decode(out[eid])
                require(np.isfinite(decoded).all(), "nonfinite output")
                require(
                    np.array_equal(enc.encode(p, s, o.rounds, o.blend, o.refinements), out[eid]),
                    "unstable encoding",
                )
                samples.append(
                    [
                        eid,
                        float(np.square(expected, dtype=np.float64).sum()),
                        float(np.square(expected - decoded, dtype=np.float64).sum()),
                    ]
                )
        out.flush()
        del out
        os.fsync(f.fileno())
        f.seek(0)
        while x := f.read(8 << 20):
            checksum.update(x)
    os.link(partial, raw)
    partial.unlink()
    info = {
        "format": FORM,
        "source": MANIFEST["revision"],
        "sublayer": sl,
        "block": layer,
        "projection": proj,
        "rounds": o.rounds,
        "blend": o.blend,
        "refinements": o.refinements,
        "shape": list(shape),
        "sha256": checksum.hexdigest(),
        "samples": sorted(samples),
    }
    pending = entry.with_suffix(".json.tmp")
    with pending.open("x", encoding="ascii") as f:
        print(json.dumps(info, indent=2, allow_nan=False), file=f)
        f.flush()
        os.fsync(f.fileno())
    pending.replace(entry)
    print(
        "encoded",
        sl,
        layer,
        proj,
        round(time.perf_counter() - start, 2),
        info["sha256"][:12],
        flush=True,
    )
    return info


def coverage(snapshot):
    verify(snapshot, ["params.json", INDEX])
    params = json.loads((snapshot / "params.json").read_text(encoding="utf-8"))
    mapping = json.loads((snapshot / INDEX).read_text(encoding="utf-8"))["weight_map"]
    layout = blocks(params["hybrid_layer_pattern"])
    files = {
        sl: {v for k, v in mapping.items() if k.startswith(f"layers.{sl}.experts.")}
        for sl in layout
    }
    require(all(f and f.issubset(HEADERS) for f in files.values()), "missing source experts")
    return layout, files


def run(o):
    if not 0 <= o.rounds <= 16:
        raise ValueError("invalid round count")
    layout, files = coverage(o.snapshot)
    requested = sorted(set(o.layers) if o.layers else layout)
    require(set(requested).issubset(layout) and requested, "not an expert sublayer")
    names = sorted(set.union(*(files[sl] for sl in requested)))
    verify(o.snapshot, names)
    print("verified shards", len(names), flush=True)
    table = {t.name: t for f in names for t in header(o.snapshot / f, f)}
    shards = {k: np.memmap(o.snapshot / k, mode="r", dtype=np.uint8) for k in names}
    o.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    ref = Reference(o.ggml)
    with Encoder(o.library, o.gpu) as enc:
        result = [
            layer_fit(o, table, shards, layout, enc, ref, sl, p) for sl in requested for p in K
        ]
    if len(requested) == 28:
        manifest = {
            "format": FORM,
            "source": MANIFEST["revision"],
            "rounds": o.rounds,
            "blend": o.blend,
            "refinements": o.refinements,
            "records": result,
        }
        dest = o.output / "manifest.json"
        if dest.exists():
            require(json.loads(dest.read_text(encoding="ascii")) == manifest, "manifest changed")
        else:
            with dest.open("x", encoding="ascii") as f:
                print(json.dumps(manifest, indent=2, allow_nan=False), file=f)
    print("done", len(result), sum(int(np.prod(k["shape"])) for k in result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--ggml", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--blend", type=float, default=0.75)
    p.add_argument("--refinements", type=int, default=3)
    p.add_argument("--layers", type=int, nargs="+", help="subset of native expert sublayers")
    os.umask(0o077)
    run(p.parse_args())
