"""Check one input-width projection slice per pinned checkpoint without running model code.

Populate the header cache first with check_catalog.py. All weight downloads require
--online. The report retains hashes, shapes and numeric diagnostics only.
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from sonata.local import catalog
from systems.mistral.check_catalog import check


def inventory(root, row):
    name = row["id"].split("/")[1]
    stem = "model" if row["format"] == "hf" else "consolidated"
    count = row["shards"]
    for i in range(count):
        filename = (
            f"{stem}-{i + 1:05d}-of-{count:05d}.safetensors" if count > 1 else f"{stem}.safetensors"
        )
        raw = (root / "meta" / (name + "__" + filename + ".json")).read_bytes()
        for key, spec in json.loads(raw).items():
            if key != "__metadata__":
                yield key, (filename, len(raw) + 8, spec)


def select(row, specs):
    def rank(name):
        item = specs[name][-1]
        native = {"U8": 0, "F8_E4M3": 1}.get(item["dtype"], 2)
        block = 0 if ".layers.0." in "." + name else 1
        pref = next(
            (
                i
                for i, suffix in enumerate(
                    (
                        "self_attn.q_proj",
                        "attention.wq",
                        "attention.wq_a",
                        "attention.wkv_a_with_mqa",
                        "mixer.in_proj",
                        "attention.wk",
                        "k_proj",
                        "q_proj",
                        "experts.0.w1",
                        "gate_proj",
                        "hidden_layer",
                    )
                )
                if suffix + "." in name
            ),
            100,
        )
        return native, block, pref, item["shape"][1], name

    def valid(key):
        x = specs[key][-1]
        return (
            len(x["shape"]) == 2
            and x["shape"][0] >= 128
            and x["shape"][1] >= 128
            and x["shape"][1] % 128 == 0
            and key.endswith((".weight", ".weight_packed"))
            and not any(
                v in key
                for v in (
                    "embed",
                    "norm",
                    "lm_head",
                    "vision_tower",
                    "vision_encoder",
                    "vision_model",
                )
            )
        )

    name = min(filter(valid, specs), key=rank)
    base = name.split(".weight")[0]
    item = specs[name][-1]
    keys = [(name, 128)]
    if item["dtype"] == "F8_E4M3":
        scale = next(
            k
            for k in (base + ".weight_scale_inv", base + ".qscale_weight", base + ".weight_scale")
            if k in specs
        )
        keys.append((scale, 1))
    elif item["dtype"] == "U8":
        keys.append((base + ".weight_scale", 128))
        if row["weights"] == "nvfp4-expand":
            denom = base + (
                ".weight_global_scale" if name.endswith("_packed") else ".weight_scale_2"
            )
            keys.append((denom, 1))
    else:
        if item["dtype"] not in ("BF16", "F16", "F32"):
            raise ValueError("unsupported projection dtype")
    return keys


def read_range(url, offset, length):
    stop = offset + length - 1
    request = Request(
        url, headers={"Range": f"bytes={offset}-{stop}", "Accept-Encoding": "identity"}
    )
    for attempt in range(4):
        try:
            with urlopen(request, timeout=65) as result:
                if result.status != 206 or not result.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-{stop}/"
                ):
                    raise ValueError("unexpected response range")
                data = result.read(length + 1)
                if len(data) != length:
                    raise ValueError("incomplete range")
            return data
        except HTTPError as exc:
            if exc.code < 500 or attempt == 3:
                raise
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 3:
                raise
        time.sleep(2**attempt)


def fetch(args, row):
    check(row, args.cache, False)
    specs = dict(inventory(args.cache, row))
    selection = select(row, specs)
    parts = []
    for key, count in selection:
        filename, base, spec = specs[key]
        start, end = spec["data_offsets"]
        shape = spec["shape"].copy()
        if shape:
            if shape[0] < count:
                raise ValueError("slice exceeds source")
            shape[0] = count
        n = math.prod(shape) * {"U8": 1, "F8_E4M3": 1, "F16": 2, "BF16": 2, "F32": 4}[spec["dtype"]]
        if not 0 < n <= min(8 << 20, end - start):
            raise ValueError("invalid slice length")
        offset = base + start
        path = args.storage / (row["revision"] + "-" + filename + f".{offset}.{n}")
        if not path.exists():
            if not args.online:
                raise FileNotFoundError(path)
            url = f"https://huggingface.co/{row['id']}/resolve/{row['revision']}/{filename}"
            raw = read_range(url, offset, n)
            temp = path.with_suffix(path.suffix + ".part")
            temp.write_bytes(raw)
            temp.replace(path)
        data = path.read_bytes()
        if len(data) != n:
            raise ValueError("truncated slice cache")
        parts.append(
            {
                "key": key,
                "file": filename,
                "dtype": spec["dtype"],
                "shape": shape,
                "offset": offset,
                "size": n,
                "sha256": hashlib.sha256(data).hexdigest(),
                "path": path,
            }
        )
    return parts


def checked_fetch(args, row):
    try:
        return row, fetch(args, row)
    except (OSError, ValueError, KeyError) as exc:
        print("failed", row["id"], type(exc).__name__, getattr(exc, "code", ""), flush=True)
        return row, None


def independent(data, kind):
    """Decode in float64 from IEEE fields, independent of PyTorch's low-precision casts."""
    import numpy as np

    def unpack(spec):
        buf = spec["path"].read_bytes()
        if spec["dtype"] == "BF16":
            words = np.frombuffer(buf, dtype="<u2").astype("<u4") << 16
            x = words.view("<f4")
        elif spec["dtype"] == "F8_E4M3":
            bits = np.frombuffer(buf, dtype="u1").astype(np.int32)
            if np.any(bits & 127 == 127):
                raise ValueError("non-finite E4M3 sample")
            e = (bits >> 3) & 15
            x = np.ldexp((bits & 7) + 8 * (e != 0), np.maximum(e, 1) - 10) * np.where(
                bits >> 7, -1.0, 1.0
            )
        else:
            fmt = {"U8": "u1", "F16": "<f2", "F32": "<f4"}[spec["dtype"]]
            x = np.frombuffer(buf, dtype=fmt)
        return x.reshape(spec["shape"])

    w, *meta = map(unpack, data)
    if kind in ("BF16", "F16", "F32"):
        return w.astype(np.float64)
    if kind == "F8_E4M3":
        [scales] = meta
        if scales.size > 1:
            scales = np.repeat(scales.reshape(-1), 128)[: w.shape[1]]
        return w * scales.astype(np.float64)
    bits = np.empty((len(w), w.shape[1] * 2), dtype=np.int32)
    bits[:, 0::2] = w % 16
    bits[:, 1::2] = w // 16
    e = (bits // 2) % 4
    levels = np.ldexp(bits % 2 + 2 * (e != 0), np.maximum(e, 1) - 2) * np.where(
        bits >= 8, -1.0, 1.0
    )
    local = meta[0]
    if kind == "MXFP4":
        scales = np.exp2(local.astype(np.float64) - 127)
    elif kind == "NVFP4":
        scales = local.astype(np.float64) / float(meta[1].item())
    elif kind == "NVFP4-modelopt":
        scales = local.astype(np.float64) * float(meta[1].item())
    else:
        raise ValueError("unknown encoding")
    return levels * np.repeat(scales, levels.shape[1] // scales.shape[1], axis=1)


def evaluate(row, parts):
    import numpy as np
    import torch

    from sonata.hybrid_weights import MX
    from sonata.text_weights import Source
    from sonata.w4 import quantize, unpack

    def tensor(spec):
        kind = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
            "U8": torch.uint8,
            "F8_E4M3": torch.float8_e4m3fn,
        }
        return torch.frombuffer(
            bytearray(spec["path"].read_bytes()), dtype=kind[spec["dtype"]]
        ).reshape(spec["shape"])

    raw, *meta = map(tensor, parts)
    kind = parts[0]["dtype"]
    if kind == "U8" and row["weights"] == "mxfp4-expand":
        kind = "MXFP4"
        source = MX(raw, *meta)
    elif kind == "U8":
        s, g = meta
        if parts[-1]["key"].endswith("_scale_2"):
            kind = "NVFP4-modelopt"
            g = g.reshape(1).reciprocal()
        else:
            kind = "NVFP4"
        source = Source(raw, s, g)
    elif meta:
        [scale] = meta
        source = Source(raw, scale, block=scale.numel() > 1)
    else:
        source = Source(raw)
    decoded = source.materialize("cpu", torch.float32)
    reference = independent(parts, kind)
    if reference.shape != decoded.shape or reference.shape[0] != 128:
        raise ValueError("unexpected decoded dimensions")
    if not np.isfinite(reference).all() or not np.any(reference):
        raise ValueError("invalid reference")
    np.testing.assert_allclose(decoded.numpy(), reference, rtol=3e-7, atol=1e-12)
    rng = np.random.Generator(np.random.PCG64(19))
    vectors = rng.standard_normal((4, reference.shape[1]), dtype=np.float32)
    target = vectors.astype(np.float64) @ reference.T

    def errors(w):
        output = torch.nn.functional.linear(torch.from_numpy(vectors), w).numpy()
        diff = output - target
        return {
            "relative_l2": float(np.linalg.norm(diff) / np.linalg.norm(target)),
            "max_abs": float(np.abs(diff).max()),
        }

    check = errors(decoded)
    if not check["relative_l2"] < 1e-5:
        raise ValueError("projection disagreement")
    group = 128
    codes, scales = quantize(decoded.bfloat16(), group)
    repacked = unpack(codes, scales)
    return {
        "encoding": kind,
        "shape": list(decoded.shape),
        "weight_max_abs": float(np.abs(decoded.numpy() - reference).max()),
        "fp32": check,
        "w4": errors(repacked),
        "group": group,
        "w4_bytes": codes.nbytes + scales.nbytes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--storage", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--online", action="store_true")
    p.add_argument("--match", default="")
    p.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    p.add_argument("--fetch-only", action="store_true")
    args = p.parse_args()
    rows = [r for r in catalog() if args.match.casefold() in r["id"].casefold()]
    if not rows or (not args.fetch_only and not args.output):
        p.error("select at least one model and supply --output for numeric checks")
    args.storage.mkdir(exist_ok=True, parents=True)
    records = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for row, parts in pool.map(lambda r: checked_fetch(args, r), rows):
            if not parts:
                continue
            result = {} if args.fetch_only else evaluate(row, parts)
            for item in parts:
                item.pop("path")
            records[row["id"]] = dict(revision=row["revision"], parts=parts, **result)
            print(len(records), row["id"], sum(x["size"] for x in parts), flush=True)
    if len(records) != len(rows):
        raise SystemExit(f"only {len(records)} of {len(rows)} slices available")
    if not args.fetch_only:
        import torch

        report = {"torch": torch.__version__, "models": records}
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
