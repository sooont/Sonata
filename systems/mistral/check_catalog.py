"""Recheck the catalog without downloading model weights. HTTP is opt-in."""

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from sonata.audit import audit
from sonata.local import catalog
from sonata.mistral import CHECKPOINT_ROUTES, classify


def read_url(url, header=False):
    for i in range(4):
        try:
            request = Request(url, headers={"Range": "bytes=0-65535"} if header else {})
            with urlopen(request, timeout=45) as response:
                if not header:
                    raw = response.read((32 << 20) + 1)
                    if len(raw) > 32 << 20:
                        raise ValueError("configuration is too large")
                    return raw
                if response.status != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith("bytes 0-"):
                    raise ValueError("range requests unavailable")
                prefix = response.read(8)
                if len(prefix) != 8:
                    raise ValueError("incomplete header length")
                length = struct.unpack("<Q", prefix)[0]
                if not 0 < length <= 32 << 20:
                    raise ValueError("invalid header length")
                data = response.read(length)
            if len(data) != length:
                request = Request(url, headers={"Range": f"bytes=0-{length + 7}"})
                with urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.read(8) != prefix:
                        raise ValueError("inconsistent header")
                    data = response.read(length)
            if len(data) != length:
                raise ValueError("incomplete header")
            return data
        except (HTTPError, URLError, TimeoutError) as exc:
            if i == 3 or isinstance(exc, HTTPError) and exc.code in (401, 403, 404):
                raise
            time.sleep(5 * (i + 1))
    raise RuntimeError("request failed")


def check(row, cache, online):
    name = row["id"].split("/")[1]

    def obtain(filename, header=False):
        target = cache / (
            "meta/" + name + "__" + filename + ".json" if header else name + "-" + filename
        )
        if not target.is_file():
            if not online:
                raise FileNotFoundError(f"{target} missing. Use --online to populate the cache.")
            data = read_url(
                f"https://huggingface.co/{row['id']}/resolve/{row['revision']}/{filename}", header
            )
            json.loads(data)
            target.parent.mkdir(exist_ok=True, parents=True)
            with target.open("xb") as stream:
                stream.write(data)
            return data
        return target.read_bytes()

    raw = obtain(row["config"])
    if hashlib.sha256(raw).hexdigest() != row["config_sha256"]:
        raise ValueError("configuration digest mismatch")
    config = json.loads(raw)
    info = classify(config)
    if row["route"] in CHECKPOINT_ROUTES:
        stem = "model" if row["format"] == "hf" else "consolidated"
        count = row["shards"]
        files = (
            [f"{stem}.safetensors"]
            if count == 1
            else [f"{stem}-{i + 1:05d}-of-{count:05d}.safetensors" for i in range(count)]
        )
        headers = {f: obtain(f, True) for f in files}
        info.update(audit(config, headers))
        info["weight_bytes"] = sum(
            8
            + len(data)
            + max(
                spec["data_offsets"][1]
                for key, spec in json.loads(data).items()
                if key != "__metadata__"
            )
            for data in headers.values()
        )
    wrong = [k for k, v in info.items() if row.get(k) != v]
    if wrong:
        raise ValueError(f"{name} differs from the registry in {wrong}")
    return info.get("checked", 0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--online", action="store_true", help="retrieve missing public JSON and header ranges"
    )
    p.add_argument("--match", default="", help="case-insensitive repository substring")
    a = p.parse_args()
    rows = [r for r in catalog() if a.match.casefold() in r["id"].casefold()]
    if not rows:
        p.error("no matching catalog entry")
    total = 0
    others = {}
    vision = 0
    for row in rows:
        checked = check(row, a.cache, a.online)
        print(row["id"], row["route"], checked, flush=True)
        if row["route"] == "text":
            total += checked
        elif checked:
            others[row["route"]] = others.get(row["route"], 0) + checked
        vision += row.get("vision_checked", 0)
    print(
        f"{len(rows)} configs, {sum(i.get('shards', 0) for i in rows)} headers, {total} text tensors, {vision} vision tensors, auxiliary counts {others}"
    )


if __name__ == "__main__":
    main()
