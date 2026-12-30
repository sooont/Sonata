"""Compare official text encodings with Sonata's local and service entry points.

Run against a parent directory containing the same named checkpoint directories
as 'sonata fetch'. A tokenizer-only download is sufficient. No model code runs.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path

from sonata.fetch import TOKENIZER_FILES
from sonata.local import catalog, tokenize
from sonata.mistral import TextConfig, read_config
from sonata.service import CodeVocab, TextVocab, native_tokenizer

SAMPLES = [
    "How far is the Moon from Earth?",
    "请用两句话解释矩阵乘法。",
    "def square(x):\n    return x * x\n",
    "Café · مرحبا 🌍",
]


def checksum(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def paths(root, record):
    return [root / x for x in [record["config"], *TOKENIZER_FILES] if (root / x).is_file()]


def probe(root, record):
    cfg = TextConfig(read_config(root))
    src = native_tokenizer(root)
    vocab = CodeVocab(root) if cfg.recurrent else TextVocab(src)
    info = {
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths(root, record)},
        "source": "tokenizer.json" if cfg.recurrent else src.name,
        "vocabulary": vocab.size,
        "model_vocabulary": cfg.vocab,
        "eos": vocab.eos,
    }
    ids, stops, tok = tokenize(root, SAMPLES, False)
    service = [list(vocab.encode(s)) for s in SAMPLES]
    info["raw_equal"] = [a == b for a, b in zip(ids, service, strict=True)]
    info["eos_in_stops"] = vocab.eos in stops
    info["raw_roundtrip"] = [
        tok.decode(a, skip_special_tokens=True) == s for a, s in zip(ids, SAMPLES, strict=True)
    ]
    info["bytes_roundtrip"] = []
    for s in SAMPLES:
        body = b"".join(vocab.bytes(t) for t in vocab.encode(s, False)).decode("utf8")
        info["bytes_roundtrip"].append(body in (s, " " + s))
    info["raw_sha256"] = checksum(ids)
    sequences = ids + service
    if (
        not cfg.recurrent
        and "-base-" not in root.name.lower()
        and not root.name.startswith(("Mistral-7B-v", "Mixtral-8x7B-v", "Mixtral-8x22B-v"))
    ):
        chat, _, _ = tokenize(root, SAMPLES, True)
        single = [vocab.chat([{"role": "user", "content": s}], None) for s in SAMPLES]
        info["chat_equal"] = [a == b for a, b in zip(chat, single, strict=True)]
        turn = vocab.chat(
            [
                {"role": "user", "content": SAMPLES[0]},
                {"role": "assistant", "content": "Around 384,400 km."},
                {"role": "user", "content": "用中文复述。"},
            ],
            None,
        )
        info["chat_sha256"] = checksum(chat + [turn])
        info["multi_length"] = len(turn)
        sequences += single + chat + [turn]
    info["valid_ids"] = all(seq and min(seq) >= 0 and max(seq) < cfg.vocab for seq in sequences)
    return info


def main(a):
    status = {}
    for item in catalog():
        if item["route"] != "text":
            continue
        name = item["id"].split("/")[1]
        if a.match and not any(s.lower() in name.lower() for s in a.match):
            continue
        root = a.root / name
        try:
            row = probe(root, item)
            row["revision"] = item["revision"]
            status[item["id"]] = row
            print(
                name,
                [k for k, v in row.items() if (isinstance(v, list) and not all(v)) or v is False],
                row["vocabulary"] == row["model_vocabulary"],
                flush=True,
            )
        except Exception as e:  # noqa: BLE001 - report every failed tokenizer, then exit nonzero
            print(name, type(e).__name__, str(e)[:220], flush=True)
            status[item["id"]] = {"error": type(e).__name__}
        gc.collect()
        a.output.write_text(
            json.dumps(status, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    if not status or any(
        "error" in v
        or not v["valid_ids"]
        or not v["eos_in_stops"]
        or v["vocabulary"] != v["model_vocabulary"]
        or any(
            not all(v.get(k, [True]))
            for k in ("raw_equal", "raw_roundtrip", "bytes_roundtrip", "chat_equal")
        )
        for v in status.values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--match", nargs="+")
    main(p.parse_args())
