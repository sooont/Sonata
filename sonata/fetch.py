"""Fetch a single public checkpoint at the revision used by the catalog."""

import argparse
import hashlib
import json
from pathlib import Path

from .local import catalog
from .mistral import CHECKPOINT_ROUTES

TOKENIZER_FILES = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "tekken.json",
    "tokenizer.model",
    "tokenizer.model.v3",
    "tokenizer.model.v7m1",
)


def lookup(name):
    for record in catalog():
        if name.casefold() in (record["id"].casefold(), record["id"].split("/")[1].casefold()):
            if record["route"] not in CHECKPOINT_ROUTES:
                raise ValueError("choose a supported checkpoint from sonata models")
            return record
    raise ValueError("use a full checkpoint name from sonata models")


def patterns(row):
    if row["route"] == "tts":
        return [
            "params.json",
            "consolidated.safetensors",
            "tekken.json",
            "voice_embedding/neutral_female.pt",
        ]
    if row["route"] == "audio":
        return [
            "config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "model-*.safetensors",
            "preprocessor_config.json",
            "processor_config.json",
            "generation_config.json",
            "tekken.json",
        ]
    if row["route"] == "embed":
        return ["config.json", "model.safetensors", "preprocessor_config.json", *TOKENIZER_FILES]
    if row["route"] == "forecast":
        return ["config.json", "model.safetensors"]
    if row["route"] == "draft":
        return [row["config"], "consolidated.safetensors"]
    stem = "model" if row["format"] == "hf" else "consolidated"
    return [
        row["config"],
        f"{stem}.safetensors.index.json",
        f"{stem}-*.safetensors",
        f"{stem}.safetensors",
        *TOKENIZER_FILES,
    ]


def validate(root, record):
    from .audit import audit_local
    from .mistral import local_files

    if (
        hashlib.sha256((root / record["config"]).read_bytes()).hexdigest()
        != record["config_sha256"]
    ):
        raise ValueError("checkpoint configuration differs from this catalog revision")
    if sum((root / f).stat().st_size for f in local_files(root)) != record["weight_bytes"]:
        raise ValueError("checkpoint size differs from the catalog")
    observed = audit_local(root)
    if any(
        observed[k] != record[k]
        for k in ("checked", "shards", "header_sha256", "vision_checked", "audio_checked")
        if k in record
    ):
        raise ValueError("checkpoint layout differs from the catalog")
    if record["route"] == "tts":
        from .synthesis import read_voice

        read_voice(root)
    return observed


def download(root, row):
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    mark = root / ".sonata-source"
    identity = f"{row['id']}@{row['revision']}\n"
    if any(root.iterdir()):
        if not mark.is_file() or mark.read_text(encoding="ascii") != identity:
            raise ValueError("use a new directory or the same Sonata download to resume")
    else:
        with mark.open("x", encoding="ascii") as f:
            f.write(identity)
    snapshot_download(
        repo_id=row["id"],
        revision=row["revision"],
        local_dir=root,
        allow_patterns=patterns(row),
        max_workers=4,
    )
    return validate(root, row)


def main(argv):
    p = argparse.ArgumentParser(prog="sonata fetch", description=__doc__)
    p.add_argument("checkpoint", help="full model name, with or without mistralai/")
    p.add_argument("--output", type=Path, help="new or matching download directory")
    p.add_argument(
        "--plan-only", action="store_true", help="show files and weight size without network access"
    )
    args = p.parse_args(argv)
    try:
        row = lookup(args.checkpoint)
        path = args.output or Path("models") / row["id"].split("/")[1]
        print(
            json.dumps(
                {
                    "id": row["id"],
                    "revision": row["revision"],
                    "evidence": row["evidence"],
                    "task": row["route"],
                    "model_card": "https://huggingface.co/" + row["id"],
                    **({"weight_license": "CC BY-NC 4.0"} if row["route"] == "tts" else {}),
                    **({"target": row["target"]} if row["route"] == "draft" else {}),
                    "weight_gib": round(row["weight_bytes"] / 2**30, 3),
                    "output": str(path),
                    "allow_patterns": patterns(row),
                },
                indent=2,
            ),
            flush=True,
        )
        if not args.plan_only:
            from . import audit  # noqa: F401 - check torch before downloading

            print(json.dumps(download(path, row), indent=2))
    except ModuleNotFoundError as e:
        raise SystemExit(
            f"Missing {e.name}. Install sonata-inference[text] before downloading."
        ) from e
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        raise SystemExit(f"sonata fetch: {e}") from e
