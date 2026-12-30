"""Offline greedy transcript comparison on a local, non-musical speech sample."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers

from sonata.mistral import read_config
from sonata.speech import prompt, transcribe


def decode(vocab, tokens):
    return vocab.raw.decode([x for x in tokens if x != vocab.eos])


@torch.inference_mode()
def compare(a):
    root = a.checkpoint
    cfg = read_config(root)
    realtime = cfg["model_type"] == "voxtral_realtime"
    kw = {}
    torch.set_num_threads(a.threads)
    if realtime:
        from transformers import VoxtralRealtimeForConditionalGeneration as Reference

        from sonata.realtime import realtime_prompt

        ids, mel, vocab, delay = realtime_prompt(root, a.audio)
        kw["num_delay_tokens"] = delay
    else:
        from transformers import VoxtralForConditionalGeneration as Reference

        ids, mel, vocab = prompt(root, a.audio, a.language)
    info = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model_type": cfg["model_type"],
        "sample_sha256": hashlib.sha256(a.audio.read_bytes()).hexdigest(),
        "prompt_length": len(ids),
        "features": list(mel.shape),
        "threads": a.threads,
        "chunk": a.chunk,
        "steps": a.max_new_tokens,
    }
    print("prompt", info, flush=True)
    start = time.perf_counter()
    result = transcribe(a, include_ids=True)
    info["sonata_load_and_run_s"] = time.perf_counter() - start
    actual = result.pop("token_ids")
    info["sonata_ids"] = actual
    info["sonata"] = result
    print("Sonata", result, flush=True)
    if a.output:
        a.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8")
    gc.collect()
    start = time.perf_counter()
    reference = Reference.from_pretrained(
        str(root),
        local_files_only=True,
        dtype=torch.float32,
        use_safetensors=True,
        attn_implementation="sdpa",
    ).eval()
    inputs = torch.tensor([ids])
    expected = reference.generate(
        input_ids=inputs,
        input_features=mel,
        attention_mask=torch.ones_like(inputs),
        do_sample=False,
        max_new_tokens=a.max_new_tokens,
        use_cache=True,
        pad_token_id=vocab.eos,
        eos_token_id=vocab.eos,
        **kw,
    )[0, len(ids) :].tolist()
    info["reference_load_and_run_s"] = time.perf_counter() - start
    info.update(
        reference_ids=expected,
        reference_text=decode(vocab, expected),
        same_text=decode(vocab, expected) == result["text"],
        same_ids=actual == expected,
    )
    print("Transformers", repr(info["reference_text"]), "IDs equal", actual == expected, flush=True)
    if a.output:
        a.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8")
    if actual != expected:
        raise SystemExit("Transcript IDs diverged. Inspect the two token sequences in --output.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--language")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--devices", default="cpu")
    parser.set_defaults(dtype="float32", w4=0, layers=None)
    compare(parser.parse_args())
