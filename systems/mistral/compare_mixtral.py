"""Score recorded Mixtral completions against one streamed BF16 Transformers forward.

No model code is loaded. Each layer is populated from local tensor files at
entry and released at exit. All histories are padded on the right, so future
padding cannot affect the recorded causal scores.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers as hf

from sonata.mistral import read_config
from sonata.text_weights import checkpoint


def copy_tensor(src, dest, key):
    if key in src:
        value = src[key]
    elif key.endswith("mlp.gate.weight"):
        value = src[key.replace("mlp.gate.", "block_sparse_moe.gate.")]
    else:
        raise KeyError(key)
    if value.shape != dest.shape:
        raise ValueError(key + " shape")
    dest.copy_(value)


def fill(src, layer, prefix):
    for k, dest in layer.named_parameters():
        key = prefix + k
        if key in src or not k.startswith("mlp.experts."):
            copy_tensor(src, dest, key)
            continue
        for i, buf in enumerate(dest):
            name = prefix + f"block_sparse_moe.experts.{i}."
            if k == "mlp.experts.gate_up_proj":
                a, b = buf.chunk(2)
                copy_tensor(src, a, name + "w1.weight")
                copy_tensor(src, b, name + "w3.weight")
            elif k == "mlp.experts.down_proj":
                copy_tensor(src, buf, name + "w2.weight")
            else:
                raise KeyError(key)


@torch.inference_mode()
def reference(cfg, src, rows, device, dtype):
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = hf.MixtralForCausalLM(cfg).eval().to(dtype=dtype)
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(device=device)

    def attach(block, prefix):
        def load(module, args):
            module.to_empty(device=device)
            fill(src, module, prefix)
            if prefix.startswith("model.layers."):
                print("reference", prefix, flush=True)

        def release(module, args, output):
            module.to_empty(device="meta")

        block.register_forward_pre_hook(load)
        block.register_forward_hook(release)

    for i, layer in enumerate(model.model.layers):
        attach(layer, f"model.layers.{i}.")
    attach(model.model.embed_tokens, "model.embed_tokens.")
    attach(model.model.norm, "model.norm.")
    attach(model.lm_head, "lm_head.")
    width = max(map(len, rows))
    ids = torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device)
    return model(ids, use_cache=False).logits.cpu().float()


@torch.inference_mode()
def synthetic():
    if __package__:
        from .check_parity import legacy_mixtral
        from .check_parity import reference as example
    else:
        from check_parity import legacy_mixtral
        from check_parity import reference as example

    torch.manual_seed(135)
    original = example("Mixtral")
    rows = [[12, 9, 83, 31, 17], [4, 27, 96, 69, 3, 23, 20]]
    for data in [original.state_dict(), legacy_mixtral(original.state_dict())]:
        result = reference(original.config, data, rows, "cpu", torch.float32)
        for i, row in enumerate(rows):
            expected = original(torch.tensor([row]), use_cache=False).logits[0]
            torch.testing.assert_close(result[i, : len(row)], expected, atol=1e-5, rtol=1e-5)
    print("packed and legacy checkpoint layouts OK")


def histories(files):
    for file in files:
        r = json.loads(file.read_bytes())
        if r["decoder"] != "mixtral":
            raise ValueError("Supply Mixtral probe JSON files")
        for i, run in enumerate(r["runs"]):
            prompt = r["input_ids"]
            out = run["sonata_ids"]
            if not prompt or not out:
                raise ValueError("Empty history")
            yield f"{file.stem}-{i}", prompt, out


def main(a):
    torch.set_num_threads(a.threads)
    if not a.checkpoint:
        return synthetic()
    cfg = read_config(a.checkpoint)
    if cfg["model_type"] != "mixtral" or cfg.get("quantization_config"):
        raise ValueError("Need a floating-point Mixtral checkpoint")
    batch = list(histories(a.probes))
    if not batch or not a.output:
        raise ValueError("Specify --probes and --output")
    inputs = [p + out[:-1] for _, p, out in batch]
    if max(map(len, inputs)) > cfg["max_position_embeddings"]:
        raise ValueError("Prompt plus completion exceeds context")
    t = time.perf_counter()
    with checkpoint(a.checkpoint) as src:
        reference_scores = reference(hf.MixtralConfig(**cfg), src, inputs, a.device, torch.bfloat16)
    report = {
        "torch": torch.__version__,
        "transformers": hf.__version__,
        "device": a.device,
        "dtype": "bfloat16",
        "elapsed_s": time.perf_counter() - t,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(a.device)
        if a.device.startswith("cuda")
        else None,
        "runs": [],
    }
    for row, (tag, ids, out) in zip(reference_scores, batch, strict=True):
        scores = row[len(ids) - 1 : len(ids) - 1 + len(out)]
        if not scores.isfinite().all():
            raise ValueError("invalid reference")
        expected = scores.argmax(-1).tolist()
        stat = {
            "source": tag,
            "input_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "teacher_forced_ids": expected,
            "candidate": out,
            "same": sum(x == y for x, y in zip(expected, out, strict=True)),
            "mean_nll": float(torch.nn.functional.cross_entropy(scores, torch.tensor(out))),
        }
        print(tag, stat["same"], "/", len(out), flush=True)
        report["runs"].append(stat)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, nargs="?")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--probes", type=Path, nargs="+")
    p.add_argument("--output", type=Path)
    main(p.parse_args())
