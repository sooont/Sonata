"""Offline, teacher-forced logit and greedy parity check for a local floating-point checkpoint."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import transformers

from sonata.local import tokenize
from sonata.mistral import TextConfig, read_config
from sonata.text import TextModel


def dense_reference(params, source, dtype):
    """Consolidated Pixtral text weights paired with HF's unmodified Mistral decoder."""
    from sonata.consolidated import convert, original_name

    config = transformers.MistralConfig(**convert(params))
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = transformers.MistralForCausalLM(config)
    # These buffers are non-persistent and do not appear in the weight file.
    model.model.rotary_emb = type(model.model.rotary_emb)(config)
    state = {}
    for key in model.state_dict():
        name = original_name(key)
        weight = source[name].to(dtype)
        if name.endswith(("wq.weight", "wk.weight")):
            # Convert adjacent real/imag pairs to the split halves expected by HF.
            weight = (
                weight.view(-1, config.head_dim // 2, 2, config.hidden_size)
                .transpose(1, 2)
                .reshape_as(weight)
            )
        state[key] = weight
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def get_tokens(path, text, chat=False):
    return tokenize(path, [text], chat)[0][0]


@torch.inference_mode()
def reference(path, ids, steps, device, dtype, cache=False, attention="eager"):
    c = TextConfig(read_config(path))
    if c.original and (c.experts or c.fp8 or c.nvfp4):
        raise ValueError("reference needs an unquantized consolidated dense model or HF checkpoint")
    opts = {}
    if c.fp8:
        opts["quantization_config"] = transformers.FineGrainedFP8Config(dequantize=True)
    if not c.recurrent:
        opts["attn_implementation"] = attention
    if attention != "eager" and (c.recurrent or c.original):
        raise ValueError("use an HF transformer checkpoint for SDPA comparison")
    cls = (
        transformers.AutoModelForImageTextToText if c.wrapped else transformers.AutoModelForCausalLM
    )
    if c.original:
        from sonata.text_weights import checkpoint

        with checkpoint(path) as source:
            net = dense_reference(read_config(path), source, dtype)
    else:
        net = cls.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=dtype,
            **opts,
        ).eval()
    if c.wrapped:
        # Avoid allocating the unused vision model on the target.
        net.model.language_model.to(device)
        net.lm_head.to(device)
    else:
        net.to(device)
    tokens = []
    rows = []
    past = None
    for _ in range(steps):
        x = torch.tensor([tokens[-1:] if past is not None else ids + tokens], device=device)
        reply = net(input_ids=x, past_key_values=past, use_cache=cache, logits_to_keep=1)
        if cache:
            past = reply.past_key_values
        out = reply.logits[0, -1].float()
        rows.append(out.cpu())
        tokens.append(int(out.argmax()))
    return (
        tokens,
        torch.stack(rows),
        {
            "reference_embedding_dtype": str(net.get_input_embeddings().weight.dtype).split(".")[
                -1
            ],
            "reference_head_dtype": str(net.get_output_embeddings().weight.dtype).split(".")[-1],
        },
    )


@torch.inference_mode()
def compare(args):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    dtype = getattr(torch, args.dtype)
    ids = get_tokens(args.path, args.prompt, args.chat)
    start = time.perf_counter()
    tokens, expected, precision = reference(
        args.path,
        ids,
        args.steps,
        args.reference,
        dtype,
        args.reference_cache,
        args.reference_attention,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("reference finished", len(ids), tokens, round(time.perf_counter() - start, 2), flush=True)
    net = TextModel.load(
        args.path,
        devices=args.devices.split(","),
        counts=args.layers,
        dtype=dtype,
        expert_cache_mib=args.expert_cache_mib,
        cpu_experts=args.cpu_experts,
        mla_scale=args.mla_scale,
    )
    cache = net.cache()
    x = ids
    rows = []
    for token in tokens:
        for off in range(0, len(x), args.chunk):
            out = net.forward(x[off : off + args.chunk], cache, last_only=True)
        rows.append(out[0].float().cpu())
        x = [token]
    actual = torch.stack(rows)
    generated = net.generate(ids, max_new_tokens=args.steps, chunk_size=args.chunk)
    delta = (expected - actual).abs()
    tv = (expected.softmax(-1) - actual.softmax(-1)).abs().sum(-1) * 0.5
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("non-finite logits")
    r = {
        "cpu_experts": args.cpu_experts,
        "decoder": net.config.family,
        "expert_cache": net.expert_stats(),
        "weights": net.config.describe()["weights"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dtype": args.dtype,
        **precision,
        "reference": args.reference,
        "reference_attention": args.reference_attention,
        "math_only": args.math_only,
        "reference_cache": args.reference_cache,
        "chat": args.chat,
        "mla_scale": args.mla_scale,
        "devices": args.devices,
        "layers": [len(span) for _, span in net.stages],
        "input_ids": ids,
        "reference_ids": tokens,
        "sonata_ids": generated,
        "chunk": args.chunk,
        "teacher_forced_top1": int((actual.argmax(-1) == expected.argmax(-1)).sum()),
        "steps": len(tokens),
        "vocab": actual.shape[1],
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "max_tv": float(tv.max()),
        "greedy_equal": tokens == generated,
    }
    net.close()
    print(json.dumps(r, allow_nan=False), flush=True)
    if args.output:
        args.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not r["greedy_equal"] or r["teacher_forced_top1"] != args.steps:
        raise SystemExit("greedy outputs diverged")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--reference-cache", action="store_true")
    p.add_argument("--reference-attention", choices=["eager", "sdpa"], default="eager")
    p.add_argument(
        "--math-only",
        action="store_true",
        help="use the math SDPA backend on both sides during this diagnostic",
    )
    p.add_argument("--chat", action="store_true")
    p.add_argument(
        "--mla-scale",
        choices=["base", "yarn"],
        help="Mistral 4 attention scaling. Base (default) for Transformers 5.7, yarn for 5.27.1.",
    )
    p.add_argument("--devices", default="cpu")
    p.add_argument("--reference", default="cpu")
    p.add_argument("--layers", nargs="+", type=int)
    p.add_argument("--expert-cache-mib", type=int)
    p.add_argument("--cpu-experts", choices=["float32", "bfloat16", "packed", "bf16-fma"])
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.math_only:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.MATH):
            compare(args)
    else:
        compare(args)
