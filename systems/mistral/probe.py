"""Smoke test a local checkpoint. Report greedy token IDs, cache traffic and elapsed time."""

import argparse
import json
import time
from pathlib import Path

import torch

from sonata.local import tokenize
from sonata.mistral import TextConfig, read_config
from sonata.text import TextModel
from sonata.text_plan import choose


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    c = TextConfig(read_config(a.path)).with_latent_kv(a.latent_kv).with_mla_scale(a.mla_scale)
    inputs, stops, decoder = tokenize(a.path, [a.prompt], a.chat)
    ids = inputs[0]
    dtype, parts = choose(
        c,
        a.devices,
        a.dtype,
        a.layers,
        len(ids) + a.steps,
        a.w4,
        a.expert_cache_mib,
        a.cpu_experts,
        hot_experts=a.hot_experts,
    )
    devices = [s.device for s in parts]
    counts = [s.end - s.begin for s in parts]
    r = {
        "decoder": c.family,
        "latent_kv": a.latent_kv,
        "mla_scale": (a.mla_scale or "base") if c.family == "mistral4" and not c.indexed else None,
        "layers": counts,
        "devices": devices,
        "weights": c.describe()["weights"],
        "torch": torch.__version__,
        "dtype": a.dtype,
        "threads": a.threads,
        "chat": a.chat,
        "steps": a.steps,
        "expert_cache_mib": a.expert_cache_mib,
        "cpu_experts": a.cpu_experts,
        "hot_experts": a.hot_experts,
        "w4": a.w4,
        "fast_prefill": a.fast_prefill,
        "routed_w4": a.routed_w4,
        "plan_bytes": [s.bytes for s in parts],
        "input_ids": ids,
        "runs": [],
    }
    print("loading", r, flush=True)
    start = time.perf_counter()
    net = TextModel.load(
        a.path,
        devices=devices,
        counts=counts,
        dtype=dtype,
        expert_cache_mib=a.expert_cache_mib,
        cpu_experts=a.cpu_experts,
        hot_experts=a.hot_experts,
        w4=a.w4,
        fast_prefill=a.fast_prefill,
        routed_w4=a.routed_w4,
        latent_kv=a.latent_kv,
        mla_scale=a.mla_scale,
    )
    for d in devices:
        if d.startswith("cuda"):
            torch.cuda.synchronize(d)
    r["load_s"] = time.perf_counter() - start
    print("loaded", r["load_s"], flush=True)
    try:
        for chunk in a.chunks:
            times = []

            begin = time.perf_counter()

            def stamp(_, token, times=times, begin=begin):
                times.append(time.perf_counter() - begin)
                if len(times) == 1 or len(times) % 4 == 0:
                    print("step", len(times), times[-1], flush=True)

            tokens = net.generate(
                ids, max_new_tokens=a.steps, chunk_size=chunk, stop=stops, on_token=stamp
            )
            out = decoder.decode(tokens, skip_special_tokens=True)
            print("output", repr(out)[:196], flush=True)
            r["runs"].append(
                {
                    "chunk": chunk,
                    "sonata_ids": tokens,
                    "seconds": times,
                    "characters": len(out),
                    "ended": tokens[-1] in stops,
                    "expert_cache": net.expert_stats(),
                    "hot_stats": net.hot_stats(),
                }
            )
            r["peak_cuda_bytes"] = {
                device: torch.cuda.max_memory_allocated(device)
                for device in devices
                if device.startswith("cuda")
            }
            a.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n", encoding="utf8")
    finally:
        net.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--chat", action="store_true")
    p.add_argument("--latent-kv", action="store_true")
    p.add_argument(
        "--mla-scale",
        choices=["base", "yarn"],
        help="Mistral 4 attention scaling. Base (default) for Transformers 5.7, yarn for 5.27.1.",
    )
    p.add_argument("--devices", default="auto")
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--chunks", type=int, nargs="+", default=[128])
    p.add_argument(
        "--hot-experts",
        type=int,
        default=0,
        metavar="N",
        help="with CPU experts, keep up to N frequent experts per CUDA layer after first use",
    )
    p.add_argument("--expert-cache-mib", type=int)
    p.add_argument("--w4", type=int, choices=(32, 64, 128, 256), default=0)
    p.add_argument("--routed-w4", action="store_true")
    p.add_argument("--fast-prefill", action="store_true")
    p.add_argument("--cpu-experts", choices=["float32", "bfloat16", "packed", "bf16-fma"])
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
