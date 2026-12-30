"""Measure a complete Mixtral feed-forward block on identical inputs and routes."""

import argparse
import gc
import json
import statistics
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from sonata.experts import ExpertCache
from sonata.mistral import TextConfig, local_files, read_config
from sonata.text_ops import feed_forward
from sonata.text_weights import Weights


def layer_view(path, layer_id, dtype):
    cfg = TextConfig(read_config(path))
    if cfg.family != "mixtral" or not 0 <= layer_id < cfg.layers:
        raise ValueError("select a Mixtral layer")
    prefix = f"model.layers.{layer_id}."
    index = read_config(path / "model.safetensors.index.json")["weight_map"]
    allowed = set(local_files(path))
    keys = [k for k in index if k.startswith(prefix)]
    if not keys or not {index[k] for k in keys} <= allowed:
        raise ValueError("missing layer or invalid shards")
    with ExitStack() as stack:
        handles = {
            f: stack.enter_context(safe_open(str(path / f), framework="pt", device="cpu"))
            for f in sorted({index[k] for k in keys})
        }
        data = {k: handles[index[k]].get_tensor(k) for k in keys}
    # Identify the HF namespace. No embedding or other layer is used in this test.
    data["model.embed_tokens.weight"] = torch.empty(0)
    return cfg, Weights(data, cfg, dtype)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(args.threads)
    dtype = torch.bfloat16
    device = torch.device(args.device)
    c, weights = layer_view(args.path, args.layer, dtype)
    unit = 3 * c.dim * c.expert_width * 2
    gen = torch.Generator().manual_seed(317)
    inputs = [
        torch.randn(args.rows, c.dim, generator=gen).to(device=device, dtype=dtype)
        for _ in range(args.repeats)
    ]
    inputs += inputs[:2]
    reference = []
    runs = []
    for cap in (None, 2, 4, c.experts, *args.host):
        host = cap if isinstance(cap, str) else None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        pool = ExpertCache(device, dtype, cap) if cap and not host else None
        w = weights.layer(args.layer, device, pool, host)
        routes = [
            (x @ w["gate"].T).float().softmax(-1).topk(c.top, -1).indices.tolist() for x in inputs
        ]
        feed_forward(c, w, inputs[0])
        torch.cuda.synchronize(device)
        warm = pool.stats() if pool else {}
        timings = []
        max_abs = 0.0
        squared = power = 0.0
        for i, x in enumerate(inputs):
            t = time.perf_counter()
            result = feed_forward(c, w, x)
            torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - t) * 1000)
            y = result.float().cpu()
            if not torch.isfinite(y).all():
                raise ValueError("non-finite expert value")
            if cap is None:
                reference.append(y)
            else:
                max_abs = max(max_abs, float((y - reference[i]).abs().max()))
                squared += float((y - reference[i]).square().sum())
                power += float(reference[i].square().sum())
                if not host:
                    torch.testing.assert_close(y, reference[i], atol=0, rtol=0)
        cache = pool.stats() if pool else {}
        if pool:
            if cache["resident"] > cap:
                raise AssertionError("cache exceeded capacity")
            pool.close()
        row = {
            "slots": cap,
            "relative_l2": (squared / power) ** 0.5 if power else 0.0,
            "times_ms": timings,
            "median_ms": statistics.median(timings),
            "peak_mib": (torch.cuda.max_memory_allocated(device) - before) / 2**20,
            "max_abs": max_abs,
            "cold_start": warm,
            "end": cache,
        }
        print(cap, row["median_ms"], row["peak_mib"], max_abs, cache, flush=True)
        runs.append(row)
        del w, result, pool
    doc = {
        "layer": args.layer,
        "threads": args.threads,
        "rows": args.rows,
        "seed": 317,
        "trials": len(inputs),
        "expert_mib": unit / 2**20,
        "routes": routes,
        "torch": torch.__version__,
        "measurements": runs,
    }
    args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--layer", type=int, default=24)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--host", choices=["float32", "bfloat16"], nargs="+", default=[])
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
