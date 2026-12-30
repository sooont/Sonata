"""Measure post-load, concurrent greedy generation. Stop on EOS unless --fixed is requested."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from sonata.local import tokenize
from sonata.text import TextModel

PROMPTS = [
    "用三条简短建议解释怎样避免重复读取同一份文件。",
    "Write a short Python function to count the unique words in a line of text.",
    "Explain in plain language how a battery stores energy. Give an example.",
    "在保留原意的前提下，改写这段话，让它更自然。周五下午我们将在会议室讨论新的研发计划，请大家准时到场。",
]


def trial(net, inputs, stop, args):
    times = [[] for _ in inputs]
    start = time.perf_counter()

    def on_token(i, _):
        times[i].append(time.perf_counter() - start)

    result = net.generate_many(
        inputs, stop=() if args.fixed else stop, max_new_tokens=args.tokens, on_token=on_token
    )
    elapsed = time.perf_counter() - start
    rows = []
    for ids, stamps in zip(result, times, strict=True):
        rows.append(
            {
                "tokens": len(ids),
                "ttft": stamps[0],
                "elapsed": stamps[-1],
                "tps": len(ids) / stamps[-1],
                "eos": ids[-1] in stop,
                "decode": (len(ids) - 1) / (stamps[-1] - stamps[0]) if len(ids) > 1 else None,
                "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            }
        )
    return {"rows": rows, "elapsed": elapsed, "total_tps": sum(len(r) for r in result) / elapsed}


def main(args):
    torch.set_num_threads(args.threads)
    inputs, stops, _tok = tokenize(args.path, PROMPTS, args.chat)
    devices = args.devices.split(",")
    if args.execution == "replicas":
        if args.expert_cache_mib is not None:
            raise ValueError("expert caching needs the queued or batch runner")
        from sonata.replicas import Replicas

        runner = Replicas.load(
            args.path,
            devices,
            getattr(torch, args.dtype),
            len(inputs),
            max(map(len, inputs)) + args.tokens - 1,
            w4=args.w4,
            fast_prefill=args.fast_prefill,
        )
        layer_counts = [runner.config.layers] * len(devices)
    else:
        net = TextModel.load(
            args.path,
            devices=devices,
            counts=args.layers,
            dtype=getattr(torch, args.dtype),
            w4=args.w4,
            expert_cache_mib=args.expert_cache_mib,
            cpu_experts=args.cpu_experts,
            fast_prefill=args.fast_prefill,
        )
        layer_counts = [len(span) for _, span in net.stages]
        if args.execution != "queued":
            from sonata.batch import TextBatch

            runner = TextBatch(
                net,
                len(inputs),
                max(map(len, inputs)) + args.tokens - 1,
                capture=args.execution == "graph",
            )
        else:
            runner = net
    print("loaded", runner.config.family, flush=True)
    runner.generate_many(inputs, stop=stops, max_new_tokens=min(3, args.tokens))
    runs = []
    for _ in range(args.runs):
        r = trial(runner, inputs, stops, args)
        runs.append(r)
        print(
            [round(x["tps"], 2) for x in r["rows"]],
            [x["tokens"] for x in r["rows"]],
            round(r["total_tps"], 2),
            flush=True,
        )
    doc = {
        "cpu_experts": args.cpu_experts,
        "decoder": runner.config.family,
        "torch": torch.__version__,
        "input_lengths": list(map(len, inputs)),
        "input_sha256": hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
        "execution": args.execution,
        "fixed": args.fixed,
        "chat": args.chat,
        "limit": args.tokens,
        "threads": args.threads,
        "devices": args.devices,
        "layers": layer_counts,
        "dtype": args.dtype,
        "w4": args.w4,
        "fast_prefill": args.fast_prefill,
        "expert_cache_mib": args.expert_cache_mib,
        "expert_cache": net.expert_stats() if args.execution != "replicas" else [],
        "weight_allocated_mib": [
            round(torch.cuda.memory_allocated(i) / 2**20, 2)
            for i in range(torch.cuda.device_count())
        ],
        "runs": runs,
    }
    if args.execution != "replicas":
        net.close()
    args.output.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--chat", action="store_true")
    p.add_argument("--w4", type=int, default=0)
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument(
        "--execution", choices=["queued", "batch", "graph", "replicas"], default="queued"
    )
    p.add_argument("--runs", type=int, default=3)
    p.add_argument(
        "--fast-prefill", action="store_true", help="optional CUDA W4 prompt kernels (Triton)"
    )
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--devices", default="cpu")
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--expert-cache-mib", type=int)
    p.add_argument("--cpu-experts", choices=["float32", "bfloat16", "packed", "bf16-fma"])
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32", "float16"])
    main(p.parse_args())
