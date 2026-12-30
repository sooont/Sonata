"""Compare cold expert policies with fixed-width inputs on one CUDA device.

Each of four tokens selects ten experts. Generate the same masks for all
policies, rotate the presentation order and time only graph replay. All
candidates are checked against the resident output at every replay.
"""

import argparse
import json
import math
import os
import statistics
from pathlib import Path

import numpy as np
import torch
from cuda_exec import Bank, CUDAExperts
from source import require

SHAPES = ((0, 0), (1, 1), (2, 2), (4, 1), (4, 4), (8, 2), (8, 8), (40, 40))
POLICIES = ("resident", "stage", "prefetch", "overlap")


def pattern(rng, missing, unique, n=4, top=10):
    """Make rows without duplicates, varying reuse only across requests."""
    require(
        0 <= missing <= n * top
        and 0 <= unique <= missing
        and ((missing == unique) or (missing == n * unique)),
        "unsupported mask",
    )
    result = rng.choice(384, size=(n, top), replace=False).astype(np.int32)
    ids = rng.choice(np.arange(384, 512), size=unique, replace=False)
    for j in range(missing):
        result[j % n, j // n] = ids[j if missing == unique else j // n]
    for row in result:
        rng.shuffle(row)
    rng.shuffle(result)
    return result


def statistics_us(samples):
    return {
        "median_us": statistics.median(samples),
        "p95_us": sorted(samples)[math.ceil(len(samples) * 0.95) - 1],
        "samples_us": samples,
    }


@torch.inference_mode()
def run(o):
    os.umask(0o077)
    require(8 <= o.repeats <= 256 and not o.output.exists(), "invalid trial configuration")
    dev = torch.device("cuda", o.device)
    torch.cuda.set_device(dev)
    torch.manual_seed(103)
    rng = np.random.default_rng(232)
    full = Bank(o.archive, o.block, dev)
    part = Bank(o.archive, o.block, dev, np.arange(384))
    part.map_cold(o.library)
    for bank in (full, part):
        bank.repack_lanes(o.library)
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    queues = []
    graphs = {}
    cases = []
    with torch.cuda.stream(stream):
        x = torch.randn(4, 768, device=dev)
        factors = torch.softmax(torch.randn(4, 10, device=dev), -1)
        ids = torch.arange(40, device=dev, dtype=torch.int32).view(4, 10)
        for name in POLICIES:
            q = CUDAExperts(o.library, dev, max_tokens=4)
            queues.append(q)
            q.wide_rows = True
            q.prefetch = name == "prefetch"
            q.overlap_cold = name == "overlap"
            bank = full if name == "resident" else part
            for _ in range(3):
                q.project(bank, x, ids, factors)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                out = q.project(bank, x, ids, factors)
            graphs[name] = g, out
        for missing, unique in SHAPES:
            masks = np.stack([pattern(rng, missing, unique) for _ in range(o.repeats)])
            data = torch.from_numpy(masks).to(dev)
            records = {}
            # Copy the outputs before graph storage is reused. Each policy
            # sees every mask once and a different shift of the same order.
            expected = torch.empty((o.repeats, 4, 768), device=dev)
            for j in range(o.repeats):
                ids.copy_(data[j])
                graphs["resident"][0].replay()
                expected[j].copy_(graphs["resident"][1])
            require(torch.isfinite(expected).all().item(), "non-finite reference")
            test = torch.empty_like(expected)
            for name in POLICIES:
                graph, output = graphs[name]
                order = rng.permutation(o.repeats).tolist()
                for j in order[:5]:
                    ids.copy_(data[j])
                    graph.replay()
                times = []
                for j in order:
                    before = torch.cuda.Event(enable_timing=True)
                    after = torch.cuda.Event(enable_timing=True)
                    ids.copy_(data[j])
                    before.record(stream)
                    graph.replay()
                    after.record(stream)
                    test[j].copy_(output)
                    times.append((before, after))
                stream.synchronize()
                require(torch.equal(expected, test), f"output changed in {name}")
                samples = [round(a.elapsed_time(b) * 1000, 3) for a, b in times]
                records[name] = statistics_us(samples)
            print(
                missing, unique, [round(records[k]["median_us"], 1) for k in POLICIES], flush=True
            )
            cases.append(
                {
                    "misses": missing,
                    "distinct": unique,
                    "equal": True,
                    "timings": records,
                }
            )
    for q in queues:
        q.close()
    result = {
        "format": "sonata.cold.v1",
        "block": o.block,
        "repeats": o.repeats,
        "batch": 4,
        "top": 10,
        "cases": cases,
    }
    with o.output.open("x", encoding="utf-8", newline="\n") as f:
        print(json.dumps(result, allow_nan=False), file=f)
    print("verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--block", type=int, default=7)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--repeats", type=int, default=48)
    run(p.parse_args())
