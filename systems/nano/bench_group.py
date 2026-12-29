"""Numerical and timing check for grouped IQ2 expert dispatch on one GPU.

Use a single real bank and synthetic routing ids. The output is a kernel
measurement, independent of tokenizer or HTTP behavior.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from cuda_exec import Bank, CUDAExperts
from source import require


def routing(n, k, mode, device):
    if mode == "same":
        return torch.arange(k, device=device, dtype=torch.int32)[None].repeat(n, 1)
    if mode == "spread":
        return (torch.arange(n * k, device=device, dtype=torch.int32) % 512).view(n, k)
    if mode == "invalid":
        invalid = torch.randint(-1, 515, (n, k), device=device, dtype=torch.int32)
        invalid[0, :3] = torch.tensor([-1, 512, 513], device=device)
        return invalid
    size = 512 if mode == "random" else 64
    return torch.rand((n, size), device=device).topk(k, 1).indices.int().contiguous()


@torch.inference_mode()
def trial(bank, op, n, k, mode, runs):
    device = op.device
    ids = routing(n, k, mode, device)
    x = torch.randn(n, 768, device=device)
    coef = torch.randn(n, k, device=device).softmax(-1)
    a, b = torch.empty_like(x), torch.empty_like(x)
    times = [[], []]
    for rep in range(runs + 1):
        for j in (rep % 2, 1 - rep % 2):
            op.group_prefill = bool(j)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            op.project(bank, x, ids, coef, out=(a, b)[j])
            end.record()
            end.synchronize()
            if rep:
                times[j].append(start.elapsed_time(end))
    require(torch.equal(a, b) and torch.isfinite(a).all().item(), "grouped output changed")
    return {
        "tokens": n,
        "sha256": hashlib.sha256(a.cpu().numpy().tobytes()).hexdigest(),
        "top": k,
        "mode": mode,
        "baseline_ms": statistics.median(times[0]),
        "grouped_ms": statistics.median(times[1]),
    }


@torch.inference_mode()
def run(o):
    require(1 <= o.runs <= 100 and not o.result.exists(), "invalid repeats or output")
    device = torch.device("cuda", o.device)
    torch.cuda.set_device(device)
    torch.manual_seed(173)
    stream = torch.cuda.Stream(device)
    data = []
    with torch.cuda.stream(stream):
        bank = Bank(o.archive, o.block, device, check=not o.trust_verified_files)
        op = CUDAExperts(o.library, device, 512)
        for lanes in (False, True):
            j = 0
            torch.manual_seed(173)
            if lanes:
                bank.repack_lanes(o.library)
            print("lanes", lanes, flush=True)
            for n, k, modes in [
                (1, 10, ["same"]),
                (4, 10, ["random", "skew"]),
                (31, 10, ["random"]),
                (32, 1, ["same"]),
                (33, 7, ["invalid", "random"]),
                (77, 10, ["spread", "random", "skew"]),
                (128, 10, ["spread", "random", "skew", "same"]),
                (257, 10, ["invalid", "random"]),
                (512, 10, ["random", "skew"]),
            ]:
                for mode in modes:
                    r = trial(bank, op, n, k, mode, o.runs)
                    print(
                        n,
                        k,
                        mode,
                        round(r["baseline_ms"], 3),
                        round(r["grouped_ms"], 3),
                        round(r["baseline_ms"] / r["grouped_ms"], 2),
                        flush=True,
                    )
                    if lanes:
                        ref = data[j]
                        require(
                            r["sha256"] == ref["sha256"]
                            and r["mode"] == ref["mode"]
                            and r["tokens"] == ref["tokens"]
                            and r["top"] == ref["top"],
                            "lane permutation changed the result",
                        )
                        ref.update(lanes_ms=r["baseline_ms"], both_ms=r["grouped_ms"])
                    else:
                        data.append(r)
                    j += 1
    with o.result.open("x", encoding="utf-8") as f:
        print(
            json.dumps(
                {"bank": o.block, "runs": o.runs, "seed": 173, "rows": data}, allow_nan=False
            ),
            file=f,
        )
    print("checked", len(data), "cases")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--block", type=int, default=3)
    p.add_argument("--runs", type=int, default=9)
    p.add_argument("--trust-verified-files", action="store_true")
    run(p.parse_args())
