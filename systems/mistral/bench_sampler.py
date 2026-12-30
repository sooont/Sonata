"""Control random draws while timing the full CUDA sampling round trip to host IDs."""

import argparse
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from sonata.sampling import Sampler, sample


def jobs(count, mode):
    return [
        SimpleNamespace(
            generator=None,
            temperature=0.0 if mode == "mixed" and i % 2 == 0 else 0.45,
            top_p=0.95,
            seed=770 + i,
        )
        for i in range(count)
    ]


def compare(device, mode, logits, sampler, repeats):
    n = len(logits)
    left, right = jobs(n, mode), jobs(n, mode)
    current = logits.clone()
    checked = 0
    for j in range(32):
        current.copy_(logits.roll(j * 31, dims=-1))
        a = sample(current, left)
        b = sampler(current, right)
        if a != b:
            raise ValueError("draw mismatch")
        checked += n
    if any(
        a.generator.getstate() != b.generator.getstate()
        for a, b in zip(left, right, strict=True)
        if a.generator
    ):
        raise ValueError("RNG state")
    results = {"case": mode, "count": n, "same": checked, "times_us": {"plain": [], "graph": []}}
    for i in range(repeats):
        for name, fn in [("plain", sample), ("graph", sampler)][:: (-1 if i % 2 else 1)]:
            steppers = jobs(n, mode)
            for _ in range(4):
                fn(logits, steppers)
            torch.cuda.synchronize(device)
            stamp = time.perf_counter()
            for _ in range(50):
                fn(logits, steppers)
            torch.cuda.synchronize(device)
            results["times_us"][name].append((time.perf_counter() - stamp) * 1e6 / 50)
    print(
        device,
        mode,
        n,
        *[round(statistics.median(t), 2) for t in results["times_us"].values()],
        flush=True,
    )
    return results


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    torch.manual_seed(81)
    report = {
        "torch": torch.__version__,
        "hardware": torch.cuda.get_device_name(0),
        "vocab": args.vocab,
        "repeats": args.repeats,
        "runs": [],
    }
    for device in args.devices.split(","):
        for n in (2, 4):
            cached = Sampler(device, torch.bfloat16, args.vocab, n)
            for rows in [1, 2] if n == 2 else [3, 4]:
                logits = torch.randn((rows, args.vocab), device=device, dtype=torch.bfloat16)
                for tag, values in [
                    ("shortlist", logits * 7),
                    ("full", logits * 0.1),
                    ("mixed", logits * 2),
                ]:
                    outcome = compare(device, tag, values, cached, args.repeats)
                    outcome["device"] = device
                    outcome["captured"] = rows in cached.graphs
                    report["runs"].append(outcome)
            del cached
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vocab", type=int, default=131072)
    p.add_argument("--devices", default="cuda:0,cuda:1")
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
