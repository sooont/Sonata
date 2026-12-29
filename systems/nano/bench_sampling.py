"""Exercise accelerated nucleus selection without loading weights."""

import argparse
import ctypes as ct
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from sampling import Nucleus


def jobs(width, p):
    return [
        SimpleNamespace(seed=i * 73 + 7, generator=None, top_p=p, temperature=0.45)
        for i in range(width)
    ]


@torch.inference_mode()
def run(library, device):
    lib = ct.CDLL(str(library.resolve()))
    gen = torch.Generator(device=device).manual_seed(1567)
    checked = accepted = 0
    for width in (1, 2, 3, 4):
        control = Nucleus()
        test = Nucleus(library=lib)
        for p in (0.01, 0.8, 0.95, 1.0):
            a, b = jobs(width, p), jobs(width, p)
            for j in range(10):
                logits = torch.randn((width, 262144), device=device, generator=gen)
                logits *= (0.25, 2.5, 4, 6)[j % 4]
                if j == 4:
                    logits.fill_(0)
                if j == 5:
                    logits[:, :4] = 250
                if j == 6:
                    logits[:, :700] = 250
                if j == 7:
                    logits[:, 2049] = 250
                expected = control(logits, a)
                actual = test(logits, b)
                if actual != expected:
                    raise ValueError((width, p, j, expected, actual))
                checked += width
        accepted += test.filter.hits
    print("matching draws", checked, "fast batches", accepted, flush=True)
    records = []
    for width in (1, 2, 4):
        y = torch.randn((width, 262144), device=device, generator=gen) * 3
        for index in (0, 1, 1, 0):
            sampler = Nucleus(library=lib if index else None)
            requests = jobs(width, 0.95)
            for _ in range(4):
                sampler(y, requests)
            obs = []
            for _ in range(64):
                t = time.perf_counter_ns()
                sampler(y, requests)
                obs.append((time.perf_counter_ns() - t) / 1e3)
            records.append(
                [
                    width,
                    index,
                    round(statistics.median(obs), 2),
                    sampler.filter.hits if index else None,
                ]
            )
    print(json.dumps(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.library, args.device)
