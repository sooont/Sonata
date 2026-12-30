"""Evaluate a vocabulary projection against BF16 scores on fixed hidden states."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from bench import PROMPTS
from torch.nn import functional as F

from sonata.local import tokenize
from sonata.text import TextModel
from sonata.w4 import Packed, refine


def elapsed(fn, x, repeat):
    samples = []
    stream = torch.cuda.Stream(device=x.device)
    stream.wait_stream(torch.cuda.current_stream(x.device))
    with torch.cuda.stream(stream):
        for _ in range(4):
            fn(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = fn(x)
        for _ in range(3):
            graph.replay()
        for _ in range(repeat):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(20):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / 20)
    torch.cuda.current_stream(x.device).wait_stream(stream)
    torch.testing.assert_close(y, fn(x), rtol=0, atol=0)
    return samples


def assess(fn, x, target, batch, repeat):
    times = elapsed(fn, x[:batch], repeat)
    logits = torch.cat([fn(a) for a in x.split(batch)]).float()
    p, q = logits.softmax(-1), target.softmax(-1)
    tv = (p - q).abs().sum(-1) / 2
    if not torch.isfinite(logits).all():
        raise ValueError("invalid readout")
    return {
        "rows": len(logits),
        "times_ms": times,
        "median_ms": statistics.median(times),
        "same": int((target.argmax(-1) == logits.argmax(-1)).sum()),
        "mean_tv": float(tv.mean()),
        "max_tv": float(tv.max()),
    }


@torch.inference_mode()
def main(a):
    torch.set_num_threads(4)
    torch.cuda.set_device(a.device)
    prompts, _, _ = tokenize(a.path, PROMPTS, True)
    net = TextModel.load(a.path, devices=[a.device], dtype=torch.bfloat16, w4=128)
    states = []
    begin = time.monotonic()
    try:
        for row in prompts:
            x = row
            cache = net.cache(len(row) + a.steps)
            cache.capture_hidden = True
            for _ in range(a.steps):
                logits = net.forward(x, cache, last_only=True)
                states.append(cache.hidden[-1:].clone())
                x = [int(logits[-1].argmax())]
        x = torch.cat(states).contiguous()
        w = net.head
        print("collected", x.shape, w.shape, time.monotonic() - begin, flush=True)
        results = {
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(a.device),
            "decoder": net.config.family,
            "shape": list(w.shape),
            "steps": a.steps,
            "prompts_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
            "hidden_sha256": hashlib.sha256(
                x.view(torch.uint8).cpu().numpy().tobytes()
            ).hexdigest(),
            "runs": {},
        }

        def exact(z):
            return F.linear(z, w)

        def measure(key, fn):
            trials = {}
            for b in (1, 2):
                scores = torch.cat([exact(block) for block in x.split(b)]).float()
                truth = assess(fn, x, scores, b, a.repeats)
                trials[str(b)] = truth
                print(
                    key,
                    b,
                    round(truth["median_ms"], 4),
                    truth["same"],
                    truth["mean_tv"],
                    truth["max_tv"],
                    flush=True,
                )
            results["runs"][key] = trials
            a.output.write_text(
                json.dumps(results, allow_nan=False, indent=2) + "\n", encoding="utf-8"
            )

        measure("bf16", exact)
        for group in a.groups:
            packed = Packed(w, group)
            measure("g" + str(group), packed)
            for n in a.refine:

                def corrected(z, pack=packed, m=n):
                    return refine(z, pack(z), w, m)

                measure(f"g{group}_r{n}", corrected)
            del packed
    finally:
        net.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--groups", type=int, nargs="+", default=[32, 128])
    parser.add_argument("--refine", type=int, nargs="+", default=[32, 128])
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
