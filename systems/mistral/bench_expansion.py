"""Compare captured W4 prefill with and without retaining expanded matrices on a GPU."""

import argparse
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from bench import PROMPTS

from sonata.local import tokenize
from sonata.slots import Slots
from sonata.text import TextModel
from sonata.w4 import retain_expansions


def repeat_ids(prompt, n):
    return (prompt * ((n + len(prompt) - 1) // len(prompt)))[:n]


def measure(runner, pair, repeat, device):
    for _ in range(3):
        runner.start_all(pair)
    torch.cuda.synchronize(device)
    times = []
    for _ in range(repeat):
        begin = time.perf_counter()
        runner.start_all(pair)
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - begin) * 1e3)
    return times


def trace(runner, pair, steps, forced=None):
    output = runner.start_all(pair)
    scores = [output.clone()]
    for i in range(1, steps):
        prev = output if forced is None else forced[i - 1]
        output = runner.step(list(enumerate(prev.argmax(-1).tolist())))
        scores.append(output.clone())
    return torch.stack(scores).cpu()


@torch.inference_mode()
def main(a):
    if a.steps < 2 or a.repeats < 3 or a.limit_mib <= 0:
        raise ValueError("invalid steps, repeats or expansion budget")
    torch.set_num_threads(4)
    torch.cuda.set_device(a.device)
    model = TextModel.load(
        a.path, devices=[a.device], dtype=torch.bfloat16, w4=128, fast_prefill=True, refine_head=128
    )
    try:
        inputs, _, _ = tokenize(a.path, PROMPTS, True)
        widths = [64, 96, 128, 256]
        fixtures = [
            [repeat_ids(inputs[i], w - 13), repeat_ids(inputs[(i + 1) % len(inputs)], w - 2)]
            for i, w in enumerate(widths)
        ]
        report = {
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(a.device),
            "steps": a.steps,
            "rows": 2,
            "repeats": a.repeats,
            "limit_mib": a.limit_mib,
            "cases": [],
        }
        targets = []
        for mode in ["temporary", "retained"]:
            if mode == "retained":
                report["expanded_bytes"] = sum(retain_expansions(model, a.limit_mib).values())
                if not 0 < report["expanded_bytes"] <= a.limit_mib * 2**20:
                    raise ValueError("expansion budget")
            torch.cuda.reset_peak_memory_stats()
            runner = Slots(model, 2, 4096, prompt_buckets=widths, split_kv=True)
            for i, (width, pair) in enumerate(zip(widths, fixtures, strict=True)):
                times = measure(runner, pair, a.repeats, a.device)
                if mode == "temporary":
                    target = trace(runner, pair, a.steps)
                    if not target.isfinite().all():
                        raise ValueError("invalid reference scores")
                    targets.append(target)
                    report["cases"].append(
                        {
                            "width": width,
                            "lengths": list(map(len, pair)),
                            "sha256": hashlib.sha256(json.dumps(pair).encode()).hexdigest(),
                        }
                    )
                else:
                    scores = trace(runner, pair, a.steps, targets[i])
                    report["cases"][i].update(
                        max_abs=float((targets[i].float() - scores.float()).abs().max()),
                        matches=int((scores.argmax(-1) == targets[i].argmax(-1)).sum()),
                    )
                    torch.testing.assert_close(scores, targets[i], rtol=0, atol=0)
                report["cases"][i][mode] = times
                print(mode, width, round(statistics.median(times), 3), flush=True)
            report[mode + "_peak"] = torch.cuda.max_memory_allocated()
            del runner
            gc.collect()
            torch.cuda.empty_cache()
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    finally:
        model.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--limit-mib", type=int, default=5120)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
