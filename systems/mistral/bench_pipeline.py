"""Compare identical four-stream histories on one set of layer-sharded weights."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
from bench import PROMPTS
from bench_routed import fault_in, synthetic, timed
from compare_batch import compare

from sonata.local import tokenize
from sonata.mistral import TextConfig, read_config
from sonata.slots import PipelineSlots, Slots
from sonata.text import TextModel


def ragged(runner, prompts):
    for i, p in enumerate(prompts):
        runner.prefill(i, p, reset=True)
    positions = [len(p) for p in prompts]
    outputs = []
    # A hidden error in the last group must not change the first group's clock.
    for invalid in ([], [(1, 21), (1, 22)], [(0, 70), (3, -1)], [(4, 1)]):
        try:
            runner.step(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid step was accepted")
        assert [c.length for c in runner.caches] == positions
    for step, order in enumerate(((3, 0, 1, 2), (2, 0), (3, 1), (0,), (3, 0, 2), (0, 1, 2, 3))):
        if step == 3:
            runner.prefill(0, prompts[1], reset=True)
            positions[0] = len(prompts[1])
        rows = runner.step([(i, i + step + 17) for i in order]).cpu()
        outputs.append(rows)
        for i in order:
            positions[i] += 1
        assert [c.length for c in runner.caches] == positions
    return torch.cat(outputs).unsqueeze(1)


@torch.inference_mode()
def main(a):
    devices = a.devices.split(",")
    if len(devices) < 2:
        raise ValueError("provide at least two CUDA devices")
    if a.path:
        ids = tokenize(a.path, PROMPTS, True)[0]
        net = TextModel.load(
            a.path,
            devices=devices,
            counts=a.layers,
            dtype=torch.bfloat16,
            w4=128,
            routed_w4=bool(TextConfig(read_config(a.path)).experts),
            fast_prefill=True,
        )
    else:
        net, ids = synthetic(devices)
    if max(map(len, ids)) + max(a.steps, 8) > a.capacity:
        raise ValueError("capacity too small for this replay")
    report = {
        "gpus": [torch.cuda.get_device_name(d) for d in devices],
        "torch": torch.__version__,
        "layers": [len(layers) for _, layers in net.stages],
        "decoder": net.config.family,
        "group_size": 128,
        "capacity": a.capacity,
        "split": a.split,
        "synthetic": not bool(a.path),
        "prompt_lengths": list(map(len, ids)),
        "input_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "steps": a.steps,
        "runs": [],
    }
    try:
        history = None
        for groups in dict.fromkeys([1, *a.groups]):
            print("capture", groups, flush=True)
            runner = (
                Slots(net, 4, a.capacity, split_kv=a.split)
                if groups == 1
                else PipelineSlots(net, 4, a.capacity, groups, split_kv=a.split)
            )
            extra = ragged(runner, ids)
            fault_in(net)
            history, scores, entry = timed(runner, ids, a.steps, history, a.repeats)
            if groups == 1:
                baseline, base_extra = scores, extra
                report["history_sha256"] = hashlib.sha256(json.dumps(history).encode()).hexdigest()
            else:
                entry.update(fixed=compare(baseline, scores), ragged=compare(base_extra, extra))
            entry.update(
                groups=groups,
                peak_mib=[torch.cuda.max_memory_allocated(d) / 2**20 for d in devices],
            )
            report["runs"].append(entry)
            a.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
            )
            print(
                groups,
                round(entry["median"], 3),
                [
                    (k, len(entry[k]["changes"]), entry[k]["max_tv"])
                    for k in ("fixed", "ragged")
                    if k in entry
                ],
                flush=True,
            )
            del runner
            gc.collect()
    finally:
        net.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", nargs="?", type=Path)
    p.add_argument("--devices", default="cuda:0,cuda:1")
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--capacity", type=int, default=512)
    p.add_argument("--groups", type=int, nargs="+", choices=[2, 3, 4], default=[2, 4])
    p.add_argument("--split", action="store_true")
    main(p.parse_args())
