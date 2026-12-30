"""Replay the same histories through eager, captured and changing expert dispatch."""

import argparse
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from bench import PROMPTS
from compare_batch import compare

from sonata.local import tokenize
from sonata.slots import Slots
from sonata.text import TextModel


def synthetic(devices):
    from transformers import MixtralConfig, MixtralForCausalLM

    torch.manual_seed(660)
    for d in devices:
        torch.cuda.set_per_process_memory_fraction(0.085, torch.device(d))
    config = MixtralConfig(
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        head_dim=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=1024,
        num_local_experts=8,
        num_experts_per_tok=2,
    )
    original = MixtralForCausalLM(config)
    return TextModel(
        config.to_dict(),
        original.state_dict(),
        devices=devices,
        dtype=torch.bfloat16,
        w4=128,
        routed_w4=True,
    ), [torch.randint(0, 1024, (n,)).tolist() for n in [7, 14, 31, 25]]


def fault_in(net):
    for d, _ in net.stages:
        torch.cuda.synchronize(d)


def timed(runner, prompts, steps, histories, repeats):
    median = []
    slots = len(prompts)
    generated = []
    inp = []

    def reset():
        return torch.cat([runner.prefill(i, ids, reset=True) for i, ids in enumerate(prompts)])

    start = reset()
    if histories is None:
        row = start
        for _ in range(steps):
            ids = list(enumerate(row.argmax(-1).tolist()))
            inp.append(ids)
            row = runner.step(ids)
        histories = inp
        start = reset()
    scores = [start.cpu()]
    for ids in histories:
        scores.append(runner.step(ids).cpu())
    for _ in range(repeats):
        reset()
        fault_in(runner.model)
        t = time.perf_counter()
        for ids in histories:
            y = runner.step(ids)
            generated.append(y.argmax(-1).tolist())
        median.append(len(histories) / (time.perf_counter() - t))
    assert generated == [row.argmax(-1).tolist() for row in scores[1:]] * repeats
    return (
        histories,
        torch.stack(scores),
        {"slots": slots, "replay_tps_per_lane": median, "median": statistics.median(median)},
    )


@torch.inference_mode()
def main(a):
    devices = a.devices.split(",")
    info = {
        "torch": torch.__version__,
        "gpus": [torch.cuda.get_device_name(d) for d in devices],
        "group": 128,
        "steps": a.steps,
        "runs": {},
    }
    t = time.perf_counter()
    if a.path:
        ids = tokenize(a.path, PROMPTS, True)[0]
        net = TextModel.load(
            a.path,
            devices=devices,
            dtype=torch.bfloat16,
            w4=128,
            routed_w4=True,
            fast_prefill=a.fast_prefill,
        )
    else:
        net, ids = synthetic(devices)
    fault_in(net)
    info["load_s"] = time.perf_counter() - t
    info["peak_mib"] = [torch.cuda.max_memory_allocated(d) / 2**20 for d in devices]
    info["prompt_lengths"] = list(map(len, ids))
    info["input_sha256"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    print("loaded", info, flush=True)
    routed = {i: layer.pop("routed") for i, layer in enumerate(net.layers) if "routed" in layer}
    assert routed
    for slots in a.rows:
        prompts = ids[:slots]
        ref = history = previous = None
        for name, capture in (("eager", False), ("routed", False), ("graph", True)):
            if name == "routed":
                for i, bank in routed.items():
                    net.layers[i]["routed"] = bank
            runner = Slots(net, slots, a.capacity, capture=capture, split_kv=a.split)
            history, scores, report = timed(runner, prompts, a.steps, history, a.repeats)
            if ref is None:
                ref = scores
            else:
                report.update(compare(ref, scores))
            if capture:
                assert all(p.graphs for p in runner.replays)
                torch.testing.assert_close(scores, previous, atol=0, rtol=0)
            previous = scores
            print(
                slots,
                name,
                round(report["median"], 3),
                len(report.get("changes", [])),
                report.get("mean_tv"),
                flush=True,
            )
            info["runs"][f"{slots}_{name}"] = report
            if a.output:
                a.output.write_text(
                    json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8"
                )
            del runner
            gc.collect()
        for i in routed:
            del net.layers[i]["routed"]
    net.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", nargs="?", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--rows", nargs="+", type=int, choices=range(1, 5), default=[1, 4])
    p.add_argument("--capacity", type=int, default=256)
    p.add_argument("--devices", default="cuda:0,cuda:1")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--split", action="store_true")
    p.add_argument("--fast-prefill", action="store_true")
    main(p.parse_args())
