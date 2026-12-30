"""Check CUDA W4 packing, split attention and complete slot histories against eager operations."""

import argparse
import hashlib
import itertools
import json
import statistics
from functools import partial
from pathlib import Path

import torch
from bench import PROMPTS
from compare_batch import compare
from torch.nn.functional import scaled_dot_product_attention

from sonata.grouped import grouped_attention
from sonata.int4tiles import validate
from sonata.local import tokenize
from sonata.slots import Slots
from sonata.split_decode import decode
from sonata.text import TextModel


def measure(op):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(10):
            op()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(20):
                op()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(16)]
        g.replay()
        for e in events:
            e.record()
            g.replay()
        s.synchronize()
        return [e.elapsed_time(f) * 50 for e, f in itertools.pairwise(events)]


def kernel_checks():
    torch.manual_seed(83)
    args = {"device": "cuda", "dtype": torch.bfloat16}
    for group in (32, 64, 128, 256):
        validate(torch.device("cuda:0"), group)
    data = []
    for size in [256, 1024, 2048, 4096, 8192]:
        q = torch.randn(2, 48, 1, 128, **args)[:, :32]
        k, v = [torch.randn(2, 8, 8193, 128, **args)[:, :, :size] for _ in range(2)]
        ends = torch.tensor([int(size * 0.62), int(size * 0.68)], device="cuda")
        clock = torch.arange(size, device="cuda")
        valid = clock < ends[:, None, None, None]
        ref = scaled_dot_product_attention(
            q.float(), k.float(), v.float(), attn_mask=valid, enable_gqa=True
        )

        baseline = partial(grouped_attention, q, k, v, valid)
        split = partial(decode, q, k, v, valid)

        entry = {"capacity": size, "baseline_us": measure(baseline), "split_us": measure(split)}
        for name, fn in [("baseline", baseline), ("split", split)]:
            err = (fn().float() - ref).abs()
            entry[name + "_max_abs"] = float(err.max())
            entry[name + "_mean_abs"] = float(err.mean())
            torch.testing.assert_close(fn().float(), ref, atol=0.01, rtol=0.025)
        valid[0].fill_(False)
        valid[1] &= clock >= int(size * 0.51)
        check = scaled_dot_product_attention(
            q.float(), k.float(), v.float(), attn_mask=valid, enable_gqa=True
        )
        torch.testing.assert_close(split().float(), check, atol=0.02, rtol=0.025)
        if split()[0].count_nonzero().item():
            raise ValueError("masked lane has nonzero output")
        print(
            size,
            round(statistics.median(entry["baseline_us"]), 2),
            round(statistics.median(entry["split_us"]), 2),
            flush=True,
        )
        data.append(entry)
    return data


def compare_slots(path):
    ids, _, _ = tokenize(path, PROMPTS, True)
    limit = 1024
    width = max(64, 32 * ((max(map(len, ids)) + 31) // 32))
    net = TextModel.load(path, devices=["cuda:0"], dtype=torch.bfloat16, w4=128, fast_prefill=True)
    tokens = 64
    ref = Slots(net, 4, limit, prompt_buckets=[width])
    opt = Slots(net, 4, limit, prompt_buckets=[width], split_kv=True)
    reference = [ref.start_all(ids).cpu()]
    for _ in range(tokens - 1):
        steps = list(enumerate(reference[-1].argmax(-1).tolist()))
        reference.append(ref.step(steps).cpu())

    def replay(pad):
        for cache in opt.replays[0].part.kv:
            for bank in cache:
                bank.fill_(pad)
        logits = [opt.start_all(ids).cpu()]
        for x in reference[:-1]:
            steps = list(enumerate(x.argmax(-1).tolist()))
            logits.append(opt.step(steps).cpu())
        return torch.stack(logits)

    actual = replay(2)
    repeated = replay(-3)
    if not torch.equal(actual, repeated):
        raise ValueError("padding changed the slot scores")
    result = compare(torch.stack(reference), actual)
    result.update(
        input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        tokens=tokens,
        width=width,
        masked_storage_equal=True,
    )
    print("slots", result["positions"], len(result["changes"]), result["mean_tv"], flush=True)
    net.close()
    return result


@torch.inference_mode()
def main(args):
    report = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    if not args.skip_micro:
        report["micro"] = kernel_checks()
    if args.path:
        report["slots"] = compare_slots(args.path)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", nargs="?", type=Path)
    p.add_argument("--skip-micro", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
