"""Exercise resident and hit-first expert dispatch with the same routes and matrices."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from sonata.experts import HotExperts, dispatch, host_inputs
from sonata.text_ops import swiglu


class Reverse:
    """Simulate a cache returning experts out of order."""

    def selected(self, layer, experts, ids):
        assert layer == 3
        return ((i, experts[i]) for i in reversed(ids))


def baseline(w, x, picks, weights, fp32):
    output = torch.zeros_like(x, dtype=torch.float32 if fp32 else x.dtype)
    for i in picks.unique().tolist():
        row, col = torch.where(picks == i)
        part = swiglu(x.index_select(0, row), w["experts"][i])
        output.index_add_(0, row, part.to(output.dtype) * weights[row, col, None])
    return output


@torch.inference_mode()
def check_hot(device):
    # Integer-valued inputs make ordering and FP32 accumulation exactly testable.
    rng = torch.Generator().manual_seed(141)

    def matrix():
        return torch.randint(-1, 2, (32, 32), generator=rng).float()

    banks = [(matrix(), matrix(), matrix()) for _ in range(6)]
    hot = HotExperts(device, torch.float32, 2)
    mixed = {"experts": banks, "hot": hot}

    def project(x, w):
        return (x @ w[0].T) * (x @ w[1].T) @ w[2].T

    tested = 0
    hot.enabled = False
    assert not hot.select(banks, torch.tensor([[0, 1]])) and not hot.entries
    hot.enabled = True
    for ids in ([[2, 3], [3, 1], [2, 3]], [[3, 2]], [[1, 0]], [[2, 0], [1, 2], [4, 5], [1, 4]]):
        picks = torch.tensor(ids)
        x = matrix()[: len(picks)]
        weights = torch.tensor([[0.25, 0.75]]).expand_as(picks)
        expected = dispatch({"experts": banks}, x, picks, weights, project)
        original = x.to(device)
        host, chosen, values, ready = host_inputs(
            original, picks.to(device), weights.to(device), torch.float32
        )
        if ready is not None:
            ready.synchronize()
        actual = dispatch(mixed, host, chosen, values, project, device_x=original)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        tested += picks.numel()
        assert list(hot.entries) == [3, 2]
        assert hot.cpu_rows + hot.device_rows == tested
    assert hot.weight_bytes == 2 * 3 * 32 * 32 * 4 and hot.device_rows == 9 and hot.cpu_rows == 9
    print("split dispatch OK", hot.stats())


@torch.inference_mode()
def trial(device, output):
    torch.manual_seed(98)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.085, device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def benchmark(fn):
        for _ in range(2):
            fn()
        samples = []
        for _ in range(5):
            sync()
            t = time.perf_counter()
            for _ in range(10):
                fn()
            sync()
            samples.append((time.perf_counter() - t) * 100000)
        return round(statistics.median(samples), 3)

    def rand(n, k):
        return (torch.randn(n, k, device=device) / k**0.5).bfloat16()

    experts = [(rand(512, 256), rand(512, 256), rand(256, 512)) for _ in range(16)]
    data = []
    for rows, top in ((1, 2), (1, 8), (4, 2), (4, 6), (128, 4)):
        x = rand(rows, 256)
        scores, picks = torch.randn(rows, 16, device=device).topk(top, -1)
        w = {"experts": experts}
        for fp32 in [True, False]:
            weights = scores.softmax(-1)
            if not fp32:
                weights = weights.bfloat16()
            ref = baseline(w, x, picks, weights, fp32)
            for entry in [w, {**w, "layer_id": 3, "pool": Reverse()}]:
                y = dispatch(entry, x, picks, weights, swiglu, fp32=fp32)
                torch.testing.assert_close(ref, y, rtol=0, atol=0)

        def before(w=w, x=x, picks=picks, weights=weights):
            return baseline(w, x, picks, weights, False)

        def after(w=w, x=x, picks=picks, weights=weights):
            return dispatch(w, x, picks, weights, swiglu)

        record = {
            "rows": rows,
            "top": top,
            "baseline_us": benchmark(before),
            "dispatch_us": benchmark(after),
            "equal": True,
        }
        data.append(record)
        print(record, flush=True)
    if output:
        output.write_text(
            json.dumps({"device": str(device), "torch": torch.__version__, "runs": data}, indent=2)
            + "\n",
            encoding="utf8",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    check_hot(torch.device(a.device))
    trial(torch.device(a.device), a.output)
