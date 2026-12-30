"""Compare mapped BF16 Mixtral projections and expert dispatch with FP32 controls."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from sonata.cpu_bf16 import CPUBF16, library
from sonata.text import TextModel


def elapsed(op):
    t = time.perf_counter()
    op()
    return 1000 * (time.perf_counter() - t)


def measure(n, k, repeat, rows):
    w = torch.randn(n, k).to(torch.bfloat16)
    kernel = CPUBF16(w)
    expanded = w.float()
    assert w.data_ptr() == kernel.weight.data_ptr()
    result = {"n": n, "k": k, "storage": w.nbytes, "runs": []}
    for m in rows:
        x = torch.randn(m, k * 2)[:, ::2]
        z = kernel(x)
        expected = F.linear(x, expanded)
        err = ((z - expected).norm() / expected.norm()).item()
        assert err < 3e-6, err
        torch.testing.assert_close(z, torch.cat([kernel(v) for v in x.split(1)]), atol=0, rtol=0)
        x = x.contiguous()
        ops = {
            "mapped": lambda x=x: kernel(x),
            "expanded": lambda x=x: F.linear(x, expanded),
            "cast": lambda x=x: F.linear(x, w.float()),
        }
        times = {key: [] for key in ops}
        for index in range(repeat + 1):
            for key in list(ops) if index % 2 else reversed(ops):
                value = elapsed(ops[key])
                if index:
                    times[key].append(value)
        print(
            n, k, m, err, {k: round(statistics.median(v), 3) for k, v in times.items()}, flush=True
        )
        result["runs"].append({"rows": m, "relative_l2": err, "times_ms": times})
    return result


def full_path():
    if __package__:
        from .check_parity import legacy_mixtral, reference
    else:
        from check_parity import legacy_mixtral, reference

    hf = reference("Mixtral").bfloat16()
    state = hf.state_dict()
    runs = []
    for src in [state, legacy_mixtral(state)]:
        net = TextModel(hf.config.to_dict(), src, devices=["cpu", "cpu"], cpu_experts="bf16-fma")
        plain = TextModel(hf.config.to_dict(), src, devices=["cpu", "cpu"], cpu_experts="float32")
        try:
            ids = [4, 7, 23, 88, 1, 18, 90, 60, 36, 11, 5, 91, 45, 13, 11, 6, 60]
            a, b = net.forward(ids), plain.forward(ids)
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
            assert a.argmax(-1).equal(b.argmax(-1))
            assert net.generate(ids, max_new_tokens=6) == plain.generate(ids, max_new_tokens=6)
            runs.append({"max_abs": float((a - b).abs().max()), "positions": len(ids)})
        finally:
            net.close()
            plain.close()
    return runs


@torch.inference_mode()
def main(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(137)
    info = {
        "torch": torch.__version__,
        "threads": a.threads,
        "width": library().sonata_bf16_width(),
    }
    for bad in (
        torch.empty(3, 16),
        torch.empty(3, 9, 16).bfloat16(),
        torch.empty(16, 3).bfloat16().T,
    ):
        try:
            CPUBF16(bad)
        except ValueError:
            continue
        raise AssertionError("invalid dtype, shape or layout accepted")
    info["dispatch"] = full_path()
    info["tests"] = [measure(89, 80, 3, range(1, 10))]
    if a.full:
        for n, k in [(14336, 4096), (4096, 14336)]:
            info["tests"].append(measure(n, k, 7, [1, 2, 4, 8]))
    if a.output:
        a.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--full", action="store_true")
    p.add_argument("--output", type=Path)
    main(p.parse_args())
