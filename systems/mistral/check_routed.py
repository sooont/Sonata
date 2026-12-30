"""Compare W4 dispatch with independent dequantization and changing CUDA graph routes."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from sonata.int4tiles import expand, validate
from sonata.routed import Routed
from sonata.w4 import Packed


def reference(x, routes, weights, banks):
    out = []
    for v, ids, scales in zip(x, routes.tolist(), weights, strict=True):
        parts = []
        for i, col in sorted((idx, col) for col, idx in enumerate(ids)):
            a, b, c = banks[i]
            parts.append(F.linear(F.silu(F.linear(v, a)) * F.linear(v, b), c) * scales[col])
        out.append(sum(parts))
    return torch.stack(out)


@torch.inference_mode()
def check(out_path):
    torch.manual_seed(1155)
    torch.cuda.set_per_process_memory_fraction(0.085, 0)
    device = torch.device("cuda:0")
    kw = {"dtype": torch.bfloat16, "device": device}
    info = {"torch": torch.__version__, "device": torch.cuda.get_device_name(), "runs": []}
    for dim, width, group, rows, top in [
        (512, 1536, 128, 4, 2),
        (384, 640, 32, 1, 3),
        (256, 512, 64, 4, 2),
        (1024, 1536, 256, 5, 2),
    ]:
        validate(device, group)

        def expert(width=width, dim=dim, group=group):
            return tuple(
                Packed(torch.randn(n, k, **kw) / k**0.5, group)
                for n, k in ((width, dim), (width, dim), (dim, width))
            )

        packed = Routed((expert() for _ in range(8)), 8)
        dense = [tuple(expand(p) for p in e) for e in packed.views]
        x = torch.randn(rows, dim, **kw)
        weights = torch.randn(rows, top, **kw).softmax(-1)
        ids = torch.arange(top, device=device).repeat(rows, 1)
        errors = []
        torch.cuda.synchronize()
        with torch.cuda.stream(torch.cuda.Stream()):
            for _ in range(3):
                packed(x, ids, weights)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                answer = packed(x, ids, weights)
        torch.cuda.synchronize()
        for i in range(7):
            if i:
                x.normal_()
                weights.copy_(torch.randn_like(weights).softmax(-1))
                ids.copy_(torch.randn(rows, 8, **kw).topk(top).indices)
            graph.replay()
            direct = packed(x, ids, weights)
            torch.testing.assert_close(answer, direct, atol=0, rtol=0)
            expected = reference(x, ids, weights, dense)
            err = answer.float() - expected.float()
            errors.append(
                {
                    "max_abs": float(err.abs().max()),
                    "rel_l2": float(err.norm() / expected.float().norm()),
                }
            )
            assert errors[-1]["rel_l2"] < 0.008, errors
        record = {
            "dim": dim,
            "expert_width": width,
            "group": group,
            "rows": rows,
            "top": top,
            "errors": errors,
        }
        info["runs"].append(record)
        print(record, flush=True)
        del graph, packed, dense
    if out_path:
        out_path.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    check(parser.parse_args().output)
