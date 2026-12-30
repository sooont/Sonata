"""Compare CPU FP4 projections with dense reconstructions and exercise invalid scales."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from sonata.cpu_fp4 import CPUFP4, library
from sonata.hybrid_weights import MX
from sonata.nvfp4 import expand
from sonata.text import TextModel
from systems.mistral.check_flash import fixture, tensors


@torch.inference_mode()
def check(record, threads):
    torch.manual_seed(911)
    torch.set_num_threads(threads)
    outer = 193
    info = {
        "torch": torch.__version__,
        "width": library().sonata_vector_width(),
        "threads": threads,
        "runs": [],
    }
    for group in (16, 32):
        for k in (96, 1536, 4096):
            q = torch.randint(0, 256, (outer, k // 2), dtype=torch.uint8)
            scales = torch.randint(0, 127, (outer, k // group), dtype=torch.uint8)
            if group == 16:
                local = scales.view(torch.float8_e4m3fn)
                global_scale = torch.tensor([16.997])
                w = expand(q, local, global_scale, (outer, k), torch.float32)
                kernel = CPUFP4(q, local, global_scale)
            else:
                scales = (scales % 15 + 119).contiguous()
                w = MX(q, scales).materialize("cpu", torch.float32)
                kernel = CPUFP4(q, scales)
            rel = []
            for rows in (1, 2, 3, 4, 5, 7, 8, 11, 16):
                x = torch.randn(k, rows).T
                expected = F.linear(x, w)
                actual = kernel(x)
                diff = actual - expected
                rel.append(float(diff.norm() / expected.norm()))
                assert rel[-1] < 3e-6 and torch.isfinite(actual).all()
            scales[-1, -1] = 255
            try:
                kernel(x)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid scale was accepted")
            info["runs"].append({"group": group, "k": k, "relative_l2": rel})
            print(group, k, max(rel), flush=True)
    cfg = fixture()
    state = tensors()
    ids = torch.randint(0, 64, (32,)).tolist()
    ref = TextModel(cfg, state)
    net = TextModel(cfg, state, devices=["cpu", "cpu"], cpu_experts="packed")
    expected = ref.forward(ids)
    cache = net.cache(32)
    out = torch.cat([net.forward(ids[i : i + 5], cache) for i in range(0, len(ids), 5)])
    torch.testing.assert_close(out, expected, atol=2e-5, rtol=1e-5)
    info["flash_max_abs"] = float((out - expected).abs().max())
    print("Flash", info["flash_max_abs"], info["width"])
    if record:
        record.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    check(args.output, args.threads)
