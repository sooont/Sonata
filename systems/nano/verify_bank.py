"""Compare interleaved resident and cold rows against a full GPU bank at all decode widths."""

import argparse
from pathlib import Path

import numpy as np
import torch
from cuda_exec import Bank, CUDAExperts
from source import require


@torch.inference_mode()
def verify(o):
    device = torch.device("cuda", o.device)
    torch.cuda.set_device(device)
    torch.manual_seed(64)
    full = Bank(o.archive, o.block, device)
    cuda = CUDAExperts(o.library, device, max_tokens=16)
    # Neither side is contiguous or sorted. Include both end expert ids.
    order = np.random.default_rng(41).permutation(510) + 1
    keep = order[:371]
    other = [0, 511, *order[371:]]
    part = Bank(o.archive, o.block, device, keep)
    part.map_cold(o.library)
    part.repack_lanes(o.library)
    cases = 0
    for n in (1, 2, 3, 4):
        x = torch.randn(n, 768, device=device)
        weights = torch.softmax(torch.randn(n, 10, device=device), -1)
        for group in [keep[:10], other[:10], [*other[:5], *keep[:5]]]:
            ids = torch.tensor([list(group)] * n, device=device, dtype=torch.int32)
            if n > 1:
                ids[-1].copy_(torch.tensor(other[-10:], device=device, dtype=torch.int32))
            ref = cuda.project(full, x, ids, weights)
            require(torch.isfinite(ref).all().item(), "invalid reference")
            for wide, direct, prefetch in [
                (False, False, False),
                (True, False, False),
                (True, True, False),
                (True, False, True),
            ]:
                cuda.wide_rows, cuda.direct_cold = wide, direct
                cuda.prefetch = prefetch
                got = cuda.project(part, x, ids, weights)
                require(torch.equal(ref, got), f"changed result for {n} rows")
                cases += 1
    print("matched", cases, "cases at four widths", flush=True)
    cuda.enable_cpu(4)
    try:
        for n in [5, 16]:
            x = torch.randn(n, 768, device=device)
            ids = torch.tensor([[*other[:5], *keep[:5]]] * n, device=device, dtype=torch.int32)
            weights = torch.softmax(torch.randn(n, 10, device=device), -1)
            ref = cuda.project(full, x, ids, weights)
            got = cuda.project(part, x, ids, weights)
            torch.testing.assert_close(got, ref, rtol=2e-5, atol=1e-5)
            print("host", n, "equal", torch.equal(ref, got), flush=True)
        require(cuda.pool.stats()["cold"] == 105, "bad CPU selection")
    finally:
        cuda.close()
    print("verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--block", type=int, default=7)
    p.add_argument("--device", type=int, default=0)
    verify(p.parse_args())
