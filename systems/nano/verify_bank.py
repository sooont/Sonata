"""Compare interleaved resident and cold rows against a full GPU bank at all decode widths."""

import argparse
from pathlib import Path

import numpy as np
import torch
from cuda_exec import Bank, CUDAExperts
from source import require


def verify_packed(o, device, full, part, reference):
    """Same activation and route order, including padding and partly filled packets."""
    full.repack_lanes(o.library)
    packed = CUDAExperts(o.library, device, max_tokens=257)
    packed.group_prefill = packed.wide_rows = packed.overlap_cold = True
    packed.split_limit = part.cold_count
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    cases = 0
    try:
        with torch.cuda.stream(stream):
            for n in (31, 32, 33, 64, 96, 127, 128, 255, 256, 257):
                x = torch.randn(n, 768, device=device)
                weights = torch.softmax(torch.randn(n, 10, device=device), -1)
                ids = torch.arange(10, dtype=torch.int32, device=device).repeat(n, 1)
                for bank in (full, part):
                    packed.project(bank, x, ids, weights)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        y = packed.project(bank, x, ids, weights)
                    for stride in (0, 1, 6, 10, 13):
                        ids.copy_(
                            (
                                torch.arange(n, device=device)[:, None] * stride
                                + torch.arange(10, device=device)
                            )
                            % 512
                        )
                        if stride == 13:
                            ids[n // 2 :].fill_(-1)
                        x.normal_()
                        want = reference.project(full, x, ids, weights)
                        graph.replay()
                        require(torch.equal(y, want), f"packed mismatch {n} {stride}")
                        cases += 1
                    del graph
        torch.cuda.current_stream().wait_stream(stream)
    finally:
        packed.close()
    print("packed graph", cases, "equal", flush=True)


@torch.inference_mode()
def verify(o):
    device = torch.device("cuda", o.device)
    torch.cuda.set_device(device)
    torch.manual_seed(64)
    full = Bank(o.archive, o.block, device)
    cuda = CUDAExperts(o.library, device, max_tokens=257)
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
    # Replay a captured program while the hit pattern changes. Repeated
    # experts share one transfer but each token has a distinct activation.
    overlap = CUDAExperts(o.library, device, max_tokens=257)
    overlap.wide_rows = overlap.overlap_cold = True
    overlap.split_limit = part.cold_count
    graph_cases = 0
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for n in (1, 2, 3, 4, 5, 16, 25, 26, 96, 128, 255, 256, 257):
            x = torch.randn(n, 768, device=device)
            weights = torch.softmax(torch.randn(n, 10, device=device), -1)
            ids = torch.tensor([list(keep[:10])] * n, device=device, dtype=torch.int32)
            for _ in range(2):
                overlap.project(part, x, ids, weights)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                got = overlap.project(part, x, ids, weights)
            for pattern in (
                [other[:10]] * n,
                [[other[(10 * t + j) % len(other)] for j in range(10)] for t in range(n)],
                [keep[:10]] * n,
                [[keep[t], *other[:9]] for t in range(n)],
                [[other[t % len(other)], *keep[t : t + 9]] for t in range(n)],
                [keep[:10]] * n,
            ):
                ids.copy_(torch.tensor(np.array(pattern), device=device, dtype=torch.int32))
                weights.copy_(torch.rand_like(weights).softmax(-1))
                x.normal_()
                ref = cuda.project(full, x, ids, weights)
                graph.replay()
                require(
                    torch.equal(ref, got),
                    f"split replay changed result for {n} rows at case {graph_cases}",
                )
                require(torch.isfinite(got).all().item(), "nonfinite replay")
                graph_cases += 1
            del graph
    torch.cuda.current_stream().wait_stream(stream)
    overlap.close()
    print("split graph", graph_cases, "cases equal", flush=True)
    verify_packed(o, device, full, part, cuda)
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
        cuda.group_prefill = True
        for n in (32, 65, 96):
            x = torch.randn(n, 768, device=device)
            ids = torch.tensor([[*other[:1], *keep[:9]]] * n, device=device, dtype=torch.int32)
            weights = torch.softmax(torch.randn(n, 10, device=device), -1)
            ids[-3:].fill_(-1)
            expected = cuda.project(full, x, ids, weights)
            require(torch.equal(cuda.project(part, x, ids, weights), expected), "packed CPU")
        require(cuda.pool.stats()["cold"] == 105 + 29 + 62 + 93, "bad packed host selection")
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
