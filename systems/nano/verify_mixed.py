"""Compare mixed projections to a tensor reference in the same accumulation order."""

import argparse
import json
from pathlib import Path

import torch
from codec import LEVELS
from cuda_exec import Bank, CUDAExperts
from graph import Store
from mixed import promote
from native import Device
from pack import K, load_slice
from source import blocks, require


def activation(h):
    # The routed branch deliberately shares a Pade polynomial with the
    # CPU team (square.hpp). The dense branch uses a different tanh kernel.
    def madd(a, b, c):
        return (a.double() * b + c).float()

    x = h.clamp(0, 160) * (1 / 64)
    u = x * x
    p = madd(u, madd(u, u + 378, 17325), 135135)
    q = madd(u, madd(u, madd(u, 28, 3150), 62370), 135135)
    y = x * p / q
    for _ in range(2):
        y = (y + y) / madd(y, y, 1)
    y = y * 16
    return y * y


def project(store, layer, expert, proj, x):
    w, e = load_slice(store.table, store.maps, layer, expert, proj)
    code = torch.from_numpy(w).to(x.device).long()
    lut = torch.tensor(LEVELS * 2, device=x.device, dtype=torch.int32)
    values = torch.stack([lut[code & 15], lut[code >> 4]], -1)
    rows, width = K[proj]
    g = values.view(rows, width // 256, 32, 8)
    scale = torch.ldexp(
        torch.full(e.shape, 0.5, device=x.device), torch.from_numpy(e).to(x.device).int() - 127
    )
    a = x.view(-1, 32)
    step = a.abs().amax(1) * (1.0 / 127)
    codes = (a / torch.where(step > 0, step, 1)[:, None]).round().int()
    ih = (g * codes.view(1, -1, 32, 8)).sum(-1, dtype=torch.int32)
    factors = (scale * step.view(1, -1)).view(rows, -1, 8).repeat_interleave(4, -1)
    # Exact products of small integer dots and binary32 factors fit a
    # binary64 significand. Round each cumulative sum back to binary32.
    total = torch.zeros((rows, 32), device=x.device)
    for b in range(width // 256):
        total = (total.double() + ih[:, b].double() * factors[:, b].double()).float()
    for i in (16, 8, 4, 2, 1):
        total = total[:, :i] + total[:, i:]
    return total[:, 0].contiguous()


@torch.inference_mode()
def run(o):
    torch.manual_seed(119)
    torch.cuda.set_device(o.device)
    dev = Device(o.library, o.device, max_tokens=16, fused=True)
    cuda = dev.moe
    cuda.wide_rows = True
    store = Store(o.snapshot, check=not o.trust_verified_files)
    layout = blocks(json.loads((o.snapshot / "params.json").read_text())["hybrid_layer_pattern"])
    layer = next(k for k, v in layout.items() if v == o.block)
    ids = [511, 17, 0, 409]
    bank = Bank(o.archive, o.block, dev.device, subset=list(range(44)) + [511, 409])
    bank.map_cold(o.library)
    promote(bank, store, layer, ids)
    bank.repack_lanes(o.library)
    full = Bank(o.archive, o.block, dev.device)
    x = torch.randn(4, 768, device=dev.device)
    x[0, :32].zero_()
    choices = torch.tensor(
        [[i, 5, 401, 7, 77, 9, 254, 11, 342, 19] for i in ids], device=dev.device, dtype=torch.int32
    )
    terms = []
    for i, e in enumerate(ids):
        h = project(store, layer, e, "w1", x[i])
        terms.append(project(store, layer, e, "w2", activation(h)))
    ref = torch.stack(terms)
    require(torch.isfinite(ref).all().item() and ref.abs().sum().item() > 0, "invalid reference")
    ones = torch.zeros_like(choices, dtype=torch.float32)
    ones[:, 0] = 1
    weights = torch.randn_like(ones).softmax(-1)
    iq = weights.clone()
    iq[:, 0] = 0
    anchor = cuda.project(full, x, choices, iq)
    # Each active warp reads canonical IQ2, interleaved IQ2 or MXFP4.
    for n in (1, 2, 3, 4):
        for prefetch, direct in ((False, False), (True, False), (False, True)):
            cuda.prefetch, cuda.direct_cold = prefetch, direct

            def take(coef, n=n):
                return cuda.project(bank, x[:n], choices[:n], coef[:n])

            actual = take(ones)
            torch.testing.assert_close(actual, ref[:n], rtol=0, atol=0)
            torch.testing.assert_close(take(iq), anchor[:n], rtol=0, atol=0)
            # Combining a partial sum can change its final rounding.
            expected = anchor[:n] + weights[:n, :1] * ref[:n]
            torch.testing.assert_close(take(weights), expected, rtol=1e-5, atol=1e-5)
        print("verified width", n, flush=True)
    overlap = CUDAExperts(o.library, dev.device, max_tokens=4)
    overlap.wide_rows = overlap.overlap_cold = True
    for n in range(1, 5):
        actual = overlap.project(bank, x[:n], choices[:n], weights[:n])
        expected = cuda.project(bank, x[:n], choices[:n], weights[:n])
        require(torch.equal(actual, expected), "mixed split differs from direct access")
    overlap.close()
    print("mixed split verified", flush=True)
    # Calibration asks the same kernels for the ten unreduced contributions.
    # Test those against the ordinary weighted sum in the same FMA order.
    from precision_fit import reference_bank

    source = reference_bank(store, layer, dev.device)
    full.repack_lanes(o.library)
    for item in [full, source]:
        terms = cuda.project(item, x, choices, weights, per_route=True)
        if item is source:
            torch.testing.assert_close(terms[:, 0], ref, rtol=0, atol=0)
        acc = torch.zeros_like(x)
        for j in range(10):
            acc = (acc.double() + terms[:, j].double() * weights[:, j, None].double()).float()
        torch.testing.assert_close(cuda.project(item, x, choices, weights), acc, rtol=0, atol=0)
    print("all routed contributions verified", flush=True)
    cuda.close()
    print("verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("--block", type=int, default=7)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--trust-verified-files", action="store_true")
    run(p.parse_args())
