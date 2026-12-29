"""Hardware invariants for the small-batch executor, without a model."""

import argparse

import torch
from native import Device, History, Linear, unit


@torch.inference_mode()
def run(lib, idx):
    dev = Device(lib, idx)
    device = dev.device
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(414)

    def rand(*shape):
        return torch.randn(shape, device=device)

    def error(a, b):
        return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b))

    for k, n in [(768, 3072), (3072, 1536), (9216, 512), (12288, 3072)]:
        layer = Linear(dev, rand(n, k))
        for b in (1, 2, 3, 4):
            x = rand(b, k)
            x[0, :32].zero_()
            result = layer(x)
            a = x.view(b, -1, 32)
            scale = a.abs().amax(-1) / 127
            q = (a / scale.clamp_min(1.0e-30)[..., None]).round()
            w = layer.weights.float().view(n, -1, 32)
            ref = torch.einsum("btk,ntk->bnt", q, w)
            ref = (ref * layer.scale[None, :, :].float() * scale[:, None, :]).sum(-1)
            e = error(result, ref)
            if e > 0.001 or not torch.isfinite(result).all():
                raise ValueError(("q8", b, k, e))
        print("dense", k, n, e)
    for t in (1, 7, 33):
        b = 4
        q = unit(rand(b, t, 24, 128))
        k = unit(rand(b, t, 24, 3, 128))
        v = rand(b, t, 24, 3, 64)
        beta = torch.sigmoid(rand(b, t, 24, 3))
        decay = torch.sigmoid(rand(b, t, 24))
        s = rand(b, 24, 64, 128)
        rs = s.clone()
        out = dev.gdp(q, k, v, beta, decay, s)
        reference = []
        for i in range(t):
            rs *= decay[:, i, :, None, None]
            for j in range(3):
                key = k[:, i, :, j]
                d = beta[:, i, :, j, None] * (v[:, i, :, j, :] - (rs * key[:, :, None, :]).sum(-1))
                rs += d[..., None] * key[:, :, None, :]
            reference.append((rs * q[:, i, :, None, :]).sum(-1) / (128**0.5))
        torch.testing.assert_close(s, rs, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(out, torch.stack(reference, dim=1), rtol=2e-5, atol=2e-5)
        print("gdp", t, error(s, rs))

    for hot in (None, 0, 1, 17, 517):
        h = History(dev, 4, 517, hot)
        values = rand(4, 517, 512).half()
        start = 0
        try:
            for t in (13, 128, 1, 119, 255, 1):
                end = start + t
                p = torch.full((4,), start, device=device, dtype=torch.int32)
                got = h.run(p, t, values[:, start:end, :].contiguous(), width=517)
                if (
                    not torch.equal(got[:, :end, :], values[:, :end, :])
                    or got[:, end:].count_nonzero()
                ):
                    raise ValueError(("history", hot, start))
                ind = torch.randint(end, (4, 117), device=device, dtype=torch.int32)
                got = h.run(p, t, ids=ind)
                if not torch.equal(
                    got, torch.gather(values, 1, ind.long()[..., None].expand(-1, -1, 512))
                ):
                    raise ValueError("bad sparse gather")
                start = end
            print("history", hot, start)
        finally:
            h.close()
    print("verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lib")
    p.add_argument("--device", type=int, default=0)
    o = p.parse_args()
    run(o.lib, o.device)
