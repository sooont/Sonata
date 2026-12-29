"""Hardware invariants for the small-batch executor, without a model."""

import argparse

import torch
from native import Device, History, Linear, relu_square, rms, unit


def verify_fusion(dev):
    from types import SimpleNamespace

    import torch.nn.functional as F

    f = dev.fusion

    def rnd(*shape):
        return torch.randn(*shape, device=dev.device)

    def close(a, b):
        torch.testing.assert_close(a, b, rtol=3e-5, atol=4e-6)

    for b in (1, 2, 3, 4):
        x = rnd(b, 1, 3, 3072)
        c = SimpleNamespace(keep=rnd(3).sigmoid(), write=2 * rnd(3).sigmoid())
        read, w = rnd(3).sigmoid(), rnd(3072)
        z = f.read(x, read, w)
        close(z, rms((x * read[:, None]).sum(-2), w))
        side = rnd(b, 1, 3072)
        for other in (None, side):
            ref = z if other is None else z + other
            close(
                f.update(x, z, c, other), x * c.keep[:, None] + ref.unsqueeze(-2) * c.write[:, None]
            )
        g = rnd(b, 1, 1536)
        value = rnd(b, 1, 24, 64)
        weight = rnd(1536)
        close(
            f.normalize_gate(value, g, weight),
            rms(value * F.silu(g).view(b, 1, 24, 64)).flatten(-2) * weight,
        )
        h, w = rnd(b, 768), rnd(768)
        close(f.norm(h, w), rms(h, w))
        close(f.square(h), relu_square(h))
        history = rnd(b, 3, 16896)
        conv = rnd(4, 16896)
        for _ in range(5):
            cur = rnd(b, 1, 16896)
            combined = torch.cat([history, cur], 1)
            q, k, v = F.silu((combined * conv).sum(dim=1, keepdim=True)).split(
                (3072, 9216, 4608), dim=-1
            )
            got = f.conv(history, cur, conv)
            torch.testing.assert_close(history, combined[:, 1:], rtol=0, atol=0)
            close(got[0], unit(q.reshape(b, 1, 24, 128)))
            close(got[1], unit(k.reshape(b, 1, 24, 3, 128)))
            close(got[2], v.reshape(b, 1, 24, 3, 64))
        ctrl = rnd(96, 3072) / 55
        bias = rnd(24)
        rate = -rnd(24).exp()
        beta, decay = f.controls(z, ctrl, bias, rate)
        w1, w2 = F.linear(z, ctrl).split((72, 24), -1)
        close(beta, w1.reshape(b, 1, 24, 3).sigmoid())
        close(decay, (F.softplus(w2 + bias) * rate).exp())
        gate = rnd(512, 3072) / 55
        offset = rnd(512) * 0.1
        prob = F.linear(z[:, 0], gate).sigmoid()
        top = (prob + offset).topk(10, dim=-1).indices
        coef = prob.gather(1, top)
        ids, p = f.route(z, gate, offset)
        torch.testing.assert_close(ids.long(), top)
        close(p, coef * (3.16 / coef.sum(1, keepdim=True)))
        ids, p = f.route(z, torch.zeros_like(gate), torch.zeros_like(offset))
        torch.testing.assert_close(ids.long(), torch.arange(10, device=dev.device).expand(b, -1))
        close(p, torch.full_like(p, 0.316))
        print("fused", b)

    try:
        f.read(x.half(), read, rnd(3072))
    except ValueError:
        pass
    else:
        raise ValueError("accepted a non-FP32 input")


@torch.inference_mode()
def run(lib, idx):
    dev = Device(lib, idx, fused=True)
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
            h.rewind(1, 169)
            view = h.slots(1, 1)
            zero = torch.zeros(1, device=device, dtype=torch.int32)
            got = view.run(zero, 169, width=169)
            torch.testing.assert_close(got, values[1:2, :169], rtol=0, atol=0)
            print("history", hot, start)
        finally:
            h.close()
    # Include repeated indices, evictions, padding, interior slot views,
    # prompt chunks that exceed the window and a reused request.
    h = History(dev, 4, 3097, 2048)
    try:
        h.remember()
        ref = rand(4, 3097, 512).half()
        for base, n in [(0, 4), (1, 2)]:
            hi = base + n
            h.invalidate(base, hi)
            ref[base:hi].neg_()
            view = h.slots(base, n)
            off = 0
            for t in [1377, 1709, 1, 1, 1, 1, 1]:
                pos = torch.full((n,), off, device=device, dtype=torch.int32)
                rows = ref[base:hi, off : off + t].contiguous()
                ids = torch.randint(-3, 3097, (n, 2048), device=device, dtype=torch.int32)
                ids[:, :4] = torch.tensor([-1, 0, 0, 3097], device=device, dtype=torch.int32)
                for repeat in range(2):
                    got = view.run(pos, t, rows if not repeat else None, ids=ids)
                    can = (ids >= 0) & (ids < off + t)
                    expected = torch.gather(
                        ref[base:hi], 1, ids.clamp(0, 3096).long().unsqueeze(-1).expand(-1, -1, 512)
                    )
                    expected[~can] = 0
                    torch.testing.assert_close(got, expected, rtol=0, atol=0)
                off += t
                gathered = view.run(pos, t, width=off)
                torch.testing.assert_close(gathered, ref[base:hi, :off], rtol=0, atol=0)
        for length in (2235, 169):
            h.rewind(1, length)
            view = h.slots(1, 1)
            zero = torch.zeros(1, device=device, dtype=torch.int32)
            got = view.run(zero, length, width=length)
            torch.testing.assert_close(got, ref[1:2, :length], rtol=0, atol=0)
            ids = torch.randint(length, (1, 2048), device=device, dtype=torch.int32)
            got = view.run(zero, length, ids=ids)
            torch.testing.assert_close(
                got,
                torch.gather(ref[1:2], 1, ids.long().unsqueeze(-1).expand(-1, -1, 512)),
                rtol=0,
                atol=0,
            )
        print("remember", off)
    finally:
        h.close()
    for k, n in [(768, 1024), (3072, 256), (4096, 128), (12288, 64)]:
        source = rand(n, k).bfloat16()
        source[0].zero_()
        source[1, :32] = torch.arange(-16, 16, device=device)
        source[2, :32] = 1
        source[3, :32] = -1
        layer = Linear(dev, source, bits=4)
        octets = layer.weights.reshape(-1, 4)
        q = torch.cat([octets & 15, octets >> 4], 1).float().view(n, -1, 32) - 8
        reconstructed = q * layer.scale[..., None]
        expanded = layer.restore(0, n)
        torch.testing.assert_close(expanded, reconstructed.half().view(n, k), rtol=0, atol=0)
        w = source.float().view(n, -1, 32)
        hi = w.amax(-1, keepdim=True)
        lo = w.amin(-1, keepdim=True)
        d = (-torch.where(lo.abs() > hi.abs(), lo, hi) / 8).half().float()
        simple = (w / torch.where(d == 0, 1, d)).round().clamp_(-8, 7) * d
        loss = (reconstructed - w).square().sum(-1)
        initial = (simple - w).square().sum(-1)
        if (loss > initial * (1 + 1e-5) + 1e-8).any():
            raise ValueError("W4 scale fit regressed")
        for b in (1, 2, 3, 4, 7):
            x = rand(b, k)
            x[0, :32].zero_()
            actual = layer(x)
            if b <= 4:
                gx = x.view(b, -1, 32)
                scale = gx.abs().amax(-1) * (1 / 127)
                a = (gx / scale.clamp_min(1e-30)[..., None]).round()
                ref = torch.einsum("btk,ntk->bnt", a, q)
                ref = (ref * (scale[:, None, :] * layer.scale[None, :, :].float())).sum(-1)
            else:
                ref = torch.nn.functional.linear(x.half(), expanded).float()
            e = error(actual, ref)
            if e > 0.0001 or not torch.isfinite(actual).all():
                raise ValueError(("w4", b, k, e))
        print("w4", k, n, round(loss.sum().item() / initial.sum().item(), 6))
    verify_fusion(dev)
    print("verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lib")
    p.add_argument("--device", type=int, default=0)
    o = p.parse_args()
    run(o.lib, o.device)
