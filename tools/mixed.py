"""PocketRoute. Compare expert precision assignments without downloading a model."""
import argparse
import copy
import sys
import torch
from train import ROOT, Decoder, E, example, evaluate


def roundtrip(w, bits, group):
    """Per row, pack the first value in the low bits. Return FP32 and payload size."""
    if bits == 32:
        return w, w.numel() * 4
    n = group or w.shape[1]
    assert bits in (2, 4) and w.shape[1] % n == 0 and n % 4 == 0
    x = w.reshape(-1, n)
    k = (1 << (bits - 1)) - 1
    scale = (x.abs().amax(dim=1, keepdim=True) / k).half()
    if not scale.isfinite().all():
        raise ValueError("scale exceeds FP16")
    safe = torch.where(scale == 0, 1.0, scale.float())
    q = (x / safe).round().clamp(-k, k).int()

    # Signed codes use an offset. For 2 bits, 00, 01, 10 mean -1, 0, 1.
    shifts = torch.arange(0, 8, bits, dtype=torch.int32)
    codes = (q + k).reshape(-1, 8 // bits)
    packed = (codes << shifts).sum(1).to(torch.uint8)
    decoded = ((packed.int()[:, None] >> shifts) & ((1 << bits) - 1)) - k
    decoded = decoded.reshape_as(q)
    assert torch.equal(q, decoded)
    return (decoded * scale.float()).reshape_as(w), packed.numel() + scale.numel() * 2


def load():
    raw = (ROOT / "models/reverse.pr").read_bytes()
    model = Decoder().eval()
    assert sys.byteorder == "little" and raw[:4] == b"PR01"
    flat = torch.frombuffer(bytearray(raw[4:]), dtype=torch.float32)
    assert flat.numel() == sum(p.numel() for p in model.parameters())
    torch.nn.utils.vector_to_parameters(flat, model.parameters())
    trace = torch.tensor([[float(v) for v in line.split()] for line in
                          (ROOT / "models/reference.txt").read_text().splitlines()])
    logits, routes = model(trace[None, :, 0].long())
    assert torch.equal(routes[0], trace[:, 1:3].long())
    torch.testing.assert_close(logits[0], trace[:, 3:], atol=1e-4, rtol=0)
    return model


def measure(base, digits, group, test):
    ids = example(digits)[:, :-1]
    logits, routes = base(ids)
    ref = logits[:, 4:]  # four steps that predict answer digits, including '='
    hits = routes[:, 4:].flatten().bincount(minlength=E)
    print("FP32 top-2 hits E0..E3", hits.tolist())
    print("bits(E0..E3)       expert_bytes   logit_RMSE   exact")
    errors = {}
    single = [tuple(4 if i == e else 32 for i in range(E)) for e in range(E)]
    mixed = [tuple(4 if i == e else 2 for i in range(E)) for e in range(E)]
    for plan in [(32,) * E, *single, (4,) * E, (2,) * E, *mixed]:
        model = copy.deepcopy(base)
        size = 0
        for e, bits in enumerate(plan):
            for mat in (model.up[e], model.down[e]):
                restored, count = roundtrip(mat.weight, bits, group)
                mat.weight.copy_(restored)
                size += count
        z, path = model(ids)
        assert torch.equal(path, routes)  # one layer, router precedes these weights
        err = (z[:, 4:] - ref).double().square().mean().sqrt().item()
        errors[plan] = err
        exact = f"{evaluate(model, digits)}/{len(digits)}" if test else "-"
        print(f"{str(plan):18s} {size:12d}   {err:.8f}   {exact}")
    return hits, [errors[p] for p in mixed]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=int, choices=[4, 8, 16, 0], default=16,
                        help="weights per FP16 scale, 0 for a whole row")
    group = parser.parse_args().group
    base = load()
    digits = torch.tensor([[int(c) for c in f"{i:04}"] for i in range(10000)])
    order = torch.randperm(10000, generator=torch.Generator().manual_seed(2026))
    print("Group", group or "row", "| torch", torch.__version__)
    print("Calibration (1000 from training split)")
    hits, error = measure(base, digits[order[:1000]], group, False)
    hot = int(hits.argmax())
    best = min(range(E), key=error.__getitem__)
    print(f"Selected on calibration: most used E{hot}, lowest mixed RMSE E{best}")
    print("Held out")
    _, result = measure(base, digits[order[9000:]], group, True)
    print(f"Held-out RMSE change vs frequency: {(result[best] / result[hot] - 1):+.2%}")


if __name__ == "__main__":
    main()
