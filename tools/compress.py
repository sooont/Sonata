"""Offline pruning, distillation and packed W4 experiments for PocketRoute."""
import argparse
import copy
import struct
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from train import D, E, H, ROOT, V, Decoder, evaluate, example


def teacher():
    raw = (ROOT / "models/reverse.pr").read_bytes()
    net = Decoder()
    assert sys.byteorder == "little" and raw[:4] == b"PR01"
    w = torch.frombuffer(bytearray(raw[4:]), dtype=torch.float32)
    assert w.numel() == sum(p.numel() for p in net.parameters())
    torch.nn.utils.vector_to_parameters(w, net.parameters())
    return net.eval().requires_grad_(False)


# 1. Remove channels physically. Row j in A connects to column j in B.
@torch.no_grad()
def thin(a, b, keep):
    score = a.weight.norm(dim=1) * b.weight.norm(dim=0)
    idx = score.topk(keep).indices.sort().values
    left = nn.Linear(a.in_features, keep, bias=False)
    right = nn.Linear(keep, b.out_features, bias=False)
    left.weight.copy_(a.weight[idx])
    right.weight.copy_(b.weight[:, idx])
    return left, right


def prune(net, hidden, value):
    student = copy.deepcopy(net)
    for i in range(E):
        student.up[i], student.down[i] = thin(net.up[i], net.down[i], hidden)
    if value != D:
        student.v, student.o = thin(net.v, net.o, value)
    return student


# 2. Same starting parameters and input batches. Change only the loss.
def recover(start, ref, batches, alpha, temp):
    student = copy.deepcopy(start).train().requires_grad_(True)
    opt = torch.optim.AdamW(student.parameters(), lr=0.002)
    for batch in batches:
        ids = batch[:, :-1]
        logits = student(ids)[0][:, 4:].reshape(-1, V)
        hard = F.cross_entropy(logits, batch[:, 5:].reshape(-1))
        loss = hard
        if alpha > 0:
            with torch.no_grad():
                target = ref(ids)[0][:, 4:].reshape(-1, V)
            soft = F.kl_div(F.log_softmax(logits / temp, -1),
                            F.softmax(target / temp, -1), reduction="batchmean")
            loss = (1 - alpha) * hard + alpha * temp**2 * soft
        opt.zero_grad()
        loss.backward()
        opt.step()
    return student.eval().requires_grad_(False)


# 3. W4 for the experts only. Store one FP16 scale per 8 weights.
def pack4(w):
    x = w.reshape(-1, 8)
    s = (x.abs().amax(1, keepdim=True) / 7).half()
    if not torch.isfinite(s).all():
        raise ValueError("FP16 scale overflow")
    q = (x / torch.where(s == 0, 1., s.float())).round().clamp(-7, 7)
    code = (q + 7).byte()
    pairs = code[:, ::2] | (code[:, 1::2] << 4)
    raw = s.numpy().tobytes() + pairs.numpy().tobytes()
    assert torch.equal(unpack4(raw, w.numel()), (q * s.float()).flatten())
    return raw


def unpack4(raw, n):
    data = bytearray(raw)
    s = torch.frombuffer(data, dtype=torch.float16, count=n // 8)
    pairs = torch.frombuffer(data, dtype=torch.uint8, offset=n // 4)
    code = torch.stack([pairs & 15, pairs >> 4], 1).view(-1, 8)
    if (code == 15).any() or s.signbit().any() or not s.isfinite().all():
        raise ValueError("Invalid W4 data")
    return ((code.float() - 7) * s.float()[:, None]).flatten()


def expert(name):
    return name.startswith(("up.", "down."))


@torch.no_grad()
def encode(net, bits):
    raw = struct.pack("<4sBBB", b"PRC1", net.up[0].out_features, net.v.out_features, bits)
    for name, p in net.named_parameters():
        raw += pack4(p) if bits == 4 and expert(name) else p.numpy().tobytes()
    return raw


@torch.no_grad()
def decode(raw):
    if len(raw) < 7 or sys.byteorder != "little":
        raise ValueError("Expected a PRC1 header on a little-endian CPU")
    magic, h, v, bits = struct.unpack("<4sBBB", raw[:7])
    if magic != b"PRC1" or h not in (8, 16, 24, 32, 40, 48) or v not in range(1, D+1) or bits not in (4, 32):
        raise ValueError("Invalid PRC1 header")
    net = prune(Decoder(), h, v)
    pos = 7
    for name, p in net.named_parameters():
        quant = bits == 4 and expert(name)
        n = p.numel()
        end = pos + (n * 3 // 4 if quant else n * 4)
        part = raw[pos:end]
        if len(part) != end - pos:
            raise ValueError("Truncated file")
        vals = unpack4(part, n) if quant else torch.frombuffer(bytearray(part), dtype=torch.float32)
        if not vals.isfinite().all():
            raise ValueError("Non-finite weights")
        p.copy_(vals.view_as(p))
        pos = end
    if pos != len(raw):
        raise ValueError("Extra data")
    return net.eval().requires_grad_(False)


@torch.no_grad()
def report(tag, model, bits, held, reference, dest=None):
    raw = encode(model, bits)
    if dest:
        dest.write_bytes(raw)
        raw = dest.read_bytes()
    net = decode(raw)
    if bits == 32:
        assert all(torch.equal(p, q) for p, q in zip(model.parameters(), net.parameters()))
    z = net(example(held)[:, :-1])[0][:, 4:]
    err = (z - reference).double().square().mean().sqrt().item()
    ok = evaluate(net, held)
    size = sum(p.numel() for p in net.parameters())
    print(f"{tag},{bits},{size},{len(raw)},{ok},{err:.6f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, choices=range(8, H+1, 8), default=8)
    ap.add_argument("--value", type=int, choices=range(1, D+1), default=8)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=3.)
    ap.add_argument("--save", type=Path, help="new path for first seed's distilled W4 student")
    args = ap.parse_args()
    if args.steps < 1 or not 0 < args.alpha <= 1 or args.temp <= 0:
        ap.error("steps and temp must be positive, alpha must be in (0,1]")
    if args.save and args.save.exists():
        ap.error("--save must be a new file")
    ref = teacher()
    digits = torch.tensor([[int(c) for c in f"{i:04}"] for i in range(10000)])
    perm = torch.randperm(10000, generator=torch.Generator().manual_seed(2026))
    train, held = digits[perm[:9000]], digits[perm[9000:]]
    reference = ref(example(held)[:, :-1])[0][:, 4:]
    start = prune(ref, args.hidden, args.value)
    print("method,expert_bits,parameters,file_bytes,exact_of_1000,logit_rmse")
    for name, model in [("teacher", ref), ("experts_only", prune(ref, args.hidden, D)),
                        ("value_only", prune(ref, H, args.value)), ("both", start)]:
        for bits in (32, 4):
            report(name, model, bits, held, reference)
    for i, seed in enumerate(args.seeds):
        rng = torch.Generator().manual_seed(seed)
        samples = torch.randint(len(train), (args.steps, 96), generator=rng)
        batches = [example(train[idx]) for idx in samples]
        for name, alpha in [("labels", 0.), ("distill", args.alpha)]:
            model = recover(start, ref, batches, alpha, args.temp)
            for bits in (32, 4):
                save = args.save if i == 0 and alpha and bits == 4 else None
                report(f"{name}_{seed}", model, bits, held, reference, save)


if __name__ == "__main__":
    main()
