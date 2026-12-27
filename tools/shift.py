"""Does the MoE branch matter? Reverse four digits, then add 1,2,3,4 mod 10."""
import argparse
import copy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from compress import encode, decode
from train import D, H, V, Decoder, rms


def target(digits):
    return (digits.flip(1) + torch.arange(1, 5)) % 10


def inputs(digits):
    return torch.cat([digits, torch.full((len(digits), 1), 10)], dim=1)


def bypass(net):
    out = copy.deepcopy(net)
    out.router = out.up = out.down = None
    return out


class DenseControl(Decoder):
    """Same active FFN width as two selected 48-channel experts, no routing."""
    def __init__(self, initial):
        super().__init__()
        self.load_state_dict(initial.state_dict())
        self.router = None
        self.up = nn.Linear(D, 2*H, bias=False)
        self.down = nn.Linear(2*H, D, bias=False)
        # Initialize as an equal mixture of the first two experts.
        with torch.no_grad():
            self.up.weight.copy_(torch.cat([initial.up[i].weight for i in (0, 1)]))
            self.down.weight.copy_(0.5 * torch.cat([initial.down[i].weight for i in (0, 1)], 1))

    def finish(self, x):
        y = x + self.down(F.relu(self.up(rms(x))))
        return self.head(rms(y)), None


@torch.no_grad()
def exact(net, digits):
    ids = inputs(digits)
    for _ in range(4):
        guess = net(ids)[0][:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, guess], dim=1)
    return int((ids[:, 5:] == target(digits)).all(-1).sum())


def experiment(seed, steps, train, held):
    torch.manual_seed(seed)
    moe = Decoder()
    # Pre-generate identical batches before constructing either control.
    samples = torch.randint(len(train), (steps, 96))
    no_experts = bypass(moe)
    dense = DenseControl(moe)
    nets = (moe, no_experts, dense)
    opts = [torch.optim.AdamW(m.parameters(), lr=0.005) for m in nets]
    for step, index in enumerate(samples, 1):
        digits = train[index]
        truth = target(digits)
        ids = torch.cat([inputs(digits), truth[:, :-1]], dim=1)
        for model, opt in zip(nets, opts):
            logits = model(ids)[0][:, 4:]
            loss = F.cross_entropy(logits.reshape(-1, V), truth.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if step % 200 == 0 or step == steps:
            raw = encode(moe, 4)
            quant = decode(raw)
            variants = (moe, quant, bypass(quant), no_experts, dense)
            print(seed, step, *(exact(m, held) for m in variants), sep=",", flush=True)
    return raw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[37, 38, 39])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--save", type=Path, help="new path for first seed's W4 model")
    args = ap.parse_args()
    if args.steps < 1:
        ap.error("steps must be positive")
    if args.save and args.save.exists():
        ap.error("--save must be a new file")
    digits = torch.tensor([[int(c) for c in f"{i:04}"] for i in range(10000)])
    perm = torch.randperm(10000, generator=torch.Generator().manual_seed(2026))
    print("seed,steps,moe_fp32,moe_w4,bypass_w4,attention_retrained,dense_retrained")
    for i, seed in enumerate(args.seeds):
        data = experiment(seed, args.steps, digits[perm[:9000]], digits[perm[9000:]])
        if i == 0 and args.save:
            with args.save.open("xb") as out:
                out.write(data)


if __name__ == "__main__":
    main()
