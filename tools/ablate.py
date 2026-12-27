"""Probe how much this task actually needs the MoE branch."""
import torch
from train import evaluate, example
from compress import teacher


@torch.no_grad()
def main():
    digits = torch.tensor([[int(c) for c in f"{i:04}"] for i in range(10000)])
    perm = torch.randperm(10000, generator=torch.Generator().manual_seed(2026))
    held = digits[perm[9000:]]
    baseline = teacher()
    zero = teacher()
    for w in zero.down.parameters():
        w.zero_()
    skip = teacher()
    skip.router = skip.up = skip.down = None
    for batch in digits.split(500):
        x = example(batch)[:, :-1]
        assert torch.equal(zero(x)[0], skip(x)[0])
    print("zeroed and bypassed logits equal on all 10000 correct-prefix sequences")
    print("model,parameters,exact_of_1000,exact_of_10000,mean_top2_gap_held")
    for name, m in [("teacher", baseline), ("bypass", skip)]:
        count = sum(p.numel() for p in m.parameters())
        scores = m(example(held)[:, :-1])[0][:, 4:].topk(2).values
        gap = (scores[..., 0] - scores[..., 1]).mean().item()
        total = sum(evaluate(m, b) for b in digits.split(500))
        print(f"{name},{count},{evaluate(m, held)},{total},{gap:.6f}")


if __name__ == "__main__":
    main()
