"""Train a small decoder on four-digit reversal. No network or external data."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
D, H, E, V, T = 32, 48, 4, 11, 8
torch.set_num_threads(2)
torch.manual_seed(37)


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Embedding(T, D)
        self.q, self.k, self.v, self.o = [nn.Linear(D, D, bias=False) for _ in range(4)]
        self.router = nn.Linear(D, E, bias=False)
        self.up = nn.ModuleList(nn.Linear(D, H, bias=False) for _ in range(E))
        self.down = nn.ModuleList(nn.Linear(H, D, bias=False) for _ in range(E))
        self.head = nn.Linear(D, V, bias=False)

    def forward(self, ids):
        t = ids.size(1)
        x = self.emb(ids) + self.pos(torch.arange(t))
        a = rms(x)
        scores = self.q(a) @ self.k(a).transpose(1, 2) / D**0.5
        mask = torch.ones(t, t, dtype=torch.bool).triu(1)
        x = x + self.o(scores.masked_fill(mask, -torch.inf).softmax(-1) @ self.v(a))
        return self.finish(x)

    def finish(self, x):
        if self.router is None:  # Ablation: feed the residual straight to the output.
            return self.head(rms(x)), None
        a = rms(x)
        top, idx = self.router(a).topk(2, dim=-1)
        weights = x.new_zeros((*x.shape[:2], E))
        weights.scatter_(-1, idx, top.softmax(-1))
        # This reference computes all four outputs; C++ evaluates only the two selected.
        for i in range(E):
            x = x + weights[..., i:i+1] * self.down[i](F.relu(self.up[i](a)))
        return self.head(rms(x)), idx


def example(digits):
    sep = torch.full((len(digits), 1), 10)
    return torch.cat([digits, sep, digits.flip(1)], dim=1)


def save(model, path):
    tensors = [model.emb, model.pos, model.q, model.k, model.v, model.o,
               model.router, *model.up, *model.down, model.head]
    with path.open("wb") as f:
        f.write(b"PR01")
        for layer in tensors:
            f.write(layer.weight.detach().numpy().astype("<f4").tobytes())
    # Export one trace so the native test needs no Python runtime.
    ids = example(torch.tensor([[3, 7, 0, 2]]))[:, :-1]
    logits, routes = model(ids)
    with (path.parent / "reference.txt").open("w", encoding="ascii") as f:
        for tok, pair, row in zip(ids[0], routes[0], logits[0]):
            print(int(tok), *pair.tolist(), *row.tolist(), file=f)


@torch.no_grad()
def evaluate(model, held):
    x = example(held)[:, :5]
    for _ in range(4):
        x = torch.cat([x, model(x)[0][:, -1].argmax(-1, keepdim=True)], dim=1)
    return int((x[:, 5:] == held.flip(1)).all(-1).sum())


if __name__ == "__main__":
    model = Decoder()
    digits = torch.tensor([[int(c) for c in f"{i:04}"] for i in range(10000)])
    split = torch.randperm(10000, generator=torch.Generator().manual_seed(2026))
    train, held = digits[split[:9000]], digits[split[9000:]]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    for step in range(601):
        batch = example(train[torch.randint(len(train), (96,))])
        logits, _ = model(batch[:, :-1])
        loss = F.cross_entropy(logits[:, 4:].reshape(-1, V), batch[:, 5:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(step, round(loss.item(), 5), flush=True)
    print("Held-out exact matches:", evaluate(model, held), "/ 1000")
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "reverse.pr"
    dest.parent.mkdir(exist_ok=True, parents=True)
    save(model, dest)
