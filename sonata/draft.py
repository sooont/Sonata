"""Greedy EAGLE decoding. Proposals are emitted only where the target agrees."""

import torch
from torch.nn import functional as F

from . import draft_config
from .mistral import read_config
from .text_ops import Cache, Positions, block, norm
from .text_plan import layer_sizes
from .text_weights import Weights, checkpoint


class Draft:
    """The target owns both vocabulary matrices. Only projected hidden vectors cross devices."""

    @classmethod
    def load(cls, root, model, device):
        p = read_config(root)
        with checkpoint(root) as tensors:
            return cls(p, tensors, model, device, model.dtype)

    @torch.inference_mode()
    def __init__(self, p, data, model, device, dtype):
        self.c = c = draft_config.config(p)
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = model
        if model is not None:
            validate(p, model.config)
        weights = Weights(data, c, dtype, draft=True)
        self.fusion = weights.read("archive.eagle_linear.weight", (c.dim, 2 * c.dim), device)
        self.layers = [weights.layer(i, device) for i in range(c.layers)]
        self.end = weights.read("model.norm.weight", (c.dim,), device)
        self.pos = Positions(c, device) if model is not None else None

    def cache(self, limit):
        if limit > self.c.context:
            raise ValueError("prompt and generation exceed EAGLE context")
        return Cache(limit, self.c.layers)

    def advance(self, tokens, hidden, cache):
        if len(tokens) != len(hidden) or not tokens:
            raise ValueError("one next-token embedding is required per hidden vector")
        lookup = self.model.embed
        embeddings = F.embedding(torch.tensor(tokens, device=lookup.device), lookup)
        x = F.linear(
            torch.cat((embeddings.to(self.device), hidden.to(self.device)), dim=1), self.fusion
        )
        end = cache.length + len(tokens)
        table = self.pos.table(cache.length, end, self.dtype)
        for i, w in enumerate(self.layers):
            x = block(self.c, i, w, x, cache, table)
        cache.length = end
        return norm(x[-1:], self.end, self.c.eps)

    def propose(self, hidden):
        head = self.model.head
        return int(F.linear(hidden.to(head.device), head).argmax().item())


def validate(p, c):
    match = draft_config.target(p)
    if not match or (c.family, c.layers, c.dim, c.vocab) != (
        match[0],
        match[1],
        p["dim"],
        p["vocab_size"],
    ):
        raise ValueError("draft does not match the target family, layer count, width or vocabulary")


def footprint(p, dtype, capacity):
    d = draft_config.config(p)
    unit = 4 if dtype == torch.float32 else 2
    return sum(layer_sizes(d, unit, capacity)) + unit * (2 * d.dim * d.dim + d.dim)


@torch.inference_mode()
def speculative(model, draft, prompt, limit, stops, chunk, lookahead):
    """Verify each proposed span in one target pass and rewind the unaccepted KV suffix."""
    if not prompt or min(limit, chunk, lookahead) < 1:
        raise ValueError("empty prompt or invalid speculative decoding limits")
    capacity = len(prompt) + limit - 1
    tc = model.cache(capacity)
    dc = draft.cache(capacity)
    tc.capture_hidden = True
    info = {"proposed": 0, "accepted": 0, "target_rounds": 0, "lookahead": lookahead}
    last = None
    for start in range(0, len(prompt), chunk):
        ids = prompt[start : start + chunk]
        y = model.forward(ids, tc, last_only=True)
        shifted = prompt[start + 1 : start + len(ids) + 1]
        if start + len(ids) == len(prompt):
            initial = int(y[-1].argmax().item())
            shifted = [*shifted, initial]
        last = draft.advance(shifted, tc.hidden, dc)
    out = [initial]
    while len(out) < limit and out[-1] not in stops:
        base = tc.length
        if base != dc.length:
            raise RuntimeError("draft and target cache positions disagree")
        proposed = []
        # Reserve room for one target token, including at the context boundary.
        count = min(lookahead, limit - len(out) - 1)
        for j in range(count):
            guess = draft.propose(last)
            proposed.append(guess)
            if guess in stops:
                break
            if j + 1 < count:
                last = draft.advance([guess], last, dc)
        verified = model.forward([out[-1], *proposed], tc).argmax(-1).tolist()
        info["target_rounds"] += 1
        info["proposed"] += len(proposed)
        emit = []
        for j, actual in enumerate(verified):
            emit.append(actual)
            if j == len(proposed) or proposed[j] != actual:
                break
            info["accepted"] += 1
            if actual in stops:
                break
        out.extend(emit)
        if len(out) == limit or out[-1] in stops:
            break
        # Rebuild the accepted draft suffix with target features, never with stale guesses.
        tc.length = base + len(emit)
        dc.length = base
        last = draft.advance(emit, tc.hidden[: len(emit)], dc)
    return out, info
