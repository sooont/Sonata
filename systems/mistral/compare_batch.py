"""Replay identical histories through each decoder and test masked storage independence."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from bench import PROMPTS

from sonata.batch import TextBatch
from sonata.local import tokenize
from sonata.text import TextModel


def compare(ref, y):
    a, b = ref.float(), y.float()
    if not torch.isfinite(b).all():
        raise ValueError("non-finite scores")
    diff = (a - b).abs()
    tv = (a.softmax(-1) - b.softmax(-1)).abs().sum(-1) / 2
    pairs = a.topk(2, dim=-1).values
    delta = pairs[..., 0] - pairs[..., 1]
    changed = a.argmax(-1) != b.argmax(-1)
    rows = [
        {
            "step": t + 1,
            "lane": r,
            "margin": float(delta[t, r]),
            "tv": float(tv[t, r]),
            "reference": int(a[t, r].argmax()),
            "actual": int(b[t, r].argmax()),
        }
        for t, r in changed.nonzero().tolist()
    ]
    return {
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "max_tv": float(tv.max()),
        "mean_tv": float(tv.mean()),
        "changes": rows,
        "positions": changed.numel(),
    }


@torch.inference_mode()
def main(args):
    ids, _, _ = tokenize(args.path, PROMPTS, True)
    c = max(map(len, ids))
    rows = len(ids)
    limit = c + args.tokens - 1
    net = TextModel.load(
        args.path, devices=args.devices.split(","), dtype=getattr(torch, args.dtype)
    )
    per_lane = []
    for x in ids:
        cache = net.cache(limit)
        scores = []
        for _ in range(args.tokens):
            y = net.forward(x, cache, last_only=True)
            scores.append(y[0].cpu())
            x = [int(y[0].argmax())]
        per_lane.append(torch.stack(scores))
    ref = torch.stack(per_lane, dim=1)
    forced = ref.argmax(-1)
    offsets = [c - len(p) for p in ids]
    result = {
        "dtype": args.dtype,
        "torch": torch.__version__,
        "devices": args.devices,
        "input_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "vocab": ref.shape[2],
        "tokens": args.tokens,
    }

    def compute(runner, pad):
        for part in runner.parts:
            part.offset.copy_(torch.tensor(offsets))
            for k, v in part.kv:
                k.fill_(pad % 17)
                v.fill_(-(pad % 17))
        x = torch.tensor([[pad] * o + p for o, p in zip(offsets, ids, strict=True)])
        for part in runner.parts:
            x = part.prefill(x, 0, c)
        out = [x.cpu()]
        for i in range(args.tokens - 1):
            x = forced[i, :, None]
            for part in runner.parts:
                x = part.decode(x, c + i)
            out.append(x.cpu())
        return torch.stack(out)

    for key, capture in [("batch", False), ("graph", True)]:
        batch = TextBatch(net, rows, limit, capture=capture)
        logits = compute(batch, 0)
        check = compute(batch, net.config.vocab - 1)
        result[key] = compare(ref, logits)
        result[key]["masked_storage_equal"] = torch.equal(check, logits)
        if not torch.equal(check, logits):
            raise ValueError("masked storage or repeated graph changed output")
        if not capture:
            eager = logits
        else:
            result["batch_vs_graph"] = compare(eager, logits)
        print(key, result[key], flush=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--devices", default="cuda:0")
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
