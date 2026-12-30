"""Compare local W4 and BF16 next-token distributions at identical prefixes."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import torch

from sonata.local import tokenize
from sonata.text import TextModel


@torch.inference_mode()
def metrics(ref, pred, ids):
    if ref.shape != pred.shape or len(ids) != len(ref):
        raise ValueError("unaligned reference and candidate")
    gold = torch.tensor(ids, dtype=torch.long, device=pred.device)[:, None]
    lp = ref.to(device=pred.device).float().log_softmax(-1)
    lq = pred.float().log_softmax(-1)
    p, q = lp.exp(), lq.exp()
    values = {
        "nll_ref": -lp.gather(1, gold),
        "nll_w4": -lq.gather(1, gold),
        "kl": (p * (lp - lq)).sum(-1),
        "tv": (p - q).abs().sum(-1) * 0.5,
    }
    result = {k: float(x.double().sum()) for k, x in values.items()}
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("non-finite logits")
    result["same"] = int((lp.argmax(-1) == lq.argmax(-1)).sum())
    result["tokens"] = len(ids)
    return result


def summarize(rows):
    total = {k: sum(x[k] for x in rows) for k in rows[0]}
    n = total["tokens"]
    return {
        "tokens": n,
        "same": total["same"],
        "agreement": total["same"] / n,
        "perplexity_ref": math.exp(total["nll_ref"] / n),
        "perplexity_w4": math.exp(total["nll_w4"] / n),
        "kl": total["kl"] / n,
        "tv": total["tv"] / n,
    }


@torch.inference_mode()
def compare(args):
    torch.set_num_threads(4)
    raw = json.loads(args.prompts.read_bytes())[args.key]
    texts, _, _ = tokenize(args.checkpoint, raw, False)
    if not texts or any(len(x) < 2 for x in texts):
        raise ValueError("each sample must provide at least one prediction")
    report = {
        "torch": torch.__version__,
        "inputs_sha256": hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
        "documents": len(texts),
        "runs": [],
    }
    base = TextModel.load(args.checkpoint, devices=[args.reference], dtype=torch.bfloat16)
    for group in args.groups:
        approx = TextModel.load(
            args.checkpoint, devices=[args.device], dtype=torch.bfloat16, w4=group
        )
        rows = []
        for ids in texts:
            p = base.forward(ids[:-1])
            q = approx.forward(ids[:-1])
            rows.append(metrics(p, q, ids[1:]))
            del p, q
        del approx
        gc.collect()
        torch.cuda.empty_cache()
        stats = summarize(rows)
        print(group, stats, flush=True)
        report["runs"].append({"group": group, "summary": stats, "rows": rows})
    if args.output:
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--reference", default="cuda:0")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--groups", type=int, choices=[32, 64, 128, 256], nargs="+", default=[128, 32])
    p.add_argument(
        "--prompts",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "nano/data/transfer_prompts.json",
    )
    p.add_argument("--key", default="daily")
    p.add_argument("--output", type=Path)
    compare(p.parse_args())
