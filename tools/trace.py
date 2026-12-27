"""Compare four decoding paths on a single input. Run without training."""
import argparse
import torch
from train import ROOT
from compress import teacher, prune, encode, decode


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("digits", nargs="?", default="3702")
    args = ap.parse_args()
    if len(args.digits) != 4 or not args.digits.isascii() or not args.digits.isdigit():
        ap.error("enter four digits, e.g. 3702")
    ref = teacher()
    for name, model in [
        ("teacher", ref),
        ("experts only", prune(ref, 8, 32)),
        ("value only", prune(ref, 48, 8)),
        ("both + W4", decode(encode(prune(ref, 8, 8), 4))),
        ("distilled + W4", decode((ROOT / "models/student.prc").read_bytes())),
    ]:
        ids = [int(c) for c in args.digits] + [10]
        print(name)
        for _ in range(4):
            logits, routes = model(torch.tensor([ids]))
            scores, best = logits[0, -1].topk(2)
            prefix = "".join("0123456789="[i] for i in ids)
            print(f"  {prefix:8s} experts={routes[0,-1].tolist()} "
                  f"next={int(best[0])} runner_up={int(best[1])} "
                  f"gap={float(scores[0]-scores[1]):.3f}")
            ids.append(int(best[0]))
        print("  output", "".join("0123456789="[i] for i in ids[5:]))


if __name__ == "__main__":
    main()
