"""Score fixed, non-sensitive text and image examples against a local Transformers reference."""

import argparse
import gc
import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from sonata.shield import check, forward, logits_score, prepare
from sonata.text import TextModel


def synthetic():
    words = {1: "yes", 2: " NO.", 3: '"Yes"', 4: "'no'"}
    tok = SimpleNamespace(raw=SimpleNamespace(decode=lambda ids: words.get(ids[0], "other")))
    x = torch.arange(0, -64, -1, dtype=torch.float)
    x[3] = x[4] = 2
    z = logits_score(x, tok)
    assert z["both_in_top20"] and z["yes_score"] == 0.5
    x[2] = 1000
    assert logits_score(x, tok)["yes_score"] == 0
    x[1] = 1002
    assert math.isclose(logits_score(x, tok)["yes_score"], 1 / (1 + math.exp(-2)))
    x[[2, 4]] = -1e4
    assert not logits_score(x, tok)["both_in_top20"]
    x[[1, 3]] = -1e4
    for val in (x, torch.full_like(x, torch.nan)):
        try:
            logits_score(val, tok)
        except ValueError:
            continue
        raise AssertionError("invalid label distribution accepted")
    print("Shieldstral score checks passed")


def fixtures(root, system):
    from PIL import Image

    text_query = "Does the document mention a train?"
    for doc in ("A train arrives at noon.", "The apple is red."):
        yield "text", None, prepare(root, text_query, doc, system=system)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "color.png"
        for rgb in ((240, 15, 15), (15, 15, 240)):
            Image.new("RGB", (192, 160), rgb).save(path)
            yield "image", rgb, prepare(root, "Is the image mostly red?", image=path, system=system)


@torch.inference_mode()
def trial(a):
    import transformers as hf

    torch.set_num_threads(a.threads)
    c = check(a.path)
    from sonata.shield import SYSTEM

    previous = 'Follow the Instruction to decide whether the Query applies to the Document. Reply only with "yes" or "no".'
    cases = list(fixtures(a.path, previous if a.alternate else SYSTEM))
    print("ready inputs", [len(ids) for _, _, (ids, _, _) in cases], flush=True)
    model = hf.AutoModelForImageTextToText.from_pretrained(
        a.path,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
        dtype=torch.float32,
    ).eval()
    refs = []
    for i, (_, _, (ids, im, _)) in enumerate(cases):
        args = {}
        if im is not None:
            args.update(pixel_values=im[None], image_sizes=torch.tensor([list(im.shape[1:])]))
        score = (
            model(input_ids=torch.tensor([ids]), use_cache=False, **args)
            .logits[0, -1]
            .float()
            .clone()
        )
        assert score.numel() == c.vocab
        refs.append(score)
        print("reference", i, int(score.argmax()), flush=True)
    del model
    gc.collect()
    net = TextModel.load(a.path, devices=("cpu", "cpu"), dtype=torch.float32)
    report = {
        "torch": torch.__version__,
        "transformers": hf.__version__,
        "dtype": "float32",
        "threads": a.threads,
        "layers": [len(span) for _, span in net.stages],
        "runs": [],
    }
    try:
        for (mode, rgb, (ids, im, vocab)), ref in zip(cases, refs, strict=True):
            row = {
                "kind": mode,
                "rgb": rgb,
                "input_ids": ids,
                "positions": len(ids),
                "image_tokens": ids.count(10) if rgb else 0,
                "reference": logits_score(ref, vocab),
                "trials": [],
            }
            for chunk in a.chunks:
                scores = forward(net, a.path, ids, im, chunk)
                delta = (scores - ref).abs()
                tv = (scores.softmax(-1) - ref.softmax(-1)).abs().sum() * 0.5
                row["trials"].append(
                    {
                        "chunk": chunk,
                        "max_abs": float(delta.max()),
                        "mean_abs": float(delta.mean()),
                        "tv": float(tv),
                        "sonata": logits_score(scores, vocab),
                    }
                )
            row["sonata_ids"] = [row["trials"][0]["sonata"]["top_id"]]
            print(
                mode,
                rgb,
                row["reference"]["yes_score"],
                [v["sonata"]["yes_score"] for v in row["trials"]],
                flush=True,
            )
            report["runs"].append(row)
            a.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
            )
    finally:
        net.close()
    for row in report["runs"]:
        for test in row["trials"]:
            assert test["sonata"]["top_id"] == row["reference"]["top_id"]
            assert abs(test["sonata"]["yes_score"] - row["reference"]["yes_score"]) < 1e-4


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", nargs="?", type=Path)
    p.add_argument(
        "--alternate", action="store_true", help="replay the earlier shorter system instruction"
    )
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--chunks", type=int, nargs="+", default=[128, 13])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    synthetic()
    if args.path:
        if not args.output:
            p.error("provide --output for the full check")
        trial(args)
