"""Run two generated RGB fixtures with identical token IDs using a local multimodal checkpoint."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import torch

from sonata.text import TextModel
from sonata.vision import image_prompt, project


def fixtures(root):
    from PIL import Image

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "patch.png"
        for rgb in ((232, 24, 24), (24, 24, 232)):
            Image.new("RGB", (132, 100), color=rgb).save(path)
            ids, pixels, vocab = image_prompt(
                root, path, "What color is the whole image? Reply with one word."
            )
            rows.append((rgb, ids, pixels, vocab))
    if rows[0][1] != rows[1][1]:
        raise AssertionError("fixtures should differ only in pixel values")
    return rows


def reference(root, rows):
    import transformers as hf

    model = hf.AutoModelForImageTextToText.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
        dtype=torch.float32,
    ).eval()
    scores = []
    for _, ids, im, _ in rows:
        logits = model(
            input_ids=torch.tensor([ids]),
            pixel_values=im[None],
            image_sizes=torch.tensor([list(im.shape[1:])]),
            use_cache=False,
        ).logits[0]
        scores.append(logits.float().cpu())
    return scores, hf.__version__


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    rows = fixtures(a.path)
    targets = None
    dtype = getattr(torch, a.dtype)
    devices = a.devices.split(",")
    info = {"torch": torch.__version__, "devices": devices, "dtype": a.dtype, "runs": []}
    if a.compare:
        targets, info["transformers"] = reference(a.path, rows)
        gc.collect()
        print("reference ready", flush=True)
    data = [project(a.path, ids, im, devices[0], dtype) for _, ids, im, _ in rows]
    net = TextModel.load(
        a.path, dtype=dtype, devices=devices, counts=a.layers, expert_cache_mib=a.expert_cache_mib
    )
    info["layers"] = [len(group) for _, group in net.stages]
    info["decoder"] = net.config.family
    try:
        for i, (rgb, ids, pixels, vocab) in enumerate(rows):
            result = {
                "rgb": rgb,
                "shape": list(pixels.shape),
                "image_tokens": len(data[i].positions),
                "input_ids": ids,
                "positions": len(ids),
            }
            if targets is not None:
                cache = net.cache(len(ids))
                cache.image = data[i]
                scores = torch.cat(
                    [
                        net.forward(ids[k : k + 9], cache).float().cpu()
                        for k in range(0, len(ids), 9)
                    ]
                )
                target = targets[i]
                delta = (scores - target).abs()
                result["top1_equal"] = int((scores.argmax(-1) == target.argmax(-1)).sum())
                result["max_abs"] = float(delta.max())
                result["mean_abs"] = float(delta.mean())
                result["first_choice_equal"] = bool(scores[-1].argmax() == target[-1].argmax())
            out = net.generate(
                ids, stop=[vocab.eos], images=[data[i]], max_new_tokens=a.steps, chunk_size=16
            )
            result["sonata_ids"] = out
            result["ended"] = out[-1] == vocab.eos
            text = vocab.raw.decode([t for t in out if t != vocab.eos])
            print(rgb, repr(text)[:128], result, flush=True)
            info["runs"].append(result)
        info["different_outputs"] = info["runs"][0]["sonata_ids"] != info["runs"][1]["sonata_ids"]
        a.output.write_text(json.dumps(info, allow_nan=False, indent=2) + "\n", encoding="utf8")
    finally:
        net.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--compare", action="store_true", help="compare HF FP32 prompt logits on CPU")
    p.add_argument("--devices", default="cpu")
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--expert-cache-mib", type=int)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
