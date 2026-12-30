"""Exercise a complete embedding checkpoint without retaining expanded CPU copies."""

import argparse
import hashlib
import json
import platform
import tempfile
import time
from pathlib import Path

import torch
from PIL import Image
from tokenizers import Tokenizer

from sonata.embed import Encoder, pixels


def cases(checkpoint):
    colors = ("red", "blue", "green")
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    for color in colors:
        yield "text", tokenizer.encode(f"A {color} background.").ids
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "unit.png"
        frames = []
        for color in colors:
            Image.new("RGB", (117, 71), color).save(path)
            frames.append(pixels(path, 224))
            yield "image", pixels(path)
        yield "frames", torch.stack(frames)


@torch.inference_mode()
def main(a):
    torch.set_num_threads(a.threads)
    report = {
        "platform": platform.system(),
        "torch": torch.__version__,
        "dtype": a.dtype,
        "threads": a.threads,
        "devices": a.devices,
        "stream_weights": a.stream_weights,
        "runs": [],
    }
    vectors = {"text": [], "image": [], "frames": []}
    kind = model = None
    for mode, source in cases(a.path):
        cold = mode != kind
        if cold:
            del model
        start = time.perf_counter()
        if cold:
            model = Encoder.load(
                a.path,
                mode,
                a.devices.split(","),
                getattr(torch, a.dtype),
                stream_weights=a.stream_weights,
            )
            kind = mode
        z = model.encode(source).cpu()
        seconds = time.perf_counter() - start
        if abs(z.norm().item() - 1) > 1.0e-5 or not z.isfinite().all():
            raise ValueError("Expected a finite unit embedding")
        row = {
            "mode": mode,
            "cold": cold,
            "dimension": len(z),
            "seconds": seconds,
            "norm": z.norm().item(),
            "sha256": hashlib.sha256(z.numpy().tobytes()).hexdigest(),
        }
        vectors[mode].append(z)
        report["runs"].append(row)
        print(mode, round(seconds, 3), len(z), flush=True)
    matrix = torch.stack(vectors["image"]) @ torch.stack(vectors["text"]).T
    report.update(
        scores=matrix.tolist(),
        retrieval=matrix.argmax(1).tolist(),
        frame_scores=(vectors["frames"][0] @ torch.stack(vectors["text"]).T).tolist(),
    )
    print("top matches", report["retrieval"], flush=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--devices", default="cpu,cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--stream-weights", action="store_true")
    main(parser.parse_args())
