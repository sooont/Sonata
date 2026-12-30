"""Score one yes/no question about a local document with Shieldstral."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from .audit import audit_local
from .local import catalog
from .mistral import TextConfig, read_config
from .service import TextVocab, native_tokenizer
from .text import TextModel
from .text_plan import choose
from .vision import project

MODEL = "mistralai/Shieldstral-1.0-3B"
# Fixed template in the reference example, https://huggingface.co/mistralai/Shieldstral-1.0-3B
SYSTEM = 'Judge whether the Document meets the requirements based on the Query and the Instruction provided. Note that the answer can only be "yes" or "no".'
INSTRUCTION = "Use only the content of this document as evidence."


def logits_score(logits, vocab):
    """Normalize the highest scoring affirmative and negative tokens in the top 20.

    A missing class has no mass inside this shortlist. Report shortlist coverage
    so that a saturated score is never confused with a calibrated probability.
    """
    if logits.ndim != 1 or len(logits) < 20 or not torch.isfinite(logits).all():
        raise ValueError("expected finite next-token logits")
    z, indices = logits.float().topk(20)
    best = {}
    for value, token in zip(z.tolist(), indices.tolist(), strict=True):
        word = vocab.raw.decode([token]).strip().lower()
        for label in ("yes", "no"):
            if (
                word in (label, label + ".", '"' + label + '"', "'" + label + "'")
                and label not in best
            ):
                best[label] = (value, token)
    if not best:
        raise ValueError("no yes or no label in the top 20")
    if len(best) == 2:
        gap = best["yes"][0] - best["no"][0]
        p = math.exp(-abs(gap))
        score = 1 / (1 + p) if gap >= 0 else p / (1 + p)
    else:
        score = float("yes" in best)
    return {
        "yes_score": score,
        "both_in_top20": len(best) == 2,
        "label_ids": {label: token for label, (_, token) in best.items()},
        "top_id": int(indices[0]),
    }


def prepare(root, query, document="", image=None, *, instruction=INSTRUCTION, system=SYSTEM):
    from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
    from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    if not all(t.strip() for t in (query, instruction, system)) or (
        not document.strip() and not image
    ):
        raise ValueError("supply a yes/no query and a document, an image, or both")
    path = native_tokenizer(root)
    if not path:
        raise ValueError("missing local tokenizer")
    vocab = TextVocab(path)
    head = f"<Instruct>: {instruction}\n\n<Query>: {query}\n\n<Document>: "
    if image:
        from PIL import Image, ImageOps

        with Image.open(image) as source:
            if source.width * source.height > 40000000:
                raise ValueError("image is larger than 40 megapixels")
            pixels = ImageOps.exif_transpose(source).convert("RGB")
        content = [TextChunk(text=head), ImageChunk(image=pixels)]
        if document:
            content.append(TextChunk(text=" " + document))
    else:
        content = head + document
    request = ChatCompletionRequest(
        messages=[SystemMessage(content=system), UserMessage(content=content)]
    )
    encoded = vocab.encoder.encode_chat_completion(request)
    if len(encoded.images or []) != int(bool(image)):
        raise ValueError("unexpected processed image count")
    return list(encoded.tokens), torch.tensor(encoded.images[0]) if image else None, vocab


def check(root):
    record = next(r for r in catalog() if r["id"] == MODEL)
    if (
        hashlib.sha256((root / record["config"]).read_bytes()).hexdigest()
        != record["config_sha256"]
        or audit_local(root)["header_sha256"] != record["header_sha256"]
    ):
        raise ValueError(
            "score requires the catalogued Shieldstral configuration and tensor layout"
        )
    return TextConfig(read_config(root))


@torch.inference_mode()
def forward(net, root, ids, pixels, chunk=128):
    if not ids or chunk < 1 or len(ids) > net.config.context:
        raise ValueError("invalid token count or chunk size")
    cache = net.cache(len(ids))
    if pixels is not None:
        cache.image = project(root, ids, pixels, net.stages[0][0], net.dtype)
    for start in range(0, len(ids), chunk):
        logits = net.forward(ids[start : start + chunk], cache, last_only=True)
    return logits[-1].float().cpu()


def main(argv):
    p = argparse.ArgumentParser(prog="sonata score", description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--query", required=True)
    p.add_argument("--document", default="")
    p.add_argument("--image", type=Path)
    p.add_argument("--instruction", default=INSTRUCTION)
    p.add_argument("--system", default=SYSTEM)
    p.add_argument("--devices", default="auto")
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    p.add_argument("--w4", type=int, choices=[32, 64, 128, 256], default=0)
    a = p.parse_args(argv)
    if min(a.threads, a.chunk) < 1:
        p.error("threads and chunk must be positive")
    torch.set_num_threads(a.threads)
    try:
        root = a.checkpoint
        c = check(root)
        ids, pixels, vocab = prepare(
            root, a.query, a.document, a.image, instruction=a.instruction, system=a.system
        )
        if len(ids) > c.context:
            p.error("document exceeds the model context")
        dtype, parts = choose(c, a.devices, a.dtype, a.layers, len(ids), a.w4)
        net = TextModel.load(
            root,
            devices=[s.device for s in parts],
            counts=[s.end - s.begin for s in parts],
            dtype=dtype,
            w4=a.w4,
        )
        try:
            result = logits_score(forward(net, root, ids, pixels, a.chunk), vocab)
            print(
                json.dumps(
                    {
                        **result,
                        "input_tokens": len(ids),
                        "image": pixels is not None,
                        "dtype": str(dtype),
                        "w4": a.w4,
                    },
                    allow_nan=False,
                )
            )
        finally:
            net.close()
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        p.error(str(exc))
