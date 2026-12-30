"""Compare original Pixtral RGB probes against an independent HF vision and text graph."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import torch
import transformers
from PIL import Image, ImageDraw
from torch.nn import functional as F

from sonata.mistral import read_config
from sonata.text import TextModel
from sonata.text_weights import checkpoint
from sonata.vision import image_prompt, project
from systems.mistral.compare import dense_reference


def tower(p, source):
    v = p["vision_encoder"]
    cfg = transformers.PixtralVisionConfig(
        **v,
        hidden_act="silu",
        rope_parameters={"rope_type": "default", "rope_theta": v["rope_theta"]},
    )
    cfg._attn_implementation = "eager"
    model = transformers.PixtralVisionModel(cfg)
    state = {}
    ops = {
        "q_proj": "wq",
        "k_proj": "wk",
        "v_proj": "wv",
        "o_proj": "wo",
        "up_proj": "w3",
        "gate_proj": "w1",
        "down_proj": "w2",
    }
    h = cfg.hidden_size // cfg.num_attention_heads
    for name in model.state_dict():
        key = "vision_encoder." + ".".join(ops.get(w, w) for w in name.split("."))
        x = source[key].float()
        if key.endswith(("wq.weight", "wk.weight")):
            x = x.view(-1, h // 2, 2, cfg.hidden_size).transpose(1, 2).reshape_as(x)
        state[name] = x
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()

    def params(key):
        return tuple(
            source["vision_language_adapter." + key + suffix].float()
            for suffix in (".weight", ".bias")
        )

    up, down = params("w_in"), params("w_out")

    def run(im):
        z = model(
            pixel_values=im[None], image_sizes=torch.tensor([list(im.shape[1:])])
        ).last_hidden_state[0]
        return F.linear(F.gelu(F.linear(z, *up)), *down)

    return run


def fixtures(root):
    with tempfile.TemporaryDirectory() as tmp:
        fn = Path(tmp) / "fixture.png"
        for kind, size in [("flat", (132, 100)), ("flat", (384, 384)), ("circle", (384, 384))]:
            for rgb in [(232, 24, 24), (24, 24, 232)]:
                if kind == "flat":
                    im = Image.new("RGB", size, rgb)
                    prompt = "What color is the whole image? Reply with one word."
                else:
                    im = Image.new("RGB", size, "white")
                    ImageDraw.Draw(im).ellipse([36, 36, 348, 348], fill=rgb)
                    prompt = "What color is the circle? Reply with one word."
                im.save(fn)
                ids, pixels, tok = image_prompt(root, fn, prompt)
                yield kind, rgb, ids, pixels, tok


@torch.inference_mode()
def main(a):
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("highest")
    p = read_config(a.path)
    all_rows = list(fixtures(a.path))
    info = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dtype": "float32",
        "runs": [],
    }
    with checkpoint(a.path) as src:
        vision = tower(p, src)
        images = []
        for kind, rgb, ids, pixels, _ in all_rows:
            z = vision(pixels)
            aux = project(a.path, ids, pixels, "cpu", torch.float32)
            images.append((z, aux))
            delta = (z - aux.vectors).abs()
            record = {
                "pattern": kind,
                "rgb": rgb,
                "shape": list(pixels.shape),
                "positions": len(ids),
                "patches": len(aux.positions),
                "channel_means": pixels.mean((1, 2)).tolist(),
                "feature_max_abs": float(delta.max()),
                "feature_mean_abs": float(delta.mean()),
            }
            print(record, flush=True)
            info["runs"].append(record)
        del vision
        gc.collect()
        ref = dense_reference(p, src, torch.float32)
        targets = []
        for i, (_, _, ids, _, tok) in enumerate(all_rows):
            z, aux = images[i]
            embeds = ref.get_input_embeddings()(torch.tensor(ids))
            embeds[list(aux.positions)] = z
            expected = ref(inputs_embeds=embeds[None], use_cache=False, logits_to_keep=1).logits[
                0, -1
            ]
            targets.append(expected)
            choices = expected.topk(5).indices.tolist()
            print("HF", i, [tok.raw.decode([t]) for t in choices], flush=True)
        del ref
        gc.collect()
    net = TextModel.load(a.path, devices=["cpu", "cpu"], dtype=torch.float32)
    for i, (_, _, ids, _, tok) in enumerate(all_rows):
        cache = net.cache(len(ids))
        cache.image = images[i][1]
        for j in range(0, len(ids), a.chunk):
            output = net.forward(ids[j : j + a.chunk], cache, last_only=True)[-1]
        target = targets[i]
        obs = info["runs"][i]
        obs.update(
            first=int(output.argmax()),
            reference=int(target.argmax()),
            first_label=tok.raw.decode([int(output.argmax())]),
            reference_label=tok.raw.decode([int(target.argmax())]),
            first_equal=bool(output.argmax() == target.argmax()),
            logit_max_abs=float((target - output).abs().max()),
            logit_mean_abs=float((target - output).abs().mean()),
            max_tv=float(0.5 * (target.softmax(-1) - output.softmax(-1)).abs().sum()),
        )
        print(
            "Sonata",
            i,
            tok.raw.decode([obs["first"]]),
            obs["first_equal"],
            obs["max_tv"],
            flush=True,
        )
    a.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk", type=int, default=192)
    parser.add_argument("--threads", type=int, default=16)
    main(parser.parse_args())
