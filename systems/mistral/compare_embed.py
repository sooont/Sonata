"""Optional parity test against the pinned, independently installed model implementation."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from sonata.embed import Encoder, pixels
from sonata.mistral import read_config


def small_config():
    return {
        "model_type": "mistral_contrastive",
        "text_vocab_size": 128,
        "eos_token_id": 2,
        "ln_pre": True,
        "num_channels": 3,
        "patch_size": 14,
        "spatial_merge_size": 2,
        "text_dim": 64,
        "text_num_hidden_layers": 4,
        "text_num_attention_heads": 4,
        "text_head_dim": 16,
        "text_norm_eps": 1e-5,
        "text_intermediate_size": 96,
        "text_rope_theta": 1e6,
        "vision_dim": 48,
        "vision_num_hidden_layers": 4,
        "vision_num_attention_heads": 3,
        "vision_head_dim": 16,
        "vision_intermediate_size": 80,
        "vision_norm_eps": 1e-5,
        "vision_rope_theta": 1e4,
        "temporal_num_hidden_layers": 2,
        "temporal_num_attention_heads": 3,
        "temporal_rope_theta": 1e4,
        "temporal_mlp_ratio": 4,
        "projection_dim": 32,
    }


def cases(root):
    from embed_reference.image_transforms import build_keep_ratio_transform
    from PIL import Image
    from tokenizers import Tokenizer

    rng = torch.Generator().manual_seed(113)
    if root:
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        for name in ("A red background.", "A blue background.", "A green background."):
            ids = torch.tensor(tok.encode(name).ids)
            yield "text", ids, ids
    else:
        ids = torch.tensor([1, 7, 6, 4, 2, 2])
        yield "text", ids, ids
    with tempfile.TemporaryDirectory() as directory:
        src = Path(directory) / "probe.png"
        for size in [448, 224] if root else [56, 84]:
            media = (
                [Image.new("RGB", (117, 71), color) for color in ("red", "blue", "green")]
                if root and size == 448
                else [
                    Image.fromarray(
                        torch.randint(256, (67, 103, 3), generator=rng, dtype=torch.uint8).numpy()
                    )
                    for _ in range(3)
                ]
            )
            transform = build_keep_ratio_transform(size, True)
            frames, reference = [], []
            for image in media:
                image.save(src)
                frames.append(pixels(src, size))
                reference.append(transform(image))
            if size in (448, 56):
                for x, y in zip(frames, reference, strict=True):
                    yield "image", x, y
            else:
                yield "frames", torch.stack(frames), torch.stack(reference)


@torch.inference_mode()
def compare(root, devices):
    from embed_reference.configuration_mistral_contrastive import MistralContrastiveConfig
    from embed_reference.modeling_mistral_contrastive import MistralContrastiveModel

    torch.manual_seed(113)
    p = read_config(root) if root else small_config()
    config = MistralContrastiveConfig(**p)
    if root:
        from safetensors.torch import load_file

        with torch.device("meta"):
            ref = MistralContrastiveModel(config)
        ref.load_state_dict(load_file(root / "model.safetensors"), assign=True)
        ref = ref.float()
    else:
        ref = MistralContrastiveModel(config)
        for key, param in ref.named_parameters():
            if param.ndim > 1:
                param.normal_(0, 0.025)
            elif key.endswith(".weight"):
                param.fill_(1)
    ref.eval()
    report = {"torch": torch.__version__, "devices": devices, "runs": []}
    vectors = {"text": [], "image": [], "frames": []}
    current = None
    for mode, inputs, expected in cases(root):
        if mode != current:
            model = (
                Encoder.load(root, mode, devices)
                if root
                else Encoder(p, ref.state_dict(), mode, devices, torch.float32)
            )
            streamed = (
                Encoder.load(root, mode, devices, stream_weights=True)
                if root
                else Encoder(p, ref.state_dict(), mode, devices, torch.float32, stream_weights=True)
            )
            current = mode
        methods = {
            "text": ref.get_text_features,
            "image": ref.get_image_features,
            "frames": ref.get_video_features,
        }
        reference = methods[mode](expected.unsqueeze(0))[0].cpu()
        z = model.encode(inputs).cpu()
        staged = streamed.encode(inputs).cpu()
        torch.testing.assert_close(z, staged, atol=0, rtol=0)
        observation = {
            "stream_max_abs": float((staged - z).abs().max()),
            "mode": mode,
            "input_shape": list(inputs.shape),
            "dimension": len(z),
            "input_delta": float((inputs - expected).abs().max()),
            "cosine": float(reference @ z),
            "max_abs": float((z - reference).abs().max()),
        }
        print(observation, flush=True)
        torch.testing.assert_close(inputs, expected, atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(z, reference, atol=7e-5, rtol=5e-5)
        assert abs(float(z.norm()) - 1) < 1e-5
        vectors[mode].append(z)
        report["runs"].append(observation)
    if root:
        scores = torch.stack(vectors["image"]) @ torch.stack(vectors["text"]).T
        report.update(red_blue_green_scores=scores.tolist(), retrieval=scores.argmax(1).tolist())
        print(report["retrieval"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--devices", default="cpu,cpu")
    args = parser.parse_args()
    results = compare(args.checkpoint, args.devices.split(","))
    if args.output:
        args.output.write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
