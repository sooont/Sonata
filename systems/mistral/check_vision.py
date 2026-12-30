"""Compare image patches, merged features, original row order and chunked text logits with HF."""

import json
from types import SimpleNamespace

import torch
from transformers import MistralConfig, MistralForCausalLM, PixtralVisionConfig, PixtralVisionModel
from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector

from sonata.text import TextModel
from sonata.vision import ImageFeatures, Vision


def original(state, head):
    names = {
        "vision_tower": "vision_encoder",
        "q_proj": "wq",
        "k_proj": "wk",
        "v_proj": "wv",
        "o_proj": "wo",
        "up_proj": "w3",
        "down_proj": "w2",
        "gate_proj": "w1",
    }
    adapter = {
        "norm": "pre_mm_projector_norm",
        "linear_1": "vision_language_adapter.w_in",
        "linear_2": "vision_language_adapter.w_out",
        "patch_merger": "patch_merger",
    }
    out = {}
    for k, w in state.items():
        parts = k.split(".")
        if parts[0] == "multi_modal_projector":
            key = ".".join([adapter[parts[1]], *parts[2:]])
        else:
            key = ".".join(names.get(s, s) for s in parts)
        if key.endswith(("wq.weight", "wk.weight")):
            w = w.view(-1, 2, head // 2, w.size(1)).transpose(1, 2).reshape_as(w)
        out[key] = w
    return out


@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    torch.manual_seed(108)
    t = MistralConfig(
        vocab_size=128,
        num_hidden_layers=3,
        hidden_size=48,
        intermediate_size=96,
        num_attention_heads=6,
        head_dim=8,
        num_key_value_heads=2,
        sliding_window=None,
    )
    t._attn_implementation = "eager"
    v = PixtralVisionConfig(
        image_size=64,
        patch_size=4,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        num_hidden_layers=3,
        hidden_act="silu",
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )
    v._attn_implementation = "eager"
    hf = PixtralVisionModel(v).eval()
    settings = SimpleNamespace(
        vision_config=v,
        text_config=t,
        spatial_merge_size=2,
        vision_feature_layer=-1,
        multimodal_projector_bias=False,
        projector_hidden_act="gelu",
    )
    bridge = Mistral3MultiModalProjector(settings).eval()
    ref = MistralForCausalLM(t).eval()
    net = TextModel(t.to_dict(), ref.state_dict(), devices=("cpu", "cpu"))
    params = {
        "vision_config": v.to_dict(),
        "spatial_merge_size": 2,
        "image_token_index": 10,
        "multimodal_projector_bias": False,
    }
    state = {"vision_tower." + k: w for k, w in hf.state_dict().items()}
    state.update({"multi_modal_projector." + k: w for k, w in bridge.state_dict().items()})
    for h, w in ((16, 24), (40, 16), (8, 8)):
        image = torch.randn(3, h, w)
        sizes = torch.tensor([[h, w]])
        expected = bridge(
            hf(pixel_values=image[None], image_sizes=sizes).last_hidden_state[0], sizes
        )
        for layout, data in (("hf", state), ("consolidated", original(state, 8))):
            tower = Vision(params, net.config, data, "cpu", torch.float32)
            actual = tower.encode(image)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            ids = [1, 3] + ([10] * (w // 8) + [12]) * (h // 8) + [6, 4]
            positions = tuple(i for i, tok in enumerate(ids) if tok == 10)
            embeddings = ref.get_input_embeddings()(torch.tensor(ids))
            embeddings[list(positions)] = expected
            target = ref(inputs_embeds=embeddings[None], use_cache=False).logits[0]
            feature = ImageFeatures(positions, actual)
            cache = net.cache(32)
            cache.image = feature
            scores = torch.cat([net.forward(ids[i : i + 3], cache) for i in range(0, len(ids), 3)])
            torch.testing.assert_close(scores, target, atol=2e-6, rtol=1e-5)
            choice = net.generate(ids, images=[feature], max_new_tokens=1, chunk_size=2)
            assert choice == [int(target[-1].argmax())]
            print(
                json.dumps(
                    {
                        "layout": layout,
                        "height": h,
                        "width": w,
                        "projected": len(expected),
                        "positions": len(ids),
                        "top1_equal": int((scores.argmax(-1) == target.argmax(-1)).sum()),
                        "max_abs": float((scores - target).abs().max()),
                        "feature_max_abs": float((actual - expected).abs().max()),
                    }
                )
            )


if __name__ == "__main__":
    check()
