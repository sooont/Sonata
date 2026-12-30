"""Offline Voxtral acoustic frontend and chunked decoder versus Transformers."""

import json

import torch
from transformers import LlamaConfig, VoxtralConfig, VoxtralForConditionalGeneration
from transformers.models.voxtral.configuration_voxtral import VoxtralEncoderConfig

from sonata.mistral import speech_spec
from sonata.speech import Speech
from sonata.text import TextModel
from sonata.vision import ImageFeatures


@torch.inference_mode()
def check():
    torch.manual_seed(114)
    torch.set_num_threads(2)
    text = LlamaConfig(
        vocab_size=128,
        hidden_size=48,
        num_hidden_layers=3,
        intermediate_size=96,
        num_attention_heads=8,
        head_dim=8,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    audio = VoxtralEncoderConfig(
        hidden_size=32,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=3,
        intermediate_size=128,
        max_source_positions=20,
        num_mel_bins=16,
    )
    c = VoxtralConfig(
        text_config=text, audio_config=audio, audio_token_id=24, projector_hidden_act="gelu"
    )
    c._attn_implementation = "eager"
    ref = VoxtralForConditionalGeneration(c).eval()
    cfg = c.to_dict()
    speech_spec(cfg)
    state = ref.state_dict()
    encoder = Speech(cfg, state, "cpu", torch.float32)
    model = TextModel(cfg, state, devices=("cpu", "cpu"))
    for count in (1, 3):
        features = torch.randn(count, 16, 40)
        vector = encoder.encode(features)
        hidden = ref.audio_tower(input_features=features).last_hidden_state.reshape(-1, 128)
        projected = ref.multi_modal_projector(hidden)
        torch.testing.assert_close(vector, projected, atol=2e-6, rtol=2e-5)
        ids = [1, 45, 12] + [24] * len(vector) + [13, 88, 51]
        expected = (
            ref(input_ids=torch.tensor([ids]), input_features=features, use_cache=False)
            .logits[0]
            .float()
        )
        aux = ImageFeatures(tuple(range(3, 3 + len(vector))), vector)
        for chunk in (1, 4, 32):
            cache = model.cache(len(ids))
            cache.image = aux
            actual = torch.cat(
                [model.forward(ids[i : i + chunk], cache) for i in range(0, len(ids), chunk)]
            )
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            assert actual.argmax(1).equal(expected.argmax(1))
            assert model.generate(ids, images=[aux], chunk_size=chunk, max_new_tokens=1) == [
                int(expected[-1].argmax())
            ]
            print(
                json.dumps(
                    {
                        "spans": count,
                        "positions": len(ids),
                        "chunk": chunk,
                        "max_abs": float((actual - expected).abs().max()),
                    }
                )
            )


if __name__ == "__main__":
    check()
