"""Compare acoustic windows, timing and conditioned text logits to Voxtral Realtime."""

import json

import torch
from transformers.models.voxtral_realtime.configuration_voxtral_realtime import (
    VoxtralRealtimeConfig,
    VoxtralRealtimeEncoderConfig,
    VoxtralRealtimeTextConfig,
)
from transformers.models.voxtral_realtime.modeling_voxtral_realtime import (
    VoxtralRealtimeForConditionalGeneration,
)

from sonata.realtime import AudioClock, CausalSpeech
from sonata.text import TextModel


@torch.inference_mode()
def check():
    torch.manual_seed(115)
    torch.set_num_threads(2)
    rope = {"rope_type": "default", "rope_theta": 1e6}
    audio = VoxtralRealtimeEncoderConfig(
        hidden_size=32,
        num_hidden_layers=3,
        intermediate_size=128,
        num_attention_heads=6,
        num_key_value_heads=6,
        head_dim=8,
        num_mel_bins=16,
        sliding_window=13,
        rope_parameters=rope.copy(),
    )
    text = VoxtralRealtimeTextConfig(
        hidden_size=48,
        num_hidden_layers=3,
        intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=128,
        sliding_window=9,
        tie_word_embeddings=True,
        rope_parameters=rope.copy(),
    )
    config = VoxtralRealtimeConfig(audio_config=audio, text_config=text)
    config._attn_implementation = "eager"
    oracle = VoxtralRealtimeForConditionalGeneration(config).eval()
    oracle.tie_weights()
    params = config.to_dict()
    weights = oracle.state_dict()
    enc = CausalSpeech(params, weights, "cpu", torch.float32)
    model = TextModel(params, weights, devices=("cpu", "cpu"))
    for n in (2, 17):
        x = torch.randn(1, 16, n * 8)
        ids = torch.randint(0, 128, (1, n))
        target = oracle(
            input_ids=ids, input_features=x, num_delay_tokens=6, use_cache=False
        ).logits[0]
        expected = oracle.get_audio_features(input_features=x, use_cache=False).pooler_output[0]
        for chunk in (1, 3, 17, 128):
            mel = enc.encode(x, chunk)
            torch.testing.assert_close(mel, expected, rtol=1e-5, atol=1e-6)
            clock = AudioClock(mel)
            cache = model.cache(n)
            cache.image = clock
            prompt = ids[0].tolist()
            actual = torch.cat(
                [model.forward(prompt[k : k + chunk], cache) for k in range(0, n, chunk)]
            )
            torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-5)
            assert torch.equal(actual.argmax(-1), target.argmax(-1))
            print(
                json.dumps(
                    {
                        "chunk": chunk,
                        "positions": n,
                        "max_abs": float((actual - target).abs().max()),
                    }
                )
            )


if __name__ == "__main__":
    check()
