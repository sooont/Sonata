"""Offline checks for target-verified decoding, including rollback of both cache cursors."""

from unittest.mock import patch

import torch
from transformers import MistralConfig, MistralForCausalLM

from sonata.draft import Draft, speculative
from sonata.draft_config import MATCHES
from sonata.text import TextModel
from sonata.text_ops import Cache


class Scripted:
    """Predict exactly, or inject a disagreement at fixed intervals."""

    def __init__(self, ids, features, interval):
        self.ids = ids
        self.features = features
        self.interval = interval
        self.calls = 0

    def cache(self, limit):
        return Cache(limit, 1)

    def advance(self, tokens, hidden, cache):
        start = cache.length
        cache.length += len(tokens)
        if len(tokens) > 1:
            # A prefill or a repaired span should consist solely of verified tokens.
            assert tokens == self.ids[start + 1 : cache.length + 1]
            torch.testing.assert_close(
                hidden, self.features[start : cache.length], atol=2e-5, rtol=1e-5
            )
        return cache.length

    def propose(self, step):
        self.calls += 1
        expected = self.ids[step + 1]
        if self.interval and self.calls % self.interval == 0:
            return (expected + 1) % 64
        return expected


@torch.inference_mode()
def check():
    torch.manual_seed(110)
    torch.set_num_threads(2)
    cfg = MistralConfig(
        vocab_size=64,
        hidden_size=32,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=3,
        intermediate_size=64,
        sliding_window=None,
    )
    net = MistralForCausalLM(cfg).eval()
    target = TextModel(cfg.to_dict(), net.state_dict(), devices=["cpu", "cpu"])
    prompt = [1, 5, 37, 41, 33, 17, 46, 15, 28, 31, 4]
    truth = target.generate(prompt, max_new_tokens=19)
    ids = prompt + truth
    cache = target.cache(len(ids))
    cache.capture_hidden = True
    target.forward(ids, cache)
    for interval in (0, 1, 2, 3, 5):
        draft = Scripted(ids, cache.hidden, interval)
        for chunk in (1, 4, 32):
            for limit in (1, 2, 3, 10, 19):
                out, stats = speculative(target, draft, prompt, limit, (), chunk, 4)
                assert out == truth[:limit] and stats["accepted"] <= stats["proposed"]
                if interval == 0:
                    assert stats["accepted"] == stats["proposed"]
                if interval == 1:
                    assert not stats["accepted"]
            stop = truth[8]
            out, stats = speculative(target, draft, prompt, 19, [stop], chunk, 3)
            assert out == truth[: truth.index(stop) + 1]
    # Exercise the real draft math on small weights, with the target's shared heads.
    p = {
        "dim": 32,
        "n_layers": 1,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 8,
        "norm_eps": 1e-6,
        "vocab_size": 64,
        "hidden_dim": 64,
        "max_position_embeddings": 128,
        "rope_theta": 10000.0,
        "quantization": {"qformat_weight": "fp8_e4m3"},
    }
    w = {"eagle_linear.weight": torch.randn(32, 64) * 0.1, "norm.weight": torch.ones(32)}
    for n in ("attention_norm", "ffn_norm"):
        w["layers.0." + n + ".weight"] = torch.ones(32)
    for op, rows, cols in (
        ("attention.wq", 32, 32),
        ("attention.wk", 16, 32),
        ("attention.wv", 16, 32),
        ("attention.wo", 32, 32),
        ("feed_forward.w1", 64, 32),
        ("feed_forward.w2", 32, 64),
        ("feed_forward.w3", 64, 32),
    ):
        w["layers.0." + op + ".weight"] = torch.randn(rows, cols) * 0.1
    with patch.dict(MATCHES, {(32, 64, 1, 4, 2, 8, None): ("mistral", 3, "tiny")}):
        draft = Draft(p, w, target, "cpu", torch.float32)
        whole = draft.advance(ids[1:], cache.hidden[:-1], draft.cache(32))
        slot = draft.cache(32)
        for i, t in enumerate(ids[1:]):
            last = draft.advance([t], cache.hidden[i : i + 1], slot)
        torch.testing.assert_close(last, whole, atol=2e-5, rtol=1e-5)
        out, stats = speculative(target, draft, prompt, 19, (), 4, 3)
        assert out == truth
    print("EAGLE: 90 scripted spans and one small draft passed", stats)


if __name__ == "__main__":
    check()
