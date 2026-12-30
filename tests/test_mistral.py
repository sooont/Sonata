"""Offline coverage for the model catalog, format checks and memory planner."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from sonata import cli
from sonata.local import catalog
from sonata.mistral import TextConfig, classify, inspect_path, local_files
from sonata.text_plan import layer_sizes, plan


def tiny(**changes):
    return {
        "model_type": "mistral",
        "hidden_size": 48,
        "num_hidden_layers": 4,
        "num_attention_heads": 6,
        "num_key_value_heads": 2,
        "intermediate_size": 128,
        "max_position_embeddings": 512,
        "vocab_size": 128,
        **changes,
    }


class Layouts(unittest.TestCase):
    def test_catalog(self):
        rows = catalog()
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        for r in rows:
            with self.subTest(repo=r["id"]):
                self.assertRegex(r["id"], r"^mistralai/[-.A-Za-z0-9_]+$")
                self.assertRegex(r["revision"], "^[0-9a-f]{40}$")
                self.assertRegex(r["config_sha256"], "^[0-9a-f]{64}$")
                kind = r["route"]
                if kind == "text":
                    self.assertIn(r["evidence"], ["headers", "generation"])
                    self.assertGreater(r["checked"], r["layers"])
                    self.assertGreater(r["shards"], 0)
                    self.assertRegex(r["header_sha256"], "^[0-9a-f]{64}$")
                elif kind == "tts":
                    self.assertIn(r["evidence"], ["tts-headers", "tts-run"])
                    self.assertGreater(r["checked"], r["layers"])
                elif kind == "audio":
                    self.assertIn(r["evidence"], ["audio-headers", "audio-run"])
                    self.assertGreater(r["audio_checked"], r["audio_layers"])
                elif kind == "embed":
                    self.assertIn(r["evidence"], ["embed-headers", "embed-run"])
                    self.assertGreater(r["checked"], r["layers"])
                elif kind == "forecast":
                    self.assertIn(r["evidence"], ["forecast-headers", "forecast-run"])
                    self.assertGreater(r["checked"], r["layers"])
                elif kind == "draft":
                    self.assertEqual(r["decoder"], "eagle")
                    self.assertGreater(r["checked"], r["layers"])
                    self.assertRegex(r["target"], "^mistralai/")
                    self.assertIn(r["evidence"], ["draft-headers", "draft-run"])
                else:
                    self.assertIn(kind, ["unsupported", "other-task"])
                    self.assertEqual(kind, r["evidence"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cli.main(["models", "mixtral", "--json"])
        self.assertTrue(all(x["decoder"] == "mixtral" for x in json.loads(output.getvalue())))

    def test_filter(self):
        def rows(*args):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                cli.main(["models", *args, "--json"])
            return json.loads(out.getvalue())

        tested = rows("--task", "text", "--tested")
        self.assertTrue(tested and all(x["evidence"] == "generation" for x in tested))
        self.assertLess(len(tested), len(rows("--task", "text")))
        forecast = rows("--task", "forecast", "--tested", "--max-weight-gib", "0.03")
        self.assertEqual([x["id"] for x in forecast], ["mistralai/Timestral-5M"])
        self.assertEqual(rows("--task", "embed", "--vision-layout"), [])
        vision = rows("--vision-layout")
        self.assertTrue(vision and all(v.get("vision_checked", 0) > 0 for v in vision))

    def test_bos(self):
        from types import SimpleNamespace

        from sonata.local import raw_ids

        for ids, bos, expected in (
            ([1, 23], 0, [1, 23]),  # Mamba config says 0, tokenizer has already added <s>
            ([1, 23], 1, [1, 23]),
            ([23], 1, [1, 23]),
            ([23], None, [23]),
        ):
            tok = SimpleNamespace(
                encode=lambda _, ids=ids: SimpleNamespace(ids=ids.copy()), token_to_id=lambda _: 1
            )
            self.assertEqual(raw_ids(tok, "test", bos), expected)

    def test_download_plan(self):
        from sonata.fetch import lookup, patterns

        for row in catalog():
            if row["route"] in ("text", "audio", "embed", "forecast", "draft", "tts"):
                self.assertEqual(lookup(row["id"]), row)
                self.assertGreater(row["weight_bytes"], row["checked"])
                self.assertIn(row["config"], patterns(row))
                pat = patterns(row)
                self.assertEqual(
                    any(x.endswith("-*.safetensors") for x in pat),
                    row["route"] in {"text", "audio"},
                )
                self.assertIn(
                    "model.safetensors" if row["format"] == "hf" else "consolidated.safetensors",
                    pat,
                )
                self.assertFalse(any(x.endswith(".py") for x in pat))
            else:
                with self.assertRaises(ValueError):
                    lookup(row["id"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cli.main(["fetch", "Mistral-7B-Instruct-v0.3", "--plan-only"])
        result = json.loads(output.getvalue())
        self.assertEqual(result["evidence"], "generation")
        self.assertGreater(result["weight_gib"], 12)
        self.assertLess(result["weight_gib"], 15)

    def test_fit(self):
        from sonata.fit import main, shapes

        records = {v["id"]: v for v in catalog() if v["route"] == "text"}
        dims = shapes()
        self.assertEqual(set(dims), set(records))
        for name, item in dims.items():
            self.assertEqual(item["shape"]["layers"], records[name]["layers"])
            self.assertEqual(item["config_sha256"], records[name]["config_sha256"])

        def rows(*flags):
            with contextlib.redirect_stdout(io.StringIO()) as text:
                main([*flags, "--json"])
            return json.loads(text.getvalue())["estimates"]

        pair = ["--ram-gib", "160", "--gpu-gib", "16", "16", "--slots", "4", "--capacity", "8192"]
        for flags in (
            (),
            ("--w4", "128"),
            ("--cpu-experts", "packed"),
            ("--expert-cache-mib", "2048"),
            ("--replicas",),
            ("--latent-kv",),
        ):
            trials = rows(*pair, *flags)
            self.assertEqual(len(trials), 59)
            for item in trials:
                if not item["fits"]:
                    self.assertTrue(item["reason"])
                    continue
                self.assertEqual(sum(l["slots"] for l in item["lanes"]), 4)
                for lane in item["lanes"]:
                    end = 0
                    for part in lane["stages"]:
                        self.assertEqual(part["begin"], end)
                        self.assertGreater(part["bytes"], 0)
                        end = part["end"]
                    self.assertEqual(end, records[item["id"]]["layers"])
        mix = "Mixtral-8x7B-Instruct-v0.1"
        w4 = rows(mix, *pair, "--w4", "128")[0]
        self.assertEqual([s["end"] for s in w4["lanes"][0]["stages"]], [16, 32])
        self.assertFalse(rows(mix, "--ram-gib", "2")[0]["fits"])
        self.assertFalse(rows(mix, *pair, "--cpu-experts", "packed")[0]["fits"])
        small = ["Mistral-Small-4-119B-2603-NVFP4", *pair, "--cpu-experts", "packed"]
        expanded = rows(*small)[0]
        latent = rows(*small, "--latent-kv")[0]
        self.assertEqual(expanded["mapped_expert_bytes"], latent["mapped_expert_bytes"])
        self.assertGreater(expanded["mapped_expert_bytes"], expanded["host_expert_reserve"])

        def size(row):
            return sum(p["bytes"] for p in row["lanes"][0]["stages"])

        self.assertEqual(size(expanded) - size(latent), 36 * 4 * 8193 * (8192 - 320) * 2)

    def test_expert_memory(self):
        from sonata.text_plan import cpu_weight_bytes, expert_slots

        c = TextConfig(
            tiny(
                model_type="mixtral",
                num_local_experts=8,
                num_experts_per_tok=2,
                hidden_size=768,
                intermediate_size=1024,
            )
        )
        expert = 3 * c.dim * c.expert_width * 2
        self.assertEqual(cpu_weight_bytes(c, "bfloat16"), expert * 8 * c.layers)
        self.assertEqual(cpu_weight_bytes(c, "float32"), expert * 16 * c.layers)
        self.assertEqual(expert_slots(c, 2, 9), 2)
        with self.assertRaises(ValueError):
            expert_slots(c, 2, 8)
        with self.assertRaises(ValueError):
            cpu_weight_bytes(c, "float32", 64)
        with self.assertRaises(ValueError):
            expert_slots(c, 2, 64, w4=128)

        def size(**kwargs):
            return plan(c, [("cuda:0", 2**32)], 2, 32, **kwargs)[0].bytes

        host = size(cpu_experts="bfloat16")
        self.assertEqual(size(expert_cache_mib=9) - host, 2 * expert)
        self.assertEqual(size() - host, expert * 8 * c.layers)

    def test_shapes(self):
        c = TextConfig({"model_type": "mistral3", "text_config": tiny(model_type="ministral3")})
        self.assertTrue(c.wrapped)
        self.assertEqual(c.describe()["kv_bytes_per_token_bf16"], 4 * 2 * 16 * 2)
        self.assertEqual(
            TextConfig(
                tiny(sliding_window=6, layer_types=["sliding_attention", "full_attention"] * 2)
            ).windows,
            (6, None, 6, None),
        )
        for bad in (
            tiny(hidden_size=False),
            tiny(num_key_value_heads=4),
            tiny(head_dim=3),
            tiny(hidden_act="gelu"),
            tiny(rope_scaling={"type": "unknown"}),
            tiny(num_local_experts=8),
            tiny(model_type="mixtral", num_local_experts=2, num_experts_per_tok=3),
            tiny(quantization_config={"quant_method": "unhandled"}),
        ):
            self.assertEqual(classify(bad)["route"], "unsupported")
            with self.assertRaises(ValueError):
                TextConfig(bad)
        self.assertEqual(classify({"model_type": "voxtral"})["route"], "other-task")
        self.assertEqual(
            classify({"dsa": True, "moe": {"expert_latent_dim": 1536}})["route"], "unsupported"
        )

    def test_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(tiny()), encoding="utf8")
            self.assertEqual(inspect_path(root)["missing_shards"], ["model.safetensors"])
            index = root / "model.safetensors.index.json"

            def put(values):
                index.write_text(
                    json.dumps({"weight_map": dict(enumerate(values))}), encoding="utf8"
                )

            put(["b.safetensors", "a.safetensors", "b.safetensors"])
            self.assertEqual(local_files(root), ["a.safetensors", "b.safetensors"])
            for invalid in ("../x.safetensors", r"..\x.safetensors", "a.bin", "C:x.safetensors", 1):
                put([invalid])
                with self.assertRaises(ValueError):
                    local_files(root)

    def test_memory_includes_edges_and_state(self):
        c = TextConfig(tiny(tie_word_embeddings=True))
        sizes = layer_sizes(c, 2, 19)
        edges = 2 * c.vocab * c.dim
        total = edges + sum(sizes) + 2 * c.dim
        self.assertEqual(plan(c, [("left", total)], 2, 19)[0].bytes, total)
        result = plan(c, [("left", total), ("right", total)], 2, 19, counts=[2, 2])
        self.assertEqual(sum(s.bytes for s in result), total + edges)
        self.assertEqual([s.begin for s in result], [0, 2])
        with self.assertRaises(ValueError):
            plan(c, [("left", total - 1)], 2, 19)
        with self.assertRaises(ValueError):
            plan(c, [("left", total)], 2, 19, counts=[1])
        self.assertEqual(plan(c, [("tiny", 1), ("other", total)], 2, 19)[0].device, "other")
        self.assertEqual(layer_sizes(c, 2, 20)[0] - sizes[0], 64)


@unittest.skipUnless(importlib.util.find_spec("torch"), "install the text extra for tensor tests")
class Math(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.before = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        import torch

        torch.set_num_threads(cls.before)

    def test_local_codecs(self):
        import torch

        from sonata.nvfp4 import expand
        from sonata.text_weights import _expand
        from sonata.w4 import quantize, unpack

        raw = torch.arange(-8, 8, dtype=torch.float32).repeat(2, 2)
        q, m = quantize(raw, 32)
        self.assertEqual(int(q[0, 0]), 1)
        torch.testing.assert_close(unpack(q, m), raw, atol=0, rtol=0)
        x = torch.full((4, 128), 3.0)
        torch.testing.assert_close(unpack(*quantize(x)), x)
        packed = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8)
        scale = torch.tensor([[2]], dtype=torch.float8_e4m3fn)
        y = expand(packed, scale, torch.tensor([4.0]), [1, 16], torch.float32)
        vals = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        torch.testing.assert_close(y[0], torch.cat((vals, -vals)) * 0.5)
        with self.assertRaises(ValueError):
            expand(packed, scale, torch.zeros(1), [1, 16], torch.float32)
        values = torch.ones(2, 3, 4).to(torch.float8_e4m3fn)
        self.assertEqual(_expand(values, torch.tensor([2.0, 3.0]))[1, 0, 1].item(), 3.0)
        with self.assertRaises(ValueError):
            _expand(values, torch.tensor([1.0, float("nan")]))

    def test_grouped_attention(self):
        import torch

        from sonata.grouped import grouped_attention

        g = torch.Generator().manual_seed(14)
        q = torch.randn(3, 8, 1, 16, generator=g)
        k = torch.randn(3, 2, 37, 16, generator=g)
        v = torch.randn(3, 2, 37, 11, generator=g)
        keep = torch.arange(27) < torch.tensor([27, 9, 0])[:, None, None, None]
        actual = grouped_attention(q, k[:, :, :27], v[:, :, :27], keep)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q,
            k[:, :, :27].repeat_interleave(4, 1),
            v[:, :, :27].repeat_interleave(4, 1),
            attn_mask=keep,
        )
        torch.testing.assert_close(actual, ref, atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.isfinite(actual).all())

    def test_sampler(self):
        from types import SimpleNamespace

        import torch

        from sonata.service import sample

        def jobs():
            return [
                SimpleNamespace(generator=None, temperature=t, seed=414, top_p=p)
                for t, p in [(0, 1.0), (1.0, 1.0), (0.6, 0.4)]
            ]

        x = torch.linspace(0, 1, 1024).repeat(3, 1)
        a = sample(x, jobs())
        self.assertEqual(a[0], 1023)
        self.assertEqual(a, sample(x, jobs()))
        self.assertTrue(all(0 <= t < 1024 for t in a))
        self.assertGreater(a[-1], 768)


if __name__ == "__main__":
    unittest.main()
