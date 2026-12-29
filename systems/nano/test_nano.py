"""Offline functional tests. No weights, server credentials or CUDA device."""

import http.client as http
import json
import secrets
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import torch
from bench_http import rate
from codec import LEVELS, repack, unpack
from dense_gguf import ggml_rows, native_rows
from engine import budget_placement, layout, placement
from export import routed_key
from graph import pattern
from native import History
from numeric_eval import sample, score
from pack import dimensions
from report import median, same
from sampling import Nucleus, choose
from serve import bucket, pick, tick
from source import blocks
from worker import CHAT, Request, Scheduler, Server, response


class Vocab:
    eos, enter, leave, size = 2, 10, 11, 128

    @staticmethod
    def chat(messages, effort):
        return [1, *map(ord, messages[-1]["content"])]

    @staticmethod
    def bytes(token):
        return {70: b"\xe4", 71: b"\xb8", 72: b"\xad"}.get(
            token, b"" if token < 32 else bytes([token])
        )


class Context:
    """Make every fake output depend on that slot's exact prefix sum."""

    def __init__(self):
        self.reset_all()
        self.capacity = 1024
        self.calls = []

    def reset_all(self):
        self.lengths = [0] * 4
        self.sums = [0] * 4

    def reset(self, i):
        self.lengths[i] = 0
        self.sums[i] = 0

    def run(self, ids, start, output=True, capture=False, width=None):
        self.calls.append((start, len(ids), ids.shape[1], capture))
        z = torch.zeros(len(ids), 128)
        for offset, row in enumerate(ids.tolist()):
            i = start + offset
            self.sums[i] += sum(row)
            self.lengths[i] += len(row)
            if width is not None and self.lengths[i] > width:
                raise ValueError("overflow")
            z[offset, 80 + self.sums[i] % 32] = 10
        return z


def make(app, index, content="abc", limit=4, stream=False):
    args = {
        "messages": [{"role": "user", "content": content}],
        "id_slot": index,
        "max_tokens": limit,
        "stream": stream,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "timings_per_token": True,
    }
    return Request(app, CHAT, args)


class TestNano(unittest.TestCase):
    def test_mxfp4(self):
        packed = np.arange(256, dtype=np.uint8).reshape(16, 16)
        scale = np.arange(119, 135, dtype=np.uint8).reshape(-1, 1)
        actual = unpack(packed, scale)
        gg = repack(packed, scale)
        self.assertEqual(gg.shape, (16, 17))
        for i in range(16):
            for j in range(32):
                val = packed[i, j // 2] >> (4 * (j % 2)) & 15
                self.assertEqual(gg[i, 1 + j % 16] >> (4 * (j // 16)) & 15, val)
                self.assertEqual(actual[i, j], float(LEVELS[val]) * 2.0 ** (i - 8))
        scale[-1, 0] = 255
        for f in (unpack, repack):
            with self.assertRaises(ValueError):
                f(packed, scale)
            with self.assertRaises(ValueError):
                f(packed[:, ::2], scale)

    def test_q4_0(self):
        # Reference implements the two public layouts one scalar at a time.
        codes = np.arange(256, dtype=np.uint8).reshape(8, 32)
        scales = (np.arange(-8, 8, dtype=np.float16) / 4).reshape(8, 2)
        scales[1, 0] = -0.0
        packed = ggml_rows(codes, scales)
        self.assertEqual(packed.shape, (8, 36))
        for i in range(8):
            for g in range(2):
                blk = packed[i, 18 * g : 18 * (g + 1)]
                self.assertEqual(blk[:2].tobytes(), scales[i, g].tobytes())
                for j in range(32):
                    raw = codes[i, g * 16 + (j // 8) * 4 + j % 4]
                    actual = blk[2 + j % 16] >> (4 * (j // 16)) & 15
                    self.assertEqual(actual, raw >> (4 * (j // 4 % 2)) & 15)
        back, values = native_rows(packed[::-1])
        self.assertTrue(np.array_equal(back, codes[::-1]))
        self.assertEqual(values.tobytes(), scales[::-1].tobytes())
        with self.assertRaises(ValueError):
            native_rows(packed[:, :-1])
        with self.assertRaises(ValueError):
            ggml_rows(codes, scales.astype(np.float32))

    def test_numeric_score(self):
        self.assertTrue(score("  1,024.0\n", "1024", True)["exact"])
        self.assertTrue(score("-19", "-19.00", True)["exact"])
        for text in ("", "19", "-19 dollars", "answer -19", "-1,9"):
            self.assertFalse(score(text, "-19", True)["exact"])
        self.assertFalse(score("12", "12", False)["exact"])
        self.assertTrue(score("answer: 12", "12", True)["last_number_match"])
        self.assertEqual(len(set(sample(1319))), 1319)
        self.assertEqual(sample(10), sample(100)[:10])

    def test_rates(self):
        events = [[0.25, 1], [0.5, 2], [1.0, 5]]
        self.assertEqual(rate(events, 0.25, 1.0), 4 / 0.75)
        self.assertEqual(rate(events, 0.5, 0.75), 0)
        self.assertIsNone(rate(events, 1.0, 0.5))
        self.assertIsNone(median([2.5, None, 3.5]))
        self.assertEqual(median([1, 2, 60, 4]), 3)
        with self.assertRaises(ValueError):
            same(0.0, None)
        with self.assertRaises(ValueError):
            same(100, 99)

    def test_architecture(self):
        text = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        self.assertEqual({i: j for j, i, m in pattern(text) if m.endswith("E")}, blocks(text))
        for invalid in ("M-", "X" + text, text + "-"):
            with self.assertRaises(ValueError):
                pattern(invalid)
        self.assertEqual(layout(40, [0, 2], [21]), [(0, 0, 21), (2, 21, 40)])
        self.assertEqual(len(layout(40, [0, 1, 2, 3, 4])), 5)
        for ids, cuts in [([], []), ([1, 1], [20]), ([1, 2], [41]), ([1, 2], [0]), ([0, 2], [])]:
            with self.assertRaises(ValueError):
                layout(40, ids, cuts)
        self.assertEqual(bucket(10, 65536), 512)
        self.assertEqual(bucket(2049, 3072), 3072)
        with self.assertRaises(ValueError):
            bucket(3073, 3072)
        self.assertEqual(routed_key("blk.23.ffn_down_exps.weight"), (23, "w2"))
        for key in ("w1", "w2"):
            self.assertEqual(np.prod(dimensions(key)), 415236096)

    def test_stage_budget(self):
        counts = {
            "4": [2] * 512,
            "7": [4] * 256 + [0] * 256,
            "25": [2] * 512,
            "29": [0] * 128 + [4] * 128 + [2] * 256,
        }
        a = budget_placement(counts, [1, 3], [20], [100, 250], relay=True)
        self.assertEqual(sorted(a), [7, 29])
        self.assertEqual(a[7].tolist(), list(range(262)))
        self.assertEqual(a[29].tolist(), list(range(28)) + list(range(128, 512)))
        self.assertEqual(budget_placement(counts, [0, 1], None, [0, 0]), {})
        rem = budget_placement(counts, [0, 1], None, [1022, 769])
        self.assertEqual([len(rem[k]) for k in [4, 7]], [1, 1])
        self.assertEqual(sum(512 - len(v) for v in rem.values()), 1022 + 769)
        for lim in [[-2, 0], [1], [0, 1023], [0, 0, 0]]:
            with self.assertRaises(ValueError):
                budget_placement(counts, [0, 1], None, lim)
        counts["29"][50] = 1
        with self.assertRaises(ValueError):
            budget_placement(counts, [0, 1], None, [1, 1])

    def test_placement_and_kv_view(self):
        counts = [0] * 512
        counts[259] = 4
        self.assertEqual(placement({"7": counts}, 2)[7].tolist(), [0, 259])
        with self.assertRaises(ValueError):
            placement({"0": counts}, 512)
        counts[511] = -1
        with self.assertRaises(ValueError):
            placement({"3": counts}, 2)
        a = object.__new__(History)
        a.b, a.hot, a.dev, a.capacity, a.host, a.buffer = 4, 2, None, 128, 123456, None
        a.recent = torch.zeros(4, 2, 512)
        s = a.slots(1, 2)
        self.assertEqual(s.host, 123456 + 128 * 1024)
        s.recent.fill_(1)
        self.assertEqual(a.recent[:, 0, 0].tolist(), [0.0, 1.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            s.close()
        with self.assertRaises(ValueError):
            a.slots(3, 2)

    def test_slots(self):
        app = Scheduler(4, 1024, Vocab(), "demo")
        ctx = Context()
        jobs = [make(app, i, "abcdef"[: i + 1], limit=6 + i) for i in range(4)]
        self.assertTrue(all(app.assign(j) for j in jobs))
        self.assertFalse(app.assign(make(app, -1)))
        tick(app, ctx, app.batch(), 2)
        jobs[1].canceled.set()
        tick(app, ctx, app.batch(), 2)
        self.assertFalse(app.status()[1]["is_processing"])
        jobs[1] = make(app, 1, "reused", limit=4)
        self.assertTrue(app.assign(jobs[1]))
        for _ in range(15):
            if not any(app.jobs):
                break
            tick(app, ctx, app.batch(), 2)
        self.assertFalse(any(app.jobs))
        self.assertTrue(any(c[1] >= 2 and c[3] for c in ctx.calls))
        for i, job in enumerate(jobs):
            obj = next(response(job, app.alias))
            self.assertEqual(obj["usage"]["completion_tokens"], job.limit)
            total = sum(job.prompt)
            want = []
            for _ in range(job.limit):
                follow = 80 + total % 32
                want.append(chr(follow))
                total += follow
            self.assertEqual("".join(want), obj["choices"][0]["message"]["content"])
            self.assertEqual(ctx.lengths[i], len(job.prompt) + job.limit - 1)

    def test_incremental(self):
        app = Scheduler(4, 1024, Vocab(), "demo")
        job = make(app, 2, limit=16, stream=True)
        for i, token in enumerate([10, 65, 11, 70, 71, 72, 2]):
            job.accept(token, job.start + 0.01 * (i + 1))
        packets = list(response(job, app.alias))
        self.assertEqual(len(packets), 8)
        self.assertEqual(packets[-1]["usage"]["completion_tokens"], 7)
        self.assertEqual(packets[1]["choices"][0]["delta"], {"reasoning_content": "A"})
        self.assertEqual(packets[-3]["choices"][0]["delta"], {"content": "中"})
        self.assertEqual(packets[-2]["choices"][0]["finish_reason"], "stop")

    def test_reasoning_cap(self):
        app = Scheduler(4, 1024, Vocab(), "demo", reasoning_budget=2)
        a = make(app, 0, limit=32)
        for token in (10, 65, 65, 65, 66, 2):
            a.accept(token, a.start + 0.1 * a.generated)
        record = next(response(a, app.alias))
        self.assertTrue(record["timings"]["forced_close"])
        self.assertEqual(a.reasoning_tokens, 2)
        self.assertEqual(record["choices"][0]["message"]["content"], "B")
        for params in ({"reasoning_effort": "high"}, {"reasoning_budget": -1}):
            b = Request(app, CHAT, {"messages": [{"role": "user", "content": "a"}], **params})
            self.assertEqual(b.reasoning_budget, -1)
        short = make(app, 1, limit=6)
        self.assertEqual(short.reasoning_budget, 1)

    def test_sampler(self):
        app = Scheduler(4, 1024, Vocab(), "demo")
        a, b = make(app, 0), make(app, 1)
        a.temperature = b.temperature = 0.7
        a.seed = b.seed = 23
        x = torch.arange(16, dtype=torch.float32).repeat(2, 1)
        for _ in range(8):
            u, v = pick(x, [a, b])
            self.assertEqual(u, v)

    def test_nucleus(self):
        c = np.array([0.5, 0.7, 0.85, 1.0])
        self.assertEqual(choose(c, [8, 7, 6, 5], 0.5, 0.99), 8)
        self.assertEqual(choose(c, [8, 7, 6, 5], 0.51, 0.99), 7)
        self.assertEqual(choose(c, [8, 7, 6, 5], 1, 0.99), 5)
        app = Scheduler(4, 1024, Vocab(), "demo", sampler=Nucleus(8), join_ms=2)
        jobs = [make(app, i) for i in range(4)]
        logits = torch.arange(128, dtype=torch.float32).repeat(4, 1)
        for i, j in enumerate(jobs):
            j.seed = 414
            j.temperature = [0, 0.4, 0.4, 1][i]
            j.top_p = [0.95, 0.95, 0.95, 1][i]
        fast = app.sampler
        for _ in range(8):
            a, b, c, d = fast(logits, jobs)
            self.assertEqual(a, 127)
            self.assertEqual(b, c)
            self.assertIn(b, {126, 127})
            self.assertTrue(0 <= d < 128)
        self.assertEqual(fast.fallbacks, 8)
        j = make(app, 0)
        j.seed = 13
        j.top_p = 0.7
        j.temperature = 1
        probs = torch.tensor([[0.4, 0.25, 0.15, 0.11, 0.09]], dtype=torch.float32)
        j2 = make(app, 1)
        j2.seed, j2.temperature, j2.top_p = j.seed, 1, j.top_p
        short, wide = Nucleus(2), Nucleus(5)
        for _ in range(25):
            self.assertEqual(short.sample(probs, [j]), wide.sample(probs, [j2]))
        self.assertEqual(short.fallbacks, 25)
        self.assertEqual(wide.fallbacks, 0)
        j.temperature = 1e-40
        self.assertEqual(fast(logits[:1], [j]), [127])
        with self.assertRaises(ValueError):
            Nucleus(1)
        with self.assertRaises(ValueError):
            Scheduler(2, 1024, Vocab(), "demo", join_ms=500)

    def test_http(self):
        app = Scheduler(4, 1024, Vocab(), "demo")
        ctx = Context()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "key"
            secret = secrets.token_urlsafe(32)
            path.write_text(secret, encoding="ascii")
            path.chmod(0o600)
            with Server(0, path, app) as server:
                port = server.server_address[1]

                def send(route, payload=None, auth=True):
                    c = http.HTTPConnection("127.0.0.1", port, timeout=5)
                    try:
                        c.request(
                            "GET" if payload is None else "POST",
                            route,
                            None if payload is None else json.dumps(payload),
                            {"Authorization": "Bearer " + secret} if auth else {},
                        )
                        with c.getresponse() as r:
                            return r.status, r.read()
                    finally:
                        c.close()

                def consume():
                    while jobs := app.batch():
                        tick(app, ctx, jobs, 2)

                threads = [
                    threading.Thread(target=f, daemon=True) for f in (server.serve_forever, consume)
                ]
                for t in threads:
                    t.start()
                try:
                    self.assertEqual(send("/slots", auth=False)[0], 401)
                    self.assertEqual(len(json.loads(send("/slots")[1])), 4)
                    self.assertEqual(send(CHAT, {"messages": []})[0], 400)
                    sample = {
                        "messages": [{"role": "user", "content": "abc"}],
                        "stream": True,
                        "temperature": 0,
                        "max_tokens": 6,
                    }
                    status, data = send(CHAT, sample)
                    self.assertEqual(status, 200)
                    self.assertEqual(data.count(b"data: "), 7)
                    self.assertTrue(data.endswith(b"data: [DONE]\n\n"))
                    sample.update(stream=False, max_tokens=2)
                    status, data = send(CHAT, sample)
                    self.assertEqual(status, 200)
                    self.assertEqual(json.loads(data)["usage"]["completion_tokens"], 2)
                finally:
                    app.stop()
                    server.shutdown()
                    for t in threads:
                        t.join(2)
                    self.assertFalse(any(t.is_alive() for t in threads))


if __name__ == "__main__":
    unittest.main()
