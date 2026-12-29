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
from codec import LEVELS, repack, unpack
from engine import layout, placement
from export import routed_key
from graph import pattern
from native import History
from pack import dimensions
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

    def test_sampler(self):
        app = Scheduler(4, 1024, Vocab(), "demo")
        a, b = make(app, 0), make(app, 1)
        a.temperature = b.temperature = 0.7
        a.seed = b.seed = 23
        x = torch.arange(16, dtype=torch.float32).repeat(2, 1)
        for _ in range(8):
            u, v = pick(x, [a, b])
            self.assertEqual(u, v)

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
