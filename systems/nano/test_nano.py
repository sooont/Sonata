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
        self.ragged_limit = 1024
        self.model = self
        self.b = 4
        self.after_submit = None
        self.cap = 512
        self.calls = []

    def reset_all(self):
        self.lengths = [0] * 4
        self.sums = [0] * 4

    def reset(self, i):
        self.lengths[i] = 0
        self.sums[i] = 0

    def run(self, ids, start, output=True, capture=False, width=None, lengths=None):
        self.calls.append((start, len(ids), ids.shape[1], capture))
        if capture and self.after_submit:
            self.after_submit()
        z = torch.zeros(len(ids), 128)
        for offset, row in enumerate(ids.tolist()):
            i = start + offset
            n = lengths[offset] if lengths is not None else len(row)
            self.sums[i] += sum(row[:n])
            self.lengths[i] += n
            if width is not None and self.lengths[i] > width:
                raise ValueError("overflow")
            z[offset, 80 + int(self.sums[i]) % 32] = 10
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
    def test_calibration_splits(self):
        from route_calibration import DATA, corpus

        daily = json.loads((DATA / "prompts.json").read_text(encoding="utf-8"))["daily"]
        data = corpus(DATA / "route_prompts.json", daily)
        self.assertEqual([len(data[k]) for k in ("rank", "validate")], [48, 16])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "overlap.json"
            for text in [daily[2], data["rank"][0], "  ", 3]:
                data["validate"][1] = text
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    corpus(path, daily)

    def test_prompt_visits_are_separate_from_validation(self):
        from route_calibration import DecodeRows, summarize

        recorder = DecodeRows(True)
        lengths = [7, 9, 8, 12]
        for i in range(28):
            for size in lengths:
                recorder(i, torch.arange(10, dtype=torch.int32).repeat(size, 1))
            recorder(i, torch.arange(10, 20, dtype=torch.int32).repeat(4, 1))
        rank = recorder.take(1)
        visits = recorder.take_prompts(lengths)
        self.assertFalse(recorder.prompts)
        self.assertEqual(visits["0"].sum(), sum(lengths) * 10)
        unseen = {k: np.roll(v, 32) for k, v in visits.items()}
        report = summarize(
            {"rank": [rank], "validate": [rank]},
            {"rank": list("abcd"), "validate": list("efgh")},
            {"rank": visits, "validate": unseen},
        )
        self.assertEqual(report["counts"]["6"][:10], [36] * 10)
        self.assertEqual(report["counts"]["6"][10:20], [4] * 10)
        self.assertEqual(report["counts"]["6"][32:42], [0] * 10)
        self.assertEqual(report["splits"]["rank"]["prefill_tokens"], 36)
        with self.assertRaises(ValueError):
            recorder.take_prompts(lengths)

    def test_route_collection_replay(self):
        from route_calibration import DecodeRows, summarize

        log = DecodeRows()
        rows = torch.arange(40, dtype=torch.int32).view(4, 10)
        for i in range(28):
            log(i, rows[:1])
            log(i, rows)
            log(i, rows + 10)
        rank = log.take(2)
        for i in range(28):
            log(i, rows + 472)
        validate = log.take(1)
        self.assertEqual(rank["3"][0, 0, 0], 0)
        self.assertEqual(validate["3"][0, 0, 0], 472)
        sets = {"rank": [rank], "validate": [validate]}
        texts = {"rank": list("abcd"), "validate": list("efgh")}
        report = summarize(sets, texts)
        self.assertEqual(report["samples"], 1)
        self.assertEqual(report["counts"]["3"][11], 2)
        self.assertEqual(report["counts"]["3"][500], 0)
        self.assertEqual(report["histogram"]["3"]["16"], [[16, 16, 1]])
        self.assertEqual(report["splits"]["rank"]["steps"], [2])
        validate.pop("1")
        with self.assertRaises(ValueError):
            summarize(sets, texts)

    def test_timed_placement(self):
        from cold_fit import MODES, fit
        from source import MANIFEST

        def device(best):
            table = []
            for m in (0, 40):
                times = {}
                for policy in MODES:
                    cost = 12 if policy == best else 30
                    times[policy] = {"median_us": cost, "p95_us": cost, "samples_us": [cost] * 8}
                table.append({"misses": m, "distinct": m, "equal": True, "timings": times})
            return {"format": "sonata.cold.v1", "batch": 4, "top": 10, "repeats": 8, "cases": table}

        profile = {
            "format": "sonata.nano.misses.v1",
            "revision": MANIFEST["revision"],
            "samples": 10,
            "counts": {str(k): [1] * 512 for k in [3, 38]},
            "histogram": {
                str(k): {str(i): [[0, 0, 10]] for i in range(0, 512, 16)} for k in (3, 38)
            },
        }
        stages = [([3], 1, 32), ([38], 0, 64)]
        times = [device("stage"), device("overlap")]
        keep, modes = fit(profile, stages, times)
        self.assertEqual(modes, {3: "overlap", 38: "stage"})
        self.assertEqual(keep[3], list(range(480)))
        self.assertEqual(keep[38], list(range(448)))
        times[0]["cases"][0]["equal"] = False
        with self.assertRaises(ValueError):
            fit(profile, stages, times)

    def test_cohort_summary(self):
        from cohorts import Cohorts, distribution

        counts = np.ones(512, np.int64)
        rows = np.array([[[511, 510, *range(8)]] * 4, np.arange(40).reshape(4, 10)])
        d = distribution(counts, rows, (0, 1, 2, 480))
        self.assertEqual(d["0"], [[0, 0, 2]])
        self.assertEqual(d["1"], [[0, 0, 1], [4, 1, 1]])
        self.assertEqual(d["2"], [[0, 0, 1], [8, 2, 1]])
        self.assertEqual(d["480"], [[8, 2, 1], [8, 8, 1]])
        with self.assertRaises(ValueError):
            distribution(counts, np.zeros_like(rows))
        rep = Cohorts()
        for _ in range(11):
            rep(5, torch.from_numpy(rows[0]))
        rep(5, torch.zeros(7, 10, dtype=torch.int32))
        out = rep.finish("chat", 8, "test")
        self.assertEqual(out["samples"], 11)
        self.assertEqual(sum(out["counts"]["5"]), 510)
        self.assertEqual(out["histogram"]["5"]["0"], [[0, 0, 11]])
        second = Cohorts()
        for _ in range(11):
            second(5, torch.from_numpy(rows[1]))
        with self.assertRaises(ValueError):
            second.finish("chat", 8, "test", out)
        checked = second.finish("fresh", 8, "test", out)
        self.assertEqual(checked["counts"], out["counts"])
        self.assertEqual(checked["kind"], "chat")
        self.assertEqual(checked["observed_on"], "fresh")
        self.assertNotEqual(out["histogram"], checked["histogram"])

    def test_miss_batches(self):
        from bench_cold import SHAPES, pattern, statistics_us

        rng = np.random.default_rng(6)
        for missing, unique in SHAPES:
            data = pattern(rng, missing, unique)
            self.assertEqual(data.shape, (4, 10))
            self.assertEqual(data.dtype, np.int32)
            self.assertTrue(np.all((data >= 0) & (data < 512)))
            self.assertTrue(all(len(set(row)) == 10 for row in data))
            cold = data[data >= 384]
            self.assertEqual(len(cold), missing)
            self.assertEqual(len(set(cold)), unique)
        with self.assertRaises(ValueError):
            pattern(rng, 7, 3)
        samples = list(range(1, 21))
        self.assertEqual(statistics_us(samples)["p95_us"], 19)
        self.assertEqual(statistics_us(samples)["median_us"], 10.5)

    def test_weighted_residual(self):
        import sys

        root = Path(__file__).resolve().parents[2]
        if (root / "sonata").is_dir():
            sys.path.insert(0, str(root))
        from precision_fit import accumulate, rank, residual

        ids = torch.tensor([[0, 1, 2], [0, 2, 3], [2, 3, 1]], dtype=torch.int32)
        values = torch.tensor(
            [
                [[10.0, 0.0], [-10.0, 0.0], [1.0, 1.0]],
                [[1.0, 0.0], [-1.0, 0.0], [2.0, -1.0]],
                [[2.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            ]
        )
        gram = np.zeros((4, 4), np.float64)
        accumulate(gram, ids[:2], values[:2])
        accumulate(gram, ids[2:], values[2:])
        direct = torch.zeros(3, 4, 2)
        for i in range(3):
            direct[i, ids[i].long()] = values[i]
        ref = direct.transpose(0, 1).reshape(4, -1)
        np.testing.assert_array_equal(gram, (ref @ ref.T).numpy())
        orders = rank(gram, [2, 2, 3, 2])
        self.assertEqual(orders["frequency"][0], 2)
        for order in orders.values():
            expected = [float(direct[:, order[k:]].sum(1).square().sum()) for k in range(5)]
            self.assertEqual(residual(gram, order, range(5)), expected)
        self.assertLess(
            residual(gram, orders["greedy"], [1])[0], residual(gram, orders["energy"], [1])[0]
        )

    def test_mixed_experts(self):
        from mixed import UPGRADE_BYTES, remap, select

        self.assertEqual(UPGRADE_BYTES, 1720320)
        counts = {"3": [4, 2, 9, 1, 4] + [0] * 507}
        ids, fraction = select(counts, 3)
        self.assertEqual(ids[3].tolist(), [2, 0, 4])
        self.assertAlmostEqual(fraction, 17 / 20)
        ordered = {"3": list(reversed(range(512)))}
        reserved, weight = select(counts, 3, ordered)
        self.assertEqual(weight, 0)
        self.assertEqual(reserved[3].tolist(), [511, 510, 509])
        kept = budget_placement(counts, [0], None, [508], min_keep=4, pinned=reserved)
        self.assertEqual(kept[3].tolist(), [2, 509, 510, 511])
        both = {"3": counts["3"], "4": counts["3"]}
        selected, _ = select(both, 2, widths={3: 0, 4: 4})
        split = budget_placement(both, [0], None, [1018], min_keep=3, pinned=selected)
        self.assertEqual([len(split[i]) for i in [3, 4]], [1, 5])
        with self.assertRaises(ValueError):
            select(both, 2, widths={3: 4, 4: 4})
        with self.assertRaises(ValueError):
            select(counts, 3, {"3": [1] * 512})
        with self.assertRaises(ValueError):
            budget_placement(counts, [0], None, [508], min_keep=3, pinned=reserved)
        table, source = remap(None, ids[3])
        self.assertEqual(table[:6].tolist(), [513, 0, 512, 1, 514, 2])
        self.assertEqual(source[:3].tolist(), [1, 3, 5])
        keep = budget_placement(counts, [0], None, [508], min_keep=4)
        self.assertEqual(keep[3].tolist(), [0, 1, 2, 4])
        with self.assertRaises(ValueError):
            budget_placement(counts, [0], None, [509], min_keep=4)
        table = -np.arange(1, 513, dtype=np.int32)
        table[[3, 9, 1, 2, 0, 4]] = np.arange(6)
        mapped, src = remap(table, ids[3])
        self.assertEqual(mapped[[5, 6, 7]].tolist(), [-6, -7, -8])
        self.assertEqual(src.tolist(), [2, 0, 1])
        for bad in ([4, 4], [6], [512], [-1], [], [1, 0, 2, 3, 4, 9]):
            with self.assertRaises(ValueError):
                remap(table, bad)

    def test_prefix_boundaries(self):
        from types import SimpleNamespace

        from checkpoint import Checkpoints, Slot

        ctx = Context()
        first, second = torch.zeros(4, 3), torch.zeros(4, 5)
        pos = torch.zeros(4, dtype=torch.int32)
        ctx.parts = [SimpleNamespace(cache=[(first, second)], b=4, pos=pos)]
        ck = Checkpoints(ctx, 2, 128)
        self.assertEqual(ck.host_bytes, 4 * 8 * 4 * 2)
        ids = list(range(544))
        self.assertEqual(ck.begin(2, b"a", ids[:300]), (0, 256))
        with self.assertRaises(ValueError):
            ck.commit(2, ids, 256)
        for length in (256, 384, 512):
            ctx.lengths[2] = length
            first[2].fill_(length)
            second[2].fill_(-length)
            ck.commit(2, ids, length)
        first.fill_(3)
        second.fill_(4)
        self.assertEqual(ck.begin(2, b"a", ids), (512, None))
        self.assertEqual(ck.begin(2, b"a", ids[:300] + [2] * 201), (256, 384))
        self.assertEqual(ctx.lengths[2], 256)
        self.assertEqual(pos.tolist(), [0, 0, 256, 0])
        self.assertTrue((first[2] == 256).all() and (second[2] == -256).all())
        self.assertTrue((first[1] == 3).all() and (second[3] == 4).all())
        self.assertEqual(ck.begin(1, b"a", ids), (0, 512))
        self.assertEqual(ck.begin(2, b"a", ids[:256]), (0, None))
        self.assertEqual(ck.begin(2, b"a", ids), (0, 512))
        single = Slot(1)
        single.begin(b"t", ids)
        single.append(ids, 256)
        single.append(ids, 384)
        self.assertIsNone(single.begin(b"t", [8] + ids[1:]))
        single.append(ids, 256)
        self.assertIsNone(single.begin(b"s", ids))
        single.append(ids, 256)
        self.assertIsNone(single.begin(None, ids))
        with self.assertRaises(ValueError):
            single.append(ids, 256)
        with self.assertRaises(ValueError):
            Slot(3)

    def test_prefix_affinity(self):
        app = Scheduler(4, 1024, Vocab(), "demo", prefix=True)

        def scoped(key, **extra):
            return Request(
                app,
                CHAT,
                dict(
                    messages=[{"role": "user", "content": "hello"}], prompt_cache_key=key, **extra
                ),
            )

        with self.assertRaises(ValueError):
            scoped("")
        with self.assertRaises(ValueError):
            scoped(42)
        self.assertIsNone(scoped("session", cache_prompt=False).cache_scope)
        a = scoped("session", id_slot=3)
        self.assertTrue(app.assign(a))
        self.assertNotEqual(a.cache_scope, b"session")
        self.assertEqual(len(a.cache_scope), 32)
        app.finish(a)
        b = scoped("session")
        self.assertTrue(app.assign(b))
        self.assertEqual(b.index, 3)
        concurrent = scoped("session")
        self.assertTrue(app.assign(concurrent))
        self.assertNotEqual(concurrent.index, 3)
        app.finish(b)
        app.finish(concurrent)
        other = scoped("other")
        self.assertTrue(app.assign(other))
        self.assertEqual(other.index, 1)

    def test_prefix_during_stream(self):
        from types import SimpleNamespace

        from checkpoint import Checkpoints

        app = Scheduler(4, 1024, Vocab(), "test", prefix=True)
        ctx = Context()
        # Use the slot sum as this fake model's one recurrent value.
        values = torch.zeros(4, 1)
        ctx.sums = values[:, 0]
        ctx.parts = [
            SimpleNamespace(
                cache=[(values, torch.zeros_like(values))],
                b=4,
                pos=torch.zeros(4, dtype=torch.int32),
            )
        ]
        ck = Checkpoints(ctx, 2, 128)

        def run(key, text, hit, abort=False):
            q = Request(
                app,
                CHAT,
                {
                    "messages": [{"role": "user", "content": text}],
                    "prompt_cache_key": key,
                    "temperature": 0,
                    "max_tokens": 4,
                    "id_slot": 1,
                    "timings_per_token": True,
                },
            )
            self.assertTrue(app.assign(q))
            tick(app, ctx, app.batch(), 128, checkpoints=ck)
            self.assertEqual(q.cached, hit)
            if abort:
                q.canceled.set()
            while any(app.jobs):
                tick(app, ctx, app.batch(), 128, checkpoints=ck)
            if not abort:
                (result,) = response(q, app.alias)
                self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], hit)
                self.assertEqual(result["timings"]["cache_n"], hit)
                self.assertEqual(result["timings"]["body_n"], 4)
                self.assertEqual(result["timings"]["thinking_n"], 0)
                return result["choices"][0]["message"]["content"]

        base = "a" * 300
        run("a", base, 0)
        run("a", base + "b" * 230, 256, True)
        reused = run("a", base + "c" * 230, 256)
        self.assertEqual(reused, run("a", base + "c" * 230, 512))
        self.assertEqual(reused, run("b", base + "c" * 230, 0))
        self.assertEqual(reused, run(None, base + "c" * 230, 0))
        self.assertEqual(reused, run("b", base + "c" * 230, 0))

    def test_precise_prefix(self):
        from sampling import covered

        row = np.zeros(9, np.int32)
        row[0] = 4
        row[1:5].view(np.float32)[:] = [0.1, 0.2, 0.4, 0.2]
        row[5:] = [7, 2, 4, 11]
        self.assertIsNone(covered(row, 1))
        self.assertIsNone(covered(row, 0.95))
        self.assertIsNone(covered(row, 0.6))
        cdf, ids = covered(row, 0.35)
        self.assertEqual(choose(cdf, ids, 0.35, 0.5), 4)
        row[0] = 5
        self.assertIsNone(covered(row, 0.2))
        row[0] = 0
        self.assertIsNone(covered(row, 0.2))

    def test_overlap_io(self):
        from serve import Outbox

        for stop in (False, True):
            app = Scheduler(4, 1024, Vocab(), "demo")
            ctx = Context()
            box = Outbox()
            ctx.after_submit = box.flush
            requests = [make(app, i, limit=i + 4, stream=True) for i in range(4)]
            for job in requests:
                self.assertTrue(app.assign(job))
            for step in range(7):
                tick(app, ctx, app.batch(), 8, outbox=box)
                if step == 0:
                    self.assertEqual(len(box), 0)
                    self.assertEqual([q.output.qsize() for q in requests], [1] * 4)
                if step == 1:
                    self.assertEqual(len(box), 4)
                    if stop:
                        requests[0].canceled.set()
            self.assertFalse(box)
            self.assertFalse(any(app.jobs))
            for i, q in enumerate(requests):
                n = 1 if i == 0 and stop else q.limit
                self.assertEqual(q.output.qsize(), n)
                self.assertEqual(
                    [q.output.get_nowait()[1] for _ in range(n)], list(range(1, n + 1))
                )

    def test_calibration(self):
        import sys

        from calibrate import calibrate, conditional, load_conditional, load_costs

        root = Path(__file__).resolve().parents[2]
        if (root / "sonata").is_dir():
            sys.path.insert(0, str(root))
        from sonata import Stage

        blocks = [*range(14), *range(20, 34)]
        stages = [Stage("a", 0, 20, 100, 14), Stage("b", 20, 40, 100, 14)]

        def measurement(n, early):
            span = 0.1 if (n == 4) == early else 0.2
            record = {
                "stages": [20, 20],
                "dense_bits": 4,
                "head_bits": 4,
                "lanes": False,
                "fused": True,
                "profile_collection": False,
                "cold_by_block": {},
                "graphs": True,
                "capacity": 8192,
                "hot": None,
                "remember": False,
                "kind": "fresh",
                "corpus": None,
                "group_prefill": False,
                "relay": True,
                "relay_router": early,
                "asynchronous": True,
            }
            record["run"] = {
                "steady": [
                    {
                        "batch": n,
                        "prompts": [10] * n,
                        "generated": [128] * n,
                        "generated_sha256": "a" * 64,
                        "context_bucket": 256,
                    }
                ]
            }
            record["join_trace"] = {
                "steps": 8,
                "block_medians": {str(k): {"span_ms": span} for k in blocks},
            }
            return record

        samples = [measurement(n, t) for n in [1, 4] for t in (False, True)]
        final = calibrate(samples[2:])
        spec = final["spec"]
        owners = ["a", "b"]
        costs = load_costs(final, spec, owners)
        self.assertEqual(costs["a", "b", "early"], 1400000)
        data = json.loads(json.dumps(conditional(samples)))
        costs, rules = load_conditional(data, spec, owners, stages, blocks, 4, 0)
        self.assertEqual(costs["a", "b", "early"], 1900000)
        self.assertEqual(sum(bool(r.override) for r in rules["a", "b"].values()), 4)
        self.assertEqual(rules["a", "b"][0].choose(1), "late")
        self.assertEqual(rules["a", "b"][0].choose(4), "early")
        for bad in (
            {"core_plan": {"share_experts": 128}},
            {"pipeline": True},
            {"core_plan": {"conditional": {"3": 1}}},
        ):
            with self.assertRaises(ValueError):
                calibrate([samples[0] | bad])
        with self.assertRaises(ValueError):
            conditional([samples[0] | {"wide_rows": True}, *samples[1:]])
        with self.assertRaises(ValueError):
            conditional(samples[1:])
        samples[0]["run"]["steady"][0]["generated_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            conditional(samples)

    def test_placement_permutation(self):
        counts = {str(i): list(range(512)) for i in range(40)}
        devices = [1, 9, 5]
        got = budget_placement(counts, devices, [10, 25], [2, 7, 3], targets=[5, 1, 9])
        self.assertEqual(
            [
                sum(512 - len(v) for k, v in got.items() if lo <= k < hi)
                for lo, hi in [(0, 10), (10, 25), (25, 40)]
            ],
            [3, 2, 7],
        )
        with self.assertRaises(ValueError):
            budget_placement(counts, devices, [10, 25], [2, 7, 3], targets=[5, 5, 9])

    def test_split_numbers(self):
        from graph import shard_mask

        for i in (0, 3, 20, 39):
            for n in (1, 3, 32, 128, 255, 256, 257, 509, 511):
                ids = shard_mask(i, n)
                self.assertEqual(ids.dtype, np.bool_)
                self.assertEqual(len(ids), 512)
                self.assertEqual(ids.sum(), n)
                self.assertEqual((~ids).sum(), 512 - n)
        for n in (-1, 0, 512):
            with self.assertRaises(ValueError):
                shard_mask(0, n)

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
        a.locations = torch.zeros(4, 128, dtype=torch.int32)
        a.tags = torch.zeros(4, 2, dtype=torch.int32)
        s = a.slots(1, 2)
        self.assertEqual(s.host, 123456 + 128 * 1024)
        s.recent.fill_(1)
        s.invalidate(0, 1)
        self.assertEqual(a.tags[:, 0].tolist(), [0, -1, 0, 0])
        self.assertEqual(a.locations[:, 4].tolist(), [0, -1, 0, 0])
        self.assertEqual(a.recent[:, 0, 0].tolist(), [0.0, 1.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            s.close()
        with self.assertRaises(ValueError):
            a.slots(3, 2)

    def test_slot_gaps(self):
        def replay(on):
            app = Scheduler(4, 1024, Vocab(), "demo")
            ctx = Context()
            jobs = [
                make(app, i, "ab" * i + "c", limit=limit) for i, limit in enumerate((10, 2, 9, 7))
            ]
            for job in jobs:
                self.assertTrue(app.assign(job))
            for _ in range(4):
                tick(app, ctx, app.batch(), 32, merge_gaps=on)
            self.assertEqual([j.generated for j in jobs], [4, 2, 4, 4])
            self.assertFalse(app.jobs[1])
            self.assertEqual(ctx.lengths[1], len(jobs[1].prompt) + (3 if on else 1))
            # A newly arriving prompt must overwrite the padded slot safely.
            jobs.append(make(app, 1, "z" * 32, limit=3))
            self.assertTrue(app.assign(jobs[-1]))
            while any(app.jobs):
                tick(app, ctx, app.batch(), 16, merge_gaps=on)
            return [next(response(j, app.alias))["choices"] for j in jobs], len(ctx.calls)

        ref, base = replay(False)
        got, combined = replay(True)
        self.assertEqual(ref, got)
        self.assertLess(combined, base)
        ctx = Context()
        app = Scheduler(4, 1024, Vocab(), "demo")
        for i in [0, 2]:
            self.assertTrue(app.assign(make(app, i)))
        ctx.lengths[1] = ctx.capacity
        for _ in range(2):
            tick(app, ctx, app.batch(), 8, merge_gaps=True)
        self.assertEqual(ctx.lengths[1], ctx.capacity)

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

    def test_decode_holes(self):
        from types import SimpleNamespace

        from serve import bridge

        ctx = Context()
        ctx.skip_idle_experts = True
        calls = []
        run = ctx.run

        def record(*args, idle=(), **kwargs):
            calls.append(idle)
            return run(*args, **kwargs)

        ctx.run = record
        jobs = [SimpleNamespace(index=i, prev=i + 10) for i in (0, 2, 3)]
        self.assertEqual(bridge(ctx, jobs).argmax(-1).tolist(), [90, 92, 93])
        self.assertEqual(bridge(ctx, [jobs[0], jobs[2]]).argmax(-1).tolist(), [100, 106])
        self.assertEqual(calls, [(1,), (1, 2)])
        self.assertEqual(ctx.lengths, [2] * 4)
        self.assertIsNone(bridge(ctx, jobs[1:]))

    def test_prompt_mask_scope(self):
        from types import SimpleNamespace

        from prompt_graph import project_valid_rows

        cpu = torch.device("cpu")
        layer = SimpleNamespace(
            routed=True,
            recorder=None,
            prompt_masks=None,
            controls=[SimpleNamespace(device=cpu)],
        )
        stage = SimpleNamespace(blocks=[layer, SimpleNamespace(routed=False)])
        with (
            self.assertRaisesRegex(RuntimeError, "capture test"),
            project_valid_rows(stage, 13, True) as masks,
        ):
            self.assertIs(layer.prompt_masks, masks)
            rows, mask = masks[cpu]
            torch.ge(rows, 8, out=mask)
            self.assertEqual(mask.flatten().tolist(), [False] * 8 + [True] * 5)
            with self.assertRaises(ValueError), project_valid_rows(stage, 13, True):
                pass
            raise RuntimeError("capture test")
        self.assertIsNone(layer.prompt_masks)
        layer.recorder = object()
        with self.assertRaises(ValueError), project_valid_rows(stage, 13, True):
            pass

    def test_prompt_wave_checks_all_slots_before_writing(self):
        from prompt_graph import PromptGraph

        ctx = Context()
        ctx.vocab = 128
        ctx.lengths[1] = 6
        graph = PromptGraph.__new__(PromptGraph)
        graph.ctx, graph.size, graph.overlap, graph.bridges = ctx, 8, True, []
        graph.run = lambda i, p, fill: ctx.run(torch.tensor([p]), start=i)
        for case in [
            [],
            [(2, [3]), (2, [4])],
            [(0, [1]), (1, [1])],
            [(0, [2]), (3, [128])],
            [(0, [2]), (4, [2])],
            [(0, [1]), (2, [0] * 9)],
        ]:
            with self.assertRaises(ValueError):
                graph.run_many(case)
            self.assertFalse(ctx.calls)
        scores = graph.run_many([(3, [4, 1]), (0, [3])])
        self.assertEqual(scores.argmax(-1).tolist(), [85, 83])
        self.assertEqual(ctx.lengths, [1, 6, 0, 2])

    def test_prompt_wave_mixed_lengths(self):
        from types import SimpleNamespace

        results = []
        for overlap, streaming in [(False, False), (True, False), (True, True)]:
            app = Scheduler(4, 1024, Vocab(), "demo")
            ctx = Context()
            jobs = [make(app, i, chr(65 + i) * n, limit=7) for i, n in enumerate((6, 24, 3, 9))]
            groups = []

            def many(pairs, ctx=ctx, groups=groups, on_ready=None):
                pairs = list(pairs)
                groups.append([i for i, _ in pairs])
                rows = [ctx.run(torch.tensor([p]), start=i) for i, p in pairs]
                if on_ready:
                    for (i, _), row in reversed(list(zip(pairs, rows, strict=True))):
                        on_ready(i, row)
                return torch.cat(rows)

            fixed = SimpleNamespace(size=12, overlap=True, run_many=many)
            for j in jobs:
                self.assertTrue(app.assign(j))
            while any(app.jobs):
                tick(
                    app,
                    ctx,
                    app.batch(),
                    12,
                    fixed=fixed if overlap else None,
                    stream_prompts=streaming,
                )
            self.assertEqual(groups, [[0, 3]] if overlap else [])
            results.append([next(response(j, app.alias))["choices"] for j in jobs])
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])

    def test_prefill(self):
        for chunk in (16, 8):
            for rows in ((10, 11, 12, 13), (11, 11, 11, 11), (5, 15, 6, 8)):
                results = []
                for joined in (False, True):
                    app = Scheduler(4, 1024, Vocab(), "demo")
                    ctx = Context()
                    jobs = [make(app, i, chr(65 + i) * n, limit=6) for i, n in enumerate(rows)]
                    for job in jobs:
                        self.assertTrue(app.assign(job))
                    while any(app.jobs):
                        tick(app, ctx, app.batch(), chunk, joined)
                    if chunk == 16 and rows[0] >= 10:
                        self.assertEqual(ctx.calls[0][1], 4 if joined else 1)
                    self.assertEqual(ctx.lengths, [n + 6 for n in rows])
                    results.append([next(response(j, app.alias))["choices"] for j in jobs])
                self.assertEqual(results[0], results[1])

    def test_portable_metrics(self):
        from bench_portable import reduce_trial, summary

        rows = [
            {
                "client": i,
                "sent": 0.0,
                "first": i + 0.1,
                "last": i + 0.9,
                "first_body": None,
                "end": i + 1.0,
                "completion": 50,
                "e2e_tps": 50 / (i + 1.0),
            }
            for i in range(4)
        ]
        run = reduce_trial(rows)
        self.assertEqual(run["received_overlap_s"], 0)
        self.assertEqual(summary([run])["overlapped"], 0)
        self.assertAlmostEqual(run["total_e2e_tps"], 50.0)
        for row in rows:
            row["first"] = 0.2
        run = reduce_trial(rows)
        self.assertAlmostEqual(run["received_overlap_s"], 0.7)
        self.assertEqual(summary([run])["body_overlapped"], 0)
        rows[1]["e2e_tps"] = 10
        with self.assertRaises(ValueError):
            reduce_trial(rows)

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
