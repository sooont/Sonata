"""Offline regression checks for the full-model workload, launchers and evidence."""

import unittest
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import graph_report as report
import graph_watch as watch
import graph_workload as workload
import launch_pair as pair


class Command(unittest.TestCase):
    def test_monitor_counts_only_shared_threads(self):
        before = (1.0, 11, 3.0, {(33, 7): 0.5, (44, 9): 0.2})
        after = (2.0, 11, 6.5, {(33, 7): 1.25, (44, 14): 11.5})
        self.assertEqual(watch.usage(before, after), (3.5, 0.75))
        with self.assertRaises(ValueError):
            watch.usage(before, (3.0, 33, 8.0, {}))

    @staticmethod
    def build(profile, **overrides):
        opt = {
            "profile": profile,
            "image": "local-image",
            "bin": Path("bin"),
            "weights": Path("weights"),
            "key_file": Path("key"),
            "run": False,
            "port": 18767,
            "threads": 104,
            "cap": None,
            "plan": None,
            "wait_ms": None,
        }
        opt.update(overrides)
        args = pair.select_options(Namespace(**opt))
        return pair.compose(
            args, [v for k in range(60) for v in (96 + k, k)], ["a", "b"]
        )

    def test_two_upstream_controls(self):
        server = self.build("native")
        pair_cmd = self.build("upstream")
        self.assertEqual(
            server[server.index("--entrypoint") + 1], "/opt/engine/llama-server"
        )
        self.assertNotIn("/opt/engine/pair_server.py", server)
        self.assertTrue(any(s.startswith("OMP_PLACES=") for s in server))
        self.assertEqual(server[server.index("--moe-cache-mib") + 1], "69400")
        self.assertEqual(pair_cmd[pair_cmd.index("--moe-cache-mib") + 1], "34700")
        self.assertIn("/opt/engine/pair_server.py", pair_cmd)
        for cmd in (server, pair_cmd):
            self.assertFalse(
                any(v.startswith(("PR_GRAPH_", "DS4_FIXED", "PR_HOST_")) for v in cmd)
            )
            self.assertEqual(cmd[cmd.index("-np") + 1], "4")
            self.assertEqual(cmd[cmd.index("-c") + 1], "1048576")

    def test_flags(self):
        off = self.build("graph-off")
        self.assertIn("DS4_FIXED=ticket", off)
        self.assertIn("PR_GRAPH_LANES=0", off)
        on = self.build("graph", graph_lanes=3, graph_join=True)
        self.assertIn("PR_GRAPH_LANES=3", on)
        self.assertIn("PR_GRAPH_JOIN=1", on)
        with self.assertRaises(ValueError):
            self.build("upstream", graph_join=True)
        with self.assertRaises(ValueError):
            self.build("graph", graph_lanes=9)
        with self.assertRaises(ValueError):
            pair.check_cores(list(range(120)), 104)

    def test_cases(self):
        for block in (0, 1):
            cases = list(workload.cases(block=block))
            self.assertEqual(
                [c["kind"] for c in cases], ["chat", "fresh"] * 3 + ["review"]
            )
            self.assertTrue(all(c["limit"] == 384 for c in cases))
            self.assertTrue(
                all(
                    c["fixed_work"] == c["pin_slots"] == (c["kind"] == "chat")
                    for c in cases
                )
            )


class Traces(unittest.TestCase):
    def test_corrected(self):
        folder = report.HERE / "data/corrected"
        self.assertEqual(report.verify_archive(folder), (0, 0, 0))
        trials = list(report.read(folder / "graph.ndjson.gz"))
        summaries = report.summarize(trials)
        self.assertEqual(
            set(summaries),
            {
                (case, engine)
                for case in ("fresh", "chat")
                for engine in ("off", "graph2", "join2")
            },
        )
        self.assertTrue(
            all(s["rounds"] == 3 and s["min_shared"] >= 222 for s in summaries.values())
        )
        self.assertTrue(all(g["limit"] == 256 for g in trials))
        counters = report.audit_dispatch(
            report.read(folder / "graph-dispatch.ndjson.gz")
        )
        self.assertEqual(set(counters), {(g["block"], g["tag"]) for g in trials})
        self.assertEqual(round(summaries["fresh", "join2"]["total"], 2), 138.87)

    def test_shared_direct(self):
        folder = report.HERE / "data/shared"
        report.verify_archive(folder)
        trials = list(report.read(folder / "graph.ndjson.gz"))
        summaries = report.summarize(trials)
        self.assertEqual(
            set(summaries),
            {(k, t) for k in ("chat", "fresh") for t in ("native", "graph2")},
        )
        self.assertTrue(all(s["rounds"] == 3 for s in summaries.values()))
        self.assertTrue(all(g["limit"] == 256 for g in trials))

    @classmethod
    def setUpClass(cls):
        folder = report.HERE / "data"
        cls.runs = list(report.read(folder / "graph.ndjson.gz"))
        cls.counters = list(report.read(folder / "graph-dispatch.ndjson.gz"))

    def test_evidence(self):
        result = report.summarize(self.runs)
        self.assertIn(("fresh", "stock"), result)
        self.assertIn(("fresh", "graph2"), result)
        self.assertIn(("fresh", "off"), result)
        counts = report.audit_dispatch(self.counters)
        self.assertEqual(set(counts), {(g["block"], g["tag"]) for g in self.runs})
        self.assertTrue(all(v["min_shared"] >= 64 for v in result.values()))

    def test_wrong_counts(self):
        valid = next(g for g in self.runs if g["kind"] == "chat")
        for key, v in [("cache", 1), ("overlap_n", 0), ("n", 0), ("e2e_tps", 9000)]:
            bad = deepcopy(valid)
            bad["rows"][0][key] = v
            with self.assertRaises(ValueError):
                report.validate(bad)
        with self.assertRaises(ValueError):
            report.summarize([valid, valid])
        with self.assertRaises(ValueError):
            report.summarize(self.runs[1:])

    def test_dispatch(self):
        item = deepcopy(next(c for c in self.counters if c["tag"] == "graph2"))
        event = next(e for e in reversed(item["events"]) if e["type"] == "PR_GRAPH")
        event["fallback"] = 1
        with self.assertRaises(ValueError):
            report.audit_dispatch([item])
        event["fallback"] = 0
        event["layer_mask"] = "0"
        with self.assertRaises(ValueError):
            report.audit_dispatch([item])


if __name__ == "__main__":
    unittest.main()
