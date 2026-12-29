"""Offline coverage tests for Nsight time attribution."""

import csv
import json
import unittest
from pathlib import Path

from check_logits import check, read
from host_probe import extract as extract_host
from host_report import summarize as host_summary
from trace_report import analyze, covered, merge, summarize


class Trace(unittest.TestCase):
    folder = Path(__file__).parent / "data"

    def test_input_timeouts(self):
        # An input timeout is real data. Keep it separate from the decode step.
        records = ["PR_CLOCK 0 10 110 120 2", "0,2,48,200,12.0"]
        for i in range(40):
            t = 220 + i * 100
            records.append(f"PR_CLOCK {i + 1} {t} {t + 5} {t + 75} 0")
        prefill = []
        rows = extract_host("\n".join(records), 1, prefill)
        self.assertEqual(len(rows), 40)
        self.assertEqual(
            prefill, [{"index": 0, "work_ns": 10, "wait_ns": 100, "source": 2}]
        )
        self.assertEqual(rows[0]["wait_ns"], 5)
        with self.assertRaises(ValueError):
            extract_host("\n".join(records[:-1]), 1)
        records[2] = "PR_CLOCK 1 165 169 330 1"
        with self.assertRaises(ValueError):
            extract_host("\n".join(records), 1)

    def test_handoff(self):
        summary = host_summary(self.folder / "clock")
        self.assertEqual(list(summary), ["a1", "b1", "b2", "a2", "a-trace", "b-trace"])
        for name, record in summary.items():
            self.assertEqual(record["steps"], 24)
            self.assertEqual(record["input_timeouts"], 3)
            self.assertEqual(record["decode_timeouts"], 0)
            self.assertEqual(record["early"] > 0, name.startswith("b"))
        self.assertGreater(summary["a-trace"]["first_wait_us"], 2000)
        self.assertLess(summary["a1"]["first_wait_us"], 100)

    def test_hybrid(self):
        now = read(self.folder / "hybrid-fma.ndjson")
        previous = read(self.folder / "hybrid-original.ndjson")
        for mode in ("off", "graph", "join"):
            for suffix in ("", "-trace"):
                entry = now[mode + suffix]
                self.assertEqual(
                    (entry["different"], entry["top1_equal"], entry["values"]),
                    (0, 48, 6205440),
                )
        self.assertEqual(previous["join"]["top1_equal"], 47)
        self.assertEqual(previous["graph"]["different"], 0)

    def test_invalid_summary(self):
        data = (self.folder / "hybrid-fma.ndjson").read_text(encoding="utf8")
        for issue in ("short", "duplicate", "inconsistent", "nan"):
            reports = [json.loads(line) for line in data.splitlines()]
            rows = reports[1]["metrics"]
            if issue == "short":
                rows.pop()
            elif issue == "duplicate":
                rows[4] = rows[3]
            elif issue == "inconsistent":
                rows[2]["top1_same"] = False
            else:
                rows[0]["max_abs"] = float("nan")
            with self.assertRaises(ValueError):
                check(reports)

    def test_device_evidence(self):
        for label in ("original", "fma-off", "fma-graph", "fma-join"):
            with (self.folder / f"trace-{label}.csv").open(encoding="utf8") as f:
                rows = [{k: int(v) for k, v in x.items()} for x in csv.DictReader(f)]
            n, _, shares = summarize(rows)
            self.assertEqual(n, 24)
            self.assertAlmostEqual(
                sum(
                    shares[k]
                    for k in ("kernel_ns", "other_gap_ns", "no_kernel_in_branch_ns")
                ),
                100,
                places=2,
            )
            self.assertLess(shares["join_ns"], shares["kernel_ns"])
            if label == "original":
                continue
            with (self.folder / f"trace-{label}-layers.csv").open(encoding="utf8") as f:
                detail = [{k: int(v) for k, v in d.items()} for d in csv.DictReader(f)]
            self.assertEqual(len(detail), 960)
            for i, d in enumerate(detail):
                self.assertEqual((d["step"], d["layer"]), divmod(i, 40))
                self.assertEqual(d["branch_ns"], d["kernel_ns"] + d["no_kernel_ns"])
                self.assertTrue(0 <= d["copy_only_ns"] <= d["no_kernel_ns"])
                self.assertEqual(d["reduction_ns"] == 0, label == "fma-join")
            for i, r in enumerate(rows):
                parts = detail[40 * i : 40 * (i + 1)]
                self.assertEqual(
                    r["no_kernel_in_branch_ns"], sum(t["no_kernel_ns"] for t in parts)
                )
                self.assertEqual(r["join_ns"], sum(t["add_or_fused_ns"] for t in parts))
                self.assertEqual(r["branch_ns"], sum(t["branch_ns"] for t in parts))

    def test_cpu_branch_copies(self):
        kernels = [
            (1, 3, "host_call_store"),
            (2, 5, "other"),
            (12, 13, "host_add"),
            (16, 18, "moe_weighted_reduction"),
        ]
        detail = []
        analyze(
            0, 20, kernels, layers=1, copies=[(2, 6), (4, 8), (11, 15)], detail=detail
        )
        self.assertEqual(detail[0]["copy_only_ns"], 4)
        self.assertEqual(detail[0]["kernel_ns"], 2)
        self.assertEqual(detail[0]["reduction_ns"], 2)
        with self.assertRaises(ValueError):
            analyze(0, 20, kernels[:-1], layers=1, detail=[])

    def test_union(self):
        self.assertEqual(
            merge([(30, 50), (1, 2), (0, 4), (29, 30)]), [(0, 4), (29, 50)]
        )
        self.assertEqual(covered([(1, 4), (2, 3), (2, 7)]), 6)
        with self.assertRaises(ValueError):
            merge([(1, 0)])

    def test_parallel(self):
        # A resident kernel spans the handoff, and the two streams overlap.
        kernels = [
            (2, 6, "resident1"),
            (3, 4, "host_call_store"),
            (5, 8, "resident2"),
            (12, 14, "pr_join_kernel"),
        ]
        d = analyze(0, 20, kernels, layers=1)
        self.assertEqual(
            (d["kernel_ns"], d["branch_ns"], d["no_kernel_in_branch_ns"]), (8, 8, 4)
        )
        self.assertEqual(d["other_gap_ns"], 8)
        kernels[-1] = (12, 14, "host_add")
        self.assertEqual(d, analyze(0, 20, kernels, layers=1))
        with self.assertRaises(ValueError):
            analyze(0, 20, kernels[2:], layers=1)
        with self.assertRaises(ValueError):
            analyze(0, 20, kernels, layers=2)

    def test_accounting(self):
        kernels = []
        for j in range(40):
            k = j * 10
            kernels.extend(
                [(k, k + 2, "host_call_store"), (k + 6, k + 7, "pr_join_kernel")]
            )
        d = {"step": 0, **analyze(0, 400, kernels)}
        n, _, shares = summarize([d])
        self.assertEqual(
            (n, shares["kernel_ns"], shares["no_kernel_in_branch_ns"]), (1, 30, 40)
        )
        d["other_gap_ns"] += 1
        with self.assertRaises(ValueError):
            summarize([d])


if __name__ == "__main__":
    unittest.main()
