"""Offline coverage tests for Nsight time attribution."""

import unittest

from trace_report import analyze, covered, merge, summarize


class Trace(unittest.TestCase):
    def test_union(self):
        self.assertEqual(merge([(30, 50), (1, 2), (0, 4), (29, 30)]), [(0, 4), (29, 50)])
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
        self.assertEqual((d["kernel_ns"], d["branch_ns"], d["no_kernel_in_branch_ns"]), (8, 8, 4))
        self.assertEqual(d["other_gap_ns"], 8)
        with self.assertRaises(ValueError):
            analyze(0, 20, kernels[2:], layers=1)
        with self.assertRaises(ValueError):
            analyze(0, 20, kernels, layers=2)

    def test_accounting(self):
        kernels = []
        for j in range(40):
            k = j * 10
            kernels.extend([(k, k + 2, "host_call_store"), (k + 6, k + 7, "pr_join_kernel")])
        d = {"step": 0, **analyze(0, 400, kernels)}
        n, _, shares = summarize([d])
        self.assertEqual((n, shares["kernel_ns"], shares["no_kernel_in_branch_ns"]), (1, 30, 40))
        d["other_gap_ns"] += 1
        with self.assertRaises(ValueError):
            summarize([d])


if __name__ == "__main__":
    unittest.main()
