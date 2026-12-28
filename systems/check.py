"""CPU-only integrity checks for published timings, plans, and dry-run commands."""
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
import unittest

from moe import report, waits, step_report
from transport import summary
from transport.run import cases

ROOT = Path(__file__).resolve().parent


class Evidence(unittest.TestCase):
    def test_runs(self):
        cases_per_version = {"v1": 6, "v2": 15, "flow": 3}
        expected = {
            ("v1",0): [18.343,15.234,14.585],
            ("v1",1): [18.404,15.246,14.528],
            ("v2",0): [18.113,15.088,13.506],
            ("v2",1): [18.125,14.984,13.447],
            ("flow",0): [14.334,13.278,12.198],
            ("flow",1): [14.165,13.289,12.155],
        }
        total = 0
        for (version, run), reference in expected.items():
            path = ROOT / f"moe/data/ffn-{version}-{run}.csv.gz"
            values = report.summarize(report.read(path),strict=True)
            self.assertEqual(values["cpu_rows"],411)
            self.assertEqual(values["assignments"],960)
            self.assertEqual(values["max_oracle_delta"],0)
            self.assertEqual(len(values["cases"]),cases_per_version[version])
            total += values["rows"]
            latencies = {tuple(row[:3]): row[5] for row in values["cases"]}
            if version == "flow":
                keys = [("mapped","stream",k) for k in ("graph","fence","flow")]
            else:
                best = "packed" if version == "v1" else "mapped"
                keys = [("dense","serial","graph"),("dense","stream","graph"),(best,"stream","graph")]
            for key, want in zip(keys,reference):
                self.assertAlmostEqual(latencies[key],want,delta=.00051)
        self.assertEqual(total,119040)

    def test_partition(self):
        for run in (0, 1):
            rows = report.read(ROOT/f"moe/data/ffn-flow-{run}.csv.gz")
            parts = waits.decompose(rows)
            self.assertEqual(waits.compare(parts, ("mapped","stream","fence"),
                                           ("mapped","stream","flow")), (78, 80))
            for total, components, _ in parts.values():
                self.assertAlmostEqual(sum(components), total, places=8)
            rows[0]["join_us"] = "inf"
            with self.assertRaises(ValueError):
                waits.decompose(rows)

    def test_full_cpu_steps(self):
        data = ROOT/"moe/data"
        rows = step_report.read(data/"cpu-steps.csv")
        result = step_report.summarize(rows)
        self.assertEqual((result["rows"], result["threads"], result["steps"], result["vocab"]),
                         (384, 60, 24, 129280))
        self.assertEqual(result["treatment"], "flow")
        for comparison, expected in zip(result["summary"], [(116.843,117.364), (117.098,116.756)]):
            for duration, target in zip(comparison[1:3], expected):
                self.assertAlmostEqual(duration, target, delta=.00051)
        with self.assertRaises(ValueError):
            step_report.summarize(rows[1:])
        rows[0]["flow"] = "1"
        with self.assertRaises(ValueError):
            step_report.summarize(rows)

    def test_reject_bad_data(self):
        rows = report.read(ROOT/"moe/data/ffn-flow-0.csv.gz")[:20]
        with self.assertRaises(ValueError):
            report.summarize(rows[:-1])
        rows[0]["max_schedule_delta"] = "nan"
        with self.assertRaises(ValueError):
            report.summarize(rows)

    def test_socket_copy(self):
        data = ROOT/"moe/data"
        rows = step_report.read(data/"cpu-copy.csv")
        result = step_report.summarize(rows)
        self.assertEqual(result["rows"], 384)
        self.assertEqual(result["copy_GiB"], 123.299560546875)
        self.assertEqual(result["copy_median_s"], 4.620493)
        self.assertEqual([group[-1] for group in result["summary"]], [17, 19])
        for name in ["step-cores", "copy-cores"]:
            cpus = json.loads((data/(name+".json")).read_text())
            self.assertEqual([len(mask) for mask in cpus], [60, 60])
            self.assertEqual(len(set(cpus[0]+cpus[1])), 120)
            self.assertTrue(all(cpu//96 == 1-lane for lane, mask in enumerate(cpus) for cpu in mask))
        rows[0]["copy_us"] = "1"
        with self.assertRaises(ValueError):
            step_report.summarize(rows)

    def test_resident_sets(self):
        ranking = (ROOT/"placement/pref.rank").read_text().splitlines()
        plan = (ROOT/"moe/residency.txt").read_text().splitlines()
        self.assertEqual((len(plan),len(ranking)),(40,40))
        lengths = Counter()
        for r, p in zip(ranking,plan):
            self.assertEqual(sorted(map(int,r.split())), list(range(384)))
            n = len(p.split())
            self.assertEqual(r.split()[:n],p.split())
            lengths[n] += 1
        self.assertEqual(lengths,{105:20,104:11,103:7,98:2})

    def test_transport(self):
        path = ROOT/"transport/data/dual-9654-l40.csv"
        rows = list(summary.aggregate(path))
        self.assertEqual(sum(row[6]*row[7] for row in rows),756)
        timings = {tuple(r[:6]): r[-3] for r in rows}
        self.assertEqual(timings["request_reply","gpu0","cpu1",1,41008,40960],13.38)
        self.assertEqual(timings["p2p","gpu0","gpu1",1,40960,0],6.62)
        self.assertEqual(len(cases(0,[70,112,118,143],[0,1])),22)

    def test_no_service_launch(self):
        profiles = json.loads((ROOT/"runtime/profiles.json").read_text())
        with TemporaryDirectory() as tmp:
            for profile in ("release","flow"):
                self.assertIn(profile,profiles)
                result = sp.check_output([sys.executable,"-B",str(ROOT/"runtime/launch_pair.py"),
                       "--profile",profile,"--image","pocketroute:local",
                       "--weights",tmp,"--key-file","unused.key","--bin",tmp],text=True,cwd=tmp)
                self.assertIn("Preview only",result)
                self.assertIn("-np 4",result)
                self.assertEqual("PR_HOST_FLOW=1" in result,profile=="flow")


if __name__ == "__main__":
    unittest.main()
