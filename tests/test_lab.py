"""Run from the repository root with python tests/test_lab.py."""
import sys
import tempfile
import unittest
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compress import ROOT, decode, encode, pack4, prune, teacher, unpack4
from mixed import roundtrip
from shift import target, exact, bypass
from bench_report import parse


class LabTest(unittest.TestCase):
    def test_layout(self):
        row = torch.tensor([[-7., 7., 0., 0., 0., 0., 0., 0.]])
        self.assertEqual(pack4(row), bytes.fromhex("00 3c e0 77 77 77"))
        self.assertTrue(torch.equal(unpack4(pack4(row), 8), row.flatten()))
        for bits in (2, 4):
            y, _ = roundtrip(torch.zeros_like(row), bits, 8)
            self.assertEqual(y.abs().sum().item(), 0)

    def test_roundtrip(self):
        student = prune(teacher(), 16, 9)
        for bits in (32, 4):
            data = encode(student, bits)
            self.assertEqual(encode(decode(data), bits), data)
            for bad in (data[:5], data[:-1], data + b"!", data[:4] + b"\x00" + data[5:]):
                with self.assertRaises(ValueError):
                    decode(bad)

    def test_fixture(self):
        for name in ("student", "shift"):
            with self.subTest(model=name):
                self.check_trace(ROOT / "models" / (name + ".prc"))

    def check_trace(self, path):
        net = decode(path.read_bytes())
        rows = torch.tensor([[float(x) for x in line.split()]
                             for line in path.with_suffix(".txt").read_text().splitlines()])
        logits, routes = net(rows[None, :, 0].long())
        torch.testing.assert_close(routes[0], rows[:, 1:3].long())
        torch.testing.assert_close(logits[0], rows[:, 3:], rtol=0, atol=1e-4)

    def test_shift(self):
        self.assertEqual(target(torch.tensor([[3, 7, 0, 2]])).tolist(), [[3, 2, 0, 7]])
        model = decode((ROOT / "models/shift.prc").read_bytes())
        digits = torch.tensor([[int(c) for c in f"{i:04}"] for i in range(10000)])
        perm = torch.randperm(10000, generator=torch.Generator().manual_seed(2026))
        held = digits[perm[9000:]]
        self.assertEqual(exact(model, held), 1000)
        self.assertEqual(exact(bypass(model), held), 9)

    def test_benchmark_records(self):
        files = ROOT / "experiments"
        for cpu in (64, 160):
            source = files / f"epyc{cpu}.csv"
            rounds, keys, sizes, count = parse(source)
            self.assertEqual((len(rounds), len(keys), count), (40, 4, 2048))
            self.assertEqual(sizes, {"packed": 2048, "expanded": 8192})
            for key in keys:
                self.assertEqual(sorted(row[key]["order"] for row in rounds), sorted([1, 2, 3, 4]*10))
        rows, _, sizes, count = parse(files / "epyc64-shift.csv")
        self.assertEqual((len(rows), count), (40, 2048))
        self.assertEqual(sizes, {"packed": 12288, "expanded": 49152})
        with tempfile.TemporaryDirectory() as temp:
            incomplete = Path(temp) / "bad.csv"
            incomplete.write_text("\n".join(source.read_text().splitlines()[:-1]))
            with self.assertRaises(ValueError):
                parse(incomplete)


if __name__ == "__main__":
    unittest.main()
