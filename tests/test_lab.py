"""Run from the repository root with python tests/test_lab.py."""
import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from compress import ROOT, decode, encode, pack4, prune, teacher, unpack4
from mixed import roundtrip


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
        path = ROOT / "models/student.prc"
        net = decode(path.read_bytes())
        rows = torch.tensor([[float(x) for x in line.split()]
                             for line in path.with_suffix(".txt").read_text().splitlines()])
        logits, routes = net(rows[None, :, 0].long())
        torch.testing.assert_close(routes[0], rows[:, 1:3].long())
        torch.testing.assert_close(logits[0], rows[:, 3:], rtol=0, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
