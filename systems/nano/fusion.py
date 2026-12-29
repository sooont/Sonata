"""Checked bindings for one-token kernel fusion. Prefill keeps the general path."""

import ctypes as ct

import torch

P = ct.c_void_p
I = ct.c_int


class Fusion:
    def __init__(self, device, lib):
        self.dev = device
        self.ops = {}
        for k, n in {
            "read3": 4,
            "update3": 6,
            "conv4": 6,
            "gate_norm": 4,
            "norm768": 3,
            "square_ffn": 2,
            "small": 6,
            "select10": 4,
        }.items():
            fn = getattr(lib, "pr_" + k)
            fn.argtypes = [P] * n + [I, P]
            fn.restype = I
            self.ops[k] = fn

    def call(self, op, n, *args):
        if torch.cuda.current_device() != self.dev.index:
            raise ValueError("current CUDA device differs from fusion stream")
        pointers = []
        for value, size in args:
            if value is None and size is None:
                pointers.append(None)
                continue
            expected = torch.int32 if op == "select10" and len(pointers) == 2 else torch.float32
            if (
                value is None
                or value.numel() != size
                or value.dtype != expected
                or value.device != self.dev
                or not value.is_contiguous()
            ):
                raise ValueError("invalid " + op + " buffer")
            pointers.append(value.data_ptr())
        rc = self.ops[op](*pointers, n, torch.cuda.current_stream(self.dev).cuda_stream)
        if rc:
            raise RuntimeError(f"{op} failed ({rc})")

    def read(self, x, r, w):
        b = len(x)
        out = x.new_empty((b, 1, 3072))
        self.call("read3", b, (x, b * 9216), (r, 3), (w, 3072), (out, b * 3072))
        return out

    def update(self, x, y, connection, side=None):
        b = len(x)
        out = torch.empty_like(x)
        self.call(
            "update3",
            b,
            (x, b * 9216),
            (y, b * 3072),
            (side, b * 3072 if side is not None else None),
            (connection.keep, 3),
            (connection.write, 3),
            (out, b * 9216),
        )
        return out

    def conv(self, hist, values, filt):
        b = len(hist)
        q = values.new_empty((b, 1, 24, 128))
        k = values.new_empty((b, 1, 24, 3, 128))
        v = values.new_empty((b, 1, 24, 3, 64))
        self.call(
            "conv4",
            b,
            (hist, b * 3 * 16896),
            (values, b * 16896),
            (filt, 4 * 16896),
            (q, b * 3072),
            (k, b * 9216),
            (v, b * 4608),
        )
        return q, k, v

    def normalize_gate(self, value, gate, w):
        b = len(gate)
        out = torch.empty_like(gate)
        size = b * 1536
        self.call("gate_norm", b, (value, size), (gate, size), (w, 1536), (out, size))
        return out

    def norm(self, x, w):
        b = len(x)
        out = torch.empty_like(x)
        self.call("norm768", b, (x, b * 768), (w, 768), (out, b * 768))
        return out

    def square(self, x):
        n = x.numel()
        out = torch.empty_like(x)
        self.call("square_ffn", n, (x, n), (out, n))
        return out

    def controls(self, x, w, bias, rate):
        b = len(x)
        beta = x.new_empty((b, 1, 24, 3))
        decay = x.new_empty((b, 1, 24))
        self.call(
            "small",
            b,
            (x, b * 3072),
            (w, 96 * 3072),
            (bias, 24),
            (rate, 24),
            (beta, b * 72),
            (decay, b * 24),
        )
        return beta, decay

    def route(self, x, w, bias, scratch=None):
        b = len(x)
        if scratch is None:
            prob = x.new_empty((b, 512))
            ids = x.new_empty((b, 10), dtype=torch.int32)
            coef = x.new_empty((b, 10))
        else:
            prob, ids, coef = (v[:b] for v in scratch)
        self.call(
            "small",
            b,
            (x, b * 3072),
            (w, 512 * 3072),
            (None, None),
            (None, None),
            (prob, b * 512),
            (None, None),
        )
        self.call("select10", b, (prob, b * 512), (bias, 512), (ids, b * 10), (coef, b * 10))
        return ids, coef
