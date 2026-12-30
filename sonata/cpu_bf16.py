"""Mapped BF16 expert projections with FP32 accumulation."""

import ctypes
from functools import cache

import torch

from .cpu_native import build


@cache
def library():
    lib = build("bf16")
    ptr = ctypes.c_void_p
    lib.sonata_bf16.argtypes = [ptr, ptr, ptr] + [ctypes.c_int] * 4
    lib.sonata_bf16.restype = ctypes.c_int
    lib.sonata_bf16_width.argtypes = []
    lib.sonata_bf16_width.restype = ctypes.c_int
    return lib


class CPUBF16:
    def __init__(self, w):
        if (
            w.device.type != "cpu"
            or w.dtype != torch.bfloat16
            or w.ndim != 2
            or not w.is_contiguous()
            or not all(0 < d < 2**31 for d in w.shape)
        ):
            raise ValueError("bf16-fma requires contiguous BF16 CPU matrices")
        self.n, self.k = w.shape
        self.weight = w
        lib = library()
        if self.k % lib.sonata_bf16_width():
            raise ValueError("bf16-fma requires vector-aligned rows")
        self.op = lib.sonata_bf16

    def materialize(self, device, dtype):
        return self.weight.to(device, dtype, non_blocking=True)

    def __call__(self, x):
        if (
            x.device.type != "cpu"
            or x.dtype != torch.float32
            or x.ndim != 2
            or x.size(1) != self.k
            or not 0 < x.size(0) < 2**31
        ):
            raise ValueError("expected CPU FP32 expert inputs [rows, k]")
        x = x.contiguous()
        y = x.new_empty(len(x), self.n)
        status = self.op(
            x.data_ptr(),
            self.weight.data_ptr(),
            y.data_ptr(),
            len(x),
            self.n,
            self.k,
            torch.get_num_threads(),
        )
        if status:
            raise ValueError("invalid BF16 projection dimensions")
        return y
