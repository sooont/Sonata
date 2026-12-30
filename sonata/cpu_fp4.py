"""Optional local CPU FP4 projections. Read checkpoint bytes in-place. No weight JIT or code downloads."""

import ctypes
from functools import cache

import torch

from .cpu_native import build


@cache
def library():
    lib = build("fp4")
    ptr = ctypes.c_void_p
    lib.sonata_fp4.argtypes = [ptr, ptr, ptr, ctypes.c_float, ptr] + [ctypes.c_int] * 5
    lib.sonata_fp4.restype = ctypes.c_int
    lib.sonata_vector_width.argtypes = []
    lib.sonata_vector_width.restype = ctypes.c_int
    return lib


class CPUFP4:
    """A CPU matrix view kept alive for as long as its read-only tensors remain in service."""

    def __init__(self, packed, scales, global_scale=None):
        if packed.ndim != 2 or packed.dtype != torch.uint8:
            raise ValueError("expected packed uint8 matrix")
        self.n, self.k = packed.size(0), packed.size(1) * 2
        if global_scale is None:
            self.group = 32
            self.factor = 1.0
            if self.k % 32 or scales.dtype != torch.uint8 or scales.shape != (self.n, self.k // 32):
                raise ValueError("invalid MXFP4 scale layout")
        else:
            from .nvfp4 import validate

            validate(packed, scales, global_scale, (self.n, self.k))
            self.group = 16
            self.factor = float(global_scale.item())
        if any(t.device.type != "cpu" or not t.is_contiguous() for t in (packed, scales)):
            raise ValueError("CPU FP4 requires contiguous host weights and scales")
        self.global_scale = global_scale
        self.codes = packed
        self.scales = scales
        self.op = library().sonata_fp4

    def materialize(self, device, dtype):
        if self.global_scale is None:
            from .hybrid_weights import MX

            return MX(self.codes, self.scales).materialize(device, dtype)
        from .text_weights import Source

        return Source(self.codes, self.scales, self.global_scale).materialize(device, dtype)

    def __call__(self, x):
        if (
            x.device.type != "cpu"
            or x.dtype != torch.float32
            or x.ndim != 2
            or x.shape[-1] != self.k
            or not all(0 < d < 2**31 for d in (x.size(0), self.n, self.k))
        ):
            raise ValueError("invalid CPU FP4 input, expected [rows, k] CPU float32")
        x = x.contiguous()
        y = x.new_empty(len(x), self.n)
        status = self.op(
            x.data_ptr(),
            self.codes.data_ptr(),
            self.scales.data_ptr(),
            self.factor,
            y.data_ptr(),
            len(x),
            self.n,
            self.k,
            torch.get_num_threads(),
            self.group,
        )
        if status:
            raise ValueError("invalid CPU FP4 scale or dimensions")
        return y
