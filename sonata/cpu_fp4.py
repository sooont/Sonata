"""Optional local CPU FP4 projections. Read checkpoint bytes in-place. No weight JIT or code downloads."""

import ctypes
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import torch


@cache
def library():
    """Build only the source distributed in this package, in a private temporary directory."""
    compiler = shutil.which("g++")
    if not sys.platform.startswith("linux") or not compiler:
        raise ValueError("--cpu-experts packed needs Linux and g++ with OpenMP")
    source = Path(__file__).with_name("cpu_fp4.cpp")
    with tempfile.TemporaryDirectory(prefix="sonata-fp4-") as tmp:
        so = Path(tmp) / "cpu_fp4.so"
        try:
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    "-march=native",
                    "-fopenmp",
                    str(source),
                    "-o",
                    str(so),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            lib = ctypes.CDLL(str(so))
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"failed to compile CPU FP4 projection: {exc.stderr[-700:]}"
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                "CPU FP4 needs an executable temporary directory and OpenMP"
            ) from exc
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
        self.codes = packed
        self.scales = scales
        self.op = library().sonata_fp4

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
