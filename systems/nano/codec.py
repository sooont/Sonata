"""NemoChonk native MXFP4 readers and a CUDA encoder for GGUF IQ2_XXS."""

import ctypes as ct
from pathlib import Path

import numpy as np

P = ct.c_void_p
I = ct.c_int
L = ct.c_int64
LEVELS = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float32) / 2


def check(packed, scale):
    if (
        packed.dtype != np.uint8
        or scale.dtype != np.uint8
        or packed.ndim < 2
        or packed.shape[-1] % 16
        or packed.shape[:-1] != scale.shape[:-1]
        or packed.shape[-1] != 16 * scale.shape[-1]
        or not (packed.flags.c_contiguous and scale.flags.c_contiguous)
        or not packed.size
    ):
        raise ValueError("expected contiguous native MXFP4 bytes and one exponent per 32 weights")
    if scale.max() == 255:
        raise ValueError("invalid E8M0 NaN")


def unpack(packed, scale):
    check(packed, scale)
    shape = (*packed.shape[:-1], packed.shape[-1] * 2)
    out = np.empty(shape, dtype=np.float32)
    out[..., 0::2] = LEVELS[packed & 15]
    out[..., 1::2] = LEVELS[packed >> 4]
    groups = out.reshape(-1, 32)
    np.ldexp(groups, scale.reshape(-1, 1).astype(np.int32) - 127, out=groups)
    return out


def repack(packed, scale):
    """Convert a native packed array to GGUF block_mxfp4, preserving every bit."""
    check(packed, scale)
    x = packed.reshape(-1, 16)
    y = np.empty((len(x), 17), np.uint8)
    y[:, 0] = scale.ravel()
    y[:, 1::2] = (x[:, :8] & 15) | (x[:, 8:] << 4)
    y[:, 2::2] = (x[:, :8] >> 4) | (x[:, 8:] & 240)
    return y.reshape(*packed.shape[:-1], -1)


class Encoder:
    def __init__(self, library, device=0, capacity=3 * 1024 * 1024):
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.lib.pr_fit_init.argtypes = [I, I]
        self.lib.pr_fit_init.restype = P
        self.lib.pr_fit_run_v2.argtypes = [P, P, P, P, I, I, ct.c_float, I]
        self.lib.pr_fit_run_v2.restype = I
        self.lib.pr_fit_end.argtypes = [P]
        self.lib.pr_fit_end.restype = None
        if not 0 < capacity <= 2**28 or capacity % 256 or not 0 <= device < 1024:
            raise ValueError("invalid CUDA device or chunk size")
        self.capacity = capacity
        self.handle = self.lib.pr_fit_init(device, capacity)
        if not self.handle:
            raise RuntimeError("unable to allocate CUDA encoder")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.handle:
            self.lib.pr_fit_end(self.handle)
            self.handle = None

    def encode(self, packed, scale, rounds=2, blend=0.75, refinements=3):
        check(packed, scale)
        if (
            not self.handle
            or packed.shape[-1] % 128
            or not 0 <= rounds <= 16
            or not 0 <= blend <= 1
            or not 0 <= refinements <= 16
            or scale.max() > 140
        ):
            raise ValueError("IQ2_XXS requires rows divisible by 256 and a finite half gain")
        n = packed.size * 2
        output = np.empty((*packed.shape[:-1], packed.shape[-1] // 128 * 66), np.uint8)
        for i in range(0, n, self.capacity):
            rc = self.lib.pr_fit_run_v2(
                self.handle,
                packed.ctypes.data + i // 2,
                scale.ctypes.data + i // 32,
                output.ctypes.data + i // 256 * 66,
                min(n - i, self.capacity),
                rounds,
                blend,
                refinements,
            )
            if rc:
                raise RuntimeError(f"CUDA fitting failure {rc}")
        return output


class Reference:
    """Independent ggml decoder and baseline. The encoder never calls these functions."""

    def __init__(self, library):
        self.lib = ct.CDLL(str(Path(library).resolve()))
        for k in ("iq2_xxs", "mxfp4"):
            f = getattr(self.lib, "dequantize_row_" + k)
            f.argtypes = [P, P, L]
            f.restype = None
        self.lib.ggml_quantize_chunk.argtypes = [I, P, P, L, L, L, P]
        self.lib.ggml_quantize_chunk.restype = ct.c_size_t

    def decode(self, encoded, fmt="iq2_xxs"):
        values, size = {"iq2_xxs": (256, 66), "mxfp4": (32, 17)}[fmt]
        if (
            encoded.dtype != np.uint8
            or not encoded.flags.c_contiguous
            or encoded.ndim < 1
            or encoded.shape[-1] % size
        ):
            raise ValueError("invalid encoded data")
        x = np.empty((*encoded.shape[:-1], encoded.shape[-1] // size * values), np.float32)
        getattr(self.lib, "dequantize_row_" + fmt)(encoded.ctypes.data, x.ctypes.data, x.size)
        return x

    def fit(self, x, importance=None):
        if x.dtype != np.float32 or not x.flags.c_contiguous or x.ndim != 2 or x.shape[1] % 256:
            raise ValueError("expected a float matrix with a multiple of 256 columns")
        if importance is None:
            importance = np.ones(x.shape[1], np.float32)
        if (
            importance.shape != (x.shape[1],)
            or importance.dtype != np.float32
            or not importance.flags.c_contiguous
            or not np.isfinite(importance).all()
            or not (importance > 0).all()
        ):
            raise ValueError("invalid column weights")
        y = np.empty((x.shape[0], x.shape[1] // 256 * 66), np.uint8)
        n = self.lib.ggml_quantize_chunk(
            16, x.ctypes.data, y.ctypes.data, 0, *x.shape, importance.ctypes.data
        )
        if n != y.size:
            raise RuntimeError("baseline returned unexpected byte count")
        return y
