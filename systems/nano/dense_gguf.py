"""Lossless layout conversion between native W4 rows and ggml Q4_0 rows."""

import sys

import numpy as np
from source import require


def ggml_rows(codes, scale):
    require(
        sys.byteorder == "little" and scale.dtype == np.float16 and codes.dtype == np.uint8,
        "expected FP16 and U8 on a little-endian machine",
    )
    require(
        scale.ndim == 2 and codes.shape == (scale.shape[0], scale.shape[1] * 16),
        "invalid group shape",
    )
    # Native octets pair positions i and i+4. Q4_0 pairs i and i+16.
    x = np.ascontiguousarray(codes).reshape(-1, 4, 4)
    blocks = np.empty((len(x), 18), dtype=np.uint8)
    blocks[:, :2] = np.ascontiguousarray(scale).reshape(-1, 1).view(np.uint8)
    pairs = blocks[:, 2:].reshape(-1, 2, 2, 4)
    pairs[:, :, 0, :] = (x[:, :2, :] & 15) | (x[:, 2:, :] << 4)
    pairs[:, :, 1, :] = (x[:, :2, :] >> 4) | (x[:, 2:, :] & 240)
    return blocks.reshape(scale.shape[0], -1)


def native_rows(packed):
    require(
        packed.ndim == 2 and packed.dtype == np.uint8 and packed.shape[1] % 18 == 0, "bad Q4_0 row"
    )
    blocks = np.ascontiguousarray(packed).reshape(-1, 18)
    scale = np.ascontiguousarray(blocks[:, :2]).view(np.float16).reshape(len(packed), -1)
    pairs = blocks[:, 2:].reshape(-1, 2, 2, 4)
    x = np.empty((len(blocks), 4, 4), dtype=np.uint8)
    x[:, :2, :] = (pairs[:, :, 0, :] & 15) | (pairs[:, :, 1, :] << 4)
    x[:, 2:, :] = (pairs[:, :, 0, :] >> 4) | (pairs[:, :, 1, :] & 240)
    return x.reshape(len(packed), -1), scale


def convert(weight, device, gguf):
    from native import Linear

    n, k = weight.shape
    require(k % 32 == 0, "unexpected projection width")
    rows = np.empty((n, k // 32 * 18), dtype=np.uint8)
    stride = 1024
    for i in range(0, n, stride):
        w = Linear(device, weight[i : i + stride], bits=4)
        codes, scales = w.weights.cpu().numpy(), w.scale.cpu().numpy()
        packed = ggml_rows(codes, scales)
        q, d = native_rows(packed)
        require(
            np.array_equal(q, codes) and np.array_equal(d.view(np.uint16), scales.view(np.uint16)),
            "W4 round trip failed",
        )
        # Check the reference decoder against all values, including signs and
        # row order. No quantizer is run on the converted data.
        x = codes.reshape(-1, 4)
        signed = np.concatenate((x & 15, x >> 4), axis=1).reshape(-1, 32).astype(np.float32) - 8
        ref = (signed * scales.reshape(-1, 1)).reshape(len(codes), -1)
        got = gguf.quants.dequantize(packed, gguf.GGMLQuantizationType.Q4_0)
        require(np.array_equal(ref, got), "reference Q4_0 decoder disagrees")
        rows[i : i + len(codes)] = packed
    return rows
