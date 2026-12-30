"""Weight-only expansion of compressed-tensors NVFP4 in Mistral consolidated archives."""

import torch


def validate(packed, local, global_scale, shape):
    if len(shape) != 2 or shape[1] % 16:
        raise ValueError("NVFP4 requires a matrix with K divisible by 16")
    out, inner = shape
    if (
        packed.shape != (out, inner // 2)
        or packed.dtype != torch.uint8
        or local.shape != (out, inner // 16)
        or local.dtype != torch.float8_e4m3fn
        or global_scale.shape != (1,)
        or global_scale.dtype != torch.float32
    ):
        raise ValueError("invalid NVFP4 data, scale or global scale layout")


def expand(packed, local, global_scale, shape, dtype):
    """Decode pairs of E2M1 values. Group scales encode 16 weights each."""
    validate(packed, local, global_scale, shape)
    out, inner = shape
    result = torch.empty(shape, device=packed.device, dtype=dtype)
    if packed.is_meta:
        return result
    if not torch.isfinite(global_scale).all() or global_scale.item() <= 0:
        raise ValueError("invalid NVFP4 global scale")
    mags = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    decode = torch.tensor(mags + [-v for v in mags], device=packed.device, dtype=torch.float32)
    scales = local.float()
    if not torch.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("invalid NVFP4 local scale")
    scales.div_(global_scale)
    # The even column is in the low nibble. Limit the temporary index size on large experts.
    for begin in range(0, out, 256):
        rows = slice(begin, begin + 256)
        q = packed[rows]
        indices = torch.stack([q & 15, q >> 4], dim=-1).long()
        values = decode[indices].reshape(len(q), inner // 16, 16)
        result[rows].copy_((values * scales[rows, :, None]).flatten(1))
    return result
