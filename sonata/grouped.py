"""Decode attention without materializing repeated key or value heads."""

import torch


def grouped_attention(q, k, v, valid):
    """q [batch, heads, 1, key_dim], k/v [batch, kv_heads, context, dim]."""
    b, h, _, d = q.shape
    groups = k.shape[1]
    size = k.shape[2]
    # Each (slot, KV head) is one small GEMM. Its query heads share the same K/V tile.
    flat = q.reshape(b * groups, h // groups, d)
    scores = torch.bmm(flat, k.flatten(0, 1).transpose(1, 2))
    scores = scores.reshape(b, h, 1, size).float().mul_(d**-0.5)
    scores.masked_fill_(~valid, -torch.inf)
    weights = (
        scores.softmax(-1).nan_to_num_(nan=0.0).to(q.dtype).reshape(b * groups, h // groups, size)
    )
    return torch.bmm(weights, v.flatten(0, 1)).reshape(b, h, 1, v.shape[-1])
