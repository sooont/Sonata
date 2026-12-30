"""Mistral Large 4 text graph. Store compressed latents, rotated keys and small index keys."""

import torch
from torch.nn import functional as F

from .text_ops import norm, rotate


def load_layer(weights, i, device):
    c = weights.config
    prefix = f"archive.layers.{i}.attention."

    def read(name, *shape):
        return weights.read(prefix + name, shape, device)

    r = c.rotary * c.use_rope[i]
    layer = {
        "kv": read("wkv_b.weight", c.heads * (c.head - r + c.value), c.kv_rank),
        "scale": read("ssmax_scaling.s", c.heads),
        "bias": read("ssmax_scaling.b", c.heads),
    }
    if c.sources[i] == i:
        layer.update(
            kv_a=read("wkv_a_with_mqa.weight", c.kv_rank + r, c.dim),
            kv_norm=read("kv_a_norm.weight", c.kv_rank),
        )
    if c.indexers[i] == "full":
        h, k = c.index_heads, c.index_dim
        layer.update(
            iq=read("indexer.wq_b.weight", h * k, c.dim),
            ik=read("indexer.wk.weight", k, c.dim),
            iq_norm=read("indexer.q_input_norm.weight", c.dim),
            iq_bias=read("indexer.q_input_norm.bias", c.dim),
            ik_norm=read("indexer.k_norm.weight", k),
            ik_bias=read("indexer.k_norm.bias", k),
            mixing=read("indexer.weights_proj.weight", h, c.dim),
            i_scale=read("indexer.ssmax_scaling.s", h),
            i_bias=read("indexer.ssmax_scaling.b", h),
        )
    return layer


def index_key(c, w, x, r, table):
    k = F.layer_norm(F.linear(x, w["ik"]), (c.index_dim,), w["ik_norm"], w["ik_bias"], 1e-6)
    if r:
        k = torch.cat((rotate(k[:, :r], table, True), k[:, r:]), -1)
    return k


def rank(c, w, x, r, table, key, logpos):
    """Merge block-local top-k lists. No square attention mask is retained in the cache."""
    q = F.layer_norm(x.to(w["iq_norm"].dtype), (c.dim,), w["iq_norm"], w["iq_bias"], 1e-6).to(
        w["iq"].dtype
    )
    q = F.linear(q, w["iq"]).view(-1, c.index_heads, c.index_dim).transpose(0, 1)
    if "i_scale" in w:
        q = q * (logpos * w["i_scale"][:, None] + w["i_bias"][:, None])[:, :, None]
    if r:
        q = torch.cat((rotate(q[:, :, :r], table, True), q[:, :, r:]), -1)
    q = q.float()
    mixing = F.linear(x.to(w["mixing"].dtype), w["mixing"]).float() * c.index_heads**-0.5
    lengths = torch.arange(len(key) - len(x) + 1, len(key) + 1, device=x.device)
    values = mixing.new_empty(len(x), 0)
    ids = torch.empty(len(x), 0, device=x.device, dtype=torch.long)
    for start in range(0, len(key), 4096):
        part = key[start : start + 4096].float()
        scores = torch.matmul(q, part.T).mul_(c.index_dim**-0.5).relu_()
        scores = torch.bmm(mixing[:, None, :], scores.transpose(0, 1)).squeeze(1)
        clock = torch.arange(start, start + len(part), device=x.device)
        scores.masked_fill_(clock[None, :] >= lengths[:, None], -torch.inf)
        candidates = torch.cat((values, scores), 1)
        indices = torch.cat((ids, clock.expand(len(x), -1)), 1)
        # ReLU can make many scores exactly equal. topk may then choose
        # different keys when masked future columns or new blocks are appended.
        # Prior candidates precede every new key, so a stable order keeps
        # the earliest positions at a tied boundary, independent of chunking.
        keep = candidates.argsort(dim=1, descending=True, stable=True)[:, : c.index_k]
        values = candidates.gather(1, keep)
        ids = indices.gather(1, keep)
    return ids.masked_fill_(values.isneginf(), -1)


def attend(c, q, bank, selected, rotary, project):
    """Move the key projection to Q, and the value projection after the softmax-weighted sum."""
    plain = c.head - rotary
    wk, wv = project.view(c.heads, plain + c.value, c.kv_rank).split((plain, c.value), 1)
    query = torch.bmm(q[:, :, :plain], wk)
    if rotary:
        query = torch.cat((query, q[:, :, plain:]), 2)
    factor = c.attention_scale if c.attention_scale is not None else c.head**-0.5
    if selected is None:
        keys = bank.to(q.device)
        scores = torch.matmul(query, keys.T).float().mul_(factor)
        if q.shape[1] > 1:
            t = torch.arange(keys.shape[0], device=q.device)
            scores.masked_fill_(t[None, :] > t[-q.shape[1] :, None], -torch.inf)
        y = torch.matmul(scores.softmax(-1).to(q.dtype), keys[:, : c.kv_rank])
    else:
        # Bound temporary gathered rows. Invalid positions receive zero softmax mass.
        outputs = []
        for start in range(0, len(selected), 8):
            ids = selected[start : start + 8]
            rows = ids.clamp_min(0).flatten().to(bank.device)
            keys = bank.index_select(0, rows).to(q.device).reshape(*ids.shape, -1)
            qs = query[:, start : start + len(ids)].transpose(0, 1)
            scores = torch.bmm(qs, keys.transpose(1, 2)).float().mul_(factor)
            scores.masked_fill_(ids[:, None, :] < 0, -torch.inf)
            outputs.append(torch.bmm(scores.softmax(-1).to(q.dtype), keys[:, :, : c.kv_rank]))
        y = torch.cat(outputs).transpose(0, 1)
    return torch.bmm(y, wv.transpose(1, 2)).transpose(0, 1).reshape(q.shape[1], -1)


def indexed_attention(c, w, x, i, cache, table):
    r = c.rotary * c.use_rope[i]
    end = cache.length + len(x)
    logpos = (
        torch.arange(cache.length + 1, end + 1, device=x.device, dtype=torch.float32)
        .log()
        .to(x.dtype)
    )
    q = F.linear(x, w["q"]).view(-1, c.heads, c.head).transpose(0, 1)
    if r:
        q = torch.cat((q[:, :, :-r], rotate(q[:, :, -r:], table, True)), 2)
    q = q * (logpos * w["scale"][:, None] + w["bias"][:, None])[:, :, None]
    slot = x.new_empty(len(x), 0)
    if c.sources[i] == i:
        z = F.linear(x, w["kv_a"])
        slot = norm(z[:, : c.kv_rank], w["kv_norm"], c.eps)
        if r:
            slot = torch.cat((slot, rotate(z[:, c.kv_rank :], table, True)), 1)
    ik = index_key(c, w, x, r, table) if "ik" in w else x.new_empty(len(x), 0)
    _, index = cache.append(i, slot[None], ik[None])
    bank = cache.slots[c.sources[i]][0][0, :end]
    selected = None
    if end > c.index_k:
        if "iq" in w:
            cache.selection = rank(c, w, x, r, table, index[0], logpos)
        selected = cache.selection.to(x.device)
    return F.linear(attend(c, q, bank, selected, r, w["kv"]), w["out"])
