"""Mistral 5 text blocks. Per-sequence convolution and FP32 delta state stay on stage."""

import torch
from torch.nn import functional as F

from .experts import dispatch, host_inputs
from .indexed import rank
from .text_ops import norm
from .w4 import linear


def unit(x):
    x = x.float()
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def scan(q, k, v, beta, decay, state):
    """Decay once, perform all Householder steps, then read with the query."""
    out = []
    for t in range(len(q)):
        state.mul_(decay[t, :, None, None])
        for j in range(k.shape[2]):
            key = k[t, :, j, :, None]
            old = torch.bmm(state, key).squeeze(-1)
            change = (v[t, :, j] - old) * beta[t, :, j, None]
            state.add_(change[:, :, None] * key.transpose(1, 2))
        out.append(torch.bmm(state, q[t, :, :, None]).squeeze(-1))
    return torch.stack(out) * (q.shape[-1] ** -0.5)


def delta(c, i, w, x, cache):
    t, h, k, v, j = len(x), c.g_heads, c.g_dim, c.g_value, c.updates
    qkv = F.linear(x, w["qkv"]).T
    if cache.slots[i] is None:
        history = qkv.new_zeros(len(qkv), c.kernel - 1)
        state = x.new_zeros(h, v, k, dtype=torch.float32)
    else:
        history, state = cache.slots[i]
    span = torch.cat((history, qkv), dim=1)
    cache.slots[i] = span[:, t:].clone(), state
    y = F.conv1d(span[None], w["conv"][:, None], groups=len(qkv))[0].T
    query, key, value = F.silu(y).split((h * k, h * j * k, h * j * v), dim=-1)
    beta = F.linear(x.float(), w["beta"]).view(t, h, j).sigmoid()
    log_decay = F.softplus(F.linear(x.float(), w["decay"]) + w["dt"]) * w["rate"]
    if c.decay_floor is not None:
        log_decay.clamp_min_(c.decay_floor)
    z = scan(
        unit(query.reshape(t, h, k)),
        unit(key.reshape(t, h, j, k)),
        value.float().reshape(t, h, j, v),
        beta,
        log_decay.exp(),
        state,
    )
    z *= F.silu(F.linear(x, w["gate"]).float()).view(t, h, v)
    z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + c.eps)
    return F.linear((z.flatten(1) * w["norm"]).to(x.dtype), w["out"])


def sparse(c, i, w, x, cache):
    q, pair = F.linear(x, w["qkv"]).split([c.heads * c.head, 2 * c.head], -1)
    q = q.view(-1, c.heads, c.head)
    idx = F.layer_norm(
        F.linear(x, w["ik"]).float(), (c.index_dim,), w["ik_norm"], w["ik_bias"], 1e-6
    )
    bank, keys = cache.append(i, pair[None], idx.to(x.dtype)[None])
    bank = bank[0]
    if len(bank) <= c.index_k:
        # Non-square attention needs the lower-right causal alignment.
        key, value = bank.chunk(2, -1)
        logits = torch.matmul(q.transpose(0, 1), key.T).float() * c.head**-0.5
        if len(x) > 1:
            clock = torch.arange(len(key), device=x.device)
            logits.masked_fill_(clock[None, :] > clock[-len(x) :, None], -torch.inf)
        out = torch.matmul(logits.softmax(-1).to(x.dtype), value).transpose(0, 1)
    else:
        ids = rank(c, w, x, 0, None, keys[0], None)
        parts = []
        for j in range(0, len(ids), 8):
            rows = ids[j : j + 8]
            key, value = (
                bank.index_select(0, rows.clamp_min(0).flatten()).view(*rows.shape, -1).chunk(2, -1)
            )
            logits = torch.bmm(q[j : j + len(rows)], key.transpose(1, 2)).float() * c.head**-0.5
            logits.masked_fill_(rows[:, None, :] < 0, -torch.inf)
            parts.append(torch.bmm(logits.softmax(-1).to(x.dtype), value))
        out = torch.cat(parts)
    return F.linear(out.reshape(len(q), -1), w["out"])


def ff(c, x, up, down):
    y = linear(x, up)
    z = (c.clamp * torch.tanh(y.float() / c.clamp)).to(y.dtype)
    return linear(z.relu().square(), down)


def route(c, logits, bias):
    scores = logits.sigmoid()
    keys = logits if c.bias_space == "logit" else scores
    picks = (keys + bias).topk(c.top, dim=-1).indices
    weights = scores.gather(1, picks)
    return picks, weights / weights.sum(-1, keepdim=True).clamp_min(1e-30) * c.multiplier


def prepare_experts(c, w, x):
    logits = F.linear(x.float(), w["router"])
    picks, weights = route(c, logits, w["bias"])
    latent = F.linear(x, w["compress"])
    if "host_dtype" in w:
        return latent, host_inputs(latent, picks, weights, w["host_dtype"], fp32=True)
    return latent, (latent, picks, weights, None)


def finish_experts(c, w, prepared):
    x, (latent, picks, weights, ready) = prepared
    if ready is not None:
        ready.synchronize()

    def project(value, matrices):
        return ff(c, value, *matrices)

    result = dispatch(w, latent, picks, weights, project, fp32=True, device_x=x)
    y = norm(result.to(x.device), w["routed_norm"], c.eps)
    return F.linear(y.to(x.dtype), w["expand"])


def block(c, i, w, x, cache):
    dtype = w["qkv"].dtype

    def read(streams, coeff, scale):
        return norm((streams.float() * coeff[:, None]).sum(1), scale, c.eps).to(dtype)

    def update(streams, y, conn):
        return streams.float() * conn[2][:, None] + y.float()[:, None] * conn[1][:, None]

    # This shortcut reads the input streams. Route early so host transfers
    # can complete before the CPU joins the independently enqueued GPU work.
    prepared = None
    if x.is_cuda and "host_dtype" in w:
        prepared = prepare_experts(c, w, read(x, w["shortcut"], w["pre"]))
    conn = w["attn"]
    mixer = delta if w["tag"][0] == "M" else sparse
    hidden = read(x, conn[0], conn[3])
    main = update(x, mixer(c, i, w, hidden, cache), conn)
    if "ffn" not in w:
        return main
    conn = w["ffn"]
    y = ff(c, read(main, conn[0], conn[3]), w["up"], w["down"])
    if "experts" in w:
        # The shortcut branches off the pre-attention streams, not the new residual.
        if prepared is None:
            prepared = prepare_experts(c, w, read(x, w["shortcut"], w["pre"]))
        y = y + finish_experts(c, w, prepared)
    return update(main, y, conn)
