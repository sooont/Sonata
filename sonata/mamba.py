"""Mamba 2 text recurrence. Each slot owns convolution history and a fixed-size FP32 state."""

import torch
from torch.nn import functional as F

from .text_ops import norm


def layer(c, i, read, device):
    base = f"backbone.layers.{i}."

    def get(name, *shape):
        return read(base + name, shape, device)

    d, h, n = c.dim, c.heads, c.conv_dim
    return {
        "norm": get("norm.weight", d),
        "in": get("mixer.in_proj.weight", c.width + n + h, d),
        "kernel": get("mixer.conv1d.weight", n, 1, c.kernel),
        "bias": get("mixer.conv1d.bias", n) if c.conv_bias else None,
        "dt": get("mixer.dt_bias", h),
        "decay": -get("mixer.A_log", h).float().exp(),
        "skip": get("mixer.D", h),
        "scale": get("mixer.norm.weight", c.width),
        "out": get("mixer.out_proj.weight", d, c.width),
    }


def update(c, i, w, x, cache):
    residual = x.float() if c.fp32_residual else x
    x = norm(x.to(w["norm"].dtype), w["norm"], c.eps)
    packed = F.linear(x, w["in"])
    gate, features, rate = packed.split((c.width, c.conv_dim, c.heads), -1)
    if cache.slots[i] is None:
        history = x.new_zeros(c.conv_dim, c.kernel - 1)
        state = x.new_zeros(c.heads, c.head, c.state, dtype=torch.float32)
    else:
        history, state = cache.slots[i]
    span = torch.cat((history, features.T), -1)
    conv = F.conv1d(span[None], w["kernel"], w["bias"], groups=c.conv_dim)
    hidden, b, c_out = (
        F.silu(conv[0].T).float().split((c.width, c.groups * c.state, c.groups * c.state), -1)
    )
    hidden = hidden.view(-1, c.heads, c.head)
    step = F.softplus(rate.float() + w["dt"].float()).clamp(*c.step_limit)

    # Grouped input and output vectors are shared by consecutive heads.
    def share(z):
        return z.view(-1, c.groups, c.state).repeat_interleave(c.heads // c.groups, dim=1)

    write, read = share(b), share(c_out)
    decay = (step * w["decay"]).exp()
    output = []
    for t in range(x.shape[0]):
        state = (
            state * decay[t, :, None, None]
            + (hidden[t] * step[t, :, None])[:, :, None] * write[t, :, None, :]
        )
        value = torch.bmm(state, read[t, :, :, None]).squeeze(-1)
        output.append(value + w["skip"][:, None] * hidden[t])
    cache.slots[i] = (span[:, x.shape[0] :].clone(), state)
    y = torch.stack(output).view(-1, c.width) * F.silu(gate.float())
    y = norm(y, w["scale"].float(), c.eps).to(x.dtype)
    return residual + F.linear(y, w["out"])
