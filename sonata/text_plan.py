"""Contiguous layer placement with per-stage KV and edge weights included in the budget."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    device: str
    begin: int
    end: int
    bytes: int


def routed(c, i):
    if c.hybrid:
        from .hybrid_config import routed as is_routed

        return is_routed(c, i)
    return c.experts and i >= c.dense


def expert_params(c):
    return (2 * c.latent if c.hybrid else 3 * c.dim) * c.expert_width


def layer_sizes(c, itemsize, tokens, w4=0, *, sequences=1):
    if c.hybrid:
        from .hybrid_config import layer_size

        if w4:
            raise ValueError("Mistral 5 uses MXFP4 expert weights")
        return [layer_size(c, i, itemsize, tokens, sequences) for i in range(c.layers)]

    d, h = c.dim, c.heads
    if c.recurrent:
        if w4:
            raise ValueError("Mamba 2 needs floating-point weights")
        params = (
            (2 * c.width + c.conv_dim + h) * d
            + d
            + c.width
            + 3 * h
            + c.conv_dim * (c.kernel + int(c.conv_bias))
        )
        state = 4 * c.width * c.state + itemsize * c.conv_dim * (c.kernel - 1)
        return [params * itemsize + state * tokens] * c.layers
    if c.indexed and w4:
        raise ValueError("Large 4 uses its published tensor formats")
    attention = d * h * (c.head + c.value)
    if c.kv_rank:
        attention += d * (c.kv_rank + c.rotary) + c.kv_rank * (1 + h * (c.plain + c.value))
        if c.q_rank:
            attention += c.q_rank * (d + 1 + h * c.head) - d * h * c.head
    else:
        attention += d * c.kv * (c.head + c.value)
    if c.latent_kv and w4:
        raise ValueError("latent KV requires the unpacked KV projection")
    kv = ((c.kv_rank + c.rotary) if c.latent_kv else c.kv * (c.head + c.value)) * tokens
    dense = 3 * d * c.width
    moe = d * c.experts + 3 * d * (c.experts + c.shared) * c.expert_width
    sizes = []
    for i in range(c.layers):
        sparse = c.experts and i >= c.dense
        router = d * c.experts if sparse else 0
        extra_norm = c.kv_rank + c.q_rank
        if c.indexed:
            from .indexed_config import cache_width, layer_parameters

            attention = layer_parameters(c, i)
            extra_norm = 0
            kv = cache_width(c, i) * tokens
        matrix = attention - extra_norm + (moe if sparse else dense) - router
        size = matrix // 2 + (matrix // w4) * 4 if w4 else matrix * itemsize
        sizes.append(size + itemsize * (2 * d + extra_norm + router + kv))
    return sizes


def expert_slots(c, itemsize, expert_cache_mib, w4=0):
    if expert_cache_mib is None:
        return 0
    if not c.experts or type(expert_cache_mib) is not int or expert_cache_mib < 1 or w4:
        raise ValueError("expert caching needs a routed checkpoint without W4 repacking")
    single = expert_params(c) * itemsize
    capacity = (expert_cache_mib << 20) // single
    if capacity < 2:
        raise ValueError(
            f"allow at least {(2 * single + (1 << 20) - 1) >> 20} MiB for two complete experts"
        )
    return capacity


def cpu_weight_bytes(c, cpu_experts, expert_cache_mib=None, w4=0):
    if cpu_experts is None:
        return 0
    if (
        not c.experts
        or expert_cache_mib is not None
        or w4
        or cpu_experts not in ("float32", "bfloat16", "packed")
    ):
        raise ValueError("CPU expert execution needs a routed model, without W4 or an expert cache")
    if cpu_experts == "packed":
        count = c.experts * sum(routed(c, i) for i in range(c.layers))
        params = expert_params(c)
        if c.hybrid:
            return (params // 2 + params // 32) * count
        if c.nvfp4:
            return (params // 2 + params // 16 + 3 * 4) * count
        raise ValueError("packed CPU experts require an MXFP4 or NVFP4 checkpoint")
    unit = 4 if cpu_experts == "float32" else 2
    return unit * expert_params(c) * c.experts * sum(routed(c, i) for i in range(c.layers))


def plan(
    c,
    budgets,
    itemsize,
    tokens,
    counts=None,
    w4=0,
    expert_cache_mib=None,
    cpu_experts=None,
    *,
    sequences=1,
):
    """Prefer earlier lanes. Reserve one embedding on each edge for split tied models."""
    if (
        not budgets
        or itemsize not in (2, 4)
        or tokens < 1
        or type(sequences) is not int
        or sequences < 1
    ):
        raise ValueError("invalid placement inputs")
    if len({k for k, _ in budgets}) != len(budgets):
        raise ValueError("give each device once")
    if counts is not None and (
        len(counts) != len(budgets)
        or sum(counts) != c.layers
        or any(type(q) is not int or q < 1 for q in counts)
    ):
        raise ValueError(f"set one positive count per device totaling {c.layers}")
    edge = itemsize * c.vocab * c.dim
    layers = layer_sizes(c, itemsize, tokens, w4, sequences=sequences)
    capacity = expert_slots(c, itemsize, expert_cache_mib, w4)
    host = cpu_weight_bytes(c, cpu_experts, expert_cache_mib, w4)
    if capacity or host:
        unit = expert_params(c) * itemsize
        for j in range(c.dense, c.layers):
            if routed(c, j):
                layers[j] -= unit * c.experts
    result = []
    start = 0
    for i, (device, limit) in enumerate(budgets):
        total = edge if start == 0 else 0
        stop = c.layers if counts is None else start + counts[i]
        end = start
        before = 0
        for j in range(start, stop):
            needed = total + layers[j]
            if capacity and routed(c, j):
                needed += unit * (min(capacity, before + c.experts) - min(capacity, before))
                before += c.experts
            if j == c.layers - 1:
                needed += itemsize * c.dim + (4 * c.streams if c.hybrid else 0)
                if start != 0 or not c.tied:
                    needed += edge
            if needed > limit:
                break
            total = needed
            end = j + 1
        if counts is not None and end != stop:
            raise ValueError(f"insufficient estimated space on {device} for {counts[i]} layers")
        if end > start:
            result.append(Segment(device, start, end, total))
            start = end
        if start == c.layers:
            return result
    raise ValueError(f"only {start}/{c.layers} layers fit the estimated memory budget")


def reserve_host(c, host, cpu_experts):
    if cpu_experts == "packed":
        # Expert tensors remain file-backed. Only the pages of active
        # experts must fit, with headroom for a second set during rotation.
        host = min(host, 2 * c.top * expert_params(c))
    return host


def usable(free):
    return max(0, min(free * 9 // 10, free - (768 << 20)))


def choose(
    c, devices, dtype, counts, tokens, w4=0, expert_cache_mib=None, cpu_experts=None, *, sequences=1
):
    """Default to CUDA, spill layers into RAM when necessary and leave workspace headroom."""
    import torch

    from .hardware import _host_budget

    visible = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    selected = visible + ["cpu"] if devices == "auto" else devices.split(",")
    if not selected or any(d not in visible + ["cpu"] for d in selected):
        raise ValueError(f"invalid placement. Available devices: {', '.join(visible + ['cpu'])}")
    if dtype == "auto":
        if any(d != "cpu" for d in selected):
            dtype = (
                "bfloat16"
                if all(torch.cuda.get_device_capability(d)[0] >= 8 for d in selected if d != "cpu")
                else "float16"
            )
        else:
            dtype = "float32"
    if w4:
        if devices == "auto":
            selected = visible
        if not selected or dtype != "bfloat16" or "cpu" in selected or w4 not in (32, 64, 128, 256):
            raise ValueError("W4 requires BF16 on CUDA")
    host = cpu_weight_bytes(c, cpu_experts, expert_cache_mib, w4)
    host = reserve_host(c, host, cpu_experts)
    if host and host > _host_budget() * 9 // 10:
        raise ValueError(
            f"CPU experts alone need {host / 2**30:.1f} GiB. Try --expert-cache-mib instead."
        )
    budgets = []
    for d in selected:
        free = _host_budget() - host if d == "cpu" else torch.cuda.mem_get_info(d)[0]
        budgets.append((d, usable(free)))
    return getattr(torch, dtype), plan(
        c,
        budgets,
        4 if dtype == "float32" else 2,
        tokens,
        counts,
        w4,
        expert_cache_mib,
        cpu_experts,
        sequences=sequences,
    )
