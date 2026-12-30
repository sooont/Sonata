"""A direct text graph over native safetensors and Sonata's expert archive.

No GGUF reader, llama context or serving engine participates in this path.
Blocks are grouped by Mistral's hybrid pattern. State is owned by the caller.
"""

import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from cuda_exec import Bank
from native import History, Linear, relu_square, rms, unit
from source import HEADERS, header, require, verify


def shard_mask(layer, count):
    """Rotate a fixed-size stripe of logical expert ids between adjacent layers."""
    if type(layer) is not int or layer < 0 or type(count) is not int or not 1 <= count < 512:
        raise ValueError("expected a positive, proper subset of the expert bank")
    return (np.arange(512) * count + layer * 37) % 512 < count


def pattern(text):
    out = []
    start = 0
    for i, m in enumerate(re.finditer(r"[M*][-E]?", text)):
        require(m.start() == start, "non-contiguous architecture")
        out.append((i, start, m.group(0)))
        start = m.end()
    require(start == len(text) and len(out) == 40, "wrong layer pattern")
    return out


class Store:
    def __init__(self, path, names=None, check=True):
        self.path = Path(path)
        if names is None:
            names = list(HEADERS)
        if check:
            verify(self.path, names)
        self.table = {t.name: t for name in names for t in header(self.path / name, name)}
        self.maps = {name: np.memmap(self.path / name, mode="c", dtype=np.uint8) for name in names}

    def tensor(self, key):
        desc = self.table[key]
        dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[desc.dtype]
        source = self.maps[desc.file]
        y = torch.frombuffer(source, dtype=dtype, offset=desc.start, count=int(np.prod(desc.shape)))
        return y.reshape(desc.shape)


class Connector:
    def __init__(self, get, prefix):
        self.read = get(prefix + ".reader.read_logit").sigmoid()
        self.write = 2 * get(prefix + ".writer.write_logit").sigmoid()
        self.keep = 1 - 0.1 * (-get(prefix + ".writer.discount.retention_logit")).sigmoid()

    def update(self, x, y):
        return x * self.keep[:, None] + y.unsqueeze(-2) * self.write[:, None]


def read_streams(x, logits, w):
    return rms((x * logits[:, None]).sum(-2), w)


class GDP:
    def __init__(self, get, linear, dev):
        self.dev = dev
        self.qkv = linear(["attention.wq", "attention.wk", "attention.wv"])
        self.output = linear("attention.wo")
        self.gate = linear("attention.wo_gate")
        self.beta = linear("attention.w_beta", False)
        self.decay = linear("attention.w_decay", False)
        if self.dev.fusion:
            self.controls = torch.cat((self.beta.weights, self.decay.weights))
            self.beta.weights, self.decay.weights = self.controls.split((72, 24))
        self.bias = get("attention.decay.dt_bias")
        self.rate = -get("attention.decay.A_log").exp()
        self.conv = torch.cat(
            [get("attention." + name + "_conv1d.weight") for name in "qkv"]
        ).T.contiguous()
        self.norm = get("attention.o_norm.weight")

    def state(self, b, capacity, hot):
        return (
            torch.zeros(b, 3, 16896, device=self.dev.device),
            torch.zeros(b, 24, 64, 128, device=self.dev.device),
        )

    def __call__(self, x, state, pos, width):
        b, t, _ = x.shape
        history, r = state[:2]
        valid = state[2] if len(state) == 3 else None
        if (f := self.dev.fusion) and t == 1 and b <= 4:
            q, k, v = f.conv(history, self.qkv(x), self.conv)
            beta, decay = f.controls(x, self.controls, self.bias, self.rate)
            y = self.dev.gdp(q, k, v, beta, decay, r)
            return self.output(f.normalize_gate(y, self.gate(x), self.norm))
        seq = torch.cat((history, self.qkv(x)), 1)
        z = seq[:, :t] * self.conv[0]
        for j in (1, 2, 3):
            z = z + seq[:, j : j + t] * self.conv[j]
        if valid is None:
            history.copy_(seq[:, t:])
        else:
            # The next window must start at the true end of each sequence.
            history.copy_(seq.gather(1, valid[1].expand(-1, -1, seq.size(2))))
        q, k, v = F.silu(z).split((3072, 9216, 4608), dim=-1)
        q = unit(q.reshape(b, t, 24, 128)).contiguous()
        k = unit(k.reshape(b, t, 24, 3, 128)).contiguous()
        v = v.reshape(b, t, 24, 3, 64).contiguous()
        beta = self.beta(x).reshape(b, t, 24, 3).sigmoid()
        decay = (F.softplus(self.decay(x) + self.bias) * self.rate).exp()
        if valid is not None:
            # Invalid timesteps are exact identities for the recurrent
            # update: multiply state by one, then add three zero deltas.
            beta = beta.masked_fill(valid[0][..., None], 0.0)
            decay = decay.masked_fill(valid[0], 1.0)
        y = self.dev.gdp(q, k, v, beta, decay, r)
        gated = y * F.silu(self.gate(x)).reshape(b, t, 24, 64)
        normalized = rms(gated).flatten(-2) * self.norm
        return self.output(normalized)


class MQA:
    def __init__(self, get, linear, dev):
        self.dev = dev
        self.qkv = linear(["attention.wq", "attention.wk", "attention.wv"])
        self.output = linear("attention.wo")
        self.q_index = linear("attention.indexer.wq_b")
        self.k_index = linear("attention.indexer.wk")
        self.weight = linear("attention.indexer.weights_proj", False)

        def ln(prefix):
            return [get("attention.indexer." + prefix + suffix) for suffix in (".weight", ".bias")]

        self.q_norm = ln("q_input_norm")
        self.k_norm = ln("k_norm")

    def state(self, b, capacity, hot):
        return (
            History(self.dev, b, capacity, hot),
            torch.zeros((b, capacity, 128), dtype=torch.float16, device=self.dev.device),
        )

    def __call__(self, x, state, pos, width):
        b, t, _ = x.shape
        cache, index = state
        q, k, v = self.qkv(x).split((4096, 256, 256), dim=-1)
        q = q.reshape(b, t, 16, 256)
        pair = torch.cat((k, v), dim=-1).half().contiguous()
        cells = pos[:, None] + torch.arange(t, dtype=torch.int32, device=x.device)
        loc = cells + cache.capacity * torch.arange(b, dtype=torch.int32, device=x.device)[:, None]
        future = torch.arange(width, device=x.device)[None, None, :] > cells[:, :, None]
        if cache.capacity > 2048:
            key = F.layer_norm(self.k_index(x), (128,), *self.k_norm, 1e-6)
            index.view(-1, 128).index_copy_(0, loc.long().flatten(), key.half().view(-1, 128))
        hot = None
        if width > 2048:
            query = self.q_index(F.layer_norm(x, (3072,), *self.q_norm, 1e-6))
            coef = self.weight(x) * (512**-0.5)
            scores = torch.bmm(query.view(b, t * 4, 128), index[:, :width].float().transpose(1, 2))
            score = (scores.view(b, t, 4, width).relu() * coef.unsqueeze(-1)).sum(2)
            hot = score.masked_fill_(future, -torch.inf).topk(2048, dim=-1, sorted=False).indices
            hot = hot.sort(dim=-1).values
        if hot is not None and t * 2048 < width:
            selected = cache.run(pos, t, pair, ids=hot.int()).reshape(b, t, 2048, 512)
            allowed = hot <= cells.unsqueeze(-1)
            K, V = selected.float().chunk(2, dim=-1)
            logits = (q @ K.transpose(-1, -2)) * (1 / 16)
            z = logits.masked_fill_(~allowed[:, :, None, :], -torch.inf).softmax(-1) @ V
        else:
            rows = cache.run(pos, t, pair, width=width)
            allowed = ~future
            if hot is not None:
                allowed = allowed & torch.zeros_like(allowed).scatter_(-1, hot, True)
            K, V = rows.float().chunk(2, dim=-1)
            logits = torch.bmm(q.reshape(b, t * 16, 256), K.transpose(1, 2)).view(
                b, t, 16, width
            ) * (1 / 16)
            prob = logits.masked_fill_(~allowed[:, :, None, :], -torch.inf).softmax(-1)
            z = torch.bmm(prob.view(b, t * 16, width), V)
        return self.output(z.reshape(b, t, 4096))


class Block:
    def __init__(
        self, store, folder, desc, device, side=None, check=True, subset=None, relay=None, rule=None
    ):
        self.index, i, pattern = desc
        self.dev = device
        self.side = side
        self.relay = relay
        self.recorder = None
        self.prompt_masks = None
        self.trace = None
        self.flow = None
        self.routed = pattern.endswith("E")
        self.ffn = len(pattern) == 2
        self.recurrent = pattern[0] == "M"

        def raw(name):
            j = i + (pattern.endswith("-") and name.startswith("ffn"))
            return store.tensor(f"layers.{j}." + name)

        def get(name):
            return raw(name).to(device=device.device, dtype=torch.float32).contiguous()

        def linear(name, quant=True, target=None):
            weight = (
                torch.cat([raw(s + ".weight") for s in name])
                if isinstance(name, list)
                else raw(name + ".weight")
            )
            return Linear(target or device, weight, quant)

        self.attn_norm = get("attention_norm.weight")
        self.attn = Connector(get, "attention_connection")
        self.mixer = (GDP if self.recurrent else MQA)(get, linear, device)
        if self.ffn:
            self.ffn_norm = get("ffn_norm.weight")
            self.connection = Connector(get, "ffn_connection")
            prefix = "shared_experts" if self.routed else "ffn.ffn"
            self.up = linear(prefix + ".w1")
            self.down = linear(prefix + ".w2")
        if self.routed:
            self.read = get("shortcut_moe_reader.read_logit").sigmoid()
            self.pre = get("shortcut_moe_pre_norm.weight")
            self.rule = rule
            if rule is not None and not (relay and relay.router):
                raise ValueError("switchable selectors need the full relay packet")
            targets = [relay.peer if relay and relay.router else (side or device)]
            if rule is not None:
                targets = (
                    [relay.peer, side]
                    if rule.override
                    else [relay.peer if rule.fallback == "early" else side]
                )
            self.controls = {}
            for control in targets:
                self.controls[control] = (
                    linear("gate", False, control),
                    raw("router_biases")
                    .to(device=control.device, dtype=torch.float32)
                    .contiguous(),
                    linear("routed_expert_down_proj", True, control),
                )
            self.expand = linear("routed_expert_up_proj", True, side)
            self.routed_norm = get("routed_expert_norm.weight")
            self.home = None
            if relay and relay.share:
                if subset is not None or side is None:
                    raise ValueError("expert shards require an independent resident branch")
                # Deterministic striping, rotated by block, keeps both maps
                # disjoint and balanced in bytes for arbitrary shard sizes.
                keep = shard_mask(self.index, relay.share)
                self.home = Bank(folder, self.index, device.device, np.flatnonzero(keep), check)
                self.home.shard = True
                subset = np.flatnonzero(~keep)
            self.bank = Bank(
                folder, self.index, relay.peer.device if relay else device.device, subset, check
            )
            self.bank.shard = self.home is not None

    def state(self, b, capacity, hot=None):
        return self.mixer.state(b, capacity, hot)

    def route(self, z, device, small, scratch=None, out=None):
        gate, bias, reduce = self.controls[device]
        if small:
            ids, coef = device.fusion.route(z, gate.weights, bias, scratch)
        else:
            prob = gate(z).sigmoid()
            top = (prob + bias).topk(10, dim=-1).indices
            coef = prob.gather(1, top)
            coef = coef * (3.16 / coef.sum(-1, keepdim=True).clamp_min(1e-4))
            ids = top.int()
        latent = reduce(z, out=out)
        if self.prompt_masks is not None:
            # This branch is captured only for an initial, right-padded
            # prompt. A negative id has no CPU or device projection.
            ids.masked_fill_(self.prompt_masks[ids.device][1], -1)
        if self.recorder is not None:
            self.recorder(self.index, ids)
            if hasattr(self.recorder, "observe"):
                self.recorder.observe(self.index, latent, ids, coef)
        return latent, ids, coef

    def routed_branch(self, x):
        b, t = x.shape[:2]
        device = self.side or self.dev
        f = device.fusion
        small = f is not None and t == 1 and b <= 4
        read = f.read if small else read_streams
        z = read(x, self.read, self.pre).view(-1, 3072)
        early = self.relay and self.relay.router
        if self.rule is not None:
            early = self.rule.choose(b if t == 1 else 0) == "early"
        if early:
            y = self.relay.dispatch(self, z, small)
        else:
            latent, ids, coef = self.route(z, device, small)
            if self.relay:
                y = self.relay.project(self.bank, latent, ids, coef, self.home)
            else:
                y = device.moe.project(self.bank, latent, ids, coef)
        norm = f.norm if small else rms
        return self.expand(norm(y, self.routed_norm)).view(b, t, 3072)

    def trunk(self, x, state, pos, width):
        if (f := self.dev.fusion) and x.size(1) == 1 and len(x) <= 4:
            hidden = f.read(x, self.attn.read, self.attn_norm)
            main = f.update(x, self.mixer(hidden, state, pos, width), self.attn)
            if not self.ffn:
                return main, None
            z = f.read(main, self.connection.read, self.ffn_norm)
            return main, self.down(f.square(self.up(z)))
        hidden = read_streams(x, self.attn.read, self.attn_norm)
        main = self.attn.update(x, self.mixer(hidden, state, pos, width))
        if not self.ffn:
            return main, None
        shared = self.down(
            relu_square(self.up(read_streams(main, self.connection.read, self.ffn_norm)))
        )
        return main, shared

    def merge(self, pair, side):
        main, shared = pair
        if shared is None:
            return main
        if (f := self.dev.fusion) and main.size(1) == 1 and len(main) <= 4:
            return f.update(main, shared, self.connection, side)
        return self.connection.update(main, shared if side is None else shared + side)

    def __call__(self, x, state, pos, width, parallel=None):
        if self.flow is not None:
            return self.flow.submit(x, state, pos, width).value
        side = None
        timing = self.trace if x.shape[1] == 1 else None
        if timing:
            timing.start.record()
        if self.routed and parallel is not None:
            if self.side is None or self.side is self.dev:
                raise ValueError("parallel route requires separate workspace")
            # The shortcut reads the streams before attention. Only the final
            # merge waits for both this branch and the shared expert.
            parallel.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(parallel):
                side = self.routed_branch(x)
                if timing:
                    timing.ready.record()
        elif self.routed:
            side = self.routed_branch(x)
            if timing:
                timing.ready.record()
        pair = self.trunk(x, state, pos, width)
        if timing:
            timing.main.record()
        if self.routed and parallel is not None:
            torch.cuda.current_stream(x.device).wait_stream(parallel)
        if timing:
            timing.end.record()
        return self.merge(pair, side)


def release(states):
    for cache, _ in states:
        if isinstance(cache, History):
            cache.close()
