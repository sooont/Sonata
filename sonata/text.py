"""Autoregressive text inference over local Mistral-family Hugging Face safetensors."""

from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import ExitStack
from functools import partial

import torch
from torch.nn import functional as F

from .flow import Program, Task, ThreadQueue
from .mistral import TextConfig, read_config
from .text_ops import Cache, Positions, block, norm
from .text_weights import Weights, checkpoint


def partition(depth, devices, counts=None):
    if not devices or len(devices) > depth:
        raise ValueError("each stage needs at least one layer")
    if counts is None:
        q, r = divmod(depth, len(devices))
        counts = [q + (i < r) for i in range(len(devices))]
    if (
        len(counts) != len(devices)
        or any(type(x) is not int or x < 1 for x in counts)
        or sum(counts) != depth
    ):
        raise ValueError(f"give one positive layer count per device totaling {depth}")
    offset = 0
    for device, count in zip(devices, counts, strict=True):
        yield device, range(offset, offset + count)
        offset += count


class TextModel:
    """Keep all layers and their KV on the owning stage. Only activations cross stage boundaries."""

    @classmethod
    def load(cls, path, **options):
        config = TextConfig(read_config(path))
        with checkpoint(path) as data:
            return cls(config, data, **options)

    @torch.inference_mode()
    def __init__(
        self,
        config,
        tensors,
        *,
        devices=("cpu",),
        counts=None,
        dtype=torch.float32,
        w4=0,
        expert_cache_mib=None,
        cpu_experts=None,
        hot_experts=0,
        fast_prefill=False,
        routed_w4=False,
        refine_head=0,
        latent_kv=False,
        mla_scale=None,
    ):
        if dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError("select float32, bfloat16 or float16")
        c = config if isinstance(config, TextConfig) else TextConfig(config)
        self.config = c = c.with_latent_kv(latent_kv).with_mla_scale(mla_scale)
        if c.latent_kv and w4:
            raise ValueError("latent KV requires the unpacked KV projection")
        self.dtype = dtype
        if isinstance(devices, str):
            devices = (devices,)
        self.stages = list(partition(c.layers, [torch.device(d) for d in devices], counts))
        from .text_plan import check_hot, cpu_weight_bytes, expert_slots, preview_bytes, routed

        preview_bytes(c, w4, refine_head)
        self.refine_head = refine_head
        self.routed_w4 = routed_w4
        if routed_w4 and not (w4 and c.experts):
            raise ValueError("--routed-w4 requires a routed model and --w4")
        if fast_prefill and not w4:
            raise ValueError("fast prefill requires --w4")
        if c.hybrid and w4:
            raise ValueError("Mistral 5 uses MXFP4 expert weights")
        if c.recurrent and w4:
            raise ValueError("Mamba 2 needs floating-point weights")

        check_hot(c, cpu_experts, hot_experts)
        if hot_experts and not any(
            d.type == "cuda" and any(routed(c, i) for i in ids) for d, ids in self.stages
        ):
            raise ValueError("hot experts require routed layers on CUDA")
        self.hot = []

        self.host_expert_bytes = cpu_weight_bytes(c, cpu_experts, expert_cache_mib, w4)

        slots = expert_slots(c, 4 if dtype == torch.float32 else 2, expert_cache_mib, w4)
        self.pools = []
        self.positions = (
            [] if c.recurrent or c.hybrid else [Positions(c, d) for d, _ in self.stages]
        )
        weights = Weights(tensors, c, dtype)
        self.embed = weights.embedding(self.stages[0][0])
        self.layers = []
        if c.hybrid:
            self.readout = weights.readout(self.stages[-1][0])
        if c.indexed:
            if w4:
                raise ValueError("Large 4 does not support W4 repacking")
            for pos, (device, _) in zip(self.positions, self.stages, strict=True):
                pos.freq *= weights.alpha(device).exp()
        if w4 and (
            w4 not in (32, 64, 128, 256)
            or dtype != torch.bfloat16
            or any(d.type != "cuda" for d, _ in self.stages)
        ):
            raise ValueError("W4 requires group 32/64/128/256, BF16 activations and CUDA stages")
        for d, ids in self.stages:
            if fast_prefill or routed_w4:
                try:
                    from .int4tiles import validate
                except ImportError as exc:
                    raise ValueError("W4 kernel options need a matching Triton build.") from exc
                validate(d, w4)
            pool = None
            if slots and ids.stop > c.dense:
                from .experts import ExpertCache

                pool = ExpertCache(d, dtype, slots)
                self.pools.append(pool)
            for i in ids:
                layer = weights.layer(i, d, pool, cpu_experts, defer_experts=bool(w4))
                if w4:
                    from .w4 import pack_layer

                    layer = pack_layer(layer, w4, fast_prefill, routed=routed_w4)
                    layer["fast_prefill"] = fast_prefill
                if hot_experts and "experts" in layer and d.type == "cuda":
                    from .experts import HotExperts

                    tier = HotExperts(d, dtype, hot_experts)
                    self.hot.append(tier)
                    layer["hot"] = tier
                self.layers.append(layer)
        self.final, self.head = weights.final(self.stages[-1][0], self.embed)
        if self.refine_head:
            from .w4 import Packed

            self.head_preview = Packed(self.head, w4)

    def logits(self, x):
        # A dense projection avoids materializing a large gathered matrix for long prompts.
        if not self.refine_head or len(x) > 16:
            return F.linear(x, self.head)
        from .w4 import refine

        return refine(x, self.head_preview(x), self.head, self.refine_head)

    def hot_stats(self):
        return [tier.stats() for tier in self.hot]

    def expert_stats(self):
        return [p.stats() for p in self.pools]

    def close(self):
        for pool in self.pools:
            pool.close()

    def cache(self, capacity=None):
        limit = self.config.context if capacity is None else capacity
        if limit > self.config.context:
            raise ValueError("capacity exceeds model context")
        return Cache(limit, self.config.layers)

    def _validate(self, tokens, cache):
        if not len(tokens) or len(tokens) + cache.length > cache.capacity:
            raise ValueError("empty input or insufficient context for this request")
        if any(type(x) is not int or x < 0 or x >= self.config.vocab for x in tokens):
            raise ValueError("token ID outside the vocabulary")

    @torch.inference_mode()
    def _stage(self, n, x, cache, last_only):
        d, ids = self.stages[n]
        if n == 0:
            x = F.embedding(torch.tensor(x, device=d, dtype=torch.long), self.embed)
            if cache.image is not None:
                cache.image.apply(x, cache.length)
        else:
            x = x.to(d)
        end = cache.length + x.shape[0]
        if self.config.hybrid:
            from .hybrid import block as hybrid_block

            if n == 0:
                x = x[:, None, :].expand(-1, self.config.streams, -1)
            for i in ids:
                x = hybrid_block(self.config, i, self.layers[i], x, cache)
        elif self.config.recurrent:
            from .mamba import update

            for i in ids:
                x = update(self.config, i, self.layers[i], x, cache)
        else:
            table = self.positions[n].table(cache.length, end, self.dtype)
            for i in ids:
                x = block(self.config, i, self.layers[i], x, cache, table)
        if n == len(self.stages) - 1:
            if last_only and not cache.capture_hidden:
                x = x[-1:]
            if self.config.hybrid:
                x = (x.float() * self.readout[:, None]).sum(1)
            x = norm(x, self.final, self.config.eps).to(self.dtype)
            if cache.capture_hidden:
                cache.hidden = x
                if last_only:
                    x = x[-1:]
            x = self.logits(x)
            if self.config.indexed:
                x = (x / self.config.cap).tanh() * self.config.cap
            cache.length = end
        return x

    def forward(self, tokens, cache=None, *, last_only=False):
        cache = self.cache() if cache is None else cache
        self._validate(tokens, cache)
        x = tokens
        for i in range(len(self.stages)):
            x = self._stage(i, x, cache, last_only)
        return x

    @torch.inference_mode()
    def _dispatch(self, i, *args):
        # A future must represent completed work, including kernels queued by the host.
        tokens, cache = args[-2:]
        x = self._stage(i, args[0] if i else tokens, cache, True)
        d = self.stages[i][0]
        if i == len(self.stages) - 1:
            return int(x[0].argmax().item())
        if d.type == "cuda":
            torch.cuda.current_stream(d).synchronize()
        return x

    def generate_many(
        self, prompts, *, max_new_tokens=32, stop=(), chunk_size=256, on_token=None, images=None
    ):
        """Greedy decoding. Interleave different requests and prefill chunks between stages."""
        if min(max_new_tokens, chunk_size) < 1:
            raise ValueError("max_new_tokens and chunk_size must be positive")
        prompts = [list(p) for p in prompts]
        caches = [self.cache(len(p) + max_new_tokens - 1) for p in prompts]
        if images is not None:
            for image, cache in zip(images, caches, strict=True):
                cache.image = image
        for p, c in zip(prompts, caches, strict=True):
            self._validate(p, c)
        result = [[] for p in prompts]
        stops = set(stop)
        # A queue per device lets independent requests occupy different stages.
        with ExitStack() as stack:
            ops, queues, tasks = {}, {}, []
            for i, (d, _) in enumerate(self.stages):
                lane = str(d)
                if lane not in queues:
                    queues[lane] = stack.enter_context(ThreadQueue(lane))
                name = f"stage{i}"
                tasks.append(Task(name, name, lane, (tasks[-1].key,) if tasks else ()))
                ops[name] = partial(self._dispatch, i)
            program = Program(tasks, tasks[-1].key).bind(queues, ops)
            active = {}

            def submit(j):
                c = caches[j]
                batch = (
                    prompts[j][c.length : c.length + chunk_size]
                    if c.length < len(prompts[j])
                    else result[j][-1:]
                )
                active[program.submit(batch, c)] = j

            for j in range(len(prompts)):
                submit(j)
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    j = active.pop(future)
                    token = future.result()
                    if caches[j].length >= len(prompts[j]):
                        result[j].append(token)
                        if on_token is not None:
                            on_token(j, token)
                        if len(result[j]) == max_new_tokens or token in stops:
                            continue
                    submit(j)
        return result

    def generate(self, prompt, **kwargs):
        return self.generate_many([prompt], **kwargs)[0]
