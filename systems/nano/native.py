"""Native CUDA bindings for Sonata Nano. A device owns its scratch buffers."""

import ctypes as ct
from pathlib import Path

import torch
import torch.nn.functional as F
from cuda_exec import CUDAExperts
from fusion import Fusion

P = ct.c_void_p
I = ct.c_int
S = ct.c_size_t


def ptr(t):
    return t.data_ptr() if t is not None else None


class Device:
    def __init__(self, library, index, max_tokens=128, q8=True, fused=False, dense_bits=8):
        if dense_bits not in (4, 8):
            raise ValueError("unsupported weight precision")
        self.dense_bits = dense_bits
        self.device = torch.device("cuda", index)
        self.moe = CUDAExperts(library, self.device, max_tokens, q8)
        self.lib = ct.CDLL(str(Path(library).resolve()))
        for k, args in {
            "pr_gdp": [P] * 7 + [I, I, P],
            "pr_fit4": [P, P, P, I, P],
            "pr_restore4": [P, P, P, I, P],
            "pr_dense4": [P] * 5 + [S, I, I, I, P],
            "pr_dense8": [P] * 5 + [S, I, I, I, P],
            "pr_history": [P] * 6 + [I] * 5 + [P],
            "pr_remember": [P] * 6 + [I] * 5 + [P] * 3,
            "pr_rewind": [P] * 4 + [I] * 3 + [P],
            "pr_host_alloc": [S],
            "pr_host_free": [P],
        }.items():
            f = getattr(self.lib, k)
            f.argtypes = args
            f.restype = P if k == "pr_host_alloc" else I
        self.fusion = Fusion(self.device, self.lib) if fused else None
        self.temp = torch.empty(4 * 16384 * 36 // 32, dtype=torch.uint8, device=self.device)

    @property
    def stream(self):
        return torch.cuda.current_stream(self.device).cuda_stream

    def gdp(self, q, k, v, beta, decay, state):
        b, t = q.shape[:2]
        args = [q, k, v, beta, decay, state]
        shapes = [
            (b, t, 24, 128),
            (b, t, 24, 3, 128),
            (b, t, 24, 3, 64),
            (b, t, 24, 3),
            (b, t, 24),
            (b, 24, 64, 128),
        ]
        if any(
            x.shape != s
            or x.dtype != torch.float32
            or x.device != self.device
            or not x.is_contiguous()
            for x, s in zip(args, shapes, strict=True)
        ):
            raise ValueError("expected contiguous per-head recurrence inputs")
        result = torch.empty((b, t, 24, 64), device=self.device, dtype=torch.float32)
        with torch.cuda.device(self.device):
            rc = self.lib.pr_gdp(*(ptr(x) for x in args), ptr(result), b, t, self.stream)
        if rc:
            raise RuntimeError(f"recurrence failed {rc}")
        return result


class Linear:
    """Signed W4 or W8 codes per 32 weights. Small batches use DP4A."""

    def __init__(self, device, raw, quant=True, bits=None):
        self.bits = device.dense_bits if bits is None else bits
        if self.bits not in (4, 8):
            raise ValueError("expected 4 or 8 weight bits")
        self.dev = device
        self.n, self.k = raw.shape
        self.quant = quant
        if not quant:
            self.weights = raw.to(device=self.dev.device, dtype=torch.float32).contiguous()
            return
        if self.k % 256 or self.k > 16384 or self.n > 262144 or self.n * self.k > 2**31 - 1:
            raise ValueError("unsupported weight dimensions")
        dev = self.dev.device
        self.scale = torch.empty((self.n, self.k // 32), device=dev, dtype=torch.float16)
        if self.bits == 4:
            if self.n * self.k % 512:
                raise ValueError("W4 needs complete 512-weight tiles")
            self.weights = torch.empty((self.n, self.k // 2), device=dev, dtype=torch.uint8)
            with torch.cuda.device(dev):
                for i in range(0, self.n, 2048):
                    w = raw[i : i + 2048].to(device=dev, dtype=torch.float32).contiguous()
                    rc = device.lib.pr_fit4(
                        ptr(w), ptr(self.weights[i]), ptr(self.scale[i]), w.numel(), device.stream
                    )
                    if rc:
                        raise RuntimeError(f"W4 fit failed {rc}")
            return
        self.weights = torch.empty((self.n, self.k), device=dev, dtype=torch.int8)
        for i in range(0, self.n, 2048):
            x = raw[i : i + 2048].to(device=dev, dtype=torch.float32).reshape(-1, self.k // 32, 32)
            s = x.abs().amax(-1).mul_(1 / 127).clamp_min_(2**-24).to(torch.float16)
            self.scale[i : i + 2048].copy_(s)
            self.weights[i : i + 2048].copy_(
                (x / s[..., None]).round_().clamp_(-127, 127).reshape(-1, self.k)
            )

    def restore(self, first, stop):
        if not self.quant or not 0 <= first < stop <= self.n:
            raise ValueError("invalid dense rows")
        if self.bits == 8:
            return (
                self.weights[first:stop].view(-1, self.k // 32, 32)
                * self.scale[first:stop, :, None]
            ).view(-1, self.k)
        if (stop - first) * self.k % 512:
            raise ValueError("incomplete W4 tile")
        out = self.scale.new_empty((stop - first, self.k))
        with torch.cuda.device(self.dev.device):
            rc = self.dev.lib.pr_restore4(
                ptr(self.weights[first]),
                ptr(self.scale[first]),
                ptr(out),
                out.numel(),
                self.dev.stream,
            )
        if rc:
            raise RuntimeError(f"W4 expansion failed {rc}")
        return out

    def __call__(self, x, out=None):
        if out is not None and (
            not self.quant
            or x.numel() // self.k > 4
            or out.shape != (*x.shape[:-1], self.n)
            or not out.is_contiguous()
            or out.device != self.dev.device
            or out.dtype != torch.float32
        ):
            raise ValueError("expected a private small-batch output buffer")
        if not self.quant:
            return F.linear(x, self.weights)
        if x.shape[-1] != self.k or x.device != self.dev.device or x.dtype != torch.float32:
            raise ValueError("dense input shape or dtype mismatch")
        b = x.numel() // self.k
        if b > 4:
            parts = []
            for i in range(0, self.n, 16384):
                w = self.restore(i, min(self.n, i + 16384))
                parts.append(F.linear(x.half(), w).float())
            return torch.cat(parts, -1)
        x = x.contiguous()
        if out is None:
            out = torch.empty((*x.shape[:-1], self.n), device=x.device, dtype=x.dtype)
        with torch.cuda.device(self.dev.device):
            op = self.dev.lib.pr_dense8 if self.bits == 8 else self.dev.lib.pr_dense4
            rc = op(
                ptr(self.weights),
                ptr(self.scale),
                ptr(x),
                ptr(out),
                ptr(self.dev.temp),
                self.dev.temp.numel(),
                b,
                self.k,
                self.n,
                self.dev.stream,
            )
        if rc:
            raise RuntimeError(f"dense projection failed {rc}")
        return out


class History:
    """One layer. Positions start at zero and advance identically for K, V and index."""

    def __init__(self, device, count, capacity, hot=None):
        if not 1 <= capacity <= 2**20 or not 1 <= count <= 256 or count * capacity > 2**24:
            raise ValueError("invalid KV dimensions")
        self.dev = device
        self.parent = None
        self.b = count
        self.capacity = capacity
        self.hot = 0 if hot is None else hot
        if not 0 <= self.hot <= capacity:
            raise ValueError("invalid recent history length")
        self.buffer = None
        self.host = None
        self.recent = None
        self.locations = None
        self.tags = None
        shape = (count, capacity, 512)
        if hot is None:
            self.buffer = torch.empty(shape, device=device.device, dtype=torch.float16)
        else:
            if hot:
                self.recent = torch.empty(
                    (count, hot, 512), device=device.device, dtype=torch.float16
                )
            with torch.cuda.device(device.device):
                self.host = device.lib.pr_host_alloc(count * capacity * 1024)
            if not self.host:
                raise MemoryError("mapped history allocation failed")

    def remember(self):
        if self.parent is not None or not self.host or not self.hot or self.tags is not None:
            raise ValueError("selection caching requires a non-empty mapped GPU window")
        self.locations = torch.full(
            (self.b, self.capacity), -1, device=self.dev.device, dtype=torch.int32
        )
        self.tags = torch.full((self.b, self.hot), -1, device=self.dev.device, dtype=torch.int32)

    def invalidate(self, start, stop):
        if self.tags is not None:
            self.tags[start:stop].fill_(-1)
            self.locations[start:stop].fill_(-1)

    def rewind(self, slot, length):
        if (
            type(slot) is not int
            or type(length) is not int
            or not 0 <= slot < self.b
            or not 0 < length <= self.capacity
        ):
            raise ValueError("invalid slot or prefix length")
        if not self.hot:
            return
        if not self.host:
            raise ValueError("missing authoritative history")
        self.invalidate(slot, slot + 1)
        row = self.slots(slot, 1)
        with torch.cuda.device(self.dev.device):
            rc = self.dev.lib.pr_rewind(
                row.host,
                ptr(row.recent),
                ptr(row.locations),
                ptr(row.tags),
                length,
                self.capacity,
                self.hot,
                self.dev.stream,
            )
        if rc:
            raise RuntimeError(f"history rewind failed {rc}")

    def slots(self, start, count):
        if not (0 <= start < self.b and 1 <= count <= self.b - start):
            raise ValueError("bad history slice")
        # Borrow the contiguous rows of a slot interval without copying any K/V.
        part = object.__new__(History)
        part.parent = self
        part.dev = self.dev
        part.b = count
        part.capacity = self.capacity
        part.hot = self.hot
        part.host = self.host + start * self.capacity * 1024 if self.host else None
        part.buffer = self.buffer[start : start + count] if self.buffer is not None else None
        part.recent = self.recent[start : start + count] if self.recent is not None else None
        part.locations = (
            self.locations[start : start + count] if self.locations is not None else None
        )
        part.tags = self.tags[start : start + count] if self.tags is not None else None
        return part

    def close(self):
        if self.parent is not None:
            raise ValueError("only the owner may release mapped rows")
        if self.host:
            with torch.cuda.device(self.dev.device):
                torch.cuda.synchronize(self.dev.device)
                if self.dev.lib.pr_host_free(self.host):
                    raise RuntimeError("history free failed")
            self.host = None

    def run(self, pos, t, src=None, width=0, ids=None):
        if (
            not 1 <= t <= self.capacity
            or pos.shape != (self.b,)
            or pos.dtype != torch.int32
            or pos.device != self.dev.device
            or not pos.is_contiguous()
            or not 0 <= width <= self.capacity
        ):
            raise ValueError("invalid history request")
        if src is not None and (
            src.shape != (self.b, t, 512)
            or src.device != self.dev.device
            or src.dtype != torch.float16
            or not src.is_contiguous()
        ):
            raise ValueError("invalid K/V row")
        if ids is not None:
            if (
                ids.shape[0] != self.b
                or ids.numel() == 0
                or ids.device != self.dev.device
                or ids.dtype != torch.int32
                or not ids.is_contiguous()
                or ids.numel() > 2**24
            ):
                raise ValueError("expected packed per-stream row indices")
            width = ids.numel() // self.b
        result = (
            torch.empty((self.b, width, 512), device=self.dev.device, dtype=torch.float16)
            if width
            else None
        )
        with torch.cuda.device(self.dev.device):
            op = self.dev.lib.pr_remember if self.tags is not None else self.dev.lib.pr_history
            extra = (ptr(self.locations), ptr(self.tags)) if self.tags is not None else ()
            rc = op(
                self.host or ptr(self.buffer),
                ptr(self.recent),
                ptr(pos),
                ptr(src),
                ptr(result),
                ptr(ids),
                self.b,
                t,
                self.capacity,
                self.hot,
                width,
                self.dev.stream,
                *extra,
            )
        if rc:
            raise RuntimeError(f"history access failed {rc}")
        return result


def rms(x, w=None, epsilon=1e-5):
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon)
    return y if w is None else y * w


def unit(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def relu_square(x):
    return (16 * torch.tanh(x / 16)).relu().square()
