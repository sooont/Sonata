"""Direct callable CUDA MoE block with caller-owned workspace and stream."""

import ctypes as ct
import os
from pathlib import Path

import numpy as np
import torch
from pack import K, describe, dimensions, name

P = ct.c_void_p
I = ct.c_int


class CUDAExperts:
    def __init__(self, library, device, max_tokens=128, approximate=True):
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.lib.pr_expert_scratch.restype = ct.c_size_t
        self.lib.pr_expert_scratch.argtypes = [I, I]
        self.lib.pr_expert_forward_v3.restype = I
        self.lib.pr_expert_forward_v3.argtypes = [P] * 8 + [ct.c_size_t] + [I] * 4 + [P] * 9 + [I]
        self.lib.pr_fetch_create.restype = P
        self.lib.pr_fetch_create.argtypes = []
        self.lib.pr_fetch_destroy.restype = None
        self.lib.pr_fetch_destroy.argtypes = [P]
        self.lib.pr_expert_merge.restype = I
        self.lib.pr_expert_merge.argtypes = [P] * 6 + [I, I, P]
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("provide a CUDA device with an index")
        self.approximate = bool(approximate)
        self.group_prefill = False
        self.wide_rows = False
        self.direct_cold = False
        self.prefetch = False
        self.overlap_cold = False
        self.fetches = {}
        self.split_storage = None
        self.split_limit = 512
        self.second = None
        self.pool = None
        self.staging = None
        self.capacity = max_tokens
        n = self.lib.pr_expert_scratch(max_tokens, 10)
        if not n or not 1 <= max_tokens <= 4096:
            raise ValueError("invalid token capacity")
        self.scratch = torch.empty(n, device=self.device, dtype=torch.uint8)

    def merge(self, home, other, ids, table, coef):
        n, top = ids.shape
        if not (
            home.shape == other.shape == (n, top, 768)
            and table.shape == (512,)
            and coef.shape == ids.shape
            and 1 <= top <= 10
            and 1 <= n <= self.capacity
        ):
            raise ValueError("invalid home and remote projections")
        args = (home, other, ids, table, coef)
        if any(
            t.device != self.device or t.dtype != d or not t.is_contiguous()
            for t, d in zip(
                args,
                (torch.float32, torch.float32, torch.int32, torch.int32, torch.float32),
                strict=True,
            )
        ):
            raise ValueError("incorrect projected values or map")
        out = home.new_empty((n, 768))
        rc = self.lib.pr_expert_merge(
            *(t.data_ptr() for t in args),
            out.data_ptr(),
            n,
            top,
            torch.cuda.current_stream(self.device).cuda_stream,
        )
        if rc:
            raise RuntimeError(f"expert merge failed ({rc})")
        return out

    def enable_cpu(self, threads, cpus=None):
        if self.pool is not None:
            raise RuntimeError("already enabled")
        self.pool = HostPool(self, threads, cpus)
        return self.pool

    def close(self):
        if self.fetches:
            with torch.cuda.device(self.device):
                torch.cuda.synchronize(self.device)
                for handle in self.fetches.values():
                    self.lib.pr_fetch_destroy(handle)
                self.fetches.clear()
                self.second = self.split_storage = None
                self.staging = None
        if self.pool is not None:
            self.pool.close()
            self.pool = None

    def offload_stats(self):
        """Read counters only at a measurement boundary, outside graph capture."""
        return self.pool.stats() if self.pool else {}

    def project(self, bank, x, ids, coefficients, out=None, per_route=False):
        n = x.shape[0]
        if (
            x.ndim != 2
            or x.size(1) != 768
            or not 1 <= n <= self.capacity
            or ids.ndim != 2
            or ids.size(0) != n
            or not 1 <= ids.size(1) <= 10
            or coefficients.shape != ids.shape
        ):
            raise ValueError("bad routing dimensions")
        if bank.device != self.device or any(
            t.device != self.device or not t.is_contiguous() or t.dtype != d
            for t, d in ((x, torch.float32), (ids, torch.int32), (coefficients, torch.float32))
        ):
            raise ValueError("wrong device, dtype or strides")
        if bank.lanes and not self.approximate:
            raise ValueError("lane layout requires int8 activations")
        if per_route and (bank.cold_count or bank.shard or self.pool or not self.approximate):
            raise ValueError("per-route calibration requires all experts resident")
        partial = bank.shard or per_route
        shape = (n, ids.shape[1], 768) if partial else x.shape
        y = x.new_empty(shape) if out is None else out
        if y.shape != shape or y.dtype != x.dtype or y.device != x.device or not y.is_contiguous():
            raise ValueError("invalid output storage")
        with torch.cuda.device(self.device):
            plan = None
            remote = (None, None, None)
            copy = (None, None)
            wide = self.wide_rows and bank.lanes and ids.size(1) == 10 and not bank.shard
            if bank.mx and not wide:
                raise ValueError("native mixed experts require a full top-ten wide projection")
            if bank.shard:
                if self.pool or bank.pinned or bank.table is None or not self.approximate:
                    raise ValueError("a shard must be a partial resident IQ2 bank")
            elif bank.pinned and (self.pool is None or n <= 4):
                split = self.overlap_cold or bank.transfer == "overlap"
                prefetch = self.prefetch or bank.transfer == "prefetch"
                direct = self.direct_cold and wide
                if split and (not wide or prefetch or direct):
                    raise ValueError("split dispatch needs a wide staged top-ten bank")
                rows = min(256, self.capacity) if self.pool is None else 4
                chunk = rows if split else 4
                if n > chunk:
                    for i in range(0, n, chunk):
                        segment = slice(i, i + chunk)
                        self.project(
                            bank, x[segment], ids[segment], coefficients[segment], y[segment]
                        )
                    return y
                if not direct and self.staging is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("warm up before capture")
                    # A mixed strategy queue can see a non-split bank first.
                    # Size it for the largest split bank, bounded by the packet.
                    slots = (
                        max(40, min(self.split_limit, rows * 10))
                        if self.overlap_cold or bank.transfer
                        else 40
                    )
                    self.staging = torch.empty(
                        (slots, 811008), dtype=torch.uint8, device=self.device
                    )
                remote = (*bank.aliases, None if direct else self.staging.data_ptr())
                if (prefetch or split) and not direct:
                    if split and min(n * 10, bank.cold_count) > len(self.staging):
                        raise ValueError("cold bank exceeds configured split capacity")
                    if split not in self.fetches:
                        if torch.cuda.is_current_stream_capturing():
                            raise RuntimeError("warm up prefetch before capture")
                        if self.second is None:
                            self.second = torch.empty_like(self.staging)
                        if split:
                            size = self.lib.pr_split_scratch
                            size.argtypes, size.restype = [I], ct.c_size_t
                            self.split_storage = torch.empty(
                                size(rows), dtype=torch.uint8, device=self.device
                            )
                            create = self.lib.pr_split_create_v2
                            create.argtypes, create.restype = [I, I, P, ct.c_size_t], P
                            handle = create(
                                rows,
                                len(self.staging),
                                self.split_storage.data_ptr(),
                                self.split_storage.numel(),
                            )
                        else:
                            handle = self.lib.pr_fetch_create()
                        if not handle:
                            raise RuntimeError("could not create a cold transfer stream")
                        self.fetches[split] = handle
                    copy = (self.fetches[split], self.second.data_ptr())
            elif bank.table is not None and bank.cold_count:
                if self.pool is None or not self.approximate:
                    raise RuntimeError("partial GPU placement needs CPU pool and Q8 activations")
                plan = self.pool.plan(bank, n, ids.size(1))
            rc = self.lib.pr_expert_forward_v3(
                bank.up.data_ptr(),
                bank.down.data_ptr(),
                x.data_ptr(),
                ids.data_ptr(),
                coefficients.data_ptr(),
                bank.table.data_ptr() if bank.table is not None else None,
                y.data_ptr(),
                self.scratch.data_ptr(),
                self.scratch.numel(),
                n,
                ids.size(1),
                bank.up.size(0),
                int(self.approximate)
                | (2 if self.approximate and self.group_prefill else 0)
                | (4 if bank.lanes else 0)
                | (8 if partial else 0)
                | (16 if wide else 0),
                torch.cuda.current_stream(self.device).cuda_stream,
                plan,
                *remote,
                *copy,
                *(
                    (bank.mx[0].data_ptr(), bank.mx[1].data_ptr(), len(bank.mx[0]))
                    if bank.mx
                    else (None, None, 0)
                ),
            )
        if rc:
            raise RuntimeError(f"CUDA expert launch failed ({rc})")
        return y


class Bank:
    def __init__(self, folder, layer, device, subset=None, check=True):
        self.device = torch.device(device)
        self.host = []
        self.lanes = False
        self.shard = False
        self.pinned = []
        self.aliases = []
        self.table = None
        self.mx = []
        self.cold_count = 0
        self.transfer = None
        if subset is not None:
            subset = np.asarray(subset, dtype=np.int64)
            if (
                subset.ndim != 1
                or not len(subset)
                or np.min(subset) < 0
                or np.max(subset) >= 512
                or len(np.unique(subset)) != len(subset)
            ):
                raise ValueError("expected distinct expert ids in 0..511")
            table = np.full(512, -1, np.int32)
            table[subset] = np.arange(len(subset), dtype=np.int32)
            other = np.flatnonzero(table < 0)
            self.cold_count = len(other)
            table[other] = -1 - np.arange(len(other), dtype=np.int32)
            self.route = table
            self.table = torch.from_numpy(table).to(self.device)
        weights = []
        for proj in K:
            if check:
                describe(folder, layer, proj, 2)
            raw = folder / (name(layer, proj) + ".iq2")
            source = np.memmap(raw, dtype=np.uint8, mode="c", shape=dimensions(proj))
            self.host.append(source)
            if subset is None:
                data = source
            elif np.array_equal(subset, np.arange(len(subset))):
                data = source[: len(subset)]
            else:
                data = np.asarray(source)[subset]
            weights.append(torch.from_numpy(data).to(self.device))
        self.up, self.down = weights

    def repack_lanes(self, library):
        """Interleave GPU weights and private pinned copies. CPU views stay canonical."""
        if self.lanes or self.device.type != "cuda":
            raise ValueError("expected a bank in archive order")
        lib = ct.CDLL(str(Path(library).resolve()))
        lib.pr_expert_lanes.argtypes = [P, P, I, P]
        lib.pr_expert_lanes.restype = I
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            for a in ("up", "down"):
                src = getattr(self, a)
                if (
                    not src.is_contiguous()
                    or src.dtype != torch.uint8
                    or not 1 <= src.shape[0] <= 512
                    or src.numel() != src.shape[0] * 811008
                    or src.device != self.device
                ):
                    raise ValueError("unexpected expert dimensions")
                dst = torch.empty_like(src)
                rc = lib.pr_expert_lanes(
                    src.data_ptr(), dst.data_ptr(), src.shape[0], stream.cuda_stream
                )
                if rc:
                    raise RuntimeError(f"expert repacking failed ({rc})")
                setattr(self, a, dst)
            # Pinned cold rows move independently. Pack each as a one-expert
            # bank, so the same representation works for PCIe loads and staging.
            # Bound the startup workspace even when most of a bank is offloaded.
            for host in self.pinned:
                for batch in host.split(16):
                    x = batch.to(self.device, non_blocking=True)
                    y = torch.empty_like(x)
                    for source, target in zip(x.unbind(), y.unbind(), strict=True):
                        rc = lib.pr_expert_lanes(
                            source.data_ptr(), target.data_ptr(), 1, stream.cuda_stream
                        )
                        if rc:
                            raise RuntimeError(f"cold repacking failed ({rc})")
                    batch.copy_(y, non_blocking=True)
            if self.pinned:
                stream.synchronize()
        self.lanes = True

    def map_cold(self, library):
        if self.table is None or self.pinned or self.lanes or self.up.shape[0] >= 512:
            raise ValueError("expected a partial GPU bank")
        cold = np.flatnonzero(self.route < 0)
        lib = ct.CDLL(str(Path(library).resolve()))
        lib.pr_cuda_alias.argtypes = [P]
        lib.pr_cuda_alias.restype = P
        buffers = []
        addresses = []
        with torch.cuda.device(self.device):
            for src in self.host:
                values = torch.empty(
                    (len(cold), *src.shape[1:]), dtype=torch.uint8, pin_memory=True
                )
                for i, j in enumerate(cold):
                    np.copyto(values.numpy()[i], src[j])
                alias = lib.pr_cuda_alias(values.data_ptr())
                if not alias:
                    raise RuntimeError("host bank is not GPU addressable")
                buffers.append(values)
                addresses.append(alias)
        self.pinned = buffers
        self.aliases = addresses
        return self


class HostPool:
    """One pool per forward stream. Plans and host weight maps outlive their graphs."""

    def __init__(self, device, threads, cpus=None):
        lib = device.lib
        self.dev = device.device
        self.lib = lib
        self.cache = {}
        self.handle = None
        for k, (args, typ) in {
            "pr_cpu_create": ([I, I, P], P),
            "pr_cpu_destroy": ([P], None),
            "pr_cpu_stat": ([P, I], ct.c_uint64),
            "pr_cpu_plan": ([P, P, P, P, I, I], P),
            "pr_cpu_release": ([P], None),
        }.items():
            fn = getattr(lib, k)
            fn.argtypes = args
            fn.restype = typ
        if not 1 <= threads <= 256:
            raise ValueError("invalid worker count")
        affinity = None
        if cpus is not None:
            if (
                len(cpus) != threads
                or len(set(cpus)) != threads
                or not set(cpus).issubset(os.sched_getaffinity(0))
            ):
                raise ValueError("choose distinct allowed CPU cores")
            affinity = (I * threads)(*cpus)
        with torch.cuda.device(self.dev):
            self.handle = lib.pr_cpu_create(device.capacity, threads, affinity)
        if not self.handle:
            raise RuntimeError("cannot create CPU execution pool")

    def plan(self, bank, n, top):
        key = (bank, n, top)
        if not self.handle:
            raise RuntimeError("CPU pool closed")
        ptr = self.cache.get(key)
        if not ptr:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up before capture")
            a, b = bank.host
            ptr = self.lib.pr_cpu_plan(
                self.handle, a.ctypes.data, b.ctypes.data, bank.route.ctypes.data, n, top
            )
            if not ptr:
                raise RuntimeError("cannot create expert plan")
            self.cache[key] = ptr
        return ptr

    def stats(self):
        if not self.handle:
            raise RuntimeError("CPU pool closed")
        return {
            key: self.lib.pr_cpu_stat(self.handle, i)
            for i, key in enumerate(("calls", "cold", "bind_errors"))
        }

    def close(self):
        if self.handle:
            with torch.cuda.device(self.dev):
                torch.cuda.synchronize(self.dev)
                for p in self.cache.values():
                    self.lib.pr_cpu_release(p)
                self.lib.pr_cpu_destroy(self.handle)
            self.handle = None
            self.cache.clear()
