"""Small startup probes for the native adapter. Only run outside serving."""

import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from sonata import Link

MIB = 1 << 20


def _time(stream, operation, repeat=16):
    # The same cross-stream event dependency used by Relay participates
    # in graph capture. The measured interval includes the return trip.
    with torch.cuda.device(stream.device), torch.cuda.stream(stream):
        for _ in range(3):
            operation()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(repeat):
                operation()
        samples = []
        graph.replay()
        for _ in range(7):
            before = torch.cuda.Event(enable_timing=True)
            after = torch.cuda.Event(enable_timing=True)
            before.record()
            graph.replay()
            after.record()
            after.synchronize()
            samples.append(before.elapsed_time(after) * 1e6 / repeat)
    return max(1, round(statistics.median(samples)))


def _rates(ordinal):
    stream = torch.cuda.Stream(device=ordinal)
    with torch.cuda.stream(stream):
        size = 64 * MIB
        x = torch.ones(size, device=ordinal, dtype=torch.uint8)
        y = torch.empty_like(x)
        ns = _time(stream, lambda: y.copy_(x), 3)
        # A copy issues both a read and a write. Report total traffic.
        local = 2 * size * 10**9 // ns
        host = torch.empty(8 * MIB, pin_memory=True, dtype=torch.uint8)
        large = host.numel()
        small = 4096

        def copy(n):
            return _time(stream, lambda: y[:n].copy_(host[:n], non_blocking=True), 8)

        t1, t2 = copy(small), copy(large)
        # A noisy slope should not imply infinite available bandwidth.
        rate = (large - small) * 10**9 // (t2 - t1) if t2 > t1 else large * 10**9 // t2
        return local, max(0, t1 - small * 10**9 // rate), rate


def _roundtrip(a, b, n, m):
    send = torch.cuda.Stream(device=a)
    recv = torch.cuda.Stream(device=b)
    x = torch.empty(n, device=a, dtype=torch.uint8)
    y = torch.empty(m, device=a, dtype=torch.uint8)
    src = torch.empty(n, device=b, dtype=torch.uint8)
    dst = torch.empty(m, device=b, dtype=torch.uint8)
    up = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    down = torch.empty(m, dtype=torch.uint8, pin_memory=True)

    def run():
        up.copy_(x, non_blocking=True)
        recv.wait_stream(send)
        with torch.cuda.stream(recv):
            src.copy_(up, non_blocking=True)
            down.copy_(dst, non_blocking=True)
        send.wait_stream(recv)
        y.copy_(down, non_blocking=True)

    return _time(send, run)


def _host_rate(cpus):
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpus[0]})
    a = np.ones(32 * MIB, dtype=np.uint8)
    b = np.empty_like(a)
    np.copyto(b, a)
    times = []
    for _ in range(5):
        start = time.perf_counter_ns()
        np.copyto(b, a)
        times.append(time.perf_counter_ns() - start)
    return 2 * a.nbytes * 10**9 // statistics.median(times)


def measure(topology, shape, batch, remote=True):
    """Return traffic rates and small-message costs in measured directions.

    A CPU copy is a single-lane bandwidth proxy. Host-to-device measurements
    use the default host allocator and are shared across NUMA domains. The
    measured relay time takes precedence over linear link interpolation.
    """
    rates, links, paths = {}, {}, {}
    # Only the short-lived measurement thread changes affinity.
    with ThreadPoolExecutor(1) as pool:
        for name, cpus in topology.lanes.items():
            rates[name] = pool.submit(_host_rate, cpus).result()
    for name, i in topology.ordinals.items():
        with torch.cuda.device(i):
            rate, setup, staging = _rates(i)
            rates[name] = rate
            for home in topology.lanes:
                links[home, name] = Link(home, name, setup, staging, "host")
    if remote:
        for a, i in topology.ordinals.items():
            for b, j in topology.ordinals.items():
                if i == j:
                    continue
                for mode, n in (("early", shape.in_bytes), ("late", shape.reduced_bytes)):
                    paths[a, b, mode] = _roundtrip(i, j, batch * n, batch * shape.out_bytes)
                # Fallback only. Both directions of a relay were probed above.
                ns = paths[a, b, "early"]
                rate = batch * (shape.in_bytes + shape.out_bytes) * 10**9 // ns
                links[a, b] = Link(a, b, 0, rate, "host")
    torch.cuda.empty_cache()
    return rates, links, paths
