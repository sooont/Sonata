"""Translate host affinity, NUMA domains and visible accelerators into cores.

These bindings stay outside the placement and graph libraries. Discovery
does not require torch on a host without an accelerator backend.
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .cores import Core


@dataclass(frozen=True)
class Topology:
    cores: tuple[Core, ...]
    lanes: dict[str, tuple[int, ...]]
    ordinals: dict[str, int]

    def describe(self):
        return [
            {
                "name": c.name,
                "width": c.width,
                "domain": c.domain,
                "available_bytes": c.capacity,
                "capabilities": sorted(c.capabilities),
            }
            for c in self.cores
        ]


def cpulist(text):
    result = set()
    for part in text.strip().split(","):
        if not part:
            continue
        start, _, stop = part.partition("-")
        a, b = int(start), int(stop or start)
        if not 0 <= a <= b:
            raise ValueError("invalid CPU range")
        result.update(range(a, b + 1))
    return result


def _read(path):
    try:
        return path.read_text(encoding="ascii").strip()
    except OSError:
        return ""


def _host_budget():
    text = _read(Path("/proc/meminfo"))
    available = re.search(r"^MemAvailable:\s+(\d+)", text, re.MULTILINE)
    if available:
        value = int(available[1]) * 1024
        # When inside a v2 container, a machine-wide estimate can be too large.
        root = Path("/sys/fs/cgroup")
        limit, usage = (_read(root / x) for x in ("memory.max", "memory.current"))
        if limit.isnumeric() and usage.isnumeric():
            stats = dict(x.split() for x in _read(root / "memory.stat").splitlines())
            reclaim = int(stats.get("inactive_file", 0))
            value = min(value, max(0, int(limit) - int(usage) + reclaim))
        return value
    if sys.platform == "win32":
        # MEMORYSTATUSEX starts with two DWORDs, then seven 64-bit fields.
        data = (ctypes.c_uint64 * 8)()
        data[0] = ctypes.sizeof(data)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
            return data[2]
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return 0


def host_groups(allowed, root=Path("/sys/devices/system")):
    """One lane per physical core if sysfs has that information."""
    allowed = set(allowed)
    if not allowed:
        raise ValueError("empty affinity")
    groups = []
    for node in sorted((root / "node").glob("node[0-9]*")):
        group = allowed & cpulist(_read(node / "cpulist"))
        if group:
            groups.append((int(node.name[4:]), group))
            allowed -= group
    if allowed:
        groups.append((None, allowed))
    for domain, ids in groups:
        chosen = []
        for i in sorted(ids):
            topo = root / "cpu" / f"cpu{i}" / "topology"
            siblings = cpulist(_read(topo / "thread_siblings_list")) & ids
            if not siblings or min(siblings) == i:
                chosen.append(i)
        yield domain, tuple(chosen)


def _locality(ordinal):
    if sys.platform != "linux":
        return None
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        handle = ctypes.c_int()
        address = ctypes.create_string_buffer(48)
        if (
            lib.cuInit(0)
            or lib.cuDeviceGet(ctypes.byref(handle), ordinal)
            or lib.cuDeviceGetPCIBusId(address, len(address), handle)
        ):
            return None
        device = address.value.decode("ascii").lower()
        text = _read(Path("/sys/bus/pci/devices") / device / "numa_node")
        return int(text) if text.isnumeric() else None
    except (OSError, AttributeError):
        return None


def discover(devices=None, *, accelerators=True):
    """Only expose implementations provided by the current adapters."""
    affinity = getattr(os, "sched_getaffinity", None)
    ids = affinity(0) if affinity else range(os.cpu_count() or 1)
    budget = _host_budget()
    groups = list(host_groups(ids))
    width = sum(len(cpus) for _, cpus in groups)
    cores, lanes, ordinals = [], {}, {}
    for domain, cpus in groups:
        name = f"core{len(cores)}"
        lanes[name] = cpus
        caps = frozenset(("auxiliary", "history", "lookup"))
        cores.append(Core(name, caps, budget * len(cpus) // width, domain, len(cpus)))
    if accelerators:
        try:
            import torch
        except ImportError:
            torch = None
        count = 0 if torch is None else torch.cuda.device_count()
        visible = list(range(count) if devices is None else devices)
        if len(set(visible)) != len(visible) or any(not 0 <= i < count for i in visible):
            raise ValueError("unavailable device or duplicate ordinal")
        for i in visible:
            name = f"core{len(cores)}"
            ordinals[name] = i
            free, _ = torch.cuda.mem_get_info(i)
            caps = frozenset(("trunk", "merge", "select", "bank"))
            cores.append(Core(name, caps, int(free), _locality(i)))
    return Topology(tuple(cores), lanes, ordinals)
