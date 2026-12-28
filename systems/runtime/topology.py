"""Discover Linux resources visible to this process and partition a single host.

A core is one runnable SMT sibling. A GPU ordinal is relative to this process,
not nvidia-smi. The planner also accepts a plain inventory for offline tests.
"""

from __future__ import annotations

import ctypes as ct
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

SYS = Path("/sys/devices/system")


def cpulist(text: str) -> set[int]:
    cpus = set()
    for piece in text.strip().split(","):
        if not re.fullmatch(r"[0-9]+(-[0-9]+)?", piece):
            raise ValueError("invalid Linux CPU list")
        start, _, end = piece.partition("-")
        if end and int(end) < int(start):
            raise ValueError("descending CPU range")
        cpus.update(range(int(start), int(end or start) + 1))
    return cpus


@dataclass(frozen=True)
class Core:
    cpu: int
    socket: int
    node: int
    llc: int


@dataclass(frozen=True)
class GPU:
    index: int
    selector: str
    node: int | None
    name: str
    memory_mib: int


@dataclass(frozen=True)
class Host:
    cores: tuple[Core, ...]
    gpus: tuple[GPU, ...]
    limit: int
    distances: dict[tuple[int, int], int]

    def distance(self, source, dest):
        if source == dest:
            return 10
        return self.distances.get((source, dest), 20)


@dataclass(frozen=True)
class Worker:
    cores: tuple[Core, ...]
    devices: tuple[GPU, ...]
    slots: int

    @property
    def cpus(self):
        return tuple(c.cpu for c in self.cores)

    @property
    def nodes(self):
        return sorted({c.node for c in self.cores})


def read(path: Path, fallback: str) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return fallback


def physical_cores(allowed, sysroot=SYS) -> tuple[Core, ...]:
    cores = []
    seen = set()
    for cpu in sorted(allowed):
        folder = sysroot / "cpu" / f"cpu{cpu}"
        top = folder / "topology"
        siblings = cpulist(read(top / "thread_siblings_list", str(cpu)))
        if siblings & seen:
            continue
        seen.update(siblings)
        socket = int(read(top / "physical_package_id", "0"))
        nodes = [int(p.name[4:]) for p in folder.glob("node[0-9]*") if p.name[4:].isdigit()]
        node = min(nodes, default=socket)
        llc = node
        for cache in folder.glob("cache/index*"):
            if read(cache / "level", "") == "3":
                llc = min(cpulist(read(cache / "shared_cpu_list", str(node))))
                break
        cores.append(Core(cpu, socket, node, llc))
    return tuple(cores)


def cpu_limit(count: int, root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    """Honor smaller visible cgroup v2 CPU budgets as well as the affinity mask."""
    limit = count
    folders = [root]
    for line in read(membership, "").splitlines():
        if line.startswith("0::/"):
            for part in Path(line[4:]).parts:
                if part in ("/", ".."):
                    break
                folders.append(folders[-1] / part)
    for folder in folders:
        quota = read(folder / "cpu.max", "").split()
        if len(quota) == 2 and quota[0] != "max":
            limit = min(limit, max(1, int(quota[0]) // int(quota[1])))
    return limit


def discover_gpus() -> tuple[GPU, ...]:
    """Query the CUDA driver without creating contexts or loading model data."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None and mask.strip() in ("", "-1"):
        return ()
    try:
        driver = ct.CDLL("libcuda.so.1")
    except OSError:
        return ()

    def check(rc):
        if rc:
            raise RuntimeError(f"CUDA driver query failed ({rc}), use --gpus none for CPU only")

    status = driver.cuInit(0)
    if status == 100:  # CUDA_ERROR_NO_DEVICE
        return ()
    check(status)
    count = ct.c_int()
    check(driver.cuDeviceGetCount(ct.byref(count)))
    # Preserve parent masks (including UUID and MIG selectors) in child processes.
    selectors = mask.split(",") if mask is not None else list(map(str, range(count.value)))
    if len(selectors) < count.value:
        raise RuntimeError("CUDA mask differs from the driver inventory")
    devices = []
    for index in range(count.value):
        dev, mem = ct.c_int(), ct.c_size_t()
        name, pci = ct.create_string_buffer(256), ct.create_string_buffer(64)
        check(driver.cuDeviceGet(ct.byref(dev), index))
        check(driver.cuDeviceGetName(name, len(name), dev))
        check(driver.cuDeviceGetPCIBusId(pci, len(pci), dev))
        check(driver.cuDeviceTotalMem_v2(ct.byref(mem), dev))
        path = Path("/sys/bus/pci/devices") / pci.value.decode().lower()
        node = int(read(path / "numa_node", "-1"))
        devices.append(
            GPU(
                index,
                selectors[index].strip(),
                node if node >= 0 else None,
                name.value.decode(errors="replace"),
                mem.value // 2**20,
            )
        )
    return tuple(devices)


def discover(with_cuda=True):
    if not hasattr(os, "sched_getaffinity"):
        raise RuntimeError("native hardware discovery requires Linux or WSL2")
    cores = physical_cores(os.sched_getaffinity(0))
    gpus = discover_gpus() if with_cuda else ()
    distances = {}
    nodes = sorted(int(p.name[4:]) for p in (SYS / "node").glob("node[0-9]*") if p.name[4:].isdigit())
    for node in nodes:
        values = read(SYS / f"node/node{node}/distance", "").split()
        distances.update({(node, n): int(v) for n, v in zip(nodes, values)})
    return Host(cores, gpus, cpu_limit(len(cores)), distances)


def select(host, spec):
    if spec == "none":
        return ()
    if spec == "auto":
        return host.gpus
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", spec):
        raise ValueError("--gpus expects auto, none, or a list of visible CUDA ordinals")
    chosen = list(map(int, spec.split(",")))
    by_index = {gpu.index: gpu for gpu in host.gpus}
    if len(set(chosen)) != len(chosen) or not set(chosen) <= by_index.keys():
        raise ValueError("duplicate or invisible GPU index")
    return tuple(by_index[i] for i in chosen)


def spread(cores):
    """Visit one core from each last-level cache before revisiting a cache."""
    queues = defaultdict(list)
    for core in sorted(cores, key=lambda c: c.cpu):
        queues[core.llc].append(core)
    return [
        group[k]
        for k in range(max(map(len, queues.values()), default=0))
        for group in queues.values()
        if k < len(group)
    ]


def divide(total, weights):
    """Integer shares, with at least one unit per worker, then largest remainders."""
    if not weights or min(weights) <= 0 or total < len(weights):
        raise ValueError("each worker needs at least one unit")
    available = total - len(weights)
    scale = sum(weights)
    parts = [divmod(available * weight, scale) for weight in weights]
    counts = [1 + q for q, _ in parts]
    for i in sorted(range(len(parts)), key=lambda i: -parts[i][1])[: total - sum(counts)]:
        counts[i] += 1
    return counts


def plan(
    host: Host, *, gpus="auto", replicas="1", slots=1, threads=None, capacities=None
) -> tuple[Worker, ...]:
    """One or more replicas. Multiple GPUs per replica use backend layer splitting."""
    devices = select(host, gpus)
    if len({c.cpu for c in host.cores}) != len(host.cores):
        raise ValueError("duplicate CPU")
    if len({d.selector for d in devices}) != len(devices):
        raise ValueError("duplicate device")
    budget = min(host.limit, len(host.cores))
    if threads is None:
        threads = budget
    if not 1 <= threads <= budget:
        raise ValueError(f"need 1..{budget} physical cores inside this CPU budget")
    nodes = defaultdict(list)
    for core in host.cores:
        nodes[core.node].append(core)
    if replicas == "auto":
        count = min(slots, threads, len(devices) or len(nodes))
    else:
        count = int(replicas)
    if not 1 <= count <= min(slots, threads):
        raise ValueError("each replica needs a slot and a CPU core")
    if devices and count > len(devices):
        raise ValueError("more replicas than GPUs, select --gpus none for CPU workers")
    if capacities is None:
        capacities = divide(slots, [1] * count)
    if (
        len(capacities) != count
        or any(type(c) is not int or c <= 0 for c in capacities)
        or sum(capacities) != slots
    ):
        raise ValueError("positive worker capacities must sum to --slots")
    sizes = divide(threads, capacities)
    # Explicit device order controls grouping. Auto keeps neighboring PCI nodes together.
    if gpus == "auto":
        devices = sorted(devices, key=lambda d: (d.node is None, d.node, d.index))
    groups = []
    pos = 0
    for length in divide(len(devices), [1] * count) if devices else [0] * count:
        groups.append(tuple(devices[pos : pos + length]))
        pos += length

    available = {node: spread(cores) for node, cores in nodes.items()}
    teams = [[] for _ in groups]

    # Reserve compact teams first. A distant intact team is preferred to an
    # unnecessary cross-NUMA split. Spread CPU-only replicas over memory domains.
    def homes(i):
        return [gpu.node for gpu in groups[i] if gpu.node is not None]

    for i in sorted(range(count), key=lambda k: (not homes(k), -sizes[k], k)):
        need = sizes[i]
        preferred = homes(i)
        while need:

            def score(node, need=need, local=preferred):
                left = len(available[node])
                distance = sum(host.distance(h, node) for h in local)
                return (left < need, distance, -left / len(nodes[node]), -left, node)

            best = min((n for n, cores in available.items() if cores), key=score)
            take = min(need, len(available[best]))
            teams[i].extend(available[best][:take])
            del available[best][:take]
            need -= take
    return tuple(Worker(tuple(team), g, n) for team, g, n in zip(teams, groups, capacities))


def summary(host, workers):
    """Keep device UUIDs, machine names, keys and model paths out of plans."""
    return {
        "sockets": len({c.socket for c in host.cores}),
        "nodes": sorted({c.node for c in host.cores}),
        "physical_cores": len(host.cores),
        "thread_budget": host.limit,
        "devices": [
            {"id": g.index, "name": g.name, "node": g.node, "memory_mib": g.memory_mib}
            for g in host.gpus
        ],
        "workers": [
            {
                "cpus": w.cpus,
                "nodes": w.nodes,
                "slots": w.slots,
                "gpus": [g.index for g in w.devices],
                "mode": ("cpu" if not w.devices else "layer" if len(w.devices) > 1 else "single"),
            }
            for w in workers
        ],
    }
