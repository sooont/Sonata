"""Plan or serve a local GGUF using a topology-aware pool of llama-server replicas.

Preview is the default. Use --run for a foreground service, or --direct --run
for a single upstream process on the same inputs without the gateway.
"""

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from pair_server import ROOT, Front
from topology import discover, plan, summary


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--gpus", default="auto", help="auto, none, or ordered visible CUDA IDs, e.g. 2,0"
    )
    p.add_argument(
        "--replicas", default="1", help="1 for one shared model, N or auto for separate copies"
    )
    p.add_argument("--slots", type=int, default=4, help="total concurrent sequences")
    p.add_argument(
        "--capacities", help="slots per replica, e.g. 3,1 (also set --slots and --replicas)"
    )
    p.add_argument("--threads", type=int, help="total physical core budget across all replicas")
    p.add_argument("--ctx-per-slot", type=int, default=4096, help="context per sequence, in tokens")
    p.add_argument("--gpu-layers", default="auto", help="auto, all or a positive layer count")
    p.add_argument("--cpu-moe", action="store_true", help="keep routed expert weights on the host")
    p.add_argument(
        "--flow", action="store_true", help="enable compatible PocketRoute CPU decode extension"
    )
    p.add_argument(
        "--graph-lanes",
        type=int,
        default=0,
        help="DeepSeek V4.1 Flash async CPU queues per GPU replica (1 to 8)",
    )
    p.add_argument("--expert-cache-mib", type=int, help="per-replica GPU budget for routed experts")
    p.add_argument(
        "--graph-check", action="store_true", help="check the first miss per layer and batch"
    )
    p.add_argument("--graph-join", action="store_true", help="use the ordered top-6 CUDA reduction")
    p.add_argument(
        "--queue-ms", type=int, default=0, help="group new large prompts for up to 20 ms"
    )
    p.add_argument("--port", type=int, default=18768, help="loopback front port")
    p.add_argument("--server", type=Path, help="path to a local llama-server binary")
    p.add_argument("--model", type=Path, help="local GGUF, first shard for a split file")
    p.add_argument("--ple", type=Path, help="optional GGUF embedding shard")
    p.add_argument("--alias", default="pocketroute")
    p.add_argument("--key-file", type=Path, help="local key file passed to every worker")
    p.add_argument(
        "--direct", action="store_true", help="single upstream process without routing or flow"
    )
    p.add_argument(
        "--gateway", action="store_true", help="include the gateway even with one replica"
    )
    p.add_argument("--run", action="store_true")
    return p


def make_plan(o, host):
    capacities = list(map(int, o.capacities.split(","))) if o.capacities is not None else None
    workers = plan(
        host,
        gpus=o.gpus,
        replicas=o.replicas,
        slots=o.slots,
        threads=o.threads,
        capacities=capacities,
    )
    if o.direct and (len(workers) != 1 or o.flow or o.queue_ms or o.gateway):
        raise ValueError("--direct requires one worker, no flow and no grouping")
    if o.graph_lanes:
        if o.direct or not 1 <= o.graph_lanes <= 8 or not o.ple:
            raise ValueError("use 1 to 8 graph lanes and --ple with the DeepSeek build")
        if any(len(w.devices) != 1 or len(w.cpus) < o.graph_lanes or w.slots > 8 for w in workers):
            raise ValueError(
                "graph lanes require one GPU, at least one core per lane and up to 8 slots per replica"
            )
        if not o.expert_cache_mib or not 1 <= o.expert_cache_mib < 2**31:
            raise ValueError("choose --expert-cache-mib within the available GPU memory")
        if o.gpu_layers not in ("41", "all", "auto"):
            raise ValueError("the expert graph needs all DeepSeek layers offloaded")
    elif o.expert_cache_mib is not None or o.graph_check or o.graph_join:
        raise ValueError("--expert-cache-mib, --graph-check and --graph-join need --graph-lanes")
    if not 1 <= o.port <= 65535 or not 0 <= o.queue_ms <= 20:
        raise ValueError("invalid port or grouping delay")
    if (
        o.ctx_per_slot < 256
        or o.ctx_per_slot % 256 != 0
        or max(w.slots for w in workers) * o.ctx_per_slot > 2**31 - 1
    ):
        raise ValueError("use a positive multiple of 256 for --ctx-per-slot within backend limits")
    if o.gpu_layers not in ("auto", "all") and not (
        o.gpu_layers.isdecimal() and 0 < int(o.gpu_layers) < 2**31
    ):
        raise ValueError("expected --gpu-layers auto, all, or a positive integer")
    if o.gpu_layers != "auto" and not workers[0].devices:
        raise ValueError("explicit --gpu-layers requires a visible GPU")
    if not o.alias or o.alias.startswith("-"):
        raise ValueError("invalid model alias")
    return workers


def validate(o):
    if not o.server or not o.server.is_file() or not os.access(o.server, os.X_OK):
        raise ValueError("--server must be a local executable")
    if not o.model or not o.model.is_file() or (o.ple and not o.ple.is_file()):
        raise ValueError("check --model and any --ple shard")
    if not o.key_file or not o.key_file.is_file():
        raise ValueError("missing --key-file")
    with o.key_file.open("rb") as f:
        if not any(line.strip() and not line.startswith(b"#") for line in f):
            raise ValueError("key file has no active keys")
    if not shutil.which("taskset"):
        raise ValueError("taskset from util-linux is required")
    if o.flow or o.graph_lanes:
        library = o.server.resolve().parent / "libggml-cpu.so"
        if not library.is_file() or not shutil.which("nm"):
            raise ValueError("--flow requires the PocketRoute CPU build and nm")
        symbols = subprocess.check_output(["nm", "-D", str(library)], timeout=15)
        if b" T pr_decode_begin\n" not in symbols:
            raise ValueError("this backend does not provide PocketRoute CPU flow")
    if o.graph_lanes:
        folder = o.server.resolve().parent
        model_lib = folder / "libllama.so"
        if not model_lib.is_file() or b"PR_GRAPH_LANES" not in model_lib.read_bytes():
            raise ValueError("this backend needs PR_LIVE_BUILD=1")
        if not (folder / "pref.rank").is_file():
            raise ValueError("copy the matching pref.rank into the server directory")


def base_environment():
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("LLAMA_ARG_", "DS4_", "PR_HOST_", "PR_GRAPH_", "PR_COPY_", "OMP_", "GOMP_")
        )
        and k not in {"LLAMA_API_KEY", "DS_SAMPLE_CPUS", "KMP_AFFINITY"}
    }


def inventory(gpus, server=None):
    host = discover(with_cuda=gpus != "none")
    if gpus == "auto" and host.gpus and server:
        # Driver visibility alone is insufficient on hosts with a CPU-only binary.
        available = subprocess.check_output(
            [str(server.resolve()), "--list-devices"], env=base_environment(), text=True, timeout=30
        )
        if "Available devices:" not in available:
            raise ValueError("cannot identify backend devices, set --gpus explicitly")
        ordinals = set(map(int, re.findall(r"^\s+CUDA([0-9]+):", available, re.MULTILINE)))
        if not ordinals:
            print("No CUDA devices in this backend. Using CPU only.", file=sys.stderr)
            return replace(host, gpus=())
        if ordinals != {d.index for d in host.gpus}:
            raise ValueError("inconsistent CUDA inventory, set --gpus explicitly")
    return host


def command(o, worker, port):
    """An explicit device list prevents silent fallback for requested GPU workers."""
    env = base_environment()
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(d.selector for d in worker.devices),
        OMP_NUM_THREADS=str(len(worker.cores)),
        OMP_DYNAMIC="FALSE",
        OMP_PROC_BIND="close",
        OMP_PLACES=",".join(f"{{{cpu}}}" for cpu in worker.cpus),
    )
    if o.flow or o.graph_lanes:
        env.update(PR_HOST_FLOW="1", DS4_OVERLAP="1")
    if o.graph_lanes:
        env.update(
            PR_GRAPH_LANES=str(o.graph_lanes),
            PR_GRAPH_CPUS=",".join(map(str, worker.cpus)),
            PR_GRAPH_CHECK=str(int(o.graph_check)),
            PR_GRAPH_JOIN=str(int(o.graph_join)),
            PR_GRAPH_RANKS=str(o.server.resolve().parent / "pref.rank"),
            DS4_PLACEMENT="rank",
            DS4_FIXED="ticket",
            DS4_HOST_MAX="128",
            DS4_ACT="1",
            GGML_OP_OFFLOAD_MIN_BATCH="65535",
        )
    devices = ",".join(f"CUDA{i}" for i in range(len(worker.devices)))
    args = [
        "taskset",
        "--cpu-list",
        ",".join(map(str, worker.cpus)),
        str(o.server.resolve()),
        "--host",
        ROOT,
        "--port",
        str(port),
        "--offline",
        "--no-ui",
        "--no-agent",
        "--no-mmproj",
        "--api-key-file",
        str(o.key_file.resolve()),
        "--slots",
        "--model",
        str(o.model.resolve()),
        "--alias",
        o.alias,
        "--reasoning",
        "off",
        "--jinja",
        "--cache-ram",
        "0",
        "--cont-batching",
        "--no-kv-unified",
        "--no-context-shift",
        "-np",
        str(worker.slots),
        "-c",
        str(o.ctx_per_slot * worker.slots),
        "-t",
        str(len(worker.cores)),
        "-tb",
        str(len(worker.cores)),
        "--threads-http",
        str(max(4, worker.slots + 2)),
        "--device",
        devices or "none",
        "--split-mode",
        "layer" if len(worker.devices) > 1 else "none",
        "-ngl",
        o.gpu_layers if devices else "0",
        "--verbosity",
        "2",
    ]
    if o.ple:
        args.extend(["--ple", str(o.ple.resolve())])
    if o.graph_lanes:
        args[args.index("-ngl") + 1] = "41"
        args.extend(
            [
                "--fit",
                "off",
                "--no-repack",
                "--no-op-offload",
                "-fa",
                "on",
                "-b",
                "256",
                "-ub",
                "128",
                "-ot",
                r"blk\.([0-9]+)\.ffn_(gate|up|down)_exps\.weight=CPU",
                "--moe-cache-mib",
                str(o.expert_cache_mib),
                "--moe-cache-cpu-share",
                "1",
            ]
        )
    elif o.cpu_moe:
        args.append("--cpu-moe")
    return args, env


def needs_gateway(o, workers):
    return len(workers) > 1 or o.gateway


def serve(o, workers):
    validate(o)
    if not needs_gateway(o, workers):
        args, env = command(o, workers[0], o.port)
        os.execvpe(args[0], args, env)
    children = []
    with contextlib.ExitStack() as stack:
        # Reserve the front first so an ephemeral worker cannot take its port.
        reservation = stack.enter_context(socket.socket())
        reservation.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        reservation.bind((ROOT, o.port))
        sockets = []
        for _ in workers:
            s = stack.enter_context(socket.socket())
            s.bind((ROOT, 0))
            sockets.append(s)
        ports = [s.getsockname()[1] for s in sockets]
        reservation.close()
        front = stack.enter_context(
            Front((ROOT, o.port), ports, [w.slots for w in workers], o.queue_ms)
        )

        def stop(*_):
            front.stop.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            previous = signal.signal(sig, stop)
            stack.callback(signal.signal, sig, previous)
        front.timeout = 0.2
        try:
            for i, w in enumerate(workers):
                if front.stop.is_set():
                    return
                args, env = command(o, w, ports[i])
                sockets[i].close()
                children.append(subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL))
            while not front.stop.is_set():
                for i, child in enumerate(children):
                    if child.poll() is not None:
                        raise RuntimeError(f"worker {i} exited with status {child.returncode}")
                front.handle_request()
        finally:
            front.stop.set()
            for child in children:
                if child.poll() is None:
                    child.terminate()
            deadline = time.monotonic() + 30
            for child in children:
                try:
                    child.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def main():
    p = parser()
    o = p.parse_args()
    try:
        host = inventory(o.gpus, o.server if o.run else None)
        workers = make_plan(o, host)
        info = summary(host, workers)
        info.update(
            context_per_slot=o.ctx_per_slot, direct=not needs_gateway(o, workers), preview=not o.run
        )
        print(json.dumps(info, indent=2), flush=True)
        if o.run:
            serve(o, workers)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
