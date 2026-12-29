"""Command line front end for the scheduler and its first model adapter."""

import argparse
import json
import sys
from pathlib import Path

from .flow import ThreadQueue, parallel_paths
from .hardware import discover


def _native():
    base = Path(__file__).resolve().parent
    for root in (base / "nano", base.parent / "systems" / "nano", base.parent):
        if (root / "core_plan.py").is_file() and (root / "bench_native.py").is_file():
            sys.path.insert(0, str(root))
            return
    raise RuntimeError("the native adapter was not installed")


def demo():
    # A two-output linear transform plus a residual path. Keep all
    # dependencies, including the final reduction, in the executable DAG.
    graph = parallel_paths()
    with ThreadQueue("base") as base, ThreadQueue("side") as side:
        ops = {
            "input": lambda x: x,
            "branch": lambda z, x: (z[1], z[0]),
            "trunk": lambda z, x: (2 * z[0] - z[1], z[0] + 3 * z[1]),
            "merge": lambda a, b, x: [i + j for i, j in zip(a, b, strict=True)],
        }
        program = graph.bind({"main": base, "side": side}, ops)
        values = [(2, 3), (-1, 5), (1, 0), (9, 5)]
        pending = [program.submit(x) for x in values]
        outputs = [future.result() for future in pending]
        if outputs != [[2 * x, 2 * x + 3 * y] for x, y in values]:
            raise RuntimeError("unexpected output")
        return {"tasks": [t.key for t in graph.order], "inputs": values, "outputs": outputs}


def main(argv=None):
    p = argparse.ArgumentParser(prog="sonata", description=__doc__)
    p.add_argument("command", choices=("inspect", "demo", "plan", "calibrate", "bench", "serve"))
    args = list(sys.argv[1:] if argv is None else argv)
    command = p.parse_args(args[:1]).command
    rest = args[1:]
    if command in ("inspect", "demo"):
        opt = argparse.ArgumentParser(prog=f"sonata {command}")
        if command == "inspect":
            opt.add_argument("--host-only", action="store_true")
        o = opt.parse_args(rest)
        data = discover(accelerators=not o.host_only).describe() if command == "inspect" else demo()
        print(json.dumps(data, indent=2))
        return
    _native()
    if command == "calibrate":
        from calibrate import main as calibrate

        calibrate(rest)
        return
    try:
        if command == "plan":
            from core_plan import plan_command

            plan_command(rest)
            return
        if command == "bench":
            from bench_native import main as invoke
            from bench_native import parser
        else:
            from serve import parser
            from serve import serve as invoke
    except ModuleNotFoundError as e:
        raise SystemExit(
            f"Native runtime dependency missing ({e.name}). See the Nano guide."
        ) from e
    p = parser()
    p.prog = f"sonata {command}"
    p.set_defaults(resources="auto", dense_bits=4, fused=True)
    invoke(p.parse_args(rest))
