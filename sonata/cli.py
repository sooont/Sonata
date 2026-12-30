"""Command line front end for Sonata inference and scheduling."""

import argparse
import json
import sys
import tempfile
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


def dual_ada(root, temp):
    """Measured Nano setup on two 16 GiB Ada GPUs. Never selected automatically."""
    data = root / "data"
    times = json.loads((data / "cold_timings.json").read_bytes())
    if len(times) != 2:
        raise ValueError("expected one timing curve per device")
    opts = [
        "--slots",
        "4",
        "--capacity",
        "16384",
        "--resources",
        "early",
        "--lanes",
        "--wide-rows",
        "--fused",
        "--dense-bits",
        "4",
        "--shortlist",
        "128",
        "--join-ms",
        "3",
        "--hot",
        "4096",
        "--cap",
        "256",
        "--reasoning-budget",
        "256",
        "--overlap-io",
        "--prompt-window",
        "96",
        "--prefix-checkpoints",
        "2",
        "--remember",
        "--merge-gaps",
        "--offload",
        "512",
        "--phase-offload",
        "--skip-pad-experts",
        "--overlap-prompts",
        "--stream-prompts",
        "--skip-idle-experts",
    ]
    opts.extend(("--profile", str(data / "route_joint.json")))
    for i, values in enumerate(times):
        path = temp / f"timing{i}.json"
        path.write_text(json.dumps(values), encoding="ascii")
        opts.extend(("--cold-timing", str(path)))
    return opts


def main(argv=None):
    p = argparse.ArgumentParser(prog="sonata", description=__doc__)
    p.add_argument(
        "command",
        choices=(
            "models",
            "fit",
            "fetch",
            "chat",
            "doctor",
            "generate",
            "forecast",
            "embed",
            "transcribe",
            "speak",
            "score",
            "inspect",
            "demo",
            "plan",
            "calibrate",
            "bench",
            "serve",
            "serve-text",
        ),
    )
    args = list(sys.argv[1:] if argv is None else argv)
    command = p.parse_args(args[:1]).command
    rest = args[1:]
    if command == "score":
        try:
            from .shield import main as score

            return score(rest)
        except ModuleNotFoundError as e:
            p.error(f"Missing {e.name}. Install sonata-inference[chat].")
    if command == "speak":
        try:
            from .synthesis import main as speak

            return speak(rest)
        except ModuleNotFoundError as e:
            p.error(f"Missing {e.name}. Install sonata-inference[audio].")
    if command == "transcribe":
        try:
            from .speech import main as transcribe

            return transcribe(rest)
        except ModuleNotFoundError as e:
            p.error(f"Missing {e.name}. Install sonata-inference[audio].")
    if command == "embed":
        try:
            from .embed import main as embed

            return embed(rest)
        except ModuleNotFoundError as e:
            p.error(f"Missing {e.name}. Install sonata-inference[embed].")
    if command == "forecast":
        try:
            from .forecast import main as forecast

            return forecast(rest)
        except ModuleNotFoundError as e:
            p.error(f"Missing {e.name}. Install sonata-inference[text].")
    if command == "fit":
        from .fit import main as fit

        return fit(rest)
    if command == "fetch":
        from .fetch import main as fetch

        return fetch(rest)
    if command == "chat":
        from .client import main as chat

        return chat(rest)
    if command == "serve-text":
        from .service import main as serve_text

        return serve_text(rest)
    if command in ("doctor", "models", "generate"):
        from .local import invoke as local_command

        return local_command(command, rest)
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
    if command == "serve":
        from .service import key_file

        probe = argparse.ArgumentParser(add_help=False)
        probe.add_argument(
            "--preset",
            choices=["dual-ada"],
            help="Nano settings measured on two 16 GiB RTX 4080 SUPERs",
        )
        p.add_argument(
            "--preset",
            choices=["dual-ada"],
            help="use measured four-slot settings for two 16 GiB RTX 4080 SUPERs",
        )
        preset = probe.parse_known_args(rest)[0].preset
        with tempfile.TemporaryDirectory() as tmp:
            if preset:
                import serve

                rest = dual_ada(Path(serve.__file__).parent, Path(tmp)) + rest
            options = p.parse_args(rest)
            key_file(options.key_file)
            invoke(options)
    else:
        invoke(p.parse_args(rest))
