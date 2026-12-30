"""Compile one bundled CPU projection inside a private temporary directory."""

import ctypes
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def build(fmt):
    """Build only the source distributed in this package, in a private temporary directory."""
    if fmt not in ("fp4", "bf16"):
        raise ValueError("unsupported local CPU projection")
    compiler = shutil.which("g++")
    if not sys.platform.startswith("linux") or not compiler:
        raise ValueError("This CPU kernel needs Linux and g++ with OpenMP")
    source = Path(__file__).with_name(f"cpu_{fmt}.cpp")
    with tempfile.TemporaryDirectory(prefix=f"sonata-{fmt}-") as tmp:
        so = Path(tmp) / f"cpu_{fmt}.so"
        try:
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    "-march=native",
                    "-fopenmp",
                    str(source),
                    "-o",
                    str(so),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            lib = ctypes.CDLL(str(so))
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"failed to compile CPU {fmt} projection: {exc.stderr[-700:]}"
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                "CPU projections need an executable temporary directory and OpenMP"
            ) from exc
    return lib
