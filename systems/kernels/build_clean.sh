#!/usr/bin/env bash
# Rebuild a pinned llama.cpp backend with PocketRoute's decode operator.
set -euo pipefail
umask 077
test "$#" -eq 4 || { echo "Usage: bash build_clean.sh archive.tar.gz DIR patch manifest.json" >&2; exit 2; }
archive=$(realpath "$1")
dest=$(realpath -m "$2")
patch=$(realpath "$3")
manifest=$(realpath "$4")
stock=${PR_UPSTREAM:-0}
live=${PR_LIVE_BUILD:-0}
poll=${PR_POLL_BUILD:-0}
if [[ "$poll" != 0 && ("$poll" != 1 || "$live" != 1) ]]; then
    echo 'PR_POLL_BUILD=1 requires PR_LIVE_BUILD=1.' >&2
    exit 2
fi
base=${PR_BASE_ONLY:-0}
if [[ ! "$stock$live$base" =~ ^(000|100|010|001)$ ]]; then
    echo 'Set at most one of PR_UPSTREAM=1, PR_LIVE_BUILD=1 and PR_BASE_ONLY=1.' >&2
    exit 2
fi
test ! -e "$dest" && test ! -L "$dest" || { echo 'A new output directory is required.' >&2; exit 2; }
tree=$(cd "$(dirname "$0")" && pwd)
python3 -B "$tree/verify_source.py" "$archive" "$patch" "$manifest"
mkdir "$dest"
mkdir "$dest/src"
tar -xzf "$archive" --strip-components=1 --no-same-owner -C "$dest/src"
if [[ "$stock" == 0 ]]; then
(
    cd "$dest/src"
    git apply --check "$patch"
    git apply --whitespace=nowarn "$patch"
    python3 -B - "$manifest" <<'PY'
from pathlib import Path
import hashlib,json,sys
m=json.loads(Path(sys.argv[1]).read_text())
for unit,pair in m['units'].items():
    if hashlib.sha256(Path(unit).read_bytes()).hexdigest()!=pair['to_sha256']:
        raise RuntimeError("unexpected source after patch "+unit)
print('Verified',len(m['units']),'modified translation units')
PY
)
if [[ "$base" == 0 ]]; then
    python3 -B "$tree/install_flow.py" "$dest/src"
    if [[ "$live" == 1 ]]; then
        python3 -B "$tree/install_live.py" "$dest/src"
        if [[ "$poll" == 1 ]]; then
            python3 -B "$tree/install_poll.py" "$dest/src"
        fi
    fi
fi
fi
if [[ ${PR_PREPARE_ONLY:-0} == 1 ]]; then
    echo "Sources ready in $dest/src"
    exit 0
fi
cmake -S "$dest/src" -B "$dest/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_CUDA=ON -DGGML_OPENMP=ON -DGGML_NATIVE=ON \
    -DGGML_CCACHE=OFF -DGGML_BACKEND_DL=OFF -DGGML_CUDA_GRAPHS=ON \
    '-DGGML_CUDA_FA_QUANTS=f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1' \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_UI_HUGGING_FACE=OFF \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=ON
cmake --build "$dest/build" --target llama-server --parallel "${JOBS:-4}"
test -x "$dest/build/bin/llama-server"
cp "$tree/../runtime/pair_server.py" "$tree/../placement/pref.rank" "$dest/build/bin/"
if [[ "$stock$base" == 00 ]]; then
    nm -D "$dest/build/bin/libggml-cpu.so" | grep ' T pr_decode_begin$' >/dev/null
fi
if [[ "$live" == 1 ]]; then
    grep -a 'PR_GRAPH_LANES' "$dest/build/bin/libllama.so" >/dev/null
    grep -a 'ggml_internal_pr_join' "$dest/build/bin/libggml-cuda.so" >/dev/null
    if [[ "$poll" == 1 ]]; then
        grep -a 'PR_GRAPH_POLL' "$dest/build/bin/libggml-cuda.so" >/dev/null
    fi
fi
echo "Ready in $dest/build/bin"
