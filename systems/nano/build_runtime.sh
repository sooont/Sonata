#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# -ne 2 || ! -d "$1/ggml/src" || -e "$2" || -L "$2" ]]; then
    echo "usage: bash build_runtime.sh LLAMA_SRC NEW_LIBRARY" >&2
    exit 2
fi
: "${CUDA_ARCH:?provide a target SM, e.g. 89 for Ada}"
: "${NVCC:=nvcc}"
: "${CUDAHOSTCXX:=g++}"
: "${CUDA_HOME:=$(dirname "$(dirname "$(readlink -f "$(command -v "$NVCC")")")")}"
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/host.o"; rmdir -- "$tmp"' EXIT
"${CUDAHOSTCXX}" -std=c++17 -O3 -fPIC -pthread -fno-math-errno -mfma -mf16c -mavx2 \
    -I"$CUDA_HOME/include" -I"$1/ggml/src" -c "$here/cpu_experts.cpp" -o "$tmp/host.o"
"${NVCC}" -O3 -std=c++17 "-arch=sm_${CUDA_ARCH}" "-ccbin=$CUDAHOSTCXX" \
    -Xcompiler=-fPIC,-pthread --shared -I"$1/ggml/src" "$here/experts.cu" \
    "$here/trunk.cu" "$here/history.cu" "$here/fusion.cu" "$tmp/host.o" -o "$2"
