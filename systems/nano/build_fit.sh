#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# -ne 2 || ! -d "$1/ggml/src" || -e "$2" ]]; then
    echo "usage: bash build_fit.sh LLAMA_SRC NEW_LIBRARY" >&2
    exit 2
fi
: "${CUDA_ARCH:?set CUDA_ARCH, for example 89 for Ada}"
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
: "${NVCC:=nvcc}"
"${NVCC}" -O3 -std=c++17 "-arch=sm_${CUDA_ARCH}" "-ccbin=${CUDAHOSTCXX:-g++}" \
    -Xcompiler=-fPIC --shared -I"$1/ggml/src" "$here/fit.cu" -o "$2"
