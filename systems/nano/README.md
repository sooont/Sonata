# Mistral 5 Nano Preview on PocketRoute

This is an experimental single-host **text** engine for the specific [Mistral snapshot](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18) in [source.json](source.json). It includes a native weight reader, an offline CUDA quantizer, a PyTorch graph with C++ and CUDA kernels, request slots, and an authenticated loopback worker. The code targets Linux x86-64, AVX2, FMA, F16C and NVIDIA CUDA. Vision, multi-token prediction, tools, model training and arbitrary architectures are outside this path. [中文指南](guide.zh.md)

The native forward pass uses no llama.cpp model context or graph. It reuses the upstream IQ2_XXS grid and sign table at build time. The fitter and numerical tests use ggml as a reference. The optional GGUF exporter uses the pinned upstream converter and chat template. The weights, tokenizer and third-party code retain their own licenses. Get the weights from [Mistral](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and read the [model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). No weight files or keys are shipped here.

## Reproduce the input and build

Run from the repository root in a private working directory on a machine with sufficient RAM, disk and GPU memory. The example uses two Ada GPUs, CUDA 12.5, a compatible host compiler, Python 3.10+ with NumPy and a CUDA-enabled PyTorch, and mistral-common 1.13.1. Choose your own device allocation. The native path needs room for the weights, workspaces, captured graphs and request state. Use a small batch initially. The optional converter needs the dependencies of its pinned source tree.

~~~bash
set -euo pipefail
umask 077
kit="$PWD/systems/nano"
base="$PWD/working/nano"
mkdir -p "$base"
cd "$base"
git clone https://github.com/ggml-org/llama.cpp llama.cpp
git -C llama.cpp checkout --detach 525dba5653262812d0a607e9ef1d81a9c74a2fee
src="$base/llama.cpp"
export CUDA_ARCH=89
cmake -S "$src" -B "$src/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build "$src/build" --target llama-server --parallel 4
bin="$src/build/bin"
export LD_LIBRARY_PATH="$bin:${LD_LIBRARY_PATH:-}"
bash "$kit/build_fit.sh" "$src" "$base/libfit.so"
bash "$kit/build_runtime.sh" "$src" "$base/libruntime.so"
python3 -B "$kit/test_nano.py"
python3 -B "$kit/verify_native.py" ./libruntime.so --device 0
~~~

With huggingface_hub installed and access to the model, download only the pinned files. The release uses **native packed MXFP4 experts** and BF16/FP32 tensors. Expanding the expert bytes into 16-bit floats does not recover any pre-quantization weights.

~~~bash
python3 - "$kit/source.json" <<'PY'
import json, sys
from huggingface_hub import snapshot_download
with open(sys.argv[1], encoding="utf8") as f:
    spec = json.load(f)
snapshot_download(repo_id=spec["repo"], revision=spec["revision"],
                  allow_patterns=list(spec["files"]), local_dir="original")
PY
python3 -B "$kit/source.py" original --output audit.json
python3 -B "$kit/pack.py" original archive --library ./libfit.so --ggml "$bin/libggml-base.so"
python3 -B "$kit/checkmoe.py" archive --library ./libruntime.so --ggml "$bin/libggml-base.so"
python3 -B "$kit/measure.py" original error.json --library ./libfit.so --ggml "$bin/libggml-base.so" --samples 8 --stride 8
~~~

Output paths for reports and libraries must be new. Packing can resume from complete projections. An interrupted projection is left as a partial file. Verify the input, move the incomplete projection out of the archive, then rerun. Never mix fits with different parameters in one directory. The default fit uses two unweighted alternations, a blend of 0.75, and three weighted refinement passes. The measurement compares reconstruction and random-vector products to an IQ2_XXS fit with uniform external importance. These metrics cannot establish language quality.

## Execute and measure

The native runner partitions 40 blocks into contiguous stages. Set `--devices 0,1` for two visible devices, `--devices 0` for a sufficiently large single device, or a longer list if available. The default cuts balance block counts. `--cuts 20` sets an explicit boundary for two devices. These choices are not an automatic fit guarantee.

~~~bash
python3 -B "$kit/bench_native.py" original archive ./libruntime.so resident.json --devices 0,1 --steps 128 --trials 3
python3 -B "$kit/bench_native.py" original archive ./libruntime.so peer.json --devices 0,1 --relay --steps 128 --trials 3
python3 -B "$kit/bench_native.py" original archive ./libruntime.so profile-run.json --devices 0,1 --kind fresh --collect counts.json --trials 1
python3 -B "$kit/bench_native.py" original archive ./libruntime.so staged.json --devices 0,1 --kind chat --profile counts.json --keep 496 --mapped --hot 512
~~~

* **Resident** keeps the packed routed matrices on the stage GPU. `--serial` disables the separate expert stream. `--eager` disables CUDA Graph replay.
* **Relay** puts each stage’s routed matrices on the next device in the list. Attention and the shared FFN run on the origin. A pinned buffer carries the 768-dimensional activation, ten ids and ten coefficients to the peer and a 768-dimensional result back. No CUDA peer access is required. Select at least two devices.
* **Host calculation** uses the profile to choose which experts stay resident. Pass `--profile counts.json --keep 496` with one `--cores` list of allowed, distinct logical CPUs per device. For example, `--cores 0,2,4,6 --cores 1,3,5,7` is valid only if it matches your allocation. Check `lscpu -e` and `nvidia-smi topo -m`. The worker pool reads cold weights from file-backed CPU mappings. CPU affinities do not guarantee that physical pages are local.
* **Host staging** uses `--mapped` with a profile. The GPU gathers packed cold matrices over PCIe. This path allocates pinned host storage, plus a small fixed GPU staging buffer. No CPU dot products run on this path.
* **History** with `--hot H` stores authoritative K/V rows in mapped host RAM and up to H recent rows on the stage GPU. The sparse index, convolution windows and recurrent state remain on device. Without this flag the K/V rows are GPU-resident. Set `--capacity` in tokens per slot.
* **Timing** uses different prompts, one prefill per slot and greedy fixed-length, lockstep decode. The first generated token comes from prefill. Each subsequent step consumes the last sampled ids. The engine counts the same number of steps per lane. HTTP measurement below reports individual arrivals. Profile collection adds work and is a separate run.

## Serve locally

~~~bash
python3 - <<'PY'
from pathlib import Path
import secrets
with Path("access.key").open("x", encoding="ascii") as out:
    print(secrets.token_urlsafe(40), file=out)
PY
python3 -B "$kit/serve.py" original archive ./libruntime.so --devices 0,1 --port 18461 --key-file access.key --slots 4 --capacity 4096
~~~

Use an OpenAI chat client with base URL `http://127.0.0.1:18461/v1`, model `mistral-5-nano`, and the key from that private file. This is a limited text API. Supported controls include temperature, top-p, seed, max_tokens, reasoning_effort, and streaming. Use reasoning effort low, high or max. Unsupported tools and structured decoding return an error. The server binds only to loopback. In a second terminal set the same paths and working directory before testing.

~~~bash
python3 -B "$kit/bench_http.py" normal.json --port 18461 --key-file access.key --kind chat --runs 3
python3 -B "$kit/bench_http.py" fixed.json --port 18461 --key-file access.key --fixed --pin --runs 3
~~~

For a stable entry point, run [live.py](../runtime/live.py) in its own process. Use the same key, alias, slot count and routing file. Promotion checks health, model id and slot count. A replacement worker must fit alongside the current one, or run on spare resources. Route changes apply to new requests. Wait for the previous worker to drain before stopping it. This does not migrate a running request or transfer a KV cache.

~~~bash
python3 -B "$kit/../runtime/live.py" serve --key-file access.key --route active.json --port 18460
# Another terminal
python3 -B "$kit/../runtime/live.py" promote --key-file access.key --route active.json --port 18460 --worker 18461
~~~

## Control with stock llama.cpp

~~~bash
python3 -B "$kit/export.py" original nano-iq2.gguf --llama "$src" --archive archive
"$bin/llama-server" -m nano-iq2.gguf --host 127.0.0.1 --port 18462 --alias mistral-5-nano --api-key-file access.key -np 4 -c 16384 -ngl all --jinja --chat-template-file "$src/models/templates/mistralai-NemoChonk.jinja" --reasoning-effort low
~~~

Use the same client settings, slot capacity, device set and prompt set. All 56 IQ2_XXS projections are verified byte-for-byte on export. The dense path and embedding precision, activation rounding, tokenizer integration, batching and cache implementation can differ between runtimes. The native runner keeps the original BF16 embedding table on the CPU, performs its own Q8 projection packing and retains selected small weights in FP32. The GGUF control delegates non-expert encoding to the pinned converter in Q8_0 mode. Use `--native-mx` in place of `--archive archive` to export the original packed expert codes with a Q8_0 dense path. This larger control needs a different memory budget.
