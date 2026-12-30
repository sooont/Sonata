# Mistral 5 Nano Preview on Sonata

This is an experimental single-host **text** engine for the specific [Mistral snapshot](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18) in [source.json](source.json). It includes a native weight reader, an offline CUDA quantizer, a PyTorch graph with C++ and CUDA kernels, request slots, and an authenticated loopback worker. The code targets Linux x86-64, AVX2, FMA, F16C and NVIDIA CUDA. Vision, multi-token prediction, tools, model training and arbitrary architectures are outside this path. [中文指南](guide.zh.md) · [Matched weights and results](RESULTS.md)

The native forward pass uses no llama.cpp model context or graph. It reuses the upstream IQ2_XXS grid and sign table at build time. The fitter and numerical tests use ggml as a reference. The optional GGUF exporter uses the pinned upstream converter and chat template. The weights, tokenizer and third-party code retain their own licenses. Get the weights from [Mistral](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and read the [model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). No weight files or keys are shipped here.

## Four-slot preset

After following [the build steps](#reproduce-the-input-and-build), install the Nano extra from the checkout with `python -m pip install ".[nano]"`. From your private working directory, select the two devices reserved for this run.

~~~bash
CUDA_VISIBLE_DEVICES=0,1 sonata serve original archive ./libruntime.so \
  --preset dual-ada --port 8090 --key-file "$HOME/.sonata/access.key"
~~~

Use `sonata chat --port 8090` in a second shell. The preset reads the included route counts and transfer curves. It targets two 16 GiB RTX 4080 SUPER GPUs. It uses four slots, 16,384 positions per slot, 96-token prompt windows and a 256-token thinking budget. A matched profile offloads 512 experts per partition, skips padded rows and streams prompt work. This setup is opt-in. Other topologies need a fresh placement and measurements.

See [offload measurements](RESULTS.md#host-resident-experts) for the effect on memory, visible throughput and response lengths. Recompute the records offline with `python -B systems/nano/check_results.py` from the repository root.

## Current scheduler

[Mixed-precision experiments](PRECISION.md) explain how to rank individual routed experts, keep selected source MXFP4 projections, and compare alternative allocations at the same resident byte count.

[Four-way service results and commands](COMPARISON.md) cover the early router, split pipeline, prompt graph and wide expert kernel. [中文调度原理与消融](../../docs/scheduling.zh.md) includes block timings, memory limits and measured slowdowns.

Install with `python -m pip install .` from the repository root before changing directories. The `sonata` CLI defaults to W4 dense weights, fused operations and automatic placement. The historical scripts below keep their original defaults for reproduction. Use `sonata inspect` in a CUDA-enabled PyTorch environment, then `sonata plan original --devices 0,1 --batch 4 --capacity 16384 --hot 4096` after verifying the source. Calibration and CPU assistance are optional. Compare only runs with matching precision, context and slot count.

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

### Exact prefix reuse for multi-turn clients

Enable `--prefix-checkpoints 2 --chunk 128` on the worker. The feature is disabled by default and requires independent prompt chunks. Send a fresh, unpredictable `prompt_cache_key` per conversation and reuse that key on the next call with the full history. Set `cache_prompt` to false or omit the key to bypass reuse. The service favors the previous free slot but never queues a request solely for a cache hit. Keys do not authenticate clients. Run independent trust domains behind separate workers. For streaming, set `stream_options.include_usage` to true and read `usage.prompt_tokens_details.cached_tokens`.

A slot keeps a digest of the exact encoded prefix, pinned copies of the recurrent FP32 state, and its existing attention history. It saves at the last completed chunk boundary of at least 256 tokens, with at least one fresh token left. With two entries it retains the initial boundary and a more recent boundary. A different key or an overwritten prefix invalidates reuse. There is no disk persistence or cross-slot sharing. The extra host cost for four slots and two entries each is 253,231,104 bytes. The KV ring is reconstructed from existing host rows, including after wraparound.

Use `--check-prefix` with `sonata bench` and prompts longer than 256 tokens to check a changed suffix against full recomputation. For end-to-end testing generate a fixed corpus with [corpus.py](corpus.py) and run the following with the four-slot service.

~~~bash
python3 "$kit/bench_context.py" turn --questions code.json --key-file access.key --port 18461 --runs 3
python3 "$kit/report.py" turnsource.json turnfollow.json turncold.json
~~~

The client keeps first-turn body text only in memory for the follow-up. It replays those identical messages without a cache key. A cache hit saves prompt work. Later generation still attends to the full history.

### Transferring cold experts

Rebuild the shared library after changing the CUDA sources. Use the same private working directory, original, fitted archive and `kit` as above. [verify_bank.py](verify_bank.py) compares mixed hot and cold routes to a full expert bank, including repeats, four decode widths and the host path above four rows.

~~~bash
python3 "$kit/verify_bank.py" archive ./libruntime.so
common=(original archive ./libruntime.so)
opts=(--devices 0,1 --resources early --hot 4096 --capacity 16384 --cap 256 --lanes --wide-rows)
sonata bench "${common[@]}" train.json "${opts[@]}" --kind fresh --steps 256 --trials 1 --collect visits.json
opts+=(--profile visits.json --offload 1024 --steps 128 --trials 3 --kind chat)
sonata bench "${common[@]}" host.json "${opts[@]}"
sonata bench "${common[@]}" staged.json "${opts[@]}" --phase-offload
sonata bench "${common[@]}" prefetch.json "${opts[@]}" --phase-offload --prefetch-cold
sonata bench "${common[@]}" direct.json "${opts[@]}" --phase-offload --direct-cold
~~~

With `--phase-offload`, the host team handles routed misses above four rows. During decode, the device either stages each selected projection, overlaps the down transfer with the up computation using a second 30.94 MiB buffer, or reads mapped weights directly. Each mapped expert has its own interleaved payload and scale region. The CPU still reads the canonical fitted archive. Omitting both transfer flags selects single-buffer staging. [Controlled measurements](../../docs/scheduling.zh.md) report the additional traffic, negative results and batch limits.

## Control with stock llama.cpp

~~~bash
python3 -B "$kit/export.py" original nano-iq2.gguf --llama "$src" --archive archive
"$bin/llama-server" -m nano-iq2.gguf --host 127.0.0.1 --port 18462 --alias mistral-5-nano --api-key-file access.key -np 4 -c 16384 -ngl all --jinja --chat-template-file "$src/models/templates/mistralai-NemoChonk.jinja" --reasoning-effort low
~~~

Use the same client settings, slot capacity, device set and prompt set. All 56 IQ2_XXS projections are verified byte-for-byte on export. The dense path and embedding precision, activation rounding, tokenizer integration, batching and cache implementation can differ between runtimes. The native runner keeps the original BF16 embedding table on the CPU, performs its own Q8 projection packing and retains selected small weights in FP32. The GGUF control delegates non-expert encoding to the pinned converter in Q8_0 mode. Use `--native-mx` in place of `--archive archive` to export the original packed expert codes with a Q8_0 dense path. This larger control needs a different memory budget. For the MXFP4 plus BF16 quality control, use the pinned upstream converter with `--mistral-format --outtype bf16 --no-mtp` and the same NemoChonk chat template. The observed file contains 56 MXFP4, 394 BF16 and 598 FP32 tensors.

## Matching W4 weights across engines

The fast configuration uses W4 for 329 dense projections, Q8 activations for small-batch matrix-vector products, and the existing IQ2 archive. See [measurements and limitations](RESULTS.md). The commands below use the shell variables, working directory, verified files and key from the earlier sections. Use one worker at a time if both will not fit. Leave room for CUDA graphs and prefill buffers. All benchmark outputs are new files.

~~~bash
fast=(--devices 0,1 --relay --relay-router --fused --dense-bits 4 --capacity 8192)
python3 -B "$kit/bench_native.py" original archive ./libruntime.so fast.json "${fast[@]}" --steps 128 --trials 3
python3 -B "$kit/serve.py" original archive ./libruntime.so "${fast[@]}" \
  --slots 4 --key-file access.key --port 18461 --reasoning-budget 96 --shortlist 128 --join-ms 3
~~~

`--relay-router` moves the selection and 3072 to 768 projection to the next GPU. It requires `--relay --fused`, at least two GPUs and at most four slots. The independent shortcut reads the block input. Other model architectures may require the attention output before expert selection. The 128-entry sampling shortlist falls back to a full sort if the top-p mass or boundary cannot be resolved. The low-effort thinking budget can change accuracy. A native chat request can set `reasoning_budget` to `-1` for the uncapped policy within `max_tokens`. Smaller requests can receive a smaller default budget to leave room for visible output.

~~~bash
python3 -B "$kit/export.py" original match.gguf --llama "$src" --archive archive --w4-library ./libruntime.so
"$bin/llama-server" -m match.gguf --host 127.0.0.1 --port 18462 \
  --alias mistral-5-nano --api-key-file access.key -np 4 -c 32768 -b 512 -ub 128 \
  -ngl all -fa on --fit off --tensor-split 0.49,0.51 --jinja \
  --chat-template-file "$src/models/templates/mistralai-NemoChonk.jinja" \
  --reasoning-effort low --reasoning-budget 96 --poll 0 --no-warmup --slots --no-webui --load-mode none
~~~

The optional W4 exporter derives the weights from the reference snapshot with the native fitter. It repacks the same integer codes and FP16 scales into Q4_0, checks a lossless round trip, compares every decoded weight against the ggml reference, then verifies all dense and expert matrix digests after writing. The input lookup stays BF16. Small projections and normalization parameters use FP32. Matching stored matrices still permits different activation arithmetic, cache storage, stopping behavior, templates and sampling.

Run the following block once per available worker in another terminal. Switch `port` to 18462 for stock. Use an idle private worker. The client saves numeric timing records, excluding the request text, response text and credentials. Stream timing includes both reasoning and visible output. `--kind code` uses separate source excerpts and verified prompt lengths. The code corpus is a **local** input, not part of the reduced results.

~~~bash
port=18461
for limit in 256 1024; do
    python3 -B "$kit/bench_http.py" "chat-$port-$limit.json" --port "$port" --key-file access.key --kind chat --limit "$limit" --runs 3
done
python3 -B "$kit/bench_http.py" "stagger-$port.json" --port "$port" --key-file access.key --kind stagger --limit 1536 --runs 3
python3 -B "$kit/corpus.py" original "code-$port.json" --source-tokens 4096
python3 -B "$kit/bench_http.py" "long-$port.json" --questions "code-$port.json" --kind code --port "$port" --key-file access.key --limit 256 --runs 1
python3 -B "$kit/report.py" "chat-$port-256.json" "chat-$port-1024.json" "stagger-$port.json" "long-$port.json"
~~~

## Compare host placement and context

Use a calibration set distinct from the evaluation inputs. `--cold-counts` is a per-device budget over all expert matrices assigned to that device, including the relay permutation. A value of 448 on each GPU places a total of 896 experts in host memory. In mapped mode the GPUs perform all expert dot products. For CPU execution replace `--mapped` with a pair of suitable `--cores` lists. Compare generated id digests as well as latency before using a new placement.

~~~bash
python3 -B "$kit/bench_native.py" original archive ./libruntime.so train-routes.json "${fast[@]}" --kind fresh --steps 256 --trials 1 --collect routes.json
python3 -B "$kit/bench_native.py" original archive ./libruntime.so cold.json "${fast[@]}" --profile routes.json --cold-counts 448,448 --mapped --hot 2048
python3 -B "$kit/bench_native.py" original archive ./libruntime.so long.json "${fast[@]}" --kind code --source-tokens 4096 --hot 2048
~~~

## Score a fixed numeric sample

[The pinned public test set](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl) is checked by SHA-256. Place it at `test.jsonl`. Only the question and a fixed formatting instruction reach the model. The strict metric requires the complete visible answer to be a number and the server to finish normally. Measurements use one slot at a time. `--backend llama.cpp` selects the pinned server's request field names. Its timing response does not report forced closures, so the corresponding value is null.

~~~bash
python3 -B "$kit/numeric_eval.py" test.jsonl native96.json --key-file access.key --port 18461 --slot 3 --budget 96 --count 100
python3 -B "$kit/numeric_eval.py" test.jsonl native-free.json --key-file access.key --port 18461 --slot 3 --budget -1 --count 100
python3 -B "$kit/paired.py" native96.json native-free.json --policy
python3 -B "$kit/numeric_eval.py" test.jsonl stock96.json --backend llama.cpp --key-file access.key --port 18462 --slot 3 --budget 96 --count 100
python3 -B "$kit/paired.py" stock96.json native96.json
~~~
