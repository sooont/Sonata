# PocketRoute on a two-socket host

For a CPU-only host, a different number of GPUs, or a generic GGUF, start with the [general launcher](GENERAL.md). This page documents the original two-socket DeepSeek kernel experiment and its hardware-specific Docker profile. See [end-to-end DeepSeek](GRAPH_RESULTS.md) for streaming tests and [replica placement](MULTI_RESULTS.md) for the general GGUF controls.

Run all commands from the repository root. Use an isolated machine or an idle reservation. The server and the two-device measurements both use the GPUs. Run them at different times.

| Component | Implemented here | External dependency |
|---|---|---|
| CPU expert executor | Per-expert dependency tracking, gate/up tiles, activation packing, masked output handling | ggml IQ dot products and Q8_K conversion |
| CPU/GPU experiments | Fixed-routing capture, GGUF slice reader, branch launch, memory mapping, CUDA reduction, paired timing | ggml CPU/CUDA graph backends |
| Four-stream service | Worker placement, request grouping, static expert residency, backend patches, optional decode fusion | llama.cpp model graph, tokenizer, attention, KV cache and HTTP implementation |
| Portable reference | Small C++17 model loader, W4, request slots and optional CUDA experts | Bundled PR01 / PRC1 checkpoints |

The serving path can use the original CPU operator or a persistent worker pool with per-step assignment of live CPU expert rows. The five transfer variants in the standalone FFN executor remain experiments. The server uses its own reduction by default. The optional `--graph-join` path fuses the mapped reply, weight application and ordered sum on CUDA.

## Build

We used Linux x86-64, Ubuntu 22.04, GCC 11, CMake 3.30, Ninja, CUDA Toolkit 12.6, OpenMP, OpenSSL development headers, Python 3.10+, Git, binutils, Docker with an NVIDIA runtime, and two L40 devices. The CPU backend uses native instructions. Compile on the target host. The AVX-512 row code and the SM 89 build target are hardware-specific.

~~~bash
set -euo pipefail
mkdir -p working
export CUDA_HOME=/usr/local/cuda-12.6
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
REV=525dba5653262812d0a607e9ef1d81a9c74a2fee
curl -fL --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$REV" \
    -o working/llama.tar.gz

JOBS=6 bash systems/kernels/build_clean.sh working/llama.tar.gz working/engine \
    systems/kernels/llama-ds41.patch systems/kernels/manifest.json
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DPOCKETROUTE_MOE=ON -DPOCKETROUTE_LLAMA="$PWD/working/engine" \
    -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER="$CUDACXX" \
    -DCUDAToolkit_ROOT="$CUDA_HOME"
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
python3 -B systems/check.py
python3 -B systems/runtime/test_pair_server.py
python3 -B systems/runtime/test_bench4.py
~~~

Use a fresh destination for each backend build. [Source verification](kernels/verify_source.py) checks the archive revision, file names, executable bits, sizes and SHA-256 digests. The [manifest](kernels/manifest.json) records the two original archive hashes and the base patch. The build verifies all nine patched source files before installing [the CPU extension](kernels/install_flow.py). Set `PR_PREPARE_ONLY=1` to stop at the verified source tree. `PR_BASE_ONLY=1` omits the new CPU operator. The `flow` service profile requires the extension.

For the streaming comparison set `PR_UPSTREAM=1` for a pristine build, or `PR_LIVE_BUILD=1` for the live executor. Use a separate new directory for each. These flags and `PR_BASE_ONLY=1` are mutually exclusive. The [experiment instructions](GRAPH_RESULTS.md) include a reproduction sequence.

### Weights

Use the [community GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/02631ea947c2548e52b520d72a8fe63d43804bf5) under its own terms. The run uses the five **GSQ-RCO-IQ2_XXS** shards plus the **Engram-IQ4_NL** file. The actual routed matrices include IQ1_M, IQ2_XXS and IQ2_XS. PocketRoute consumes those weights without re-quantizing them.

~~~bash
export WEIGHTS=/path/to/flat-gguf-directory
shards=("$WEIGHTS"/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-0000{1..5}-of-00005.gguf)
engram="$WEIGHTS/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
for f in "${shards[@]}" "$engram"; do test -s "$f"; done
~~~

## Serve

This launcher targets a 1 TiB class machine with CPU IDs 0–95 on socket 0 and 96–191 on socket 1, SMT disabled. It checks available host memory, both GPUs and eligible cores. Use a runtime image with Python 3.10+, libgomp, libssl3, CUDA 12 and cuBLAS. The [example Dockerfile](runtime/Dockerfile) provides the runtime dependencies. Only the runtime directory is used as its build context.

~~~bash
docker build -t pocketroute:local systems/runtime
umask 077
python3 -c 'import secrets; open("working/service.key", "x").write(secrets.token_urlsafe(32)+"\n")'
args=(--image pocketroute:local --bin "$PWD/working/engine/build/bin" \
      --weights "$WEIGHTS" --key-file "$PWD/working/service.key" --port 18767)
python3 systems/runtime/launch_pair.py "${args[@]}" --profile flow
~~~

The last command prints a preview. Add `--run` for a foreground service. The CPU scheduler is selected per process.

~~~bash
python3 systems/runtime/launch_pair.py "${args[@]}" --profile flow --run
~~~

* `release` uses the previously benchmarked service configuration.
* `flow` adds `PR_HOST_FLOW=1` on eligible one- and two-token CPU subgraphs. It retains the normal path for unsupported shapes and visible intermediate outputs. To observe each fusion on an isolated server, use `PR_HOST_FLOW=trace` and `--verbosity 4`. The default server log filter can hide `PocketRoute: CPU flow` even when the operator runs.
* Both use two local model workers with two slots each, 60 compute threads per worker, 34,700 MiB of expert cache per card, continuous batching, and a 262,144-token configured context budget per slot. Reasoning is disabled. These limits do not guarantee constant performance at all context lengths.
* For a matched four-stream comparison, use `--threads 104` and the [documented profiles](GRAPH_RESULTS.md). `native` starts an upstream process spanning both GPUs. `upstream` uses two pristine workers. `graph-off` and `graph` run the same executable with the new CPU queues disabled or enabled.

The host binds the API on loopback. In a second shell, set the key only for the test process. The endpoint is `http://127.0.0.1:18767/v1`, the model alias is `ds41`, and the local service accepts a bearer key. The workload generator needs the server's per-token timing fields and slot API.

~~~bash
LLAMA_API_KEY="$(cat working/service.key)" python3 systems/runtime/bench4.py \
    --port 18767 --width 4 --kinds chat --limit 192 --seed 746 \
    --output working/clients.ndjson
~~~

The test refuses to start with active slots. It reports the overlap of the four generated streams, each stream's rate, first-token latency and end-to-end throughput. It saves timing data. Additional workload options include `--kinds chat follow fresh stagger`. Run on a dedicated instance with an unused output path.

## Replay

First capture one decode step from each batch with the real model. Capture evaluates the input and never samples an answer. It saves normalized inputs, route IDs, scores, the clamp, expert outputs and the routed reduction in local binary files. Keep them private. The examples use synthetic text.

~~~bash
export LD_LIBRARY_PATH="$PWD/working/engine/build/bin:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
umask 077
head -n 2 systems/moe/prefixes.txt > working/ab.txt
tail -n 2 systems/moe/prefixes.txt > working/cd.txt
for pair in ab cd; do
    CUDA_VISIBLE_DEVICES="" DS4_ACT=1 OMP_NUM_THREADS=16 \
        build/pr_capture "working/$pair" all 2 16 --prefixes "working/$pair.txt" \
        "${shards[@]}" "$engram"
done
~~~

Use a single layer and a real model when debugging. The last CPU ID in a worker's mask is for CUDA submission. Pick distinct idle physical cores and adapt the lists below to your host.

~~~bash
OMP_NUM_THREADS=8 OMP_PROC_BIND=close GOMP_CPU_AFFINITY='112 127 130 143 148 158 167 175' \
    DS4_ACT=1 build/pr_replay working/ab/layer-18.prl 0 8 191 31 \
    @systems/moe/residency.txt matrix "${shards[@]}" > working/layer-18.csv
~~~

For a sweep of the number of CPU experts, replace `@systems/moe/residency.txt` with `all` or a list such as `0,1,2,4`. Sweeps order the working set by the first occurrence of each expert, visiting the same rank across sequences before moving to the next rank. They are counterfactual placements. The two-device comparisons use the recorded resident sets.

### Paired run

~~~bash
python3 -B systems/moe/duet.py --binary build/pr_replay \
  --capture working/ab working/cd --placement systems/moe/residency.txt \
  --gpus 0 1 --epyc-threads 60 --rounds 31 --layout matrix \
  --out working/pair.csv "${shards[@]}"
python3 -B systems/moe/report.py --strict working/pair.csv
~~~

* Repeat with the two capture directories swapped, writing to another file. The `matrix` experiment shuffles 15 combinations of scheduling and transfers. `team` compares the three CPU schedules using the mapped return path. `both` retains the first experiment's fixed layout order.
* For manual affinity, replace `--epyc-threads 60` with `--masks CPU_LIST_0 CPU_LIST_1`. Each argument is a comma-separated list ending in a spare CPU. [Recorded masks](moe/data/cores.json) give the ordered lists used per ten-layer block, starting at layers 0, 10, 20 and 30. Set `PR_FIRST_LAYER` and `PR_LAST_LAYER` to restrict a capture directory, both inclusive. Omit `--strict` when summarizing partial runs.
* Keep `PR_HOST_FLOW` unset while comparing baseline and new CPU schedules. To verify the backend itself, set it explicitly on an isolated process as shown below. All tests use separate processes so the once-per-backend toggle is unambiguous.
* The paired harness aligns the two starts outside the timer. The service makes progress independently on each GPU. An extra CPU is reserved in each mask. The submission worker is created only if a schedule uses it.

### Check a backend change

~~~bash
PR_HOST_FLOW=trace CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 \
    build/pr_mask_test working/ab 16 "${shards[@]}"
PR_HOST_FLOW=trace CUDA_VISIBLE_DEVICES="" DS4_ACT=1 OMP_NUM_THREADS=16 \
    build/pr_capture working/ab-flow all 2 16 --prefixes working/ab.txt \
    "${shards[@]}" "$engram"
for i in {0..39}; do
    cmp "working/ab/layer-$i.prl" "working/ab-flow/layer-$i.prl"
done
~~~

The mask test fills output memory with a nonzero byte pattern before each execution. It alternates resident sets with their complements and verifies both active values and zeroed inactive rows. The CPU extension uses ggml's existing thread team and graph workspace. Its registration code checks that no caller needs an intermediate tensor the fused path would skip.

A timing run never includes the file loading and correctness checks. [Read the experiment definitions](RESULTS.md) before comparing these numbers with a serving benchmark.

### Fixed inputs on the full CPU graph

Use the two-socket CPU control to check an operator against changing inputs, attention, KV cache updates and logits. The input is a four-line file of fixed synthetic texts. The last 24 tokens on each line are teacher-forced through the real decoder. No response is sampled.

~~~bash
python3 -B systems/moe/steps.py --binary build/pr_capture \
    --epyc-threads 60 --steps 24 --out working/cpu-steps.csv "${shards[@]}" "$engram"
python3 -B systems/moe/step_report.py working/cpu-steps.csv --warmup 4
~~~

The driver compares two schedules in ABBA order, then swaps the input pairs and reverses the schedule order. It checks every vocabulary logit against the first pair. Temporary logits stay under the output directory and are removed when the run completes. Keep this directory private. For exact affinity, use `--masks LIST_0 LIST_1` with comma-separated CPU IDs from the [recorded lists](moe/data/step-cores.json). All entries participate in CPU compute in this experiment.

An optional second experiment holds the CPU operator enabled and tests a NUMA-local copy of all 120 routed weight tensors on one lane. **Allow an extra 123.30 GiB of free RAM on that socket**, plus room for the rest of the process. Check the node's free memory and any container limits first. This option targets the measured node numbering with 4 KiB pages. Use a new output path.

~~~bash
python3 -B systems/moe/steps.py --binary build/pr_capture --copy-lane 1 \
    --epyc-threads 60 --steps 24 --out working/cpu-copy.csv "${shards[@]}" "$engram"
python3 -B systems/moe/step_report.py working/cpu-copy.csv
~~~

The child gets `PR_COPY_CPUS` only on the selected lane during the copy treatment. The loader binds the copy threads on that node, fills private buffers at first touch, verifies the copied bytes, and then uses them for routed projections. It does not change model files. Loading and verification are outside the decode timer. `copy_us` is one per-process startup cost repeated on each record, so count it once per process. The default server configuration uses shared mappings.
