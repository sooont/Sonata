# Comparing PocketRoute with llama.cpp

Two questions need separate controls. Does changing model placement help? How much does automatic routing cost when placement stays the same?

## Endpoint throughput

On one Linux host with two EPYC 9654 sockets and two L40 cards we reserved **six physical CPU cores total** outside an existing service. Both GPUs attach to NUMA node 1. The host was shared, so small differences are sensitive to other load. We used [SmolLM2-135M-Instruct Q4_K_M](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf) to fit the available headroom. These numbers describe that small dense model. They cannot predict DeepSeek throughput.

Both arms use the **same unmodified** [llama.cpp revision](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee), GGUF, CPU set, GPU set, context budget, and prompt set. With two workers each gets three cores and two slots, one GPU per worker. A single process using both cards runs upstream layer splitting. The two-copy design consumes additional device memory, as each worker stores its own copy of the offloaded weights. Comparing 12 layers per process therefore changes total device-resident weights as well as batching and execution order.

Each cell is the median of whole **end-to-end group throughput in token/s**. It includes first-token waiting, transfer and decoding. Change is the ratio of medians minus one. The final column counts pairs with higher throughput in the gateway arm.

| Configuration | Control | PocketRoute gateway | Change | Wins |
|---|---:|---:|---:|---:|
| Two GPUs, 12 layers per process, one split copy vs two replicas | 680.32 | 879.30 | +29.25% | 6/6 |
| Two GPUs, all layers, one split copy vs two replicas | 2350.93 | 2788.53 | +18.61% | 6/6 |
| Two GPUs, 12 layers, **same two replicas**, manual client routing vs gateway | 889.39 | 884.37 | −0.56% | 3/6 |
| Two GPUs, all layers, **same two replicas**, manual client routing vs gateway | 2748.94 | 2783.75 | +1.27% | 5/6 |
| Two GPUs, 12 layers, one split copy in both arms | 684.46 | 661.51 | −3.35% | 0/4 |
| One GPU, 12 layers, one copy in both arms | 681.19 | 664.02 | −2.52% | 0/4 |
| One GPU, all layers, one copy in both arms | 2053.05 | 1860.04 | −9.40% | 1/4 |

Most of the observed benefit comes from using separate copies. At matching placement, client-side routing to two ports and automatic routing to one port were close. Single-copy runs showed a relay cost, so the launcher now skips the gateway for one replica unless `--gateway` is set. The comparison tool still enables it in the treatment to preserve this control.

On a **separate WSL2 CPU host** with six selected physical cores, four streams on one worker measured 129.06 direct and 131.88 with the gateway (3/4 wins). Six streams on one worker reached 142.47, compared with 115.02 over three workers with 3, 1 and 2 slots and matching core counts (0/4 wins). More copies can reduce batching efficiency.

### Per-client speed and timing

Each pair starts fresh servers in alternating order, AB then BA. Each arm warms up on different prompts, then returns 192 tokens per client for the mixed and CPU experiments or 256 for full GPU offload. Requests are concurrent streaming completions, greedy, with prompt caching disabled and EOS ignored for fixed output length. We verify actual slots, processed prompt lengths, token counts and enough common decode. The timing test does not score quality.

In the 12-layer dual-replica experiment, the medians of each client's **simultaneous decode** rate were 240.52, 231.19, 242.08 and 237.12 token/s. The slowest concurrent stream per round had a median of 229.17, up from 181.45 in the single-process control. These are separate from the end-to-end numbers above.

The common interval starts at the last client's first nonempty content and ends at the earliest final token event. We difference cumulative token counters at these boundaries. HTTP chunks can contain multiple tokens. The group wall time runs from the earliest request start through the last response body. We take medians after computing each group's metric.

### Reproduce

Run from the repository root. [Records](runtime/data) include the launch inventory, main executable and first-shard digests, event timestamps and cumulative counts. They contain no generated text. The following audit is offline.

~~~bash
python3 -B systems/runtime/evidence.py
python3 -B systems/runtime/compare.py --report systems/runtime/data/compare-pool4.ndjson.gz
~~~

For a fresh baseline build use the upstream archive directly. The CUDA host used GCC 11.4, CUDA 12.6, architecture 89 and a release build with OpenMP. Change the architecture for other devices. Use `-DGGML_CUDA=OFF` without a CUDA architecture on a CPU-only host.

~~~bash
set -euo pipefail
mkdir -p working
rev=525dba5653262812d0a607e9ef1d81a9c74a2fee
curl -fL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$rev" -o working/upstream.tar.gz
python3 -B systems/kernels/verify_source.py working/upstream.tar.gz \
    systems/kernels/llama-ds41.patch systems/kernels/manifest.json
mkdir working/upstream
tar -xzf working/upstream.tar.gz --strip-components=1 -C working/upstream
cmake -S working/upstream -B working/stock -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DGGML_BACKEND_DL=OFF -DGGML_CUDA_GRAPHS=ON -DGGML_CCACHE=OFF \
    '-DGGML_CUDA_FA_QUANTS=f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1' \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_UI_HUGGING_FACE=OFF -DLLAMA_OPENSSL=ON
cmake --build working/stock --target llama-server --parallel 6
~~~

Set `MODEL` to the local GGUF. Restrict the process to the intended cores with `taskset` when necessary. Choose new output paths for each run. The tool creates temporary loopback servers with an ephemeral key and shuts them down after each sample. It can also use custom binaries, so identify the binary used when reporting results.

~~~bash
python3 -B systems/runtime/compare.py --server working/stock/bin/llama-server \
    --model "$MODEL" --threads 6 --gpus 0,1 --replicas 2 --slots 4 --ctx-per-slot 1024 \
    --gpu-layers 12 --limit 192 --rounds 6 --out working/pool.ndjson

python3 -B systems/runtime/compare.py --server working/stock/bin/llama-server \
    --model "$MODEL" --threads 6 --gpus 0,1 --replicas 2 --slots 4 --ctx-per-slot 1024 \
    --gpu-layers 12 --limit 192 --rounds 6 --control replicas --out working/manual.ndjson
~~~

For the full-offload runs replace `--gpu-layers 12 --limit 192` with `--gpu-layers all --limit 256`. The first command uses one backend process as the control. The second starts the same worker copies on individual ports and gives each client a predetermined destination. No GPU grouping, kernel patch or model substitution occurs between arms of that second control.

## One routed layer

[pr_fanout](moe/fanout.cpp) evaluates one DeepSeek V4.1 Flash routed FFN from a local PRL capture. The input and final reduction are on the host. The C++ [splitter](moe/fanout.hpp) keeps every occurrence of an expert on the same owner. It visits the most reused experts first, assigning each to the team with the smallest projected row count divided by its configured share. This is a heuristic. It does not estimate memory bandwidth, compute cost or transfer time automatically.

Each active team loads only its own slices before timing. CPU teams use original GGUF IDs, CUDA teams use local dense IDs. Each dispatch copies activations and routes, computes assigned branches, returns only owned rows and performs a fixed-order weighted reduction. Persistent workers use the same placement for serial and parallel runs. We alternate submission order by round and compare every row with a serial reference. The main thread and each GPU submission worker need a reserved core in addition to the CPU compute teams.

| DeepSeek layer 18, two input sequences | Serial µs | Parallel µs | Reduction |
|---|---:|---:|---:|
| Two three-core CPU teams, two GPUs, 2+2+4+4 routed rows | 3555.859 | 2423.350 | 31.85% |
| Two three-core CPU teams, 6+6 rows | 7275.201 | 3959.576 | 45.57% |
| Two GPUs, 6+6 rows | 240.784 | 129.462 | 46.23% |

These are medians over 15 rounds with resident weights. Compare schedules within each row. The GPU-only run can fit this small active set. It excludes the cost of keeping the rest of the model in memory or fetching new experts.

A second experiment used layers 0, 9, 18, 27 and 39, two distinct captures per layer and 21 rounds per schedule. With shares 1, 1, 2 and 2, the parallel median was lower in all ten cases. The median of the ten percentage reductions was **43.00%**. The relative L2 difference between serial and concurrent rows was zero. The mixed reduction differed from the captured CPU reference by 0.69% to 2.00% in relative L2. CPU and CUDA use different arithmetic. This does not measure model quality or whole-model generation speed.

Build the [patched DeepSeek backend and capture two batches](README.md#replay) first. Use `pr_fanout` from that build, and the same five weights. Preview the assignment before specifying `--run`. This example assumes two CPU NUMA domains and two GPUs. Supply one share per active team specification, CPU nodes first in node order, followed by the selected CUDA ordinals. Omitting `--shares` uses equal rates.

~~~bash
python3 -B systems/runtime/fanout.py --threads 9 --gpus 0,1
python3 -B systems/runtime/fanout.py --threads 9 --gpus 0,1 --shares 1,1,2,2 \
    --capture working/ab/layer-18.prl --shards "${shards[@]}" \
    --rounds 21 --out working/fanout.csv --run
~~~

`--gpus none` keeps the compute on the CPU. `--gpu-only` reserves CPU cores for coordination and submission but assigns no expert to the CPU. The standalone replay binary links the patched CUDA-enabled backend in either case. CPU-only generic serving does not need that build. This executor is separate from the HTTP service. [Combined measurements](moe/data/fanout.csv.gz) have one record per active team in a round, with repeated whole-layer time. Count that time once per round.
