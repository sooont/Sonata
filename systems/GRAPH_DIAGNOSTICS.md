# Diagnosing the pauses between expert dispatch and reduction

[Four-client HTTP measurements](GRAPH_RESULTS.md) answer how fast the deployment ran. This page inspects one worker in isolation. It uses the same DeepSeek V4.1 Flash 1214 weight files and the live backend. The capture tool sends two fixed sequences to GPU 1 and 48 compute cores plus four helper cores on the GPU-local socket. Both cards attach to that socket. The Engram mapping was left unlocked for the short diagnostic. Device clocks, launch cost, core placement and other load can change the results.

## Check the numerical path first

Each run consumes the first two [public prefixes](moe/prefixes.txt) with teacher forcing. At each of the final 24 positions the tool feeds the prescribed tokens to the model, then compares both vectors of 129,280 unsampled FP32 scores with their counterparts in a separate queues-off run. This prevents a different sampled token from changing the input to subsequent steps. The reference also runs the custom CPU operator and the same cached expert map.

| Path compared with queues off | Different values out of 6,205,440 | Equal top choices out of 48 | Worst relative L2 |
|---|---:|---:|---:|
| Two queues, original build | 0 | 48 | 0 |
| Old CUDA sum, rejected | 6,205,429 | 47 | 0.08120849 |
| Two queues, corrected build | 0 | 48 | 0 |
| Corrected CUDA sum | 0 | 48 | 0 |

The original CUDA experiment rounded each product before adding it. The pinned backend's reduction uses a multiplication for the first expert and fused multiply-add for the remaining five. Inspecting the generated device instructions showed the difference. For each output element, the [corrected kernel](kernels/pr_join_kernel.cuh) now computes

~~~cpp
float sum = __fmul_rn(value[0], scores[base]);
for (int i = 1; i < 6; ++i)
    sum = __fmaf_rn(value[i], scores[base+i], sum);
~~~

A single rounding can alter a later routed computation. The old kernel disagreed on the highest score for sequence 1 at the eighth step. The [independent device test](moe/join_test.cu) now uses `std::fma` and counts operations where rounding the product first would change the result. On each card, 256 cases compared 5,898,240 outputs bit for bit and detected 6,647,293 sensitive intermediate operations. The full-model comparison uses numerical equality of finite values. These tests cover two prefixes and specific launch settings. They do not measure general model quality.

## Where time goes

The capture brackets each complete two-sequence decode step with an NVTX range. [trace_report.py](moe/trace_report.py) merges intervals from CUDA kernel events across streams. For each of 40 layers it takes the interval between the **end** of `host_call_store` and the **start** of `host_add` or `pr_join_kernel`. It subtracts overlapping kernel time once. That leaves time without a running kernel in this process while the host result is outstanding. This interval can contain CPU execution, scheduling delays, work on mapped host buffers and synchronization. It is an upper bound on the idle time a faster host path could remove.

| 24 steps per configuration | Median step | Kernel coverage | No kernel inside those intervals | Other gaps |
|---|---:|---:|---:|---:|
| [Queues off](moe/data/trace-fma-off.csv) | 41.03 ms | 40.430% | 51.809% | 7.761% |
| [Two queues](moe/data/trace-fma-graph.csv) | 39.84 ms | 40.840% | 51.144% | 8.016% |
| [Two queues and corrected sum](moe/data/trace-fma-join.csv) | 39.98 ms | 40.869% | 51.515% | 7.616% |

Each percentage uses summed durations over all steps. The three columns partition elapsed time. The [two-queue layer table](moe/data/trace-fma-graph-layers.csv) contains 960 intervals, with 21.536 ms of exposed time per step on average. Only 0.0026 ms per step overlapped a separately logged CUDA memcpy or memset operation outside kernel activity. Mapped host-memory accesses can occur inside kernels and have no separate copy event. These records cannot rule out a memory-bandwidth bottleneck.

The ordinary `host_add` and following reduction together used 0.346 ms per step on average. The [fused kernel](moe/data/trace-fma-join-layers.csv) used 0.311 ms. Both durations are already included in kernel coverage. This accounts for a small fraction of total time. The data point to the work preceding the sum as the more promising target.

The [NVIDIA GPU-Util counter](https://docs.nvidia.com/deploy/nvidia-smi/index.html) samples the whole device. The percentages here use only one application in a separate instrumented run. Explicit per-node tracing can affect launch timings. The first layer's median gap in the two-queue trace was 3.269 ms, compared with 0.466 ms across all remaining layers. Check callback wait and execution separately before drawing conclusions from that outlier.

## Measure callback latency without tracing CUDA graph nodes

The [optional diagnostic build](kernels/install_poll.py) records three CPU steady-clock timestamps. The runtime callback publishes a request, a thread claims it, and the host function returns. The control lets llama.cpp claim it in the normal service loop. The alternative checks for an outstanding request once after each graph chunk launch. A successful atomic exchange claims one request. There is no wait for a future request. No extra compute cores or worker queues are added. Measurements are buffered and written at shutdown.

We ran this change in A–B–B–A order with the two live queues and the standard GPU reduction. Each pass started its own process, used the same 52 CPU IDs, generated the same 960 decode callbacks and [matched all reference scores](moe/data/clock/comparison.ndjson). Each trace-enabled pass was separate. The table reports medians for step time and request pickup, and means for cumulative callback work per step.

| Pass | Step (ms) | First-layer pickup (µs) | Other layers (µs) | Callback work per step (ms) |
|---|---:|---:|---:|---:|
| Control A1 | 36.089 | 52.90 | 0.49 | 20.318 |
| Extra check B1 | 36.134 | 26.68 | 0.56 | 20.294 |
| Extra check B2 | 36.052 | 26.20 | 0.57 | 20.991 |
| Control A2 | 35.995 | 52.89 | 0.50 | 20.959 |
| A with per-node tracing | 39.811 | 2,986.18 | 0.53 | 21.182 |
| B with per-node tracing | 38.405 | 29.18 | 0.59 | 20.865 |

Across the two untraced A passes, the time from publication to pickup was **0.204%** of total decode time. The synchronous host function occupied **54.283%**. It includes the team's work, worker coordination and memory accesses. Some of that interval can overlap GPU execution. Do not add it to the kernel coverage percentages above. The first-layer pickup median fell from 52.89 µs to 26.38 µs under B. Pooled step medians were 35.995 ms for A and 36.134 ms for B. This does not support enabling extra polling in normal service. The large pickup delay appeared with per-node tracing.

The [input records](moe/data/clock/input.csv) show three invocations of the existing timeout path during each fresh process's 80 prefill callbacks. The backend waits about 100 ms before the runtime thread can claim a request itself. None of the [5,760 decode callbacks](moe/data/clock/clock.csv) used it. This short diagnostic does not establish a corresponding penalty on warmed HTTP requests. The first exploratory run stopped when its parser treated an input timeout as a decode timeout. The rerun uses separate clock ranges for these phases. Raw monotonic clock origins are excluded from the published data. Source codes 0, 1 and 2 mean ordinary service, early claim and timeout fallback respectively.

Run `python3 -B systems/moe/host_report.py` to audit the ABBA result. The per-step callback totals cover all 40 layers. A record with an inconsistent interval, wrong number of layers or changed logits invalidates the comparison.

## Reproduce the checks

For an offline audit with Python 3.10 or newer, run these from the repository root.

~~~bash
python3 -B systems/moe/check_logits.py
python3 -B systems/moe/check_logits.py --allow-difference systems/moe/data/hybrid-original.ndjson
for mode in off graph join; do
    python3 -B systems/moe/trace_report.py "systems/moe/data/trace-fma-$mode.csv"
done
python3 -B systems/moe/test_trace.py
~~~

For a fresh capture, use the [verified live tree](GRAPH_RESULTS.md#rebuild-and-repeat), an available GPU, and physical cores local to it. The optional timing patch uses its own build directory. Set `CUDA_HOME`, `CUDACXX`, `WEIGHTS`, `DEVICE` and `LOCAL_IDS` first. The last variable is a comma-separated list of 52 available CPU IDs. The last four are helpers. The instrumented runs require NumPy, CUDA with NVTX 3 headers, and Nsight Systems with per-node CUDA graph tracing. The submitted commands assume Linux with Bash.

~~~bash
set -euo pipefail
: "${DEVICE:?select one free GPU}" "${LOCAL_IDS:?select 52 CPUs on its local socket}"
shards=("$WEIGHTS"/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-0000{1..5}-of-00005.gguf)
engram="$WEIGHTS/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
function build_capture() {
    cmake -S . -B "$1" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DPOCKETROUTE_MOE=ON -DPOCKETROUTE_LLAMA="$2" \
      -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER="$CUDACXX" \
      -DCUDAToolkit_ROOT="$CUDA_HOME"
    cmake --build "$1" --target pr_capture pr_join_test --parallel 2
}
build_capture working/live-probes "$PWD/working/live"
CUDA_VISIBLE_DEVICES="$DEVICE" working/live-probes/pr_join_test
common=(--device "$DEVICE" --cores "$LOCAL_IDS" --steps 24 --trace
        --prefixes systems/moe/prefixes.txt --rank systems/placement/pref.rank)
LD_LIBRARY_PATH="$PWD/working/live/build/bin:$CUDA_HOME/lib64" \
    python3 -B systems/moe/hybrid.py --capture working/live-probes/pr_capture \
    --out working/hybrid "${common[@]}" "${shards[@]}" "$engram"
python3 -B systems/moe/check_logits.py working/hybrid/summary.ndjson
for mode in off graph join; do
    p="working/hybrid/$mode"
    nsys export --type=sqlite -o "$p.sqlite" "$p-trace.nsys-rep"
    python3 -B systems/moe/trace_report.py "$p.sqlite" --csv "$p.csv" --layers "$p-layers.csv"
done
~~~

For the clock comparison above, keep the same shell variables. The extra build uses the same pinned backend and adds a local timing buffer, a one-shot check between graph chunk launches, and two switches. The standard live build contains neither diagnostic. Omit `--trace` from the common flags to run only the four normal passes.

~~~bash
PR_LIVE_BUILD=1 PR_POLL_BUILD=1 bash systems/kernels/build_clean.sh \
    working/llama.tar.gz working/clock-backend systems/kernels/llama-ds41.patch \
    systems/kernels/manifest.json
build_capture working/clock-probes "$PWD/working/clock-backend"
LD_LIBRARY_PATH="$PWD/working/clock-backend/build/bin:$CUDA_HOME/lib64" \
    python3 -B systems/moe/host_probe.py --capture working/clock-probes/pr_capture \
    --out working/probe "${common[@]}" "${shards[@]}" "$engram"
~~~

The capture deletes temporary logits on normal exit. Keep logs and Nsight archives private. Review summaries and aggregate timing tables separately before sharing.
