# DeepSeek on two sockets and two L40s

Four independent, streaming OpenAI-compatible chat requests traversed the complete DeepSeek V4.1 Flash 1214 graph. These are client measurements. The [fixed-route replay](MULTI_RESULTS.md#one-routed-layer) is a separate experiment.

**Reading the controls.** Switching from stock to the complete optimized stack produced a large gain. The queue alone had a small effect and changed sign across runs. The first experimental CUDA reduction changed one top choice in a teacher-forced check. The tables in the first section retain that historical run for inspection only. See the [corrected rerun](#corrected-cuda-reduction) and [per-layer traces](GRAPH_DIAGNOSTICS.md) for the current code.

## Four clients on the same CPU allocation

Five configurations ran seven sets each. All 35 accepted sets had four active slots. All 140 requests generated 384 tokens each, with at least 283 token increments per client in the common interval. There were eight retries due to traffic on the standby CPU service. Median rates are in token/s. Each column is computed from the original runs before rounding.

| Ordinary chat, 3 sets | C1 | C2 | C3 | C4 | Total | Slowest | End to end | TTFT (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Upstream, two replicas | 19.96 | 19.96 | 21.30 | 21.29 | 82.45 | 19.96 | 75.77 | 1.01 |
| Previous optimized profile | 36.65 | 36.71 | 36.46 | 36.71 | **146.99** | **36.46** | **139.23** | 0.54 |
| Same binary, queues off | 36.59 | 36.59 | 36.05 | 36.05 | 145.54 | 36.05 | 136.55 | 0.58 |
| Two live queues | 39.50 | 33.07 | 33.07 | 39.60 | 143.38 | 33.07 | 123.70 | 0.60 |
| Old CUDA sum, rejected | 36.33 | 36.43 | 36.33 | 36.33 | 145.42 | 36.33 | 137.70 | 0.54 |

The two-queue build increased the median simultaneous total by 73.90% over upstream. Disabling the queues in the same build was already slightly faster. **Enabling the queues changed the total by −1.48% on chat and −0.66% with fixed slot assignment.** The slow tail matters. Ordinary chat ended at 123.70 token/s wall-clock throughput on the queue path even though two clients decoded at nearly 40 each. The previous optimized configuration remains the preferred service on this host. No client sustained 100 token/s.

| Same settings, different requests | Fixed total | Fixed slowest | Fixed E2E | Review total | Review E2E | Review TTFT (s) |
|---|---:|---:|---:|---:|---:|---:|
| Upstream, two replicas | 81.26 | 19.61 | 74.08 | 87.18 | 40.43 | 16.26 |
| Previous optimized profile | 143.36 | 35.39 | 134.28 | 136.55 | 63.52 | 11.53 |
| Same binary, queues off | 138.97 | 34.02 | 129.66 | 133.63 | 63.13 | 11.41 |
| Two live queues | 138.05 | 33.84 | 126.17 | 130.11 | 60.77 | 11.50 |
| Old CUDA sum, rejected | 140.55 | 34.22 | 128.45 | 131.68 | 64.18 | 11.68 |

Fixed-slot results use three repetitions. The review case has only one set, with 1,045, 1,040, 1,048 and 1,044 prompt tokens respectively. For ordinary chat, one upstream set (seed 845) and one CUDA sum set (seed 951) reused 37–42 cached tokens after retries. Other ordinary sets reused one token. This affects input latency, so the fixed and review sets disable prefix caching.

### Why a nearly full GPU can show low activity

| Median during selected stages | GPU 0 | GPU 1 | CPU core equivalents |
|---|---:|---:|---:|
| Two queues, long input to first visible content | 19% | 19% | 104.5 |
| Two queues, ordinary simultaneous generation | 71% | 57% | 100.0 |
| Old CUDA sum, long input to first visible content | 20% | 19% | 104.1 |
| Old CUDA sum, ordinary simultaneous generation | 63% | 66% | 100.1 |
| Upstream replicas, ordinary simultaneous generation | 40% | 38% | 100.4 |

The two-queue configuration used 43,502 MiB per GPU process at readiness. The resident weights stay allocated while the host prepares its share, waits for work or services a long prompt. The large prefill path still runs the existing backend. Within small batches, the per-process counters show 223,111 calls to the live CPU executor, including 219,228 at batch size two. Across these counters 915,075 expert rows were assigned to CPU and 1,851,393 to GPU. That is 33.08% of counted rows on CPU. A row count gives neither the fraction of arithmetic nor its duration. Both workers reached all 40 layers without a recorded unsupported live graph.

### Numerical checks

In a separate diagnostic pass, [360 live comparisons](runtime/data/graph-check.ndjson.gz) recomputed CPU outputs from the same inputs. All 160 layer checks for batches 1 and 2 agreed exactly by value. Batch 8 reached a maximum relative L2 error of 8.854 × 10⁻⁸. A second [mask test](moe/live_test.cpp) checked 320 executions across 40 layers, with 8,857,600 active floats matching and 10,803,200 masked floats left untouched. The [standalone CUDA join test](moe/join_test.cu) matched its ordered reference on 5,898,240 values per GPU in 256 cases on each card.

The single-client 64-token greedy check produced matching response hashes for `before`, `off` and `graph2`. The original experimental CUDA sum produced a different hash. Even the previous profile can change its output across longer concurrent trials. Operator checks alone do not establish identical end-to-end generation.

## Separate direct llama.cpp comparison

When another workload began using GPU memory during warmup of the single-process control, the original comparison stopped. We discarded that warmup. A separate run used **the same 96 compute cores and 16 helpers** across its two configurations, with other GPU activity present, on the same host. Both versions used the same 256-token cap, three repetitions of each workload, and the same input and generation settings within each workload. No rates from these runs are pooled with the 104-core results.

| Shared host | C1 | C2 | C3 | C4 | Total | End to end | TTFT (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary, upstream direct | 15.23 | 15.23 | 15.17 | 15.17 | 60.79 | 55.22 | 1.73 |
| Ordinary, two live queues per replica | 33.18 | 34.02 | 33.18 | 33.89 | 134.61 | 123.72 | 0.60 |
| Fixed, upstream direct | 14.78 | 14.78 | 14.78 | 14.84 | 59.17 | 52.19 | 2.21 |
| Fixed, two live queues per replica | 32.13 | 32.26 | 31.85 | 31.98 | 128.27 | 114.30 | 0.87 |

The upstream control used a single `llama-server` process spanning both GPUs with layer splitting, four slots and a 69,400 MiB expert cache. Clients connected directly to it. With caches on multiple devices, [upstream init_host_part](https://github.com/ggml-org/llama.cpp/blob/525dba5653262812d0a607e9ef1d81a9c74a2fee/src/llama-moe-cache.cpp#L1771-L1780) declines the single-device host callback path. The two replicas each own a separate device cache, run their own attention and KV state and receive two requests. The 2.21× gain on ordinary traffic describes this entire change of deployment. The two-replica upstream and on/off controls above are essential for interpretation.

## Corrected CUDA reduction

The corrected kernel uses the pinned backend's sequence of one multiply followed by five fused multiply-adds. [All 6,205,440 logits](GRAPH_DIAGNOSTICS.md) agreed by value with the same-build control for two fixed prefixes over 24 steps. The 64-token single-client check now also agreed for the three paths.

This was a fresh series of 18 groups and 72 streams, with three repetitions per workload, 96 compute cores, 16 helpers, two L40s and 256 tokens per client. Other processes used 440 and 446 MiB on the cards at the end of each request set. All four clients overlapped for at least 222 token increments each. The profiles ran in order `graph2`, `join2`, `off`. There were no excluded attempts.

| Corrected build | C1 | C2 | C3 | C4 | Total | End to end | TTFT (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary, queues off | 34.10 | 32.91 | 34.24 | 32.91 | 134.11 | 120.84 | 0.63 |
| Ordinary, two queues | 35.85 | 32.53 | 32.67 | 35.99 | 135.26 | 119.77 | 0.61 |
| Ordinary, queues and fused sum | 35.79 | 33.55 | 33.55 | 35.79 | 138.87 | 123.39 | 0.61 |
| Fixed, queues off | 31.94 | 32.07 | 33.00 | 32.87 | 129.87 | 114.89 | 0.83 |
| Fixed, two queues | 32.40 | 32.40 | 33.75 | 33.75 | 132.32 | 116.22 | 0.85 |
| Fixed, queues and fused sum | 32.66 | 32.66 | 33.46 | 33.60 | 132.38 | 116.95 | 0.84 |

Ordinary totals increased 0.86% with the queues and 3.55% with both changes, relative to the disabled control. Replica assignment differed across ordinary requests. With slot IDs fixed, enabling the CUDA sum on top of two queues changed the total by only 0.05%. The observed ranges overlap. This small sample does not justify switching the default. The [three matched controls](runtime/data/corrected/graph.ndjson.gz) stand alone. Comparing them directly to a different run would mix hardware occupancy, start order and build changes.

For this rerun, median GPU activity in the common ordinary decode interval was 73% / 69% with queues off, 73% / 73% with queues on, and 71.5% / 72.5% with both changes. It fell to 5–7% during loading and teardown. [Sampled GPU activity](runtime/data/corrected/graph-devices.ndjson.gz) includes all processes on each card.

## What runs in the graph

Each replica serves two sequences. The router selects six experts per token. The GPU evaluates the rows resident on that card. The existing llama.cpp side stream publishes the activation and a mask of host expert IDs. The [live callback](kernels/pr_live.hpp) attaches to `llama_moe_cache::impl::serve` and consumes the actual per-layer graph, IDs and mapped result address. It accepts compatible gate, up, clamped SwiGLU and down graphs for batches 1–8. The existing backend still handles larger batches. Attention, KV management, tokenization, sampling and the GPU resident branch are provided by llama.cpp.

```text
GPU 0 and socket 1, two requests        GPU 1 and socket 0, two requests
                  |                                    |
            separate replica                      separate replica
                  |                                    |
             each replica executes the following 40 times
                  |
       current input, expert IDs and weights
                  |
       +----------+---------------------------+
       |                                      |
  resident CUDA work                mapped host ticket
       |                                      |
       |                        group repeated IDs by owner
       |                            /                 \
       |                     CPU queue 0          CPU queue 1
       |                            \                 /
       |                         host-owned output rows
       +-------------------+------------------+
                           |
                   ordered weighted sum
```

[LivePlan](moe/live_plan.hpp) groups duplicate IDs, visits larger groups first and minimizes the projected rows per worker. [Worker](moe/worker.hpp) publishes one ticket at a time. [fan_out](moe/fanout.hpp) submits before waiting and drains all jobs on failure. Workers prefer their own tiles, then steal unclaimed work. Each ready down projection consumes nine 256-element intermediate blocks. All jobs finish before the mapped buffer can be reused. Idle workers can park between requests. The two sockets do not jointly compute a single token in this service layout.

Two configurations use this same CPU code. `graph2` retains the backend host add, weighting and reduction. `join2` also runs an [experimental CUDA kernel](kernels/pr_join_kernel.cuh) which reads the mapped CPU output, applies six router weights and accumulates in order. The input ticket remains a dependency of this kernel. The model files stay unchanged throughout.

## Test design

* Two 96-core EPYC 9654 processors, SMT off, 1 TiB RAM, two L40s on socket 1. All profiles in a comparison use the same CPU list with 104 compute cores and 16 reserved helpers. The dual replicas each use 52 compute cores plus 8 helpers. For a direct two-card run there is one process and 104 compute threads.
* [Pinned upstream](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee), CUDA 12.6 and SM 89. All runs use the [same five GGUF splits plus Engram](README.md#weights). Context capacity is 262,144 tokens per slot, four slots total. Reasoning is disabled. Each replica gets a 34,700 MiB expert cache.
* The matched two-replica control (`stock`) uses unchanged upstream binaries and the same Python gateway. The previous optimized build (`before`) uses the bulk path. The three new modes use a single build with a static expert map and a host ticket for decode. The `off` mode still includes earlier kernel, placement, CPU operator and server changes. **Use graph2 versus off to estimate the incremental queue effect.** Comparing with stock changes multiple mechanisms together.
* The test driver waited for idle slots, warmed four streams for 128 tokens and issued a separate single-stream 64-token check. There is no reference recomputation or profiling inside the timed requests. Trials that overlapped work on the standby CPU service were logged and retried. Each trial requires four observed active slots and at least 64 token increments on every client during the shared interval. Traffic goes to a loopback-only endpoint.
* In each profile, three fixed-length request sets alternate with three natural chat sets, followed by one code review set. Each set contains four different prompts. The fixed group uses greedy decoding, pinned slot IDs, no prompt cache and 384 output tokens per client. Natural traffic uses temperature 0.45, top-p 0.95, a 384-token cap and normal stopping. The code review uses four questions with [the worker source](moe/worker.hpp) as context, disables prefix caching and retains normal sampling. Normal chat uses default cache behavior. A retry of a prompt can hit the prefix cache.
* `C1`–`C4` are client IDs. Ordinary requests can change replicas. Let `a` be the latest first visible response and `b` the earliest last token timestamp. Each rate is the client's increase in cumulative SSE token count over `(a,b]` divided by `b-a`. This handles chunks containing multiple tokens. Per-client medians and the median of the four-client sum are computed independently. The slowest rate is the median of the within-trial minimum. End-to-end throughput includes input processing, queuing, generation and completion through the final stream close. TTFT is the median time to first visible content across all requests.
* The dataset is small, sequential and specific to this machine. Sampling can change later routes and output length. The previous optimized configuration was rerun on the same 104 compute cores. The production thread count is higher. No accuracy or reasoning scores are implied.

## Recompute the results

Python 3.10+ can audit the client events, dispatch counters and stage samples offline.

~~~bash
python3 -B systems/runtime/graph_report.py
python3 -B systems/runtime/graph_report.py --shared
python3 -B systems/runtime/graph_util.py
python3 -B systems/runtime/graph_util.py --data systems/runtime/data/shared
python3 -B systems/runtime/graph_report.py --corrected
python3 -B systems/runtime/graph_util.py --data systems/runtime/data/corrected
python3 -B systems/moe/check_logits.py
python3 -B systems/runtime/test_graph.py
python3 -B systems/moe/test_trace.py
~~~

[Client events](runtime/data/graph.ndjson.gz) contain cumulative counts, timings, slot activity and anonymous replica IDs. [Dispatch counters](runtime/data/graph-dispatch.ndjson.gz) include warmup, diagnostics outside the timed sets and excluded attempts. Counters are cumulative, so use the last record from each process. [Device samples](runtime/data/graph-devices.ndjson.gz) use seconds since the Unix epoch. The two GPU arrays contain used MiB, GPU activity %, memory activity %, watts, °C and SM clock MHz. CPU usage is the change in per-process CPU seconds divided by elapsed seconds. It includes spin waits. [Build and allocation records](runtime/data/graph.json) contain file digests, launch order, readiness memory, CPUs and the excluded trial IDs. The counters and client traces contain no answers, credentials or model weights.

The per-second readings come from [NVIDIA System Management Interface](https://docs.nvidia.com/deploy/nvidia-smi/index.html). GPU activity describes the fraction of the sampling interval during which a kernel executes. Its value alone cannot distinguish host waits, kernel efficiency or arithmetic throughput. Stage attribution uses only complete samples within the interval and leaves a margin for the UTC start time being rounded down to a second. The long-input stage ends at the **first** visible answer from any client. It includes request processing and time to the first generated content.

For live diagnosis, read the two GPU counters and the number of busy slots next to each process's CPU usage and maximum runnable wait fraction. The optional PID list should contain the local llama-server processes you own. A thread with a large runnable wait is waiting for CPU scheduling. This metric excludes voluntary sleeps. A value near zero can also result from a kernel with scheduler accounting disabled.

~~~bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv -l 1
LLAMA_API_KEY="$(cat working/service.key)" python3 -B systems/runtime/graph_watch.py \
  --port 18767 --pid "$WORKER0" "$WORKER1" --samples 30
~~~

## Rebuild and repeat

Follow [build and weight preparation](README.md#build) to set up the compiler, local runtime image, `working/llama.tar.gz`, weight directory, and a private key file. Use empty output directories. For the CPU and CUDA kernel tests point `POCKETROUTE_LLAMA` at the live tree.

~~~bash
set -euo pipefail
build=(systems/kernels/build_clean.sh working/llama.tar.gz)
inputs=(systems/kernels/llama-ds41.patch systems/kernels/manifest.json)
PR_UPSTREAM=1 bash "${build[@]}" working/stock "${inputs[@]}"
bash "${build[@]}" working/previous "${inputs[@]}"
PR_LIVE_BUILD=1 bash "${build[@]}" working/live "${inputs[@]}"
CPUS=$(python3 -B systems/runtime/cores.py 120 | tr ' ' ',')
common=(--image pocketroute:local --weights "$WEIGHTS" --port 18767
        --key-file "$PWD/working/service.key" --threads 104 --cpu-list "$CPUS")
python3 -B systems/runtime/launch_pair.py "${common[@]}" \
  --bin "$PWD/working/live/build/bin" --profile graph --graph-lanes 2
~~~

The command prints a preview. Reserve the selected physical cores for the entire comparison. Append `--run` to start a foreground service. Run each profile separately on the same two reserved cards. Wait for a healthy service, run the client in another shell, then shut down that service cleanly before starting the next one.

| Trace tag | Build | Additional launcher flags |
|---|---|---|
| before | previous | `--profile flow` |
| join2 | live | `--profile graph --graph-lanes 2 --graph-join` |
| off | live | `--profile graph-off` |
| graph2 | live | `--profile graph --graph-lanes 2` |
| stock | stock | `--profile upstream` |
| native | stock | `--profile native` |

~~~bash
TAG=graph2
LLAMA_API_KEY="$(cat working/service.key)" python3 -B systems/runtime/graph_workload.py \
   --tag "$TAG" --port 18767 --block 0 --repeats 3 --limit 384 --control \
   --output "working/$TAG.ndjson"
python3 -B systems/runtime/graph_report.py working/graph2.ndjson
~~~

Pass all matching client files to the report to check for missing pairs and changes in workload. The client refuses busy slots at the start. Other background work on the machine should be monitored independently. `--graph-check` recomputes the CPU reference on the first miss of each observed batch size and layer. Use it only in a separate diagnostic run.

To repeat the direct control, use 112 IDs from `cores.py` and `--threads 96` for **both** `native` and `graph2`. Change the workload flags to `--block 1 --repeats 3 --limit 256 --control --skip-review`. See the [separate client events](runtime/data/shared/graph.ndjson.gz) and [worker allocations](runtime/data/shared/graph.json).

To repeat the corrected comparison, use those 96-core settings for `graph2`, `join2` and `off` on the current live build. The original reduction is preserved in commit `86f2c5f` for historical inspection. The current `--graph-join` selects the corrected kernel.
