# Sonata

**Sonata is an experimental inference engine for machines with more host RAM than GPU memory.** It runs text decoders from local safetensors. You can split layers across devices, compute routed experts on the CPU, stream selected experts onto a GPU or replicate a small model to serve independent chats. A separate backend coordinates GGUF servers.

[中文快速上手](docs/mistral.zh.md) · [论文与实验设计](docs/research.zh.md) · [Mistral checkpoints and measurements](systems/mistral/README.md) · [Nano CUDA engine](systems/nano/README.md) · [GGUF](systems/GENERAL.md) · [Scheduling experiments](docs/scheduling.zh.md)

## Try a text model

Start with a checkout and a clean Python environment. The basic installation and these checks work offline once the package is installed. They do not need a GPU or model weights.

~~~bash
python -m pip install .
sonata doctor
sonata models --summary
sonata models Ministral
sonata models --task text --tested
sonata fit --ram-gib 64 --gpu-gib 16 --slots 4 --tested --fits-only
sonata fetch Ministral-3-3B-Instruct-2512-BF16 --plan-only
~~~

For inference, install the PyTorch build for your hardware first. Then install the chat extra. Check the [model card](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) and license before downloading. This example downloads about 7.17 GiB of weights. A CPU run in FP32 needs additional host RAM.

~~~bash
python -m pip install ".[chat]"
sonata fetch Ministral-3-3B-Instruct-2512-BF16 --output models/mini
sonata doctor models/mini --headers
sonata generate models/mini --chat --prompt "Explain an LRU cache in two sentences."
sonata serve-text models/mini --slots 4 --capacity 2048
~~~

In another shell, run `sonata chat` or `sonata chat "How does batching work?"`. The service binds to loopback, creates a local key and implements a subset of the OpenAI chat API. Use the [tested two-GPU settings](systems/mistral/README.md#two-independent-replicas) for W4 CUDA serving. For heavier checkpoints try [host experts or bounded staging](systems/mistral/README.md#expert-placement).

Use `sonata models --task text --tested` to show full-weight runs and `sonata models --vision-layout` to find checkpoints with a checked image tower. The [catalog](sonata/mistral_models.json) also covers audio, embedding, forecasting and draft checkpoints. A successful layout check verifies tensor names, dimensions and data types. It cannot establish output quality or speed. [Commands and evidence by task](systems/mistral/README.md#other-tasks)

In a four-client test of the [v0.9.0 wheel](https://github.com/sooont/Sonata/releases/tag/v0.9.0) on two RTX 4080 SUPER cards, the 3B and 7B models each passed all 16 short groups. Every response finished naturally and every stream reached 100 visible token/s or more including prompt time. Each card held its own W4 replica. Larger models, expert offload and longer prompts have different costs. [Timings, caps and quality checks](systems/mistral/README.md#four-client-measurements)

## Check a Mistral revision

Use `sonata models --summary` for a count by task. The [Mistral catalog](systems/mistral/README.md#what-has-been-tested) includes 72 pinned public configurations. Each has a file-layout check, a shape-only forward pass and a numeric check on one real matrix slice. Use `--tested` for the smaller set with full weights. Image input has its own filter, `sonata models --task vision --tested`. The [Chinese guide](docs/mistral.zh.md) explains how to read the measurements.

## Larger sparse models

The specialized Nano engine overlaps attention and routed work. It includes its own quantizer, kernels and a calibrated [dual Ada preset](systems/nano/README.md#four-slot-preset). Its speed figures below count reasoning differently from the dense chat tests.

[Four-stream comparison](systems/nano/COMPARISON.md) · [Matched weights](systems/nano/RESULTS.md) · [Reproduce the comparison](systems/nano/README.md#matching-w4-weights-across-engines) · [中文原理与实验](systems/nano/guide.zh.md)

On two 16 GiB RTX 4080 SUPERs, the slowest of four concurrent chats reached **106.85 token/s end to end** across three trials (median). All four returned visible text. The 256-token limit included thinking, and every stream reached that limit. In the same short test, Basalt-Ada in peer mode with speculation measured 69.55. Strata serialized generation and returned no visible text before the limit. Quantization, reasoning and cache settings differ. See [raw timings and test scope](systems/nano/COMPARISON.md#service-comparison).

With [mixed precision](systems/nano/PRECISION.md), the engine keeps 896 selected experts in their source MXFP4 format. On [32 distinct prompts](systems/nano/COMPARISON.md#thirty-two-different-requests), all eight groups of four returned visible answers and stopped before the limit. The median slowest stream was **104.68 token/s** including thinking, **16.45** for visible tokens including all waiting, and **117.41** during overlapping visible generation. The service capped thinking on 31 of the 32 requests. See [math accuracy and limitations](systems/nano/RESULTS.md#reconstruction-and-numeric-accuracy).

In an earlier [matched W4 and IQ2 comparison](systems/nano/RESULTS.md) the native worker delivered 105.55–105.83 token/s in the common generation interval versus 76.95–77.26 for stock llama.cpp. Cold long inputs remain a bottleneck. [中文调度实验与复现](docs/scheduling.zh.md)

The [Nano implementation](systems/nano/README.md) reads the pinned Mistral safetensors directly, fits IQ2_XXS expert weights, and schedules the attention and expert branches independently. Compare resident experts, CPU computation, host-to-GPU staging and a second GPU. [中文实验指南](systems/nano/guide.zh.md)

[DeepSeek four-stream results](systems/GRAPH_RESULTS.md) · [Run a GGUF](systems/GENERAL.md) · [Replica comparison](systems/MULTI_RESULTS.md) · [Live C++ executor](systems/kernels/pr_live.hpp) · [中文导读](systems/guide.zh.md)

The GGUF service uses [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee) for model loading, attention, KV storage and generation. Sonata handles CPU affinity, GPU grouping, admission, slot translation and prefix routing. Stock `llama-server` works for the general service. The optional CPU decode operator and fixed-routing C++ experiments target DeepSeek V4.1 Flash 1214.

## Try the asynchronous scheduler

`sonata` uses a Core to describe a resource by its supported operations, available memory, locality and concurrency. A core may be a pool of physical CPU cores or a device. The scheduler only needs dependencies and costs. Each backend still has to implement the operations. See [how the scheduler works in Chinese](docs/scheduling.zh.md).

~~~bash
python -m pip install .
sonata inspect --host-only
sonata demo
python -B systems/nano/check_results.py
~~~

These run on Python 3.10+ with no model download. The demo submits four inputs to two queues and checks the merged results. For real inference the [Nano adapter](systems/nano/README.md) needs PyTorch, CUDA, compiled operators and model weights. It can run a fixed plan or calibrate against several placements on the target hardware. The [GGUF service](systems/GENERAL.md) has its own launcher. A new model needs a validated graph and kernels before it can use the native path.

## Plan a GGUF service

On Linux or WSL2, use Python 3.10+ to inspect placement without starting a service. The planner uses visible cores and CUDA devices. On shared hardware, first restrict it to your allocation.

~~~bash
python3 -B systems/runtime/launch.py --gpus auto --replicas auto --slots 4
python3 -B systems/runtime/launch.py --gpus none --replicas 1 --slots 6
python3 -B systems/runtime/evidence.py
~~~

One replica can span several GPUs by layer. Multiple replicas own disjoint cores and disjoint groups of GPUs. A CPU-only plan is valid. The [launcher](systems/runtime/launch.py) defaults to one model copy, and a single replica skips the HTTP relay by default.

On two L40s with six reserved CPU cores, two replicas of SmolLM2-135M Q4_K_M served **879.30 token/s** across four fixed-length requests, compared with **680.32 token/s** for one upstream process spanning the cards. Each process offloaded 12 layers. Direct clients splitting traffic between the same two copies performed similarly to the gateway. [All nine comparisons](systems/MULTI_RESULTS.md) include slower configurations, the additional memory cost of replication and the scope of the measurement.

## A two-socket DeepSeek example

```text
          four independent client streams
                         │
             admission and prefix routing
               ┌─────────┴──────────┐
         two sequences          two sequences
          GPU 0 + CPU 1          GPU 1 + CPU 0
               │                      │
               └── each worker runs ──┘
                       router
                   ┌─────┴──────┐
             resident rows   other rows
                 CUDA        CPU team
                   └─────┬──────┘
                    reduction
```

Both GPUs attach to socket 1 on the measured machine. Worker 1 reaches its CPU team across sockets. Within a worker, CPU and GPU branches can overlap. Within the CPU branch, the last producer of each 256-element block quantizes it. After all nine blocks of one expert are ready, workers can start its output projection while the remaining experts finish their input projections.

The [live path](systems/GRAPH_RESULTS.md) shares the placement rule and worker protocol with the C++ replay. Each GPU handles two independent requests. The [CPU plan](systems/moe/live_plan.hpp) changes on every layer and step. An optional CUDA experiment combines the returned rows and the six router weights. Both extensions are opt-in. The upstream build, the previous service, the same binary with the queues disabled and both experimental paths are measured separately.

On the 104-core comparison, the four simultaneous chat streams reached **39.50, 33.07, 33.07 and 39.60 token/s** with the live queues. Median combined throughput rose from 82.45 on two upstream replicas to 143.38. The same optimized build with queues disabled reached 145.54. Most of the improvement was already present before enabling the new scheduler. A separate [96-core rerun](systems/GRAPH_RESULTS.md#corrected-cuda-reduction) checked the corrected CUDA sum. The [timing study](systems/GRAPH_DIAGNOSTICS.md) separates CPU handoff, execution and profiler overhead.

## Run the evidence checks

Python 3.10+ is enough to audit the recorded experiments without model weights or a GPU.

```bash
python3 -B systems/check.py
python3 -B systems/runtime/graph_report.py
python3 -B systems/runtime/graph_report.py --shared
python3 -B systems/runtime/graph_report.py --corrected
python3 -B systems/runtime/graph_util.py
python3 -B systems/moe/check_logits.py
python3 -B systems/moe/host_report.py
python3 -B systems/moe/report.py --strict systems/moe/data/ffn-v2-0.csv.gz
python3 -B systems/transport/summary.py systems/transport/data/dual-9654-l40.csv
```

## What changed on the measured host

Each cell below is the **slower worker's sum of 40 layer medians** in milliseconds. Each worker handles two sequences. The second column of results swaps the two batches between workers. Both runs use model activations from [four fixed prefixes](systems/moe/prefixes.txt).

| Routed FFN experiment | A+B on GPU 0 | C+D on GPU 0 |
|---|---:|---:|
| Serial execution, full staged reply | 18.113 | 18.125 |
| Asynchronous GPU submission, same reply | 15.088 | 14.984 |
| Asynchronous submission, GPU reads mapped CPU output | 13.506 | 13.447 |

A separate CPU experiment held the GPU schedule, data path and tiling fixed. Releasing work per expert reduced 13.278 to 12.198 ms and 13.289 to 12.155 ms. These experiments have independent baselines. They exclude attention, routing, shared experts, sampling and service queues. [Methods, caveats and raw results](systems/RESULTS.md) explain the scope.

The [full CPU graph control](systems/RESULTS.md#full-cpu-graph-control) includes changing inputs, attention, routing, KV updates and logits. It found no consistent median speedup from the new CPU operator alone. [Multi-device replay](systems/MULTI_RESULTS.md#one-routed-layer) measures the time to run one fixed set of experts with serial and parallel submission. This path remains separate from serving.

## Choose an entry point

| Goal | Start here |
|---|---|
| Serve a local model across CPU and GPU counts | [General launcher](systems/GENERAL.md) |
| Reproduce streaming DeepSeek and audit the four clients | [Full graph](systems/GRAPH_RESULTS.md) |
| Reproduce the original DeepSeek deployment | [Two workers, two slots each](systems/README.md#serve) |
| Test a new CPU kernel on real weights | [Capture, replay and mask testing](systems/README.md#replay) |
| Inspect NUMA, DMA and peer copies | [Transport measurements](systems/transport/README.md) |
| Read the minimal inference engine, W4 and KV cache | [Portable reference models](docs/reference.md) |
| Change compression or train a small model | [Quantization](docs/format.md) · [Pruning and distillation](docs/compression.md) |

The full-model runtime uses [community GGUF weights](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF). Bring your own copy. The project distributes code, numeric timing records and small reference models. Captured activations stay local.

## Compatibility

Sonata was previously called PocketRoute. The original checkpoint formats, CMake options, C++ headers, CLI alias, benchmark sample order and status route remain available. The name change does not require model conversion.

[MIT license](LICENSE) · [Upstream notice](systems/LICENSE.llama.cpp) · [Contributing](CONTRIBUTING.md)
