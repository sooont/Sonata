# PocketRoute

**CPU + GPU inference for sparse mixture-of-experts models.** Schedule routed experts across NUMA sockets and CUDA devices, replay a real FFN with fixed routing, and measure where each branch waits.

[Build and serve](systems/README.md) · [Measurements](systems/RESULTS.md) · [CPU scheduler](systems/moe/cpu_team.hpp) · [CUDA reduction](systems/moe/merge.cu) · [中文导读](systems/guide.zh.md)

PocketRoute adds a CPU decode operator and serving policy to a pinned [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee) backend. It also provides a standalone C++17 executor that reads selected expert slices from GGUF. The current target is DeepSeek V4.1 Flash 1214 on a Linux host with two EPYC 9654 sockets and two L40 GPUs.

## Where a request runs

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

## Run the evidence checks

Python 3.10+ is enough to audit the recorded experiments without model weights or a GPU.

```bash
python3 -B systems/check.py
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

The [full CPU graph control](systems/RESULTS.md#full-cpu-graph-control) includes changing inputs, attention, routing, KV updates and logits. It found no consistent median speedup from the new CPU operator alone. The hybrid service still needs its own end-to-end comparison before changing the default.

## Choose an entry point

| Goal | Start here |
|---|---|
| Serve four client streams | [Two workers, two slots each](systems/README.md#serve) |
| Test a new CPU kernel on real weights | [Capture, replay and mask testing](systems/README.md#replay) |
| Inspect NUMA, DMA and peer copies | [Transport measurements](systems/transport/README.md) |
| Read the minimal inference engine, W4 and KV cache | [Portable reference models](docs/reference.md) |
| Change compression or train a small model | [Quantization](docs/format.md) · [Pruning and distillation](docs/compression.md) |

The full-model runtime uses [community GGUF weights](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF). Bring your own copy. The project distributes code, numeric timing records and small reference models. Captured activations stay local.

[MIT license](LICENSE) · [Upstream notice](systems/LICENSE.llama.cpp) · [Contributing](CONTRIBUTING.md)
