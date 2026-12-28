# Where does a routed token wait?

The numbers here come from one two-socket EPYC 9654 machine with SMT disabled, 1 TiB of host RAM and two NVIDIA L40s. Both GPUs are attached to socket 1. Lane 0 uses GPU 0 and socket 1. Lane 1 uses GPU 1 and socket 0. Each lane has 60 compute threads and two input sequences. The FFN test reserves one additional core per lane for the optional GPU submission thread.

[Build and reproduce](README.md) · [中文导读](guide.zh.md) · [CPU and PCIe probes](transport/README.md) · [Input texts](moe/prefixes.txt)

## What the FFN test measures

A CPU forward pass through the [community GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/02631ea947c2548e52b520d72a8fe63d43804bf5) captures the last input step of each sequence. The two pairs of fixed prefixes are A+B and C+D. Run 0 puts A+B on GPU 0. Run 1 swaps the pairs. The samples contain 40 layers, six selected experts per token and 384 candidate experts in each layer. The [resident set](moe/residency.txt) has 98–105 experts per layer. Across both lanes, 411 of the 960 assignments run on the CPU. An assignment is one token visiting one expert. An expert used twice counts twice.

* The [timer](moe/pipeline.hpp) starts with normalized inputs and route information on the GPU. It includes the input transfer, two compute branches, the return path, weighted reduction and final stream synchronization. It ends with the result on the GPU.
* The timer excludes model loading, routing, attention, shared experts, KV operations, token sampling, HTTP and pair alignment. The selected weights stay in memory, and the same inputs and active expert slices are reused. Repeated cache hits can make this cheaper than a changing production sequence.
* A shared memory counter aligns paired starts outside each timer. Each case runs eight warm-up iterations and 31 timed repetitions per layer and lane. The table takes each layer's median wall time, sums the 40 medians within a lane, then reports the slower lane. These are **milliseconds per routed FFN replay**, not a token rate. The two workers run independently in the server.
* V1 shuffles three schedules inside each of two fixed layout blocks. V2 shuffles all 15 combinations together per iteration. The CPU study shuffles three plans with the transport fixed. Each comparison uses its own control. The six files contain 119,040 lane-level timings. Repeated measurements of four prefixes do not establish population-level confidence.

## GPU submission and data movement

| V2, same static placement | A+B on GPU 0 | C+D on GPU 0 |
|---|---:|---:|
| Full staged return, serial | 18.113 | 18.125 |
| Full staged return, async stream | 15.088 | 14.984 |
| Full direct DMA, async stream | 13.883 | 13.799 |
| Contiguous active spans, async stream | 13.753 | 13.764 |
| Mapped CPU output, async stream | **13.506** | **13.447** |
| Mapped CPU output, submission thread | 13.509 | 13.417 |

Serial waits for the input and the GPU branch before CPU execution. Overlap delegates GPU work to a persistent thread, while stream submits directly with `ggml_backend_graph_compute_async`. Both defer the join. The two asynchronous variants trade places in the final rows. These data support overlap without establishing a winning submission method.

Only changing the schedule with the same staged path reduced the slower lane by **16.7% and 17.3%**. Changing both schedule and buffers reduced it by **25.4% and 25.8%**. In both runs, the full staged asynchronous path beat the full staged serial path in all 80 lane/layer medians.

The staged path copies an activation and row IDs through pinned buffers. For a pair of tokens this is 41,008 bytes inbound to the CPU and up to 245,760 bytes returned. Direct DMA pins the graph buffers themselves. Spans copies contiguous active runs. Mapped reduction lets the CUDA kernel read just the selected CPU rows over PCIe and removes the explicit return copy. Mapped memory still involves data traffic. Its reported reply bytes are logical payload, not a PCIe counter. In an earlier test V1, compacting the returned rows changed the asynchronous full staged result from 15.234 to 14.585 ms and 15.246 to 14.528 ms.

### Account for the difference

Each [component breakdown](moe/waits.py) uses the **whole trial at the median total duration** within each lane and layer. Adding independent medians of each component would not necessarily recover that total. The table is V2 run 0, lane 1. Rounding can change the last digit.

| Path | Before CPU | CPU | Reply submission | Late join | Finish and small gaps | Total |
|---|---:|---:|---:|---:|---:|---:|
| Staged serial | 3.934 | 12.556 | 0.545 | 0.003 | 1.075 | 18.113 |
| Staged stream | 1.115 | 12.354 | 0.560 | 0.086 | 0.973 | 15.088 |
| Direct stream | 0.393 | 12.292 | 0.147 | 0.081 | 0.971 | 13.883 |
| Mapped stream | 0.385 | 12.332 | 0.003 | 0.113 | 0.674 | 13.506 |

The serial GPU wait is **before CPU**, which also includes dispatch and input handling. The late join begins after the CPU reply has been issued. Finish includes reduction, transfer completion and the final synchronization. These are host wall times. The optional `card_span_us` and `intersection_us` describe the submission thread's host call window and its intersection with the CPU branch. A value of −1 marks an unavailable window. No field measures pure GPU kernel time.

## Releasing CPU work by dependency

[CpuTeam](moe/cpu_team.hpp) groups two visits to the same expert, divides gate and up projections into tiles and computes the clamped activation. The last producer of each 256-element block converts it to Q8_K. Nine blocks complete a 2,304-element input to the down projection. The last block publishes an expert index with release semantics. A consumer must observe it with acquire semantics before using that input.

| Separate CPU experiment, mapped return and stream submission | A+B on GPU 0 | C+D on GPU 0 |
|---|---:|---:|
| Existing graph | 14.334 | 14.165 |
| Same new tiles, common barrier | 13.278 | 13.289 |
| Same new tiles, release per expert | **12.198** | **12.155** |

The barrier-only comparison reduced time by **8.14% and 8.54%**, with 78 of 80 lane/layer medians improving in each run. Workers claim all gate/up tiles before taking down work. A ready expert can start its down projection while other workers still finish the remaining tiles. Buffer reuse and the final graph join still require synchronization. Adding these percentages to the V2 results would mix different baselines.

An earlier CPU trial was discarded. An unused polling thread competed with the submitting core, and paired launch skew reached several milliseconds at p95. GPU submission threads now start on demand. We also reselected idle physical cores. In the two included CPU runs the p95 start offsets were 0.291 and 0.290 µs. [Strict checks](moe/report.py) require a median of at most 2 µs and p95 of at most 5 µs for each ten-layer block. Maxima and raw outliers remain in the tables. See [thread masks](moe/data/cores.json) for V2 and the CPU study.

## Correctness and integration

* Each placement has an independent reference built from two unmixed serial executions, one per backend. The [replay](moe/replay.cpp) also compares the result bytes across schedules. All included cases had zero change across schedules and zero relative L2 error against the placement-specific reference. The maximum relative L2 against the pure CPU path was **0.0205590112**. CPU and CUDA have different low-precision implementations. This check makes no statement about answer quality.
* [The backend extension](kernels/pr_flow.inc) fuses eligible gate, up, activation and down nodes. It checks the graph's intermediate consumers, shapes and storage. A fallback handles other graphs. We ran [mask tests](moe/mask_test.cpp) on 4,044 graph executions, including complementary masks and prefilled output buffers. All 124,231,680 active floats matched bitwise. All 124,231,680 inactive floats were zero. With the extension enabled, the captures of both prefix pairs matched the original 40 layer files per pair byte for byte.
* A clean CUDA build passed an additional 150 layer-18 timings across all 15 variants and 1,200 timings across all 40 layers with the three CPU plans. The placement oracle had zero deviation. These functional checks are excluded from the timing tables.
* A separate CPU-only loopback server handled four simultaneous slots, each returning HTTP 200 and two generated tokens. A following single-slot test logged 80 width-one fusion calls across two model evaluations. This verifies activation in the HTTP path. It does not measure throughput on two GPUs.
* The service profile `flow` selects the CPU extension. The transport matrix including mapped reduction is a separate standalone executor. The previously deployed four-slot service uses `release`. End-to-end results from that service cannot be assigned to the new operator.

## Full CPU graph control

For an end-to-end operator check we also ran two concurrent **CPU-only** processes on the same host with CUDA disabled. Each process handled two sequences with 60 pinned compute threads. For each of the [four lines](moe/prefixes.txt), the loader prefills all but its last 24 tokens. Every following step feeds the known next input, so both implementations see identical sequences even if their outputs disagree. There is no answer sampling. We exclude the first four steps from timing summaries and retain all 24 for comparison.

In ABBA order, A denotes the ordinary CPU graph and B enables the fused CPU operator. The two assignments use ABBA and BAAB respectively. We measure from the first worker starting a step to the last worker completing that step. The timer includes the real model graph with attention, expert routing, KV updates and output logits. Pair alignment, loading, prefill, validation and file writes are outside the timer. Both CPU processes start a new model for each run. The raw [384 timings](moe/data/cpu-steps.csv) include the synchronous control's start offsets. The p95 offset was 0.30 µs. See the [CPU lists](moe/data/step-cores.json).

| Assignment | A p50 | B p50 | A p95 | B p95 |
|---|---:|---:|---:|---:|
| A+B on socket 1 | 116.843 | 117.364 | 124.079 | 122.727 |
| C+D on socket 1 | 117.098 | 116.756 | 124.053 | 121.024 |

The paired step median **rose 0.45% and fell 0.29%**. This test shows no consistent median speedup. It sends all routed experts to the CPU and processes changing inputs and routes, unlike the hybrid FFN experiment. Each p95 pools only 40 measured paired steps per condition. The tail differences need more replication. All 86,876,160 FP32 logits compared with the first two files matched byte for byte. This validates execution equivalence on the particular inputs.

### Placement control on the full CPU graph

A socket's CPU affinity does not set the home of existing mapped weight pages. During isolated checks, Linux NUMA accounting for the benchmark's five GGUF mappings reported about 46.8 GiB on node 0 and 82.5 GiB on node 1. These resident sizes cannot tell us the share of remote reads.

We held both CPU operators on and changed one thing in a **second ABBA / BAAB study**. In the treatment condition, lane 1 used a first-touch private copy on socket 0 of all 120 routed weight tensors. The other lane continued using the mapped weights. Both conditions used the [same two CPU lists](moe/data/copy-cores.json) within this study. The other experiment used its own masks. Loading and byte verification are outside the step timer.

| Assignment | Mapped p50 | Copy p50 | Mapped p95 | Copy p95 |
|---|---:|---:|---:|---:|
| First input pair on socket 1 | 117.125 | 114.322 | 123.143 | 123.682 |
| Second input pair on socket 1 | 117.015 | 114.684 | 120.921 | 115.777 |

Medians improved **2.39% and 1.99%**. Of the 20 input positions per assignment, 17 and 19 had a lower mean across the two repeats with a copy. The tail did not improve consistently. Every compared logit matched byte for byte. The extra allocation was 132,391,895,040 bytes (123.30 GiB). Median copy and verification time was 4.620493 seconds at startup. These gains do not close the whole socket gap. This control changes memory location and ownership, has a large capacity cost and stays off by default. [Raw results](moe/data/cpu-copy.csv) retain all 384 lane-level observations.

## Inspect the records

~~~bash
python3 -B systems/check.py
python3 -B systems/moe/step_report.py systems/moe/data/cpu-steps.csv
python3 -B systems/moe/step_report.py systems/moe/data/cpu-copy.csv
python3 -B systems/moe/report.py --strict systems/moe/data/ffn-*.csv.gz
python3 -B systems/moe/waits.py systems/moe/data/ffn-v2-*.csv.gz systems/moe/data/ffn-flow-*.csv.gz
~~~

| Dataset | Run 0 | Run 1 | Rows per run |
|---|---|---|---:|
| V1 | [CSV](moe/data/ffn-v1-0.csv.gz) | [CSV](moe/data/ffn-v1-1.csv.gz) | 14,880 |
| V2 | [CSV](moe/data/ffn-v2-0.csv.gz) | [CSV](moe/data/ffn-v2-1.csv.gz) | 37,200 |
| CPU | [CSV](moe/data/ffn-flow-0.csv.gz) | [CSV](moe/data/ffn-flow-1.csv.gz) | 7,440 |
