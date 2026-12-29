# Mistral 5 Nano Preview measurements

For the updated scheduler and the comparison with Strata and Basalt-Ada, see [four simultaneous conversations](COMPARISON.md). The earlier measurements below preserve a controlled comparison against llama.cpp.

These are single-machine results from the native text worker. [Four-client records](data/runs.json) contain per-trial timings and counts. [Numeric evaluations](data/numeric.json) contain scores by public question index. [Reproduction instructions](README.md#matching-w4-weights-across-engines) cover the fast worker, GGUF export and stock control.

## Same fitted weights, different runtimes

Two 16 GiB RTX 4080 SUPER cards with no direct CUDA peer access, two Xeon Platinum 8168 CPUs, Linux, CUDA 12.5. We used the same host, both cards, four independent slots of 8,192 tokens each, local loopback SSE, and the same four [chat prompts](../runtime/questions.json) with lengths 77, 76, 77 and 67. Each row gives per-client medians across three trials, in token/s. The client submits all four requests together, samples at temperature 0.45 and top-p 0.95 with seeds 770 through 781, requests low effort and permits natural stops. Both servers use a reasoning budget of 96.

| Worker | Output limit | Client 1 | Client 2 | Client 3 | Client 4 | End-to-end range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock llama.cpp | 256 | 76.95 | 77.26 | 76.95 | 76.95 | 68.31–68.34 |
| Native | 256 | 105.55 | 105.68 | 105.55 | 105.83 | 91.83–91.88 |
| Stock llama.cpp | 1,024 | 76.60 | 76.68 | 76.60 | 76.60 | 73.99–74.01 |
| Native | 1,024 | 106.31 | 106.20 | 106.20 | 106.20 | 100.47–101.87 |

The client columns use the common generation window from the latest first token to the earliest last token. Each stream contributes only its own count increase within this interval. End-to-end throughput is that request's completion count divided by the time from submission to the response ending. Both include reasoning tokens. The first visible content arrived in roughly 1.30 s on the native worker and 1.70 s on stock for the shorter limit. The native worker cleared 100 per stream in all six simultaneous generation windows. End-to-end, it cleared that threshold on all streams in zero of three short trials and two of three longer trials. In the staggered test at 0, 1.5, 3.5 and 6 seconds, only two of three native trials had a four-way overlap. One request had already finished in the third trial. The missing interval remains null.

The stock control is [llama.cpp at 525dba5](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee). The matched GGUF was 27,434,691,808 bytes with SHA-256 `16005bac22423c6b561d87ca593797f64c736c25092505fd8657833a8c4ff211`. The artifact used the former project name in its metadata. Regenerating with a new model name changes the file digest even when every matrix matches. It contains 56 IQ2_XXS expert projections, 329 Q4_0 projections, one BF16 input table and 662 FP32 tensors. Expert bytes were compared with the fitted archive. The dense exporter verifies each dequantized value after layout conversion. The 37% gain for the short common window compares complete implementations, including scheduling, kernels, activation arithmetic, prefill and sampling. It cannot isolate any one change. Output strings may differ. Neither worker moved cold expert matrices to the host during this comparison. The native input lookup and inter-GPU staging used CPU memory.

## Long input is a different workload

A pilot with four distinct code-review inputs of 4,136, 4,132, 4,139 and 4,132 tokens crossed the 2,048-key sparse selection threshold. With a 256-token output cap, stock measured 73.17–73.49 per stream in the common window and 22.57–23.16 end to end. The native worker with 16,384 positions per slot and 2,048 recent GPU rows measured 74.33–74.62 and 12.60 respectively. Its first token took 16.55–16.90 s. This pilot used one trial, unequal slot capacities and a concurrent CPU evaluation during the native run. See `stockw31code` and `http32code`. It illustrates the cost of prefill and retrieval and cannot isolate offload overhead.

## Engine measurements with fixed decode work

These runs use greedy lockstep batches of four, 128 generated ids per request, separate prompt prefills, CUDA Graph replay and a 4,096-position capacity unless specified. The warm-up and first prediction are excluded from decode timing. EOS does not shorten the test. Each row reports the median per-lane throughput over three repeats. These rates exclude the HTTP server and client.

| Record | Configuration | Each, token/s |
| --- | --- | ---: |
| layer24 | W8 dense, IQ2 experts on the same GPU as their stage | 66.54 |
| native23 | Move the expert bank to the other GPU | 73.17 |
| fused26 | Also fuse operations during decode | 86.60 |
| w4r27 | Change dense projections to fitted W4 | 106.47 |
| router29 | Also move expert selection and input projection to the other GPU | 120.18 |

Earlier W8 trials placed 448 experts per device in host RAM and retained 128 recent K/V rows on GPU. Pinned weight staging measured 70.03 per stream (`mapped448r25`), CPU execution with 18 threads per socket measured 64.92 (`cpu448r25`). Both used a separate routing calibration set. At 32,768 positions per slot, short prompts measured 73.88 with GPU residence and 70.60 with host staging plus 256 recent GPU rows. The 32,768 figure is allocated capacity. The inputs in that comparison were short.

## Reconstruction and numeric accuracy

The [full GSM8K test set](data/full_numeric.json) has 1,319 cases, scored in the same deterministic order at temperature zero with a 512-token total limit. The first three runs used the same fitted W4 and IQ2 weights. The third and fourth use early routing, wide expert rows and the 96-token prompt graph. The fourth restores the original MXFP4 projections of 32 frequently selected experts in each routed block. The graph covers 813 of the 1,319 prompts.

| Configuration | Strict exact | Correct | Forced thinking stops | Natural answer stops | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier, budget 96 | 1,091 | 82.71% | 416 | 1,319 | 95,810 |
| Earlier, uncapped thinking | 1,226 | 92.95% | 0 | 1,299 | 130,056 |
| Wide rows, budget 254 | 1,226 | 92.95% | 69 | 1,319 | 121,036 |
| Frequency, 32 MXFP4 per block, budget 254 | 1,222 | 92.65% | 54 | 1,319 | 108,826 |

At a total limit of 512, the service's default thinking policy yields 254 tokens. We requested that budget explicitly. Compared with the earlier uncapped run, the all-IQ2 wide-row worker gained five answers and lost five. It generated 6.94% fewer tokens. Against the earlier budget of 96, it gained 139 and lost four. Changes in the input matrix shape and the thinking limit are confounded. Equal aggregate scores leave individual regressions and other domains untested.

Against the third row, the frequency-based layout gained 24 answers and lost 28. The change was −0.30 percentage points (exact paired two-sided p = 0.678). It used 10.09% fewer generated tokens, including thinking. This single subject and budget show no clear improvement from assigning more bits to frequently used experts. A non-significant difference also leaves open the possibility of a meaningful loss. The [per-question records](data/full_numeric.json) contain scores, usage and termination flags. No generated answers are published.

The [dense study](data/dense.json) covers 4,136,632,320 BF16 weights. Relative L2 error was 0.545% with W8, 8.741% with the initial W4 scale and 8.412% after fitting. The [expert study](data/study.json) covers 448 slices. Run `python3 systems/nano/summarize.py systems/nano/data/study.json` to reproduce separate tuning and held-out statistics. The reference for expert reconstruction is the published MXFP4 data. We cannot recover a pre-quantization master from that data.

On 100 fixed GSM8K questions with greedy decoding, low effort, a 512-token limit and a 96-token thinking budget, the W4 plus IQ2 stock control scored 87 strict exact answers and the native worker scored 88. Two items improved and one regressed. Without the thinking cap the same native worker scored 93. One answer exhausted the total budget. A complete numeric response is required. [paired.py](paired.py) checks question order and computes the exact two-sided conditional test on the discordant pairs. This sample neither establishes equivalence nor measures coding, tool use, multilingual quality or other models.
