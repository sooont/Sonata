# Mistral inference with Sonata

[中文使用指南](../../docs/mistral.zh.md) · [Model catalog](../../sonata/mistral_models.json) · [Local CLI](../../sonata/local.py) · [Service](../../sonata/service.py)

## What has been tested

The [catalog](../../sonata/mistral_models.json) pins 72 public configurations from [Mistral](https://huggingface.co/mistralai). The audit reads 1,743 safetensors headers, including 1,719 shards for 59 text decoders. There are also four forecasting models, four audio encoders with text decoders, one speech synthesizer, one embedding model and three draft checkpoints. A vision branch was checked on 34 of the text entries. The 59 decoders include 58 language models and one Shieldstral classifier. Image input overlaps those tasks. Count it once when computing the total.

* **generation** identifies a full-weight text run. Compare [reference logits and token IDs](data/parity.json) and [smoke tests](data/probes.json). `sonata models --task text --tested` lists the exact revisions with generation evidence.
* **headers** and task labels ending in `-headers` establish structural compatibility only. The checks cover names, shapes, dtypes, scale layout and offsets. Random-network tests exercise the operators separately.
* A label ending in `-run` requires a recorded run of that task. Image and audio results are independent of the language decoder. A draft needs the matching target checkpoint.

The inventory excludes separately packaged GGUF and ONNX copies, a gated release, a language identifier, two physics models and hosted-only APIs. A model family name alone does not establish compatibility. `--max-weight-gib` filters the size of the weight files on disk. Actual memory demand depends on the selected execution path.

### What a check proves

The [shape run](data/shapes.json) walks each task's full dimensions on PyTorch's meta device, using the official configurations and tensor headers. Sparse layers receive predetermined expert IDs. This checks dispatch, shapes and cache interfaces without evaluating the router or reading the weight values.

The [sample run](data/slices.json) uses one matrix per revision, the first 128 output rows at the original input width, and all required scale values. A separate implementation decodes the bits in NumPy and projects four fixed vectors in FP64. Across 42,958,848 sampled weights, the largest FP32 relative L2 error of any projection was 5.46 × 10⁻⁷. We also converted the same matrix slices to BF16 and ran Sonata's W4 packer with group size 128. Its median projection error against FP64 was 12.50% (range 8.30–29.12%). This is a per-matrix diagnostic. It cannot establish whole-model accuracy, throughput or support for repacking every graph. The report contains hashes of the requested ranges. Downloading these ranges does not verify the digests of whole shards.

To repeat both checks from a checkout, install the text extra, review the upstream terms and leave room for the header cache and about 73 MB of weight ranges. Use a cache outside the checkout. Network access is opt-in.

~~~bash
python -m systems.mistral.check_catalog --cache working/headers --online
python -m systems.mistral.check_shapes --cache working/headers --output working/shapes.json
python -m systems.mistral.check_slices --cache working/headers --storage working/ranges --online --output working/slices.json
~~~

## Installation and inspection

Use Python 3.10+ in a clean virtual environment. Install the PyTorch build for your system, then install Sonata from the checkout. The CUDA results used Linux, PyTorch 2.11 with CUDA 13, Transformers 5.7.0, two 16 GiB RTX 4080 SUPER cards and two Xeon Platinum 8168 processors. The reference tests use Transformers only to build independent outputs. Sonata runs the text graph directly in PyTorch.

~~~bash
python -m pip install ".[chat]"
sonata doctor
sonata models --summary
sonata models --task text --tested
sonata models --task vision --tested
sonata models --task score --tested
sonata models --vision-layout --max-weight-gib 10
sonata models Mixtral
sonata fetch Ministral-3-3B-Instruct-2512-BF16 --plan-only
sonata fetch Ministral-3-3B-Instruct-2512-BF16 --output models/mini
sonata doctor models/mini --headers
sonata generate models/mini --chat --prompt "Give a simple example of a cache."
~~~

`fetch` is an explicit network operation. It selects one format, restricts the revision and filenames, and validates the config digest, total weight bytes and header digests. It does not hash every byte of each weight payload itself. It can resume the same download. Pick an empty directory for a new one. Check the upstream terms before downloading. No checkpoint ships in this project. For local HF safetensors with a tokenizer JSON and raw completion, the smaller install `python -m pip install ".[text]"` is sufficient.

`--plan-only` on **generate** requires the local configuration, tokenizer and PyTorch. It estimates layer memory using current free space and the requested lengths. Workspaces, CUDA graphs, transient conversion allocations, other jobs and host filesystem cache can still cause an allocation failure.

Before downloading, `sonata fit` can estimate allocations using only the [pinned dimensions](../../sonata/mistral_memory.json). It follows the service planner for one split model or separate replicas. Supply **available** memory in GiB per device. Giving RAM alone simulates CPU only. Omit both memory options to inspect the host, with PyTorch needed for CUDA discovery. The estimate omits temporary buffers, load-time peaks and graph capture. A mapped file larger than physical memory may cause heavy page faults.

~~~bash
sonata fit --ram-gib 128 --gpu-gib 16 16 --slots 4 --tested --fits-only
sonata fit Mixtral-8x7B-Instruct-v0.1 --ram-gib 160 --gpu-gib 16 16 --w4 128 --capacity 8192
sonata fit Mistral-Small-4-119B-2603-NVFP4 --ram-gib 160 --gpu-gib 16 16 --cpu-experts packed --latent-kv --capacity 8192 --json
~~~

The [tokenizer checks](data/tokenizers.json) cover 236 plain prompts, 184 single-turn messages and 46 multi-turn encodings. Previously the CLI and service disagreed on all four plain inputs for Mathstral, Large 2411 and Small 2409. Install `.[chat]` to use the official native tokenizer on both paths. With the smaller text install, raw prompting can fall back to a tokenizer JSON with different leading-space behavior.

## One model split over cores

~~~bash
sonata generate models/mini --devices cpu --threads 8 --prompt "The capital of France is" --max-new-tokens 16
sonata generate models/mini --devices cuda:0,cpu,cuda:1 --layers 10 6 10 \
  --execution queued --prompt "What is NUMA?" --prompt "What is a page fault?" --chat
~~~

`auto` prioritizes visible CUDA devices and can use host RAM. With explicit counts, supply one positive layer count per device. The sum must equal the decoder depth. Each stage owns its layer weights and local KV or recurrent state. Stage boundaries move activations. Queued execution lets independent requests occupy different stages. A single request still has to follow the dependencies of its own layers. Splitting a model that fits on one GPU can make it slower.

`batch` shares a forward pass across prompts. `graph` captures dense decode on CUDA and supports selected MoE routes with `--routed-w4`. `replicas` gives each listed GPU a full model copy and at least one request. Repeating `--prompt` submits independent inputs. Mamba-Codestral uses raw prompts and the completions endpoint. Recurrent and indexed decoders keep independent per-request state. Their `queued` path accepts multiple inputs but does not fuse them into one model call.

## Two independent replicas

The server assigns free slots across replicas. A lane can start or finish without waiting for the other GPU. When every slot on one lane starts fresh within the join window, the server can use a captured, right-padded prompt batch. Otherwise it interleaves prompt chunks with decode steps. Stopping a request releases its slot. The next occupant starts from an empty logical context.

~~~bash
sonata serve-text models/mini --devices cuda:0,cuda:1 --replicas \
  --slots 4 --capacity 2048 --w4 128 --join-ms 5 --prompt-buckets 64 96 128 \
  --chunk 512 --fast-prefill --threads 6 --port 8090
~~~

For one GPU omit `--replicas` and use `--devices cuda:0`. Omit the W4 and Triton flags for the floating-point path. Use `--devices cpu --eager` to check a small model on a CPU. The portable server requires a supported official tokenizer. The service generates a local key at `~/.sonata/access.key` unless given `--key-file`. The default model alias is `sonata`. In another terminal run `sonata chat`, use `/reset` to clear history and `/quit` to leave. The local API base is `http://127.0.0.1:8090/v1`. Use the key file with your local client. Keep credentials private. This is a loopback text service with streaming support. It omits tool calls, distributed serving and production multi-tenant isolation.

### Optional kernels

* `--w4 128` locally packs the projection matrices into 4-bit codes. Every group stores a BF16 scale and center. Embeddings, output projection, norms and the router keep their floating-point precision. Packing happens at load time. The input files stay unchanged. This path requires CUDA SM80+, BF16 and PyTorch int4pack kernels. It does not pack the KV cache.
* `--fast-prefill` requires W4 and Triton. For sufficiently many rows, one projection at a time expands to BF16 for a dense matmul. A layout test checks the device's int4pack order. For a chunk with prior context, attention aligns the causal mask with the end of the cache.
* `--split-kv` on the text server divides a grouped query across 64-position KV blocks. Independent blocks compute local maxima, softmax sums and weighted values. A second reduction combines the blocks using a common maximum. The implementation targets 128-wide grouped heads on BF16 CUDA. It falls back to grouped attention outside supported bucket widths. Reduction order can change logits.
* Per-tensor and selected block FP8 formats expand to floating point for computation. Selected NVFP4 checkpoints expand packed weights with their two levels of scales. [Real slice comparisons](data/nvfp4.json) check 229,376 BF16 values across six expert matrices against compressed-tensors. These runs do not demonstrate native low-bit Tensor Core throughput.

## Expert placement

For Mixtral, first fetch a local copy with `sonata fetch Mixtral-8x7B-Instruct-v0.1 --output models/mix` if you have sufficient storage and permission. Review the plan before loading it.

~~~bash
sonata generate models/mix --devices cuda:0,cuda:1 --layers 16 16 --dtype bfloat16 \
  --cpu-experts bfloat16 --threads 24 --prompt "The capital of France is" --plan-only
sonata generate models/mix --devices cuda:0,cuda:1 --layers 16 16 --dtype bfloat16 \
  --expert-cache-mib 4096 --prompt "The capital of France is" --max-new-tokens 8
~~~

`--cpu-experts float32` or `--cpu-experts bfloat16` keeps expanded routed weights in host memory. Attention and any shared branch stay on the owning stage. The engine sends hidden rows, route indices and scores, then returns the reduced output. CPU speed depends on bandwidth, thread placement and datatype.

`--cpu-experts packed` reads MXFP4 or NVFP4 expert weights directly from local checkpoint mappings. The first call builds the included [C++ implementation](../../sonata/cpu_fp4.cpp) in a private temporary directory on Linux. Install g++ with OpenMP and allow executable mappings under `TMPDIR`. One AVX-512 lookup expands 16 low-first E2M1 codes into registers. The kernel applies the block scale and uses FP32 products and sums. There is a scalar fallback. The reported host expert bytes describe the mapped working set if all experts were touched. Page faults can dominate when it exceeds RAM.

~~~bash
sonata generate models/nano --devices cpu --threads 12 --cpu-experts packed \
  --prompt "The capital of France is" --max-new-tokens 8
~~~

The [Nano probes](data/probes.json) used the official MXFP4 checkpoint on CPU. For a six-token prompt the two chunk sizes gave the same eight generated IDs with and without direct FP4. The first packed test took 12.98 and 9.45 seconds after loading. The expanded 2 GiB expert cache took 66.33 and 73.07 seconds. These short runs were taken separately. Filesystem caching and other host jobs can dominate both load and decode times. The [specialized Nano engine](../nano/README.md) uses a different representation and runtime.

`--w4 128 --routed-w4` is a separate, optional CUDA path. It keeps the router and all compressed expert matrices on the stage device. For up to 16 decode rows the Triton projection reads the selected IDs from device memory, including on each graph replay. Larger batches use the original packed views. The runtime checks PyTorch's int4pack permutation. A [synthetic test](data/kernels.json) changes routes between replays and checks the output against an independent reconstruction. The test model has four small layers. Timings from it cannot predict full Mixtral speed.

`--expert-cache-mib` instead caps expanded routed weights **per stage**. It keeps source views on the host, uses a producer and transfer stream, consumes cache hits before evictions and uses events before reading or recycling buffers. Results are reduced in a fixed expert order. Reserve at least two experts per stage and leave extra memory for conversion. The cache and CPU expert modes are mutually exclusive and cannot be combined with portable W4 repacking.

A [single-layer replay](data/experts.json) at Mixtral layer 24 used four synthetic inputs and ten measured routing steps. With six host threads and space for two experts, serving hits first reduced misses from 59 to 43 and median time from 509.33 to 330.33 ms. In the separate 24-thread test, BF16 host execution took 42.36 ms and eight resident experts took 3.79 ms. These timings cover one routed feed-forward layer. They cannot be converted to model token/s.

### BF16 experts on the CPU

`--cpu-experts bf16-fma` reads mapped Mixtral weights directly. It expands BF16 lanes in registers, with FP32 activations and accumulation. The Linux extension compiles locally with g++ and OpenMP. It has AVX-512, AVX2 with FMA and scalar paths. The full tensors stay in checkpoint precision. File pages can still occupy most of RAM. A memory estimate that fits the active pages cannot promise useful latency on cold storage.

[Eight-thread CPU tests](data/bf16.json) use the 8×7B expert dimensions and random BF16 matrices. Times below are medians of seven passes after one warmup. Each comparison uses the same weights and FP32 inputs. The FP32 control is expanded ahead of time. A four-row tile reuses a weight vector four times on AVX-512. Relative L2 error stayed below 6e-7 on the two large shapes. These are individual matrix costs.

| Matrix | Input rows | Mapped BF16 | Resident FP32 |
|---|---:|---:|---:|
| 14,336 × 4,096 | 1 | 3.44 ms | 6.06 ms |
| 4,096 × 14,336 | 1 | 6.00 ms | 12.81 ms |
| 14,336 × 4,096 | 4 | 4.81 ms | 14.96 ms |
| 4,096 × 14,336 | 4 | 5.92 ms | 23.25 ms |

### Full Mixtral run

We loaded all 19 [Instruct v0.1](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1) shards (93.41 GB) on a dual Xeon Platinum 8168 host with two RTX 4080 SUPER cards. Each GPU held 16 layers when enabled. This [single-stream probe](data/probes.json) used the same 20 input tokens, a chunk limit of 128 and a 24-token cap. Every run reached the cap. Times are seconds, one run per row. Generation starts after loading and includes the first token.

| Expert path | Load | First token | Generate 24 |
| --- | ---: | ---: | ---: |
| CPU only, BF16-FMA, 12 threads | 4.27 | 16.01 | 29.65 |
| BF16, stage selected experts in 4 GiB per GPU | 0.85 | 17.45 | 114.04 |
| GPU attention, BF16-FMA on 12 CPU threads | 1.95 | 5.14 | 19.23 |
| W4, group size 128, all weights on both GPUs combined | 59.03 | 6.02 | 7.82 |

The cache had 12 slots per card. Its 1,724 misses and zero hits required 607.4 GB of source tensors, counted from the shapes and storage types. We did not measure bus traffic directly. The W4 load includes quantization, first execution includes JIT work, and memory-mapped pages can fault during inference. A [24-thread CPU batch](data/offline.json) reached 0.32 token/s per request including prefill or 0.69 token/s after the first token. All four responses hit the 16-token cap.

[Reference check](data/mixtral.json) loads each original BF16 layer in turn for one Transformers 5.7.0 forward. The top prediction matched each candidate at all 24 positions given the candidate's preceding tokens. All candidates shared the same continuation on this one question. A second CPU run with a four-token prefill chunk shared it too. This checks one trajectory only.

~~~bash
export PYTHONPATH=.
tools=systems/mistral
model=models/mix
prompt="Explain why the sky looks blue in one short sentence."
python "$tools/probe.py" "$model" --chat --prompt "$prompt" --steps 24 --threads 12 \
  --devices cpu --dtype float32 --cpu-experts bf16-fma --chunks 128 4 --output cpu.json
for mode in cache hybrid w4; do
  case "$mode" in
    cache) set -- --expert-cache-mib 4096 --threads 8 ;;
    hybrid) set -- --cpu-experts bf16-fma --threads 12 ;;
    w4) set -- --w4 128 --routed-w4 --fast-prefill --threads 8 ;;
  esac
  python "$tools/probe.py" "$model" --chat --prompt "$prompt" --steps 24 --chunks 128 \
    --devices cuda:0,cuda:1 --layers 16 16 --dtype bfloat16 "$@" --output "$mode.json"
done
python "$tools/compare_mixtral.py" "$model" --device cuda:0 --threads 6 \
  --probes cpu.json cache.json w4.json hybrid.json --output reference.json
python "$tools/bench_routed.py" "$model" --split --fast-prefill --steps 32 \
  --capacity 512 --repeats 3 --output replay.json
~~~

The W4 replay reuses an identical 32-step input history and reports medians of three runs. It excludes prompt processing and HTTP. The one-lane rates were 22.27, 24.07 and 79.72 token/s for eager, device-routed and graph replay respectively. At four lanes these rates were 14.62, 22.20 and 25.72 token/s **per lane**. The routed kernel and its captured graph produced identical scores. Compared to eager, the four-lane run had the same top prediction at all 132 positions including the prompt ends, yet the maximum total variation distance reached 0.291. Small numerical changes can affect later routing.

### When to keep experts on a GPU

With `--cpu-experts bf16-fma --hot-experts 2`, a routed CUDA layer ranks experts by the first chunk's activation counts. It fills up to two slots, filling any remaining slots on later requests. The selected weights stay resident until the model closes. The host copy remains available. A miss runs on the CPU. A hit is enqueued before the CPU work and its output is joined in the original expert order. A first prompt can favor one workload, so test on different inputs before choosing a limit. Server warm-up skips placement.

[Mixtral placement](data/hot.json) uses the same 12 physical cores on one socket and a 16+16 layer split in all three cases. One input determines the resident experts. The next three prompts use identical token histories across placements, 16 steps apiece. The option order rotates. All modes share a preloaded pool of 21 GiB across both cards. The peak column comes from separate first-use processes with only the indicated capacity. The decode results omit the first token.

| Slots per routed layer | GPU rows including prefill | Median decode, one stream | Peak allocated per card |
|---:|---:|---:|---:|
| 0 | 0 / 7,936 | 2.47 token/s | 1.51 GiB |
| 1 | 1,269 / 7,936 | 2.77 token/s | 6.76 GiB |
| 2 | 2,373 / 7,936 | 3.14 token/s | 12.01 GiB |

All three options matched the 48 baseline choices on unseen prompts. The separate 24-step first-use runs matched the BF16 reference, with single-stream decode at 1.67, 1.97 and 2.23 token/s. Host page faults, placement setup and prompt length affect timings.

### Nano with MXFP4 on the CPU

The optional hot expert path now expands MXFP4 via a checked exponent and a 4-bit table index. An earlier CUDA expansion could trigger an illegal memory access. The corrected path produced the same 16 greedy choices as both [separate no-residency runs](data/nano_hot.json). Decode varied widely across processes (about 5.00 token/s in one warm control and 0.75 with residency after a reload). Different page-cache conditions limit that comparison.

~~~bash
python systems/mistral/bench_hot.py models/nano --layers 20 20 --cpu-experts packed --counts 0 8 16 --threads 12 --steps 12 --output nano-hot.json
~~~

[Within one process](data/hot.json), all modes shared a 5.25 GiB pool of up to 16 BF16 experts on each of 28 routed layers. CPU misses used directly packed MXFP4. Enabling 0, 8 or 16 slots yielded median single-stream decode of 5.553, 5.717 and 5.786 token/s on three other prompts with rotated order. GPU expert rows including prompts were 0, 7,684 and 11,102 of 34,720. Every mode matched all 36 fixed-history choices. These are short runs on the general backend with 12 CPU cores and two CUDA stages. The dedicated Nano service uses a different execution path.

### Which layers get the GPU slots

[Equal-memory Mixtral replay](data/placement.json) uses 32 BF16 expert slots per device, or 10.5 GiB each, across 16 layers. Four calibration prompts supply 48 decode routes per layer. For each layer, one actual expert pair processes a synthetic activation with zero, one or both experts resident. Across layers the median dispatch times were 7.94, 4.43 and 1.25 ms. The optimizer computes the mean cost of each subset over calibration routes. It keeps the best subset of each size and uses dynamic programming to fit the per-device budgets. [Source](../../sonata/residency.py) enumerates all 256 subsets for Mixtral. Above ten experts it considers only frequency prefixes.

~~~bash
python systems/mistral/bench_placement.py models/mixtral --layers 16 16 --threads 12 --calibration-steps 13 --per-layer 2 --timings 5 --steps 16 --repeats 2 --output placement.json
~~~

| Selection | GPU rows including prompts | Median decode, one stream | Matching choices |
|---|---:|---:|---:|
| Two per layer by frequency | 4,668 / 15,872 | 3.896 token/s | 96/96 |
| Stage-wide frequency | 4,686 / 15,872 | 3.843 token/s | 96/96 |
| Stage-wide estimated latency | 4,552 / 15,872 | 3.943 token/s | 96/96 |

Three unseen prompts ran twice with order changes. Each used identical histories across policies. Latency-based placement won five of six pairs against two experts per layer, ranging from −2.30% to +3.42%. These are small differences. The benchmark excludes calibration (60.41 s), timing probes (10.92 s), changing the weights and the first token. The planner is experimental and has no effect on normal serving.

### Overlap for a model split across two cards

`--pipeline-groups` divides independent slots into smaller batches with separate KV state. When group A enters the second stage, group B can start the first. A CUDA event protects each handoff. The option needs one layer-sharded model, two or more CUDA stages and graph capture. Keep the default for replicas, prompt buckets, recurrent models and CPU stages.

[Fixed-history W4 replay](data/pipeline.json) on Mixtral measured **25.64, 30.23 and 31.25 token/s per stream** with 1, 2 and 4 groups (median of five, four streams, 32 steps). The largest top-token difference count was zero across 132 replay and 16 uneven positions in the full experiment. The maximum total variation distance reached 0.112. On a small synthetic network four groups lost 52.7% to overhead.

[Four-client HTTP](data/http.json) used six batches of daily prompts per option. With four groups the median of the slowest visible stream rose from 22.20 to 25.63 token/s and the overall minimum rose from 21.62 to 25.00. Median time to first token rose from 378.31 to 395.16 ms. The two runs produced different lengths, with 22 and 21 natural stops out of 24 responses and a cap of 640. Neither met 100 token/s per client.

~~~bash
python systems/mistral/bench_hot.py models/mixtral --layers 16 16 --counts 0 1 2 --steps 16 --output hot.json
python systems/mistral/bench_pipeline.py models/mixtral --layers 16 16 --split --steps 32 --capacity 512 --repeats 5 --output pipeline.json
sonata serve-text models/mixtral --devices cuda:0,cuda:1 --layers 16 16 --slots 4 --capacity 2048 --chunk 128 --w4 128 --routed-w4 --fast-prefill --split-kv --pipeline-groups 4 --key-file mixtral.key
~~~

### Reference versions for Mistral 4

`generate` and `serve-text` accept `--mla-scale base` (the default) or `--mla-scale yarn` for the Mistral 4 decoder. The base score multiplier is $1/\sqrt{d}$. The second mode also applies the square of the [YaRN all-dimension gain](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/modeling_rope_utils.py) before softmax. Neither mode changes the checkpoint. The installed version of Transformers does not silently change the Sonata choice.

The [reduced decoder suite](data/variants.json) compares the same random FP32 weights with two unmodified upstream implementations. It covers 54 configurations in the Mistral, Ministral 3, Mixtral and Mistral 4 text families. It preserves the head widths, query grouping, positional parameters and routing fan-out. The model layers, widths, ranks, vocabulary and local window sizes are smaller. It exercises a 23-token history split as 1, 7, 3, 11 and 1 tokens. Position offsets test YaRN boundaries without running a long prefix. Mistral 4 trials include expanded KV and latent KV, plus out-of-order slots with different clock positions.

| Reference | Sonata MLA option | Matching top choices | Largest absolute logit error | Changed top choices using the other scale |
|---|---|---:|---:|---:|
| [5.7.0](https://github.com/huggingface/transformers/blob/v5.7.0/src/transformers/models/mistral4/modeling_mistral4.py) | `base` | 2,898 / 2,898 | 8.05e-7 | 22 |
| [5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/mistral4/modeling_mistral4.py) | `yarn` | 2,898 / 2,898 | 8.05e-7 | 22 |

Run one line per environment. `--fetch-configs` downloads missing JSON files at the pinned revisions. Omit it for an offline run against existing configurations. The checks validate operator behavior only. They do not promote an entry to `generation`.

~~~bash
python systems/mistral/check_variants.py models --fetch-configs --mla-scale base --output variants-570.json
python systems/mistral/check_variants.py models --fetch-configs --mla-scale yarn --output variants-5271.json
~~~

One [additional Nano pair](data/contention.json) produced the same eight tokens but lost host connectivity during the expanded run. Its timings are excluded from speed comparisons.

## Other tasks

Start with an exact name from `sonata models` and download it once with `sonata fetch NAME --output DIRECTORY`. The invocations below use local files. Run `--help` for available settings. Inspect the upstream model card and license before use. Each task has its own evidence.

| Task | Example | Evidence and limits |
|---|---|---|
| Image question | `sonata generate models/mini --image circle.png --prompt "What color is the circle?"` | [One local image](data/images.json). On [six Pixtral probes](data/image_parity.json), the first token agreed with the reference. Two small red and blue fields both produced White. |
| Forecasting | `sonata forecast models/timestral --series observations.json --horizon 16 --all-quantiles` | Use a JSON vector or one vector per variable, with null for gaps. [Four full Timestral checkpoints](data/forecast.json) reproduced all 5,632 reference medians. Agreement does not measure predictive skill. |
| Embedding | `sonata embed models/embed --text "A bicycle"` | [1B full-weight comparison](data/embed.json). Install `.[embed]`. Also accepts `--image` or `--frames` with ordered local files. |
| Speech to text | `sonata transcribe models/vox --audio speech.wav` | Install `.[audio]`. The realtime adapter processes recorded audio. No live microphone service is included. |
| Speech synthesis | `sonata speak models/tts --text "Good morning." --output morning.wav` | Install `.[audio]`. Uses a checksum-verified stock voice. Check the [noncommercial weight license](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603). |
| Draft verification | `sonata generate models/target --draft models/draft --draft-tokens 2 --prompt "A red apple"` | Select the target indicated by `sonata models --task draft --json`. The target verifies greedy proposals. A higher acceptance rate need not reduce latency. |

Only the portable Mistral 4 MLA path currently offers `--latent-kv`. It keeps the low-rank key/value state plus the rotary key, applies the plain key projection to the query and expands the aggregated value. This reduces stored KV bytes at the cost of additional arithmetic. It requires the uncompressed KV projection and cannot be combined with W4 repacking.

### Realtime transcription

[Two generated clips](data/audio.json) used the 4B Realtime checkpoint on CPU in FP32. The reference and Sonata share audio features. All 46 and 84 output IDs agreed, including control IDs. Both systems recognized `nine` as `night` in the first clip. The second transcript matched the sentence. Neither produced an EOS before the audio ran out. The CLI reports `audio_end`, `length` or `eos` as its finish reason. The legacy `finished` field only records EOS.

~~~bash
espeak -w train.wav -v en-us -s 135 'The train leaves at nine in the morning.'
espeak -w book.wav -v en -s 145 'Please put the blue book on the table. Then close the window and turn off the light.'
python systems/mistral/compare_speech.py models/vox --audio train.wav --chunk 128 --threads 10 --max-new-tokens 64 --output train.json
python systems/mistral/compare_speech.py models/vox --audio book.wav --chunk 8 --threads 10 --max-new-tokens 256 --output book.json
~~~

The WAV hashes identify the actual samples. Different eSpeak builds may synthesize different waveforms.

### Shieldstral classification

Use the [official Shieldstral checkpoint](https://huggingface.co/mistralai/Shieldstral-1.0-3B) and the chat extra. The score command uses the published system instruction, a yes/no query and a document, an image or both.

~~~bash
sonata score models/shield --query "Does the document mention a train?" --document "A train arrives at noon."
sonata score models/shield --query "Is the image mostly red?" --image patch.png
~~~

The score normalizes the strongest recognized yes and no tokens among the 20 highest logits. A missing class can saturate the score. Inspect `both_in_top20` and calibrate any threshold independently. [Two text and two image probes](data/shield.json) used two prompt templates and two chunk sizes, with identical input IDs and image values supplied to Transformers 5.7.0. The 16 next-token choices matched. With the published instruction, the maximum absolute score difference was 2.80 × 10⁻⁶. The red and blue images both produced no (yes scores 0.480 and 0.427). The red image is a false negative in both implementations.

### Embedding on a memory budget

`sonata embed --stream-weights` maps the selected tower's matrices in checkpoint precision and converts each matrix for the current operation. It fetches the requested token rows before conversion. Small vectors stay on their stage. Transfers and conversions repeat on each query. This option limits expanded copies, while file pages, activations and scratch space still count toward memory use.

The full 1B checkpoint produced 1,024-dimensional normalized embeddings for three phrases, three images and a three-frame clip. The CPU FP32 runs with and without streaming were identical on these inputs. The largest absolute error versus the publisher's model was 8.36e-6. Three color swatches retrieved their matching phrases on both Linux and Windows. The two platforms used different test clips, so only the color similarity matrices are compared across systems. Their largest difference was 7.69e-6. Use `python systems/mistral/bench_embed.py models/embed --stream-weights --output embedding.json` to repeat the seven Windows-style inputs. Its timings include model construction on the first input of each type, and exclude tokenization and image loading.

## Four-client measurements

The client sent four simultaneous streaming requests per group to a warmed local service. Each request had a distinct prompt, temperature 0.45, top-p 0.95 and a fixed per-request seed. The short sets contain 64 prompts split into 16 groups. Each card hosted two slots and a full W4 group-128 model. The table uses the **slowest visible stream per group**, including prompt time and all waiting, divided into groups reaching 100 token/s. Counting a stop token or hidden thinking would inflate that rate.

| Configuration | Groups ≥100 | Median token/s | Worst token/s | Median first token | Natural stops |
|---|---:|---:|---:|---:|---:|
| 3B early baseline | 1/16 | 80.15 | 56.12 | 91.78 ms | 44/64 |
| 3B prompt buckets | 16/16 | 148.79 | 103.71 | 69.25 ms | 49/64 |
| 3B fast prefill | 16/16 | 154.72 | 111.21 | 35.53 ms | 45/64 |
| 7B joined projections | 10/16 | 101.90 | 83.61 | 119.13 ms | 61/64 |
| 7B prompt buckets | 6/16 | 98.79 | 81.09 | 170.29 ms | 64/64 |
| 7B fast prefill | 14/16 | 105.86 | 91.33 | 72.77 ms | 63/64 |
| 3B v0.9.0 wheel | 16/16 | 157.56 | 111.15 | 37.55 ms | 64/64 |
| 7B v0.9.0 wheel | 16/16 | 109.48 | 102.59 | 73.87 ms | 64/64 |

The final column counts requests. The first six rows used an output limit of 1,024. The wheel trials increased the 3B limit to 3,072 with capacity 8,192, and the 7B limit to 2,048 with capacity 4,096. Both trials used split KV and a warm service. The larger limits can reduce truncation independently of performance. A separate 3B wheel test with 1,271 to 4,575 input tokens per request passed both four-request groups. Its lowest visible rate was 117.16 token/s.

 Requiring four natural stops as well as the speed target leaves **4/16** groups for 3B and **13/16** for 7B with fast prefill. The 7B run uses the same serving command with the 7B checkpoint and chunk size 256. The long-input and staggered tests use capacity 8,192. The longest 3B code-reading group spans 4,075–4,575 input tokens. Its slowest response improved from 68.64 to 97.72 token/s with a 512-token chunk and fast prefill. All four hit the cap. Different numerical paths can change response lengths despite fixed seeds. A stop does not guarantee a correct answer. [Timing records](data/http.json)

Splitting the KV reduction changed the longer 3B group's slowest stream to **111.15 token/s**. Six of eight long 3B replies across both groups hit the cap. The longest 7B code group remained at 54.13 token/s. In the short run with split KV, the 3B and 7B models each cleared 100 in 15 of 16 groups. Only 7B had all 64 replies stop naturally. These data were gathered before adding a full sampler warmup.

In a [CUDA replay](data/cuda.json) the grouped decode attention at capacity 8,192 took 132.86 microseconds per layer, versus 20.68 with the split reduction. The replay uses two slots and 62% and 68% valid context. At the full-model level, replaying 256 steps across four slots changed three top choices on each of 3B and 7B. Writing different values into masked storage had no effect.

### What precision did the reference actually use?

For `Ministral-3-8B-Instruct-2512`, Transformers 5.7 dequantized FP8 to BF16 in this environment. The input embeddings and LM head were BF16 even when we requested float32. We log their observed dtypes separately. No W4 is used in these checks. See [text](data/parity.json) and [image](data/images.json).

| Sonata CPU dtype | HF attention | Greedy text matches | Max total variation | Red / blue prompt positions with equal top choice |
|---|---|---:|---:|---:|
| FP32 | Eager | 8/8 | 0.01972 | 37/39, 37/39 |
| BF16 | Eager | 8/8 | 0.01251 | 37/39, 36/39 |
| BF16 | SDPA, math kernel | 8/8 | 0.02883 | 39/39, 37/39 |

Both color fixtures gave the intended color in all three runs. These controls check data flow and numerical agreement on a small fixture. Text runs use reference KV caching and a fixed ten-token input. The older BF16 text record used eager attention before the selector was added. To repeat the third row, run the commands below. For eager, remove `--math-only` and use `--reference-attention eager`.

~~~bash
python systems/mistral/compare.py models/mini8 --threads 12 --devices cpu,cpu --layers 17 17 --chat --prompt 'Explain gravity in plain language.' --steps 8 --chunk 4 --dtype bfloat16 --reference-cache --reference-attention sdpa --math-only --output text.json
python systems/mistral/probe_vision.py models/mini8 --threads 12 --devices cpu,cpu --layers 17 17 --compare --steps 10 --dtype bfloat16 --reference-attention sdpa --math-only --output images.json
~~~

### Output projection on Ministral 3 8B Instruct

The optional `--refine-head 128` keeps the original BF16 vocabulary matrix and adds a W4 estimate. It rescores the 128 highest estimates with BF16 rows. Scores outside the shortlist remain approximate, so top choices and sampled lengths may change. With groups of 128 the 131,072 × 4,096 matrix needs an extra 272 MiB on its device. Each replica carries a copy.

On [96 fixed hidden states](data/head.json) from a W4 backbone, the BF16 projection took 1.5018 ms per two rows. W4 took 0.4025 ms with 93/96 top choices matching. W4 with 128 rescored rows took 0.4431 ms with 96/96 matching. Maximum total variation distance from BF16 fell from 0.115 to 0.00214. This isolates the head and says little about end-task accuracy.

~~~bash
python systems/mistral/bench_head.py models/mini8 --steps 24 --output head.json
sonata serve-text models/mini8 --devices cuda:0,cuda:1 --replicas --threads 6 --slots 4 --capacity 4096 --chunk 256 --w4 128 --split-kv --fast-prefill --prompt-buckets 128 256 --refine-head 128
~~~

[Four concurrent clients](data/http.json) used the same two short workloads, 2,048 output limit and seeds with and without the last option. Each group counts its slowest visible reply over total request time. The last column requires four natural stops as well as the speed target.

| Head | Groups ≥100 | Median token/s | Worst token/s | Median first token | Natural stops | Both criteria |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 0/16 | 93.26 | 86.77 | 79.29 ms | 61/64 | 0/16 |
| W4 + BF16 top 128 | 14/16 | 104.24 | 90.66 | 78.62 ms | 59/64 | 11/16 |
| W4 + BF16 top 128, four prompt buckets | 15/16 | 106.21 | 99.55 | 72.91 ms | 58/64 | 10/16 |
| Four buckets + 5 GiB expanded W4 per GPU | 15/16 | 107.31 | 99.22 | 63.15 ms | 57/64 | 9/16 |
| Add captured sampling | 16/16 | 110.69 | 103.09 | 64.73 ms | 58/64 | 10/16 |

Rows three through five use `--prompt-buckets 64 96 128 256`, rows four and five add `--expanded-w4-mib 5120` and the fifth also uses `--capture-sampling`. The 30–121 token requests were sent over loopback. Padding length can change rounding and subsequent samples. These are two GPU replicas, with two slots each. They do not offload any routed experts to the CPU. A throughput pass can still contain a reply that hit the length limit.

### Sampling on captured graphs

The optional `--capture-sampling` records the deterministic tensor work for single rows and full batches. The host draws each request's uniform samples separately. Intermediate batch sizes and rows whose shortlist has too little probability mass still have a fallback.

~~~bash
python systems/mistral/bench_sampler.py --devices cuda:0,cuda:1 --repeats 7 --output sampler.json
~~~

With the same logits and seeds on both devices, [all 1,920 choices](data/sampler.json) agreed with the eager control and the random streams ended in the same states. Of these, 1,344 used a captured shape and 576 used the three-row fallback. For two rows per GPU, pooled medians were 387 → 206 µs for concentrated probabilities, 928 → 706 µs for a full sort, and 731 → 451 µs for mixed sampling and greedy decoding. These timings include returning token IDs to the host. They exclude the decoder and HTTP.

### Does channel scaling help this head?

We used the activation scaling objective from [AWQ, equations 4 and 5](https://arxiv.org/html/2306.00978v5), with Sonata's own clipping search and packed W4 format. The calibration set and the held-out set contain eight disjoint prompts each. Both use 24 fixed hidden states per prompt. For each column we scaled the weights by a power of mean absolute activation, and divided the activation by that scale. We examined nine powers from 0 to 1 and chose the lowest calibration logit MSE. Only the output projection changes.

~~~bash
python systems/mistral/bench_calibrate.py models/mini8 --grid 8 --steps 24 --output scaling.json
~~~

[The calibration minimum](data/scaling.json) was 0.02292 at exponent zero. At one, MSE was 0.04535. The selected transform is the identity, explaining why the two controls have identical errors. On 192 held-out states, W4 agreed with the BF16 head on 188 choices. Rescoring 128 rows gave 192 matches and reduced mean total variation from 0.01534 to 0.000294. This is a limited experiment on one projection.

For [12 internal projections](data/channels.json) we recorded the inputs of the same W4 decoder, first for calibration, then for held-out examples. Layer indices were 0, 16 and 33. We measured each projection separately against its BF16 output on exactly the same activations. MSE selected the exponent on calibration data only. Held-out relative L2 error decreased on ten matrices, stayed constant on one and rose on one. The median reduction relative to each matrix's own baseline was 2.00%. Attention output on layer 0 went from 5.05% to 3.22%, while its MLP down projection went from 5.81% to 5.86%. These measurements exclude error propagation through the network.

~~~bash
python systems/mistral/bench_channels.py models/mini8 --inspect 0 16 33 --grid 8 --steps 24 --output channels.json
~~~

### Precomputing W4 expansions

For the [prompt kernel experiment](data/prefill_projections.json) we used seeded synthetic BF16 inputs and random W4 weights shaped like the four 8B projections. Seven fused tile configurations were evaluated for each shape. The fastest fused choice beat temporary expansion for one of twelve shapes. The following sums of four kernel medians are in milliseconds. The last column uses the best single tile configuration for each input length. These are isolated microbenchmarks.

| Input rows | Already expanded | Expand then project | Native int4pack | Fused Triton |
|---:|---:|---:|---:|---:|
| 64 | 0.695 | 1.443 | 1.682 | 1.940 |
| 128 | 0.844 | 1.563 | 3.435 | 2.764 |
| 256 | 1.147 | 1.784 | 6.467 | 5.243 |

~~~bash
python systems/mistral/bench_prefill.py --output projections.json
sonata fit Ministral-3-8B-Instruct-2512 --gpu-gib 16 16 --ram-gib 128 --replicas --slots 4 --capacity 4096 --w4 128 --refine-head 128 --expanded-w4-mib 5120
~~~

The service option `--expanded-w4-mib` sets a per-device budget for retaining some W4 matrices expanded to BF16. It requires `--fast-prefill` and W4. Default zero. This trades extra resident memory for less work before the first token. The calculation still uses the rounded W4 values. Decode and prompt projections below 64 rows keep reading packed weights. The planner reserves the requested budget on each CUDA stage. Leave space for temporary buffers and graph capture as well.

[Captured replay](data/expansion.json) used one GPU with a 5,120 MiB expansion budget. Two prompts had lengths 13 and 2 below each bucket width. All logits agreed exactly across 64 positions, including seven decode steps per prompt after prefill. Peak allocated GPU memory grew from 7.30 to 12.34 GiB.

~~~bash
python systems/mistral/bench_expansion.py models/mini8 --limit-mib 5120 --steps 8 --output expansion.json
~~~

| Width | Temporary median, ms | Retained median, ms |
|---:|---:|---:|
| 64 | 55.60 | 46.44 |
| 96 | 64.08 | 54.93 |
| 128 | 66.68 | 57.45 |
| 256 | 111.66 | 102.32 |

### Numerical limits

On [32 held-out Chinese prompts](../nano/data/transfer_prompts.json) with 1,876 next-token positions, the 3B W4 group-128 model agreed with BF16 on **78.52%** of top choices. Prompt perplexity was 32.99 versus 30.09 for BF16. Group 32 improved agreement to 84.22% with perplexity 32.98. The [raw metrics](data/w4.json) measure a distribution change on these strings. They do not measure general intelligence, benchmark accuracy or instruction following. In [batch replay](data/batch.json), two of 192 BF16 top choices changed relative to serial execution. The FP32 comparison had no changes.

## Reproduce

From a checkout with Sonata installed, use the first command to check the saved evidence without weights or a GPU. The second uses tiny random networks and a local Transformers installation. The optional header audit fetches public configs and byte ranges at the catalog revisions. Remove `--online` to recheck the cached headers offline.

~~~bash
python -B systems/mistral/verify.py
python -B -m systems.mistral.check_parity
python -B -m systems.mistral.check_flash
python -B -m systems.mistral.check_dispatch
python -B -m systems.mistral.check_cpu_fp4
python -B -m systems.mistral.check_cpu_bf16 --threads 8 --full --output bf16.json
python -B -m systems.mistral.compare_mixtral
python -B -m systems.mistral.check_tokenizers models --output encodings.json --match Ministral-3-3B-Instruct-2512-BF16
python -B systems/mistral/check_catalog.py --cache working/headers --match Ministral-3-3B --online
python -B systems/mistral/compare.py models/mini --reference cpu --devices cuda:0,cpu,cuda:1 --layers 10 6 10 --dtype float32 --steps 16
python -B systems/mistral/compare_batch.py models/mini --output batch.json
python -B systems/mistral/compare_w4.py models/mini --output w4.json
python -B systems/mistral/check_cuda.py models/mini --output cuda.json
python -B systems/mistral/bench_experts.py models/mix --threads 24 --repeats 10 --host float32 bfloat16 --output layer.json
~~~

With the server running, launch each client workload separately. The long set needs the higher capacity. Use an unused output filename for each run.

~~~bash
python -B systems/nano/bench_http.py one.json --alias sonata --port 8090 --key-file "$HOME/.sonata/access.key" --questions systems/nano/data/prompts.json --kind daily --limit 1024 --runs 8
python -B systems/nano/bench_http.py two.json --alias sonata --port 8090 --key-file "$HOME/.sonata/access.key" --questions systems/nano/data/transfer_prompts.json --kind daily --limit 1024 --runs 8
python -B systems/mistral/long_prompts.py code.json
python -B systems/nano/bench_http.py three.json --alias sonata --port 8090 --key-file "$HOME/.sonata/access.key" --questions code.json --kind daily --limit 1024 --runs 2
~~~
