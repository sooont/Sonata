# Mistral inference with Sonata

[中文使用指南](../../docs/mistral.zh.md) · [Model catalog](../../sonata/mistral_models.json) · [Local CLI](../../sonata/local.py) · [Service](../../sonata/service.py)

## What has been tested

The [catalog](../../sonata/mistral_models.json) pins 72 public configurations from [Mistral](https://huggingface.co/mistralai). The audit reads 1,743 safetensors headers, including 1,719 shards for 59 text decoders. There are also four forecasting models, four audio encoders with text decoders, one speech synthesizer, one embedding model and three draft checkpoints. A vision branch was checked on 34 of the text entries.

* **generation** identifies a full-weight text run. Compare [reference logits and token IDs](data/parity.json) and [smoke tests](data/probes.json). `sonata models --task text --tested` lists the exact revisions with generation evidence.
* **headers** and task labels ending in `-headers` establish structural compatibility only. The checks cover names, shapes, dtypes, scale layout and offsets. Random-network tests exercise the operators separately.
* A label ending in `-run` requires a recorded run of that task. Image and audio results are independent of the language decoder. A draft needs the matching target checkpoint.

The inventory excludes separately packaged GGUF and ONNX copies, a gated release, a language identifier, two physics models and hosted-only APIs. A model family name alone does not establish compatibility. `--max-weight-gib` filters the size of the weight files on disk. Actual memory demand depends on the selected execution path.

## Installation and inspection

Use Python 3.10+ in a clean virtual environment. Install the PyTorch build for your system, then install Sonata from the checkout. The CUDA results used Linux, PyTorch 2.11 with CUDA 13, Transformers 5.7.0, two 16 GiB RTX 4080 SUPER cards and two Xeon Platinum 8168 processors. The reference tests use Transformers only to build independent outputs. Sonata runs the text graph directly in PyTorch.

~~~bash
python -m pip install ".[chat]"
sonata doctor
sonata models --task text --tested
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

## Other tasks

Start with an exact name from `sonata models` and download it once with `sonata fetch NAME --output DIRECTORY`. The invocations below use local files. Run `--help` for available settings. Inspect the upstream model card and license before use. Each task has its own evidence.

| Task | Example | Evidence and limits |
|---|---|---|
| Image question | `sonata generate models/mini --image circle.png --prompt "What color is the circle?"` | [One local image](data/images.json). On [six Pixtral probes](data/image_parity.json), the first token agreed with the reference. Two small red and blue fields both produced White. |
| Forecasting | `sonata forecast models/timestral --series observations.json --horizon 16 --all-quantiles` | Use a JSON vector or one vector per variable, with null for gaps. [Four full Timestral checkpoints](data/forecast.json) reproduced all 5,632 reference medians. Agreement does not measure predictive skill. |
| Embedding | `sonata embed models/embed --text "A bicycle"` | Install `.[embed]`. Also accepts `--image` or `--frames` with ordered local files. |
| Speech to text | `sonata transcribe models/vox --audio speech.wav` | Install `.[audio]`. The realtime adapter processes recorded audio. No live microphone service is included. |
| Speech synthesis | `sonata speak models/tts --text "Good morning." --output morning.wav` | Install `.[audio]`. Uses a checksum-verified stock voice. Check the [noncommercial weight license](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603). |
| Draft verification | `sonata generate models/target --draft models/draft --draft-tokens 2 --prompt "A red apple"` | Select the target indicated by `sonata models --task draft --json`. The target verifies greedy proposals. A higher acceptance rate need not reduce latency. |

Only the portable Mistral 4 MLA path currently offers `--latent-kv`. It keeps the low-rank key/value state plus the rotary key, applies the plain key projection to the query and expands the aggregated value. This reduces stored KV bytes at the cost of additional arithmetic. It requires the uncompressed KV projection and cannot be combined with W4 repacking.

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
