# Serve GGUF on one host

Use Linux or WSL2, Python 3.10+, util-linux `taskset` and a local `llama-server`. The service supports CPU-only and NVIDIA CUDA execution. The [tested upstream revision](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee) needs no PocketRoute patches for this path. The planner and gateway use the Python standard library.

## DeepSeek live expert queues

The general planner can launch the [pinned DeepSeek extension](GRAPH_RESULTS.md) on one or more disjoint CPU groups, each paired with one GPU. The specialized kernel checks the 5120 × 2304, 384-expert, top-6 graph and supported IQ weight types. Larger prefill batches use the existing backend. The underlying CPU and CUDA kernels have hardware requirements listed in the [build notes](README.md).

~~~bash
python3 -B systems/runtime/launch.py --server "$SERVER" --model "$MODEL" \
  --ple "$ENGRAM" --key-file "$KEY_FILE" --gpus 0,1 --replicas 2 --slots 4 \
  --threads 104 --ctx-per-slot 262144 --graph-lanes 2 --expert-cache-mib 34700
~~~

Use a `PR_LIVE_BUILD=1` server and matching `pref.rank`. Set the expert cache budget in MiB **per replica** for the available memory. Add `--run` to start. `--graph-check` adds untimed reference work and `--graph-join` enables a separate experimental CUDA reduction. Omit both for the basic queue test. The general launcher uses its detected CPU allocation. The two-L40 [experiment launcher](runtime/launch_pair.py) also reserves separate helper cores and pins the large embedding table.

## Start here

Run from the repository root. A preview reads the host inventory without opening ports, loading weights or executing the server. On a shared host restrict CPUs and GPUs to your allocation first. Discovery does not reserve devices or check whether they are idle.

~~~bash
python3 -B systems/runtime/launch.py --slots 4 --replicas auto
python3 -B systems/runtime/launch.py --slots 6 --gpus none
~~~

Provide the model, binary and a key file. For split weights use the first shard. Pass `--ple FILE` for separate embeddings on the pinned backend.

~~~bash
export SERVER=/path/to/llama-server
export MODEL=/path/to/model.gguf
mkdir -p working
umask 077
python3 -c 'import secrets; open("working/general.key","x").write(secrets.token_urlsafe(32)+"\n")'
python3 -B systems/runtime/launch.py \
    --server "$SERVER" --model "$MODEL" --key-file "$PWD/working/general.key" \
    --slots 4 --ctx-per-slot 4096 --port 18768 --alias pocketroute \
    --gpus auto --replicas 1 --run
~~~

Keep this foreground command running. The local endpoint is `http://127.0.0.1:18768/v1`. The backend authenticates generation requests. Worker ports are restricted to loopback. Use a trusted host. In another terminal, wait for `/health` to return `ok` and send a request.

~~~bash
python3 - <<'PY'
import json, pathlib, urllib.request
key = pathlib.Path("working/general.key").read_text().strip()
data = {"model":"pocketroute", "max_tokens":48,
        "messages":[{"role":"user","content":"Why does batching help inference?"}]}
r = urllib.request.Request("http://127.0.0.1:18768/v1/chat/completions",
        json.dumps(data).encode(), {"Authorization":"Bearer "+key,"Content-Type":"application/json"})
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
print(json.load(client.open(r))["choices"][0]["message"])
PY
~~~

Stop with Ctrl+C. A worker exiting stops the entire group. The gateway never retries a partially emitted answer.

## Divide the machine

Substitute the following options in the launch command. The table assumes four slots.

| Hardware and goal | Arguments | Layout |
|---|---|---|
| CPU only | `--gpus none --replicas 1` | One worker across the selected cores |
| CPU-only replicas | `--gpus none --replicas auto` | Up to one worker per visible NUMA node |
| One GPU, CPU experts | `--gpus 0 --cpu-moe` | Routed expert weights remain in host memory |
| Two GPUs sharing one copy | `--gpus 0,1 --replicas 1` | Upstream layer splitting |
| Two GPUs, asymmetric capacity | `--gpus 0,1 --replicas 2 --capacities 3,1` | Three slots on worker 0, one on worker 1 |
| Four GPUs grouped in pairs | `--gpus 0,2,1,3 --replicas 2` | One copy on 0+2, the other on 1+3 |
| Visible devices, independent copies | `--gpus auto --replicas auto` | Up to one worker per GPU, bounded by threads and slots |

- `--threads` sets the total compute core budget. The default uses one logical CPU per physical core, bounded by the affinity mask and visible cgroup v2 CPU quota. Use `taskset -c ...` to choose a subset. The planner prefers intact NUMA groups, then minimizes distance to associated GPUs. Within a node it spreads cores over last-level caches. Affinity controls CPU execution. Weight pages may be shared or remote.
- Ordinals follow the calling process. Under `CUDA_VISIBLE_DEVICES=3,1`, requesting `--gpus 0` selects the parent's first visible GPU. Children receive only their own device group. Missing PCI locality is treated as unknown. Preview uses the driver inventory. At launch `--gpus auto` also checks the binary's `--list-devices` and uses CPU on CPU-only builds. Explicit GPU requests require CUDA support.
- The default uses one copy. With `--replicas auto`, copy count is bounded by the number of GPUs, slots and compute cores. On a CPU-only host NUMA domains replace GPUs in this calculation. Extra cards are grouped with the chosen replicas. The automatic order follows NUMA locality. An explicit list preserves your ordering.
- Each replica has independent KV and device weights. Budget RAM, VRAM and context for each copy. `--gpu-layers auto` delegates layer offload to the backend. Use `--gpu-layers 12` for a fixed ceiling or `--gpu-layers all` to request full offload. Model support, context length and memory still determine whether a model can load. The launcher does not estimate memory or retry failed placements.
- `--slots` counts sequences. `--ctx-per-slot` sets a requested context per sequence in multiples of 256. Each worker receives its own slot count times that number. `--capacities` must add up to `--slots`. Backend limits still apply.

## Scheduling and scope

A single replica execs the backend directly. Use `--gateway` to include the relay in a control. With several replicas the relay maps global slot IDs by prefix sums, translates `id_slot` and `/slots/N` actions, merges `/slots` and checks all workers for health. It sets `X-Inference-Replica` on forwarded responses. Other metadata normally comes from the first worker.

The dispatcher reserves capacity until a stream closes or fails. A short-lived hash of the first user turn hints at prefix reuse. New requests use projected occupancy relative to capacity, pending bytes and a rotating tie break. The original two-by-two layout retains a small exhaustive search. `--queue-ms 0` disables grouping. Values up to 20 ms can group large new prompts. Once full the gateway queues requests with a bound on queue size and wait time. The tested workload uses one completion per request.

[CPU fusion](kernels/pr_flow.inc) is optional. `--flow` needs the [patched CPU library](README.md#build) next to the binary, `nm` and a matching DeepSeek graph. Other graphs keep the backend path. The original [two-L40 launcher](runtime/launch_pair.py) retains its exact Docker and expert cache settings.

This launcher targets a single host. Native Windows, multi-node transport, ROCm and Metal discovery are outside this path. The C++ reference checkpoints and DeepSeek-specific kernels keep their own shape limits.

## Repeat the comparison

See [measurements and controls](MULTI_RESULTS.md). The following run without a GPU, model or local key.

~~~bash
python3 -B -m unittest discover -s systems/runtime
python3 -B systems/runtime/evidence.py
~~~
