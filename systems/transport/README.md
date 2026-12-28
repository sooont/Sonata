# NUMA and CUDA transport

The experiment measures a notification round trip, one CPU copy, one completed CUDA transfer, or a completed request and reply. Every payload experiment verifies the destination bytes. Host buffers are first touched on the desired CPU, then checked against Linux NUMA page accounting. A CPU ID is a Linux logical processor. The test host has SMT disabled.

## Run

From the project root, build the host tools alone with the first command. Use the second configuration to include the GPU tools on a CUDA 12 machine. Two GPUs with peer access are required for the full sweep.

~~~bash
mkdir -p working
cmake -S . -B build-cpu -DPOCKETROUTE_TRANSPORT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu --target pr_host pr_sync_test
cmake -S . -B build-links -DPOCKETROUTE_LINKS=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build-links --target pr_host pr_links
lscpu -e=CPU,NODE,SOCKET,CACHE
nvidia-smi topo -m
python3 systems/transport/run.py build-links working/links.csv --cpus 70 112 118 143 --gpus 0 1
python3 systems/transport/summary.py working/links.csv
~~~

Replace the CPU numbers with idle cores on your machine. A is on a different NUMA node from B, C and D. B and C share their L3 and D has a different L3. The GPU ordinals are local to the process. Omitting `--gpus` runs only the host experiments. The measurement outputs a new file per invocation.

## What the table represents

| Operation | Timed work |
|---|---|
| `*_one_flag` or `*_two_flags` | A pinned sender and receiver exchange a request and acknowledgement with release/acquire semantics. The unit is a round trip averaged over 128 exchanges per sample, with 301 samples. |
| `cpu_reuse` or `cpu_rotating` | A single CPU writes the destination on the chosen node, repeatedly reusing one region or moving around 64 MiB. The latter does not guarantee DRAM misses. |
| `h2d`, `d2h` | One transfer between pinned memory and a GPU, with stream completion. |
| `request_reply` | Download 41,008 bytes, then upload selected output bytes. No expert compute or row packing. |
| `p2p` or `staged` | Direct peer copy or sequential host-staged copy with both legs synchronized. |

The unit for times is microseconds. The bandwidth column divides logical payload bytes by the wall-clock median in decimal GB/s. It includes launch and completion overhead. It is unsuitable as a peak-bandwidth specification.

## Recorded run

[756 measurements](data/dual-9654-l40.csv) cover 22 commands per round over three shuffled rounds. Each CSV row summarizes multiple samples. For the identical CPU-to-CPU labels within a node, take the median of both directions within the round. Then take a median across rounds.

| Example on the measured host | Median of rounds |
|---|---:|
| Single shared flag, same L3 | 0.0545 µs |
| Single shared flag, different L3 within socket 1 | 0.3228 µs |
| Single shared flag, socket 1 to 0 | 0.5252 µs |
| GPU 0 to 1, 40 KiB directly, issued on socket 1 | 6.62 µs |
| Same transfer staged through socket 1 | 13.71 µs |
| GPU 0 and socket 1, request plus 12-row reply | 20.63 µs |
| Same request plus 2-row reply | 13.38 µs |

The separate [FFN study](../RESULTS.md) includes both computation branches, staging and reduction. A copy-only difference cannot be added to a layer measurement.
