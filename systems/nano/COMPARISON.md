# Four simultaneous Nano conversations

The target is 100 token/s for **each of four overlapping requests**, measured from sending the request to receiving the complete stream. Count the output tokens the server reports, including thinking. Also require an interval in which all four have started returning visible text. We report separately whether the model stopped naturally. A length stop can leave an incomplete answer.

The test machine has two Xeon Platinum 8168 sockets, 48 physical CPU cores and two 16 GiB RTX 4080 SUPERs. The GPUs have no direct peer access. GPU-to-GPU transfers use pinned host memory. Only one GPU service ran at a time. These numbers refer to loopback on that host. They exclude traffic over an external network.

## Three different comparisons

1. [The matched GGUF experiment](RESULTS.md) holds the fitted weights constant and changes the inference runtime. That earlier experiment used four 8,192-token slots and a reasoning limit of 96.
2. The following **service comparison** holds the model family, physical cards, prompts and HTTP client constant. The engines have different weight formats, admission limits, cache reuse, samplers and reasoning policies. A difference in this table cannot be attributed entirely to the scheduler.
3. [The scheduling experiments](../../docs/scheduling.zh.md) vary one decision within Sonata and check hashes of generated token ids on fixed inputs. The measured region excludes HTTP, prompt ingestion and sampling.

## Service comparison

The [portable client](bench_portable.py) runs one request, then three trials of four simultaneous requests, each capped at 256 tokens. In the manual pipeline with overlapped output we ran four-way first. The client requests low reasoning effort, temperature 0.45 and top-p 0.95. The four-way seeds are 770 through 781. The first four [chat prompts](data/prompts.json) have lengths 77, 76, 77 and 67. The client permits natural stops and checks for the final SSE marker.

For trial $r$ and lane $i$, let $c$ be its completion token count, $s$ its send time and $e$ the end of its response. The slowest column is the median over trials of $\min_i c_{ri}/(e_{ri}-s_{ri})$. The total column is the median of $\sum_i c_{ri}/(\max_i e_{ri}-\min_i s_{ri})$. The last two columns count streams with text and trials in which the last first-text timestamp precedes the earliest last piece. Client-side overlap alone does not prove parallel execution. The portable client never estimates token counts from the number of SSE chunks.

| Configuration | Single token/s | Slowest of four | Total token/s | Text / 12 | Body overlap / 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strata, two GPUs, MTP off | 26.59 | 12.07 | 48.29 | 0 | 0 |
| Strata, MTP depth 3 | 38.18 | 11.85 | 47.40 | 0 | 0 |
| Basalt-Ada, tensor mode | 145.06 | 31.20 | 124.79 | 12 | 0 |
| Basalt-Ada, peer, speculation off | 97.67 | 62.20 | 248.81 | 12 | 3 |
| Basalt-Ada, peer, speculation 3 | 118.90 | 69.55 | 278.20 | 12 | 3 |
| Sonata, pipeline | 142.30 | 91.37 | 365.44 | 12 | 3 |
| Sonata, early routing | 162.06 | 94.26 | 377.03 | 12 | 3 |
| Sonata, pipeline and overlapped output | 141.52 | 99.02 | 396.01 | 12 | 3 |
| Sonata, early routing and overlapped output | 159.09 | 96.51 | 386.06 | 12 | 3 |
| Same settings in a second launch | 162.43 | 99.18 | 396.67 | 12 | 3 |
| Sonata, measured pipeline partition | 143.55 | 97.15 | 388.51 | 12 | 3 |
| Sonata, early routing, overlapped output and 96-token prompt graph | 162.82 | 101.35 | 405.38 | 12 | 3 |
| Same with four-row expert kernels | 166.90 | **106.85** | **427.39** | 12 | 3 |

The last row reached the four-way target in all three trials. All 12 streams reached the output limit. The speed test established that visible output arrived. It did not establish that the answers were complete. The single-request column is one observation. Run-to-run variation is visible even for the same configuration. [First set of timings](data/portable.json) · [Additional timings](data/portable_io.json)

- Sonata uses our W4 dense fit and IQ2_XXS experts. It explicitly requests a reasoning budget of 128 for this comparison. It holds the expert weights in device memory and keeps authoritative K/V rows in host memory, with a 4,096-token recent window and 16,384 positions per slot. There is no cross-request prompt reuse in these trials.
- [Strata](https://github.com/Niko1221/Strata/blob/233fe3b3d56092434d36943ce7128b102cda3534/docs/NEMOCHONK.md) used the native Nano executable with the original MXFP4/BF16 snapshot, CPU assistance and its own reasoning policy. We used `--gpus 2 --cpu-threads 38 --vram-reserve-gb 0.8 --promote 3 --ctx 8192` and either `--mtp 0` or `--mtp 1 --mtp-depth 3`. The tested HTTP path serialized generation. Its reported usage includes thinking. The trial with our converted GGUF failed at an expert tensor pair and is excluded.
- The Basalt numbers use the [Ada fork v0.12.0-ada.1](https://github.com/KurrynDev13/Basalt-Ada/releases/tag/v0.12.0-ada.1). [Upstream Basalt](https://github.com/jesdga95/basalt/blob/5b24ad3f5a1d90bf3a496bcea4a3772f082327b8/README.md) has different hardware targets. The converted engine keeps MXFP4 experts and uses MXFP8 for many projections. We used `--gpu 0,1 --gpu-mode peer --max-context 8192 --max-running 4` with `--spec 0` or `--spec 3`. Its tensor path admitted one active generation. It reported reused prompt tokens on some repeats. The client left the reasoning budget to the service.
- We did not obtain a comparable SGLang run. The [pinned Mistral recipe](https://github.com/sgl-project/sglang/blob/29de461332110f1e14f8dec9ff9b7bf3be0cb3bd/docs/cookbook/autoregressive/Mistral/Mistral-5.mdx) and its [MX quantization backend](https://github.com/sgl-project/sglang/blob/29de461332110f1e14f8dec9ff9b7bf3be0cb3bd/python/sglang/srt/layers/quantization/mistral5_mx.py#L54) require a different accelerator class for that path. The installed cards are SM89. We found no working Nano comparison for the separate [ro99](https://github.com/ro99/strata), [mehbul](https://github.com/mehbul/strata) and [Cintu07](https://github.com/Cintu07/strata) projects named Strata. No speed is inferred for any of these.

## What a user sees

The [instrumented HTTP client](bench_http.py) additionally polls slots and reads cumulative token counters. Compute each stream's rate in the common interval from the latest first token to the earliest last token. End-to-end includes the initial wait. Each speed in this table is a median of **per-trial minima**. Time to text is the median of the slowest request's time to its first visible body piece.

| Run in [runs.json](data/runs.json) | Limit | Reasoning cap | Slowest simultaneous token/s | Slowest end-to-end token/s | Worst individual token/s | Time to text | Trials meeting target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| http49chat | 256 | 126 | 123.19 | 106.45 | 103.37 | 1.38 s | 5/5 |
| http49fresh | 256 | 126 | 123.29 | 106.32 | 102.48 | 1.38 s | 5/5 |
| http49hi | 512 | 256 | 123.30 | 114.17 | 114.12 | 2.44 s | 3/3 |
| http49body | 1,024 | 256 | 122.46 | 117.85 | 115.98 | 2.43 s | 3/3 |
| http49arrive | 512 | 254 | 122.79 | 115.76 | 113.24 | 2.35 s | 3/3 |

The last set staggers arrivals by 0, 150, 400 and 700 ms. All **76** streams in these five sets forced the end of thinking and hit the total output limit. The server default for this experiment is 256 thinking tokens, bounded by half the output limit minus two. An explicit per-request budget overrides it. A separate 256-token experiment with delays of 0, 1.5, 3.5 and 6 seconds peaked at two concurrent requests. Its high individual speeds cannot count as four-way success.

A [separate probe](data/window.json) on the 96-token prompt graph before the four-row kernel removed the thinking cap with `reasoning_budget=-1`. None of the 12 streams at 1,536 tokens returned visible text. One of four did at 4,096 tokens, after about 31 seconds. The first 100 pinned GSM8K items with a 96-token thinking limit scored 88/100 both with and without that graph. The matched correctness flags agree, though five metadata rows differ. 65 of the 100 prompts fit the graph. A small sample cannot establish general quality equivalence.

The prompt graph masks padding and restores the correct logical positions. On the four chat prompts, changing only the padding ids preserved every tested score. All 36 greedy decisions agreed with unpadded execution. The maximum probability total variation at temperature 0.45 was **0.061**, so the changed matrix shapes can affect sampling. Omit `--prompt-window` to use unpadded inputs.

### Long inputs

A separate fixed-length run with 4,096 source tokens per client, plus framing, measured **13.52 s** to prefill four prompts, **105.16 token/s** per stream during decoding and **8.69 token/s** per stream including prefill for a 128-token response. See `long48`. It used `--remember` and preceded the four-row kernel. The short HTTP results do not carry over to cold, long inputs.

## Reproduce

Install the scheduler with `python -m pip install .` in the repository root. Use the [build and packing instructions](README.md#reproduce-the-input-and-build) and run the commands below in the private working directory. Set `kit` to the absolute path of `systems/nano`. Use a new output path for each run. Start only one model server at a time on an isolated machine.

~~~bash
umask 077
python3 -c "from pathlib import Path; import secrets; Path('access.key').open('x').write(secrets.token_urlsafe(48))"
export PYTORCH_ALLOC_CONF=expandable_segments:True
sonata serve original archive ./libruntime.so --devices 0,1 --slots 4 \
  --capacity 16384 --hot 4096 --cap 256 --chunk 128 --resources early \
  --lanes --wide-rows --overlap-io --prompt-window 96 --shortlist 128 \
  --join-ms 3 --reasoning-budget 256 --port 18461 --key-file access.key
~~~

In a second terminal, use the same working directory and `kit`. For portable comparisons use a service listening on an isolated loopback interface. Omit the budget on third-party services and use their own authentication settings.

~~~bash
client=(--port 18461 --key-file access.key)
python3 "$kit/bench_portable.py" "$kit/data/prompts.json" warmup.json \
  "${client[@]}" --clients 1 --runs 1 --limit 24 --budget 128
for n in 1 4; do
    r=1
    if [ "$n" = 4 ]; then r=3; fi
    python3 "$kit/bench_portable.py" "$kit/data/prompts.json" "portable-$n.json" \
      "${client[@]}" --clients "$n" --runs "$r" --limit 256 --budget 128
done
python3 "$kit/bench_http.py" chat.json "${client[@]}" --limit 256 --runs 5
python3 "$kit/bench_http.py" fresh.json "${client[@]}" --limit 256 --kind fresh --runs 5
python3 "$kit/bench_http.py" arrive.json "${client[@]}" --limit 512 --kind stagger --delays 0 .15 .4 .7
python3 "$kit/bench_http.py" longer.json "${client[@]}" --limit 1024
python3 "$kit/bench_http.py" high.json "${client[@]}" --limit 512 --kind fresh --budget 256
python3 "$kit/report.py" chat.json fresh.json arrive.json longer.json high.json
~~~

The benchmark machine had already verified the immutable source and archive. The example verifies them at startup. The service timings exclude initialization. The portable runs included a short warmup request. From the source checkout, `python -B systems/nano/check_results.py` checks the published data with the Python standard library, including recalculating the portable metrics. The HTTP summaries omit raw per-token event times and can only be checked for internal consistency.
