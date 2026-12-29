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

## Thirty-two different requests

The [daily set](data/prompts.json) covers writing, translation, code, arithmetic, debugging and explanations in Chinese and English. We send eight simultaneous groups of four without reusing a question. Each has a 2,048-token completion limit, low reasoning effort, temperature 0.45, top-p 0.95 and its own seed from 770 through 801. The client leaves the thinking limit to each server. These are authored prompts. Their distribution is not known to represent production traffic.

The [portable client](bench_portable.py) uses final usage, send time and stream end time. The [instrumented client](bench_http.py) also polls active slots and requires token counters for thinking, visible text and cache hits. The two clients run separately, so timings and individual generated lengths can differ. A pass below requires four simultaneous streams, at least 100 token/s end to end **on every stream**, and overlap after all four have begun visible text. For Sonata, 256 thinking tokens are available at this output limit.

### Instrumented Sonata measurements

| Layout | Trials passed | Median slowest | Worst stream | Slowest body incl. wait | Slowest body during overlap | All text started | Stop / forced thinking |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 by frequency, repeated short prompts | 5/5 | 104.89 | 103.34 | 22.41 | 116.67 | 2.54 s | 20 / 17 |
| 32 by frequency, daily | 8/8 | 103.69 | 101.60 | 16.07 | 116.27 | 2.55 s | 32 / 30 |
| 32 by greedy error, repeated short prompts | 5/5 | 105.38 | 104.88 | 22.56 | 117.47 | 2.54 s | 20 / 20 |
| 32 by greedy error, daily | 8/8 | 104.68 | 103.67 | 16.45 | 117.41 | 2.53 s | 32 / 31 |

Both layouts keep 896 of 14,336 experts at their original MXFP4 precision and the remainder at IQ2_XXS. They use the same server options as `http54routine`. The desktop network tunnel is outside these loopback measurements. The stop column counts ordinary final stop tokens, which can follow a forced end to thinking. Body speed including wait divides visible token count by the complete request duration. Body speed during overlap counts only the part when all clients have begun the answer and none has finished. The difference matters on short answers.

[Published trial summaries](data/runs.json) · [Portable stream records](data/portable_daily.json) · [Selection method](PRECISION.md)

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

### Naturally terminated answers

With the new counters and the same serving policy, `http51routine` used [four shorter tasks](data/prompts.json) with a 2,048-token ceiling. All 20 responses ended with a stop token. All 20 had the thinking section closed at the 256-token budget. The median of the slowest end-to-end stream per trial was **103.20 token/s**. Four of five trials passed the target. The worst individual stream was 99.35. The corresponding median for visible body tokens alone, including the time spent waiting and thinking, was **23.80 token/s**. Once all four bodies had started, the median slowest visible rate during the common interval was **121.15 token/s**.

The server counts text and thinking tokens separately before byte decoding. Delimiters and EOS count toward completion usage but neither text nor thinking. These metrics describe distinct parts of the request. The [full numeric regression](RESULTS.md#reconstruction-and-numeric-accuracy) also tracks when an answer stops naturally after thinking is capped.

### Uneven stopping times

After a middle request stops, the remaining clients may occupy disjoint slot ranges. `--merge-gaps` can cover a gap with idle rows in a single decode graph. It requires no pending prefill work, a span of at most four slots and room to append within the active position bucket. Only live rows reach the sampler and the usage counters. No current prompt or saved checkpoint is overwritten. This trades some redundant computation for one fewer sequential forward pass. A different batch shape can change floating-point results.

With this option, `http54routine` passed **10/10** four-way trials. The four end-to-end lane medians were **110.01, 109.18, 116.38 and 112.37 token/s**. The median of trial minima was **109.10**, the worst individual result **107.63**. All 40 answers stopped naturally, with 39 forced thinking stops. The median slowest visible body rate was **24.44** including wait and thinking and **121.28** in the common body interval. The time until every client had visible text was 2.45 s at the median. These are repeated samples of four tasks, with different output lengths and slot assignments. The before/after runs do not isolate a fixed-work gain. Each of the five additional 256-token trials in `http54chat` passed the timing target and used the entire output budget.

### Long inputs

A separate fixed-length run with 4,096 source tokens per client, plus framing, measured **13.52 s** to prefill four prompts, **105.16 token/s** per stream during decoding and **8.69 token/s** per stream including prefill for a 128-token response. See `long48`. It used `--remember` and preceded the four-row kernel. The short HTTP results do not carry over to cold, long inputs.

### Repeated context

The [two-turn client](bench_context.py) reads four different 4,096-token source excerpts and appends short-answer instructions. It uses the actual body of each first answer in a second request. It then repeats those messages with the same per-request seed, this time without reuse. Each of three trials starts with fresh keys. Each stream is pinned to a slot. We ran the cached turn first each time, so the paired observations do not eliminate launch order effects. The source excerpts are local inputs, identified by corpus digest. The test saved no text, credentials or cache keys.

| Run | Cached tokens per client | Last first token | Last first text | Slowest end-to-end token/s | Slowest body token/s including wait |
| --- | ---: | ---: | ---: | ---: | ---: |
| http51source | 0 | 12.43 s | 14.94 s | 23.49 | 7.40 |
| http51cold | 0 | 12.80 s | 15.30 s | 20.19 | 4.13 |
| http51follow | 4,096 | 1.06 s | 3.59 s | 76.75 | 15.84 |

Each entry is a median over trial extrema. All 36 requests stopped before the 1,024-token limit after reaching the thinking cap. The 12 matched follow-ups had identical input and output lengths. None of the three trials crossed 100 token/s on all four streams end-to-end. Separate from HTTP, `long51` changed the last 43 input tokens following a 4,096-token prefix. Reuse took 0.407 s for all four inputs versus 14.232 s for full recomputation, a single observation. All 9,437,184 FP32 logits agreed across 36 predictions. The extra recurrent snapshots took 241.5 MiB of pinned host RAM. This test checks exact reuse with identical chunk shapes.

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

For `http51` add `--remember --prefix-checkpoints 2` to the server above. The fixed code corpus used in the historical runs predates the new client, so regenerating from a later source tree changes the input. Use the same corpus file for every comparison.

~~~bash
python3 "$kit/bench_http.py" routine.json "${client[@]}" --kind routine --runs 5 --limit 2048
python3 "$kit/corpus.py" original code.json --source-tokens 4096
python3 "$kit/bench_context.py" trial "${client[@]}" --questions code.json --runs 3
python3 "$kit/report.py" routine.json trialsource.json trialfollow.json trialcold.json
~~~

For the daily runs, use the [precision calibration](PRECISION.md#run-the-same-experiment) first. Add `--remember --prefix-checkpoints 2 --merge-gaps --profile ranks.json --mx-hot 32` to the server and choose `--mx-ranking frequency` or `--mx-ranking greedy`. The `daily57mix` and `daily60greedy` summaries use the second command below. The first uses no server-specific token timing fields.

~~~bash
python3 "$kit/bench_portable.py" "$kit/data/prompts.json" daily-sse.json "${client[@]}" --kind daily --clients 4 --runs 8 --limit 2048
python3 "$kit/bench_http.py" daily-counters.json "${client[@]}" --kind daily --clients 4 --runs 8 --limit 2048
~~~

For `http54routine` additionally enable `--merge-gaps` and set `--runs 10` with the same routine prompts. Stop the service before the following isolated comparison.

~~~bash
sonata bench original archive ./libruntime.so long.json --questions code.json \
  --kind code --fixed-corpus --source-tokens 4096 --capacity 16384 --steps 128 \
  --trials 1 --resources early --lanes --hot 4096 --remember --cap 256 \
  --wide-rows --check-prefix
~~~

The benchmark machine had already verified the immutable source and archive. The example verifies them at startup. The service timings exclude initialization. The portable runs included a short warmup request. From the source checkout, `python -B systems/nano/check_results.py` checks the published data with the Python standard library, including recalculating the portable metrics. The HTTP summaries omit raw per-token event times and can only be checked for internal consistency.
