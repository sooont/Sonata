# Which experts should keep their source precision?

In the [pinned Nano checkpoint](source.json), each of 28 routed blocks chooses ten out of 512 experts per token. Each expert has two projections of 768 × 4,096 weights. Its original MXFP4 data uses 17 bytes per 32 weights. Sonata's IQ2_XXS archive uses 66 bytes per 256 weights. An upgrade costs exactly

$$
2 \cdot 768 \cdot 4096 \cdot (17/32 - 66/256) = 1{,}720{,}320 \text{ bytes}.
$$

Keeping 896 out of 14,336 experts at their source precision costs 1,470 MiB across the two devices. That changes the routed weight budget from 2.0625 to 2.1992 bits per weight on average, including the block scales. Neither number includes dense layers, embeddings, cache, workspace or allocator slack.

## From router output to CUDA work

1. [The reader](mixed.py) takes both MXFP4 projections from the published safetensors. It removes their duplicate IQ2 rows from the resident bank and compacts the remaining IQ2 indices. It never increases the bit width of already quantized IQ2 values to reconstruct a source weight.
2. A negative entry in the 512-element map denotes a host expert. The remaining entries select compact IQ2 rows or MXFP4 rows starting at 512. The placement code pins upgraded experts to the executing device. The original IQ2 archive stays intact on disk.
3. In [the kernel](experts.cu), a warp handles four output rows of one token and expert. The MXFP4 branch decodes signed E2M1 nibbles to twice their value so the entire codebook fits in signed bytes. The half factor moves into the E8M0 scale. Two integer dot products consume eight weights per lane, then FP32 accumulation combines the scaled dots in the same order as the tensor reference. IQ2 and MXFP4 both use Q8 activations. This reference isolates the effect of the expert weights.
4. The top-ten weighted reduction keeps its original order. [verify_mixed.py](verify_mixed.py) tests the source and IQ2 paths independently, a weighted mixture, host staging with and without prefetch, direct mapped reads, and reconstruction from unreduced outputs. This is a sampled operator test.

## Fixed-input output error

Let $d_{ti}$ be the router coefficient times the difference between source and IQ2 expert outputs at the same latent input $t$. Set it to zero for every unselected expert. If $R$ is the set left in IQ2 in one block, the local error before normalization and expansion is

$$
E(R)=\sum_t\left\|\sum_{i\in R} d_{ti}\right\|_2^2
=\sum_{i,j\in R}G_{ij},\qquad
G_{ij}=\sum_t d_{ti}^\top d_{tj}.
$$

[Calibration](precision_fit.py) accumulates only the ten-by-ten products at each token in FP64. It verifies their sum against the directly measured squared error. Each 512-by-512 matrix is transient. The public files retain counts, permutations and loss curves. They contain neither activations nor decoded answers.

We evaluate three upgrade orders. **Frequency** uses calls, **energy** uses the diagonal $G_{ii}$, and **greedy** recomputes the marginal reduction $2\sum_{j\in R}G_{ij}-G_{ii}$ after each removal. A negative value is possible. For two scalar errors $+1$ and $-1$ the total error is zero, and fixing only one makes the squared error one. The greedy order cannot guarantee a global optimum.

A second decision allocates widths across blocks. [The dynamic program](../../sonata/precision.py) searches the measured width grid. It minimizes the sum of per-block residual fractions subject to a separate fixed count in each stage. This avoids transferring a memory budget across devices. For fixed orders the allocation is optimal on that discrete grid and training objective. Propagated hidden states, changing routes, the post-expert normalization, and accuracy on user tasks remain outside that objective.

## Calibration and held-out results

Train on four `fresh` prompts, evaluate fixed rankings on four different `chat` prompts. This gives 15,200 and 16,300 route calls per block including warmup. At 896 upgrades the aggregate training error falls much further than the held-out error. The rows below are **remaining** squared error as a percentage of the same all-IQ2 reference point. Lower is better. "Mean" averages the 28 block ratios. "Pooled" divides the sum of errors by the sum of initial errors.

| Order | Widths | Train mean | Train pooled | Held-out mean | Held-out pooled |
| --- | --- | ---: | ---: | ---: | ---: |
| Frequency | 32 each | 49.14% | 44.05% | 56.84% | 57.18% |
| Frequency | Allocated | 47.92% | 44.34% | 55.81% | 57.85% |
| Energy | 32 each | 37.22% | 30.01% | 47.09% | 43.59% |
| Energy | Allocated | 36.91% | 29.87% | 46.82% | 43.52% |
| Greedy | 32 each | 36.51% | 29.27% | 46.34% | **42.82%** |
| Greedy | Allocated | 36.35% | 29.65% | **46.17%** | 43.16% |

The fixed-width greedy order removes 25.1% of the pooled error left by frequency ranking. Energy alone accounts for most of the improvement. Moving upgrades between blocks changes which metric looks better. Choosing a layout after seeing these numbers makes the four held-out prompts a validation set. Model quality is measured [separately on GSM8K](RESULTS.md#reconstruction-and-numeric-accuracy).

[Calibration tables](data/precision.json) · [Held-out curves](data/precision_holdout.json) · [Independent aggregate checks](check_results.py)

## Same capacity, different priorities

Every [native timing](data/runs.json) below uses four different chat prompts and 128 fixed greedy steps. We report the median of three trials after warmup. The first output is produced by prompt processing. The rate counts the following 127 steps. Memory is the live allocation at the end of the benchmark. Peak process memory will be higher.

| Record | Order | Upgrades | Calibration calls covered | Live MiB by GPU | Decode per stream |
| --- | --- | ---: | ---: | --- | ---: |
| wide49 | IQ2 only | 0 | 0% | 12,482 / 12,918 | 129.34 |
| mix32v57 | Frequency | 896 | 47.70% | 13,217 / 13,653 | 120.15 |
| rankE60 | Energy | 896 | 40.56% | 13,217 / 13,653 | 121.71 |
| rankG60 | Greedy | 896 | 40.69% | 13,217 / 13,653 | 120.97 |
| rankA60 | Greedy, allocated | 896 | 40.90% | 13,217 / 13,653 | 120.61 |
| mix64v57 | Frequency with 1,024 host experts per GPU | 1,792 | 64.65% | 12,399 / 12,835 | 97.59 |

The four equal-budget layouts cover different calls with the same storage. Their timings are close. They can generate different tokens, so the workload is fixed in length only. We selected fixed-width greedy for an end-to-end test because of its pooled validation error. The 64-per-block case also changes offload policy, fails the short speed test and has no quality run.

## Run the same experiment

Prepare the checkpoint and archive using the [build instructions](README.md). Use the same checkout for the installed package and the compiled library. Select the two cards reserved for your work. Keep calibration inputs separate from the prompts used to choose the configuration.

~~~bash
python3 -B "$kit/verify_mixed.py" original archive ./libruntime.so
args=(--resources early --devices 0,1 --capacity 16384 --hot 4096 --cap 256
      --lanes --wide-rows --batch 4)
bench=(sonata bench original archive ./libruntime.so)
trace=("${args[@]}" --eager --trials 1 --steps 256)

"${bench[@]}" fit.json "${trace[@]}" --kind fresh --collect-errors --collect ranks.json
"${bench[@]}" held.json "${trace[@]}" --kind chat --score-upgrades ranks.json --collect check.json

for order in frequency energy greedy
do
    "${bench[@]}" "${order}.json" "${args[@]}" --kind chat --trials 3 --steps 128 \
        --profile ranks.json --mx-hot 32 --mx-ranking "$order"
done
"${bench[@]}" allocated.json "${args[@]}" --kind chat --trials 3 --steps 128 \
    --profile ranks.json --mx-hot 32 --mx-ranking greedy --mx-allocate
~~~

The trace runs include the five-token warmup and a 256-token greedy run, even beyond a stop. Each prompt is ingested twice. They collect data in eager mode and should never be used as speed baselines. Use the subsequent graph replays for timing. To use the selected layout in a [four-slot service](COMPARISON.md), add the same profile, count and ranking flags as in the graph run.

## Related work and limits

[MoEQuant](https://proceedings.mlr.press/v267/chen25aa.html) studies how to collect better samples for experts with uneven traffic. [GEMQ](https://proceedings.mlr.press/v306/deng26t.html) studies allocation and router adaptation. [What to Measure When Allocating Precision in MoE Models](https://arxiv.org/abs/2612.20436) motivates checking interaction effects. This experiment uses a fixed route and graph, equal upgrade sizes and a per-stage capacity constraint. It does not claim priority for mixed-precision assignment or error interactions. A small trace can overfit, including to tokens generated beyond a natural stop. Evaluate on new prompts and use a separate model-level metric before deploying a change.
