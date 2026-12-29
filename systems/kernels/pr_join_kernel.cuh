#pragma once
// Keep one lane per output element. The two projections use complementary
// masks, and only the mapped rows with nonnegative IDs may be read. The pinned
// CUDA backend fuses the router multiply into the accumulator after row zero
// (moe-weighted-reduction.cu). Rounding each product separately changes logits.
static __global__ void pr_join_kernel(const float *resident, const int32_t *ticket,
                                      const int32_t *ids, const float *reply,
                                      const float *scores, float *output) {
#ifdef PR_GGML_LAUNCH
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
#endif
    constexpr int dim = 5120;
    const int j = blockIdx.x*blockDim.x+threadIdx.x;
    const int base = 6*blockIdx.y;
    if (j >= dim) return;
    float value[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        const int r = base+k;
        const int p = dim*r+j;
        float v = resident[p];
        if (*ticket && ids[r] >= 0) v = __fadd_rn(v,reply[p]);
        value[k] = v;
    }
    float sum = __fmul_rn(value[0],scores[base]);
#pragma unroll
    for (int i = 1; i < 6; ++i) sum = __fmaf_rn(value[i],scores[base+i],sum);
    output[blockIdx.y*dim+j] = sum;
}
