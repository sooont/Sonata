// Nano's two routed projections. Reads PocketRoute's row-major IQ2_XXS
// archive directly. Only the IQ2 decoding tables come from ggml-common.h.
// All-GPU operation needs no host copy. A CPU plan adds a separate stream.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "square.hpp"
#include <cstdint>
#include <cstddef>
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

extern "C" int pr_cpu_begin(void *, const float *, const int *, int, int, cudaStream_t, float **);
extern "C" int pr_cpu_join(void *, cudaStream_t);
namespace {
constexpr unsigned active = 0xffffffffu;

__device__ float clamp_square(float x) { return pr_square(x); }

template <bool activation>
__global__ void quant(const float *x, int8_t *q, float *scales, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const float value = activation ? clamp_square(x[i]) : x[i];
    float peak = fabsf(value);
#pragma unroll
    for (int w = 16; w; w >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(active, peak, w));
    const float scale = peak * (1.f / 127);
    q[i] = scale > 0 ? int8_t(__float2int_rn(value / scale)) : 0;
    if (!(i & 31))
        scales[i / 32] = scale;
}

__device__ int signed_grid(uint32_t data, uint32_t mask) { return int(__vsub4(data ^ mask, mask)); }

// A mapped expert has 811008 bytes in each projection. Coalesce reads
// across 128-byte boundaries before running the normal GPU kernel.
constexpr int vectors = 4096 * 768 / 256 * 66 / 16;
__global__ void stage_cold(const uint4 *cold, uint4 *cache, const int *ids, const int *map,
                           int capacity) {
    const int job = blockIdx.y;
    const int id = ids[job];
    if (unsigned(id) >= 512)
        return;
    const int physical = map[id];
    if (physical >= 0 || physical < capacity - 512)
        return;
    const uint4 *src = cold + (-(physical + 1)) * vectors;
    uint4 *dst = cache + job * vectors;
    for (int j = blockIdx.x * 256 + threadIdx.x; j < vectors; j += gridDim.x * 256)
        dst[j] = src[j];
}

template <int K, int N, bool up, bool int8_mode>
__global__ void expert_rows(const uint16_t *weights, const float *x, const int8_t *q,
                            const float *scales, const int *ids, const int *map, float *result,
                            int top, int jobs, int capacity, const uint16_t *remote) {
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (index >= jobs * N)
        return;
    const int job = index / N, row = index % N;
    int which = ids[job];
    if (map && unsigned(which) < 512) {
        which = map[which];
        if (which < 0 && remote) {
            if (which < capacity - 512)
                return;
            which = job;
            weights = remote;
            capacity = jobs;
        }
    }
    if (unsigned(which) >= unsigned(capacity)) {
        if (lane == 0)
            result[index] = 0.f;
        return;
    }
    const int src = (up ? job / top : job) * K;
    const uint16_t *tile = weights + (size_t(which) * N + row) * (K / 256 * 33);
    float sum = 0.f;
#pragma unroll 4
    for (int block = 0; block < K / 256; ++block) {
        const uint16_t *p = tile + 33 * block;
        // All lanes together load the 64 payload bytes; one quartet
        // represents a group of 32 weights. d is a warp-uniform load.
        const float d = __half2float(__ushort_as_half(p[0]));
        const unsigned word = p[1 + lane];
        const unsigned code = __shfl_sync(active, word, (lane & 3) / 2, 4);
        const unsigned tags =
            __shfl_sync(active, word, 2, 4) | (__shfl_sync(active, word, 3, 4) << 16);
        const int id = (code >> (8 * (lane & 1))) & 255;
        const int pattern = (tags >> (7 * (lane & 3))) & 127;
        const uint64_t mags = iq2xxs_grid[id];
        const uint64_t sign = ksigns64[pattern];
        const int lo = signed_grid(uint32_t(mags), uint32_t(sign));
        const int hi = signed_grid(uint32_t(mags >> 32), uint32_t(sign >> 32));
        const float g = d * (float((tags >> 28) * 2 + 1) * 0.125f);
        const int offset = src + block * 256 + 8 * lane;
        if (int8_mode) {
            const int2 a = *reinterpret_cast<const int2 *>(q + offset);
            int dot = __dp4a(hi, a.y, __dp4a(lo, a.x, 0));
            sum += g * scales[offset / 32] * float(dot);
        } else {
            float dot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int w = int(int8_t(unsigned(j < 4 ? lo : hi) >> (8 * (j & 3))));
                const float a = x[offset + j];
                dot += w * (up ? a : clamp_square(a));
            }
            sum += dot * g;
        }
    }
#pragma unroll
    for (int step = 16; step; step >>= 1)
        sum += __shfl_down_sync(active, sum, step);
    if (!lane)
        result[index] = sum;
}

__global__ void combine(const float *projected, const float *coefficients, int top, int count,
                        float *out, const float *cold, const int *ids, const int *map) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * 768)
        return;
    const int base = i / 768 * top;
    float v = 0.f;
    for (int j = base; j < base + top; ++j) {
        const float *src = cold && unsigned(ids[j]) < 512 && map[ids[j]] < 0 ? cold : projected;
        v += coefficients[j] * src[j * 768 + i % 768];
    }
    out[i] = v;
}

template <bool int8_mode>
int run(const uint16_t *up, const uint16_t *down, const float *x, const int *ids,
        const float *factors, const int *map, float *out, float *scratch, int count, int top,
        int capacity, cudaStream_t stream, void *plan, const uint16_t *cold_up,
        const uint16_t *cold_down, uint16_t *staging) {
    float *cold = nullptr;
    if (plan) {
        int status = pr_cpu_begin(plan, x, ids, count, top, stream, &cold);
        if (status)
            return status;
    }
    const int jobs = count * top;
    float *hidden = scratch;
    float *projected = hidden + jobs * 4096;
    float *scales = projected + jobs * 768;
    int8_t *q = reinterpret_cast<int8_t *>(scales + jobs * 128);
    if (int8_mode)
        quant<false><<<count * 3, 256, 0, stream>>>(x, q, scales, count * 768);
    if (cold_up)
        stage_cold<<<dim3(80, jobs), 256, 0, stream>>>(reinterpret_cast<const uint4 *>(cold_up),
                                                       reinterpret_cast<uint4 *>(staging), ids, map,
                                                       capacity);
    expert_rows<768, 4096, true, int8_mode><<<jobs * 512, 256, 0, stream>>>(
        up, x, q, scales, ids, map, hidden, top, jobs, capacity, staging);
    if (int8_mode)
        quant<true><<<jobs * 16, 256, 0, stream>>>(hidden, q, scales, jobs * 4096);
    if (cold_down)
        stage_cold<<<dim3(80, jobs), 256, 0, stream>>>(reinterpret_cast<const uint4 *>(cold_down),
                                                       reinterpret_cast<uint4 *>(staging), ids, map,
                                                       capacity);
    expert_rows<4096, 768, false, int8_mode><<<jobs * 96, 256, 0, stream>>>(
        down, hidden, q, scales, ids, map, projected, top, jobs, capacity, staging);
    if (plan) {
        int status = pr_cpu_join(plan, stream);
        if (status)
            return status;
    }
    combine<<<count * 3, 256, 0, stream>>>(projected, factors, top, count, out, cold, ids, map);
    return int(cudaGetLastError());
}
} // namespace

extern "C" size_t pr_expert_scratch(int count, int top) {
    if (count <= 0 || count > 4096 || top <= 0 || top > 10)
        return 0;
    return size_t(count) * top * (4 * (4096 + 768 + 128) + 4096);
}

extern "C" int pr_expert_forward(const uint16_t *up, const uint16_t *down, const float *x,
                                 const int *ids, const float *factors, const int *map, float *out,
                                 float *scratch, size_t bytes, int count, int top, int capacity,
                                 int approximate, cudaStream_t stream, void *plan,
                                 const uint16_t *cold_up, const uint16_t *cold_down,
                                 uint16_t *staging) {
    const size_t n = pr_expert_scratch(count, top);
    if (!up || !down || !x || !ids || !factors || !out || !scratch || !n || n > bytes ||
        (map && !plan && !cold_up) || (bool(cold_up) != bool(cold_down)) ||
        (bool(cold_up) != bool(staging)) || (cold_up && (!map || plan || count > 4)) ||
        (plan && (!map || !approximate)) || capacity <= 0 || capacity > 512 ||
        (approximate != 0 && approximate != 1))
        return -1;
    auto fn = approximate ? run<true> : run<false>;
    return fn(up, down, x, ids, factors, map, out, scratch, count, top, capacity, stream, plan,
              cold_up, cold_down, staging);
}

extern "C" void *pr_cuda_alias(void *host) {
    void *dev = nullptr;
    if (!host || cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return dev;
}
