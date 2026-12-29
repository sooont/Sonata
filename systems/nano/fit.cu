// PocketRoute's MXFP4 -> IQ2_XXS fitter. The 256-vector decoder table is
// supplied by upstream ggml. No float expansion of the full tensor is needed.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <new>
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

namespace {
struct Fit {
    unsigned index; // code word, then 7 bits for the even sign pattern
    float a, b;     // dot product and squared code norm, possibly weighted
};

__device__ int component(unsigned long long q, int i) { return int(q >> (8 * i)) & 255; }
__device__ int product(unsigned long long a, unsigned long long b) {
    return __dp4a(int(a >> 32), int(b >> 32), __dp4a(int(a), int(b), 0));
}
__device__ float unit(uint8_t exponent) {
    // The E2M1 value table is doubled. E8M0 code 0 also represents a power.
    return ldexpf(1.0f, int(exponent) - 128);
}

// There are only twelve distinct squared lengths in the IQ2_XXS grid.
// With a fixed length, the entry of largest admissible dot product wins
// for every positive gain. This is an exact pruning rule, not a top-K guess.
__device__ constexpr int lengths[12] = {512,  1634, 2297, 2756, 3419, 4082,
                                        4541, 5204, 5663, 5867, 6326, 6989};

__global__ void shortlist(const uint32_t *packed, uint32_t *words, int vectors) {
    const int v = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (v >= vectors)
        return;
    const int lane = threadIdx.x & 31;
    const uint32_t bits = packed[v];
    unsigned long long x = 0;
    unsigned signs = 0, zeros = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int code = (bits >> (4 * i)) & 15;
        const int m = code & 7;
        const int val = m <= 4 ? m : m == 5 ? 6 : m == 6 ? 8 : 12;
        x |= (unsigned long long)val << (8 * i);
        signs |= (code >> 3) << i;
        zeros |= (val == 0) << i;
    }
    if ((__popc(signs) & 1) && zeros)
        signs ^= zeros & -zeros;
    const bool parity = __popc(signs) & 1;
    unsigned best[12] = {};
#pragma unroll 2
    for (int k = lane; k < 256; k += 32) {
        const unsigned long long y = iq2xxs_grid[k];
        int a = product(x, y), b = product(y, y);
        unsigned modified = signs;
        if (parity) {
            int price = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                price = min(price, 8 * component(x, j) * component(y, j) + j);
            a -= 2 * (price >> 3);
            modified ^= 1u << (price & 7);
        }
        unsigned key = (unsigned(a) << 16) | (0xffffu ^ ((k << 7) | (modified & 127)));
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            if (b == lengths[j])
                best[j] = max(best[j], key);
        }
    }
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        unsigned q = best[j];
#if __CUDA_ARCH__ >= 800
        q = __reduce_max_sync(0xffffffff, q);
#else
#pragma unroll
        for (int d = 16; d; d >>= 1)
            q = max(q, __shfl_down_sync(0xffffffff, q, d));
        q = __shfl_sync(0xffffffff, q, 0);
#endif
        if (lane == j)
            words[v * 12 + j] = q;
    }
}

__global__ void select_groups(const uint32_t *words, const uint8_t *scale, const uint16_t *old,
                              Fit *result, bool refit) {
    __shared__ unsigned lookup[384];
    const unsigned tid = threadIdx.x;
    const int g = tid / 32, lane = tid & 31, tile = blockIdx.x;
    const int group = tile * 8 + g;
    for (unsigned j = tid; j < 384; j += 256)
        lookup[j] = words[384 * tile + j];
    __syncthreads();
    // A continuous 32-point search seeds the fit. In each refinement the warp
    // searches the 16 representable multipliers of the previous half gain.
    const float a = unit(scale[group]);
    float z = (lane + 0.5f) * (1.f / 64);
    if (refit)
        z = 0.125f * __half2float(__ushort_as_half(old[tile * 33])) * (2 * (lane & 15) + 1);
    unsigned dot = 0, norm = 0;
    Fit chosen[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float winner = -CUDART_INF_F;
        unsigned key = 0, length = 0;
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            unsigned candidate = lookup[g * 48 + i * 12 + j];
            float v = 2.f * float(candidate >> 16) * (refit ? a : 1.f) - z * lengths[j];
            if (v > winner) {
                winner = v;
                length = lengths[j];
                key = candidate;
            }
        }
        dot += key >> 16;
        norm += length;
        chosen[i] = {0xffffu ^ (key & 0xffffu), a * float(key >> 16), float(length)};
    }
    float gain = refit ? z * (2.f * float(dot) * a - z * norm) : float(dot * dot) / float(norm);
    int candidate = lane;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        float other = __shfl_down_sync(0xffffffff, gain, d);
        int which = __shfl_down_sync(0xffffffff, candidate, d);
        if (other > gain || (other == gain && which < candidate)) {
            gain = other;
            candidate = which;
        }
    }
    int index = __shfl_sync(0xffffffff, candidate, 0);
    if (lane == index) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            result[4 * group + i] = chosen[i];
    }
}

// The ggml baseline also scores large coefficients more heavily. A nonzero
// blend adds that term after the unweighted initialization. Unequal weights
// invalidate equal-length pruning, so this step visits all 256 words.
__device__ float magnitude(unsigned bits, int j) {
    const int m = (bits >> (4 * j)) & 7;
    return float(m <= 4 ? m : m == 5 ? 6 : m == 6 ? 8 : 12);
}

__global__ void block_rms(const uint32_t *packed, const uint8_t *scales, float *sigma, int vectors) {
    const int v = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (v >= vectors / 32)
        return;
    const int lane = threadIdx.x & 31;
    const unsigned x = packed[32 * v + lane];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float y = magnitude(x, j);
        sum += y * y;
    }
    const float s = unit(scales[8 * v + lane / 4]);
    sum *= s * s;
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, d);
    if (lane == 0)
        sigma[v] = sum > 1e-36f ? 16.f * rsqrtf(sum) : 0.f;
}

__global__ void weighted(const uint32_t *packed, const uint8_t *scales, const float *sigma,
                         const uint16_t *previous, Fit *selection, int vectors, float blend) {
    const int v = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (v >= vectors)
        return;
    const int lane = threadIdx.x & 31;
    const unsigned bits = packed[v];
    const float scale = unit(scales[v / 4]);
    const float inv = sigma[v / 32];
    const uint16_t *record = previous + v / 32 * 33;
    float gain = __half2float(__ushort_as_half(record[0])) * 0.125f *
                 (2 * (record[4 + 4 * ((v / 4) % 8)] >> 12) + 1);
    float w[8], wx[8];
    unsigned signs = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x = scale * magnitude(bits, j);
        const float z = x * inv;
        signs |= ((bits >> (4 * j + 3)) & 1) << j;
        w[j] = 1.f + blend * (sqrtf(1.f + z * z) - 1.f);
        wx[j] = w[j] * x;
    }
    const bool odd = __popc(signs) & 1;
    float best = -CUDART_INF_F;
    Fit hit = {~0u, 0.f, 0.f};
#pragma unroll 2
    for (int k = lane; k < 256; k += 32) {
        const auto word = iq2xxs_grid[k];
        float a = 0.f, b = 0.f, small = CUDART_INF_F;
        int flip = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float y = component(word, j);
            float cost = wx[j] * y;
            a += cost;
            b += w[j] * (y * y);
            if (cost < small) {
                small = cost;
                flip = j;
            }
        }
        unsigned s = signs;
        if (odd) {
            a -= 2.f * small;
            s ^= 1u << flip;
        }
        const float score = 2.f * a - gain * b;
        const unsigned key = (k << 7) | (s & 127);
        if (score > best || (score == best && key < hit.index)) {
            best = score;
            hit = {key, a, b};
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        const float other = __shfl_down_sync(0xffffffff, best, d);
        const unsigned idx = __shfl_down_sync(0xffffffff, hit.index, d);
        const float a = __shfl_down_sync(0xffffffff, hit.a, d);
        const float b = __shfl_down_sync(0xffffffff, hit.b, d);
        if (other > best || (other == best && idx < hit.index)) {
            best = other;
            hit = {idx, a, b};
        }
    }
    if (!lane)
        selection[v] = hit;
}

__device__ int level(float ratio, float alpha) {
    return alpha > 0 ? int(fminf(15.f, 0.5f * ratio / alpha)) : 0;
}
__device__ float rounded(float a) {
    return 0.125f * __half2float(__float2half_rn(fminf(65504.f, 8.f * a)));
}

// Fixed grid and signs yield the objective sum_g B_g (alpha m_g)^2
// - 2 A_g alpha m_g, with m_g in {1,3,...,31} and alpha=d/8.
// Seed at every group/level quotient. Quantize the gain to the *stored*
// half precision before scoring, then keep the best of these restarts.
__global__ void fit_gain(const Fit *vectors, uint16_t *output, bool refit) {
    const int tid = threadIdx.x;
    const int tile = blockIdx.x;
    const Fit *in = vectors + tile * 32;
    uint16_t *out = output + tile * 33;
    __shared__ float A[8], B[8], ratio[8], loss[128], value[128];
    __shared__ uint32_t codes[8], patterns[8];
    if (tid < 8) {
        unsigned c = 0, signs = 0;
        float dot = 0, norm = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const Fit v = in[4 * tid + l];
            c |= (v.index >> 7) << (8 * l);
            signs |= (v.index & 127) << (7 * l);
            dot += v.a;
            norm += v.b;
        }
        A[tid] = dot;
        B[tid] = float(norm);
        ratio[tid] = A[tid] / B[tid];
        codes[tid] = c;
        patterns[tid] = signs;
    }
    __syncthreads();
    const bool preserve = refit && tid == 127;
    float a = preserve ? __half2float(__ushort_as_half(out[0])) * 0.125f
                       : ratio[tid / 16] / (2 * (tid % 16) + 1);
    // All-zero subgroups have ratio 0. Restarting from zero is well-defined.
    if (!preserve) {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            float ab = 0, bb = 0;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int m = 2 * level(ratio[g], a) + 1;
                ab += A[g] * m;
                bb += B[g] * (m * m);
            }
            a = ab / bb;
        }
    }
    a = rounded(a);
    float cost = 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        float u = a * (2 * level(ratio[g], a) + 1);
        cost += u * (u * B[g] - 2 * A[g]);
    }
    value[tid] = a;
    loss[tid] = cost;
    __syncthreads();
#pragma unroll
    for (int d = 64; d; d >>= 1) {
        if (tid < d && loss[tid + d] < loss[tid]) {
            value[tid] = value[tid + d];
            loss[tid] = loss[tid + d];
        }
        __syncthreads();
    }
    if (!tid)
        out[0] = __half_as_ushort(__float2half_rn(value[0] * 8.f));
    if (tid < 8) {
        unsigned k = level(ratio[tid], value[0]);
        uint32_t signs = patterns[tid] | (k << 28);
        out[4 * tid + 1] = uint16_t(codes[tid]);
        out[4 * tid + 2] = uint16_t(codes[tid] >> 16);
        out[4 * tid + 3] = uint16_t(signs);
        out[4 * tid + 4] = uint16_t(signs >> 16);
    }
}

struct Encoder {
    int device = 0, capacity = 0;
    uint32_t *input = nullptr;
    uint8_t *exponent = nullptr;
    uint16_t *output = nullptr;
    Fit *vec = nullptr;
    uint32_t *words = nullptr;
    cudaStream_t stream = nullptr;
    ~Encoder() {
        cudaSetDevice(device);
        if (stream)
            cudaStreamSynchronize(stream);
        if (input)
            cudaFree(input);
        if (exponent)
            cudaFree(exponent);
        if (output)
            cudaFree(output);
        if (words)
            cudaFree(words);
        if (vec)
            cudaFree(vec);
        if (stream)
            cudaStreamDestroy(stream);
    }
    bool init(int gpu, int n) {
        device = gpu;
        capacity = n;
        return cudaSetDevice(gpu) == cudaSuccess &&
               cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
               cudaMalloc(&input, n / 2) == cudaSuccess &&
               cudaMalloc(&exponent, n / 32) == cudaSuccess &&
               cudaMalloc(&output, size_t(n / 256) * 66) == cudaSuccess &&
               cudaMalloc(&words, size_t(n / 8) * 12 * sizeof(uint32_t)) == cudaSuccess &&
               cudaMalloc(&vec, size_t(n / 8) * sizeof(Fit)) == cudaSuccess;
    }
};
} // namespace

extern "C" void *pr_fit_init(int device, int capacity) {
    if (device < 0 || capacity <= 0 || capacity % 256 || capacity > (1 << 28))
        return nullptr;
    Encoder *e = new (std::nothrow) Encoder;
    if (e && e->init(device, capacity))
        return e;
    delete e;
    return nullptr;
}

extern "C" void pr_fit_end(void *ptr) { delete static_cast<Encoder *>(ptr); }

#define CHECK(expr)                                                                                  \
    do {                                                                                             \
        auto rc = (expr);                                                                            \
        if (rc != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "PocketRoute CUDA: %s (%d)\n", cudaGetErrorString(rc), __LINE__);   \
            return int(rc);                                                                          \
        }                                                                                            \
    } while (0)

extern "C" int pr_fit_run_v2(void *ptr, const void *data, const void *exponents, void *result, int n,
                             int rounds, float blend, int refinements) {
    Encoder *e = static_cast<Encoder *>(ptr);
    if (!e || !data || !exponents || !result || n <= 0 || n > e->capacity || n % 256 || rounds < 0 ||
        rounds > 16 || !(blend >= 0 && blend <= 1) || refinements < 0 || refinements > 16)
        return -1;
    CHECK(cudaSetDevice(e->device));
    auto s = e->stream;
    CHECK(cudaMemcpyAsync(e->input, data, n / 2, cudaMemcpyHostToDevice, s));
    CHECK(cudaMemcpyAsync(e->exponent, exponents, n / 32, cudaMemcpyHostToDevice, s));
    const int grid = (n / 8 + 7) / 8;
    shortlist<<<grid, 256, 0, s>>>(e->input, e->words, n / 8);
    CHECK(cudaGetLastError());
    for (int i = 0; i <= rounds; ++i) {
        select_groups<<<n / 256, 256, 0, s>>>(e->words, e->exponent, e->output, e->vec, i != 0);
        CHECK(cudaGetLastError());
        fit_gain<<<n / 256, 128, 0, s>>>(e->vec, e->output, i != 0);
        CHECK(cudaGetLastError());
    }
    if (blend > 0 && refinements > 0) {
        float *inv = reinterpret_cast<float *>(e->words);
        block_rms<<<(n / 256 + 7) / 8, 256, 0, s>>>(e->input, e->exponent, inv, n / 8);
        CHECK(cudaGetLastError());
        for (int j = 0; j < refinements; ++j) {
            weighted<<<grid, 256, 0, s>>>(e->input, e->exponent, inv, e->output, e->vec, n / 8,
                                          blend);
            CHECK(cudaGetLastError());
            fit_gain<<<n / 256, 128, 0, s>>>(e->vec, e->output, true);
            CHECK(cudaGetLastError());
        }
    }
    CHECK(cudaMemcpyAsync(result, e->output, size_t(n / 256) * 66, cudaMemcpyDeviceToHost, s));
    CHECK(cudaStreamSynchronize(s));
    return 0;
}
