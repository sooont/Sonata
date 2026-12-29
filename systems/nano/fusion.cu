// One-token operations for the Nano text graph. Caller owns every allocation.
// Keep the three residual streams and all reductions in FP32.
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

namespace {
constexpr unsigned mask = 0xffffffffu;

__device__ float sum32(float x) {
#pragma unroll
    for (int i = 16; i > 0; i >>= 1)
        x += __shfl_xor_sync(mask, x, i);
    return x;
}

__device__ float sum256(float x) {
    __shared__ float s[8];
    const int lane = threadIdx.x & 31;
    x = sum32(x);
    if (lane == 0)
        s[threadIdx.x / 32] = x;
    __syncthreads();
    return sum32(lane < 8 ? s[lane] : 0.f);
}

// A feature row has 3072 channels. Each CTA merges three residuals and
// normalizes the result without spilling the unnormalized row to memory.
__global__ void read3(const float *x, const float *r, const float *weight, float *out) {
    int i = threadIdx.x;
    x += blockIdx.x * 9216;
    out += blockIdx.x * 3072;
    float vec[12], ss = 0;
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        int a = i + 256 * j;
        float z = r[0] * x[a] + r[1] * x[a + 3072] + r[2] * x[a + 6144];
        vec[j] = z;
        ss += z * z;
    }
    float inv = rsqrtf(sum256(ss) * (1.f / 3072) + 1e-5f);
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        int a = i + 256 * j;
        out[a] = (vec[j] * inv) * weight[a];
    }
}

__global__ void update3(const float *x, const float *y, const float *side, const float *keep,
                        const float *write, float *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int row = (i / 3072) % 3;
    int at = (i / 9216) * 3072 + i % 3072;
    float z = y[at] + (side ? side[at] : 0.f);
    out[i] = x[i] * keep[row] + z * write[row];
}

__device__ float silu(float z) { return z / (1.f + expf(-z)); }

// A warp owns 128 elements. V has no normalization. The convolution
// window shifts only once and remains separate for each request.
__global__ void conv4(float *history, const float *in, const float *filter, float *q, float *k,
                      float *v) {
    const int row = blockIdx.y;
    const int warp = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int at = warp * 128 + lane;
    const int n = 16896;
    float *h = history + row * (3 * n) + at;
    float values[4], ss = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int off = 32 * j;
        float a = h[off], b = h[n + off], c = h[2 * n + off], d = in[row * n + at + off];
        int i = at + off;
        float z = a * filter[i] + b * filter[n + i] + c * filter[2 * n + i] + d * filter[3 * n + i];
        h[off] = b;
        h[n + off] = c;
        h[2 * n + off] = d;
        float y = silu(z);
        values[j] = y;
        ss += y * y;
    }
    float inv = warp < 96 ? rsqrtf(sum32(ss) + 1e-6f) : 1.f;
    float *dst = warp < 24
                     ? q + row * 3072 + at
                     : (warp < 96 ? k + row * 9216 + (at - 3072) : v + row * 4608 + (at - 12288));
#pragma unroll
    for (int j = 0; j < 4; ++j)
        dst[32 * j] = values[j] * inv;
}

__global__ void gate_norm(const float *value, const float *gate, const float *w, float *dst) {
    const int i = blockIdx.x * 64 + threadIdx.x;
    float a = value[i] * silu(gate[i]);
    float b = value[i + 32] * silu(gate[i + 32]);
    float inv = rsqrtf(sum32(a * a + b * b) * (1.f / 64) + 1e-5f);
    dst[i] = (a * inv) * w[i % 1536];
    dst[i + 32] = (b * inv) * w[i % 1536 + 32];
}

__global__ void norm768(const float *x, const float *w, float *out) {
    const int i = blockIdx.x * 768 + threadIdx.x;
    float a = x[i], b = x[i + 256], c = x[i + 512];
    float inv = rsqrtf(sum256(a * a + b * b + c * c) * (1.f / 768) + 1e-5f);
    out[i] = (a * inv) * w[threadIdx.x];
    out[i + 256] = (b * inv) * w[256 + threadIdx.x];
    out[i + 512] = (c * inv) * w[512 + threadIdx.x];
}

__global__ void square_ffn(const float *x, float *out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    float v = 16.f * tanhf(fmaxf(0.f, x[i]) * (1.f / 16));
    out[i] = v * v;
}

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// Tiny projections operate on the original FP32 values. One CTA loads a row
// once and reuses it for all concurrent sequences.
template <int B, bool route>
__global__ void small(const float *x, const float *w, const float *bias, const float *rate,
                      float *out, float *decay) {
    const int row = blockIdx.x;
    int tid = threadIdx.x, lane = tid % 32;
    float acc[B] = {};
    __shared__ float sums[B][8];
#pragma unroll
    for (int j = 0; j < 12; ++j) {
        const int i = tid + 256 * j;
        const float a = w[row * 3072 + i];
#pragma unroll
        for (int z = 0; z < B; ++z)
            acc[z] += a * x[z * 3072 + i];
    }
#pragma unroll
    for (int z = 0; z < B; ++z) {
        float v = sum32(acc[z]);
        if (!lane)
            sums[z][tid / 32] = v;
    }
    __syncthreads();
    int batch = tid / 32;
    if (batch < B) {
        float y = sum32(lane < 8 ? sums[batch][lane] : 0.f);
        if (!lane) {
            if (route)
                out[batch * 512 + row] = sigmoid(y);
            else if (row < 72)
                out[batch * 72 + row] = sigmoid(y);
            else {
                int j = row - 72;
                float u = y + bias[j];
                float f = u > 20.f ? u : log1pf(expf(u));
                decay[batch * 24 + j] = expf(f * rate[j]);
            }
        }
    }
}

// A warp selects the ten largest biased probabilities. Combine unbiased
// probabilities only. On an exact tie, prefer the smaller logical id.
__global__ void select10(const float *prob, const float *bias, int *ids, float *coeff) {
    int lane = threadIdx.x;
    prob += blockIdx.x * 512;
    ids += blockIdx.x * 10;
    coeff += blockIdx.x * 10;
    float score[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        score[i] = prob[lane + 32 * i] + bias[lane + 32 * i];
    float weight = 0, total = 0;
    int logical = 0;
#pragma unroll 1
    for (int j = 0; j < 10; ++j) {
        float peak = score[0];
        int id = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            int k = lane + 32 * i;
            id = score[i] > peak ? k : id;
            peak = fmaxf(peak, score[i]);
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            float a = __shfl_xor_sync(mask, peak, d);
            int b = __shfl_xor_sync(mask, id, d);
            if (a > peak || (a == peak && b < id))
                id = b;
            peak = fmaxf(peak, a);
        }
        float p = prob[id];
        total += p;
        if (j == lane) {
            logical = id;
            weight = p;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (id == lane + 32 * i)
                score[i] = -CUDART_INF_F;
    }
    if (lane < 10) {
        ids[lane] = logical;
        coeff[lane] = weight * (3.16f / fmaxf(total, 1e-4f));
    }
}
} // namespace

// Python validates tensor shape, dtype, device and contiguous storage.
#define BOUNDED                                                                                    \
    if (b < 1 || b > 4)                                                                            \
    return -1
#define STATUS return int(cudaGetLastError())
extern "C" int pr_read3(const float *x, const float *r, const float *w, float *y, int b,
                        cudaStream_t s) {
    BOUNDED;
    if (!x || !r || !w || !y)
        return -1;
    read3<<<b, 256, 0, s>>>(x, r, w, y);
    STATUS;
}
extern "C" int pr_update3(const float *x, const float *y, const float *side, const float *keep,
                          const float *write, float *out, int b, cudaStream_t s) {
    BOUNDED;
    if (!x || !y || !keep || !write || !out)
        return -1;
    update3<<<b * 36, 256, 0, s>>>(x, y, side, keep, write, out);
    STATUS;
}
extern "C" int pr_conv4(float *history, const float *in, const float *filter, float *q, float *k,
                        float *v, int b, cudaStream_t s) {
    BOUNDED;
    if (!history || !in || !filter || !q || !k || !v)
        return -1;
    conv4<<<dim3(33, b), 128, 0, s>>>(history, in, filter, q, k, v);
    STATUS;
}
extern "C" int pr_gate_norm(const float *value, const float *gate, const float *w, float *dst,
                            int b, cudaStream_t s) {
    BOUNDED;
    if (!value || !gate || !w || !dst)
        return -1;
    gate_norm<<<b * 24, 32, 0, s>>>(value, gate, w, dst);
    STATUS;
}
extern "C" int pr_norm768(const float *x, const float *w, float *out, int b, cudaStream_t s) {
    BOUNDED;
    if (!x || !w || !out)
        return -1;
    norm768<<<b, 256, 0, s>>>(x, w, out);
    STATUS;
}
extern "C" int pr_square_ffn(const float *x, float *out, int elems, cudaStream_t s) {
    if (!x || !out || elems < 256 || elems % 256 || elems > 65536)
        return -1;
    square_ffn<<<elems / 256, 256, 0, s>>>(x, out);
    STATUS;
}
extern "C" int pr_small(const float *x, const float *w, const float *bias, const float *rate,
                        float *out, float *decay, int b, cudaStream_t s) {
    BOUNDED;
    if (!x || !w || !out || bool(bias) != bool(rate) || bool(rate) != bool(decay))
        return -1;
#define RUN(N)                                                                                     \
    case N:                                                                                        \
        if (decay)                                                                                 \
            small<N, false><<<96, 256, 0, s>>>(x, w, bias, rate, out, decay);                      \
        else                                                                                       \
            small<N, true><<<512, 256, 0, s>>>(x, w, nullptr, nullptr, out, nullptr);              \
        break
    switch (b) {
        RUN(1);
        RUN(2);
        RUN(3);
        RUN(4);
    }
#undef RUN
    STATUS;
}
extern "C" int pr_select10(const float *prob, const float *bias, int *ids, float *coeff, int b,
                           cudaStream_t s) {
    BOUNDED;
    if (!prob || !bias || !ids || !coeff)
        return -1;
    select10<<<b, 32, 0, s>>>(prob, bias, ids, coeff);
    STATUS;
}
#undef STATUS
#undef BOUNDED

// For exact nucleus sampling, filter the already normalized FP32 distribution.
// On overflow or insufficient mass the caller uses the original selection path.
namespace {
__global__ void candidates(const float *prob, unsigned *out, int columns, int capacity,
                           float limit) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= columns)
        return;
    const float p = prob[row * columns + col];
    if (!(p >= limit))
        return;
    unsigned *dst = out + row * (1 + 2 * capacity);
    const unsigned index = atomicAdd(dst, 1u);
    if (index < unsigned(capacity)) {
        dst[1 + index] = __float_as_uint(p);
        dst[1 + capacity + index] = col;
    }
}
} // namespace

extern "C" int pr_candidates(const float *p, unsigned *out, int rows, int columns, int capacity,
                             float limit, cudaStream_t stream) {
    if (!p || !out || rows <= 0 || rows > 16 || columns <= 0 || columns > (1 << 24)
            || capacity <= 0 || capacity > 4096 || !(limit > 0.f && limit < 1.f))
        return -1;
    candidates<<<dim3((columns + 255) / 256, rows), 256, 0, stream>>>(p, out, columns, capacity, limit);
    return int(cudaGetLastError());
}
