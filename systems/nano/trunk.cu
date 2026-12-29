// Small-batch dense projections and the actual 128 x 64 GDP state.
// All launches use the caller's stream. The recurrent state belongs to one
// (sequence, layer); one warp owns one column for all three updates.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math_constants.h>
#include <cstddef>

namespace {
constexpr unsigned full_mask = 0xffffffffu;
__device__ float warp_sum(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1)
        x += __shfl_xor_sync(full_mask, x, d);
    return x;
}

__global__ void pack_x(const float *x, int8_t *q, float *s, int size) {
    const int i = 256 * blockIdx.x + threadIdx.x;
    if (i >= size)
        return;
    float v = x[i], peak = fabsf(v);
#pragma unroll
    for (int d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(full_mask, peak, d));
    float a = peak * (1.f / 127);
    q[i] = a > 0 ? int8_t(__float2int_rn(v / a)) : 0;
    if (!(threadIdx.x & 31))
        s[i / 32] = a;
}

template <int B>
__global__ void dense_rows(const int2 *q, const half *s, const int2 *x, const float *xscale,
                           float *output, int k, int n) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n)
        return;
    float acc[B] = {};
    for (int a = lane; a < k / 8; a += 32) {
        const int2 w = q[row * (k / 8) + a];
        const float scale = __half2float(s[row * (k / 32) + a / 4]);
#pragma unroll
        for (int j = 0; j < B; ++j) {
            const int2 t = x[j * (k / 8) + a];
            const int dot = __dp4a(w.y, t.y, __dp4a(w.x, t.x, 0));
            acc[j] += dot * (scale * xscale[j * (k / 32) + a / 4]);
        }
    }
#pragma unroll
    for (int j = 0; j < B; ++j) {
        const float v = warp_sum(acc[j]);
        if (lane == 0)
            output[j * n + row] = v;
    }
}

__device__ float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__global__ void gdp_scan(const float4 *q, const float4 *k, const float *v, const float *beta,
                         const float *decay, float4 *state, float *out, int steps) {
    const int head = blockIdx.y % 24;
    const int batch = blockIdx.y / 24;
    const int col = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int pos = ((batch * 24 + head) * 64 + col) * 32 + lane;
    float4 r = state[pos];
    for (int t = 0; t < steps; ++t) {
        const int id = (batch * steps + t) * 24 + head;
        const float d = decay[id];
        r.x *= d;
        r.y *= d;
        r.z *= d;
        r.w *= d;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int a = id * 3 + j;
            const float4 key = k[a * 32 + lane];
            const float prior = warp_sum(dot4(r, key));
            const float delta = (v[a * 64 + col] - prior) * beta[a];
            r.x += key.x * delta;
            r.y += key.y * delta;
            r.z += key.z * delta;
            r.w += key.w * delta;
        }
        const float y = warp_sum(dot4(r, q[id * 32 + lane])) * 0.08838834764831844f;
        if (!lane)
            out[id * 64 + col] = y;
    }
    state[pos] = r;
}
} // namespace

extern "C" int pr_gdp(const float4 *q, const float4 *k, const float *v, const float *beta,
                      const float *decay, float4 *state, float *out, int count, int steps,
                      cudaStream_t stream) {
    if (!q || !k || !v || !beta || !decay || !state || !out || count <= 0 || count > 256 ||
        steps <= 0 || steps > 4096)
        return -1;
    gdp_scan<<<dim3(8, count * 24), 256, 0, stream>>>(q, k, v, beta, decay, state, out, steps);
    return int(cudaGetLastError());
}

extern "C" int pr_dense8(const int2 *weights, const half *scales, const float *input, float *result,
                         int8_t *scratch, size_t bytes, int b, int k, int n, cudaStream_t s) {
    if (!weights || !scales || !input || !result || !scratch || b <= 0 || b > 4 || k <= 0 ||
        k % 256 || n <= 0 || k > 16384 || n > 262144 || size_t(k) * n > 0x7fffffffu ||
        bytes < size_t(b * k / 32) * 36)
        return -1;
    const int size = k * b;
    float *peak = reinterpret_cast<float *>(scratch + size);
    pack_x<<<size / 256, 256, 0, s>>>(input, scratch, peak, size);
#define BATCH(M)                                                                                   \
    case M:                                                                                        \
        dense_rows<M><<<(n + 7) / 8, 256, 0, s>>>(                                                 \
            weights, scales, reinterpret_cast<const int2 *>(scratch), peak, result, k, n);         \
        break
    switch (b) {
        BATCH(1);
        BATCH(2);
        BATCH(3);
        BATCH(4);
    }
#undef BATCH
    return int(cudaGetLastError());
}

// 32 independent values share one signed FP16 scale. A byte carries
// positions i and i+4 inside an octet. This layout decodes to two DP4A
// operands with masks and adds, without a lookup table.
namespace {
__device__ int round4(float x, float scale) { return max(-8, min(7, __float2int_rn(x / scale))); }
__device__ float store_scale(float scale) {
    const float mag = fminf(65504.f, fmaxf(fabsf(scale), 0x1p-24f));
    return __half2float(__float2half_rn(copysignf(mag, scale)));
}

// Include the standard signed max/(-8) solution in the candidates. Refine
// the scale by least squares for each orientation. Score the actual stored
// scale and rounded codes, so refitting can never discard a better start.
__global__ void fit4(const float *x, uint8_t *codes, half *scale) {
    const int id = blockIdx.x * 256 + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const float v = x[id];
    float lo = v, hi = v;
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) {
        lo = fminf(lo, __shfl_xor_sync(full_mask, lo, i));
        hi = fmaxf(hi, __shfl_xor_sync(full_mask, hi, i));
    }
    const float start = fabsf(lo) > fabsf(hi) ? -lo / 8.f : -hi / 8.f;
    float best = store_scale(start), loss = CUDART_INF_F;
    int chosen = 0;
#pragma unroll
    for (int sign = 0; sign < 2; ++sign) {
        float s = sign ? -start : start;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s = store_scale(s);
            int q = round4(v, s);
            float diff = v - q * s;
            float err = warp_sum(diff * diff);
            if (err < loss) {
                loss = err;
                chosen = q;
                best = s;
            }
            float xy = warp_sum(v * q);
            float yy = warp_sum(float(q * q));
            if (yy > 0)
                s = xy / yy;
        }
    }
    int q = chosen + 8;
    int high = __shfl_xor_sync(full_mask, q, 4);
    if (!(lane & 4))
        codes[(id / 8) * 4 + (lane & 3)] = uint8_t(q | (high << 4));
    if (!lane)
        scale[id / 32] = __float2half_rn(best);
}

__global__ void restore4(const uint8_t *codes, const half *scale, half *out) {
    const int a = blockIdx.x * 256 + threadIdx.x;
    const int j = (a / 4) * 8 + (a & 3);
    unsigned code = codes[a];
    float s = __half2float(scale[a / 16]);
    out[j] = __float2half_rn((int(code & 15) - 8) * s);
    out[j + 4] = __float2half_rn((int(code >> 4) - 8) * s);
}

__device__ int unpack4(uint32_t code) {
    // Per byte ((code & 15) + 120) XOR 128 equals (code & 15) - 8.
    // The largest sum is 135 so no carry crosses byte boundaries.
    return int((((code & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u));
}

template <int B>
__global__ void rows4(const uint32_t *codes, const half *s, const int2 *x, const float *xscale,
                      float *out, int k, int n) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (row >= n)
        return;
    float acc[B] = {};
    for (int a = lane; a < k / 8; a += 32) {
        unsigned c = codes[row * (k / 8) + a];
        int lo = unpack4(c), hi = unpack4(c >> 4);
        float d = __half2float(s[row * (k / 32) + a / 4]);
#pragma unroll
        for (int j = 0; j < B; ++j) {
            int2 q = x[j * (k / 8) + a];
            int dot = __dp4a(hi, q.y, __dp4a(lo, q.x, 0));
            acc[j] += dot * (d * xscale[j * (k / 32) + a / 4]);
        }
    }
#pragma unroll
    for (int j = 0; j < B; ++j) {
        float v = warp_sum(acc[j]);
        if (!lane)
            out[j * n + row] = v;
    }
}
} // namespace

extern "C" int pr_fit4(const float *w, uint8_t *q, half *s, int size, cudaStream_t stream) {
    if (!w || !q || !s || size < 512 || size % 512)
        return -1;
    fit4<<<size / 256, 256, 0, stream>>>(w, q, s);
    return int(cudaGetLastError());
}

extern "C" int pr_restore4(const uint8_t *q, const half *s, half *out, int size,
                           cudaStream_t stream) {
    if (!q || !s || !out || size < 512 || size % 512)
        return -1;
    restore4<<<size / 512, 256, 0, stream>>>(q, s, out);
    return int(cudaGetLastError());
}

extern "C" int pr_dense4(const uint32_t *weights, const half *scales, const float *input,
                         float *result, int8_t *scratch, size_t bytes, int b, int k, int n,
                         cudaStream_t s) {
    if (!weights || !scales || !input || !result || !scratch || b <= 0 || b > 4 || k <= 0 ||
        k % 256 || n <= 0 || k > 16384 || n > 262144 || size_t(k) * n > 0x7fffffffu ||
        bytes < size_t(b * k / 32) * 36)
        return -1;
    const int size = k * b;
    float *peak = reinterpret_cast<float *>(scratch + size);
    pack_x<<<size / 256, 256, 0, s>>>(input, scratch, peak, size);
#define BATCH4(M)                                                                                  \
    case M:                                                                                        \
        rows4<M><<<(n + 7) / 8, 256, 0, s>>>(                                                      \
            weights, scales, reinterpret_cast<const int2 *>(scratch), peak, result, k, n);         \
        break
    switch (b) {
        BATCH4(1);
        BATCH4(2);
        BATCH4(3);
        BATCH4(4);
    }
#undef BATCH4
    return int(cudaGetLastError());
}
