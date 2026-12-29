// Small-batch dense projections and the actual 128 x 64 GDP state.
// All launches use the caller's stream. The recurrent state belongs to one
// (sequence, layer); one warp owns one column for all three updates.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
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
#define BATCH(M)                                                                                     \
    case M:                                                                                          \
        dense_rows<M><<<(n + 7) / 8, 256, 0, s>>>(                                                   \
            weights, scales, reinterpret_cast<const int2 *>(scratch), peak, result, k, n);           \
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
