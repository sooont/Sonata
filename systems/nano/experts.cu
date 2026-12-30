// Nano's two routed projections. Reads Sonata's row-major IQ2_XXS
// archive directly. Only the IQ2 decoding tables come from ggml-common.h.
// All-GPU operation needs no host copy. A CPU plan adds a separate stream.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "square.hpp"
#include <cstdint>
#include <cstddef>
#include <new>
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

extern "C" int pr_cpu_begin(void *, const float *, const int *, int, int, cudaStream_t, float **);
extern "C" int pr_cpu_join(void *, cudaStream_t);
namespace {
constexpr unsigned active = 0xffffffffu;

__device__ float clamp_square(float x) { return pr_square(x); }

// One side stream owns one packet. Source ids are physical host slots.
// Only the first observer assigns a compact slot for an expert. Other
// threads never read that assignment until the next kernel launch.
constexpr int split_rows = 256;
struct alignas(16) Misses {
    int count, copies;
    int jobs[split_rows * 10], source[split_rows * 10];
    int remote[512], slot[512];
};

size_t split_bytes(int rows) {
    if (rows < 1 || rows > split_rows) return 0;
    return sizeof(Misses) + size_t(rows) * 10 * (sizeof(float) * (4096 + 768 + 128) + 4096);
}

template <bool activation>
__global__ void quant(const float *x, int8_t *q, float *scales, int count,
                      const Misses *miss = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (activation) {
        if (miss) {
            const int index = i / 4096;
            if (index >= miss->count)
                return;
            i = miss->jobs[index] * 4096 + i % 4096;
        }
    }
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

__device__ int signed_grid(uint32_t data, uint32_t mask) {
    // All byte magnitudes in the pinned grid are 8, 25 or 43.
    // A negative byte is (~m)+1, which cannot carry into its neighbor.
    return int((data ^ mask) + (mask & 0x01010101u));
}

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

__global__ void miss_list(const int *ids, const int *table, int jobs, int slots, Misses *items) {
    __shared__ unsigned seen[16];
    const int t = threadIdx.x;
    if (t == 0)
        items->count = items->copies = 0;
    if (t < 16)
        seen[t] = 0;
    __syncthreads();
    for (int i = t; i < jobs; i += blockDim.x) {
        const int id = ids[i];
        const int pos = unsigned(id) < 512 ? table[id] : 0;
        if (pos >= 0 || pos < -slots)
            continue;
        const int from = -1 - pos;
        items->jobs[atomicAdd(&items->count, 1)] = i;
        items->source[i] = from;
        const unsigned mask = 1u << (from & 31);
        if (!(atomicOr(&seen[from / 32], mask) & mask)) {
            const int index = atomicAdd(&items->copies, 1);
            items->remote[index] = from;
            items->slot[from] = index;
        }
    }
}

// Use only a fraction of the SMs for outstanding PCIe reads. The main
// stream can execute all resident work while these reads are in flight.
__global__ void pull_pairs(const Misses *items, const uint4 *src_a, const uint4 *src_b,
                           uint4 *dst_a, uint4 *dst_b) {
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    for (int k = 0; k < items->copies; ++k) {
        const int from = items->remote[k] * vectors;
        const int to = k * vectors;
        for (int j = first; j < vectors; j += gridDim.x * blockDim.x) {
            const uint4 a = src_a[from + j], b = src_b[from + j];
            dst_a[to + j] = a;
            dst_b[to + j] = b;
        }
    }
}

// A 256-value block holds d and 32 16-bit words. For a resident
// bank, separate d so each payload is exactly 64 consecutive bytes.
// Each lane gets eight grid bits, seven sign bits and one of the four
// multiplier bits. Ballot restores the eight 4-bit multipliers.
constexpr int per_expert = 4096 * 768 / 256;
__global__ void transpose_iq2(const uint16_t *src, uint16_t *dst, int groups) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int id = i / 32, lane = i & 31;
    if (id >= groups)
        return;
    const uint16_t *p = src + id * 33;
    unsigned word = p[1 + lane];
    unsigned pair = __shfl_sync(active, word, (lane & 3) / 2, 4);
    unsigned tags = __shfl_sync(active, word, 2, 4) | (__shfl_sync(active, word, 3, 4) << 16);
    unsigned grid = (pair >> (8 * (lane & 1))) & 255;
    unsigned sign = (tags >> (7 * (lane & 3))) & 127;
    unsigned factor = (tags >> (28 + (lane & 3))) & 1;
    dst[i] = grid | (sign << 8) | (factor << 15);
    if (lane == 0)
        dst[groups * 32 + id] = p[0];
}

template <bool lanes>
__device__ __forceinline__ void decode_iq2(const uint16_t *weights, int tile, int groups, int lane,
                                           int &lo, int &hi, float &g) {
    unsigned id, pattern, factor;
    float d;
    if constexpr (lanes) {
        const unsigned word = weights[tile * 32 + lane];
        d = __half2float(__ushort_as_half(weights[groups * 32 + tile]));
        id = word & 255;
        pattern = (word >> 8) & 127;
        factor = (__ballot_sync(active, word & 32768) >> (lane & ~3)) & 15;
    } else {
        const uint16_t *p = weights + tile * 33;
        d = __half2float(__ushort_as_half(p[0]));
        const unsigned word = p[1 + lane];
        const unsigned code = __shfl_sync(active, word, (lane & 3) / 2, 4);
        const unsigned tags =
            __shfl_sync(active, word, 2, 4) | (__shfl_sync(active, word, 3, 4) << 16);
        id = (code >> (8 * (lane & 1))) & 255;
        pattern = (tags >> (7 * (lane & 3))) & 127;
        factor = tags >> 28;
    }
    const uint64_t mags = iq2xxs_grid[id];
    const uint64_t sign = ksigns64[pattern];
    lo = signed_grid(uint32_t(mags), uint32_t(sign));
    hi = signed_grid(uint32_t(mags >> 32), uint32_t(sign >> 32));
    g = d * (float(factor * 2 + 1) * 0.125f);
}

// Prefill uses one block to bin token/route pairs by expert. The bins
// and up to four source positions per group never leave the device.
// Each dot product is accumulated in the decode order. Entries are
// written to their original job index before the weighted reduction.
struct Packet {
    int expert, jobs[4];
};

__global__ void pack_jobs(const int *ids, int jobs, Packet *packets) {
    __shared__ int count[513], base[513], cursor[513];
    const int lane = threadIdx.x;
    for (int i = lane; i < 513; i += blockDim.x) {
        count[i] = 0;
        cursor[i] = 0;
    }
    __syncthreads();
    for (int j = lane; j < jobs; j += blockDim.x) {
        int id = ids[j];
        atomicAdd(&count[unsigned(id) < 512 ? id : 512], 1);
    }
    __syncthreads();
    if (lane == 0) {
        int blocks = 0;
        for (int i = 0; i < 513; i++) {
            base[i] = blocks;
            blocks += (count[i] + 3) / 4;
        }
        packets[0].expert = blocks;
    }
    __syncthreads();
    for (int j = lane; j < jobs; j += blockDim.x) {
        int id = ids[j];
        id = unsigned(id) < 512 ? id : 512;
        const int i = atomicAdd(&cursor[id], 1);
        Packet &slot = packets[1 + base[id] + i / 4];
        slot.jobs[i % 4] = j;
        if (!(i % 4)) {
            slot.expert = id;
            for (int k = count[id] - i; k < 4; k++)
                slot.jobs[k] = -1;
        }
    }
}

template <int K, int N, bool up, bool lanes>
__global__ void packed_rows(const uint16_t *weights, const int8_t *q, const float *scales,
                            const Packet *packets, float *result, int top, int capacity) {
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int packet = idx / N, row = idx % N, lane = threadIdx.x & 31;
    if (packet >= packets[0].expert)
        return;
    const Packet &p = packets[1 + packet];
    const int which = p.expert;
    if (unsigned(which) >= unsigned(capacity)) {
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (p.jobs[j] >= 0)
                    result[p.jobs[j] * N + row] = 0.f;
        }
        return;
    }
    const int tile = (which * N + row) * (K / 256);
    int offsets[4];
    float sum[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int job = p.jobs[j];
        offsets[j] = job < 0 ? -1 : (up ? job / top : job) * K + lane * 8;
    }
#pragma unroll 2
    for (int block = 0; block < K / 256; ++block) {
        int lo, hi;
        float g;
        decode_iq2<lanes>(weights, tile + block, capacity * per_expert, lane, lo, hi, g);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (offsets[j] >= 0) {
                const int offset = offsets[j] + block * 256;
                const int2 a = *reinterpret_cast<const int2 *>(q + offset);
                int dot = __dp4a(hi, a.y, __dp4a(lo, a.x, 0));
                sum[j] += g * scales[offset / 32] * float(dot);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (offsets[j] < 0)
            continue;
#pragma unroll
        for (int step = 16; step; step >>= 1)
            sum[j] += __shfl_down_sync(active, sum[j], step);
        if (!lane)
            result[p.jobs[j] * N + row] = sum[j];
    }
}

// A positive map entry selects a row in the compact resident bank. Each
// staged or directly mapped expert instead has its own payload and scale
// section. CPU jobs and other shards contribute zeros in this projection.
__device__ __forceinline__ int locate(int which, int job, const int *map,
                                       const uint16_t *remote, bool direct,
                                       const uint16_t *&weights, int &capacity) {
    if (unsigned(which) >= 512)
        return -1;
    int slot = map[which];
    if (slot >= 0 || !remote || slot < capacity - 512)
        return slot;
    int offset = direct ? -(slot + 1) : job;
    weights = remote + offset * (per_expert * 33);
    capacity = 1;
    return 0;
}

template <int K, int N, bool up, bool int8_mode, bool lanes>
__global__ void expert_rows(const uint16_t *weights, const float *x, const int8_t *q,
                            const float *scales, const int *ids, const int *map, float *result,
                            int top, int jobs, int capacity, const uint16_t *remote) {
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (index >= jobs * N)
        return;
    const int job = index / N, row = index % N;
    int which = ids[job];
    if (map)
        which = locate(which, job, map, remote, false, weights, capacity);
    if (unsigned(which) >= unsigned(capacity)) {
        if (lane == 0)
            result[index] = 0.f;
        return;
    }
    const int src = (up ? job / top : job) * K;
    const int tile = (which * N + row) * (K / 256);
    float sum = 0.f;
#pragma unroll 4
    for (int block = 0; block < K / 256; ++block) {

        int lo, hi;
        float g;
        decode_iq2<lanes>(weights, tile + block, capacity * per_expert, lane, lo, hi, g);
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

// The native MXFP4 payload packs two adjacent E2M1 values per byte.
// Scale by two to express the entire codebook as signed bytes, including
// negative zero. The corresponding factor of 1/2 enters the shared scale.
__device__ __forceinline__ int native_codes(unsigned w) {
    const unsigned signs = __byte_perm(0, 0xffffffffu, (w >> 1) & 0x4444);
    const unsigned positive = __byte_perm(0x03020100, 0x0c080604, w & 0x7777);
    const unsigned negative = __byte_perm(0xfdfeff00, 0xf4f8fafc, w & 0x7777);
    return (negative & signs) | (positive & ~signs);
}

__device__ __forceinline__ float native_scale(unsigned e) {
    // E8M0 255 is rejected by the loader. Preserve subnormal exponents.
    return __uint_as_float(e > 1 ? ((e - 1) << 23) : (0x200000u << e));
}

template <int K, int N>
__device__ __forceinline__ void native_rows(const uint8_t *mx, int expert, int row, int x,
                                            const int2 *q, const float *scales, float *result) {
    constexpr int count = K * N;
    const uint8_t *data = mx + expert * (count / 2 + count / 32);
    const auto *codes = reinterpret_cast<const uint32_t *>(data);
    const auto *exp = data + count / 2;
    const int lane = threadIdx.x & 31;
    float sum[4] = {};
#pragma unroll 4
    for (int b = 0; b < K / 256; ++b) {
        const int2 a = q[x + b * 32];
        const float scale = scales[x / 4 + b * 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = (row % N + j) * (K / 8) + b * 32 + lane;
            const unsigned w = codes[i];
            const int dot = __dp4a(native_codes(w >> 16), a.y,
                                    __dp4a(native_codes(w), a.x, 0));
            sum[j] += (native_scale(exp[i / 4]) * scale) * float(dot);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int step = 16; step; step >>= 1)
            sum[j] += __shfl_down_sync(active, sum[j], step);
        if (!lane)
            result[row + j] = sum[j];
    }
}

template <int K, int N>
__device__ __forceinline__ void iq_four(const uint16_t *base, int id, int capacity, int row,
                                        int x, const int2 *q, const float *scales, float *result) {
    constexpr int rows = 4, blocks = K / 256;
    const int lane = threadIdx.x & 31;
    const int first = (id * N + row % N) * blocks;
    float sum[rows] = {};
#pragma unroll 4
    for (int b = 0; b < blocks; ++b) {
        const int2 a = q[x + b * 32];
        const float scale = scales[x / 4 + b * 8];
#pragma unroll
        for (int j = 0; j < rows; ++j) {
            int lo, hi;
            float g;
            decode_iq2<true>(base, first + j * blocks + b, capacity * per_expert,
                             lane, lo, hi, g);
            int dot = __dp4a(hi, a.y, __dp4a(lo, a.x, 0));
            sum[j] += (g * scale) * float(dot);
        }
    }
#pragma unroll
    for (int j = 0; j < rows; ++j) {
#pragma unroll
        for (int step = 16; step; step >>= 1)
            sum[j] += __shfl_down_sync(active, sum[j], step);
        if (!lane)
            result[row + j] = sum[j];
    }
}

// Reuse the same four decoded weight rows for up to four token routes.
// A packet holds logical ids. The physical bank can be compact if the
// absent jobs are independently computed by a CPU or by run_misses().
// Keeping per-job accumulators separate preserves the warp reduction order.
template <int K, int N, bool up>
__global__ void packed_wide(const uint16_t *__restrict__ weights, const int2 *__restrict__ q,
                            const float *__restrict__ scales, const Packet *__restrict__ packets,
                            float *result, const int *map, int capacity) {
    constexpr int tile_rows = 4, blocks = K / 256;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * tile_rows;
    const int lane = threadIdx.x & 31;
    for (int i = blockIdx.y; i < packets[0].expert; i += gridDim.y) {
        const Packet p = packets[i + 1];
        const int which = map && unsigned(p.expert) < 512 ? map[p.expert] : p.expert;
        if (unsigned(which) >= unsigned(capacity)) {
            if (!lane) {
#pragma unroll
                for (int a = 0; a < 4; ++a)
                    if (p.jobs[a] >= 0)
#pragma unroll
                        for (int r = 0; r < tile_rows; ++r)
                            result[p.jobs[a] * N + row + r] = 0.f;
            }
            continue;
        }
        int base[4];
#pragma unroll
        for (int a = 0; a < 4; ++a)
            base[a] = (up ? p.jobs[a] / 10 : p.jobs[a]) * (K / 8) + lane;
        if (p.jobs[1] < 0) {
            iq_four<K, N>(weights, which, capacity, p.jobs[0] * N + row, base[0], q, scales,
                          result);
            continue;
        }
        float sums[4][tile_rows] = {};
#pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            int2 act[4];
            float norm[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) {
                if (p.jobs[a] < 0)
                    continue;
                const int x = base[a] + 32 * b;
                act[a] = q[x];
                norm[a] = scales[x / 4];
            }
#pragma unroll
            for (int r = 0; r < tile_rows; ++r) {
                int lo, hi;
                float g;
                const int tile = (which * N + row + r) * blocks + b;
                decode_iq2<true>(weights, tile, capacity * per_expert, lane, lo, hi, g);
#pragma unroll
                for (int a = 0; a < 4; ++a) {
                    if (p.jobs[a] < 0)
                        continue;
                    const int dot = __dp4a(hi, act[a].y, __dp4a(lo, act[a].x, 0));
                    sums[a][r] += (g * norm[a]) * float(dot);
                }
            }
        }
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (p.jobs[a] < 0)
                continue;
#pragma unroll
            for (int r = 0; r < tile_rows; ++r) {
                float value = sums[a][r];
#pragma unroll
                for (int step = 16; step; step >>= 1)
                    value += __shfl_down_sync(active, value, step);
                if (!lane)
                    result[p.jobs[a] * N + row + r] = value;
            }
        }
    }
}

// Decode typically has few misses. Limit the empty-case launch and let
// each warp walk additional work for large prefill packets.
template <int K, int N, bool up>
__global__ void missed_rows(const uint16_t *weights, const Misses *items,
                            const int2 *q, const float *scales, float *result) {
    const int local = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 4;
    const int lane = threadIdx.x & 31;
    for (int a = blockIdx.y; a < items->count; a += gridDim.y) {
        const int job = items->jobs[a];
        const int slot = items->slot[items->source[job]];
        const uint16_t *base = weights + slot * (per_expert * 33);
        const int x = (up ? job / 10 : job) * (K / 8) + lane;
        iq_four<K, N>(base, 0, 1, job * N + local, x, q, scales, result);
    }
}

// The next four rows use the same quantized input. Keep four independent
// accumulators in each lane, preserving the dot and warp reduction order.
// Compile the fully resident path separately to avoid an extra map load.
template <int K, int N, bool up, bool mapped = false, bool mixed = false>
__global__ void wide_rows(const uint16_t *__restrict__ weights, const int2 *__restrict__ q,
                          const float *__restrict__ scales, const int *__restrict__ ids,
                          float *__restrict__ result, const int *map = nullptr,
                          const uint16_t *remote = nullptr, int capacity = 512,
                          bool direct = false, const uint8_t *mx = nullptr, int native = 0) {
    constexpr int rows = 4;
    static_assert(N % rows == 0 && K % 256 == 0);
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * rows;
    const int job = row / N;
    const uint16_t *base = weights;
    int id = ids[job];
    if constexpr (mapped)
        id = locate(id, job, map, remote, direct, base, capacity);
    const int x = (up ? job / 10 : job) * (K / 8) + lane;
    if constexpr (mixed) {
        if (id >= 512 && id - 512 < native) {
            native_rows<K, N>(mx, id - 512, row, x, q, scales, result);
            return;
        }
    }
    if (unsigned(id) >= unsigned(mapped ? capacity : 512)) {
        if (!lane)
            for (int j = 0; j < rows; ++j)
                result[row + j] = 0.f;
        return;
    }
    iq_four<K, N>(base, id, mapped ? capacity : 512, row, x, q, scales, result);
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

// One optional copy stream per execution queue. Its second buffer holds
// the down projection while the first projection is still being consumed.
struct Fetch {
    cudaStream_t side = nullptr;
    cudaEvent_t start = nullptr, up = nullptr, down = nullptr;
    // All scratch and weight tensors are caller owned, including during replay.
    Misses *work = nullptr;
    float *hidden = nullptr, *projected = nullptr, *scales = nullptr;
    int8_t *q = nullptr;
    int rows = 0, slots = 0;
    ~Fetch() {
        if (start) cudaEventDestroy(start);
        if (up) cudaEventDestroy(up);
        if (down) cudaEventDestroy(down);
        if (side) cudaStreamDestroy(side);
    }
};

// The fork happens immediately after routing. All temporary matrices
// including Q8 scales are private, so neither path needs a mid-layer join.
int run_misses(Fetch *fetch, const float *x, const int *ids, const int *map, int count,
               int slots, const uint16_t *a, const uint16_t *b, uint16_t *up,
               uint16_t *down, cudaStream_t stream) {
    auto *list = fetch->work;
    cudaStream_t s = fetch->side;
    cudaError_t status = cudaEventRecord(fetch->start, stream);
    if (!status) status = cudaStreamWaitEvent(s, fetch->start, 0);
    if (status) return int(status);
    miss_list<<<1, count <= 4 ? 64 : 256, 0, s>>>(ids, map, count * 10, slots, list);
    pull_pairs<<<48, 128, 0, s>>>(list,
        reinterpret_cast<const uint4 *>(a), reinterpret_cast<const uint4 *>(b),
        reinterpret_cast<uint4 *>(up), reinterpret_cast<uint4 *>(down));
    quant<false><<<count * 3, 256, 0, s>>>(x, fetch->q, fetch->scales, count * 768);
    const int2 *codes = reinterpret_cast<const int2 *>(fetch->q);
    missed_rows<768, 4096, true><<<dim3(512, 2), 64, 0, s>>>(
        up, list, codes, fetch->scales, fetch->hidden);
    quant<true><<<count * 10 * 16, 256, 0, s>>>(
        fetch->hidden, fetch->q, fetch->scales, count * 10 * 4096, list);
    missed_rows<4096, 768, false><<<dim3(48, 3), 128, 0, s>>>(
        down, list, codes, fetch->scales, fetch->projected);
    status = cudaGetLastError();
    if (!status) status = cudaEventRecord(fetch->down, s);
    return int(status);
}

template <bool int8_mode, bool lanes>
int run(const uint16_t *up, const uint16_t *down, const float *x, const int *ids,
        const float *factors, const int *map, float *out, float *scratch, int count, int top,
        int capacity, cudaStream_t stream, void *plan, const uint16_t *cold_up,
        const uint16_t *cold_down, uint16_t *staging, bool grouped, bool partial, bool wide,
        Fetch *fetch, uint16_t *second, const uint8_t *mx_up, const uint8_t *mx_down, int native) {
    float *cold = nullptr;
    if (plan) {
        int status = pr_cpu_begin(plan, x, ids, count, top, stream, &cold);
        if (status)
            return status;
    }
    const int jobs = count * top;
    Fetch *split = fetch && fetch->work ? fetch : nullptr;
    if (split) {
        if (!wide || !lanes || !int8_mode || plan || partial || !map || !cold_up ||
            count < 1 || count > split->rows || top != 10 || !staging || !second ||
            (jobs > split->slots && 512 - capacity - native > split->slots))
            return -1;
        int rc = run_misses(split, x, ids, map, count, 512 - capacity - native,
                             cold_up, cold_down, staging, second, stream);
        if (rc) return rc;
        cold = split->projected;
        // The resident pass sees no staging pointer. A negative mapping
        // produces a zero placeholder, which combine() never consumes.
        cold_up = cold_down = nullptr;
        staging = nullptr;
        fetch = nullptr;
    }
    const bool direct = cold_up && !staging;
    if (fetch) {
        cudaError_t status = cudaEventRecord(fetch->start, stream);
        if (!status) status = cudaStreamWaitEvent(fetch->side, fetch->start, 0);
        if (status) return int(status);
        stage_cold<<<dim3(80, jobs), 256, 0, fetch->side>>>(
            reinterpret_cast<const uint4 *>(cold_up), reinterpret_cast<uint4 *>(staging),
            ids, map, capacity);
        status = cudaEventRecord(fetch->up, fetch->side);
        if (status) return int(status);
        stage_cold<<<dim3(80, jobs), 256, 0, fetch->side>>>(
            reinterpret_cast<const uint4 *>(cold_down), reinterpret_cast<uint4 *>(second),
            ids, map, capacity);
        status = cudaEventRecord(fetch->down, fetch->side);
        if (status) return int(status);
    }
    float *hidden = scratch;
    float *projected = partial ? out : hidden + jobs * 4096;
    float *scales = hidden + jobs * (4096 + 768);
    int8_t *q = reinterpret_cast<int8_t *>(scales + jobs * 128);
    if (int8_mode)
        quant<false><<<count * 3, 256, 0, stream>>>(x, q, scales, count * 768);
    // The extra packet storage is beyond the largest Q8 activation buffer.
    Packet *packets = reinterpret_cast<Packet *>(q + jobs * 4096);
    const int capacity_groups = jobs <= 513 ? jobs : 513 + (jobs - 513) / 4;
    if (grouped)
        pack_jobs<<<1, 512, 0, stream>>>(ids, jobs, packets);
    if (fetch) {
        cudaError_t status = cudaStreamWaitEvent(stream, fetch->up, 0);
        if (status) return int(status);
    } else if (cold_up && !direct)
        stage_cold<<<dim3(80, jobs), 256, 0, stream>>>(reinterpret_cast<const uint4 *>(cold_up),
                                                       reinterpret_cast<uint4 *>(staging), ids, map,
                                                       capacity);
    if (grouped && wide)
        packed_wide<768, 4096, true><<<dim3(512, 64), 64, 0, stream>>>(
            up, reinterpret_cast<const int2 *>(q), scales, packets, hidden, map, capacity);
    else if (grouped)
        packed_rows<768, 4096, true, lanes><<<capacity_groups * 512, 256, 0, stream>>>(
            up, q, scales, packets, hidden, top, capacity);
    else if (native)
        wide_rows<768, 4096, true, true, true><<<jobs * 512, 64, 0, stream>>>(
            up, reinterpret_cast<const int2 *>(q), scales, ids, hidden, map,
            direct ? cold_up : staging, capacity, direct, mx_up, native);
    else if (wide && map)
        wide_rows<768, 4096, true, true><<<jobs * 512, 64, 0, stream>>>(
            up, reinterpret_cast<const int2 *>(q), scales, ids, hidden, map,
            direct ? cold_up : staging, capacity, direct);
    else if (wide)
        wide_rows<768, 4096, true><<<jobs * 512, 64, 0, stream>>>(
            up, reinterpret_cast<const int2 *>(q), scales, ids, hidden);
    else
        expert_rows<768, 4096, true, int8_mode, lanes><<<jobs * 512, 256, 0, stream>>>(
            up, x, q, scales, ids, map, hidden, top, jobs, capacity, staging);
    if (int8_mode)
        quant<true><<<jobs * 16, 256, 0, stream>>>(hidden, q, scales, jobs * 4096);
    if (fetch) {
        cudaError_t status = cudaStreamWaitEvent(stream, fetch->down, 0);
        if (status) return int(status);
        staging = second;
    } else if (cold_down && !direct)
        stage_cold<<<dim3(80, jobs), 256, 0, stream>>>(reinterpret_cast<const uint4 *>(cold_down),
                                                       reinterpret_cast<uint4 *>(staging), ids, map,
                                                       capacity);
    if (grouped && wide)
        packed_wide<4096, 768, false><<<dim3(48, 64), 128, 0, stream>>>(
            down, reinterpret_cast<const int2 *>(q), scales, packets, projected, map, capacity);
    else if (grouped)
        packed_rows<4096, 768, false, lanes><<<capacity_groups * 96, 256, 0, stream>>>(
            down, q, scales, packets, projected, top, capacity);
    else if (native)
        wide_rows<4096, 768, false, true, true><<<jobs * 48, 128, 0, stream>>>(
            down, reinterpret_cast<const int2 *>(q), scales, ids, projected, map,
            direct ? cold_down : staging, capacity, direct, mx_down, native);
    else if (wide && map)
        wide_rows<4096, 768, false, true><<<jobs * 48, 128, 0, stream>>>(
            down, reinterpret_cast<const int2 *>(q), scales, ids, projected, map,
            direct ? cold_down : staging, capacity, direct);
    else if (wide && count >= 4)
        wide_rows<4096, 768, false><<<jobs * 48, 128, 0, stream>>>(
            down, reinterpret_cast<const int2 *>(q), scales, ids, projected);
    else
        expert_rows<4096, 768, false, int8_mode, lanes><<<jobs * 96, 256, 0, stream>>>(
            down, hidden, q, scales, ids, map, projected, top, jobs, capacity, staging);
    if (plan) {
        int status = pr_cpu_join(plan, stream);
        if (status)
            return status;
    }
    if (split) {
        const cudaError_t status = cudaStreamWaitEvent(stream, split->down, 0);
        if (status) return int(status);
    }
    if (!partial)
        combine<<<count * 3, 256, 0, stream>>>(projected, factors, top, count, out, cold, ids, map);
    return int(cudaGetLastError());
}
} // namespace

extern "C" size_t pr_expert_scratch(int count, int top) {
    if (count <= 0 || count > 4096 || top <= 0 || top > 10)
        return 0;
    return size_t(count) * top * (4 * (4096 + 768 + 128) + 4096 + sizeof(Packet)) + sizeof(Packet);
}

extern "C" void *pr_fetch_create() {
    auto *f = new (std::nothrow) Fetch();
    if (f && (!cudaStreamCreateWithFlags(&f->side, cudaStreamNonBlocking) &&
              !cudaEventCreateWithFlags(&f->start, cudaEventDisableTiming) &&
              !cudaEventCreateWithFlags(&f->up, cudaEventDisableTiming) &&
              !cudaEventCreateWithFlags(&f->down, cudaEventDisableTiming)))
        return f;
    delete f;
    return nullptr;
}
extern "C" size_t pr_split_scratch(int rows) { return split_bytes(rows); }
extern "C" void *pr_split_create_v2(int rows, int slots, void *storage, size_t bytes) {
    const size_t need = split_bytes(rows);
    if (!need || bytes < need || !storage || uintptr_t(storage) % 16 || slots < 1 || slots > 512)
        return nullptr;
    auto *f = static_cast<Fetch *>(pr_fetch_create());
    if (!f) return nullptr;
    f->rows = rows;
    f->slots = slots;
    f->work = static_cast<Misses *>(storage);
    const int jobs = rows * 10;
    f->hidden = reinterpret_cast<float *>(f->work + 1);
    f->projected = f->hidden + jobs * 4096;
    f->scales = f->projected + jobs * 768;
    f->q = reinterpret_cast<int8_t *>(f->scales + jobs * 128);
    return f;
}
extern "C" void pr_fetch_destroy(void *p) { delete static_cast<Fetch *>(p); }

extern "C" int pr_expert_forward_v3(const uint16_t *up, const uint16_t *down, const float *x,
                                 const int *ids, const float *factors, const int *map, float *out,
                                 float *scratch, size_t bytes, int count, int top, int capacity,
                                 int approximate, cudaStream_t stream, void *plan,
                                 const uint16_t *cold_up, const uint16_t *cold_down,
                                 uint16_t *staging, void *fetch, uint16_t *second,
                                 const uint8_t *mx_up, const uint8_t *mx_down, int native) {
    const size_t n = pr_expert_scratch(count, top);
    const bool partial = (approximate & 8) != 0;
    const bool wide = (approximate & 16) != 0;
    approximate &= ~(8 | 16);
    if ((!up && capacity) || (!down && capacity) || !x || !ids || !factors || !out || !scratch ||
        !n || n > bytes || capacity < 0 || capacity > 512 || native < 0 ||
        native > 512 - capacity || (!capacity && native != 512) ||
        (native && (!mx_up || !mx_down || !map || !wide)) ||
        (map && !plan && !cold_up && !partial && !(native && native + capacity == 512)) ||
        (bool(fetch) != bool(second)) || (fetch && (!staging || second == staging)) ||
        (wide && (!(approximate & 4) || (!map && capacity != 512) || top != 10)) ||
        (partial && (plan || cold_up || !(approximate & 1))) ||
        (bool(cold_up) != bool(cold_down)) ||
        (staging && !cold_up) || (cold_up && (!map || plan || (!wide && !staging))) ||
        (cold_up && count > 4 && !(fetch && static_cast<Fetch *>(fetch)->work)) ||
        (plan && (!map || !approximate)) ||
        (approximate != 0 && approximate != 1 && approximate != 3 && approximate != 5 &&
         approximate != 7))
        return -1;
    auto fn =
        (approximate & 4) ? run<true, true> : (approximate ? run<true, false> : run<false, false>);
    const bool separate = plan || (fetch && static_cast<Fetch *>(fetch)->work);
    const bool grouped = (approximate & 2) &&
        (wide ? count >= 32 && !native && (!map || separate) : !map && count >= 128);
    return fn(up, down, x, ids, factors, map, out, scratch, count, top, capacity, stream, plan,
              cold_up, cold_down, staging, grouped, partial, wide,
              static_cast<Fetch *>(fetch), second, mx_up, mx_down, native);
}

// Keep the original top-k order across shards. A sum of two partial
// reductions would change rounding, even with exactly the same expert ids.
extern "C" int pr_expert_merge(const float *home, const float *other, const int *ids,
                                const int *map, const float *coeff, float *out,
                                int n, int top, cudaStream_t stream) {
    if (!home || !other || !ids || !map || !coeff || !out || !pr_expert_scratch(n, top))
        return -1;
    combine<<<n * 3, 256, 0, stream>>>(home, coeff, top, n, out, other, ids, map);
    return int(cudaGetLastError());
}

extern "C" void *pr_cuda_alias(void *host) {
    void *dev = nullptr;
    if (!host || cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return dev;
}
extern "C" int pr_expert_lanes(const uint16_t *src, uint16_t *dst, int count, cudaStream_t stream) {
    if (!src || !dst || src == dst || count <= 0 || count > 512)
        return -1;
    const int groups = count * per_expert;
    transpose_iq2<<<groups / 8, 256, 0, stream>>>(src, dst, groups);
    return int(cudaGetLastError());
}
