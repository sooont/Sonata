// Exact two-tier MQA storage. Each row is K[256], V[256] in binary16.
// A request owns its rows. Writes, gathers and ring replacement serialize on
// the caller's stream. Prefix is immutable and length only advances.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
__global__ void store_rows(const uint4 *src, uint4 *primary, uint4 *recent, const int *pos,
                           int capacity, int hot, int step) {
    const int i = blockIdx.x, batch = i / step;
    const int address = pos[batch] + i % step;
    if (unsigned(address) >= unsigned(capacity))
        return;
    const int j = threadIdx.x;
    const uint4 value = src[64 * i + j];
    primary[64 * (batch * capacity + address) + j] = value;
    if (hot > 0 && i % step + hot >= step)
        recent[64 * (batch * hot + address % hot) + j] = value;
}

__global__ void gather_rows(const uint4 *primary, const uint4 *recent, uint4 *dst, const int *pos,
                            const int *ids, int capacity, int hot, int width, int step) {
    const int i = blockIdx.x;
    const int batch = i / width;
    const int j = threadIdx.x;
    const int a = ids ? ids[i] : i % width;
    const int end = min(capacity, pos[batch] + step);
    if (unsigned(a) >= unsigned(end)) {
        dst[64 * i + j] = make_uint4(0, 0, 0, 0);
        return;
    }
    const uint4 *line = hot > 0 && a >= end - hot ? recent + 64 * (batch * hot + a % hot)
                                                  : primary + 64 * (batch * capacity + a);
    dst[64 * i + j] = line[j];
}
} // namespace

extern "C" void *pr_host_alloc(size_t bytes) {
    if (bytes == 0)
        return nullptr;
    void *cpu = nullptr;
    if (cudaHostAlloc(&cpu, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    void *device = nullptr;
    if (cudaHostGetDevicePointer(&device, cpu, 0) != cudaSuccess || device != cpu) {
        (void)cudaGetLastError();
        cudaFreeHost(cpu);
        return nullptr;
    }
    return cpu;
}

extern "C" int pr_host_free(void *ptr) { return int(cudaFreeHost(ptr)); }

extern "C" int pr_history(uint4 *primary, uint4 *recent, const int *pos, const uint4 *append,
                          uint4 *selected, const int *ids, int b, int step, int capacity, int hot,
                          int width, cudaStream_t s) {
    if (!primary || !pos || (!append && !selected) || b < 1 || b > 256 || step < 1 ||
        step > capacity || capacity > (1 << 20) || hot < 0 || hot > capacity || (hot && !recent) ||
        width < 0 || (selected && width == 0) || int64_t(b) * capacity > (1 << 24) ||
        int64_t(b) * width > (1 << 24))
        return -1;
    if (append)
        store_rows<<<b * step, 64, 0, s>>>(append, primary, recent, pos, capacity, hot, step);
    if (selected)
        gather_rows<<<b * width, 64, 0, s>>>(primary, recent, selected, pos, ids, capacity, hot,
                                             width, step);
    return int(cudaGetLastError());
}

// Optional associative cache for repeatedly selected, non-contiguous keys.
// Each lookup needs a tag check: the inverse map may contain old entries.
// All updates run after the gather, so one miss cannot evict another hit
// before its value is copied. The host copy stays authoritative.
namespace {
__global__ void put_locations(int *loc, int *tags, const int *pos, int capacity, int hot,
                              int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= min(step, hot))
        return;
    int b = blockIdx.y;
    int key = pos[b] + step - 1 - i;
    if (unsigned(key) >= unsigned(capacity))
        return;
    int slot = key % hot;
    loc[b * capacity + key] = slot;
    tags[b * hot + slot] = key;
}

__global__ void read_selected(const uint4 *primary, const uint4 *cache, uint4 *out, const int *pos,
                              const int *ids, int capacity, int hot, int width, int step,
                              const int *loc, const int *tags) {
    const int i = blockIdx.x, b = i / width, lane = threadIdx.x;
    const int key = ids ? ids[i] : i % width;
    const int end = min(capacity, pos[b] + step);
    uint4 value = make_uint4(0, 0, 0, 0);
    if (unsigned(key) < unsigned(end)) {
        int slot = loc[b * capacity + key];
        if (unsigned(slot) < unsigned(hot) && tags[b * hot + slot] == key)
            value = cache[64 * (b * hot + slot) + lane];
        else
            value = primary[64 * (b * capacity + key) + lane];
    }
    out[64 * i + lane] = value;
}

__global__ void remember_selected(uint4 *cache, const uint4 *out, const int *pos, const int *ids,
                                  int capacity, int hot, int width, int *loc, int *tags) {
    int i = blockIdx.x, b = i / width, lane = threadIdx.x;
    int key = ids[i], end = min(capacity, pos[b] + 1);
    if (unsigned(key) >= unsigned(end))
        return;
    // Rotate spare slots through the cache when width is smaller than hot.
    int slot = (i % width + end) % hot;
    if (!lane) {
        tags[b * hot + slot] = key;
        atomicExch(loc + b * capacity + key, slot);
    }
    cache[64 * (b * hot + slot) + lane] = out[64 * i + lane];
}
} // namespace

extern "C" int pr_remember(uint4 *primary, uint4 *recent, const int *pos, const uint4 *append,
                           uint4 *selected, const int *ids, int b, int step, int capacity, int hot,
                           int width, cudaStream_t s, int *loc, int *tags) {
    if (!primary || !recent || !pos || (!append && !selected) || b < 1 || b > 256 || step < 1 ||
        step > capacity || capacity > (1 << 20) || hot < 1 || hot > capacity || width < 0 ||
        (selected && width == 0) || int64_t(b) * capacity > (1 << 24) ||
        int64_t(b) * width > (1 << 24) || !loc || !tags)
        return -1;
    if (append) {
        store_rows<<<b * step, 64, 0, s>>>(append, primary, recent, pos, capacity, hot, step);
        put_locations<<<dim3(((step < hot ? step : hot) + 127) / 128, b), 128, 0, s>>>(
            loc, tags, pos, capacity, hot, step);
    }
    if (selected) {
        read_selected<<<b * width, 64, 0, s>>>(primary, recent, selected, pos, ids, capacity, hot,
                                               width, step, loc, tags);
        if (ids && step == 1 && width <= hot)
            remember_selected<<<b * width, 64, 0, s>>>(recent, selected, pos, ids, capacity, hot,
                                                       width, loc, tags);
    }
    return int(cudaGetLastError());
}

// Rebuild the direct-mapped GPU ring from the immutable host prefix.
// One CTA per valid row, with disjoint destinations even after wraparound.
namespace {
__global__ void rewind_rows(const uint4 *primary, uint4 *recent, int *loc, int *tags,
                            int length, int hot) {
    const int key = length - 1 - blockIdx.x;
    const int slot = key % hot;
    const int lane = threadIdx.x;
    recent[slot * 64 + lane] = primary[key * 64 + lane];
    if (!lane && tags) {
        tags[slot] = key;
        loc[key] = slot;
    }
}
} // namespace

extern "C" int pr_rewind(const uint4 *primary, uint4 *recent, int *loc, int *tags, int length,
                          int capacity, int hot, cudaStream_t stream) {
    if (!primary || !recent || bool(tags) != bool(loc) || length <= 0 || length > capacity ||
        capacity > (1 << 20) || hot <= 0 || hot > capacity)
        return -1;
    int n = length < hot ? length : hot;
    rewind_rows<<<n, 64, 0, stream>>>(primary, recent, loc, tags, length, hot);
    return int(cudaGetLastError());
}
