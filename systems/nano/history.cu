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
