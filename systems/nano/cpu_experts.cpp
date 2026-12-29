// Copyright PocketRoute contributors. See LICENSE.
// An IQ2_XXS x Q8 cold-expert path. The CPU worker pool is private to one
// submitting stream. Host functions never call CUDA or allocate memory.
#include <cuda_runtime_api.h>
#include <immintrin.h>
#include "square.hpp"
#include <pthread.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

namespace {
inline uint32_t read32(const uint8_t *p) {
    uint32_t x;
    std::memcpy(&x, p, sizeof(x));
    return x;
}

inline __m256i lookup(const uint64_t *t, uint32_t a, unsigned b, unsigned mask) {
    return _mm256_set_epi64x(t[(a >> (3 * b)) & mask], t[(a >> (2 * b)) & mask], t[(a >> b) & mask],
                             t[a & mask]);
}

template <int K> inline float row(const uint8_t *w, const int8_t *x, const float *sc) {
    // Match the GPU warp reduction. Keep one accumulator per eight codes.
    __m128 sum[8];
    for (int i = 0; i < 8; ++i)
        sum[i] = _mm_setzero_ps();
    for (int b = 0; b < K / 256; ++b, w += 66, x += 256, sc += 8) {
        uint16_t half;
        std::memcpy(&half, w, 2);
        const float d = _cvtsh_ss(half);
        for (int g = 0; g < 8; ++g) {
            const uint8_t *p = w + 2 + 8 * g;
            const unsigned tags = read32(p + 4);
            const auto mag = lookup(iq2xxs_grid, read32(p), 8, 255);
            const auto mask = lookup(ksigns64, tags, 7, 127);
            const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 32 * g));
            const auto signed_x = _mm256_sub_epi8(_mm256_xor_si256(a, mask), mask);
            // No i16 saturation. Products add in pairs and 2*43*127 < 32768.
            const auto p2 = _mm256_maddubs_epi16(mag, signed_x);
            const auto p4 = _mm256_madd_epi16(p2, _mm256_set1_epi16(1));
            const auto dot =
                _mm_hadd_epi32(_mm256_castsi256_si128(p4), _mm256_extracti128_si256(p4, 1));
            const float z = d * ((2 * (tags >> 28) + 1) * .125f) * sc[g];
            sum[g] = _mm_fmadd_ps(_mm_cvtepi32_ps(dot), _mm_set1_ps(z), sum[g]);
        }
    }
    for (int s = 4; s; s >>= 1)
        for (int i = 0; i < s; ++i)
            sum[i] = _mm_add_ps(sum[i], sum[i + s]);
    auto a = _mm_add_ps(sum[0], _mm_movehl_ps(sum[0], sum[0]));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}

inline void quant32(const float *x, int8_t *q, float *scale) {
    float m = 0;
    for (int j = 0; j < 32; ++j)
        m = std::max(m, std::fabs(x[j]));
    *scale = m * (1.f / 127.f);
    if (*scale == 0) {
        std::memset(q, 0, 32);
        return;
    }
    const auto d = _mm256_set1_ps(*scale);
    for (int j = 0; j < 32; j += 8) {
        auto a = _mm256_cvtps_epi32(_mm256_div_ps(_mm256_loadu_ps(x + j), d));
        auto b = _mm_packs_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
        _mm_storel_epi64(reinterpret_cast<__m128i *>(q + j), _mm_packs_epi16(b, b));
    }
}

struct Plan;
struct Pool {
    // One submitting CUDA stream, one CPU branch, one in-flight batch.
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    void *buffer = nullptr;
    int *ids = nullptr;
    float *x = nullptr, *out = nullptr;
    std::vector<int8_t> qx, qh;
    std::vector<float> sx, sh;
    std::vector<int> jobs;
    std::vector<std::thread> workers;
    std::atomic<unsigned> generation{0}, done{0};
    std::atomic<int> bind_errors{0};
    std::mutex mu;
    std::condition_variable changed;
    int n = 0, limit = 0, used = 0;
    bool up = false;
    Plan *work = nullptr;
    std::atomic<uint64_t> calls{0}, cold{0};

    void launch(Plan *p, bool first);
    void compute(int i);
    void worker(int id, int cpu) {
        if (cpu >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
            if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set))
                ++bind_errors;
        }
        unsigned seen = 0;
        for (;;) {
            // Sleep between requests. Brief spinning avoids waking the
            // entire worker pool twice per projection on short batches.
            for (int j = 0; j < 8000 && seen == generation.load(std::memory_order_acquire); ++j)
                _mm_pause();
            if (seen == generation.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> guard(mu);
                changed.wait(guard,
                             [&] { return generation.load(std::memory_order_acquire) != seen; });
            }
            seen = generation.load(std::memory_order_acquire);
            if (!work)
                return;
            compute(id);
            done.fetch_add(1, std::memory_order_acq_rel);
        }
    }

    void start(int limit_, int n_, const int *cpus) {
        n = n_;
        limit = limit_;
        const size_t count = size_t(limit) * 10;
        qx.resize(limit * 768);
        qh.resize(count * 4096);
        sx.resize(limit * 24);
        sh.resize(count * 128);
        jobs.resize(count);
        const size_t bytes =
            sizeof(float) * limit * 768 + sizeof(int) * count + sizeof(float) * count * 768;
        if (cudaHostAlloc(&buffer, bytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&join, cudaEventDisableTiming) != cudaSuccess)
            throw std::runtime_error("CPU staging allocation");
        void *alias = nullptr;
        if (cudaHostGetDevicePointer(&alias, buffer, 0) != cudaSuccess || alias != buffer)
            throw std::runtime_error("CPU staging requires UVA");
        x = static_cast<float *>(buffer);
        ids = reinterpret_cast<int *>(x + limit * 768);
        out = reinterpret_cast<float *>(ids + count);
        for (int i = 0; i < n; ++i)
            workers.emplace_back(&Pool::worker, this, i, cpus ? cpus[i] : -1);
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> guard(mu);
            work = nullptr;
            ++generation;
        }
        changed.notify_all();
        for (auto &t : workers)
            t.join();
        if (join)
            cudaEventDestroy(join);
        if (fork)
            cudaEventDestroy(fork);
        if (side)
            cudaStreamDestroy(side);
        if (buffer)
            cudaFreeHost(buffer);
    }
};

struct Plan {
    Pool *pool;
    const uint8_t *first, *second;
    const int *map;
    int count, top;
};

void Pool::compute(int i) {
    const int mult = up ? 128 : 24;
    const int total = used * mult;
    const int begin = total * i / n, end = total * (i + 1) / n;
    for (int z = begin; z < end; ++z) {
        const int slot = jobs[z / mult], r = (z % mult) * 32;
        const size_t expert = ids[slot];
        const int a = slot / work->top;
        if (up) {
            const auto *w = work->first + (expert * 4096 + r) * (768 / 256 * 66);
            float tmp[32];
            for (int j = 0; j < 32; ++j, w += 198) {
                const float h = row<768>(w, &qx[a * 768], &sx[a * 24]);
                tmp[j] = pr_square(h);
            }
            quant32(tmp, &qh[slot * 4096 + r], &sh[slot * 128 + r / 32]);
        } else {
            const auto *w = work->second + (expert * 768 + r) * (4096 / 256 * 66);
            for (int j = 0; j < 32; ++j, w += 1056)
                out[slot * 768 + r + j] = row<4096>(w, &qh[slot * 4096], &sh[slot * 128]);
        }
    }
}

void Pool::launch(Plan *plan, bool first) {
    done.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> guard(mu);
        work = plan;
        up = first;
        generation.fetch_add(1, std::memory_order_release);
    }
    changed.notify_all();
    while (done.load(std::memory_order_acquire) != unsigned(n))
        _mm_pause();
}

void CUDART_CB execute(void *ctx) {
    auto *plan = static_cast<Plan *>(ctx);
    Pool &p = *plan->pool;
    p.used = 0;
    for (int t = 0; t < plan->count; ++t) {
        int start = p.used;
        for (int j = t * plan->top; j < (t + 1) * plan->top; ++j)
            if (unsigned(p.ids[j]) < 512 && plan->map[p.ids[j]] < 0)
                p.jobs[p.used++] = j;
        if (start != p.used)
            for (int k = 0; k < 24; ++k)
                quant32(p.x + t * 768 + 32 * k, &p.qx[t * 768 + 32 * k], &p.sx[t * 24 + k]);
    }
    ++p.calls;
    p.cold.fetch_add(p.used, std::memory_order_relaxed);
    if (p.used) {
        p.launch(plan, true);
        p.launch(plan, false);
    }
}
} // namespace

extern "C" void *pr_cpu_create(int cap, int n, const int *cpus) {
    if (cap < 1 || cap > 4096 || n < 1 || n > 256)
        return nullptr;
    if (cpus)
        for (int i = 0; i < n; ++i)
            if (cpus[i] < 0 || cpus[i] >= CPU_SETSIZE)
                return nullptr;
    try {
        std::unique_ptr<Pool> ret(new Pool);
        ret->start(cap, n, cpus);
        return ret.release();
    } catch (...) {
        return nullptr;
    }
}
extern "C" void pr_cpu_destroy(Pool *p) { delete p; }
extern "C" uint64_t pr_cpu_stat(Pool *p, int which) {
    return which == 0 ? p->calls.load()
                      : (which == 1 ? p->cold.load() : uint64_t(p->bind_errors.load()));
}
extern "C" void *pr_cpu_plan(Pool *p, const uint8_t *up, const uint8_t *down, const int *table,
                             int count, int top) {
    if (!p || !up || !down || !table || count < 1 || count > p->limit || top < 1 || top > 10)
        return nullptr;
    return new (std::nothrow) Plan{p, up, down, table, count, top};
}
extern "C" void pr_cpu_release(Plan *plan) { delete plan; }

extern "C" int pr_cpu_begin(Plan *plan, const float *x, const int *ids, int count, int top,
                            cudaStream_t s, float **out) {
    if (!plan || count != plan->count || top != plan->top)
        return -1;
    auto &p = *plan->pool;
    *out = p.out;
    cudaError_t e = cudaEventRecord(p.fork, s);
    if (!e)
        e = cudaStreamWaitEvent(p.side, p.fork, 0);
    if (!e)
        e = cudaMemcpyAsync(p.ids, ids, count * top * sizeof(int), cudaMemcpyDeviceToHost, p.side);
    if (!e)
        e = cudaMemcpyAsync(p.x, x, count * 768 * sizeof(float), cudaMemcpyDeviceToHost, p.side);
    if (!e)
        e = cudaLaunchHostFunc(p.side, execute, plan);
    if (!e)
        e = cudaEventRecord(p.join, p.side);
    return int(e);
}
extern "C" int pr_cpu_join(Plan *plan, cudaStream_t s) {
    return int(cudaStreamWaitEvent(s, plan->pool->join, 0));
}
