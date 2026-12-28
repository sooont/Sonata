#pragma once
// Dependency-driven CPU executor for the routed subgraph. Uses the same
// quantized dot products as the pinned backend (kernels/llama-ds41.patch).
#include <ggml.h>
#include <ggml-cpu.h>
#include <cstring>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>

extern "C" void ds4_iq_rows(int type, int gather, int n, int rows, const char *w, size_t stride,
                            const void *a, const void *b, float *out, float *other);

namespace pr::moe {

// The backend and benchmark both use this non-owning view. The scratch
// object belongs to one graph invocation and never holds model weights.
struct CpuView {
    ggml_tensor *x, *ids, *out, *mat[3];
};

// A 256-element intermediate block has one Q8_K scale. The last producer of
// the block quantizes it. The final block publishes a complete expert input
// to the output projection. Neither token may read another token's scratch.
template<int max_batch> class CpuTeam {
    static_assert(max_batch >= 1 && max_batch <= 8, "decode batches only");
    static constexpr int dim = 5120, hidden = 2304, k = 6;
    static constexpr int max_rows = k*max_batch, blocks = hidden/256;
    struct alignas(64) Counter { std::atomic<int> value{0}; };
    struct alignas(64) Slot {
        int row, extra, id;
        std::atomic<int> done{0};
        std::atomic<int> parts[blocks]{};
    };
    struct alignas(64) Mid {
        float y[hidden];
        alignas(64) unsigned char q[blocks*320];
    };
    struct alignas(64) Input { unsigned char q[(dim/256)*320]; };
    CpuView graph;
    const int batch, threads;
    const float limit;
    const std::size_t q_bytes = ggml_type_size(GGML_TYPE_Q8_K);
    const ggml_from_float_t quant = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    Input input[max_batch];
    Slot slots[max_rows];
    Mid mid[max_rows];
    Counter published[max_rows], gate_next, down_next, ready_next;
    int groups = 0;
    int empty = 0;
    int inactive[max_rows];

    static void project(const ggml_tensor *w, int id, int lo, int count, const void *a,
                        const void *b, float *u, float *v) {
        const auto *base = static_cast<const char *>(w->data)+id*w->nb[2]+lo*w->nb[1];
        ds4_iq_rows(w->type,0,int(w->ne[0]),count,base,w->nb[1],a,b,u,v);
    }
    inline void activate(float *out, const float *gate, const float *up, int n) const {
        for (int j = 0; j < n; ++j) {
            const float a = limit < gate[j] ? limit : gate[j];
            const float b = up[j] < -limit ? -limit : limit < up[j] ? limit : up[j];
            out[j] = a/(1.f+std::exp(-a))*b;
        }
    }
    inline void gate_tile(int i, int size) {
        const int idx = i/(hidden/size);
        const int lo = (i%(hidden/size))*size;
        auto &s = slots[idx];
        const auto *a = input[s.row/k].q;
        const auto *b = s.extra < 0 ? nullptr : input[s.extra/k].q;
        alignas(64) float g[128], g2[128], u[128], u2[128];
        project(graph.mat[0],s.id,lo,size,a,b,g,g2);
        project(graph.mat[1],s.id,lo,size,a,b,u,u2);
        activate(mid[s.row].y+lo,g,u,size);
        if (b) activate(mid[s.extra].y+lo,g2,u2,size);
        const int block = lo/256;
        if (s.parts[block].fetch_add(1,std::memory_order_acq_rel)+1 != 256/size) return;
        // RMW acquire observes all completed slices in this block.
        auto finish = [&](int row) {
            auto &v = mid[row];
            quant(v.y+block*256,v.q+block*q_bytes,256);
        };
        finish(s.row);
        if (b) finish(s.extra);
        if (s.done.fetch_add(1,std::memory_order_acq_rel)+1 == blocks) {
            const int rank = ready_next.value.fetch_add(1,std::memory_order_relaxed);
            published[rank].value.store(idx+1,std::memory_order_release);
        }
    }
    inline void down_tile(int i, int size) {
        const int rank = i/(dim/size);
        const int lo = (i%(dim/size))*size;
        int idx;
        while (!(idx = published[rank].value.load(std::memory_order_acquire))) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        const auto &s = slots[idx-1];
        auto *dst = static_cast<float *>(graph.out->data);
        const auto *a = mid[s.row].q;
        const auto *b = s.extra < 0 ? nullptr : mid[s.extra].q;
        float *u = dst+s.row*dim+lo;
        float *v = s.extra < 0 ? nullptr : dst+s.extra*dim+lo;
        project(graph.mat[2],s.id,lo,size,a,b,u,v);
    }
public:
    CpuTeam(CpuView view, int n, int nth, float clamp)
        : graph(view), batch(n), threads(nth), limit(clamp) {}

    bool prepare() {
        if (batch < 1 || batch > max_batch || threads < 1 || !(limit > 0) ||
            !std::isfinite(limit) || q_bytes > 320 || !quant) return false;
        const auto *ids = static_cast<const unsigned char *>(graph.ids->data);
        const auto *x = static_cast<const float *>(graph.x->data);
        std::array<int,384> first{};
        groups = empty = 0;
        for (int t = 0; t < batch; ++t) {
            bool active = false;
            for (int j = 0; j < k; ++j) {
                const int row = t*k+j;
                int32_t id;
                std::memcpy(&id,ids+t*graph.ids->nb[1]+j*graph.ids->nb[0],sizeof(id));
                if (id == -1) { inactive[empty++] = row; continue; }
                if (id < 0 || id >= 384) return false;
                active = true;
                if (first[id]) {
                    slots[first[id]-1].extra = row;
                    first[id] = 0;
                    continue;
                }
                auto &s = slots[groups];
                s.id = id; s.row = row; s.extra = -1;
                s.done.store(0,std::memory_order_relaxed);
                for (auto &n : s.parts) n.store(0,std::memory_order_relaxed);
                published[groups].value.store(0,std::memory_order_relaxed);
                first[id] = ++groups;
            }
            if (active) quant(x+dim*t,input[t].q,dim);
        }
        gate_next.value.store(0,std::memory_order_relaxed);
        down_next.value.store(0,std::memory_order_relaxed);
        ready_next.value.store(0,std::memory_order_relaxed);
        return true;
    }

    void gates() {
        const int tile = groups*18 >= 2*threads ? 128 : groups*36 >= 2*threads ? 64 : 32;
        const int ng = groups*(hidden/tile);
        for (;;) {
            const int i = gate_next.value.fetch_add(1,std::memory_order_relaxed);
            if (i >= ng) break;
            gate_tile(i,tile);
        }
    }
    void down() {
        const int chunk = groups*40 >= 2*threads ? 128 : 64;
        const int nd = groups*(dim/chunk);
        for (;;) {
            const int i = down_next.value.fetch_add(1,std::memory_order_relaxed);
            if (i >= nd) break;
            down_tile(i,chunk);
        }
    }
    // ggml's MUL_MAT_ID contract requires zeros for all missing IDs.
    // The standalone gather kernel never reads those rows, so it can
    // omit these stores when its output is consumed only by that kernel.
    void clear_inactive(int ith) {
        auto *out = static_cast<float *>(graph.out->data);
        for (int j = ith; j < empty; j += threads)
            std::memset(out+inactive[j]*dim,0,dim*sizeof(float));
    }
};
} // namespace pr::moe
