#pragma once
#include "sample.hpp"
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml-cuda.h>
#include <gguf.h>
#include <array>
#include <iostream>
#include <memory>

namespace pr::moe {
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

struct Matrix {
    std::string file;
    std::size_t offset = 0, stride = 0;
    ggml_type type = GGML_TYPE_COUNT;
    int64_t cols = 0, rows = 0;

    void copy(const Sample &s, ggml_tensor *target, bool gpu) const {
        check(target->nb[2] == stride, "GGUF expert stride mismatch");
        std::vector<char> bytes(stride);
        std::ifstream in(file, std::ios::binary);
        for (std::size_t i = 0; i < s.unique.size(); ++i) {
            const std::size_t id = s.unique[i];
            in.seekg(offset + stride * id);
            in.read(bytes.data(), stride);
            check(bool(in), "cannot read expert slice");
            ggml_backend_tensor_set(target, bytes.data(), (gpu ? i : id) * stride, stride);
        }
    }
};

struct Weights {
    std::array<Matrix,3> mats;
    Weights(const Sample &s, const std::vector<std::string> &shards) {
        const std::string names[] = {"gate", "up", "down"};
        for (auto &file : shards) {
            ggml_context *ctx = nullptr;
            using Metadata = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
            Metadata meta(gguf_init_from_file(file.c_str(), {true,&ctx}), gguf_free);
            Context arena(ctx,ggml_free);
            check(meta && arena, "cannot parse a GGUF shard");
            for (int i = 0; i < 3; ++i) {
                const auto key = "blk." + std::to_string(s.layer) + ".ffn_" + names[i] + "_exps.weight";
                const auto idx = gguf_find_tensor(meta.get(),key.c_str());
                if (idx < 0) continue;
                const auto *t = ggml_get_tensor(ctx,key.c_str());
                auto &m = mats[i];
                check(t && m.file.empty() && ggml_is_contiguous(t) && t->ne[3] == 1 &&
                      t->ne[2] == 384 && t->ne[0] == (i == 2 ? 2304 : s.dim) &&
                      t->ne[1] == (i == 2 ? s.dim : 2304), "unexpected expert layout or duplicate");
                check(t->type == GGML_TYPE_IQ2_XXS || t->type == GGML_TYPE_IQ2_XS ||
                      t->type == GGML_TYPE_IQ1_M, "unexpected quantization");
                const auto base = gguf_get_data_offset(meta.get());
                const auto rel = gguf_get_tensor_offset(meta.get(), idx);
                check(rel <= SIZE_MAX - base && ggml_nbytes(t) <= SIZE_MAX - (base + rel),
                      "invalid tensor offset");
                m = {file,base + rel,t->nb[2],t->type,t->ne[0],t->ne[1]};
            }
        }
        for (auto &m : mats) check(!m.file.empty(), "required expert matrix not found");
    }
    std::size_t bytes() const {
        return mats[0].stride + mats[1].stride + mats[2].stride;
    }
};

// One graph per device. CPU keeps the original ID space so that the
// 384-expert kernel is eligible. CUDA holds a packed working set. Both
// graphs read only the active GGUF slices. Placement changes IDs, not weights.
class Graph {
    Context ctx;
    Backend backend;
    Buffer buffer;
    ggml_cgraph *graph;
public:
    ggml_tensor *x, *ids, *out;
    ggml_tensor *mat[3]{};
    Graph(const Sample &s, const Weights &w, int device, int threads)
        : ctx(ggml_init({4u<<20,nullptr,true}), ggml_free),
          backend(device < 0 ? ggml_backend_cpu_init() : ggml_backend_cuda_init(device),
                  ggml_backend_free),
          buffer(nullptr, ggml_backend_buffer_free) {
        check(ctx && backend, "backend creation");
        const bool gpu = device >= 0;
        if (!gpu) ggml_backend_cpu_set_n_threads(backend.get(),threads);
        for (int i = 0; i < 3; ++i) {
            auto &m = w.mats[i];
            mat[i] = ggml_new_tensor_3d(ctx.get(),m.type,m.cols,m.rows,gpu ? s.unique.size() : 384);
        }
        x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, s.dim, 1, s.batch);
        ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, s.k, s.batch);
        ggml_set_input(x);
        ggml_set_input(ids);
        auto *g = ggml_mul_mat_id(ctx.get(),mat[0],x,ids);
        auto *u = ggml_mul_mat_id(ctx.get(),mat[1],x,ids);
        auto *a = s.clamp > 0 ? ggml_swiglu_clamp(ctx.get(),g,u,s.clamp)
                              : ggml_swiglu_split(ctx.get(),g,u);
        out = ggml_mul_mat_id(ctx.get(),mat[2],a,ids);
        ggml_set_output(out);
        graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph,out);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(),backend.get()));
        check(bool(buffer), "insufficient memory for graph");
        for (int i = 0; i < 3; ++i) w.mats[i].copy(s,mat[i],gpu);
        ggml_backend_tensor_set(x,s.x.data(),0,ggml_nbytes(x));
    }
    void set_ids(const std::vector<int32_t> &v) {
        check(v.size() * sizeof(int32_t) == ggml_nbytes(ids), "route dimension");
        ggml_backend_tensor_set(ids,v.data(),0,ggml_nbytes(ids));
    }
    ggml_cgraph *handle() const { return graph; }
    ggml_backend_t executor() const { return backend.get(); }
    void run() {
        check(ggml_backend_graph_compute(backend.get(),graph) == GGML_STATUS_SUCCESS, "graph compute");
    }
    void submit() {
        check(ggml_backend_graph_compute_async(backend.get(),graph) == GGML_STATUS_SUCCESS, "graph submit");
    }
    void wait() { ggml_backend_synchronize(backend.get()); }
};
} // namespace pr::moe
