#pragma once
// Included in llama-moe-cache.cpp by install_live.py. A single host buffer
// belongs to a cache and the CUDA side stream serializes calls on that buffer.
#include "cpu_team.hpp"
#include "live_plan.hpp"
#include "worker.hpp"
#include <functional>
#include <memory>
#include <optional>
#include <sched.h>
#include <unistd.h>

namespace pr::moe {

class LiveGraph {
    static constexpr int max_batch = 8, max_lanes = 8;
    static constexpr int dim = 5120, hidden = 2304, k = 6, experts = 384;
    using Job = Worker<std::function<void()>>;
    using Team = CpuTeam<max_batch>;

    struct Pool {
        int lanes;
        std::array<int,max_lanes> rates{};
        LivePlan<k*max_batch,max_lanes> plan;
        ggml_tensor ids[max_lanes];
        std::optional<Team> teams[max_lanes];
        std::vector<std::unique_ptr<Job>> workers;

        // The application thread executes slice 0 and retains its original
        // affinity. Only the new, private workers bind themselves.
        static void bind(int id) {
            const int count = std::max(1024,id+1);
            const auto bytes = CPU_ALLOC_SIZE(count);
            auto *mask = CPU_ALLOC(count);
            if (!mask) throw std::bad_alloc();
            CPU_ZERO_S(bytes,mask);
            CPU_SET_S(id,bytes,mask);
            int status = sched_setaffinity(0,bytes,mask);
            CPU_FREE(mask);
            if (status) throw std::runtime_error("cannot bind graph worker");
        }

        Pool(int count, int threads, const char *cpu_list) : lanes(count) {
            if (!cpu_list || count < 1 || count > std::min(threads,max_lanes))
                throw std::runtime_error("check PR_GRAPH_CPUS and PR_GRAPH_LANES");
            std::istringstream in(cpu_list);
            std::vector<int> cores;
            for (int i = 0; i < threads; ++i) {
                int core;
                char comma;
                if ((i && (!(in >> comma) || comma != ',')) || !(in >> core) ||
                    core < 0 || core >= (1 << 24) ||
                    std::find(cores.begin(),cores.end(),core) != cores.end())
                    throw std::runtime_error("expected unique graph CPU IDs");
                cores.push_back(core);
                ++rates[i%lanes];
            }
            if (!(in >> std::ws).eof()) throw std::runtime_error("excess graph CPU IDs");
            for (int i = 1; i < threads; ++i) {
                auto job = [this,core=cores[i],owner=i%lanes,first=true]() mutable {
                    if (first) { bind(core); first = false; return; }
                    slice(owner);
                };
                workers.emplace_back(std::make_unique<Job>(std::move(job),1200));
            }
            fan_out(workers,[]{});
        }

        // Prefer the owner's queue. Steal unclaimed tiles, never write into
        // an unowned row. All gates have been claimed before a down wait.
        void slice(int owner) {
            for (int j = 0; j < lanes; ++j) {
                int p = (owner+j)%lanes;
                if (plan.load[p]) teams[p]->gates();
            }
            for (int j = 0; j < lanes; ++j) {
                int p = (owner+j)%lanes;
                if (plan.load[p]) teams[p]->down();
            }
        }

        void dispatch(CpuView view, int batch, float cap, int count) {
            if (!plan.assign(static_cast<int32_t *>(view.ids->data),k*batch,experts,rates.data(),lanes) ||
                plan.active != count)
                throw std::runtime_error("inconsistent GPU miss ticket");
            const ggml_tensor *original = view.ids;
            for (int j = 0; j < lanes; ++j) {
                if (!plan.load[j]) continue;
                ids[j] = *original;
                ids[j].data = plan.masks[j].data();
                view.ids = &ids[j];
                teams[j].emplace(view,batch,rates[j],cap);
                if (!teams[j]->prepare()) throw std::runtime_error("unsupported graph activation");
            }
            // CUDA host_add ignores every masked row. No clearing, reshaping,
            // intermediate GGUF copy, or change to the downstream sum order.
            fan_out(workers,[&]{ slice(0); });
        }
    };

    static bool shape(const ggml_tensor *t, int a, int b, int c) {
        return t && t->data && !t->extra && t->ne[0] == a && t->ne[1] == b &&
               t->ne[2] == c && t->ne[3] == 1 && ggml_is_contiguous(t);
    }
    static bool weight(const ggml_tensor *w, int a, int b) {
        return shape(w,a,b,experts) && (w->type == GGML_TYPE_IQ2_XXS ||
               w->type == GGML_TYPE_IQ2_XS || w->type == GGML_TYPE_IQ1_M);
    }
    static bool match(ggml_cgraph *graph, int batch, const int32_t *mask, float *output,
                      CpuView &view, float &cap) {
        if (ggml_graph_n_nodes(graph) != 4) return false;
        auto *gate = ggml_graph_node(graph,0), *up = ggml_graph_node(graph,1);
        auto *mid = ggml_graph_node(graph,2), *down = ggml_graph_node(graph,3);
        for (auto *t : {gate,up,mid,down}) {
            if (t->type != GGML_TYPE_F32 || !shape(t,t == down ? dim : hidden,k,batch) ||
                t->op != (t == mid ? GGML_OP_GLU : GGML_OP_MUL_MAT_ID) || t->view_src ||
                !(t->flags & GGML_TENSOR_FLAG_COMPUTE) || t->src[3] || t->src[4]) return false;
        }
        auto *x = gate->src[1], *ids = gate->src[2];
        if (!shape(x,dim,1,batch) || x->type != GGML_TYPE_F32 ||
            !shape(ids,k,batch,1) || ids->type != GGML_TYPE_I32 || ids->data != mask ||
            up->src[1] != x || up->src[2] != ids || down->src[2] != ids ||
            !weight(gate->src[0],dim,hidden) || !weight(up->src[0],dim,hidden) ||
            !weight(down->src[0],hidden,dim) || down->data != output ||
            mid->src[0] != gate || mid->src[1] != up || mid->src[2] || down->src[1] != mid ||
            ggml_get_glu_op(mid) != GGML_GLU_OP_SWIGLU_CLAMP || mid->op_params[1] != 0)
            return false;
        std::memcpy(&cap,&mid->op_params[3],sizeof(cap));
        view = {x,ids,down,{gate->src[0],up->src[0],down->src[0]}};
        return cap > 0.f && std::isfinite(cap);
    }

    int threads = 0;
    std::unique_ptr<Pool> pool;
    bool disabled = false;
    std::uint64_t calls = 0, skipped = 0, host = 0, device = 0, empty = 0, shared = 0, layers = 0;
    std::uint64_t seen[max_batch]{}, tally[max_batch]{};
    double spent = 0;

    void stats() const {
        std::fprintf(stderr,
            "PR_GRAPH pid=%d calls=%llu b1=%llu b2=%llu multi=%llu cpu_rows=%llu gpu_rows=%llu "
            "gpu_only=%llu fallback=%llu layer_mask=%llx mean_us=%.3f\n",
            int(getpid()),(unsigned long long)calls,(unsigned long long)tally[0],
            (unsigned long long)tally[1],(unsigned long long)shared,(unsigned long long)host,
            (unsigned long long)device,(unsigned long long)empty,(unsigned long long)skipped,
            (unsigned long long)layers,spent/double(calls ? calls : 1));
    }

    // Recompute at most once per layer and batch using the existing host
    // graph. The extra execution is excluded from the timed request set.
    static void compare(ggml_backend_t backend, ggml_cgraph *graph, int layer, int batch,
                        int count, const int32_t *mask, float *out) {
        const int rows = k*batch;
        std::vector<float> copy(rows*dim);
        for (int r = 0; r < rows; ++r)
            if (mask[r] >= 0) std::memcpy(copy.data()+r*dim,out+r*dim,dim*sizeof(float));
        if (ggml_backend_graph_compute(backend,graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("reference graph failed");
        double error = 0, energy = 0;
        int different = 0;
        for (int r = 0; r < rows; ++r) if (mask[r] >= 0) {
            for (int j = r*dim; j < (r+1)*dim; ++j) {
                const double a = out[j], d = copy[j]-a;
                energy += a*a;
                error += d*d;
                different += d != 0;
            }
        }
        const double rel = std::sqrt(error/std::max(energy,1.e-30));
        std::fprintf(stderr,"PR_CHECK pid=%d layer=%d batch=%d rows=%d diff=%d rel=%.9g\n",
                     int(getpid()),layer,batch,count,different,rel);
        if (!std::isfinite(energy) || !std::isfinite(rel) || rel > 2.e-6)
            throw std::runtime_error("reference mismatch");
        for (int r = 0; r < rows; ++r)
            if (mask[r] >= 0) std::memcpy(out+r*dim,copy.data()+r*dim,dim*sizeof(float));
    }

public:
    ~LiveGraph() { if (pool) stats(); }

    void all_resident(int64_t n_ids) {
        if (n_ids <= k*max_batch) { ++empty; device += n_ids; }
    }

    bool compute(ggml_backend_t backend, ggml_cgraph *graph, int layer, int64_t n_ids,
                 int count, int nth, const int32_t *mask, float *out) noexcept {
        static const char *mode = std::getenv("PR_GRAPH_LANES");
        if (!mode || !*mode || !std::strcmp(mode,"0") || disabled ||
            n_ids < 1 || n_ids > k*max_batch || n_ids%k) return false;
        const int batch = int(n_ids/k);
        try {
            CpuView view;
            float cap;
            if (!match(graph,batch,mask,out,view,cap)) {
                if (++skipped == 1)
                    std::fprintf(stderr,"PR_UNSUPPORTED layer=%d batch=%d nodes=%d\n",
                                 layer,batch,ggml_graph_n_nodes(graph));
                return false;
            }
            if (!pool || nth != threads) {
                pool.reset();
                const int lanes = std::stoi(mode);
                pool = std::make_unique<Pool>(lanes,nth,std::getenv("PR_GRAPH_CPUS"));
                threads = nth;
                std::fprintf(stderr,"PR_START pid=%d lanes=%d threads=%d\n",int(getpid()),lanes,nth);
            }
            const auto start = Clock::now();
            pool->dispatch(view,batch,cap,count);
            spent += micros(start,Clock::now());
            const auto bit = layer >= 0 && layer < 64 ? std::uint64_t(1)<<layer : 0;
            const char *verify = std::getenv("PR_GRAPH_CHECK");
            if (verify && !std::strcmp(verify,"1") && bit && !(seen[batch-1]&bit)) {
                compare(backend,graph,layer,batch,count,mask,out);
                seen[batch-1] |= bit;
            }
            host += count;
            device += n_ids-count;
            layers |= bit;
            shared += pool->plan.used > 1;
            ++tally[batch-1];
            if (++calls == 1 || calls%4096 == 0) stats();
            return true;
        } catch (const std::exception &e) {
            std::fprintf(stderr,"PR_DISABLED pid=%d reason=%s\n",int(getpid()),e.what());
        } catch (...) {
            std::fprintf(stderr,"PR_DISABLED pid=%d reason=unknown\n",int(getpid()));
        }
        disabled = true;
        pool.reset();
        return false;
    }
};
} // namespace pr::moe
