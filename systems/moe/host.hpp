#pragma once
#include "cpu_team.hpp"
#include "graph.hpp"
#include <omp.h>

namespace pr::moe {
enum class HostPlan { graph, fence, flow };
inline const char *name(HostPlan kind) {
    return kind == HostPlan::graph ? "graph" : kind == HostPlan::fence ? "fence" : "flow";
}

class HostExecutor {
    Graph &graph;
    const int threads;
    CpuTeam<8> team;
    HostPlan plan = HostPlan::graph;
public:
    HostExecutor(Graph &host, const Sample &s, int nth)
        : graph(host), threads(nth),
          team({host.x,host.ids,host.out,{host.mat[0],host.mat[1],host.mat[2]}},s.batch,nth,s.clamp) {
        check(s.dim == 5120 && s.k == 6 && s.batch >= 1 && s.batch <= 8 && threads >= 1,
              "unsupported CPU shape");
        for (auto *w : host.mat)
            check(ggml_get_type_traits_cpu(w->type)->vec_dot_type == GGML_TYPE_Q8_K,
                  "expected a Q8_K dot product");
    }
    void select(HostPlan kind) { plan = kind; }
    void run() {
        if (plan == HostPlan::graph) return graph.run();
        check(team.prepare(), "unsupported fused input");
        const bool fence = plan == HostPlan::fence;
        // Claim all gate tasks before waiting for a ready expert. Any
        // remaining dependencies are already executing on this team.
        #pragma omp parallel num_threads(threads)
        {
            team.gates();
            if (fence) {
                #pragma omp barrier
            }
            team.down();
        }
    }
};
} // namespace pr::moe
