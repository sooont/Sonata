#pragma once
#include "fanout.hpp"

namespace pr::moe {

// Bind only misses. The CUDA slot map has already selected the other rows
// and the host-add node uses this same mask. Never repack the model bank.
template<int Rows, int Teams> struct LivePlan {
    std::array<std::array<int32_t,Rows>,Teams> masks;
    std::array<int,Teams> load;
    int active, unique, used;

    bool assign(const int32_t *ids, int rows, int n_expert, const int *rates, int teams) {
        if (!ids || !rates || teams < 1 || teams > Teams || rows < 1 || rows > Rows) return false;
        active = unique = used = 0;
        for (int i = 0; i < teams; ++i) {
            if (rates[i] < 1) return false;
            std::fill_n(masks[i].begin(),rows,-1);
            load[i] = 0;
        }
        // A decode layer has few IDs. Stable longest-group-first ordering
        // fits in fixed storage and preserves the replay scheduler's ties.
        struct Group { int32_t id; int count; };
        std::array<Group,Rows> groups;
        for (int i = 0; i < rows; ++i) {
            auto id = ids[i];
            if (id == -1) continue;
            if (id < 0 || id >= n_expert) return false;
            ++active;
            int j = 0;
            while (j < unique && groups[j].id != id) ++j;
            if (j == unique) groups[unique++] = {id,0};
            ++groups[j].count;
        }
        for (int i = 1; i < unique; ++i) {
            Group g = groups[i];
            int j = i;
            while (j && groups[j-1].count < g.count) { groups[j] = groups[j-1]; --j; }
            groups[j] = g;
        }
        for (int j = 0; j < unique; ++j) {
            auto g = groups[j];
            auto who = ExpertSplit::owner(teams,rates,g.count,[&](std::size_t i){ return load[i]; });
            used += load[who] == 0;
            load[who] += g.count;
            for (int r = 0; r < rows; ++r) if (ids[r] == g.id) masks[who][r] = g.id;
        }
        return true;
    }
};
} // namespace pr::moe
