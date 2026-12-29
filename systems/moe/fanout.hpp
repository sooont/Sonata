#pragma once
#include "sample.hpp"
#include <exception>
#include <numeric>
#include <map>

namespace pr::moe {

// Submit every owner before joining any of them. Even on failure, drain
// every submitted job before the caller can reuse mapped inputs or outputs.
template<class Collection, class Local>
inline void fan_out(Collection &lanes, Local local, bool parallel = true) {
    std::size_t sent = 0, joined = 0;
    std::exception_ptr error;
    try {
        for (auto &lane : lanes) {
            lane->send();
            ++sent;
            if (!parallel) lanes[joined++]->join();
        }
        local();
    } catch (...) { error = std::current_exception(); }
    while (joined < sent) {
        try { lanes[joined++]->join(); }
        catch (...) { if (!error) error = std::current_exception(); }
    }
    if (error) std::rethrow_exception(error);
}

// A repeated expert uses one owner, one copy of its weights and one local ID.
// Shares are user-supplied relative service rates, not measured bandwidth.
struct ExpertSplit {
    struct Part {
        std::vector<int32_t> experts;
        std::vector<int> rows;
        std::vector<int32_t> mask;
    };
    std::vector<Part> parts;

    // Same placement rule for a static capture and a changing live mask.
    template<class Load>
    static std::size_t owner(std::size_t count, const int *shares, int rows, Load load) {
        auto after = [&](std::size_t p) -> std::uint64_t { return load(p) + rows; };
        std::size_t best = 0;
        for (std::size_t p = 1; p < count; ++p) {
            if (after(p) * shares[best] < after(best) * shares[p]) best = p;
        }
        return best;
    }

    ExpertSplit(const std::vector<int32_t> &ids, const std::vector<int> &shares)
        : parts(shares.size()) {
        check(!ids.empty() && !shares.empty(), "empty work or placement");
        for (int share : shares) check(share > 0, "nonpositive service rate");
        std::map<int32_t,std::vector<int>> rows;
        std::vector<int32_t> order;
        for (std::size_t row = 0; row < ids.size(); ++row) {
            auto id = ids[row];
            check(id >= 0, "negative routed expert");
            if (rows[id].empty()) order.push_back(id);
            rows[id].push_back(int(row));
        }
        std::stable_sort(order.begin(),order.end(),[&](int32_t a, int32_t b) {
            return rows.at(a).size() > rows.at(b).size();
        });
        for (auto id : order) {
            // Minimize projected completion time (owned rows + new rows) / rate.
            // Compare cross-products so the tie break is independent of FP mode.
            auto best = owner(parts.size(),shares.data(),int(rows.at(id).size()),
                              [&](std::size_t i){ return parts[i].rows.size(); });
            auto &target = parts[best];
            target.rows.insert(target.rows.end(),rows.at(id).begin(),rows.at(id).end());
            target.experts.push_back(id);
        }
        for (auto &part : parts) {
            if (part.rows.empty()) continue;
            std::sort(part.rows.begin(),part.rows.end());
            part.mask.assign(ids.size(),-1);
            for (std::size_t i = 0; i < part.experts.size(); ++i)
                for (auto r : rows.at(part.experts[i])) part.mask[r] = int32_t(i);
        }
    }

    std::vector<int32_t> ids_for(std::size_t i, bool packed) const {
        const auto &part = parts.at(i);
        auto ids = part.mask;
        if (!packed)
            for (auto r : part.rows) ids[r] = part.experts.at(ids[r]);
        return ids;
    }
};

// Restore token order independently of which owner finished first.
inline void reduce_rows(const Sample &s, const std::vector<float> &rows, std::vector<float> &out) {
    check(rows.size() == s.branches.size() && out.size() == s.x.size(), "reduction shape");
    std::fill(out.begin(),out.end(),0.f);
    for (int r = 0; r < s.rows(); ++r) {
        auto *dst = out.data() + (r / s.k) * s.dim;
        const auto *src = rows.data() + r * s.dim;
        for (int j = 0; j < s.dim; ++j)
            dst[j] = std::fma(s.scores[r],src[j],dst[j]);
    }
}

} // namespace pr::moe
