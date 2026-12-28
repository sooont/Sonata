#pragma once
#include "pocketroute.hpp"
#include <deque>
#include <optional>
#include <utility>

namespace pr {
constexpr int max_slots = 4;
constexpr unsigned all_experts = (1u << E) - 1;
using RequestId = std::uint64_t;
using Branches = std::array<std::array<Hidden, 2>, max_slots>;

struct Job {
    int lane, branch;
};

struct Group {
    std::array<Job, max_slots> jobs{};
    int count = 0;
};

// Compact lanes are not slot IDs. A session still ingesting its prompt
// has a slot, but contributes no expert work in this tick.
struct Dispatch {
    int count = 0;
    std::array<Routed, max_slots> rows{};
    std::array<Group, E> groups{};

    void append(const Routed& r) {
        if (count == max_slots) throw std::length_error("batch full");
        const auto ids = r.input.experts;
        if (ids[0] == ids[1] || std::min(ids[0], ids[1]) < 0 || std::max(ids[0], ids[1]) >= E)
            throw std::invalid_argument("expected two distinct experts");
        rows[count] = r;
        for (int branch = 0; branch < 2; ++branch) {
            auto& g = groups[ids[branch]];
            g.jobs[g.count++] = Job{count, branch};
        }
        ++count;
    }
};

// Gather, run one projection pair per nonempty group, then scatter. An
// alternate backend may own any fixed subset of these four experts.
inline void cpu_experts(const Model& m, const Dispatch& d, Branches& out,
                        unsigned mask = all_experts) {
    for (int e = 0; e < E; ++e) {
        const auto& g = d.groups[e];
        if (!g.count || !(mask & (1u << e))) continue;
        std::array<Hidden, max_slots> a{};
        for (int i = 0; i < g.count; ++i)
            a[i] = d.rows[g.jobs[i].lane].input.activation;
        auto z = m.up[e].grouped(a, g.count);
        for (int i = 0; i < g.count; ++i)
            for (auto& value : z[i]) value = std::max(0.0f, value);
        const auto y = m.down[e].grouped(z, g.count);
        for (int i = 0; i < g.count; ++i) {
            const Job j = g.jobs[i];
            out[j.lane][j.branch] = y[i];
        }
    }
}

struct CpuBackend {
    void operator()(const Model& m, const Dispatch& d, Branches& out) const {
        cpu_experts(m, d, out);
    }
};

struct Emission {
    RequestId id;
    int slot;
    int cached;
    Step step;
    bool done;
};

struct Tick {
    int active = 0;
    int prefix_tokens = 0;
    int count = 0;
    std::array<int, E> fan_in{};
    std::array<Emission, max_slots> events{};
};

class Engine {
    struct Request {
        RequestId id;
        std::vector<int> tokens;
        int remaining;
    };
    struct Live {
        Request req;
        Session session;
        int previous = -1;
        Live(const Model& m, Request&& r) : req(std::move(r)), session(m) {}
    };

    const Model& model;
    int limit, chunk;
    RequestId next_id = 1;
    std::deque<Request> waiting;
    std::array<std::optional<Live>, max_slots> slots{};

public:
    // The caller owns the model and must keep it unchanged while in use.
    explicit Engine(const Model& m, int capacity = max_slots, int prefill_chunk = T)
        : model(m), limit(capacity), chunk(prefill_chunk) {
        if (limit < 1 || limit > max_slots || chunk < 1 || chunk > T)
            throw std::invalid_argument("slots must be 1..4, chunk 1..8");
    }
    Engine(Model&&, int = max_slots, int = T) = delete;

    RequestId submit(const std::vector<int>& tokens, int max_new) {
        if (tokens.empty() || tokens.size() > T || max_new < 1 ||
            max_new > T - int(tokens.size()) + 1)
            throw std::length_error("request does not fit context");
        for (int id : tokens)
            if (id < 0 || id >= V) throw std::invalid_argument("token outside vocabulary");
        if (next_id == 0) throw std::overflow_error("request ID exhausted");
        waiting.push_back({next_id, tokens, max_new});
        return next_id++;
    }

    // Call between ticks. A cancelled request never generates another token.
    bool cancel(RequestId id) {
        for (auto& s : slots) {
            if (s && s->req.id == id) {
                s.reset();
                return true;
            }
        }
        for (auto it = waiting.begin(); it != waiting.end(); ++it)
            if (it->id == id) {
                waiting.erase(it);
                return true;
            }
        return false;
    }

    std::size_t queued() const { return waiting.size(); }
    int active() const {
        int n = 0;
        for (const auto& s : slots) n += s.has_value();
        return n;
    }
    bool empty() const { return waiting.empty() && active() == 0; }

    Tick tick() { return tick(CpuBackend{}); }

    // Single-owner scheduler. The backend returns all branches synchronously.
    // Commit only after the whole batch succeeds, including host/device merges.
    template<class Backend>
    Tick tick(Backend&& run) {
        Tick t;
        Dispatch d;
        std::array<int, max_slots> slot_for{}, before{};
        for (int i = 0; i < limit; ++i) {
            auto& slot = slots[i];
            if (!slot && !waiting.empty()) {
                slot.emplace(model, std::move(waiting.front()));
                waiting.pop_front();
            }
            if (slot) {
                ++t.active;
                before[i] = slot->session.cached();
            }
        }
        try {
            for (int i = 0; i < limit; ++i) {
                if (!slots[i]) continue;
                auto& s = *slots[i];
                const auto& ids = s.req.tokens;
                const int last = int(ids.size()) - 1;
                auto& kv = s.session;
                for (int j = 0; j < chunk && kv.cached() < last; ++j) {
                    kv.cache_token(ids[kv.cached()]);
                    ++t.prefix_tokens;
                }
                if (kv.cached() < last) continue;
                const int id = kv.cached() == last ? ids.back() : s.previous;
                slot_for[d.count] = i;
                d.append(kv.route(id));
            }
            if (d.count == 0) return t;
            Branches out{};
            run(model, static_cast<const Dispatch&>(d), out);
            for (int e = 0; e < E; ++e) t.fan_in[e] = d.groups[e].count;
            for (int i = 0; i < d.count; ++i) {
                const int index = slot_for[i];
                const auto& s = *slots[index];
                auto x = d.rows[i].residual;
                const auto& input = d.rows[i].input;
                // Always accumulate in rank order, even if branch 1 finished first.
                for (int k = 0; k < 2; ++k) {
                    const float w = k == 0 ? input.first_weight : 1-input.first_weight;
                    for (int j = 0; j < D; ++j) x[j] += w * out[i][k][j];
                }
                Step step{model.head(rms(x)), input.experts, input.first_weight};
                for (float v : step.logits)
                    if (!std::isfinite(v)) throw std::runtime_error("non-finite batch result");
                t.events[t.count++] = {s.req.id, index, s.session.cached(), step, s.req.remaining == 1};
            }
        } catch (...) {
            // Attention only appended to KV. The previous prefix is intact.
            for (int i = 0; i < limit; ++i)
                if (slots[i]) slots[i]->session.used = before[i];
            throw;
        }
        for (int i = 0; i < t.count; ++i) {
            const auto& event = t.events[i];
            auto& slot = slots[event.slot];
            slot->previous = event.step.next();
            if (--slot->req.remaining == 0) slot.reset();
        }
        return t;
    }
};
} // namespace pr
