// Single-request, single-thread microbenchmark. See docs/benchmark.md.
#include "pocketroute.hpp"
#include <charconv>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <string_view>

namespace {
using Clock = std::chrono::steady_clock;
using Digits = std::array<int, 4>;
struct Case { Digits input, expected; };
struct Fixture {
    std::vector<Case> cases;
    std::vector<pr::ExpertInput> pairs;
};
struct Variant {
    const pr::Model& model;
    const char* storage;
    bool kv_only;
};
struct Sample {
    double request, prefill, decode, experts;
};

double ns(Clock::duration elapsed) {
    return std::chrono::duration<double, std::nano>(elapsed).count();
}

// Permute the 10,000 possible inputs without replacement. The reference is
// always the same loaded model executing all eight positions.
Fixture make_fixture(const pr::Model& m, int count) {
    Fixture f;
    pr::Session s(m);
    for (int i = 0; i < count; ++i) {
        const int n = (3702 + i * 7919) % 10000;
        Case trial{{n/1000, n/100%10, n/10%10, n%10}, {}};
        s.reset();
        for (int id : trial.input) s.step(id);
        int id = 10;
        for (auto& digit : trial.expected) {
            pr::ExpertInput input;
            id = s.step(id, &input).next();
            f.pairs.push_back(input);
            digit = id;
        }
        f.cases.push_back(trial);
    }
    return f;
}

// Make the full path's otherwise discarded prompt logits observable.
volatile float discarded;
int prefill(pr::Session& s, const Digits& input, bool kv_only) {
    s.reset();
    if (kv_only) {
        for (int id : input) s.cache_token(id);
    } else {
        for (int id : input) discarded = s.step(id).logits[0];
    }
    return s.step(10).next();  // '=' predicts the first answer digit
}

void decode(pr::Session& s, Digits& output) {
    for (int j = 1; j < 4; ++j) output[j] = s.step(output[j-1]).next();
}

void check(const Fixture& f, const std::vector<Digits>& actual) {
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (actual[i] != f.cases[i].expected)
            throw std::runtime_error("prediction differs from full path at sample " + std::to_string(i));
}

pr::Hidden replay(const pr::Model& m, const Fixture& f) {
    pr::Hidden sum{};
    for (const auto& input : f.pairs) m.add_experts(sum, input);
    return sum;
}

Sample measure(const Variant& v, const Fixture& f, const pr::Hidden& reference) {
    const auto count = f.cases.size();
    std::vector<Digits> output(count);
    pr::Session s(v.model);
    // One uninterrupted pass. No clocks or accuracy checks inside a request.
    const auto start = Clock::now();
    for (std::size_t i = 0; i < count; ++i) {
        output[i][0] = prefill(s, f.cases[i].input, v.kv_only);
        decode(s, output[i]);
    }
    const double request = ns(Clock::now() - start) / count;
    check(f, output);

    // Independent pass with phase timers. Don't add these to the first pass.
    Clock::duration prompt{}, feedback{};
    for (std::size_t i = 0; i < count; ++i) {
        const auto a = Clock::now();
        output[i][0] = prefill(s, f.cases[i].input, v.kv_only);
        const auto b = Clock::now();
        decode(s, output[i]);
        const auto c = Clock::now();
        prompt += b-a;
        feedback += c-b;
    }
    check(f, output);

    // Replay real activations, selected experts and routing weights, without
    // charging attention, routing or a clock read to each tiny computation.
    const auto a = Clock::now();
    const auto sum = replay(v.model, f);
    const auto b = Clock::now();
    for (int j = 0; j < pr::D; ++j)
        if (!std::isfinite(sum[j]) || std::abs(sum[j]-reference[j]) > 1e-4f*(1+std::abs(reference[j])))
            throw std::runtime_error("expert replay mismatch");
    return {request, ns(prompt)/count, ns(feedback)/(3*count), ns(b-a)/f.pairs.size()};
}

int positive(std::string_view text, int limit) {
    int value = 0;
    const char* end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 1 || value > limit)
        throw std::invalid_argument("expected an integer from 1 to " + std::to_string(limit));
    return value;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return (values[(n-1)/2] + values[n/2])/2;
}

using Samples = std::vector<Sample>;
void summary(const Variant& variant, const Samples& results) {
    auto mid = [&](double Sample::*field) {
        std::vector<double> values;
        for (const auto& r : results) values.push_back(r.*field);
        return median(values);
    };
    std::printf("%-10s %-6s %10zu %12.1f %12.1f %12.1f %12.1f\n",
        variant.storage, variant.kv_only ? "kv" : "full", variant.model.expert_bytes(),
        mid(&Sample::request), mid(&Sample::prefill), mid(&Sample::decode), mid(&Sample::experts));
}

void compare(const char* label, const Samples& before, const Samples& after) {
    std::vector<double> ratios;
    int wins = 0;
    for (std::size_t i = 0; i < before.size(); ++i) {
        ratios.push_back(before[i].request / after[i].request);
        wins += ratios.back() > 1;
    }
    std::printf("%s: %.3fx (%d/%zu faster)\n", label, median(ratios), wins, before.size());
}
} // namespace

int benchmark(int argc, char** argv) {
    if (argc < 3) throw std::invalid_argument("--bench needs a model path");
    int rounds = 12, requests = 512;
    bool csv = false;
    for (int i = 3; i < argc; ++i) {
        std::string_view option(argv[i]);
        if (option == "--csv") csv = true;
        else if (option == "--rounds" && i+1 < argc) rounds = positive(argv[++i], 1000);
        else if (option == "--requests" && i+1 < argc) requests = positive(argv[++i], 10000);
        else throw std::invalid_argument("expected --rounds N, --requests N or --csv");
    }
    const auto base = pr::Model::load(argv[2]);
    const bool w4 = base.up[0].is_packed();
    auto expanded = base;
    expanded.expand_experts();
    const Fixture fixture = make_fixture(base, requests);
    const auto reference = replay(base, fixture);
    const char* storage = w4 ? "packed" : "fp32";
    std::vector<Variant> variants{{base, storage, false}, {base, storage, true}};
    if (w4) {
        variants.push_back({expanded, "expanded", false});
        variants.push_back({expanded, "expanded", true});
    }
    const int n = int(variants.size());
    std::vector<Samples> results(n);
    for (const auto& v : variants) measure(v, fixture, reference);  // warm-up
    if (csv) std::puts("round,order,storage,prefix,requests,expert_bytes,request_ns,prefill_ns,decode_ns,expert_pair_ns");
    // Rotate the order so every arm appears once in each slot per cycle.
    const int order[4] = {0, 1, 3, 2};
    for (int r = 0; r < rounds; ++r) {
        for (int slot = 0; slot < n; ++slot) {
            const int index = (order[slot] + r) % n;
            const auto& v = variants[index];
            const Sample s = measure(v, fixture, reference);
            results[index].push_back(s);
            if (csv) std::printf("%d,%d,%s,%s,%d,%zu,%.6f,%.6f,%.6f,%.6f\n", r+1, slot+1,
                v.storage, v.kv_only ? "kv" : "full", requests, v.model.expert_bytes(),
                s.request, s.prefill, s.decode, s.experts);
        }
    }
    if (!csv) {
        std::printf("Batch 1 | %d inputs x %d rounds | 1 warm-up per arm | median ns | predictions matched\n",
                    requests, rounds);
        std::puts("storage    prefix expert_B     request      prefill  decode/step  expert/pair");
        for (int i = 0; i < n; ++i) summary(variants[i], results[i]);
        compare("KV-only prefix vs full (as loaded)", results[0], results[1]);
        if (w4) {
            compare("Expand vs packed (full prefix)", results[0], results[2]);
            compare("Expand vs packed (KV-only prefix)", results[1], results[3]);
            compare("Both changes vs full packed", results[0], results[3]);
        }
    }
    return 0;
}
