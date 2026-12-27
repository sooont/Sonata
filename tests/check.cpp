#include "pocketroute.hpp"
#include <cstdio>
#include <fstream>

void require(bool value, const char* reason) {
    if (!value) throw std::runtime_error(reason);
}

void same(const pr::Step& a, const pr::Step& b, float& worst) {
    require(a.experts == b.experts, "route changed");
    require(a.first_weight == b.first_weight, "router weight changed");
    require(a.next() == b.next(), "prediction changed");
    for (int i = 0; i < pr::V; ++i) {
        const float delta = std::abs(a.logits[i] - b.logits[i]);
        require(delta < 1e-5f, "optimized logits changed");
        worst = std::max(worst, delta);
    }
}

int main(int argc, char** argv) try {
    const bool shift = argc == 4 && std::string(argv[3]) == "shift";
    require(argc == 3 || shift, "provide model and reference [shift]");
    const auto model = pr::Model::load(argv[1]);
    std::ifstream reference(argv[2]);
    pr::Session s(model);
    float max_delta = 0;
    for (int t = 0; t < pr::T; ++t) {
        int token, first, second;
        require(bool(reference >> token >> first >> second), "reference header");
        auto y = s.step(token);
        require(y.experts[0] == first && y.experts[1] == second, "route mismatch");
        for (float score : y.logits) {
            float expected;
            require(bool(reference >> expected), "reference value");
            float delta = std::abs(score-expected);
            require(delta < 0.0001f, "logit mismatch");
            max_delta = std::max(delta, max_delta);
        }
    }
    std::printf("8 routes matched; max absolute logit error %.8g\n", max_delta);
    bool rejected = false;
    try { s.step(0); } catch (const std::length_error&) { rejected = true; }
    require(rejected, "context overflow accepted");
    s.reset();
    rejected = false;
    try { s.step(-1); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && s.cached()==0, "invalid token or cache state");
    rejected = false;
    try { s.cache_token(pr::V); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && !s.cached(), "invalid cache token accepted");
    for (int t = 0; t < pr::T; ++t) s.cache_token(t);
    rejected = false;
    try { s.cache_token(0); } catch (const std::length_error&) { rejected = true; }
    require(rejected && s.cached()==pr::T, "cache overflow accepted");
    auto expanded = model;
    const auto old_size = model.expert_bytes();
    expanded.expand_experts();
    expanded.expand_experts();  // idempotent
    require(expanded.expert_bytes() == old_size * (model.up[0].is_packed() ? 4 : 1),
            "wrong expert storage size");
    pr::Session fast(model), large(expanded), both(expanded), skip(model);
    float worst = 0;
    int exact = 0, ablated = 0;
    for (int n = 0; n < 10000; ++n) {
        s.reset(); fast.reset(); large.reset(); both.reset(); skip.reset();
        for (int k : {1000, 100, 10, 1}) {
            const int digit = n/k%10;
            const auto ref = s.step(digit);
            same(ref, large.step(digit), worst);
            fast.cache_token(digit); both.cache_token(digit); skip.cache_token(digit);
        }
        int input = 10, other = 10;
        bool ok = true, other_ok = true;
        int offset = 0;
        for (int k : {1, 10, 100, 1000}) {
            const auto ref = s.step(input);
            same(ref, fast.step(input), worst);
            same(ref, large.step(input), worst);
            same(ref, both.step(input), worst);
            input = ref.next();
            other = skip.step_without_experts(other).next();
            if (shift) ++offset;
            ok = ok && input == (n/k + offset)%10;
            other_ok = other_ok && other == (n/k + offset)%10;
        }
        exact += ok;
        ablated += other_ok;
    }
    std::printf("Optimized paths max absolute logit error %.8g\n", worst);
    std::printf("Exact answers (entire input space): %d/10000\n", exact);
    std::printf("Without experts (entire input space): %d/10000\n", ablated);
    return exact == 10000 && ablated == (shift ? 100 : 10000) ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
