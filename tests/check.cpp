#include "pocketroute.hpp"
#include <cstdio>
#include <fstream>

void require(bool value, const char* reason) {
    if (!value) throw std::runtime_error(reason);
}

int main(int argc, char** argv) try {
    require(argc == 3, "provide model and reference");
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
    int exact = 0;
    for (int n = 0; n < 10000; ++n) {
        s.reset();
        for (int k : {1000, 100, 10, 1}) s.step(n/k%10);
        int input = 10;
        bool ok = true;
        for (int k : {1, 10, 100, 1000}) {
            input = s.step(input).next();
            ok = ok && input == n/k%10;
        }
        exact += ok;
    }
    std::printf("Exact reversals (entire input space): %d/10000\n", exact);
    return exact == 10000 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
