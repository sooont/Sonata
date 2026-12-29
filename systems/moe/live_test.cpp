// Exercise the same callback as the server on real IQ weight rows. Poison
// unowned outputs, alternate masks and reuse one pool across layers.
#include "graph.hpp"
#include "../kernels/pr_live.hpp"
#include <filesystem>
#include <random>

using namespace pr::moe;

int main(int argc, char **argv) try {
    check(argc >= 4, "usage: pr_live_test capture-or-directory threads MODEL.gguf ...");
    const auto path = std::filesystem::path(argv[1]);
    const int threads = std::stoi(argv[2]);
    const std::vector<std::string> shards(argv+3,argv+argc);
    check(threads > 0, "positive thread count required");
    // The built-in reference writes zero to GPU rows. This test checks that
    // the live path alone leaves their poison values completely untouched.
    unsetenv("PR_GRAPH_CHECK");
    LiveGraph live;
    size_t tested = 0, active = 0, masked = 0;
    double worst = 0;
    std::mt19937 gen(48947);
    auto one = [&](const auto &p) {
        Sample s(p);
        Weights w(s,shards);
        Graph host(s,w,-1,threads);
        auto *out = static_cast<float *>(host.out->data);
        auto *mask = static_cast<int32_t *>(host.ids->data);
        for (int iter = 0; iter < 8; ++iter) {
            auto ids = s.ids;
            for (int r = 0; r < s.rows(); ++r)
                if (iter == 0 || (iter == 1 && r) || (iter > 2 && (gen()&1))) ids[r] = -1;
            int count = int(std::count_if(ids.begin(),ids.end(),[](int id){ return id >= 0; }));
            host.set_ids(ids);
            std::fill_n(out,s.rows()*s.dim,-271.f);
            if (!count) live.all_resident(s.rows());
            else check(live.compute(host.executor(),host.handle(),s.layer,s.rows(),count,threads,mask,out),
                       "live dispatch did not run");
            std::vector<float> got(out,out+s.rows()*s.dim);
            host.run();
            double energy = 0, error = 0;
            for (int r = 0; r < s.rows(); ++r) for (int j = r*s.dim; j < (r+1)*s.dim; ++j) {
                if (ids[r] == -1) {
                    check(got[j] == -271.f && out[j] == 0.f, "write to a GPU-owned row");
                    ++masked;
                } else {
                    const double ref = out[j], d = got[j]-ref;
                    error += d*d;
                    energy += ref*ref;
                    ++active;
                }
            }
            const double rel = std::sqrt(error/std::max(1.e-30,energy));
            check(std::isfinite(energy) && std::isfinite(rel) && rel <= 2.e-6,"live reference mismatch");
            worst = std::max(worst,rel);
            ++tested;
        }
    };
    if (std::filesystem::is_directory(path)) {
        for (int i = 0; i < 40; ++i) one(path/("layer-"+std::to_string(i)+".prl"));
    } else one(path);
    std::cout << "graphs=" << tested << " active_values=" << active << " masked_values=" << masked
              << " worst_relative_l2=" << worst << "\n";
} catch (const std::exception &e) {
    std::cerr << "pr_live_test: " << e.what() << "\n";
    return 1;
}
