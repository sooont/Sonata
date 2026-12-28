// Switch routes without reallocating buffers. A missed clear would add the
// previous token's CPU result to a new GPU result in an ordinary ggml ADD.
#include "graph.hpp"
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>

using namespace pr::moe;
namespace {
struct Counts {
    uint64_t active = 0, inactive = 0, graphs = 0, changed = 0, nonzero = 0;
    double worst = 0;
};

void verify(const Sample &s, const Weights &w, int nth, Counts &counts) {
    Graph host(s,w,-1,nth);
    std::vector<float> observed(s.branches.size());
    std::vector<int32_t> order = s.unique;
    std::mt19937 rng(574+s.layer);
    for (int round = 0; round < 2; ++round) {
        if (round) std::shuffle(order.begin(),order.end(),rng);
        for (int split = int(order.size()); split >= 0; --split) {
            // Alternate between a set and its complement on the same graph.
            for (bool invert : {false,true}) {
                auto ids = s.ids;
                for (auto &id : ids) {
                    const auto pos = std::find(order.begin(),order.end(),id)-order.begin();
                    if ((pos >= split) != invert) id = -1;
                }
                host.set_ids(ids);
                std::memset(host.out->data,0xa5,ggml_nbytes(host.out));
                host.run();
                ++counts.graphs;
                ggml_backend_tensor_get(host.out,observed.data(),0,ggml_nbytes(host.out));
                for (int row = 0; row < s.rows(); ++row) for (int i = 0; i < s.dim; ++i) {
                    const int p = row*s.dim+i;
                    const float v = observed[p];
                    check(std::isfinite(v),"nonfinite graph output");
                    if (ids[row] < 0) {
                        ++counts.inactive;
                        counts.nonzero += v != 0.f;
                    } else {
                        ++counts.active;
                        counts.changed += std::memcmp(&v,&s.branches[p],sizeof(v)) != 0;
                        counts.worst = std::max(counts.worst,std::abs(double(v)-s.branches[p]));
                    }
                }
            }
        }
    }
}
} // namespace

int main(int argc, char **argv) try {
    check(argc >= 4,"usage: pr_mask_test capture-or-directory threads MODEL.gguf ...");
    const int nth = std::stoi(argv[2]);
    check(nth > 0 && nth <= 192,"thread count");
    const std::vector<std::string> shards(argv+3,argv+argc);
    const std::filesystem::path input(argv[1]);
    Counts totals;
    auto one = [&](const std::filesystem::path &p) {
        Sample s(p);
        verify(s,Weights(s,shards),nth,totals);
    };
    if (std::filesystem::is_directory(input)) {
        for (int i = 0; i < 40; ++i) one(input/("layer-"+std::to_string(i)+".prl"));
    } else one(input);
    std::cout << "graphs=" << totals.graphs << " active=" << totals.active
              << " inactive=" << totals.inactive << " nonzero_masked=" << totals.nonzero
              << " changed_active=" << totals.changed << " max_abs=" << totals.worst << "\n";
    check(!totals.nonzero && !totals.changed,"unexpected result after mask switch");
} catch (const std::exception &e) {
    std::cerr << "pr_mask_test: " << e.what() << "\n";
    return 1;
}
