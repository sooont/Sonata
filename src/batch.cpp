#include "engine.hpp"
#ifdef POCKETROUTE_CUDA
#include "cuda_experts.hpp"
#endif
#include <cstdio>
#include <memory>

namespace {
int option(const std::string& value, int max) {
    if (value.empty() || value.size() > 2 || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("expected an unsigned decimal integer");
    const int number = std::stoi(value);
    if (number > max) throw std::invalid_argument("option exceeds supported maximum");
    return number;
}

std::vector<int> encode(const std::string& s) {
    if (s.size() != 5 || s[4] != '=' || s.find_first_not_of("0123456789") != 4)
        throw std::invalid_argument("expected four digits followed by =");
    return {s[0]-'0', s[1]-'0', s[2]-'0', s[3]-'0', 10};
}
}

int batch(int argc, char** argv) {
    if (argc < 4) throw std::invalid_argument("usage: pocketroute --batch MODEL 3702= 0007= [--trace]");
    int slots = pr::max_slots, chunk = pr::T, mask = 0;
    bool trace = false;
    std::vector<std::string> prompts;
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--trace") trace = true;
        else if (arg == "--slots" || arg == "--chunk" || arg == "--gpu-mask") {
            if (++i >= argc) throw std::invalid_argument("missing numeric option");
            if (arg == "--slots") slots = option(argv[i], pr::max_slots);
            else if (arg == "--chunk") chunk = option(argv[i], pr::T);
            else mask = option(argv[i], pr::all_experts);
        } else {
            encode(arg);
            prompts.push_back(arg);
        }
    }
    if (prompts.empty()) throw std::invalid_argument("at least one request is required");
    const auto model = pr::Model::load(argv[2]);
    pr::Engine engine(model, slots, chunk);
    for (const auto& text : prompts) engine.submit(encode(text), 4);
    std::vector<std::string> output(prompts.size());
#ifdef POCKETROUTE_CUDA
    std::unique_ptr<pr::CudaExperts> device;
    if (mask) device = std::make_unique<pr::CudaExperts>(model, unsigned(mask));
#else
    if (mask) throw std::invalid_argument("--gpu-mask needs a build with -DPOCKETROUTE_CUDA=ON");
#endif
    auto run = [&](const pr::Model& m, const pr::Dispatch& d, pr::Branches& out) {
#ifdef POCKETROUTE_CUDA
        if (device) return (*device)(m, d, out);
#endif
        pr::cpu_experts(m, d, out);
    };
    std::size_t iteration = 0;
    while (!engine.empty()) {
        const auto tick = engine.tick(run);
        ++iteration;
        if (trace) {
            std::fprintf(stderr, "tick=%zu active=%d queued=%zu prefix=%d emitted=%d fan_in=%d,%d,%d,%d\n",
                iteration, tick.active, engine.queued(), tick.prefix_tokens, tick.count,
                tick.fan_in[0], tick.fan_in[1], tick.fan_in[2], tick.fan_in[3]);
        }
        for (int k = 0; k < tick.count; ++k) {
            const auto& event = tick.events[k];
            const int token = event.step.next();
            if (token > 9) throw std::runtime_error("model emitted separator");
            output.at(std::size_t(event.id-1)) += char('0'+token);
            if (trace)
                std::fprintf(stderr, "  request=%zu slot=%d KV=%d experts=%d,%d token=%d%s\n",
                    std::size_t(event.id), event.slot, event.cached, event.step.experts[0],
                    event.step.experts[1], token, event.done ? " done" : "");
        }
    }
    for (std::size_t i = 0; i < prompts.size(); ++i)
        std::printf("%s %s\n", prompts[i].c_str(), output[i].c_str());
    return 0;
}
