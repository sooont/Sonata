#include "cuda_experts.hpp"
#include <iostream>
#include <random>

using namespace pr;
static void check(bool b, const char* msg) {
    if (!b) throw std::runtime_error(msg);
}

int main(int argc, char** argv) try {
    check(argc == 2,"expected model");
    auto m = Model::load(argv[1]);
    std::mt19937 rng(407);
    double worst = 0;
    std::size_t pairs = 0, tokens = 0;
    auto compare = [&](float a, float b) {
        const double delta = std::abs(double(a)-b);
        check(delta <= 2e-5 * (1.0 + std::max(std::abs(a),std::abs(b))),"device value differs");
        worst = std::max(worst,delta);
        ++pairs;
    };
    for (int phase=0; phase<2; ++phase) {
        if (phase) m.expand_experts();
        for (unsigned mask=1; mask<=all_experts; ++mask) {
            CudaExperts gpu(m, mask);
            // Force uncommon routes, including all four lanes on one expert
            // and ticks with no work assigned to the device.
            for (int n=1; n<=max_slots; ++n)
                for (int a=0; a<E; ++a)
                    for (int b=0; b<E; ++b) if(a != b) {
                        Dispatch d;
                        for (int i=0; i<n; ++i) {
                            Routed r{};
                            for (float& v:r.input.activation) v=(int(rng()%2049)-1024)/512.f;
                            r.input.experts = {a,b};
                            r.input.first_weight = .75f;
                            d.append(r);
                        }
                        Branches got{}, expected{};
                        gpu(m,d,got);
                        cpu_experts(m,d,expected);
                        for (int i=0; i<n; ++i)
                            for (int k=0; k<2; ++k)
                                for (int j=0; j<D; ++j) compare(expected[i][k][j],got[i][k][j]);
                    }
            Engine ref(m,4,2), hybrid(m,4,2);
            for (int i=0; i<16; ++i) {
                const std::vector<int> v{int(rng()%10), int(rng()%10), int(rng()%10), int(rng()%10),10};
                ref.submit(v,1+i%4);
                hybrid.submit(v,1+i%4);
            }
            while (!ref.empty()) {
                const auto a=ref.tick(), b=hybrid.tick(gpu);
                check(a.count==b.count && a.fan_in==b.fan_in,"device routing");
                for (int k=0; k<a.count; ++k) {
                    const auto& x=a.events[k];
                    const auto& y=b.events[k];
                    check(x.id==y.id && x.slot==y.slot && x.done==y.done && x.cached==y.cached,
                          "sequence bookkeeping");
                    check(x.step.experts==y.step.experts && x.step.next()==y.step.next(),"greedy decode");
                    for (int j=0; j<V; ++j) compare(x.step.logits[j],y.step.logits[j]);
                    ++tokens;
                }
            }
            check(hybrid.empty(),"pending device requests");
        }
    }
    std::cout<<"checked "<<pairs<<" values, "<<tokens<<" emissions, max_abs="<<worst<<"\n";
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
