#include "engine.hpp"
#include <iostream>
#include <numeric>
#include <random>

using namespace pr;
static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
template<class F> static void rejects(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid operation accepted");
}
static bool close(float a, float b) {
    return std::abs(a-b) <= 1e-5f * (1 + std::max(std::abs(a), std::abs(b)));
}
static void compare(const Step& a, const Step& b) {
    check(a.experts == b.experts && close(a.first_weight,b.first_weight), "wrong route");
    check(a.next() == b.next(), "wrong greedy token");
    for (int j = 0; j < V; ++j) check(close(a.logits[j],b.logits[j]), "logits differ");
}

static void exercise(const Model& m) {
    const std::vector<int> seq{3,7,0,2,10};
    rejects([&]{ Engine e(m, 0); });
    rejects([&]{ Engine e(m, 5); });
    rejects([&]{ Engine e(m, 4, 0); });
    Engine e(m, 2, 1);
    rejects([&]{ e.submit({}, 1); });
    rejects([&]{ e.submit({-1}, 1); });
    rejects([&]{ e.submit({V}, 1); });
    rejects([&]{ e.submit(seq, 5); });
    rejects([&]{ e.submit(seq, 0); });
    check(e.empty() && e.tick().count == 0, "idle engine");
    const auto x = e.submit(seq, 4);
    const auto y = e.submit({9}, 1);
    const auto z = e.submit(seq, 1);
    const auto lost = e.submit({8}, 1);
    check(e.cancel(lost) && !e.cancel(lost), "cancel waiting");
    auto t = e.tick();
    check(t.active == 2 && t.count == 1 && t.events[0].id == y &&
          t.events[0].done && t.events[0].slot == 1, "compact lanes");
    check(!e.cancel(y) && e.cancel(x) && e.active() == 0 && e.queued() == 1, "cancel running");
    for (int i=0; i<3; ++i) {
        t=e.tick();
        check(!t.count && t.prefix_tokens == 1, "prompt chunk");
    }
    t=e.tick();
    check(t.count == 1 && t.events[0].id == z && t.events[0].slot == 0 &&
          t.events[0].cached == 5 && e.empty(), "slot reuse");
    Session ref(m);
    for (int i=0; i<4; ++i) ref.cache_token(seq[i]);
    compare(t.events[0].step, ref.step(10));
    // A failed backend must roll back KV, including unfinished prefill.
    Engine rollback(m, 4, 2);
    rollback.submit(seq, 4);
    rollback.submit({1,10}, 2);
    auto fail = [](const Model&, const Dispatch&, Branches&){ throw std::runtime_error("fault"); };
    rejects([&]{ rollback.tick(fail); });
    t=rollback.tick();
    check(t.count == 1 && t.prefix_tokens == 3 && t.events[0].cached == 2, "atomic retry");
    rejects([&]{ rollback.tick(fail); });
    t=rollback.tick();
    check(t.count == 2 && t.prefix_tokens == 2 && t.events[1].cached == 3, "retry after append");
    Session other(m);
    other.cache_token(1);
    const auto prev = other.step(10);
    compare(t.events[1].step,other.step(prev.next()));
    // Four identical requests hit exactly two distinct weights.
    Engine same(m);
    for (int i=0; i<4; ++i) same.submit(seq, 1);
    t=same.tick();
    check(std::count(t.fan_in.begin(),t.fan_in.end(),4)==2, "expert reuse");
    check(t.count==4 && same.empty(), "four equal requests");
    Dispatch d;
    Routed bad{};
    rejects([&]{ d.append(bad); });
    bad.input.experts={0,E};
    rejects([&]{ d.append(bad); });
    check(d.count==0, "invalid dispatch changed state");
}

// Interleave different prompt lengths and output limits. Compare every
// emitted token, route and logit against an independent scalar session.
static std::size_t replay(const Model& m, int width, int chunk, unsigned mask) {
    std::mt19937 rng(7321 + width*10 + chunk);
    Engine e(m,width,chunk);
    struct Expected { std::vector<Step> steps; int prefix; std::size_t used = 0; };
    std::vector<Expected> refs;
    auto add = [&] {
        const int n = 1 + int(rng()%T);
        const int out = 1 + int(rng()%(T+1-n));
        std::vector<int> tokens(n);
        for (int& t:tokens) t = int(rng()%V);
        Session ref(m);
        // Full computation for the prefix is intentionally independent.
        for (int i=0; i<n-1; ++i) ref.step(tokens[i]);
        refs.push_back({{},n,0});
        int id=tokens.back();
        for (int i=0; i<out; ++i) {
            auto step=ref.step(id);
            refs.back().steps.push_back(step);
            id=step.next();
        }
        check(e.submit(tokens,out)==refs.size(), "request IDs");
    };
    for (int i=0; i<9; ++i) add();
    unsigned rounds=0;
    std::size_t emitted=0;
    while (!e.empty() || refs.size() < 72) {
        if (refs.size()<72 && e.queued()<5) add();
        check(++rounds < 2000, "scheduler stalled");
        auto t=e.tick([mask](const Model& weights, const Dispatch& d, Branches& branches){
            // CPU emulation checks all partitions, independent of CUDA.
            cpu_experts(weights,d,branches,mask);
            cpu_experts(weights,d,branches,all_experts^mask);
        });
        check(t.active<=width && t.count<=t.active && t.prefix_tokens<=chunk*width,"budget");
        check(std::accumulate(t.fan_in.begin(),t.fan_in.end(),0)==2*t.count,"lost branch");
        std::array<bool,max_slots> seen{};
        for (int j=0; j<t.count; ++j) {
            const auto& v=t.events[j];
            check(v.slot>=0 && v.slot<width && !seen[v.slot], "double emit");
            seen[v.slot]=true;
            auto& r=refs.at(std::size_t(v.id-1));
            check(v.cached==r.prefix+int(r.used),"wrong KV cursor");
            compare(v.step,r.steps.at(r.used++));
            check(v.done==(r.used==r.steps.size()),"wrong finish flag");
            ++emitted;
        }
    }
    check(refs.size()==72, "lost request");
    for (const auto& r:refs) check(r.steps.size()==r.used,"missing output");
    return emitted;
}

int main(int argc,char** argv) try {
    check(argc==2,"expected checkpoint");
    auto model=Model::load(argv[1]);
    exercise(model);
    std::size_t tokens=0;
    for(int phase=0; phase<2; ++phase) {
        if(phase) model.expand_experts();
        for (int w=1; w<=4; ++w)
            for (int c:{1,2,4,8})
                for (unsigned mask=0; mask<=all_experts; ++mask)
                    tokens+=replay(model,w,c,mask);
    }
    std::cout<<"checked "<<tokens<<" emissions across 36864 requests\n";
} catch(const std::exception& err) {
    std::cerr<<err.what()<<'\n';
    return 1;
}
