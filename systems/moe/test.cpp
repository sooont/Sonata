#include "worker.hpp"
#include "fanout.hpp"
#include "live_plan.hpp"
#include <memory>
#include <functional>
#include <random>
#include <cstdlib>
#include <iostream>
#include <unistd.h>

using namespace pr::moe;

namespace {
template<class Op> void rejects(Op op) {
    bool threw = false;
    try { op(); } catch (const std::exception &) { threw = true; }
    check(threw,"expected rejection");
}

struct Temp {
    char path[32] = "/tmp/pr-sample-XXXXXX";
    Temp() {
        int fd = mkstemp(path);
        check(fd >= 0,"test temp file");
        close(fd);
    }
    ~Temp() { unlink(path); }
};
template<class T>
void write(std::ostream &out, const std::vector<T> &v) {
    out.write(reinterpret_cast<const char *>(v.data()),v.size()*sizeof(T));
}

void fixture(const char *path) {
    std::ofstream out(path,std::ios::binary);
    write<int32_t>(out,{0x314c5250,0,2,5120,6});
    write<float>(out,{10.f});
    write<float>(out,std::vector<float>(10240,1.f));
    write<int32_t>(out,{0,1,2,3,4,5,0,1,2,6,7,8});
    write<float>(out,std::vector<float>(12,0.25f));
    write<float>(out,std::vector<float>(12*5120,1.f));
    write<float>(out,std::vector<float>(10240,1.5f));
}

void partition() {
    Temp f;
    rejects([&]{Sample s(f.path);});
    fixture(f.path);
    Sample s(f.path);
    check(s.unique.size() == 9,"expected reuse");
    for (int n = 0; n <= 9; ++n) {
        Partition compact(s,n,true), full(s,n,false);
        int j = 0;
        for (int r = 0; r < s.rows(); ++r) {
            const bool here = compact.gpu[r] < 0;
            check(here == (compact.cpu[r] >= 0), "inconsistent split");
            if (here) {
                check(compact.cpu[r] == s.ids[r] && compact.offsets[r] == j++, "packed host ID");
                check(full.offsets[r] == r,"dense host ID");
            } else check(s.unique.at(compact.gpu[r]) == s.ids[r],"remapped ID");
        }
        check(compact.replies() == j && full.replies() == (n ? 12 : 0),"reply size");
        check(compact.gpu[0] == compact.gpu[6],"duplicate expert dispatched twice");
    }
    rejects([&]{Partition p(s,10,true);});
    Temp rank;
    std::ofstream(rank.path) << "8 1 5\n";
    check(s.apply_placement(rank.path) == 6,"wrong number of misses");
    Partition active(s,6,true);
    check(active.gpu[11] >= 0 && active.gpu[0] < 0 && active.host_rows.size() == 8,"placement");
    std::ofstream(rank.path) << "2 2\n";
    rejects([&]{s.apply_placement(rank.path);});
    std::ofstream(rank.path) << "384\n";
    rejects([&]{s.apply_placement(rank.path);});
    std::ofstream(f.path,std::ios::app) << "x";
    rejects([&]{Sample t(f.path);});
}

void fanout() {
    Temp file;
    fixture(file.path);
    Sample s(file.path);
    for (const std::vector<int> &rates : std::vector<std::vector<int>>{
             {1}, {1,1}, {1,1,3,2}, std::vector<int>(64,1)}) {
        ExpertSplit split(s.ids,rates);
        std::vector<int> seen(s.rows());
        std::map<int,int> owner;
        std::vector<float> rows(s.branches.size()), reduced(s.x.size());
        for (int i = 0; i < int(rates.size()); ++i) {
            const auto &part = split.parts[i];
            if (part.rows.empty()) {
                check(part.mask.empty() && part.experts.empty(),"idle team received data");
                continue;
            }
            auto cpu = split.ids_for(i,false), gpu = split.ids_for(i,true);
            for (int r = 0; r < s.rows(); ++r) {
                if (std::find(part.rows.begin(),part.rows.end(),r) == part.rows.end()) {
                    check(cpu[r] == -1 && gpu[r] == -1,"missing mask");
                    continue;
                }
                check(cpu[r] == s.ids[r] && part.experts.at(gpu[r]) == cpu[r],"compact ID mismatch");
                check(++seen[r] == 1 && owner.emplace(cpu[r],i).first->second == i,"duplicate owner");
                std::copy_n(s.branches.data()+r*s.dim,s.dim,rows.data()+r*s.dim);
            }
        }
        check(std::count(seen.begin(),seen.end(),1) == s.rows(),"missing expert row");
        reduce_rows(s,rows,reduced);
        check(reduced == s.expected,"ordered reduction");
    }
    rejects([&]{ ExpertSplit p(s.ids,{}); });
    rejects([&]{ ExpertSplit p(s.ids,{1,0}); });
    rejects([&]{ ExpertSplit p({-1},{1}); });
    ExpertSplit p({10,11,12,13,14,15},{1,2});
    check(p.parts[0].rows.size() == 2 && p.parts[1].rows.size() == 4,"weighted assignment");
}

void dynamic_routes() {
    LivePlan<48,8> plan;
    std::mt19937 gen(8372);
    for (int rep = 0; rep < 2048; ++rep) {
        const int groups = 1 + gen()%8;
        std::vector<int> rates(groups);
        for (int &rate : rates) rate = 1+gen()%9;
        std::vector<int32_t> raw(6*(1+gen()%8)), misses;
        for (auto &id : raw) {
            id = gen()%3 ? int(gen()%15) : -1;
            if (id >= 0) misses.push_back(id);
        }
        check(plan.assign(raw.data(),int(raw.size()),384,rates.data(),groups),"live routing");
        check(plan.active == int(misses.size()),"incorrect mask count");
        if (misses.empty()) { check(!plan.used,"unexpected work"); continue; }
        ExpertSplit ref(misses,rates);
        for (int i = 0; i < groups; ++i) {
            auto expected = ref.ids_for(i,false);
            int n = 0;
            for (std::size_t r = 0; r < raw.size(); ++r) {
                auto id = (raw[r] < 0 || expected.empty()) ? -1 : expected[n++];
                check(plan.masks[i][r] == id,"replay and live schedules differ");
            }
            check(plan.load[i] == int(ref.parts[i].rows.size()),"owner load");
        }
    }
    std::array<int32_t,3> ids{-1,-1,-1};
    int rate = 1;
    check(plan.assign(ids.data(),3,384,&rate,1) && !plan.active && !plan.used,"resident only");
    for (int invalid : {-2,384,9999}) {
        ids[1] = invalid;
        check(!plan.assign(ids.data(),3,384,&rate,1),"accepted invalid route");
    }
    check(!plan.assign(ids.data(),49,384,&rate,1),"row overflow");
    check(!plan.assign(ids.data(),3,384,&rate,9),"lane overflow");
}

void drain() {
    using Job = Worker<std::function<void()>>;
    std::vector<std::unique_ptr<Job>> lanes;
    int first = 0, second = 0;
    lanes.push_back(std::make_unique<Job>([&] {
        if (!first++) throw std::runtime_error("test lane failure");
    },1));
    lanes.push_back(std::make_unique<Job>([&] { ++second; },1));
    rejects([&]{ fan_out(lanes,[]{}); });
    check(second == 1,"lane still pending");
    rejects([&]{ fan_out(lanes,[]{ throw std::runtime_error("test producer failure"); }); });
    check(first == 2 && second == 2,"failed to drain after producer exception");
    for (int i = 0; i < 300; ++i) {
        std::this_thread::sleep_for(std::chrono::microseconds(20));
        fan_out(lanes,[]{},i%2 == 0);
    }
    check(first == 302 && second == 302,"parked worker lost a ticket");
}

void notifications() {
    { Worker idle([]{}); check(!idle.started_thread(),"spinning before the first job"); }
    int in = 0, out = -1;
    Worker w([&]{
        if (in == 5) throw std::runtime_error("test failure");
        out = in * 2;
    });
    rejects([&]{w.join();});
    for (in = 0; in < 10000; ++in) {
        w.send();
        check(w.started_thread(),"worker failed to start");
        if (in == 1) rejects([&]{w.send();});
        if (in == 5) {
            rejects([&]{w.join();});
            continue;
        }
        auto span = w.join();
        check(span.second >= span.first && out == 2*in,"handoff");
    }
    int v = 0;
    { Worker pending([&]{v = 42;}); pending.send(); }
    check(v == 42,"pending job discarded at shutdown");
}
}

int main() try {
    notifications();
    drain();
    dynamic_routes();
    partition();
    fanout();
    std::cout << "worker, capture, placement and row mapping passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n"; return 1;
}
