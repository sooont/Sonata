#include "worker.hpp"
#include "fanout.hpp"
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
    partition();
    fanout();
    std::cout << "worker, capture, placement and row mapping passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n"; return 1;
}
