// One GGUF layer, one set of routes, an arbitrary number of CPU and CUDA teams.
// Each team holds only its assigned weight slices. The input and final output
// live on the host. Include scatter, return and ordered reduction in both timers.
#include "fanout.hpp"
#include "host.hpp"
#include "worker.hpp"
#include <cuda_runtime_api.h>
#include <sched.h>
#include <functional>
#include <cerrno>
#include <limits>
#include <iomanip>
#include <set>

namespace pr::moe {

struct Target {
    int device; // -1 = CPU team, nonnegative = visible CUDA ordinal
    int share;
    std::vector<int> cores;
};

int natural(const std::string &v) {
    check(!v.empty() && v.find_first_not_of("0123456789") == std::string::npos,
          "expected a nonnegative integer");
    return std::stoi(v);
}

Target parse_target(const std::string &spec) {
    std::istringstream in(spec);
    std::string type, share, cpu;
    check(std::getline(in,type,':') && std::getline(in,share,':') && !spec.empty() && spec.back()!=',',
          "team syntax: cpu:share:cores or CUDA_ORDINAL:share:submission_core");
    Target t{type == "cpu" ? -1 : natural(type), natural(share), {}};
    while (std::getline(in,cpu,',')) t.cores.push_back(natural(cpu));
    check(t.share > 0 && !t.cores.empty() && (t.device < 0 || t.cores.size() == 1),
          "each GPU needs one CPU for submission");
    return t;
}

// Use the kernel's allowed mask and dynamic sizes on hosts with >1024 CPUs.
struct Affinity {
    std::size_t bytes;
    std::unique_ptr<cpu_set_t,void(*)(cpu_set_t*)> allowed{nullptr, [](cpu_set_t *p){ CPU_FREE(p); }};
    Affinity() {
        for (int bits = 1024;; bits *= 2) {
            bytes = CPU_ALLOC_SIZE(bits);
            allowed.reset(CPU_ALLOC(bits));
            check(bool(allowed), "allocating CPU mask");
            CPU_ZERO_S(bytes,allowed.get());
            if (!sched_getaffinity(0,bytes,allowed.get())) break;
            check(errno == EINVAL && bits < (1<<24), "reading CPU mask");
        }
    }
    void check_cpu(int cpu) const {
        check(cpu >= 0 && std::size_t(cpu) < 8*bytes && CPU_ISSET_S(cpu,bytes,allowed.get()),
              "CPU outside allowed mask");
    }
    void bind(const std::vector<int> &cores) const {
        decltype(allowed) mask(CPU_ALLOC(8*bytes),allowed.get_deleter());
        check(bool(mask), "allocating thread mask");
        CPU_ZERO_S(bytes,mask.get());
        for (int c : cores) {
            check_cpu(c);
            CPU_SET_S(c,bytes,mask.get());
        }
        check(sched_setaffinity(0,bytes,mask.get()) == 0, "binding CPU team");
    }
};

void cuda_check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

class Lane {
    const Sample &s;
    const Weights &w;
    const Affinity &cpus;
    std::vector<float> &rows;
    std::unique_ptr<Graph> graph;
    std::unique_ptr<HostExecutor> host;
    const std::vector<int32_t> ids;
    bool done = false;

    void setup() {
        cpus.bind(target.cores);
        omp_set_dynamic(0);
        if (target.device >= 0) {
            cuda_check(cudaSetDevice(target.device));
            std::size_t free, total;
            cuda_check(cudaMemGetInfo(&free,&total));
            check(free > part.experts.size()*w.bytes() + (512u<<20), "insufficient GPU headroom");
        }
        Sample subset = s;
        subset.unique = part.experts;
        graph = std::make_unique<Graph>(subset,w,target.device,int(target.cores.size()));
        if (target.device < 0) {
            host = std::make_unique<HostExecutor>(*graph,s,int(target.cores.size()));
            host->select(HostPlan::flow);
        }
    }

    void step() {
        if (done) {
            host.reset();
            graph.reset();
            return;
        }
        if (!graph) setup();
        ggml_backend_tensor_set(graph->x,s.x.data(),0,s.x.size()*sizeof(float));
        graph->set_ids(ids);
        if (host) host->run();
        else graph->run();
        // Unassigned outputs may be stale. Only owners publish their own spans.
        for (std::size_t j = 0; j < part.rows.size();) {
            const int start = part.rows[j++];
            int end = start+1;
            while (j < part.rows.size() && part.rows[j] == end) { ++end; ++j; }
            ggml_backend_tensor_get(graph->out,rows.data()+start*s.dim,
                                    start*s.dim*sizeof(float),(end-start)*s.dim*sizeof(float));
        }
    }

public:
    const Target &target;
    const ExpertSplit::Part &part;
    std::pair<Time,Time> span;
    Worker<std::function<void()>> work;
    Lane(const Sample &sample, const Weights &weights, const Affinity &affinity, std::vector<float> &output,
         const Target &t, const ExpertSplit &split, std::size_t i)
        : s(sample), w(weights), cpus(affinity), rows(output), ids(split.ids_for(i,t.device >= 0)),
          target(t), part(split.parts.at(i)), work([this]{ step(); }) {}

    void prepare() {
        work.send();
        work.join();
    }
    ~Lane() {
        // Quiesce any in-flight operation before freeing device-owned objects.
        if (!work.started_thread()) return;
        try {
            if (pending) work.join();
        } catch (...) {}
        done = true;
        try { work.send(); work.join(); } catch (...) {}
    }
    bool pending = false;
    void send() {
        work.send();
        pending = true;
    }
    void join() {
        pending = false;
        span = work.join();
    }
};

void measure(int argc, char **argv) {
    check(argc >= 7, "usage: pr_fanout CAPTURE ROUNDS COORDINATOR TEAM... -- MODEL.gguf ...");
    Sample s(argv[1]);
    const int rounds = natural(argv[2]);
    check(rounds > 0 && rounds <= 100000, "invalid rounds");
    const int coordinator = natural(argv[3]);
    Affinity affinity;
    affinity.check_cpu(coordinator);
    std::set<int> used{coordinator}, cards;
    std::vector<Target> targets;
    std::vector<int> shares;
    int pos = 4;
    for (; pos < argc && std::string(argv[pos]) != "--"; ++pos) {
        auto t = parse_target(argv[pos]);
        for (int core : t.cores) {
            affinity.check_cpu(core);
            check(used.insert(core).second, "CPU assigned twice");
        }
        if (t.device >= 0) check(cards.insert(t.device).second, "GPU assigned twice");
        shares.push_back(t.share);
        targets.push_back(std::move(t));
    }
    check(!targets.empty() && pos+1 < argc, "missing teams or GGUF paths");
    ExpertSplit split(s.ids,shares);
    Weights weights(s,{argv+pos+1,argv+argc});
    std::vector<float> rows(s.branches.size()), out(s.x.size()), reference;
    std::vector<std::unique_ptr<Lane>> lanes;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        if (split.parts[i].rows.empty()) continue;
        lanes.push_back(std::make_unique<Lane>(s,weights,affinity,rows,targets[i],split,i));
        lanes.back()->prepare(); // serialize context creation and first-touch
    }
    affinity.bind({coordinator});
    std::cout << "layer,batch,round,mode,team,device,threads,share,experts,rows,upload_bytes,"
                 "return_bytes,start_us,end_us,join_us,reduce_us,total_us,relative_l2,schedule_l2\n"
              << std::setprecision(10);
    auto run = [&](int round, bool parallel) {
        std::fill(rows.begin(),rows.end(),std::numeric_limits<float>::quiet_NaN());
        const Time start = Clock::now();
        for (auto &lane : lanes) {
            lane->send();
            if (!parallel) lane->join();
        }
        if (parallel) for (auto &lane : lanes) lane->join();
        const Time joined = Clock::now();
        reduce_rows(s,rows,out);
        const Time stop = Clock::now();
        if (reference.empty()) reference = rows;
        const double error = relative_l2(out,s.expected);
        const double delta = relative_l2(rows,reference);
        check(error < .1 && delta < 2e-6, "numerical mismatch with capture or serial schedule");
        if (round < 0) return;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto &lane = *lanes[i];
            const bool gpu = lane.target.device >= 0;
            std::cout << s.layer << ',' << s.batch << ',' << round << ','
                      << (parallel ? "parallel" : "serial") << ',' << i << ',' << lane.target.device
                      << ',' << lane.target.cores.size() << ',' << lane.target.share
                      << ',' << lane.part.experts.size() << ',' << lane.part.rows.size()
                      << ',' << (gpu ? s.x.size()*sizeof(float)+s.ids.size()*sizeof(int32_t) : 0)
                      << ',' << (gpu ? lane.part.rows.size()*s.dim*sizeof(float) : 0)
                      << ',' << micros(start,lane.span.first) << ',' << micros(start,lane.span.second)
                      << ',' << micros(start,joined) << ',' << micros(joined,stop) << ',' << micros(start,stop)
                      << ',' << error << ',' << delta << '\n';
        }
    };
    run(-1,false);
    run(-1,true);
    for (int i = 0; i < rounds; ++i) {
        run(i,i%2 != 0);
        run(i,i%2 == 0);
    }
}
} // namespace pr::moe

int main(int argc, char **argv) try {
    pr::moe::measure(argc,argv);
} catch (const std::exception &e) {
    std::cerr << "fanout: " << e.what() << '\n';
    return 1;
}
