// Replay one routed FFN with the input and the reduced result on the GPU.
// All parameters, CPU/GPU maps and streams are resident before the timer.
#include "pipeline.hpp"
#include "host.hpp"
#include "pair_start.hpp"
#include <filesystem>

namespace pr::moe {
// Establish a deterministic oracle for this placement. Quantized activation
// implementations can differ across CPU and GPU, so a CPU-only reference alone
// cannot isolate a scheduling bug. Compare each mixed result against the
// selected rows of *two* unmixed, serial executions in the same precision.
struct Oracle {
    std::vector<float> cpu, gpu;
    explicit Oracle(const Sample &s, Graph &host, Graph &card)
        : cpu(s.branches.size()), gpu(s.branches.size()) {
        host.set_ids(s.ids);
        host.run();
        ggml_backend_tensor_get(host.out,cpu.data(),0,ggml_nbytes(host.out));
        check(relative_l2(cpu,s.branches) <= 2e-5, "CPU does not reproduce captured expert rows");
        std::vector<int32_t> ids;
        for (auto id : s.ids) ids.push_back(s.index(id));
        card.set_ids(ids);
        card.run();
        ggml_backend_tensor_get(card.out,gpu.data(),0,ggml_nbytes(card.out));
        check(relative_l2(gpu,cpu) < 0.1, "large CPU/CUDA backend discrepancy");
    }
    std::vector<float> reference(const Sample &s, const Partition &p) const {
        std::vector<float> sum(s.x.size());
        for (int row = 0; row < s.rows(); ++row) {
            const auto &rows = p.cpu[row] < 0 ? gpu : cpu;
            for (int col = 0; col < s.dim; ++col) {
                const int out = (row/s.k)*s.dim+col;
                sum[out] = std::fma(s.scores[row],rows[row*s.dim+col],sum[out]);
            }
        }
        return sum;
    }
};

int integer(const char *v, int lo, int hi) {
    std::size_t used;
    const int i = std::stoi(v,&used);
    check(used == std::strlen(v) && i >= lo && i <= hi, "bad numeric argument");
    return i;
}

void replay_one(int argc, char **argv, PairStart &pair, const std::string &file, bool header) {
    check(argc >= 9,
        "usage: pr_replay capture.prl device threads gpu_submit_core rounds cpu_counts|all|@placement packed|dense|both|matrix|direct|spans|mapped|team MODEL.gguf ...");
    Sample s(file);
    const int device = integer(argv[2],0,63);
    const int nth = integer(argv[3],1,192);
    const int issuer = integer(argv[4],0,CPU_SETSIZE-1);
    const int rounds = integer(argv[5],1,10000);
    const int n = int(s.unique.size());
    std::vector<int> counts;
    if (std::string(argv[6]) == "all") {
        for (int i = 0; i <= n; ++i) counts.push_back(i);
    } else if (argv[6][0] == '@') {
        counts.push_back(s.apply_placement(argv[6]+1));
    } else {
        std::istringstream str(argv[6]);
        std::string part;
        while (std::getline(str,part,',')) counts.push_back(integer(part.c_str(),0,n));
    }
    const std::string layout = argv[7];
    std::vector<ReturnPath> paths;
    for (ReturnPath path : {ReturnPath::dense, ReturnPath::packed, ReturnPath::direct,
                            ReturnPath::spans, ReturnPath::mapped}) {
        if ((layout == "team" && path == ReturnPath::mapped) || layout == name(path) || layout == "matrix" || (layout == "both" && !direct_input(path)))
            paths.push_back(path);
    }
    check(!counts.empty() && !paths.empty(), "invalid CPU counts or reply layout");
    check(issuer != sched_getcpu(),"choose a separate CPU for CUDA submission");
    Weights weights(s,{argv+8,argv+argc});
    cuda_ok(cudaSetDevice(device));
    std::size_t avail, total;
    cuda_ok(cudaMemGetInfo(&avail,&total));
    check(avail > std::size_t(n)*weights.bytes() + (512u<<20), "insufficient GPU headroom");
    std::cerr << "unique=" << n << " bytes_per_expert=" << weights.bytes() << " gate/up/down:";
    for (const auto &m : weights.mats) std::cerr << ' ' << ggml_type_name(m.type);
    std::cerr << "\n";
    Graph host(s,weights,-1,nth), card(s,weights,device,nth);
    Oracle oracle(s,host,card);
    auto pool = std::make_unique<HostExecutor>(host,s,nth);
    Staging io(s,host,card);
    Worker worker([&,ready=false]() mutable {
        if (!ready) {
            pin(issuer);
            cuda_ok(cudaSetDevice(device));
            ready = true;
        }
        card.run();
    });

    std::mt19937 rng(487);
    if (header && layout == "team") std::cout << "host_plan,";
    if (header) std::cout << "layer,batch,device,threads,unique,host_experts,host_rows,reply_bytes,layout,mode,iteration,"
                 "total_us,host_start_us,cpu_us,card_start_us,card_span_us,intersection_us,"
                 "submit_us,input_wait_us,pack_submit_us,join_us,tail_us,rel_l2,max_schedule_delta,oracle_rel_l2,start_ns\n";
    std::cout << std::setprecision(9);
    double max_error = 0, max_change = 0;
    for (int nh : counts) {
        std::vector<float> reference;
        Partition full(s,nh,false), compact(s,nh,true);
        const auto wanted = oracle.reference(s,full);
        io.prepare(full,compact,std::any_of(paths.begin(),paths.end(),direct_input));
        std::vector<Mode> modes = {Mode::serial};
        if (pair.active() || (full.on_host() && full.on_gpu())) modes = {Mode::serial,Mode::overlap,Mode::stream};
        auto measure = [&](ReturnPath path, Mode mode, int i, HostPlan kind = HostPlan::graph) {
            const auto &p = path == ReturnPath::packed ? compact : full;
            // For mapped reads this is logical demand, not bus transactions.
            const int payload = (path == ReturnPath::mapped || path == ReturnPath::spans)
                                ? int(p.host_rows.size()) : p.replies();
            io.select(path);
            pool->select(kind);
            pair.wait();
            const Metrics v = execute(mode,p,io,*pool,card,worker);
            const auto out = io.read(); // outside the critical path, checked every iteration
            if (reference.empty()) reference = out;
            const auto err = relative_l2(out,s.expected);
            const auto oracle_err = relative_l2(out,wanted);
            double change = 0;
            for (std::size_t j = 0; j < out.size(); ++j)
                change = std::max(change,std::abs(double(out[j])-reference[j]));
            max_change = std::max(max_change,change);
            max_error = std::max(max_error,err);
            if (std::memcmp(out.data(),reference.data(),out.size()*sizeof(float)) != 0 ||
                oracle_err > 2e-6 || err > 0.10) {
                std::cerr << "invalid result layer=" << s.layer << " host_plan=" << name(kind) << " host_experts=" << nh << " mode=" << name(mode)
                          << " max_schedule_delta=" << change << " rel_l2=" << err << " oracle=" << oracle_err << "\n";
                throw std::runtime_error("numerical verification failed");
            }
            if (i < 0) return;
            if (layout == "team") std::cout << name(kind) << ',';
            std::cout << s.layer << ',' << s.batch << ',' << device << ',' << nth << ','
                << n << ',' << nh << ',' << p.host_rows.size() << ','
                << payload*s.dim*sizeof(float) << ',' << name(path)
                << ',' << name(mode) << ',' << i << ',' << v.elapsed << ',' << v.host_start
                << ',' << v.cpu << ',' << v.card_start << ',' << v.gpu << ',' << v.both
                << ',' << v.submit << ',' << v.input << ',' << v.reply << ',' << v.join
                << ',' << v.finish << ',' << err << ',' << change << ',' << oracle_err << ',' << v.start_ns << '\n';
        };
        if (layout == "team") {
            // Hold the return path and GPU scheduler fixed while removing
            // the team-wide barrier between gate/up and down.
            std::vector<HostPlan> plans = {HostPlan::graph,HostPlan::fence,HostPlan::flow};
            rng.seed(761+s.layer);
            for (int i = -8; i < rounds; ++i) {
                std::shuffle(plans.begin(),plans.end(),rng);
                for (auto kind : plans) measure(ReturnPath::mapped,Mode::stream,i,kind);
            }
        } else if (layout == "matrix") {
            // Shuffle (layout, schedule) pairs together to balance warmup
            // and cache temperature. The two processes use the same seed.
            std::vector<std::pair<ReturnPath,Mode>> cases;
            for (auto path : paths) for (auto mode : modes) cases.emplace_back(path,mode);
            rng.seed(487+s.layer);
            for (int i = -8; i < rounds; ++i) {
                std::shuffle(cases.begin(),cases.end(),rng);
                for (auto entry : cases) measure(entry.first,entry.second,i);
            }
        } else {
            for (auto path : paths) {
                if (!pair.active() && layout == "both" && path == ReturnPath::dense &&
                    (nh == 0 || nh == n)) continue;
                modes = {Mode::serial};
                if (pair.active() || (full.on_host() && full.on_gpu()))
                    modes = {Mode::serial,Mode::overlap,Mode::stream};
                for (int i = -8; i < rounds; ++i) {
                    if (i >= 0) std::shuffle(modes.begin(),modes.end(),rng);
                    for (auto mode : modes) measure(path,mode,i);
                }
            }
        }
        std::cout.flush();
    }
    std::cerr << "verified max_schedule_delta=" << max_change << " max_relative_l2=" << max_error << "\n";
}
int replay(int argc, char **argv) {
    if (argc < 2) throw std::runtime_error("a PRL file or capture directory is required");
    PairStart pair;
    if (pair.active()) check(argc >= 9 && argv[6][0] == '@', "paired runs require a shared resident plan");
    std::filesystem::path input(argv[1]);
    if (std::filesystem::is_directory(input)) {
        const char *first = std::getenv("PR_FIRST_LAYER");
        const char *last = std::getenv("PR_LAST_LAYER");
        const int lo = first ? integer(first,0,39) : 0;
        const int hi = last ? integer(last,lo,39) : 39;
        for (int i = lo; i <= hi; ++i)
            replay_one(argc,argv,pair,input/("layer-"+std::to_string(i)+".prl"),i == lo);
    } else replay_one(argc,argv,pair,input,true);
    return 0;
}
} // namespace pr::moe

int main(int argc, char **argv) try {
    return pr::moe::replay(argc,argv);
} catch (const std::exception &e) {
    std::cerr << "pr_replay: " << e.what() << "\n";
    return 1;
}
