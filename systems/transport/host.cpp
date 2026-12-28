#include "measure.hpp"
using namespace prbench;

struct alignas(64) Line { std::atomic<unsigned> counter{0}; };
static_assert(sizeof(Line)==64 && std::atomic<unsigned>::is_always_lock_free,"requires a lock-free word");
static void wait(std::atomic<unsigned>& word, unsigned n) {
    for (unsigned i=0;word.load(std::memory_order_acquire)!=n;++i) {
        if (i == 200000000) must(false,"handshake timeout");
        relax();
    }
}

// A round includes a forward notification and acknowledgement, not one hop.
// Both schemes have a single writer per turn. On the same line, request and
// acknowledgement alternate ownership of one word.
static void bounce(int a, int b, bool shared, int round) {
    must(a!=b,"choose distinct CPUs");
    Host left(a,4096),right(b,4096);
    auto& request=(new (left.ptr) Line)->counter;
    auto& reply=shared?request:(new (right.ptr) Line)->counter;
    pin(a);
    std::atomic<bool> started{false};
    constexpr unsigned reps_per_sample=128, warm=8, total=301;
    std::vector<double> times(total);
    std::thread worker([&]{
        pin(b);
        started.store(true,std::memory_order_release);
        for (unsigned i=0;i<(warm+total)*reps_per_sample;++i) {
            wait(request,2*i+1);
            reply.store(2*i+2,std::memory_order_release);
        }
    });
    while (!started.load(std::memory_order_acquire)) relax();
    unsigned i=0;
    for (unsigned j=0;j<warm+total;++j) {
        auto t=Clock::now();
        for (unsigned z=0;z<reps_per_sample;++z,++i) {
            request.store(2*i+1,std::memory_order_release);
            wait(reply,2*i+2);
        }
        if (j>=warm) times[j-warm]=elapsed_us(t,Clock::now())/reps_per_sample;
    }
    worker.join();
    const std::string where=get_node(a)!=get_node(b)?"cross_node":l3(a)==l3(b)?"same_l3":"cross_l3";
    const std::string op=where+(shared?"_one_flag":"_two_flags");
    report(round,op.c_str(),cpu_name(a),cpu_name(b),get_node(a),0,0,times);
    left.verify();right.verify();
}

static void copy(int a,int b,int round) {
    // One thread on the source socket pushes into pages owned by the
    // destination socket. Hot-buffer and rotating-buffer tests are separate.
    Host src(a,64*MiB),dst(b,64*MiB);
    pin(a);
    pattern(src);
    for (auto n:sizes(round)) {
        for (bool ring:{false,true}) {
            const auto stride=(n+63)/64*64;
            const auto slots=ring ? src.size/stride:1;
            std::memset(dst.ptr,0,n);
            auto samples=measure(reps(n),[&](int i) {
                const auto p=(std::size_t(i)%slots)*stride;
                std::memcpy(dst.ptr+p,src.ptr+p,n);
                std::atomic_thread_fence(std::memory_order_seq_cst);
            });
            const auto used=std::min(slots,std::size_t(reps(n)));
            for (std::size_t k=0;k<used;++k)
                must(!std::memcmp(dst.ptr+k*stride,src.ptr+k*stride,n),"host payload mismatch");
            report(round,ring?"cpu_rotating":"cpu_reuse",cpu_name(a),cpu_name(b),get_node(a),n,0,samples);
        }
    }
    src.verify();dst.verify();
}

int main(int argc,char** argv) {
    must(argc==5,"usage: pr_host bounce|copy cpu_a cpu_b round");
    const int a=number(argv[2]),b=number(argv[3]),r=number(argv[4]);
    heading();
    if (std::string(argv[1])=="bounce") {
        bounce(a,b,r%2==0,r);
        bounce(a,b,r%2!=0,r);
    } else if (std::string(argv[1])=="copy") copy(a,b,r);
    else must(false,"expected bounce or copy");
}
