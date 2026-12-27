// Same mathematical matrix, two layouts, two kernels. Linux x86-64 only.
#include "kernels.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <linux/mempolicy.h>
#include <random>
#include <sched.h>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace {
using namespace lab;
using Clock = std::chrono::steady_clock;
constexpr int max_rows = 6*2304;

int number(std::string_view text, int low, int high) {
    int n = 0;
    const char* end = text.data() + text.size();
    const auto r = std::from_chars(text.data(), end, n);
    if (r.ec != std::errc{} || r.ptr != end || n < low || n > high)
        throw std::invalid_argument("invalid CPU or round count");
    return n;
}

int pin(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask); CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof mask, &mask)) throw std::runtime_error("cannot pin requested CPU");
    unsigned actual, node;
    if (syscall(SYS_getcpu, &actual, &node, nullptr) || int(actual) != cpu)
        throw std::runtime_error("cannot verify CPU and NUMA node");
    return int(node);
}

// Each buffer uses a fresh private mapping. Page placement queries never move pages.
template<class T> struct Region {
    const std::size_t bytes;
    T* const p;
    Region(std::size_t count, int node): bytes(count*sizeof(T)),
        p(static_cast<T*>(mmap(nullptr, bytes, PROT_READ|PROT_WRITE,
                              MAP_PRIVATE|MAP_ANONYMOUS, -1, 0))) {
        if (p == MAP_FAILED) throw std::runtime_error("weight mapping failed");
        if (madvise(p, bytes, MADV_NOHUGEPAGE)) {
            munmap(p, bytes);
            throw std::runtime_error("cannot disable huge pages for this mapping");
        }
        // Limit only this anonymous range. No global policy changes, no page moves.
        if (node >= 0) {
            const unsigned long mask = 1ul << node;
            if (syscall(SYS_mbind, p, bytes, MPOL_BIND, &mask, 8*sizeof(mask), 0)) {
                std::perror("mbind");
                munmap(p, bytes);
                throw std::runtime_error("cannot set policy on the weight array");
            }
        }
    }
    ~Region() { munmap(p, bytes); }
    Region(const Region&) = delete;
    Region& operator=(const Region&) = delete;

    void verify(std::size_t count, int expected_node) const {
        const auto page = std::size_t(sysconf(_SC_PAGESIZE));
        std::vector<void*> addresses;
        for (std::size_t i = 0; i < count*sizeof(T); i += page)
            addresses.push_back(reinterpret_cast<unsigned char*>(p)+i);
        std::vector<int> status(addresses.size(), -1);
        if (syscall(SYS_move_pages, 0, addresses.size(), addresses.data(), nullptr,
                    status.data(), 0) < 0)
            throw std::runtime_error("cannot query own pages with move_pages");
        const auto hits = std::count(status.begin(), status.end(), expected_node);
        if (hits != long(status.size())) {
            const auto sample = std::find_if(status.begin(), status.end(), [=](int node) {
                return node != expected_node;
            });
            std::fprintf(stderr, "Expected N%d, found %ld/%zu pages, first other status %d.\n",
                         expected_node, long(hits), status.size(), *sample);
            throw std::runtime_error("weight pages are not all on the requested node");
        }
    }
};

struct Matrix {
    Region<uint8_t> codes;
    Region<float> scales, expanded;
    Matrix(std::size_t n, int node): codes(n/2,node), scales(n/8,node), expanded(n,node) {
        // Exact dyadic operands. Each row's integer numerator is bounded by
        // 5120*7*16*7 < 2^24, so even different reduction trees agree exactly.
        std::mt19937 rng(1701);
        for (std::size_t k = 0; k < n; k += 8) {
            const float s = float(1 + rng()%16) / 512;
            scales.p[k/8] = s;
            for (int j = 0; j < 8; j += 2) {
                const int lo = int(rng()%15), hi = int(rng()%15);
                codes.p[(k+j)/2] = uint8_t(lo | (hi << 4));
                expanded.p[k+j] = (lo-7)*s;
                expanded.p[k+j+1] = (hi-7)*s;
            }
        }
    }
    void verify(std::size_t n, int node) const {
        codes.verify(n/2, node);
        scales.verify(n/8, node);
        expanded.verify(n, node);
    }
};

struct Path { const char* name; Kernel fn; bool packed; };

void bench(const Matrix& storage, int rows, int rounds, int compute, int touch, int cpu_node, int mem_node) {
    const std::size_t n = std::size_t(rows)*K;
    const int passes = int(((1u<<24) + n-1) / n);
    const Weights w{storage.codes.p, storage.scales.p, storage.expanded.p};
    std::vector<float> x(K), y(rows), ref(rows);
    std::mt19937 rng(5120);
    for (auto& v : x) v = (int(rng()%15)-7)/8.0f;
    const std::array<Path,4> paths{{
        {"scalar_fp32", scalar<false>, false}, {"scalar_w4", scalar<true>, true},
        {"simd_fp32", simd<false>, false}, {"simd_w4", simd<true>, true}
    }};
    storage.verify(n, mem_node);
    scalar<false>(w, x.data(), ref.data(), rows);
    const int sequence[4] = {0, 1, 3, 2};
    for (int r = 0; r < rounds; ++r) {
        for (int slot = 0; slot < 4; ++slot) {
            const Path& path = paths[(r+sequence[slot])%4];
            path.fn(w, x.data(), y.data(), rows); // prime this working set
            if (y != ref) throw std::runtime_error("warmup result mismatch");
            const auto a = Clock::now();
            for (int rep = 0; rep < passes; ++rep) {
                path.fn(w, x.data(), y.data(), rows);
                asm volatile("" : : "r"(y.data()) : "memory");  // make stores observable
            }
            const auto b = Clock::now();
            if (y != ref) throw std::runtime_error("kernel result mismatch");
            const double ns = std::chrono::duration<double,std::nano>(b-a).count()/passes;
            std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%zu,%.3f\n", compute, touch, cpu_node,
                        mem_node, rows, K, r+1, slot+1, passes, path.name, path.packed ? n : 4*n, ns);
        }
    }
    storage.verify(n, mem_node);
    std::fflush(stdout);
}
} // namespace

int main(int argc, char** argv) try {
    const std::string_view option = argc == 5 ? argv[4] : "";
    if (argc < 3 || argc > 5 || (!option.empty() && option != "--first-touch" && option != "--zoom"))
        throw std::invalid_argument("usage: w4_lab COMPUTE_CPU TOUCH_CPU [ROUNDS [--first-touch|--zoom]]");
    const int compute = number(argv[1], 0, CPU_SETSIZE-1);
    const int touch = number(argv[2], 0, CPU_SETSIZE-1);
    const int rounds = argc >= 4 ? number(argv[3], 1, 100) : 8;
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("fma"))
        throw std::runtime_error("this optional experiment needs AVX-512F, BW and FMA");
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof allowed, &allowed) || !CPU_ISSET(compute, &allowed) ||
        !CPU_ISSET(touch, &allowed)) throw std::runtime_error("choose two CPUs within the allowed mask");
    const int mem_node = pin(touch);
    if (mem_node < 0 || mem_node >= int(sizeof(unsigned long)*8))
        throw std::runtime_error("lab expects a NUMA node numbered 0..63");
    const Matrix storage(std::size_t(max_rows)*lab::K, option=="--first-touch" ? -1 : mem_node);
    const int cpu_node = pin(compute);
    std::puts("compute_cpu,touch_cpu,cpu_node,weight_node,rows,cols,round,order,passes,kernel,bytes,ns");
    constexpr std::array<int,7> sweep{8,32,512,1536,2304,6912,max_rows};
    constexpr std::array<int,7> zoom{640,768,896,1024,1152,1280,1408};
    for (int rows : (option == "--zoom" ? zoom : sweep))
        bench(storage, rows, rounds, compute, touch, cpu_node, mem_node);
    std::fprintf(stderr, "Verified every output and all weight pages before/after each size. CPU %d N%d, weights N%d.\n",
                 compute, cpu_node, mem_node);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "w4_lab: %s. Discard incomplete data.\n", e.what());
    return 1;
}
