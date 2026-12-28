#pragma once
// Linux-only microbenchmarks. Use a separate process from the inference server.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace prbench {
using Clock = std::chrono::steady_clock;
using Stamp = Clock::time_point;
using Bytes = unsigned char;
constexpr std::size_t MiB = 1u<<20;
constexpr std::size_t max_bytes = 16*MiB;

inline void must(bool yes, const char* message) {
    if (!yes) { std::fprintf(stderr,"measurement failed: %s\n",message); std::exit(2); }
}
inline int number(const char* text, int limit = CPU_SETSIZE-1) {
    char* end=nullptr;
    long v=std::strtol(text,&end,10);
    must(*text && end && !*end && v>=0 && v<=limit,"bad integer");
    return int(v);
}
inline void pin(int cpu) {
    must(cpu>=0 && cpu<CPU_SETSIZE,"CPU outside cpu_set_t");
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu,&set);
    must(sched_setaffinity(0,sizeof(set),&set)==0 && sched_getcpu()==cpu,"CPU pinning");
}
inline int get_node(int cpu) {
    for (int i=0;i<1024;++i) {
        const std::string path="/sys/devices/system/cpu/cpu"+std::to_string(cpu)+"/node"+std::to_string(i);
        if (access(path.c_str(),F_OK)==0) return i;
    }
    must(false,"cannot resolve NUMA node");
    return -1;
}
inline std::string l3(int cpu) {
    std::ifstream f("/sys/devices/system/cpu/cpu"+std::to_string(cpu)+"/cache/index3/shared_cpu_list");
    std::string s;
    must(bool(f>>s),"cannot read shared L3 group");
    return s;
}
inline double elapsed_us(Stamp a, Stamp b) {
    return std::chrono::duration<double,std::micro>(b-a).count();
}
inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Guard pages keep the anonymous mapping separate in /proc/self/numa_maps.
// Touch it on the intended socket before pinning for DMA. Never relabel a
// measurement when the kernel actually backed it with remote pages.
class Host {
    Bytes* raw;
    std::size_t page;
    int expected;
public:
    Bytes* ptr;
    std::size_t size;
    Host(int cpu, std::size_t n) {
        pin(cpu);
        expected=get_node(cpu);
        page=std::size_t(sysconf(_SC_PAGESIZE));
        size=(n+page-1)/page*page;
        raw=static_cast<Bytes*>(mmap(nullptr,size+2*page,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        must(raw!=MAP_FAILED,"mmap");
        ptr=raw+page;
        must(mprotect(ptr,size,PROT_READ|PROT_WRITE)==0,"mprotect");
        must(madvise(ptr,size,MADV_NOHUGEPAGE)==0,"transparent huge page policy");
        std::memset(ptr,0,size);
        verify();
    }
    Host(const Host&) = delete;
    Host& operator=(const Host&) = delete;
    ~Host() { munmap(raw,size+2*page); }
    void verify() const {
        std::ifstream f("/proc/self/numa_maps");
        const auto prefix="N"+std::to_string(expected)+"=";
        for (std::string s;std::getline(f,s);) {
            std::istringstream line(s);
            std::uintptr_t addr=0;
            line>>std::hex>>addr;
            if (addr!=reinterpret_cast<std::uintptr_t>(ptr)) continue;
            for (std::string field;line>>field;) {
                if (field.rfind(prefix,0)==0) {
                    must(std::stoull(field.substr(prefix.size()))==size/page,"unexpected NUMA placement");
                    return;
                }
            }
        }
        must(false,"NUMA map missing or node differs");
    }
};
inline void pattern(Host& mem) {
    for (std::size_t i=0;i<mem.size;++i) mem.ptr[i]=Bytes(37*i+(i>>9)+(i>>22)+17);
}

inline void heading() {
    std::puts("round,op,src,dst,host_node,bytes,reply_bytes,samples,min_us,p50_us,p95_us,p99_us,payload_GBs");
}
inline void report(int round, const char* op, const std::string& src, const std::string& dst, int host,
                   std::size_t n, std::size_t reply, std::vector<double> values) {
    std::sort(values.begin(),values.end());
    must(!values.empty() && values.front()>=0,"invalid sample");
    auto q=[&](std::size_t p) {return values[(values.size()*p+99)/100-1];};
    must(q(50)>0,"measurement below timer resolution");
    std::printf("%d,%s,%s,%s,%d,%zu,%zu,%zu,%.6f,%.6f,%.6f,%.6f,%.6f\n",round,op,
        src.c_str(),dst.c_str(),host,n,reply,values.size(),values.front(),
        q(50),q(95),q(99),double(n+reply)/1000.0/q(50));
    std::fflush(stdout);
}
inline std::vector<std::size_t> sizes(int round) {
    std::vector<std::size_t> bytes{48,20480,40960,81920,245760,1034240,7741440,10229760,max_bytes};
    if (round&1) std::reverse(bytes.begin(),bytes.end());
    return bytes;
}
template<class Op> std::vector<double> measure(int count, Op transfer) {
    for (int i=0;i<12;++i) transfer(i);
    std::vector<double> samples(count);
    for (int i=0;i<count;++i) {
        auto a=Clock::now();
        transfer(i);
        auto b=Clock::now();
        samples[i]=elapsed_us(a,b);
    }
    return samples;
}
inline int reps(std::size_t n) {return n>=4*MiB ? 41 : n>=MiB/2 ? 101 : 201;}
inline std::string cpu_name(int c) {return "cpu"+std::to_string(get_node(c));}
} // namespace prbench
