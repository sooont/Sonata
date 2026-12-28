#pragma once
// Optional experimental control for paired runs. The launcher passes two
// descriptors for the same newly created, zero-filled, 4096-byte memory file.
// No barrier or cross-GPU dependency is part of the inference algorithm.
#include "worker.hpp"
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace pr::moe {
class PairStart {
    uint64_t *counters = nullptr;
    uint64_t seq = 0;
    int lane = 0;
    static int number(const char *s) {
        check(s && *s, "missing pairing parameter");
        char *end = nullptr;
        errno = 0;
        auto value = std::strtol(s,&end,10);
        check(!errno && !*end && value >= 0 && value <= INT_MAX, "bad pairing parameter");
        return static_cast<int>(value);
    }
public:
    PairStart() {
        const char *f = std::getenv("PR_PAIR_FD");
        if (!f) return;
        const int fd = number(f);
        lane = number(std::getenv("PR_PAIR_LANE"));
        struct stat st {};
        check(fd > 2 && lane < 2 && !fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_size == 4096,
              "invalid paired run descriptor");
        auto *p = mmap(nullptr,4096,PROT_READ | PROT_WRITE,MAP_SHARED,fd,0);
        check(p != MAP_FAILED, "cannot map start counters");
        counters = static_cast<uint64_t *>(p);
    }
    PairStart(const PairStart &) = delete;
    ~PairStart() { if (counters) munmap(counters,4096); }
    bool active() const { return counters != nullptr; }
    void wait() {
        static_assert(__atomic_always_lock_free(sizeof(uint64_t),nullptr), "requires lock-free u64");
        if (!counters) return;
        const auto timeout = Clock::now()+std::chrono::seconds(20);
        __atomic_store_n(counters+lane*8,++seq,__ATOMIC_RELEASE);
        unsigned spins = 0;
        while (__atomic_load_n(counters+(1-lane)*8,__ATOMIC_ACQUIRE) < seq) {
            if (++spins % 8192 == 0) check(Clock::now() < timeout,"paired launch timeout");
            spin();
        }
    }
};
} // namespace pr::moe
