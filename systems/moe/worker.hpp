#pragma once
#include "sample.hpp"
#include <atomic>
#include <chrono>
#include <exception>
#include <thread>
#include <utility>

namespace pr::moe {
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
inline double micros(Time a, Time b) {
    return std::chrono::duration<double,std::micro>(b-a).count();
}

inline void spin() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// One producer, one persistent worker, exactly one request in flight. Release
// publishes the queue entry, acquire publishes completion and any exception.
// The hot loop intentionally occupies one CPU for short latency experiments.
template<class Work> class Worker {
    alignas(64) std::atomic<unsigned> submitted{0};
    alignas(64) std::atomic<unsigned> completed{0};
    alignas(64) unsigned ticket = 0;
    bool pending = false;
    std::exception_ptr error;
    Time started, finished;
    Work job;
    std::thread thread;

    void loop() {
        unsigned last = 0;
        for (;;) {
            unsigned next;
            while ((next = submitted.load(std::memory_order_acquire)) == last) spin();
            if (next == ~0u) return;
            error = {};
            started = Clock::now();
            try { job(); }
            catch (...) { error = std::current_exception(); }
            finished = Clock::now();
            last = next;
            completed.store(last,std::memory_order_release);
        }
    }
public:
    explicit Worker(Work run) : job(std::move(run)) {}
    bool started_thread() const { return thread.joinable(); }
    Worker(const Worker &) = delete;
    ~Worker() {
        if (!thread.joinable()) return;
        if (pending) while (completed.load(std::memory_order_acquire) != ticket) spin();
        submitted.store(~0u,std::memory_order_release);
        thread.join();
    }
    void send() {
        check(!pending && ticket < ~0u - 1, "worker cannot accept request");
        // A stream-only run never sends work. Creating an idle spinner at
        // construction would inherit and compete for the producer's CPU.
        if (!thread.joinable()) thread = std::thread([this]{ loop(); });
        pending = true;
        submitted.store(++ticket,std::memory_order_release);
    }
    std::pair<Time,Time> join() {
        check(pending, "nothing to collect");
        while (completed.load(std::memory_order_acquire) != ticket) spin();
        pending = false;
        if (error) std::rethrow_exception(error);
        return {started,finished};
    }
};
} // namespace pr::moe
