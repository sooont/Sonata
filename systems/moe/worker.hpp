#pragma once
#include "sample.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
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
// The benchmark spins. A live worker parks between requests so that prefill
// and other processes can use its core.
template<class Work> class Worker {
    alignas(64) std::atomic<unsigned> submitted{0};
    alignas(64) std::atomic<unsigned> completed{0};
    alignas(64) unsigned ticket = 0;
    bool pending = false;
    std::exception_ptr error;
    Time started, finished;
    Work job;
    std::thread thread;
    const unsigned idle_us;
    std::mutex mutex;
    std::condition_variable event;
    std::atomic<bool> sleeping{false};

    void publish(unsigned value) {
        if (!idle_us) {
            submitted.store(value,std::memory_order_release);
            return;
        }
        // SC pairs with the arm + recheck below. Either the waiter observes
        // the new ticket or the producer takes the mutex before notifying.
        submitted.store(value,std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lock(mutex);
            event.notify_one();
        }
    }

    unsigned take(unsigned last) {
        unsigned next;
        for (unsigned i = 0; (next = submitted.load(std::memory_order_acquire)) == last; ++i) {
            spin();
            if (!idle_us || i % 512 != 511 || Clock::now() - finished < std::chrono::microseconds(idle_us))
                continue;
            std::unique_lock<std::mutex> lock(mutex);
            sleeping.store(true,std::memory_order_seq_cst);
            event.wait(lock,[&] { return submitted.load(std::memory_order_seq_cst) != last; });
            sleeping.store(false,std::memory_order_seq_cst);
        }
        return next;
    }

    void loop() {
        unsigned last = 0;
        for (;;) {
            const unsigned next = take(last);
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
    explicit Worker(Work run, unsigned park_after_us = 0) : job(std::move(run)), idle_us(park_after_us) {}
    bool started_thread() const { return thread.joinable(); }
    Worker(const Worker &) = delete;
    ~Worker() {
        if (!thread.joinable()) return;
        if (pending) while (completed.load(std::memory_order_acquire) != ticket) spin();
        publish(~0u);
        thread.join();
    }
    void send() {
        if (pending) throw std::runtime_error("worker cannot accept request");
        // A stream-only run never sends work. Creating an idle spinner at
        // construction would inherit and compete for the producer's CPU.
        if (!thread.joinable()) thread = std::thread([this]{ loop(); });
        pending = true;
        // The consumer compares with the preceding ticket only. Skip the
        // reserved shutdown value even for a long-lived model server.
        if (++ticket == ~0u) ticket = 0;
        publish(ticket);
    }
    std::pair<Time,Time> join() {
        if (!pending) throw std::runtime_error("nothing to collect");
        while (completed.load(std::memory_order_acquire) != ticket) spin();
        pending = false;
        if (error) std::rethrow_exception(error);
        return {started,finished};
    }
};
} // namespace pr::moe
