#pragma once
#include "graph.hpp"
#include "worker.hpp"
#include <cuda_runtime_api.h>
#include <sched.h>
#include <cstring>
#include <iomanip>
#include <random>
#include <tuple>
#include <sstream>

cudaError_t merge_on_device(cudaStream_t, float *, const float *, const float *,
                            const float *, const int32_t *, int, int, int);

namespace pr::moe {
inline void cuda_ok(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void pin(int cpu) {
    check(cpu >= 0 && cpu < CPU_SETSIZE, "invalid worker core");
    cpu_set_t set;
    CPU_ZERO(&set); CPU_SET(cpu,&set);
    check(sched_setaffinity(0,sizeof(set),&set) == 0, "worker pinning");
}
template<class T, bool pinned = false> class Memory {
    T *data = nullptr;
public:
    explicit Memory(std::size_t n) {
        if (pinned) cuda_ok(cudaMallocHost(reinterpret_cast<void **>(&data),n*sizeof(T)));
        else cuda_ok(cudaMalloc(reinterpret_cast<void **>(&data),n*sizeof(T)));
    }
    Memory(const Memory &) = delete;
    ~Memory() {
        if (pinned) cudaFreeHost(data);
        else cudaFree(data);
    }
    T *get() const {return data;}
};

// Hold only the CPU graph's input, output and intervening scratch pages
// registered for the graph lifetime. Expert matrices are outside this span.
class Registration {
    void *base = nullptr;
    void *mapped = nullptr;
public:
    Registration() = default;
    Registration(const Registration &) = delete;
    void attach(const Graph &host) {
        if (base) return;
        const auto first = reinterpret_cast<uintptr_t>(host.x->data);
        const auto ids = reinterpret_cast<uintptr_t>(host.ids->data);
        const auto result = reinterpret_cast<uintptr_t>(host.out->data);
        check(ids == first+ggml_nbytes(host.x) && result >= ids+ggml_nbytes(host.ids),
              "direct transfers need adjacent CPU activation and ID buffers");
        const auto size = result+ggml_nbytes(host.out)-first;
        check(size <= (16u<<20), "CPU scratch region too large");
        cuda_ok(cudaHostRegister(host.x->data,size,cudaHostRegisterMapped));
        base = host.x->data;
        cuda_ok(cudaHostGetDevicePointer(&mapped,base,0));
    }
    float *output(const Graph &host) const {
        const auto offset = reinterpret_cast<uintptr_t>(host.out->data)-reinterpret_cast<uintptr_t>(base);
        return reinterpret_cast<float *>(reinterpret_cast<uintptr_t>(mapped)+offset);
    }
    ~Registration() { if (base) cudaHostUnregister(base); }
};

enum class ReturnPath { dense, packed, direct, spans, mapped };
inline const char *name(ReturnPath v) {
    switch (v) {
        case ReturnPath::dense:  return "dense";  // CPU copy of all rows, then DMA
        case ReturnPath::packed: return "packed"; // CPU compacts misses, then DMA
        case ReturnPath::direct: return "direct"; // direct DMA of full CPU tensor
        case ReturnPath::spans:  return "spans";  // DMA contiguous runs of misses
        case ReturnPath::mapped: return "mapped"; // device reads mapped host rows
    }
    return "unknown";
}
inline bool direct_input(ReturnPath path) {
    return path != ReturnPath::dense && path != ReturnPath::packed;
}

class Staging {
    const Sample &s;
    Graph &cpu, &gpu;
    std::size_t input_size, route_size;
    Memory<char,true> request;
    Memory<float,true> reply;
    Memory<char> source;
    Memory<float> device_reply, output, scores;
    Memory<int32_t> offsets, compact_offsets;
    Registration pages;
    ReturnPath path = ReturnPath::dense;
    cudaStream_t stream = nullptr;
public:
    Staging(const Sample &sample, Graph &host, Graph &card)
        : s(sample), cpu(host), gpu(card),
          input_size(ggml_nbytes(cpu.x)), route_size(ggml_nbytes(cpu.ids)),
          request(input_size+route_size), reply(s.branches.size()),
          source(input_size+route_size), device_reply(s.branches.size()),
          output(s.x.size()), scores(s.scores.size()), offsets(s.rows()), compact_offsets(s.rows()) {
        cuda_ok(cudaMemcpy(source.get(),gpu.x->data,input_size,cudaMemcpyDeviceToDevice));
        cuda_ok(cudaMemcpy(scores.get(),s.scores.data(),route_size,cudaMemcpyHostToDevice));
        cuda_ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Staging() { cudaStreamDestroy(stream); }
    void select(ReturnPath value) { path = value; }
    void prepare(const Partition &p, const Partition &compact, bool direct) {
        if (direct) pages.attach(cpu);
        gpu.set_ids(p.gpu);
        cuda_ok(cudaMemcpy(source.get()+input_size,p.cpu.data(),route_size,cudaMemcpyHostToDevice));
        cuda_ok(cudaMemcpy(offsets.get(),p.offsets.data(),route_size,cudaMemcpyHostToDevice));
        cuda_ok(cudaMemcpy(compact_offsets.get(),compact.offsets.data(),route_size,cudaMemcpyHostToDevice));
        cuda_ok(cudaDeviceSynchronize());
    }
    void dispatch() {
        void *dst = direct_input(path) ? cpu.x->data : request.get();
        cuda_ok(cudaMemcpyAsync(dst,source.get(),input_size+route_size,
                                cudaMemcpyDeviceToHost,stream));
    }
    void collect_input() {
        cuda_ok(cudaStreamSynchronize(stream));
        if (direct_input(path)) return;
        std::memcpy(cpu.x->data,request.get(),input_size);
        std::memcpy(cpu.ids->data,request.get()+input_size,route_size);
    }
    void return_rows(const Partition &p) {
        const auto *out = static_cast<float *>(cpu.out->data);
        if (path == ReturnPath::mapped) return;
        if (path == ReturnPath::direct) {
            cuda_ok(cudaMemcpyAsync(device_reply.get(),out,ggml_nbytes(cpu.out),
                                    cudaMemcpyHostToDevice,stream));
            return;
        }
        if (path == ReturnPath::spans) {
            for (std::size_t j = 0; j < p.host_rows.size();) {
                const int first = p.host_rows[j++];
                int end = first+1;
                while (j < p.host_rows.size() && p.host_rows[j] == end) { ++j; ++end; }
                cuda_ok(cudaMemcpyAsync(device_reply.get()+first*s.dim,out+first*s.dim,
                                       (end-first)*s.dim*sizeof(float),cudaMemcpyHostToDevice,stream));
            }
            return;
        }
        if (p.packed) {
            int i = 0;
            for (int row : p.host_rows) {
                std::memcpy(reply.get()+i*s.dim,out+row*s.dim,s.dim*sizeof(float));
                ++i;
            }
        } else std::memcpy(reply.get(),out,ggml_nbytes(cpu.out));
        cuda_ok(cudaMemcpyAsync(device_reply.get(),reply.get(),p.replies()*s.dim*sizeof(float),
                                cudaMemcpyHostToDevice,stream));
    }
    void reduce() {
        auto *reply_gpu = path == ReturnPath::mapped ? pages.output(cpu) : device_reply.get();
        auto *map = path == ReturnPath::packed ? compact_offsets.get() : offsets.get();
        cuda_ok(merge_on_device(stream,output.get(),static_cast<float *>(gpu.out->data),
                                reply_gpu,scores.get(),map,s.dim,s.k,s.batch));
        cuda_ok(cudaStreamSynchronize(stream));
    }
    std::vector<float> read() const {
        std::vector<float> r(s.x.size());
        cuda_ok(cudaMemcpy(r.data(),output.get(),input_size,cudaMemcpyDeviceToHost));
        return r;
    }
};

enum class Mode { serial, overlap, stream };
const char *name(Mode m) {
    if (m == Mode::serial) return "serial";
    if (m == Mode::overlap) return "overlap";
    return "stream";
}
struct Metrics {
    int64_t start_ns = 0;
    double elapsed = 0, input = 0, cpu = 0, reply = 0, gpu = 0, both = 0,
           join = 0, finish = 0, submit = 0, host_start = 0, card_start = 0;
};

// Only the producer mutates the next plan. Both branches and the reduction
// finish before ownership of their buffers returns to that producer.
template<class W, class Host>
Metrics execute(Mode mode, const Partition &p, Staging &io, Host &cpu, Graph &gpu, W &worker) {
    Metrics m;
    const bool card = p.on_gpu(), host = p.on_host();
    const auto start = Clock::now();
    Time c0 = start, c1 = start, g0 = start, g1 = start;
    if (host) io.dispatch();
    if (host && mode == Mode::serial) {
        io.collect_input();
        m.input = micros(start,Clock::now());
    }
    if (card) {
        const auto begin = Clock::now();
        if (mode == Mode::stream) gpu.submit();
        else worker.send();
        m.submit = micros(begin,Clock::now());
        if (mode == Mode::serial) std::tie(g0,g1) = worker.join();
    }
    if (host) {
        const auto a = Clock::now();
        if (mode != Mode::serial) io.collect_input();
        c0 = Clock::now();
        if (mode != Mode::serial) m.input = micros(a,c0);
        cpu.run();
        c1 = Clock::now();
        io.return_rows(p);
        m.reply = micros(c1,Clock::now());
        m.cpu = micros(c0,c1);
        m.host_start = micros(start,c0);
    }
    const auto wait = Clock::now();
    if (card && mode != Mode::serial) {
        if (mode == Mode::stream) gpu.wait();
        else std::tie(g0,g1) = worker.join();
    }
    const auto tail = Clock::now();
    io.reduce();
    const auto end = Clock::now();
    if (card && mode != Mode::stream) {
        m.gpu = micros(g0,g1);
        m.card_start = micros(start,g0);
        m.both = std::max(0.,micros(std::max(g0,c0),std::min(g1,c1)));
    } else if (card) m.gpu = m.both = m.card_start = -1;
    m.start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(start.time_since_epoch()).count();
    m.elapsed = micros(start,end);
    m.join = micros(wait,tail);
    m.finish = micros(tail,end);
    return m;
}


} // namespace pr::moe
