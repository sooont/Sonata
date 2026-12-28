#include "cuda_experts.hpp"
#include <cuda_runtime.h>
#include <new>
#include <string>

namespace pr {
namespace {
void checked(cudaError_t error, const char* op) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(error));
}

struct Weights {
    int rows, cols;
    const float* dense;
    const float* scale;
    const std::uint8_t* packed;
};
struct Table {
    Weights up[E], down[E];
};
struct Packet {
    struct List {
        int expert, count;
        Job jobs[max_slots];
    } list[E];
    float activations[max_slots][D];
};
struct Result { float rows[2*max_slots][D]; };

__device__ __forceinline__ float weight(const Weights& w, int index) {
    if (w.dense) return w.dense[index];
    const int code = (w.packed[index / 2] >> (4 * (index % 2))) & 15;
    return (code - 7) * w.scale[index / 8];
}

// One block owns one nonempty expert. Each thread computes one output
// coordinate for all its jobs, reusing a decoded coefficient across lanes.
__global__ void grouped_moe(Table table, const Packet* batch, Result* out) {
    const auto& list = batch->list[blockIdx.x];
    const auto& up = table.up[list.expert];
    const auto& down = table.down[list.expert];
    const int r = int(threadIdx.x);
    __shared__ float z[max_slots][H];
    if (r < up.rows) {
        float sums[max_slots] = {};
        for (int c=0; c<up.cols; ++c) {
            const float w = weight(up, r*up.cols+c);
            #pragma unroll
            for (int i=0; i<max_slots; ++i) {
                if (i < list.count) sums[i] += w * batch->activations[list.jobs[i].lane][c];
            }
        }
        for (int i=0; i<list.count; ++i) z[i][r] = fmaxf(0.0f, sums[i]);
    }
    __syncthreads();
    if (r < down.rows) {
        float sums[max_slots] = {};
        for (int c=0; c<down.cols; ++c) {
            const float w = weight(down, r*down.cols+c);
            #pragma unroll
            for (int i=0; i<max_slots; ++i)
                if (i < list.count) sums[i] += w * z[i][c];
        }
        for (int i=0; i<list.count; ++i) {
            const auto job = list.jobs[i];
            out->rows[2*job.lane+job.branch][r] = sums[i];
        }
    }
}
static_assert(H <= 64 && D <= 64, "increase block size for wider models");
} // namespace

struct CudaExperts::Impl {
    const Model* model;
    unsigned mask;
    int device = -1;
    cudaStream_t stream = nullptr;
    Packet *input = nullptr, *device_input = nullptr;
    Result *output = nullptr, *device_output = nullptr;
    Table table{};
    void* allocations[4*E]{};
    int count = 0;

    Impl(const Model& m, unsigned bits) : model(&m), mask(bits) {}
    ~Impl() {
        // This executor never outlives its current CUDA device.
        if (stream) cudaStreamSynchronize(stream);
        for (int i=0; i<count; ++i) cudaFree(allocations[i]);
        if (device_input) cudaFree(device_input);
        if (device_output) cudaFree(device_output);
        if (input) cudaFreeHost(input);
        if (output) cudaFreeHost(output);
        if (stream) cudaStreamDestroy(stream);
    }

    template<class T>
    const T* upload(const T* src, int n) {
        if (!src || n <= 0 || count >= 4*E) throw std::invalid_argument("bad weight array");
        T* ptr = nullptr;
        checked(cudaMalloc(&ptr, n*sizeof(T)), "allocating weights");
        allocations[count++] = ptr;
        checked(cudaMemcpy(ptr,src,n*sizeof(T),cudaMemcpyHostToDevice), "uploading weights");
        return ptr;
    }

    template<class View>
    Weights matrix(View v) {
        Weights w{v.rows, v.cols, nullptr, nullptr, nullptr};
        const int n = v.rows * v.cols;
        if (v.fp32) w.dense = upload(v.fp32,n);
        else {
            w.scale = upload(v.scale,n/8);
            w.packed = upload(v.code,n/2);
        }
        return w;
    }

    void init() {
        if (!mask || (mask & ~all_experts)) throw std::invalid_argument("invalid CUDA expert mask");
        checked(cudaGetDevice(&device), "selecting CUDA device");
        checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking), "creating stream");
        checked(cudaMallocHost(&input,sizeof(Packet)), "pinning inputs");
        checked(cudaMallocHost(&output,sizeof(Result)), "pinning outputs");
        new (input) Packet{};
        new (output) Result{};
        checked(cudaMalloc(&device_input,sizeof(Packet)), "allocating inputs");
        checked(cudaMalloc(&device_output,sizeof(Result)), "allocating outputs");
        checked(cudaMemsetAsync(device_output,0,sizeof(Result),stream), "initializing outputs");
        for (int e=0;e<E;++e) {
            if (!(mask & (1u << e))) continue;
            table.up[e]=matrix(model->up[e].view());
            table.down[e]=matrix(model->down[e].view());
            if (table.up[e].cols != D || table.down[e].rows != D ||
                table.up[e].rows != table.down[e].cols)
                throw std::invalid_argument("incompatible expert");
        }
        checked(cudaStreamSynchronize(stream), "initializing device");
    }

    void execute(const Model& m, const Dispatch& d, Branches& out) {
        if (&m != model) throw std::invalid_argument("CUDA weights belong to a different model");
        int current = -1;
        checked(cudaGetDevice(&current), "checking CUDA device");
        if (current != device) throw std::runtime_error("CUDA device changed");
        int groups = 0;
        for (int e=0; e<E; ++e) {
            const auto& g=d.groups[e];
            if (!(mask & (1u << e)) || !g.count) continue;
            auto& list=input->list[groups++];
            list.expert=e;
            list.count=g.count;
            for (int i=0; i<g.count; ++i) {
                list.jobs[i]=g.jobs[i];
                const int lane=g.jobs[i].lane;
                const auto& a=d.rows[lane].input.activation;
                std::copy(a.begin(),a.end(),input->activations[lane]);
            }
        }
        if (!groups) {
            cpu_experts(m,d,out);
            return;
        }
        try {
            checked(cudaMemcpyAsync(device_input,input,sizeof(Packet),cudaMemcpyHostToDevice,stream),
                    "copying activations");
            grouped_moe<<<groups,64,0,stream>>>(table,device_input,device_output);
            checked(cudaGetLastError(), "launching experts");
            checked(cudaMemcpyAsync(output,device_output,sizeof(Result),cudaMemcpyDeviceToHost,stream),
                    "copying branches");
            cpu_experts(m,d,out,all_experts^mask);
            checked(cudaStreamSynchronize(stream), "waiting for CUDA");
        } catch (...) {
            cudaStreamSynchronize(stream);
            throw;
        }
        for (int e=0; e<groups; ++e) {
            const auto& list=input->list[e];
            for (int i=0;i<list.count;++i) {
                const auto j=list.jobs[i];
                const auto src=output->rows[2*j.lane+j.branch];
                std::copy_n(src,D,out[j.lane][j.branch].begin());
            }
        }
    }
};

CudaExperts::CudaExperts(const Model& m, unsigned mask) : p(std::make_unique<Impl>(m, mask)) {
    p->init();
}
CudaExperts::~CudaExperts() = default;
void CudaExperts::operator()(const Model& m, const Dispatch& d, Branches& out) {
    p->execute(m,d,out);
}
} // namespace pr
