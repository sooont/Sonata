// Independent arithmetic check of the actual server kernel. No model needed.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include "../kernels/pr_join_kernel.cuh"

static void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int main() try {
    constexpr int width = 5120, max_rows = 48;
    constexpr size_t n = max_rows*width;
    std::mt19937 gen(2951);
    std::uniform_real_distribution<float> feature(-3.f,3.f), score(0.f,1.f);
    float *raw, *reply, *host, *device_scores, *result;
    int32_t *device_ids, *device_count;
    checked(cudaMalloc(&raw,n*sizeof(float)));
    checked(cudaHostAlloc(&host,n*sizeof(float),cudaHostAllocMapped));
    checked(cudaHostGetDevicePointer(&reply,host,0));
    checked(cudaMalloc(&device_scores,max_rows*sizeof(float)));
    checked(cudaMalloc(&result,n/6*sizeof(float)));
    checked(cudaMalloc(&device_ids,max_rows*sizeof(int32_t)));
    checked(cudaMalloc(&device_count,sizeof(int32_t)));
    std::vector<float> x(n), weights(max_rows), expected(n/6), observed(n/6);
    std::vector<int32_t> ids(max_rows);
    int runs = 0, values = 0, sensitive = 0;
    for (int batch : {1,2,3,4,5,6,7,8}) for (int turn = 0; turn < 32; ++turn) {
        const int rows = batch*6;
        int32_t count = 0;
        for (int r = 0; r < rows; ++r) {
            const bool miss = turn == 1 || (turn > 1 && (gen()&1));
            ids[r] = miss ? int(gen()%384) : -1;
            count += miss;
            weights[r] = score(gen);
            for (int j = 0; j < width; ++j) {
                const int p = r*width+j;
                x[p] = feature(gen);
                host[p] = miss ? feature(gen) : std::numeric_limits<float>::quiet_NaN();
                const float v = miss ? x[p]+host[p] : x[p];
                volatile float product = v*weights[r];
                auto &acc = expected[r/6*width+j];
                if (r%6) {
                    const float fused = std::fma(v,weights[r],acc);
                    sensitive += fused != acc+product;
                    acc = fused;
                } else {
                    acc = product;
                }
            }
        }
        // A zero count must also ignore stale positive IDs.
        if (!count) std::fill(ids.begin(),ids.end(),123);
        checked(cudaMemcpy(raw,x.data(),rows*width*sizeof(float),cudaMemcpyHostToDevice));
        checked(cudaMemcpy(device_scores,weights.data(),rows*sizeof(float),cudaMemcpyHostToDevice));
        checked(cudaMemcpy(device_ids,ids.data(),rows*sizeof(int32_t),cudaMemcpyHostToDevice));
        checked(cudaMemcpy(device_count,&count,sizeof(count),cudaMemcpyHostToDevice));
        pr_join_kernel<<<dim3(width/128,batch),128>>>(raw,device_count,device_ids,reply,device_scores,result);
        checked(cudaGetLastError());
        checked(cudaMemcpy(observed.data(),result,width*batch*sizeof(float),cudaMemcpyDeviceToHost));
        if (std::memcmp(observed.data(),expected.data(),width*batch*sizeof(float)))
            throw std::runtime_error("ordered top-6 output mismatch");
        values += width*batch;
        ++runs;
    }
    if (!sensitive) throw std::runtime_error("no case detects double rounding");
    std::cout << "CUDA join graphs=" << runs << " compared=" << values
              << " bitwise_equal=yes sensitive_terms=" << sensitive << "\n";
    checked(cudaFree(device_count));
    checked(cudaFree(device_ids));
    checked(cudaFree(result));
    checked(cudaFree(device_scores));
    checked(cudaFreeHost(host));
    checked(cudaFree(raw));
} catch (const std::exception &e) {
    std::cerr << "pr_join_test: " << e.what() << "\n";
    return 1;
}
