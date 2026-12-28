#include <cuda_runtime.h>
#include <cstdint>

// A warp reads adjacent columns of each selected row. Accumulate in rank
// order irrespective of completion order, using exactly one writer per value.
static __global__ void merge_rows(float *dst, const float *device, const float *host,
                                  const float *scores, const int32_t *offset,
                                  int width, int k) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = blockIdx.y;
    if (col >= width) return;
    float sum = 0;
    for (int rank = 0; rank < k; ++rank) {
        const int row = token * k + rank;
        const int idx = offset[row];
        const float v = idx < 0 ? device[row * width + col] : host[idx * width + col];
        sum += scores[row] * v;
    }
    dst[token * width + col] = sum;
}

cudaError_t merge_on_device(cudaStream_t stream, float *dst, const float *device,
                            const float *host, const float *scores, const int32_t *offset,
                            int width, int k, int batch) {
    merge_rows<<<dim3((width+255)/256,batch),256,0,stream>>>(
        dst,device,host,scores,offset,width,k);
    return cudaGetLastError();
}
