#pragma once
#include <cmath>
#ifdef __CUDACC__
#define PR_HOST_DEVICE __host__ __device__
#else
#define PR_HOST_DEVICE
#endif

// A common evaluation order on CPU and CUDA matters here. A 1 ulp
// discrepancy in tanhf can move many values across Q8 bin boundaries.
// Evaluate the [7/6] Pade approximation on [0, 2.5], then double twice.
// Every multiply-add uses one rounding. Build without fast-math.
PR_HOST_DEVICE inline float pr_square(float h) {
    float x = h > 0 ? (h < 160.f ? h * (1.f / 64.f) : 2.5f) : 0.f;
    const float u = x * x;
    const float p = fmaf(u, fmaf(u, u + 378.f, 17325.f), 135135.f);
    const float q = fmaf(u, fmaf(u, fmaf(u, 28.f, 3150.f), 62370.f), 135135.f);
    float y = (x * p) / q;
    y = (y + y) / fmaf(y, y, 1.f);
    y = (y + y) / fmaf(y, y, 1.f);
    y *= 16.f;
    return y * y;
}
#undef PR_HOST_DEVICE
