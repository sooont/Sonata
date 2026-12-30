// Copyright (c) Sonata contributors. MIT license.
// Mixtral BF16 checkpoint rows, FP32 activations and accumulation.
#include <algorithm>
#include <cstdint>
#include <cstring>
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

namespace {
#if defined(__AVX512F__)
constexpr int width = 16;
using Vec = __m512;
inline Vec expand(const uint16_t* p) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
}
inline Vec fma(Vec w, const float* a, Vec y) {
    return _mm512_fmadd_ps(w, _mm512_loadu_ps(a), y);
}
inline float collapse(Vec v) { return _mm512_reduce_add_ps(v); }
#elif defined(__AVX2__) && defined(__FMA__)
constexpr int width = 8;
using Vec = __m256;
inline Vec expand(const uint16_t* p) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}
inline Vec fma(Vec w, const float* a, Vec y) {
    return _mm256_fmadd_ps(w, _mm256_loadu_ps(a), y);
}
inline float collapse(Vec v) {
    const __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 pair = _mm_add_ps(sum, _mm_movehl_ps(sum,sum));
    return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair,pair,1)));
}
#else
constexpr int width = 1;
using Vec = float;
inline Vec expand(const uint16_t* p) {
    const uint32_t bits = uint32_t(*p) << 16;
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}
inline Vec fma(Vec w, const float* a, Vec y) { return w * *a + y; }
inline float collapse(Vec v) { return v; }
#endif

// Each read of a weight vector is shared by all rows in the tile. Independent
// accumulators break the long dependency chain in single-token decode.
template<int batch, int unroll>
void project(const float* x, const uint16_t* w, float* y, int tiles,
             int n, int k, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t job=0; job<int64_t(tiles)*n; ++job) {
        const int64_t row = job%n;
        const int64_t start = job/n * batch;
        const uint16_t* r = w + row*k;
        Vec sums[batch][unroll] = {};
        int64_t i=0;
        for (; i+unroll*width <= k; i+=unroll*width)
            for (int u=0;u<unroll;++u) {
                const int64_t offset = i+u*width;
                const Vec data = expand(r+offset);
                for (int b=0;b<batch;++b)
                    sums[b][u] = fma(data, x+(start+b)*k+offset, sums[b][u]);
            }
        for (;i<k;i+=width) {
            const Vec data = expand(r+i);
            for (int b=0;b<batch;++b)
                sums[b][0] = fma(data, x+(start+b)*k+i, sums[b][0]);
        }
        for (int b=0;b<batch;++b) {
            Vec sum=sums[b][0];
            for (int j=1;j<unroll;++j) sum+=sums[b][j];
            y[(start+b)*n+row] = collapse(sum);
        }
    }
}
}

extern "C" int sonata_bf16(const float* x, const uint16_t* w, float* y,
                           int m, int n, int k, int threads) {
    if (!x || !w || !y || m<1 || n<1 || k<1 || k%width || threads<1) return 1;
    // Keep the summation order independent of batch and dynamic expert routing.
    constexpr int batch = width==16 ? 4 : 2;
    if (m >= batch) {
        project<batch,4>(x,w,y,m/batch,n,k,threads);
        const int64_t used=m-m%batch;
        x+=used*k;
        y+=used*n;
        m%=batch;
    }
    if (m>=2) {
        project<2,4>(x,w,y,1,n,k,threads);
        x+=2LL*k;
        y+=2LL*n;
        m-=2;
    }
    if (m) project<1,4>(x,w,y,1,n,k,threads);
    return 0;
}

extern "C" int sonata_bf16_width() { return width; }
