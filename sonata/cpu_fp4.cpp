// Copyright (c) Sonata contributors. MIT license.
// Direct matrix-vector products on the published NVFP4 and MXFP4 layouts.
#include <algorithm>
#include <cmath>
#include <cstdint>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {
constexpr float code[16] = {
    0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};

template<int group, int batch>
int multiply(const float* x, const uint8_t* q, const uint8_t* scales,
             const float* factors, float* y, int m, int n, int k, int threads) {
    int bad = 0;
    const int tiles = m / batch;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(|:bad)
    for (int64_t t = 0; t < int64_t(tiles) * n; ++t) {
        const int64_t row = t % n;
        const int64_t input = t / n * batch;
        const uint8_t* packed = q + row * (k/2);
        const uint8_t* s = scales + row * (k/group);
#if defined(__AVX512F__)
        __m512 sum[batch] = {};
        const __m512 lut = _mm512_loadu_ps(code);
#else
        float sum[batch] = {};
#endif
        for (int g = 0; g < k/group; ++g) {
            const int e = s[g];
            bad |= (group == 32 ? e == 255 : (e >= 127 && e != 128));
            const float factor = factors[e];
            for (int i = g*group; i < (g+1)*group; i += 16) {
#if defined(__AVX512F__)
                // VPERMPS uses only the four low bits. Interleave each
                // packed byte with its high half to feed 16 table lookups.
                const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(packed + i/2));
                const __m128i pairs = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes,4));
                const __m512 v = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(pairs), lut);
                const __m512 w = _mm512_mul_ps(v, _mm512_set1_ps(factor));
                for (int b = 0; b < batch; ++b) {
                    const __m512 a = _mm512_loadu_ps(x + (input+b)*k + i);
                    sum[b] = _mm512_fmadd_ps(w, a, sum[b]);
                }
#else
                for (int j = 0; j < 16; ++j) {
                    const int ix = (packed[(i+j)/2] >> (4*(j%2))) & 15;
                    const float w = code[ix] * factor;
                    for (int b = 0; b < batch; ++b)
                        sum[b] += w * x[(input+b)*k + i+j];
                }
#endif
            }
        }
        for (int b = 0; b < batch; ++b) {
#if defined(__AVX512F__)
            y[(input+b)*n + row] = _mm512_reduce_add_ps(sum[b]);
#else
            y[(input+b)*n + row] = sum[b];
#endif
        }
    }
    return bad;
}

template<int group>
int run(const float* x, const uint8_t* q, const uint8_t* scales, float global,
        float* y, int m, int n, int k, int threads) {
    float factors[256] = {};
    if constexpr (group == 32) {
        for (int i=0; i<255; ++i) factors[i] = std::ldexp(1.f, i-127);
    } else {
        if (!(global > 0.f) || !std::isfinite(global)) return 1;
        for (int i=0; i<127; ++i) {
            const int exp = i/8, fraction = i%8;
            factors[i] = std::ldexp(float((exp ? 8 : 0) + fraction), exp ? exp-10 : -9) / global;
        }
    }
    int bad = 0;
    if (m >= 4) {
        bad |= multiply<group,4>(x,q,scales,factors,y,m,n,k,threads);
        const int64_t completed = m - m%4;
        x += completed*k;
        y += completed*n;
        m %= 4;
    }
    if (m) bad |= multiply<group,1>(x,q,scales,factors,y,m,n,k,threads);
    return bad;
}
}

extern "C" int sonata_fp4(const float* x, const uint8_t* q, const uint8_t* scales,
                          float global, float* y, int m, int n, int k, int threads, int group) {
    if (!x || !q || !scales || !y || m < 1 || n < 1 || k < 1 ||
        threads < 1 || (group != 16 && group != 32) || k % group != 0) return 2;
    if (group == 32) return run<32>(x,q,scales,global,y,m,n,k,threads);
    return run<16>(x,q,scales,global,y,m,n,k,threads);
}

extern "C" int sonata_vector_width() {
#if defined(__AVX512F__)
    return 16;
#else
    return 1;
#endif
}
