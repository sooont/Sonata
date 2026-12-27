#pragma once
// Linux x86-64, GCC. W4 layout matches Projection's in-memory representation.
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace lab {
constexpr int K = 5120;
static_assert(K % 64 == 0);

struct Weights {
    const uint8_t* codes;  // two offset codes per byte, low nibble first
    const float* scales;   // one float (expanded from binary16) per 8 weights
    const float* expanded;
};

using Kernel = void (*)(Weights, const float*, float*, int);

// Keep the simple loops as a reference. Compile with automatic vectorization off.
template<bool packed>
__attribute__((noinline)) void scalar(Weights w, const float* x, float* y, int rows) {
    for (int r = 0; r < rows; ++r) {
        const std::size_t base = std::size_t(r) * K;
        float acc = 0;
        if constexpr (packed) {
            for (int c = 0; c < K; c += 8) {
                const float scale = w.scales[(base+c)/8];
                for (int j = 0; j < 8; j += 2) {
                    const int pair = w.codes[(base+c+j)/2];
                    acc += ((pair & 15) - 7) * scale * x[c+j];
                    acc += ((pair >> 4) - 7) * scale * x[c+j+1];
                }
            }
        } else {
            for (int c = 0; c < K; ++c) acc += w.expanded[base+c] * x[c];
        }
        y[r] = acc;
    }
}

#define LAB_ISA __attribute__((target("avx512f,avx512bw,fma")))

// A 128-bit quarter holds 16 signed codes. Each 8 consecutive values use a
// common scale. Select two lanes from the eight scales loaded for this block.
template<int quarter>
LAB_ISA inline __m512 unpack16(__m512i q, __m512 scales) {
    const auto signed_bytes = _mm512_extracti32x4_epi32(q, quarter);
    const auto values = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(signed_bytes));
    constexpr int a = 2*quarter, b = a+1;
    const auto indices = _mm512_setr_epi32(a,a,a,a,a,a,a,a, b,b,b,b,b,b,b,b);
    return _mm512_mul_ps(values, _mm512_permutexvar_ps(indices, scales));
}

// Four independent accumulators and the same reduction tree on both paths.
// Explicit vector ops here; input activations and accumulation remain FP32.
template<bool packed>
LAB_ISA __attribute__((noinline)) void simd(Weights w, const float* x, float* y, int rows) {
    for (int r = 0; r < rows; ++r) {
        __m512 a = _mm512_setzero_ps(), b = a, c = a, d = a;
        for (int i = 0; i < K; i += 64) {
            const std::size_t offset = std::size_t(r)*K + i;
            __m512 w0, w1, w2, w3;
            if constexpr (packed) {
                const auto src = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.codes+offset/2));
                // 0x00AB -> 0x0A?B -> 0x0A0B, so B is the first code in memory.
                const auto pairs = _mm512_cvtepu8_epi16(src);
                const auto both = _mm512_or_si512(pairs, _mm512_slli_epi16(pairs, 4));
                const auto codes = _mm512_and_si512(both, _mm512_set1_epi16(0x0f0f));
                const auto q = _mm512_sub_epi8(codes, _mm512_set1_epi8(7));
                const auto s = _mm512_zextps256_ps512(_mm256_loadu_ps(w.scales+offset/8));
                w0 = unpack16<0>(q, s);
                w1 = unpack16<1>(q, s);
                w2 = unpack16<2>(q, s);
                w3 = unpack16<3>(q, s);
            } else {
                w0 = _mm512_loadu_ps(w.expanded+offset);
                w1 = _mm512_loadu_ps(w.expanded+offset+16);
                w2 = _mm512_loadu_ps(w.expanded+offset+32);
                w3 = _mm512_loadu_ps(w.expanded+offset+48);
            }
            a = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x+i), a);
            b = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x+i+16), b);
            c = _mm512_fmadd_ps(w2, _mm512_loadu_ps(x+i+32), c);
            d = _mm512_fmadd_ps(w3, _mm512_loadu_ps(x+i+48), d);
        }
        y[r] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a,b), _mm512_add_ps(c,d)));
    }
}
#undef LAB_ISA
}  // namespace lab
