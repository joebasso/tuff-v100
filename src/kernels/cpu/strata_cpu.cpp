// strata_cpu.cpp - S2_E8P and S3_K rows on the CPU (AVX-512 VNNI). See strata.hpp.
#include "basalt/kernels/strata.hpp"

#include <immintrin.h>
#include <intrin.h>

#include <algorithm>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

uint64_t T[256];

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

// The transform of each 128 values, normalised.
void fwht(float* x, int n) {
    const __m512 k = _mm512_set1_ps(0.08838834764831845f);
    for (int b = 0; b < n; b += 128) {
        __m512 v[8];
        for (int i = 0; i < 8; ++i) {
            __m512 a = _mm512_mul_ps(_mm512_loadu_ps(x + b + 16 * i), k), s;
            s = _mm512_permute_ps(a, 0xB1);          a = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xAAAA, s, a);
            s = _mm512_permute_ps(a, 0x4E);          a = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xCCCC, s, a);
            s = _mm512_shuffle_f32x4(a, a, 0xB1);    a = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xF0F0, s, a);
            s = _mm512_shuffle_f32x4(a, a, 0x4E);    a = _mm512_mask_sub_ps(_mm512_add_ps(a, s), 0xFF00, s, a);
            v[i] = a;
        }
        for (int h = 1; h < 8; h *= 2)
            for (int i = 0; i < 8; ++i)
                if (!(i & h)) {
                    const __m512 a = v[i], c = v[i + h];
                    v[i] = _mm512_add_ps(a, c);
                    v[i + h] = _mm512_sub_ps(a, c);
                }
        for (int i = 0; i < 8; ++i) _mm512_storeu_ps(x + b + 16 * i, v[i]);
    }
}

// An activation of n values: int8 [n] with a scale per 64, S3_K's seeds (7 x the four-wise sums) [n / 64][16], scales [n / 64].
struct Act {
    const int8_t* q;
    const int32_t* seed;
    const float* d;
    Act(const void* p, int n) : q((const int8_t*) p), seed((const int32_t*) (q + n)), d((const float*) (q + 2 * (size_t) n)) {}
};

template <int TYPE, int NT>
void rows(const uint8_t* m, int nrow, int cols, const void* const* act, float* const* out, int r0, int r1) {
    const int ng = cols / 64, gb = TYPE == kTypeS2 ? 16 : 24;
    const uint8_t* sc = m + (size_t) nrow * ng * gb;
    const __m512i z = _mm512_setzero_si512(), k2 = _mm512_set1_epi8(2), k4 = _mm512_set1_epi8(4), k8 = _mm512_set1_epi8(8);
    const int8_t* q[NT];
    const int32_t* seed[NT];
    const float* sd[NT];
    for (int t = 0; t < NT; ++t) {
        const Act a(act[t], cols);
        q[t] = a.q, seed[t] = a.seed, sd[t] = a.d;
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* c = m + (size_t) r * ng * gb;
        const uint8_t* s = sc + (size_t) r * (ng / 4) * 6;
        _mm_prefetch((const char*) (c + 8 * ng * gb), _MM_HINT_T0);
        __m512 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
        for (int g = 0; g < ng; ++g, c += gb) {
            const uint8_t* sb = s + (g >> 2) * 6;
            uint16_t D;
            std::memcpy(&D, sb, 2);
            const float eff = h2f(D) * (float) sb[2 + (g & 3)] * (TYPE == kTypeS2 ? 1.f : .5f);
            uint64_t p[3];
            std::memcpy(p, c, gb);
            if constexpr (TYPE == kTypeS2) {
                const __m512i w = _mm512_set_epi64(T[c[7]], T[c[6]], T[c[5]], T[c[4]], T[c[3]], T[c[2]], T[c[1]], T[c[0]]);
                for (int t = 0; t < NT; ++t) {
                    const __m512i x = _mm512_load_si512(q[t] + 64 * g);
                    const __m512i d = _mm512_dpbusd_epi32(z, w, _mm512_mask_sub_epi8(x, p[1], z, x));
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_set1_ps(eff * sd[t][g]), acc[t]);
                }
            } else {
                __m512i w = _mm512_maskz_mov_epi8(p[0], k2);
                w = _mm512_or_si512(w, _mm512_maskz_mov_epi8(p[1], k4));
                w = _mm512_or_si512(w, _mm512_maskz_mov_epi8(p[2], k8));
                for (int t = 0; t < NT; ++t) {
                    const __m512i d = _mm512_sub_epi32(_mm512_dpbusd_epi32(z, w, _mm512_load_si512(q[t] + 64 * g)),
                                                       _mm512_load_si512(seed[t] + 16 * g));
                    acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d), _mm512_set1_ps(eff * sd[t][g]), acc[t]);
                }
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = _mm512_reduce_add_ps(acc[t]);
    }
}

template <int NT>
void rows_t(int type, const uint8_t* m, int nrow, int cols, const void* const* a, float* const* o, int r0, int r1) {
    if (type == kTypeS2) rows<kTypeS2, NT>(m, nrow, cols, a, o, r0, r1);
    else rows<kTypeS3, NT>(m, nrow, cols, a, o, r0, r1);
}

}  // namespace

bool strata_ok() {
    static const bool ok = [] {
        int r[4];
        __cpuidex(r, 7, 0);
        const bool f = r[1] >> 16 & 1, dq = r[1] >> 17 & 1, bw = r[1] >> 30 & 1, vl = r[1] >> 31 & 1, vnni = r[2] >> 11 & 1;
        __cpuid(r, 1);
        return f && dq && bw && vl && vnni && (r[2] >> 27 & 1) && (_xgetbv(0) & 0xE6) == 0xE6;
    }();
    return ok;
}

void strata_set_table(const uint8_t* e8p) { std::memcpy(T, e8p, sizeof T); }

size_t strata_act_bytes(int64_t n) { return ((size_t) n * 2 + (size_t) n / 64 * 4 + 63) / 64 * 64; }

void strata_prep(const float* x, int n, void* act) {
    alignas(64) float t[4096];
    std::memcpy(t, x, (size_t) n * sizeof(float));
    fwht(t, n);
    int8_t* q = (int8_t*) act;
    int32_t* seed = (int32_t*) (q + n);
    float* d = (float*) (q + 2 * (size_t) n);
    for (int g = 0; g < n / 64; ++g) {
        __m512 m = _mm512_setzero_ps();
        for (int i = 0; i < 4; ++i) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_load_ps(t + 64 * g + 16 * i)));
        const float am = _mm512_reduce_max_ps(m), inv = am > 0 ? 127.f / am : 0.f;
        for (int i = 0; i < 4; ++i)
            _mm_store_si128((__m128i*) (q + 64 * g + 16 * i),
                            _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_load_ps(t + 64 * g + 16 * i), _mm512_set1_ps(inv)))));
        d[g] = am / 127.f / 255.f;
        _mm512_store_si512(seed + 16 * g, _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(7), _mm512_load_si512(q + 64 * g)));
    }
}

void strata_rows(int type, const uint8_t* m, int nrow, int cols, const void* const* act, int nt, float* const* out, int r0, int r1) {
    while (nt > 0) {
        const int n = std::min(nt, 4);
        if (n == 4) rows_t<4>(type, m, nrow, cols, act, out, r0, r1);
        else if (n == 3) rows_t<3>(type, m, nrow, cols, act, out, r0, r1);
        else if (n == 2) rows_t<2>(type, m, nrow, cols, act, out, r0, r1);
        else rows_t<1>(type, m, nrow, cols, act, out, r0, r1);
        nt -= n, act += n, out += n;
    }
}

void strata_relu2(float* v, int r0, int r1, float cap) {
    const __m512 c = _mm512_set1_ps(cap), ic = _mm512_set1_ps(1.f / cap);
    for (int r = r0; r < r1; r += 16) {
        const __mmask16 k = r1 - r >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << (r1 - r)) - 1);
        const __m512 u = _mm512_max_ps(_mm512_mul_ps(c, _mm512_tanh_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(k, v + r), ic))), _mm512_setzero_ps());
        _mm512_mask_storeu_ps(v + r, k, _mm512_mul_ps(u, u));
    }
}

}  // namespace basalt::kernels::cpu
