// compact.cu - Strata Compact's experts on the V100 (strata.hpp): a decode window's in fp32, a prompt chunk's on the fp16
// tensor cores. A window or a chunk mixes S2_E8P, S3_K and MXFP4: each block reads its matrix's codec from the low bits of
// its address.
#include "basalt/kernels/strata.hpp"

#include "basalt/kernels/mma884.cuh"
#include "basalt/kernels/mx_half_decode.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr float kHadNorm = 0.08838834764831845f;   // 1 / sqrt(128)
float4* g_tab = nullptr;                            // [256][2] the magnitudes as floats
uint4* g_half = nullptr;                            // [256] as eight fp16, then [16] S3_K's pairs of values

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("compact experts, ") + what + ": " + cudaGetErrorString(e));
}

// The scale of row group g, times 255 (S2_E8P) ; sc: the row's scales.
__device__ __forceinline__ float eff_of(const uint8_t* sc, int g) {
    const uint8_t* s = sc + (g >> 2) * 6;
    __half h;
    reinterpret_cast<uint16_t&>(h) = __ldg((const uint16_t*) s);
    return __half2float(h) * (float) __ldg(s + 2 + (g & 3)) * (1.f / 255.f);
}
__device__ __forceinline__ float ue8m0(uint32_t u) {
    uint32_t bits = u << 23;
    bits = u == 0u ? 0x00400000u : bits;
    bits = u == 0xFFu ? 0u : bits;
    return __uint_as_float(bits);
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float flip(float f, unsigned bits, int k) {   // f with bit k of `bits` as a sign
    return __int_as_float(__float_as_int(f) ^ ((bits << (31 - k)) & 0x80000000u));
}

// ------------------------------------------------------------------------------------------------ decode windows

// This lane's part of row r . x; x in the basis the codec reads.
__device__ __forceinline__ float dot_s2(const uint8_t* m, int nrow, int cols, int r, const float4* x, const float4* tab, int lane) {
    const int ng = cols / 64;
    const uint8_t* c = m + (size_t) r * ng * 16;
    const uint8_t* sc = m + (size_t) nrow * ng * 16 + (size_t) r * (ng / 4) * 6;
    float s = 0;
    for (int p = lane; p < cols / 8; p += 32) {   // eight weights: an index byte and a sign byte
        const int g = p >> 3, j = p & 7;
        const unsigned id = __ldg(c + g * 16 + j), sg = __ldg(c + g * 16 + 8 + j);
        const float4 a = __ldg(tab + 2 * id), b = __ldg(tab + 2 * id + 1), u = __ldg(x + 2 * p), v = __ldg(x + 2 * p + 1);
        float q = flip(a.x, sg, 0) * u.x;
        q = fmaf(flip(a.y, sg, 1), u.y, q), q = fmaf(flip(a.z, sg, 2), u.z, q), q = fmaf(flip(a.w, sg, 3), u.w, q);
        q = fmaf(flip(b.x, sg, 4), v.x, q), q = fmaf(flip(b.y, sg, 5), v.y, q), q = fmaf(flip(b.z, sg, 6), v.z, q);
        q = fmaf(flip(b.w, sg, 7), v.w, q);
        s = fmaf(q, eff_of(sc, g), s);
    }
    return s;
}
__device__ __forceinline__ float dot_s3(const uint8_t* m, int nrow, int cols, int r, const float4* x, int lane) {
    const int ng = cols / 64;
    const uint8_t* c = m + (size_t) r * ng * 24;
    const uint8_t* sc = m + (size_t) nrow * ng * 24 + (size_t) r * (ng / 4) * 6;
    float s = 0;
    for (int p = lane; p < cols / 16; p += 32) {   // sixteen weights: 16 bits of each plane
        const int g = p >> 2;
        const uint16_t* b = (const uint16_t*) (c + g * 24) + (p & 3);
        const unsigned b0 = __ldg(b), b1 = __ldg(b + 4), b2 = __ldg(b + 8);
        // 8 + code as a float by its bits, less 11.5
        const auto w = [&](int i) {
            return __int_as_float(0x41000000 | ((b0 >> i & 1) << 20) | ((b1 >> i & 1) << 21) | ((b2 >> i & 1) << 22)) - 11.5f;
        };
        float q = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 u = __ldg(x + 4 * p + k);
            q = fmaf(w(4 * k), u.x, q), q = fmaf(w(4 * k + 1), u.y, q), q = fmaf(w(4 * k + 2), u.z, q), q = fmaf(w(4 * k + 3), u.w, q);
        }
        s = fmaf(q, eff_of(sc, g), s);
    }
    return s;
}
__device__ __forceinline__ float dot_mx(const uint8_t* m, int cols, int r, const float4* x, int lane) {
    const uint8_t* c = m + (size_t) r * (cols / 32) * 17;
    float s = 0;
    for (int p = lane; p < cols / 8; p += 32) {   // four bytes of a block's sixteen: values 4 j .. (low nibbles) and 16 + 4 j ..
        const int b = p >> 2, j = p & 3;
        const uintptr_t at = (uintptr_t) (c + b * 17 + 1 + 4 * j);
        const uint32_t* q = (const uint32_t*) (at & ~(uintptr_t) 3);
        const unsigned off = (unsigned) (at & 3);
        const uint32_t w = __funnelshift_r(__ldg(q), __ldg(q + (off != 0)), 8 * off);
        const float4 u = __ldg(x + 8 * b + j), v = __ldg(x + 8 * b + 4 + j);
        const auto val = [&](int n) {   // twice the E2M1 value of nibble n
            const uint32_t e = w >> (4 * n);
            const float f = __uint_as_float(0x4B000000u | (0xC8643210u >> ((e & 7) * 4) & 15u)) - 8388608.f;
            return __uint_as_float(__float_as_uint(f) ^ ((e & 8u) << 28));
        };
        float t = val(0) * u.x;
        t = fmaf(val(2), u.y, t), t = fmaf(val(4), u.z, t), t = fmaf(val(6), u.w, t);
        t = fmaf(val(1), v.x, t), t = fmaf(val(3), v.y, t), t = fmaf(val(5), v.z, t), t = fmaf(val(7), v.w, t);
        s = fmaf(t, .5f * ue8m0(__ldg(c + b * 17)), s);
    }
    return s;
}

// One matrix of each pair's expert: a warp a row, eight rows a block. UP: W1 on the pair's token (plain in x, transformed
// in xh) and the squared ReLU into y; else W2 on the pair's own row of x.
template <bool UP>
__global__ void __launch_bounds__(256) rows_kernel(const int32_t* __restrict__ ids, const unsigned long long* __restrict__ tab, int k,
                                                   int lt, int ff, const float* __restrict__ x, const float* __restrict__ xh,
                                                   const float4* __restrict__ mag, float cap, float* __restrict__ y) {
    const int p = blockIdx.y, e = __ldg(ids + p);
    if (e < 0) return;
    const unsigned long long t = __ldg(tab + e);
    if (!t) return;
    const unsigned c1 = t & 3, codec = UP ? c1 : (unsigned) (t >> 2 & 3);
    const int nrow = UP ? ff : lt, cols = UP ? lt : ff;
    const uint8_t* m = (const uint8_t*) (t & ~15ull);
    if (!UP) m += (size_t) ff * (c1 == 0 ? lt / 32 * 17 : lt / 64 * (c1 == 1 ? 16 : 24) + lt / 256 * 6);
    const float4* xr = (const float4*) (UP ? (codec ? xh : x) + (size_t) (p / k) * lt : x + (size_t) p * ff);
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    float s = wsum(codec == 1 ? dot_s2(m, nrow, cols, r, xr, mag, lane) : codec == 2 ? dot_s3(m, nrow, cols, r, xr, lane)
                                                                                    : dot_mx(m, cols, r, xr, lane));
    if (lane) return;
    if (UP) {
        s = fmaxf(cap * tanhf(s / cap), 0.f);
        s *= s;
    }
    y[(size_t) p * nrow + r] = s;
}

template <typename T> __device__ __forceinline__ float get(const T& v);
template <> __device__ __forceinline__ float get<float>(const float& v) { return v; }
template <> __device__ __forceinline__ float get<__half>(const __half& v) { return __half2float(v); }
__device__ __forceinline__ void put(float& d, float v) { d = v; }
__device__ __forceinline__ void put(__half& d, float v) { d = __float2half(v); }

// Two chunks of 128 values a block of 256 threads through the transform. blockIdx.y is the row; with `sel`, only the rows
// whose expert's bits `mask` of sel are set (e = idx[row]; rows past *n are left alone).
template <typename A, typename B>
__global__ void __launch_bounds__(256) had_kernel(const A* x, B* y, int cols, const int32_t* __restrict__ idx, const int32_t* __restrict__ n,
                                                  const unsigned long long* __restrict__ sel, unsigned mask) {
    __shared__ float t[256];
    const int row = blockIdx.y;
    if (n && row >= *n) return;
    if (sel) {
        const int e = idx[row];
        if (e < 0 || !(sel[e] & mask)) return;
    }
    const int i = threadIdx.x, c = blockIdx.x * 256 + i;
    const size_t at = (size_t) row * cols + c;
    const bool in = c < cols;
    t[i] = in ? get<A>(x[at]) * kHadNorm : 0.f;
    for (int h = 1; h < 128; h *= 2) {
        __syncthreads();
        const float a = t[i], b = t[i ^ h];
        __syncthreads();
        t[i] = i & h ? b - a : a + b;
    }
    if (in) put(y[at], t[i]);
}

__global__ void to_half_kernel(const float* __restrict__ x, __half* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * 1024 + threadIdx.x; i < min(n, (size_t) (blockIdx.x + 1) * 1024); i += blockDim.x)
        y[i] = __float2half(x[i]);
}

// ------------------------------------------------------------------------------------------------ prompt chunks

struct GemmArgs {
    const unsigned long long* blobs;
    const __half *a0, *a1;   // the activations: plain and transformed (the same rows for W2, transformed in place)
    const int32_t *bounds, *blk, *tok, *dst;
    int n, rows, cols;
    __half* h;
    float* out;
    float cap;
    const uint4* tab;
};

// One 128-token x 128-row block of one expert's matrix on mma.m8n8k4, the fragments as gemm_kernel_tc's (moe_mxfp8.cu): a
// warp owns 32 output rows (two 16-row halves) and takes its 16-token tiles in turn. Weights are exact in fp16 and each
// group's dot starts from zero, so its scale multiplies it once.
template <bool UP, int CODEC>
__device__ __forceinline__ void gemm_block(const GemmArgs& a, const uint8_t* m, int brow0, int cnt, const int32_t* act_s, const uint4* e8p,
                                           const uint32_t* s3) {
    constexpr int GW = CODEC == 0 ? 32 : 64, GB = CODEC == 0 ? 17 : CODEC == 1 ? 16 : 24;
    const int ng = a.cols / GW, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_row = blockIdx.x * 128 + (warp & 3) * 32, tile0 = (warp >> 2) * 4;
    const int p = (lane >> 2) & 3, ab = mma884_ab_index(lane), tok_mma = (p >> 1) * 8, out_mma = (p & 1) * 8;
    const int tok_load = tok_mma + ab, ra = tok_mma + (lane & 1) + 4 * (lane >> 4);
    const size_t row_b = (size_t) ng * GB, sc_b = (size_t) (a.cols / 256) * 6;
    const uint8_t* scales = m + (size_t) a.rows * row_b;
    const __half* act = CODEC ? a.a1 : a.a0;
    for (int tt = 0; tt < 4; ++tt) {
        const int tok_cta = (tile0 + tt) * 16, ntok = min(16, cnt - tok_cta);
        if (ntok <= 0) break;
        const bool ok = tok_load < ntok;
        const __half* arow = act + (size_t) act_s[tok_cta + (ok ? tok_load : 0)] * a.cols;
        float acc[2][8] = {};
        for (int g = 0; g < ng; ++g) {
            float d[2][8] = {};
            uint32_t w[2][8];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint8_t* c = m + (size_t) (warp_row + half * 16 + out_mma + ab) * row_b + (size_t) g * GB;
                if constexpr (CODEC == 0) {
                    const uintptr_t at = (uintptr_t) (c + 1);
                    const unsigned off = (unsigned) (at & 3);
                    const uint32_t* q = (const uint32_t*) (at & ~(uintptr_t) 3);
                    uint32_t v[5];
#pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] = q[i];
                    v[4] = off ? q[4] : 0u;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t x = __funnelshift_r(v[i], v[i + 1], 8 * off);
                        w[half][i] = x & 0x0F0F0F0Fu;
                        w[half][i + 4] = (x >> 4) & 0x0F0F0F0Fu;
                    }
                } else if constexpr (CODEC == 1) {
                    const uint4 v = *(const uint4*) c;
                    w[half][0] = v.x, w[half][1] = v.y, w[half][2] = v.z, w[half][3] = v.w;
                } else {
                    const uint2 v0 = *(const uint2*) c, v1 = *(const uint2*) (c + 8), v2 = *(const uint2*) (c + 16);
                    w[half][0] = v0.x, w[half][1] = v0.y, w[half][2] = v1.x, w[half][3] = v1.y, w[half][4] = v2.x, w[half][5] = v2.y;
                }
            }
#pragma unroll
            for (int j = 0; j < GW / 4; ++j) {
                uint2 x = *(const uint2*) (arow + g * GW + 4 * j);
                if (!ok) x = make_uint2(0u, 0u);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    uint32_t b0, b1;
                    if constexpr (CODEC == 0) {
                        mxhalf::e2m1x4(w[half][j], b0, b1);
                    } else if constexpr (CODEC == 1) {   // index byte j / 2, then its four signs
                        const unsigned id = w[half][j >> 3] >> (8 * ((j >> 1) & 3)) & 255u;
                        const unsigned s = w[half][2 + (j >> 3)] >> (4 * (j & 7));
                        const uint2 v = ((const uint2*) (e8p + id))[j & 1];
                        b0 = v.x ^ ((s & 1u) << 15 | (s & 2u) << 30);
                        b1 = v.y ^ ((s & 4u) << 13 | (s & 8u) << 28);
                    } else {
                        const int q = j >> 3, sh = 4 * (j & 7);
                        const unsigned n0 = w[half][q] >> sh, n1 = w[half][2 + q] >> sh, n2 = w[half][4 + q] >> sh;
                        b0 = s3[(n0 & 3u) | (n1 & 3u) << 2 | (n2 & 3u) << 4];
                        b1 = s3[(n0 >> 2 & 3u) | (n1 >> 2 & 3u) << 2 | (n2 >> 2 & 3u) << 4];
                    }
                    mma884(d[half], x.x, x.y, b0, b1);
                }
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float sw[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {   // the accumulators' rows: 0, 1, 4, 5 past the lane's pair
                    const int r = warp_row + half * 16 + out_mma + (lane & 2) + (i & 1) + 2 * (i & 2);
                    if constexpr (CODEC == 0) sw[i] = ue8m0(m[(size_t) r * row_b + (size_t) g * GB]);
                    else sw[i] = eff_of(scales + (size_t) r * sc_b, g);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[half][i] = fmaf(sw[((i & 4) >> 1) + (i & 1)], d[half][i], acc[half][i]);
            }
        }
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tl = ra + (i & 2);
                if (tl >= ntok) continue;
                const int pair = brow0 + tok_cta + tl, col = warp_row + half * 16 + out_mma + mma884_c_col(lane, i);
                float v = acc[half][i];
                if constexpr (UP) {
                    v = fmaxf(a.cap * tanhf(v / a.cap), 0.f);
                    a.h[(size_t) pair * a.rows + col] = __float2half(v * v);
                } else {
                    a.out[(size_t) a.dst[pair] * a.rows + col] = v;
                }
            }
    }
}

template <bool UP>
__global__ void __launch_bounds__(256, 1) gemm_kernel(const GemmArgs a) {
    __shared__ int32_t act_s[128];
    __shared__ uint4 tab[256 + 16];
    const int y = blockIdx.y;
    if (y >= a.blk[a.n]) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (a.blk[mid] <= y) lo = mid; else hi = mid;
    }
    const int first = (y - a.blk[lo]) * 128, cnt = a.bounds[lo + 1] - a.bounds[lo] - first, brow0 = a.bounds[lo] + first;
    if (cnt <= 0) return;
    const unsigned long long t = a.blobs[lo];
    const unsigned codec = t & 3;
    if (threadIdx.x < 128) {
        const int i = brow0 + ((int) threadIdx.x < cnt ? (int) threadIdx.x : 0);
        act_s[threadIdx.x] = UP ? a.tok[i] : i;
    }
    if (codec == 1) tab[threadIdx.x] = a.tab[threadIdx.x];
    else if (codec == 2 && threadIdx.x < 16) tab[256 + threadIdx.x] = a.tab[256 + threadIdx.x];
    __syncthreads();
    const uint8_t* m = (const uint8_t*) (t & ~15ull);
    const uint32_t* s3 = (const uint32_t*) (tab + 256);
    if (codec == 1) gemm_block<UP, 1>(a, m, brow0, cnt, act_s, tab, s3);
    else if (codec == 2) gemm_block<UP, 2>(a, m, brow0, cnt, act_s, tab, s3);
    else gemm_block<UP, 0>(a, m, brow0, cnt, act_s, tab, s3);
}

}  // namespace

bool compact_set_table(const uint8_t* e8p) {
    std::vector<float> f(2048);
    std::vector<__half> h(2048 + 128);
    for (int i = 0; i < 2048; ++i) f[(size_t) i] = e8p[i], h[(size_t) i] = __float2half((float) e8p[i]);
    for (int i = 0; i < 64; ++i)   // values v and v + 1 from two bits of each plane
        for (int j = 0; j < 2; ++j)
            h[2048 + 2 * (size_t) i + j] = __float2half((float) ((i >> j & 1) + 2 * (i >> (2 + j) & 1) + 4 * (i >> (4 + j) & 1)) - 3.5f);
    if (!g_tab && (cudaMalloc(&g_tab, f.size() * 4) != cudaSuccess || cudaMalloc(&g_half, h.size() * 2) != cudaSuccess)) return false;
    return cudaMemcpy(g_tab, f.data(), f.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(g_half, h.data(), h.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
}

size_t compact_decode_scratch(int64_t rows, int k, int64_t lt, int64_t ff) { return (size_t) (rows * (k * ff + lt)) * 4; }

void compact_decode(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int lt, int ff, float cap,
                    void* scratch, float* out, void* stream) {
    if (rows <= 0) return;
    if (!g_tab) throw std::runtime_error("compact experts: no magnitudes on the card");
    const cudaStream_t st = (cudaStream_t) stream;
    const int n = rows * k;
    float* h = (float*) scratch;
    float* xh = h + (size_t) n * ff;
    had_kernel<float, float><<<dim3((lt + 255) / 256, rows), 256, 0, st>>>(x, xh, lt, nullptr, nullptr, nullptr, 0u);
    rows_kernel<true><<<dim3(ff / 8, n), 256, 0, st>>>(ids, tab, k, lt, ff, x, xh, g_tab, cap, h);
    had_kernel<float, float><<<dim3(ff / 256, n), 256, 0, st>>>(h, h, ff, ids, nullptr, tab, 12u);
    rows_kernel<false><<<dim3(lt / 8, n), 256, 0, st>>>(ids, tab, k, lt, ff, h, nullptr, g_tab, cap, out);
    check("decode");
}

size_t compact_latent_bytes(int64_t rows, int64_t lt) { return (size_t) (rows * lt) * 4; }

void compact_latent(const float* lat, int rows, int lt, void* planes, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    __half* p = (__half*) planes;
    const size_t n = (size_t) rows * lt;
    to_half_kernel<<<(unsigned) ((n + 1023) / 1024), 256, 0, st>>>(lat, p, n);
    had_kernel<float, __half><<<dim3((lt + 255) / 256, rows), 256, 0, st>>>(lat, p + n, lt, nullptr, nullptr, nullptr, 0u);
    check("latent");
}

void compact_products(const CompactProducts& p, void* stream) {
    if (p.rows <= 0) return;
    if (!g_half) throw std::runtime_error("compact experts: no magnitudes on the card");
    const cudaStream_t st = (cudaStream_t) stream;
    const __half* planes = (const __half*) p.planes;
    GemmArgs a{};
    a.blobs = p.up;
    a.a0 = planes + (size_t) p.row0 * p.lt;
    a.a1 = planes + (size_t) (p.plane_rows + p.row0) * p.lt;
    a.bounds = p.bounds, a.blk = p.blk, a.tok = p.tok, a.dst = p.dst;
    a.n = p.n_expert, a.rows = p.ff, a.cols = p.lt;
    a.h = (__half*) p.h, a.out = p.out, a.cap = p.cap, a.tab = g_half;
    gemm_kernel<true><<<dim3(p.ff / 128, (unsigned) p.blocks), 256, 0, st>>>(a);
    had_kernel<__half, __half><<<dim3(p.ff / 256, p.rows * p.k), 256, 0, st>>>(a.h, a.h, p.ff, p.exp, p.bounds + p.n_expert, p.dn, 3u);
    a.blobs = p.dn;
    a.a0 = a.a1 = a.h;
    a.rows = p.lt, a.cols = p.ff;
    gemm_kernel<false><<<dim3(p.lt / 128, (unsigned) p.blocks), 256, 0, st>>>(a);
    check("prompt products");
}

}  // namespace basalt::kernels
