// tests/kernels/mmvq_mx_tiled_parity.cu - the tiled tensor-core MXFP8 x Q8_1 window product (type 46, mma884).
//
//   layout      one warp's mma884 fragments against the host product, four distinct 8x8 outputs (one per quad pair),
//               over random, ramp and one-hot inputs: every lane's accumulator coordinates verified exactly
//   tiled       native_mxfp8_mmvq (tiled on) against the double-precision sum of the exact weight and Q8_1 values
//               (tolerance 2^-20 of the sum of magnitudes), at the Mistral decode/window shapes and T = 1..16
//   invariant   the columns of a call bitwise equal across column counts (a token's bits never depend on width)
//   edges       UE8M0 scale edges (0x00, 0xFF, 0x7F) and the full int8 range [-128, 127]
//   capture     CUDA Graph capture (Global / ThreadLocal / Relaxed) replays to the plain launch's bits
//
//     build/mmvq_mx_tiled_parity [--bench]    --bench: the T=1..16 microbench, tiled vs the software kernel
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/mma884.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using basalt::kernels::launch_mx_tiled;
using basalt::kernels::native_mmvq_set_mx_tiled;
using basalt::kernels::native_quantize_q8_1;

int failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mmvq_mx_tiled_parity: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

double e4m3(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return NAN;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}
double ue8m0(uint8_t u) { return u == 255 ? 0.0 : std::ldexp(1.0, (int) u - 127); }
double half_lo(const uint8_t* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    __half_raw r;
    r.x = u;
    return (double) __half2float(__half(r));
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T)), "malloc");
    if (!h.empty()) ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

// A type-46 (block_mxfp8) matrix and its exact values.
struct Matrix {
    int rows, cols;
    std::vector<uint8_t> bytes;
    std::vector<double> v;   // [rows][cols]
};
Matrix make_matrix(int rows, int cols, uint32_t seed) {
    Matrix m{rows, cols, {}, {}};
    std::mt19937 rng(seed);
    m.v.resize((size_t) rows * cols);
    const size_t rb = (size_t) cols / 128 * 132;
    m.bytes.resize(rb * rows);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < cols / 128; ++b) {
            uint8_t* blk = m.bytes.data() + r * rb + (size_t) b * 132;
            for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (116 + rng() % 8);
            for (int k = 0; k < 128; ++k) {
                uint8_t c = (uint8_t) rng();
                if ((c & 0x7F) == 0x7F) c = 0x38;
                blk[4 + k] = c;
                m.v[(size_t) r * cols + 128 * b + k] = e4m3(c) * ue8m0(blk[k / 32]);
            }
        }
    return m;
}

// --------------------------------------------------------------------------- mma884 fragment layout
__device__ __forceinline__ unsigned pack_h2(__half lo, __half hi) {
    const __half2 h = __halves2half2(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

// One warp, four products (one per quad pair). Each lane assembles its A row (ab) and B column (ab) fragments from
// A_p[8][4] and B_p[4][8], runs one mma884, and writes its eight accumulators out.
__global__ void layout_kernel(const int* __restrict__ Aint, const int* __restrict__ Bint, float* __restrict__ out) {
    const int l = threadIdx.x;
    const int p = (l >> 2) & 3;
    const int ab = (l & 3) + 4 * (l >> 4);
    const int* Ap = Aint + p * 32;   // A_p[8][4]
    const int* Bp = Bint + p * 32;   // B_p[4][8]
    const unsigned a0 = pack_h2(__float2half((float) Ap[ab * 4 + 0]), __float2half((float) Ap[ab * 4 + 1]));
    const unsigned a1 = pack_h2(__float2half((float) Ap[ab * 4 + 2]), __float2half((float) Ap[ab * 4 + 3]));
    const unsigned b0 = pack_h2(__float2half((float) Bp[0 * 8 + ab]), __float2half((float) Bp[1 * 8 + ab]));
    const unsigned b1 = pack_h2(__float2half((float) Bp[2 * 8 + ab]), __float2half((float) Bp[3 * 8 + ab]));
    float d[8] = {};
    basalt::kernels::mma884(d, a0, a1, b0, b1);
    for (int i = 0; i < 8; ++i) out[l * 8 + i] = d[i];
}

void layout_test() {
    std::printf("mma884 fragment layout (one warp, four 8x8 products)\n");
    const char* pnames[3] = {"random [-8,8]", "ramp", "one-hot"};
    for (int pat = 0; pat < 3; ++pat) {
        std::mt19937 rng(1000u + pat);
        std::vector<int> av(4 * 8 * 4), bv(4 * 4 * 8);
        for (int p = 0; p < 4; ++p)
            for (int r = 0; r < 8; ++r)
                for (int k = 0; k < 4; ++k) {
                    int val;
                    if (pat == 0) val = (int) (rng() % 17) - 8;
                    else if (pat == 1) val = r - 2 * k;
                    else val = (k == (r & 3)) ? 1 : 0;
                    av[(p * 8 + r) * 4 + k] = val;
                }
        for (int p = 0; p < 4; ++p)
            for (int k = 0; k < 4; ++k)
                for (int c = 0; c < 8; ++c) {
                    int val;
                    if (pat == 0) val = (int) (rng() % 17) - 8;
                    else if (pat == 1) val = 3 * k - c;
                    else val = (c == ((k * 2 + 1) & 7)) ? 1 : 0;
                    bv[(p * 4 + k) * 8 + c] = val;
                }
        // the exact product per quad pair
        double D[4][8][8];
        for (int p = 0; p < 4; ++p)
            for (int r = 0; r < 8; ++r)
                for (int c = 0; c < 8; ++c) {
                    double s = 0.0;
                    for (int k = 0; k < 4; ++k) s += (double) av[(p * 8 + r) * 4 + k] * bv[(p * 4 + k) * 8 + c];
                    D[p][r][c] = s;
                }
        int* d_a = dev(av);
        int* d_b = dev(bv);
        float* d_out = nullptr;
        ck(cudaMalloc(&d_out, 32 * 8 * sizeof(float)), "malloc out");
        layout_kernel<<<1, 32>>>(d_a, d_b, d_out);
        ck(cudaDeviceSynchronize(), "layout sync");
        const std::vector<float> out = host(d_out, 32 * 8);
        double worst = 0.0;
        for (int l = 0; l < 32; ++l) {
            const int p = (l >> 2) & 3;
            for (int i = 0; i < 8; ++i) {
                const int r = (l & 1) + (i & 2) + (l >= 16 ? 4 : 0);
                const int c = (i & 4) + (l & 2) + (i & 1);
                worst = std::max(worst, std::fabs((double) out[l * 8 + i] - D[p][r][c]));
            }
        }
        char what[120];
        std::snprintf(what, sizeof what, "layout %s: every lane's accumulator at its (row, col), max err %.1e", pnames[pat],
                      worst);
        check(worst < 0.5, what);   // integer products: exact, so any layout error shows as >= 1
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_out);
    }
}

// --------------------------------------------------------------------------- tiled product vs fp64
__global__ void sweep_kernel(const uint4* p, size_t n, unsigned* sink) {
    uint4 a{};
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w;
    }
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x9E3779B9u) *sink = 1;
}

template <class F>
double cold_us(F&& call, cudaStream_t s, int reps = 9) {
    static void* flush = nullptr;
    const size_t fb = (size_t) 256 << 20;
    if (!flush) {
        ck(cudaMalloc(&flush, fb + 16), "malloc flush");
        ck(cudaMemset(flush, 1, fb + 16), "flush fill");
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<double> t;
    for (int i = 0; i < reps + 2; ++i) {
        sweep_kernel<<<1024, 256, 0, s>>>((const uint4*) flush, fb / 16, (unsigned*) ((char*) flush + fb));
        cudaEventRecord(a, s);
        call();
        cudaEventRecord(b, s);
        ck(cudaEventSynchronize(b), "bench");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        if (i >= 2) t.push_back(1e3 * ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

template <class F>
double hot_us(F&& call, cudaStream_t s, int reps = 30) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) call();
    ck(cudaStreamSynchronize(s), "warm");
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        cudaEventRecord(a, s);
        call();
        cudaEventRecord(b, s);
        ck(cudaEventSynchronize(b), "bench");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        t.push_back(1e3 * ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// The exact activation values of the quantized Q8_1 columns.
std::vector<double> exact_activations(const std::vector<uint8_t>& q, size_t qrow, int n_in, int cols) {
    std::vector<double> xv((size_t) cols * n_in);
    for (int c = 0; c < cols; ++c)
        for (int b = 0; b < n_in / 32; ++b) {
            const uint8_t* blk = q.data() + c * qrow + (size_t) b * 36;
            const double d = half_lo(blk);
            for (int k = 0; k < 32; ++k) xv[(size_t) c * n_in + 32 * b + k] = d * (int8_t) blk[4 + k];
        }
    return xv;
}

void tiled_case(int rows, int cols, bool full_ref) {
    const int n_in = cols, n_out = rows;
    const Matrix m = make_matrix(rows, cols, 42 + rows);
    const int max_cols = 16;
    std::mt19937 rng(7 + n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) max_cols * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qrow * max_cols), "malloc q");
    float* d_y = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) n_out * max_cols), "malloc y");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    native_quantize_q8_1(d_x, d_q, n_in, max_cols, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const std::vector<uint8_t> q = host((const uint8_t*) d_q, qrow * max_cols);
    const std::vector<double> xv = exact_activations(q, qrow, n_in, max_cols);

    native_mmvq_set_mx_tiled(true);
    // correctness against fp64, and width invariance of the columns
    double worst = 0.0, worst_abs = 0.0;
    std::vector<std::vector<float>> by_T;
    const int Ts[9] = {1, 2, 3, 4, 7, 8, 9, 15, 16};
    for (int ti = 0; ti < 9; ++ti) {
        const int T = Ts[ti];
        basalt::kernels::native_mxfp8_mmvq(d_w, d_q, d_y, n_in, n_out, T, s);
        ck(cudaStreamSynchronize(s), "tiled run");
        const std::vector<float> y = host(d_y, (size_t) n_out * T);
        by_T.push_back(y);
        const int rstep = full_ref ? 1 : std::max(1, n_out / 48);
        for (int c = 0; c < T; ++c)
            for (int r = 0; r < n_out; r += rstep) {
                double sum = 0.0, mag = 0.0;
                for (int k = 0; k < n_in; ++k) {
                    const double p = m.v[(size_t) r * n_in + k] * xv[(size_t) c * n_in + k];
                    sum += p;
                    mag += std::fabs(p);
                }
                const double got = y[(size_t) c * n_out + r];
                const double diff = std::fabs(got - sum);
                worst_abs = std::max(worst_abs, std::isfinite(got) ? diff : 1e9);
                worst = std::max(worst, std::isfinite(got) ? diff / std::max(mag, 1e-30) : 1e9);
            }
    }
    char what[160];
    std::snprintf(what, sizeof what, "tiled MXFP8 [%d x %d] T=1..16 vs fp64 (rel %.2e, abs %.2e)", n_out, n_in, worst,
                  worst_abs);
    check(worst < std::ldexp(1.0, -20), what);
    // width invariance: column c of a narrower call equals column c of the T=16 call, bitwise, T=1 (which the dispatch
    // serves with the software kernel) included.
    bool inv = true;
    const std::vector<float>& y16 = by_T.back();
    for (size_t ti = 0; ti + 1 < by_T.size() && inv; ++ti) {
        const std::vector<float>& yt = by_T[ti];
        const int T = (int) yt.size() / n_out;
        for (int c = 0; c < T && inv; ++c)
            inv = std::memcmp(yt.data() + (size_t) c * n_out, y16.data() + (size_t) c * n_out, 4 * n_out) == 0;
    }
    std::snprintf(what, sizeof what, "tiled MXFP8 [%d x %d]: columns bitwise equal across T=1..16", n_out, n_in);
    check(inv, what);
    native_mmvq_set_mx_tiled(false);

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_q);
    cudaFree(d_y);
    cudaStreamDestroy(s);
}

// --------------------------------------------------------------------------- the default dispatch
// The contract callers rely on (native_mmvq.hpp): with no override, every column of a call of any width has the bits of
// its own single-column call, whichever kernel the dispatch picks, and a paired call the bits of the plain one. Every
// column and row is compared, across the selection's boundaries. Must run before anything sets the override.
void auto_case(int rows, int cols) {
    const int n_in = cols, n_out = rows, W = 33;
    const Matrix m = make_matrix(rows, cols, 77 + rows);
    std::mt19937 rng(11 + n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) W * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    uint8_t* d_q = nullptr;
    float *d_y = nullptr, *d_y1 = nullptr;
    ck(cudaMalloc(&d_q, qrow * W), "malloc q");
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) n_out * W), "malloc y");
    ck(cudaMalloc(&d_y1, sizeof(float) * (size_t) n_out * W), "malloc y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    native_quantize_q8_1(d_x, d_q, n_in, W, s);
    for (int c = 0; c < W; ++c)
        basalt::kernels::native_mxfp8_mmvq(d_w, d_q + c * qrow, d_y + (size_t) c * n_out, n_in, n_out, 1, s);
    ck(cudaStreamSynchronize(s), "single columns");
    const std::vector<float> one = host(d_y, (size_t) n_out * W);
    size_t differ = 0, pair_differ = 0;
    std::string widths;
    for (int T : {2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 32, 33}) {
        ck(cudaMemsetAsync(d_y, 0xFF, sizeof(float) * (size_t) n_out * W, s), "poison");
        basalt::kernels::native_mxfp8_mmvq(d_w, d_q, d_y, n_in, n_out, T, s);
        ck(cudaStreamSynchronize(s), "auto run");
        const std::vector<float> y = host(d_y, (size_t) n_out * W);
        size_t d = 0;
        for (size_t i = 0; i < (size_t) n_out * T; ++i) d += std::memcmp(&y[i], &one[i], 4) != 0;
        if (d) widths += " T=" + std::to_string(T);
        differ += d;
        basalt::kernels::native_mxfp8_mmvq_pair(d_w, d_w, d_q, d_y, d_y1, n_in, n_out, T, s);
        ck(cudaStreamSynchronize(s), "pair run");
        const std::vector<float> a = host(d_y, (size_t) n_out * T), b = host(d_y1, (size_t) n_out * T);
        for (size_t i = 0; i < a.size(); ++i)
            pair_differ += std::memcmp(&a[i], &one[i], 4) != 0 || std::memcmp(&b[i], &one[i], 4) != 0;
    }
    char what[160];
    std::snprintf(what, sizeof what, "auto dispatch [%d x %d] T=2..33: %zu values off the single-column bits%s", n_out, n_in,
                  differ, widths.c_str());
    check(differ == 0, what);
    std::snprintf(what, sizeof what, "auto dispatch [%d x %d] T=2..33: %zu paired values off them", n_out, n_in, pair_differ);
    check(pair_differ == 0, what);
    for (void* v : {(void*) d_w, (void*) d_x, (void*) d_q, (void*) d_y, (void*) d_y1}) cudaFree(v);
    cudaStreamDestroy(s);
}

// Median timings only (no correctness), for a quiet card.
void bench_case(int rows, int cols) {
    const Matrix m = make_matrix(rows, cols, 42 + rows);
    std::vector<float> x((size_t) 16 * cols);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& f : x) f = nd(rng);
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    void* d_q = nullptr;
    float* d_y = nullptr;
    ck(cudaMalloc(&d_q, basalt::kernels::native_q8_1_bytes(cols, 1) * 16), "malloc q");
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) rows * 16), "malloc y");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    native_quantize_q8_1(d_x, d_q, cols, 16, s);
    native_mmvq_set_mx_tiled(false);
    for (int T : {1, 2, 4, 6, 8, 12, 16}) {
        const auto sw = [&] { basalt::kernels::native_mxfp8_mmvq(d_w, d_q, d_y, cols, rows, T, s); };
        const auto tl = [&] { launch_mx_tiled(d_w, d_q, d_y, cols, rows, T, s); };
        const double a = hot_us(sw, s, 60), b = hot_us(tl, s, 60), ac = cold_us(sw, s), bc = cold_us(tl, s);
        std::printf("  bench [%6d x %5d] T=%2d  sw %7.1f us  tiled %7.1f us  %.2fx hot, %.2fx cold\n", rows, cols, T, a, b,
                    a / b, ac / bc);
    }
    for (void* v : {(void*) d_w, (void*) d_x, d_q, (void*) d_y}) cudaFree(v);
    cudaStreamDestroy(s);
}

// --------------------------------------------------------------------------- scale and int8 edges
void edge_case() {
    std::printf("UE8M0 edge scales and the full int8 range\n");
    const int n_in = 4096, n_out = 64, T = 6;
    Matrix m{n_out, n_in, {}, {}};
    const size_t rb = (size_t) n_in / 128 * 132;
    m.bytes.resize(rb * n_out);
    m.v.resize((size_t) n_out * n_in);
    const uint8_t edge_sc[4] = {0x00u, 0xFFu, 0x7Fu, 0x7Bu};
    std::mt19937 rng(314);
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < n_in / 128; ++b) {
            uint8_t* blk = m.bytes.data() + (size_t) r * rb + (size_t) b * 132;
            for (int s = 0; s < 4; ++s) blk[s] = edge_sc[(r + b + s) & 3];
            for (int k = 0; k < 128; ++k) {
                uint8_t c = (uint8_t) ((r * 13 + b * 7 + k) & 0xFFu);
                if ((c & 0x7F) == 0x7F) c = 0x38;
                blk[4 + k] = c;
                m.v[(size_t) r * n_in + 128 * b + k] = e4m3(c) * ue8m0(blk[k / 32]);
            }
        }
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    std::vector<uint8_t> q(qrow * T, 0);
    std::vector<double> xv((size_t) T * n_in);
    const uint16_t d_one = 0x3C00u;
    for (int c = 0; c < T; ++c)
        for (int b = 0; b < n_in / 32; ++b) {
            uint8_t* blk = q.data() + c * qrow + (size_t) b * 36;
            std::memcpy(blk, &d_one, 2);
            for (int k = 0; k < 32; ++k) {
                const int8_t iv = (int8_t) ((c * 53 + b * 32 + k) - 128);
                blk[4 + k] = (uint8_t) iv;
                xv[(size_t) c * n_in + 32 * b + k] = (double) iv;
            }
        }
    uint8_t* d_w = dev(m.bytes);
    uint8_t* d_q = dev(q);
    float* d_y = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) n_out * T), "malloc edge y");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "edge stream");
    native_mmvq_set_mx_tiled(true);
    basalt::kernels::native_mxfp8_mmvq(d_w, d_q, d_y, n_in, n_out, T, s);
    ck(cudaStreamSynchronize(s), "edge run");
    const std::vector<float> y = host(d_y, (size_t) n_out * T);
    double worst = 0.0;
    for (int c = 0; c < T; ++c)
        for (int r = 0; r < n_out; ++r) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < n_in; ++k) {
                const double p = m.v[(size_t) r * n_in + k] * xv[(size_t) c * n_in + k];
                sum += p;
                mag += std::fabs(p);
            }
            const float got = y[(size_t) c * n_out + r];
            worst = std::max(worst, std::isfinite(got) ? std::fabs((double) got - sum) / std::max(mag, 1e-30) : 1e9);
        }
    char what[160];
    std::snprintf(what, sizeof what, "tiled UE8M0 edges (0x00/0xFF) + full int8 range (rel %.2e)", worst);
    check(worst < std::ldexp(1.0, -20), what);
    native_mmvq_set_mx_tiled(false);
    cudaFree(d_w);
    cudaFree(d_q);
    cudaFree(d_y);
    cudaStreamDestroy(s);
}

// --------------------------------------------------------------------------- CUDA Graph capture
void capture_case() {
    std::printf("CUDA Graph capture\n");
    const int n_out = 512, n_in = 5120, T = 6;
    const Matrix m = make_matrix(n_out, n_in, 41);
    std::mt19937 rng(43);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qrow * T), "malloc q");
    const size_t n = (size_t) n_out * T;
    const size_t ybytes = sizeof(float) * n;
    float *d_plain = nullptr, *d_cap = nullptr;
    ck(cudaMalloc(&d_plain, ybytes), "malloc plain");
    ck(cudaMalloc(&d_cap, ybytes), "malloc cap");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    native_quantize_q8_1(d_x, d_q, n_in, T, st);
    ck(cudaStreamSynchronize(st), "quantize");

    native_mmvq_set_mx_tiled(true);
    basalt::kernels::native_mxfp8_mmvq(d_w, d_q, d_plain, n_in, n_out, T, st);   // the plain reference
    ck(cudaStreamSynchronize(st), "plain");
    const std::vector<float> plain = host(d_plain, n);

    const cudaStreamCaptureMode modes[3] = {cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal,
                                            cudaStreamCaptureModeRelaxed};
    const char* mnames[3] = {"Global", "ThreadLocal", "Relaxed"};
    for (int mi = 0; mi < 3; ++mi) {
        ck(cudaMemsetAsync(d_cap, 0, ybytes, st), "zero cap");
        ck(cudaStreamSynchronize(st), "zero sync");
        std::string note;
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        bool ok = false;
        if (cudaStreamBeginCapture(st, modes[mi]) == cudaSuccess) {
            try {
                basalt::kernels::native_mxfp8_mmvq(d_w, d_q, d_cap, n_in, n_out, T, st);
                if (cudaStreamEndCapture(st, &g) != cudaSuccess) note = "end capture";
                else if (cudaGraphInstantiateWithFlags(&ge, g, 0) != cudaSuccess) note = "instantiate";
                else if (cudaGraphLaunch(ge, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess)
                    note = "replay";
                else {
                    const std::vector<float> cap = host(d_cap, n);
                    ok = std::memcmp(cap.data(), plain.data(), ybytes) == 0;
                    if (!ok) note = "output mismatch";
                }
            } catch (const std::exception& ex) {
                note = ex.what();
                cudaGraph_t junk = nullptr;
                (void) cudaStreamEndCapture(st, &junk);
            }
        } else note = "begin capture";
        if (ge) cudaGraphExecDestroy(ge);
        if (g) cudaGraphDestroy(g);
        (void) cudaGetLastError();
        char what[120];
        std::snprintf(what, sizeof what, "tiled MXFP8 graph capture (%s)%s", mnames[mi], note.empty() ? "" : ": ");
        check(ok, note.empty() ? what : what + note);
    }
    native_mmvq_set_mx_tiled(false);
    cudaStreamDestroy(st);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_q);
    cudaFree(d_plain);
    cudaFree(d_cap);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const int only = argc > 2 && std::strcmp(argv[1], "--part") == 0 ? std::atoi(argv[2]) : -1;   // one of kParts parts
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mmvq_mx_tiled_parity: no GPU\n");
        return 77;
    }
    std::printf("tiled tensor-core MXFP8 x Q8_1 window product (mma884, type 46)\n");
    const int shapes[8][2] = {{3072, 3072}, {4096, 3072}, {512, 3072}, {3072, 4096},
                              {12288, 3072}, {4608, 3072}, {18432, 3072}, {3072, 12288}};
    if (bench) {
        for (const auto& sh : shapes) bench_case(sh[0], sh[1]);
        return 0;
    }
    // Four parts that share nothing, so a runner may start them side by side (--part 0..3).
    constexpr int kParts = 4;
    for (int i = 0; i < 8; ++i)   // the default dispatch first: nothing has set the override yet
        if (only < 0 || i % kParts == only) auto_case(shapes[i][0], shapes[i][1]);
    for (int i = 0; i < 8; ++i)
        if (only < 0 || i % kParts == only) tiled_case(shapes[i][0], shapes[i][1], i < 3);
    if (only <= 0) {
        layout_test();
        edge_case();
        capture_case();
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}