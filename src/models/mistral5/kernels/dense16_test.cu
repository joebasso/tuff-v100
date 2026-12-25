// dense16_test.cu - dense16 on the pack's own matrices: error against a double-precision reference beside the window's kernel
// (Q8_1 inputs) and the chunk's earlier one (E4M3 inputs), then the time of each main-layer shape for a chunk of rows.
//   dense16_test PACK.basalt [rows=2048]
#include "basalt/kernels/dense16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/pack.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
namespace m5 = basalt::models::mistral5;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
static cudaStream_t S;
static int failures = 0;
static void expect(bool ok, const char* what) { printf("%s  %s\n", ok ? "ok  " : "FAIL", what); failures += !ok; }
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> static T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
static float e4m3(uint8_t c) { const int e = c >> 3 & 15, m = c & 7; const float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6); return c & 128 ? -v : v; }

static int run_all(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) return 1;
    const int R = argc > 2 ? atoi(argv[2]) : 2048, T = 8;
    m5::Pack pk;
    std::string err;
    if (!m5::open_pack(argv[1], pk, err)) { printf("%s\n", err.c_str()); return 1; }
    size_t f0, f1, tot;
    CK(cudaMemGetInfo(&f0, &tot));
    CK(cudaStreamCreate(&S));
    const char* why = "";
    double t0 = now();
    void* blas = bk::dense16_open(&why);
    const double open_ms = now() - t0;
    CK(cudaMemGetInfo(&f1, &tot));
    printf("free %zu MiB; cuBLAS opened in %.0f ms and holds %zu MiB\n", f0 >> 20, open_ms, (f0 - f1) >> 20);
    expect(blas != nullptr, "cuBLAS opens");
    if (!blas) return 1;
    std::map<std::pair<int64_t, int64_t>, std::vector<const m5::TensorRef*>> shapes;
    for (const auto& [n, t] : pk.tensors)
        if (t.type == 46 && t.shape.size() == 2 && n.rfind("blk.", 0) == 0) shapes[{(int64_t) t.shape[1], (int64_t) t.shape[0]}].push_back(&t);
    FILE* f = fopen(argv[1], "rb");
    void* scr = dev<uint8_t>(bk::kDense16Scratch);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    double tot16 = 0, totw = 0, tote = 0, worst16 = 0, worstw = 0, worste = 0;
    bool same = true, relu_ok = true;
    for (const auto& [s, list] : shapes) {
        const auto [n_out, K] = s;
        const m5::TensorRef& t = *list[list.size() / 2];
        std::vector<uint8_t> wh((size_t) t.bytes);
        if (_fseeki64(f, (long long) t.offset, SEEK_SET) || fread(wh.data(), 1, wh.size(), f) != wh.size()) { puts("short read"); return 1; }
        uint8_t* w = dev<uint8_t>(wh.size() + 4096);
        CK(cudaMemcpy(w, wh.data(), wh.size(), cudaMemcpyHostToDevice));
        std::vector<float> xh((size_t) R * K);
        for (size_t i = 0; i < (size_t) T * K; ++i) xh[i] = nd(rng) * (i % 97 == 0 ? 12.f : 1.f);   // some large inputs, as the residual streams have
        for (size_t i = (size_t) T * K; i < xh.size(); ++i) xh[i] = xh[i % ((size_t) T * K)];
        float *x = dev<float>(xh.size()), *y = dev<float>((size_t) R * n_out);
        uint16_t* xq = dev<uint16_t>(xh.size());
        CK(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
        std::vector<double> ref((size_t) T * n_out);
#pragma omp parallel for
        for (int r = 0; r < (int) n_out; ++r)
            for (int q = 0; q < T; ++q) {
                double a = 0;
                for (int64_t b = 0; b < K / 128; ++b) {
                    const uint8_t* p = wh.data() + ((size_t) r * (K / 128) + b) * 132;
                    for (int g = 0; g < 4; ++g) {
                        double d = 0;
                        for (int i = 0; i < 32; ++i) d += (double) e4m3(p[4 + g * 32 + i]) * xh[(size_t) q * K + b * 128 + g * 32 + i];
                        a += p[g] == 255 ? 0 : std::ldexp(d, p[g] - 127);
                    }
                }
                ref[(size_t) q * n_out + r] = a;
            }
        std::vector<float> got((size_t) T * n_out);
        const auto err_of = [&] {
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
            double e = 0, n = 0;
            for (size_t i = 0; i < got.size(); ++i) e += (got[i] - ref[i]) * (got[i] - ref[i]), n += ref[i] * ref[i];
            return std::sqrt(e / n);
        };
        const auto time = [&](auto&& run) {
            run();
            CK(cudaDeviceSynchronize());
            const double a = now();
            for (int i = 0; i < 3; ++i) run();
            CK(cudaDeviceSynchronize());
            return (now() - a) / 3;
        };
        const int sh = bk::dense16_shift(w, n_out, K, S);
        bool ok = true;
        const double t16 = time([&] { bk::dense16_half(x, xq, xh.size(), S); ok &= bk::dense16(blas, w, n_out, K, sh, xq, R, y, false, n_out, scr, S); });
        const double e16 = err_of();
        // every group of T rows holds the same inputs: the same bits wherever a row lies, and again on a second run
        std::vector<float> all((size_t) R * n_out), again(all.size());
        CK(cudaMemcpy(all.data(), y, all.size() * 4, cudaMemcpyDeviceToHost));
        ok &= bk::dense16(blas, w, n_out, K, sh, xq, R, y, false, n_out, scr, S);
        CK(cudaMemcpy(again.data(), y, again.size() * 4, cudaMemcpyDeviceToHost));
        same &= memcmp(all.data(), again.data(), all.size() * 4) == 0;
        // the fp16 output through the squared ReLU
        uint16_t* h = dev<uint16_t>((size_t) R * n_out);
        ok &= bk::dense16(blas, w, n_out, K, sh, xq, R, h, true, n_out, scr, S);
        bk::dense16_relu2(h, (size_t) R * n_out, 16.f, S);
        std::vector<__half> hh((size_t) T * n_out);
        CK(cudaMemcpy(hh.data(), h, hh.size() * 2, cudaMemcpyDeviceToHost));
        double re = 0, rn = 1e-30;
        for (size_t i = 0; i < hh.size(); ++i) { double v = std::max(16 * std::tanh(ref[i] / 16), 0.0); v *= v; const double d = __half2float(hh[i]) - v; re += d * d, rn += v * v; }
        relu_ok &= std::sqrt(re / rn) < 2e-3;
        CK(cudaFree(h));
        void* q8 = dev<uint8_t>((size_t) 16 * (K / 32) * 36);
        const double tw = time([&] { for (int r = 0; r < R; r += 16) { bk::native_quantize_q8_1(x + (size_t) r * K, q8, (int) K, 16, S); bk::native_mxfp8_mmvq(w, q8, y + (size_t) r * n_out, (int) K, (int) n_out, 16, S); } });
        const double ew = err_of();
        CK(cudaFree(q8));
        void* pl = dev<uint8_t>(mx::act_bytes(R, K));
        int32_t *bo = dev<int32_t>(2), *bl = dev<int32_t>(2);
        const int32_t bh[2] = {0, R};
        CK(cudaMemcpy(bo, bh, 8, cudaMemcpyHostToDevice));
        mx::plan_blocks(bo, 1, bl, S);
        mx::Product p;
        p.base = w, p.w_rows = n_out, p.w_cols = K, p.n = 1, p.act = pl, p.act_rows = R, p.bounds = bo, p.blk_off = bl, p.blocks = mx::max_blocks(R, 1), p.dst = y, p.ld_dst = n_out;
        const double te = time([&] { mx::quantize_tokens(x, R, K, K, pl, S); mx::run(p, S); });
        const double ee = err_of();
        expect(ok && e16 < 1e-3 && e16 < ew, "cuBLAS takes the shape and its error is under 0.1% and under the window's");
        printf("      %6lld x %5lld, %3zu matrices, shift %3d: fp16 %6.2f ms (%4.1f T/s) error %.1e | windows %6.2f ms %.1e | E4M3 cores %6.2f ms %.1e\n", (long long) n_out, (long long) K,
               list.size(), sh, t16, (double) n_out * K * R / t16 / 1e9, e16, tw, ew, te, ee);
        const double c = (double) list.size();
        tot16 += t16 * c, totw += tw * c, tote += te * c, worst16 = std::max(worst16, e16), worstw = std::max(worstw, ew), worste = std::max(worste, ee);
        for (void* q : {(void*) w, (void*) x, (void*) y, (void*) xq, pl, (void*) bo, (void*) bl}) CK(cudaFree(q));
    }
    expect(same, "two runs give the same bits");
    expect(relu_ok, "the fp16 output through the squared ReLU is within 0.2%");
    printf("all main-layer matrices, %d rows: fp16 %.0f ms, windows %.0f ms, E4M3 cores %.0f ms; worst error %.1e / %.1e / %.1e\n", R, tot16, totw, tote, worst16, worstw, worste);
    bk::dense16_close(blas);
    printf("%s, %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures != 0;
}
int main(int argc, char** argv) {
    try { return run_all(argc, argv); } catch (const std::exception& e) { printf("stopped: %s\n", e.what()); return 2; }
}