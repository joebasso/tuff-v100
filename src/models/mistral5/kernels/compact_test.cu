// compact_test.cu - the Compact experts on real blobs: the pack's directory, the card's decode and prompt kernels and the
// CPU pool, each against a double-precision reference; then their time beside the MXFP4 pack's own kernels.
//   compact_test COMPACT.basalt BASE.basalt [layer]
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/strata.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/prompt.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>

namespace bk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace mx = basalt::prefill::mxfp8;
namespace m5 = basalt::models::mistral5;
using Clock = std::chrono::steady_clock;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

static int failures = 0;
static void expect(bool ok, const char* what) { printf("%s  %s\n", ok ? "ok  " : "FAIL", what); failures += !ok; }
static double us(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }

static uint8_t E8P[2048];
// A matrix as plain weights in its stored basis.
static std::vector<float> dense(int type, const uint8_t* m, int nrow, int cols) {
    std::vector<float> w((size_t) nrow * cols);
    const int gb = type == bk::kTypeS2 ? 16 : 24;
    static const float mxv[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int r = 0; r < nrow; ++r)
        for (int i = 0; i < cols; ++i) {
            double v;
            if (type == bk::kTypeMx4) {
                const uint8_t* b = m + ((size_t) r * (cols / 32) + i / 32) * 17;
                const int k = i & 31, n = k < 16 ? b[1 + k] & 15 : b[1 + k - 16] >> 4;
                v = (n & 8 ? -1.0 : 1.0) * mxv[n & 7] * std::ldexp(1.0, b[0] - 127);
            } else {
                const uint8_t* c = m + ((size_t) r * (cols / 64) + i / 64) * gb;
                const uint8_t* s = m + (size_t) nrow * (cols / 64) * gb + ((size_t) r * (cols / 256) + i / 256) * 6;
                const int k = i & 63;
                __half D;
                std::memcpy(&D, s, 2);
                if (type == bk::kTypeS2) v = E8P[c[k / 8] * 8 + k % 8] * (c[8 + k / 8] >> (k % 8) & 1 ? -1.0 : 1.0);
                else v = (c[k / 8] >> (k % 8) & 1) + 2 * (c[8 + k / 8] >> (k % 8) & 1) + 4 * (c[16 + k / 8] >> (k % 8) & 1) - 3.5;
                v *= (double) __half2float(D) * s[2 + (i & 255) / 64] / 255.0;
            }
            w[(size_t) r * cols + i] = (float) v;
        }
    return w;
}
static std::vector<double> basis(int type, const double* x, int n) {
    std::vector<double> y(x, x + n);
    if (!bk::strata_type(type)) return y;
    for (int b = 0; b < n; b += 128)
        for (int h = 1; h < 128; h *= 2)
            for (int i = 0; i < 128; ++i)
                if (!(i & h)) { const double a = y[b + i], c = y[b + i + h]; y[b + i] = a + c; y[b + i + h] = a - c; }
    for (double& v : y) v /= std::sqrt(128.0);
    return y;
}
struct Expert { int e, t1, t2; std::vector<uint8_t> blob, mx4; std::vector<float> w1, w2; uint8_t *dev = nullptr, *dev4 = nullptr; };
constexpr int F = 4096, LT = 768, NE = 512, K = 10;
static std::vector<double> mul(const std::vector<float>& w, int nrow, const std::vector<double>& x) {
    std::vector<double> y((size_t) nrow);
    for (int r = 0; r < nrow; ++r) { double s = 0; for (size_t i = 0; i < x.size(); ++i) s += (double) w[r * x.size() + i] * x[i]; y[r] = s; }
    return y;
}
static std::vector<double> reference(const Expert& x, const float* in) {
    std::vector<double> d(in, in + LT);
    std::vector<double> h = mul(x.w1, F, basis(x.t1, d.data(), LT));
    for (double& v : h) { v = std::max(16.0 * std::tanh(v / 16.0), 0.0); v *= v; }
    return mul(x.w2, LT, basis(x.t2, h.data(), F));
}
template <class A> static double relerr(const A* want, const float* got, size_t n) {
    double e = 0, s = 0;
    for (size_t i = 0; i < n; ++i) { const double d = (double) want[i] - got[i]; e += d * d; s += (double) want[i] * want[i]; }
    return std::sqrt(e / std::max(s, 1e-300));
}
template <class T> static T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> static T* up(const std::vector<T>& v) { T* p = dev<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
static std::vector<float> down(const float* p, size_t n) { std::vector<float> v(n); CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; }

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    const int layer = argc > 3 ? atoi(argv[3]) : 20;
    size_t fr, tot;
    CK(cudaMemGetInfo(&fr, &tot));
    printf("free card memory %zu MiB\n", fr >> 20);
    if (fr < (2500ull << 20)) { puts("not enough free card memory, stopping"); return 1; }
    m5::Pack pk, bp;
    std::string err;
    if (!m5::open_pack(argv[1], pk, err) || !m5::open_pack(argv[2], bp, err)) { printf("%s\n", err.c_str()); return 1; }
    expect(pk.geo.compact && !bp.geo.compact && pk.experts.size() == 29, "both packs open: one Compact, one MXFP4");
    uint64_t total = 0;
    for (int l = 0; l < 28; ++l) for (uint64_t b : pk.experts[l].bytes) total += b;
    printf("      28 layers of experts: %.2f GiB\n", total / 1073741824.0);
    std::memcpy(E8P, pk.e8p.data(), 2048);
    cpu::strata_set_table(E8P);
    expect(cpu::strata_ok() && bk::compact_set_table(E8P), "the magnitudes on both sides");

    // two experts of each mix of codecs, from the chosen layer or the ones after it
    std::map<std::pair<int, int>, int> seen;
    std::vector<Expert> xs;
    FILE *fc = fopen(argv[1], "rb"), *fb = fopen(argv[2], "rb");
    const auto rd = [](FILE* f, uint64_t at, size_t n) { std::vector<uint8_t> v(n); if (_fseeki64(f, (long long) at, SEEK_SET) || fread(v.data(), 1, n, f) != n) { puts("short read"); exit(1); } return v; };
    std::vector<int> layer_mix[2];
    for (int l = layer; l < 28; ++l)
        for (int e = 0; e < NE; ++e) {
            const m5::ExpertLayer& L = pk.experts[l];
            if (seen[{L.up_type[e], L.down_type[e]}] >= 2) continue;
            ++seen[{L.up_type[e], L.down_type[e]}];
            Expert x{(int) xs.size() * 37 % NE, L.up_type[e], L.down_type[e]};
            x.blob = rd(fc, pk.experts_range.offset + L.offset + L.at[e], L.bytes[e]);
            x.mx4 = rd(fb, bp.experts_range.offset + bp.experts[l].offset + (uint64_t) e * bp.experts[l].blob_bytes, bp.experts[l].blob_bytes);
            xs.push_back(std::move(x));
        }
    printf("      %zu experts in %zu mixes of codecs\n", xs.size(), seen.size());
    const int N = (int) xs.size();
#pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        const size_t n1 = bk::strata_row_bytes(xs[i].t1, LT) * F;
        xs[i].w1 = dense(xs[i].t1, xs[i].blob.data(), F, LT);
        xs[i].w2 = dense(xs[i].t2, xs[i].blob.data() + n1, LT, F);
    }
    std::vector<unsigned long long> tab(NE, 0), tup(NE, 0), tdn(NE, 0), t4(NE, 0), t4d(NE, 0);
    for (Expert& x : xs) {
        x.dev = dev<uint8_t>((x.blob.size() + 255) / 256 * 256 + 4096), x.dev4 = dev<uint8_t>(x.mx4.size() + 4096);
        CK(cudaMemcpy(x.dev, x.blob.data(), x.blob.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(x.dev4, x.mx4.data(), x.mx4.size(), cudaMemcpyHostToDevice));
        const unsigned long long a = (unsigned long long) x.dev;
        tab[x.e] = a | bk::strata_tag(x.t1) | bk::strata_tag(x.t2) << 2;
        tup[x.e] = a | bk::strata_tag(x.t1);
        tdn[x.e] = (a + bk::strata_row_bytes(x.t1, LT) * F) | bk::strata_tag(x.t2);
        t4[x.e] = (unsigned long long) x.dev4;
        t4d[x.e] = t4[x.e] + x.mx4.size() / 2;
    }
    const int off = xs[3].e;   // one expert off the card in the decode test
    std::vector<unsigned long long> toff = tab;
    toff[off] = 0;
    auto *d_tab = up(tab), *d_toff = up(toff), *d_up = up(tup), *d_dn = up(tdn), *d_t4 = up(t4), *d_t4d = up(t4d);

    constexpr int R = 1536;   // a prompt chunk; the decode tests take its first rows
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> lat((size_t) R * LT);
    for (float& v : lat) v = nd(rng);
    std::vector<int32_t> ids((size_t) R * K);
    for (int r = 0; r < R; ++r) {
        std::vector<int> p(N);
        for (int i = 0; i < N; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), rng);
        for (int s = 0; s < K; ++s) ids[r * K + s] = xs[p[s]].e;
    }
    std::map<int, const Expert*> by;
    for (const Expert& x : xs) by[x.e] = &x;
    float* d_lat = up(lat);
    int32_t* d_ids = up(ids);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    float *o1 = dev<float>(K * LT), *oR = dev<float>((size_t) R * K * LT), *oP = dev<float>((size_t) R * K * LT);
    void* scr = dev<uint8_t>(bk::compact_decode_scratch(16, K, LT, F));

    // decode: 16 rows, one expert off the card
    std::vector<float> mark((size_t) 16 * K * LT, -7.f);
    CK(cudaMemcpy(oR, mark.data(), mark.size() * 4, cudaMemcpyHostToDevice));
    bk::compact_decode(d_ids, 16, K, d_toff, d_lat, LT, F, 16.f, scr, oR, st);
    CK(cudaStreamSynchronize(st));
    std::vector<float> g16 = down(oR, mark.size());
    std::map<std::pair<int, int>, double> worst;
    bool untouched = true, computed = true;
    std::vector<std::vector<double>> ref(16 * K);
#pragma omp parallel for schedule(dynamic)
    for (int p = 0; p < 16 * K; ++p) ref[p] = reference(*by[ids[p]], &lat[(size_t) (p / K) * LT]);
    for (int p = 0; p < 16 * K; ++p) {
        const float* got = &g16[(size_t) p * LT];
        if (ids[p] == off) { for (int c = 0; c < LT; ++c) untouched = untouched && got[c] == -7.f; continue; }
        const Expert& x = *by[ids[p]];
        const double e = relerr(ref[p].data(), got, LT);
        worst[{x.t1, x.t2}] = std::max(worst[{x.t1, x.t2}], e);
        computed = computed && e < 1e-5;
    }
    for (auto& [k, v] : worst) printf("      decode W1 %d W2 %d: worst error %.1e\n", k.first, k.second, v);
    expect(computed, "decode: every mix of codecs in one window agrees with the reference");
    expect(untouched, "decode: the rows of an expert off the card are left alone");
    bool same = true;
    for (int r = 0; r < 16; ++r) {
        CK(cudaMemcpy(o1, mark.data(), K * LT * 4, cudaMemcpyHostToDevice));
        bk::compact_decode(d_ids + r * K, 1, K, d_toff, d_lat + r * LT, LT, F, 16.f, scr, o1, st);
        CK(cudaStreamSynchronize(st));
        same = same && !std::memcmp(down(o1, K * LT).data(), &g16[(size_t) r * K * LT], K * LT * 4);
    }
    expect(same, "decode: a row alone gives the bits it has in a window of 16");

    // prompt chunk
    const int64_t P = (int64_t) R * K;
    void *planes = dev<uint8_t>(bk::compact_latent_bytes(R, LT)), *sscr = dev<uint8_t>(bk::moe_sort_scratch((int) P, NE)), *h = dev<uint8_t>(std::max((size_t) P * F * 2, mx::act_bytes(P, F)));
    int32_t *bounds = dev<int32_t>(NE + 1), *blk = dev<int32_t>(NE + 1), *tok = dev<int32_t>(P), *dst = dev<int32_t>(P), *ex = dev<int32_t>(P);
    const auto prompt = [&](int parts) {
        bk::compact_latent(d_lat, R, LT, planes, st);
        const int slice = R / parts;
        for (int r = 0; r < R; r += slice) {
            bk::CompactProducts p;
            p.rows = std::min(slice, R - r), p.row0 = r, p.k = K, p.n_expert = NE;
            bk::moe_sort(d_ids + (size_t) r * K, p.rows, K, NE, sscr, bounds, tok, dst, ex, st);
            mx::plan_blocks(bounds, NE, blk, st);
            p.up = d_up, p.dn = d_dn, p.planes = planes, p.plane_rows = R;
            p.bounds = bounds, p.blk = blk, p.tok = tok, p.dst = dst, p.exp = ex, p.blocks = mx::max_blocks((int64_t) p.rows * K, NE);
            p.lt = LT, p.ff = F, p.cap = 16.f, p.h = h, p.out = oP + (size_t) r * K * LT;
            bk::compact_products(p, st);
        }
        CK(cudaStreamSynchronize(st));
    };
    prompt(1);
    std::vector<float> g1 = down(oP, P * LT);
    prompt(3);
    std::vector<float> g3 = down(oP, P * LT);
    for (int r = 0; r < R; r += 16) bk::compact_decode(d_ids + r * K, 16, K, d_tab, d_lat + (size_t) r * LT, LT, F, 16.f, scr, oR + (size_t) r * K * LT, st);
    CK(cudaStreamSynchronize(st));
    std::vector<float> gd = down(oR, P * LT);
    double ew = 0, er = 0;
    for (int64_t p = 0; p < P; ++p) ew = std::max(ew, relerr(&gd[p * LT], &g1[p * LT], LT));
    for (int p = 0; p < 16 * K; ++p) er = std::max(er, relerr(ref[p].data(), &g1[(size_t) p * LT], LT));
    printf("      prompt: worst error %.1e against the reference (160 pairs), %.1e against decode (%lld pairs)\n", er, ew, (long long) P);
    expect(er < 5e-3 && ew < 5e-3, "prompt: every pair agrees with the reference and with decode");
    expect(g1 == g3, "prompt: the same bits in one slice and in three");

    // the CPU pool, mixed jobs of one and of several tokens
    {
        cpu::ExpertPool pool(7);
        std::vector<cpu::NativeFmt> fm(N);
        bool fmts = true;
        for (int i = 0; i < N; ++i) {
            fmts = fmts && cpu::native_fmt(xs[i].t1, xs[i].t2, LT, F, fm[i], err);
            cpu::native_fmt_gateless(fm[i], 16.f);
            fmts = fmts && fm[i].bytes == xs[i].blob.size();
        }
        expect(fmts, "CPU: the formats' sizes are the blobs'");
        cpu::NativeFmt f4;
        cpu::native_fmt(39, 39, LT, F, f4, err);
        cpu::native_fmt_gateless(f4, 16.f);
        const size_t ab = cpu::kNativeActBytes;
        uint8_t *acts = (uint8_t*) _aligned_malloc(8 * 2 * ab, 64);
        for (int t = 0; t < 8; ++t) cpu::native_quant_act(f4, &lat[t * LT], acts + 2 * t * ab), cpu::strata_prep(&lat[t * LT], LT, acts + (2 * t + 1) * ab);
        std::vector<float> om((size_t) N * 8 * LT), os((size_t) N * 8 * LT);
        const auto run = [&](int nt, int t0, std::vector<float>& o, bool base) {
            std::vector<cpu::ExpertJobMulti> j(N);
            for (int i = 0; i < N; ++i) {
                j[i].blob = base ? xs[i].mx4.data() : xs[i].blob.data(), j[i].fmt = base ? &f4 : &fm[i], j[i].nt = nt;
                for (int t = 0; t < nt; ++t)
                    j[i].nact[t] = acts + (2 * (t0 + t) + (!base && bk::strata_type(xs[i].t1))) * ab, j[i].out[t] = &o[((size_t) i * 8 + t0 + t) * LT];
            }
            pool.start_split_multi_native(f4, j.data(), N);
            pool.finish_split_multi_native();
        };
        run(8, 0, om, false);
        for (int t = 0; t < 8; ++t) run(1, t, os, false);
        double e = 0;
        std::vector<double> er2((size_t) N * 8);
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < N * 8; ++i) er2[i] = relerr(reference(xs[i / 8], &lat[(size_t) (i % 8) * LT]).data(), &om[(size_t) i * LT], LT);
        for (double v : er2) e = std::max(e, v);
        printf("      CPU: worst error %.4f\n", e);
        expect(e < 0.05, "CPU: every mix of codecs in one batch agrees with the reference");
        expect(om == os, "CPU: a token alone gives the bits it has among eight");
        for (int base = 0; base < 2; ++base) {
            double best = 1e99;
            for (int rep = 0; rep < 200; ++rep) { const auto t0 = Clock::now(); run(1, 0, os, base); best = std::min(best, us(t0) / N); }
            printf("      CPU, one token: %s %.1f us an expert\n", base ? "MXFP4  " : "compact", best);
        }
        _aligned_free(acts);
    }

    // times: a token's ten experts of one kind (its two and the others' turns keep the L2 busy), and the chunk
    const auto best_of = [&](int reps, auto&& fn) {
        double b = 1e99;
        for (int i = 0; i < reps; ++i) { CK(cudaStreamSynchronize(st)); const auto t0 = Clock::now(); fn(); CK(cudaStreamSynchronize(st)); b = std::min(b, us(t0)); }
        return b;
    };
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, F);
    bk::native_expert_gateless(L, 16.f);
    void *nscr = dev<uint8_t>(bk::native_expert_scratch_bytes(L, 160)), *xq = dev<uint8_t>(16 * LT / 32 * 36);
    auto* gp = dev<unsigned long long>(160);
    int32_t *gs = dev<int32_t>(162), *gn = dev<int32_t>(1), *gd2 = dev<int32_t>(160), *gt = dev<int32_t>(160);
    const auto old = [&](int rows) {
        bk::quantize_q8_1_rows(d_lat, rows, LT, xq, st);
        bk::moe_plan(d_ids, rows, K, NE, d_t4, gp, gs, gn, gd2, gt, st);
        bk::native_expert_grouped(L, gp, gs, gn, gd2, gt, rows * K, rows * K, xq, nscr, oR, st);
    };
    for (int rows : {1, 16}) {
        const double tn = best_of(40, [&] { for (int i = 0; i < 28; ++i) bk::compact_decode(d_ids + (rows == 1 ? i * K : 0), rows, K, d_tab, d_lat, LT, F, 16.f, scr, oR, st); });
        const double to = best_of(40, [&] { for (int i = 0; i < 28; ++i) old(rows); });
        printf("      decode, %2d row(s), 28 layers of mixed experts: compact %.2f ms, MXFP4 %.2f ms\n", rows, tn / 1000, to / 1000);
    }
    for (auto& [k, v] : seen) {
        std::vector<int32_t> id;
        for (int i = 0; (int) id.size() < K; ++i) if (xs[i % N].t1 == k.first && xs[i % N].t2 == k.second) id.push_back(xs[i % N].e);
        int32_t* d = up(id);
        const double t = best_of(20, [&] { for (int i = 0; i < 28; ++i) bk::compact_decode(d, 1, K, d_tab, d_lat, LT, F, 16.f, scr, oR, st); });
        printf("      decode, one row, W1 %d W2 %d: %.2f ms for 28 layers\n", k.first, k.second, t / 1000);
        CK(cudaFree(d));
    }
    {
        void* xl = dev<uint8_t>(mx::act_bytes(R, LT));
        m5::ExpertBufs eb;
        eb.sort_scr = sscr, eb.bounds = bounds, eb.tok = tok, eb.dst = dst, eb.exp = ex, eb.blk = blk, eb.xq_h = h;
        const double tn = best_of(5, [&] { prompt(1); });
        const double to = best_of(5, [&] { mx::quantize_tokens(d_lat, R, LT, LT, xl, st); m5::expert_products(bp.geo, eb, d_t4, d_t4d, xl, R, d_ids, R, P, oP, st); });
        printf("      prompt, a layer of %d rows: compact %.1f ms, MXFP4 %.1f ms\n", R, tn / 1000, to / 1000);
    }
    printf("%s, %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures != 0;
}
