// tests/kernels/moe_mxfp8_test.cpp - prefill::mxfp8 parity against double-precision CPU reference on real Inkling 2
// Mini expert shapes (E=2304, F=1152), the MXFP4-weight product (W4A8) against the same reference over its E2M1 codes,
// --bench TOP/s, and --bench-mistral the products a Mistral 5 Nano prompt chunk runs, fused up included. Exit 77 without a GPU.
#include "basalt/prefill/moe_mxfp8.hpp"
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_mxfp8_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
double e4m3_d(uint8_t b) {
    int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return 0.0;
    double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + (double) m * 0.125, e - 7);
    return (b & 0x80) ? -v : v;
}
double ue8m0_d(uint8_t u) {
    if (u == 255) return 0.0;
    return std::ldexp(1.0, (int) u - 127);
}
double h2d(uint16_t u) {
    __half_raw r;
    r.x = u;
    return (double) __half2float(__half(r));
}
void fill_blocks(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    const size_t nblk = buf.size() / sizeof(block_mxfp8);
    auto* blk = reinterpret_cast<block_mxfp8*>(buf.data());
    for (size_t i = 0; i < nblk; ++i) {
        for (int s = 0; s < 4; ++s) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].d[s] = (uint8_t) (115 + (x % 6)); // 2^-12 .. 2^-7 (realistic weights)
        }
        for (int k = 0; k < 128; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            uint8_t b = (uint8_t) (x >> 24);
            if ((b & 0x7f) == 0x7f) b = 0x38;
            blk[i].qs[k] = b;
        }
    }
}
double e2m1_d(unsigned c) {
    static const double v[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}

// Random MXFP4 rows: `rows` x `cols` (cols a multiple of 32) of block_mxfp4.
void fill_mxfp4(uint8_t* dst, int64_t rows, int64_t cols, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    auto* blk = reinterpret_cast<block_mxfp4*>(dst);
    for (int64_t i = 0; i < rows * cols / 32; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        blk[i].e = (uint8_t) (118 + (x % 5));
        for (int k = 0; k < 16; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].qs[k] = (uint8_t) (x >> 32);
        }
    }
}

// The MXFP4-weight product: 3 experts of [256 x 512] with 0, 67 and 271 rows gathered from 91 tokens and scattered,
// against double precision over the stored activation codes and E2M1 codes; and a row alone the same bits.
int mxfp4_section() {
    const int R = 256, C = 512, n = 3, tokens = 91;
    const int counts[3] = {0, 67, 271};
    const int pairs = counts[0] + counts[1] + counts[2];
    const size_t mat = (size_t) R * (C / 32) * sizeof(block_mxfp4);
    const size_t stride = (mat + 15) / 16 * 16;
    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) fill_mxfp4(hw.data() + j * stride, R, C, 300 + j);
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * C);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hb = {0, counts[0], counts[0] + counts[1], pairs};
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = pairs - 1 - i; }
    uint8_t* dw; float *dx, *dout; void* da; int32_t *db, *dids, *ddst, *dblk;
    ck(cudaMalloc(&dw, hw.size()), "malloc"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dx, hx.size() * 4), "malloc"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dout, (size_t) pairs * R * 4), "malloc");
    ck(cudaMalloc(&da, mx::act_bytes(tokens, C)), "malloc");
    ck(cudaMalloc(&db, 16), "malloc"); ck(cudaMemcpy(db, hb.data(), 16, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dids, pairs * 4), "malloc"); ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&ddst, pairs * 4), "malloc"); ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dblk, 16), "malloc");
    mx::plan_blocks(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, C, C, da, nullptr);
    mx::Product p{};
    p.base = dw; p.stride = stride; p.w_rows = R; p.w_cols = C; p.n = n; p.act = da; p.act_rows = tokens;
    p.bounds = db; p.blk_off = dblk; p.blocks = mx::max_blocks(pairs, n); p.ids = dids; p.dst_ids = ddst; p.dst = dout;
    p.ld_dst = R; p.w_mxfp4 = true;
    mx::run(p, nullptr);
    ck(cudaDeviceSynchronize(), "mxfp4 product");
    std::vector<uint8_t> ha(mx::act_bytes(tokens, C));
    std::vector<float> hout((size_t) pairs * R);
    ck(cudaMemcpy(ha.data(), da, ha.size(), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost), "copy");
    const size_t soff = ((size_t) tokens * C + 15) & ~(size_t) 15;
    double worst = 0.0;
    for (int j = 0; j < n; ++j)
        for (int i = hb[j]; i < hb[j + 1]; ++i)
            for (int r = 0; r < R; ++r) {
                const auto* wb = reinterpret_cast<const block_mxfp4*>(hw.data() + j * stride) + (size_t) r * (C / 32);
                double sum = 0.0;
                for (int b = 0; b < C / 32; ++b) {
                    double part = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const unsigned c = k < 16 ? wb[b].qs[k] & 15 : wb[b].qs[k - 16] >> 4;
                        part += e4m3_d(ha[(size_t) hids[i] * C + b * 32 + k]) * e2m1_d(c);
                    }
                    sum += part * ue8m0_d(ha[soff + (size_t) hids[i] * (C / 32) + b]) * ue8m0_d(wb[b].e);
                }
                const double got = hout[(size_t) hdst[i] * R + r];
                worst = std::max(worst, std::abs(got - sum) / std::max(1.0, std::abs(sum)));
            }
    // one pair alone: expert 2's first row through a one-row plan
    std::vector<int32_t> one_b = {0, 0, 0, 1};
    ck(cudaMemcpy(db, one_b.data(), 16, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dids, hids.data() + hb[2], 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(ddst, hdst.data() + hb[2], 4, cudaMemcpyHostToDevice), "copy");
    mx::plan_blocks(db, n, dblk, nullptr);
    p.blocks = mx::max_blocks(1, n);
    ck(cudaMemset(dout, 0, (size_t) pairs * R * 4), "memset");
    mx::run(p, nullptr);
    std::vector<float> alone(R);
    ck(cudaMemcpy(alone.data(), dout + (size_t) hdst[hb[2]] * R, R * 4, cudaMemcpyDeviceToHost), "copy");
    const bool same = std::memcmp(alone.data(), hout.data() + (size_t) hdst[hb[2]] * R, R * 4) == 0;
    std::printf("moe_mxfp8 MXFP4 weights: max_rel=%.3e, a pair alone %s\n", worst, same ? "the same bits" : "DIFFERS");

    // The squared-ReLU epilogue (cap 2: the clamp bites) into MXFP8 planes of the scattered rows, against the FP32
    // product's rows through the same relu2 and quantizer on the host (the host's tanhf may differ from the card's in
    // the last bit, so a code a step away is allowed at a few elements; the zero blocks and the scales of the rest match).
    const float cap = 2.0f;
    ck(cudaMemcpy(db, hb.data(), 16, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    mx::plan_blocks(db, n, dblk, nullptr);
    void* dh;
    ck(cudaMalloc(&dh, mx::act_bytes(pairs, R)), "malloc");
    ck(cudaMemset(dh, 0xff, mx::act_bytes(pairs, R)), "memset");
    mx::Product f = p;
    f.blocks = mx::max_blocks(pairs, n);
    f.dst = nullptr;
    f.relu2_act = dh;
    f.relu2_rows = pairs;
    f.relu2_cap = cap;
    mx::run(f, nullptr);
    ck(cudaDeviceSynchronize(), "relu2 product");
    std::vector<uint8_t> hh(mx::act_bytes(pairs, R));
    ck(cudaMemcpy(hh.data(), dh, hh.size(), cudaMemcpyDeviceToHost), "copy");
    const size_t hsoff = ((size_t) pairs * R + 15) & ~(size_t) 15;
    int64_t code_off = 0, code_far = 0, scale_off_n = 0;
    for (int i = 0; i < pairs; ++i)
        for (int b = 0; b < R / 32; ++b) {
            float v[32], amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const float c = std::fmax(cap * std::tanh(hout[(size_t) i * R + b * 32 + k] / cap), 0.0f);
                v[k] = c * c;
                amax = std::fmax(amax, v[k]);
            }
            uint8_t sb = 0;
            float inv = 0.0f;
            if (amax > 0.0f) {
                uint32_t bits;
                const float ratio = amax * (1.0f / 448.0f);
                std::memcpy(&bits, &ratio, 4);
                int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                e = std::max(-127, std::min(127, e));
                sb = (uint8_t) (e + 127);
                const uint32_t ib = sb == 0 ? 0x7F000000u : (uint32_t) (254 - sb) << 23;
                std::memcpy(&inv, &ib, 4);
            }
            if (hh[hsoff + (size_t) i * (R / 32) + b] != sb) {   // amax across a power of two: the block's codes follow it
                ++scale_off_n;
                continue;
            }
            for (int k = 0; k < 32; ++k) {
                const uint8_t want = (uint8_t) __nv_cvt_float_to_fp8(v[k] * inv, __NV_SATFINITE, __NV_E4M3);
                const uint8_t got = hh[(size_t) i * R + b * 32 + k];
                if (got != want) (std::abs((int) got - (int) want) == 1 ? code_off : code_far)++;
            }
        }
    const int64_t n_codes = (int64_t) pairs * R;
    std::printf("moe_mxfp8 MXFP4 weights, squared-ReLU planes: %lld of %lld codes a step off, %lld further, %lld scales differ\n",
                (long long) code_off, (long long) n_codes, (long long) code_far, (long long) scale_off_n);
    const bool relu2_ok = code_far == 0 && code_off * 10000 <= n_codes && scale_off_n * 1000 <= (int64_t) pairs * (R / 32);
    for (void* q : {(void*) dw, (void*) dx, (void*) dout, da, (void*) db, (void*) dids, (void*) ddst, (void*) dblk, dh}) cudaFree(q);
    return worst < 2e-5 && same && relu2_ok ? 0 : 1;
}

// The plain and the squared-ReLU products of either weight format at every row count around the kernel's boundaries: 14
// experts of [256 x 512] with 0 to 145 rows, gathered, and scattered to the odd rows of poisoned planes. The FP32 rows
// against double precision; the planes' scales exactly those of the FP32 rows' epilogue, their codes within a step (the
// host's tanhf may differ in the last bit); the even rows untouched; a second run the same bytes (one scale writer).
int edges_section(bool w4) {
    const int R = 256, C = 512, tokens = 91;
    const std::vector<int> counts = {0, 1, 15, 16, 17, 0, 31, 32, 33, 127, 128, 129, 145, 3};
    const int n = (int) counts.size();
    std::vector<int32_t> hb(n + 1, 0);
    for (int j = 0; j < n; ++j) hb[j + 1] = hb[j] + counts[j];
    const int pairs = hb[n], out_rows = 2 * pairs + 1;
    const size_t mat = w4 ? (size_t) R * (C / 32) * sizeof(block_mxfp4) : (size_t) R * (C / 128) * sizeof(block_mxfp8);
    const size_t stride = (mat + 15) / 16 * 16;
    std::vector<uint8_t> hw((size_t) n * stride, 0);
    for (int j = 0; j < n; ++j) {
        if (w4) fill_mxfp4(hw.data() + j * stride, R, C, 900 + j);
        else {
            std::vector<uint8_t> t(mat);
            fill_blocks(t, 900 + j);
            std::memcpy(hw.data() + j * stride, t.data(), mat);
        }
    }
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * C);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = 2 * (pairs - 1 - i) + 1; }
    std::vector<void*> mem;
    const auto up = [&](const void* h, size_t bytes) {
        void* d;
        ck(cudaMalloc(&d, bytes), "malloc");
        mem.push_back(d);
        if (h) ck(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice), "copy");
        return d;
    };
    const size_t pb = mx::act_bytes(out_rows, R);
    void *da = up(nullptr, mx::act_bytes(tokens, C)), *dh = up(nullptr, pb);
    mx::Product p{};
    p.base = (const uint8_t*) up(hw.data(), hw.size()); p.stride = stride; p.w_rows = R; p.w_cols = C; p.n = n;
    p.act = da; p.act_rows = tokens; p.bounds = (const int32_t*) up(hb.data(), (n + 1) * 4);
    int32_t* blk = (int32_t*) up(nullptr, (n + 1) * 4);
    p.blk_off = blk; p.blocks = mx::max_blocks(pairs, n); p.ids = (const int32_t*) up(hids.data(), pairs * 4);
    p.dst_ids = (const int32_t*) up(hdst.data(), pairs * 4); p.dst = (float*) up(nullptr, (size_t) out_rows * R * 4);
    p.ld_dst = R; p.w_mxfp4 = w4;
    mx::plan_blocks(p.bounds, n, blk, nullptr);
    mx::quantize_tokens((const float*) up(hx.data(), hx.size() * 4), tokens, C, C, da, nullptr);
    mx::run(p, nullptr);
    std::vector<uint8_t> ha(mx::act_bytes(tokens, C));
    std::vector<float> hout((size_t) out_rows * R);
    ck(cudaMemcpy(ha.data(), da, ha.size(), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(hout.data(), p.dst, hout.size() * 4, cudaMemcpyDeviceToHost), "copy");
    const size_t soff = ((size_t) tokens * C + 15) & ~(size_t) 15;
    double worst = 0.0;
    for (int j = 0; j < n; ++j)
        for (int i = hb[j]; i < hb[j + 1]; ++i)
            for (int r = 0; r < R; ++r) {
                double sum = 0.0;
                for (int b = 0; b < C / 32; ++b) {
                    double part = 0.0, ws;
                    const uint8_t* a = ha.data() + (size_t) hids[i] * C + b * 32;
                    if (w4) {
                        const auto& wb = reinterpret_cast<const block_mxfp4*>(hw.data() + j * stride)[(size_t) r * (C / 32) + b];
                        for (int k = 0; k < 32; ++k) part += e4m3_d(a[k]) * e2m1_d(k < 16 ? wb.qs[k] & 15 : wb.qs[k - 16] >> 4);
                        ws = ue8m0_d(wb.e);
                    } else {
                        const auto& wb = reinterpret_cast<const block_mxfp8*>(hw.data() + j * stride)[(size_t) r * (C / 128) + b / 4];
                        for (int k = 0; k < 32; ++k) part += e4m3_d(a[k]) * e4m3_d(wb.qs[(b % 4) * 32 + k]);
                        ws = ue8m0_d(wb.d[b % 4]);
                    }
                    sum += part * ue8m0_d(ha[soff + (size_t) hids[i] * (C / 32) + b]) * ws;
                }
                const double got = hout[(size_t) hdst[i] * R + r];
                worst = std::max(worst, std::isfinite(got) ? std::abs(got - sum) / std::max(1.0, std::abs(sum)) : 1e9);
            }
    mx::Product f = p;
    const float cap = 2.0f;
    f.dst = nullptr; f.relu2_act = dh; f.relu2_rows = out_rows; f.relu2_cap = cap;
    std::vector<uint8_t> hh(pb), again(pb);
    for (std::vector<uint8_t>* o : {&hh, &again}) {
        ck(cudaMemset(dh, 0xA5, pb), "poison");
        mx::run(f, nullptr);
        ck(cudaMemcpy(o->data(), dh, pb, cudaMemcpyDeviceToHost), "copy");
    }
    const size_t hs = ((size_t) out_rows * R + 15) & ~(size_t) 15;
    int64_t off1 = 0, far = 0, scales = 0, stray = 0;
    for (int i = 0; i < out_rows; ++i)
        for (int b = 0; b < R / 32; ++b) {
            const uint8_t* q = hh.data() + (size_t) i * R + b * 32;
            const uint8_t s = hh[hs + (size_t) i * (R / 32) + b];
            if (i % 2 == 0) {
                for (int k = 0; k < 32; ++k) stray += q[k] != 0xA5;
                stray += s != 0xA5;
                continue;
            }
            float v[32], amax = 0.0f, inv = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const float c = std::fmax(cap * std::tanh(hout[(size_t) i * R + b * 32 + k] / cap), 0.0f);
                v[k] = c * c;
                amax = std::fmax(amax, v[k]);
            }
            int sb = 0;
            if (amax > 0.0f) {
                int e;
                const float m = std::frexp(amax * (1.0f / 448.0f), &e);   // ceil(log2)
                sb = std::max(0, std::min(254, (m == 0.5f ? e - 1 : e) + 127));
                inv = std::ldexp(1.0f, 127 - sb);
            }
            if (s != sb) { ++scales; continue; }
            for (int k = 0; k < 32; ++k) {
                const int want = (uint8_t) __nv_cvt_float_to_fp8(v[k] * inv, __NV_SATFINITE, __NV_E4M3);
                if (q[k] != want) (std::abs(q[k] - want) == 1 ? off1 : far)++;
            }
        }
    const bool same = hh == again, ok = worst < 2e-5 && !far && !scales && !stray && same && off1 * 10000 <= (int64_t) pairs * R;
    std::printf("moe_mxfp8 %s edges, 0..145 rows an expert: max_rel=%.3e; planes: %lld of %lld codes a step off, %lld further, "
                "%lld scales differ, %lld stray writes, rerun %s: %s\n", w4 ? "MXFP4" : "MXFP8", worst, (long long) off1,
                (long long) pairs * R, (long long) far, (long long) scales, (long long) stray, same ? "same" : "DIFFERS",
                ok ? "ok" : "FAIL");
    for (void* d : mem) cudaFree(d);
    return ok ? 0 : 1;
}

// The expert products at Mistral 5 Nano's shapes as expert_products issues them - up [4096 x 768] with the squared-ReLU
// planes, down [768 x 4096] from them - and the plain up beside them: `rows` tokens x 10 of 512 experts, the pairs spread
// evenly or skewed (expert j's share ~ 1 / (j + 8)). scalar: also the scalar kernel, a few seconds.
void mxfp4_bench(int rows, bool skew, bool scalar) {
    const int n = 512, pairs = rows * 10, L = 768, F = 4096;
    const size_t up = (size_t) F * (L / 32) * 17, dn = (size_t) L * (F / 32) * 17, stride = (up + dn + 15) / 16 * 16;
    std::vector<void*> mem;
    const auto get = [&](size_t bytes, int fill) {
        void* d;
        ck(cudaMalloc(&d, bytes), "malloc bench");
        ck(cudaMemset(d, fill, bytes), "memset bench");
        mem.push_back(d);
        return d;
    };
    std::vector<int32_t> hb(n + 1, 0), hids(pairs);
    double total = 0.0, run = 0.0;
    for (int j = 0; j < n; ++j) total += skew ? 1.0 / (j + 8) : 1.0;
    for (int j = 0; j < n; ++j) {
        run += skew ? 1.0 / (j + 8) : 1.0;
        hb[j + 1] = j + 1 == n ? pairs : (int32_t) (run / total * pairs);
    }
    for (int i = 0; i < pairs; ++i) hids[i] = i % rows;
    auto* db = (int32_t*) get((n + 1) * 4, 0);
    auto* dids = (int32_t*) get((size_t) pairs * 4, 0);
    auto* dblk = (int32_t*) get((n + 1) * 4, 0);
    ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dids, hids.data(), (size_t) pairs * 4, cudaMemcpyHostToDevice), "copy");
    mx::plan_blocks(db, n, dblk, nullptr);
    void* dah = get(mx::act_bytes(pairs, F), 0x30);
    mx::Product u{};
    u.base = (const uint8_t*) get((size_t) n * stride, 0x22); u.stride = stride; u.w_rows = F; u.w_cols = L; u.n = n;
    u.act = get(mx::act_bytes(rows, L), 0x30); u.act_rows = rows; u.bounds = db; u.blk_off = dblk;
    u.blocks = mx::max_blocks(pairs, n); u.ids = dids; u.dst = (float*) get((size_t) pairs * F * 4, 0); u.ld_dst = F;
    u.w_mxfp4 = true;
    mx::Product fu = u;
    fu.dst = nullptr; fu.relu2_act = dah; fu.relu2_rows = pairs; fu.relu2_cap = 10.0f;
    mx::Product d = u;
    d.w_off = up; d.w_rows = L; d.w_cols = F; d.act = dah; d.act_rows = pairs; d.ids = nullptr; d.ld_dst = L;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const auto time = [&](const char* name, const mx::Product& pr, int reps) {
        std::vector<float> t;
        for (int i = 0; i < reps + 1; ++i) {
            cudaEventRecord(a);
            mx::run(pr, nullptr);
            cudaEventRecord(b);
            ck(cudaEventSynchronize(b), "bench");
            float ms;
            cudaEventElapsedTime(&ms, a, b);
            if (i) t.push_back(ms);
        }
        std::sort(t.begin(), t.end());
        const float ms = t[t.size() / 2];
        std::printf("mxfp4 %-22s %5d tok x 10 of 512 %-6s: %9.3f ms (%6.1f TOP/s)\n", name, rows, skew ? "skewed" : "even", ms,
                    2.0 * pairs * (double) L * F / (ms * 1e9));
    };
    time("up, plain FP32", u, 5);
    time("up, squared-ReLU planes", fu, 5);
    time("down", d, 5);
    if (scalar) {
        mx::set_scalar_reference(true);
        time("up planes, scalar", fu, 1);
        mx::set_scalar_reference(false);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    for (void* m : mem) cudaFree(m);
}

// The dense MXFP8 products of a prompt chunk (one matrix, 1,884 rows), tensor cores and scalar.
void mxfp8_dense_bench() {
    const int rows = 1884, K = 3072;
    for (const int R : {3072, 12288, 18432}) {
        uint8_t* w; void* act; float* y; int32_t *db, *dblk;
        const size_t wb = (size_t) R * (K / 128) * 132;
        ck(cudaMalloc(&w, wb), "malloc"); ck(cudaMemset(w, 0x38, wb), "memset");
        ck(cudaMalloc(&act, mx::act_bytes(rows, K)), "malloc"); ck(cudaMemset(act, 0x30, mx::act_bytes(rows, K)), "memset");
        ck(cudaMalloc(&y, (size_t) rows * R * 4), "malloc");
        ck(cudaMalloc(&db, 8), "malloc"); ck(cudaMalloc(&dblk, 8), "malloc");
        const int32_t hb[2] = {0, rows};
        ck(cudaMemcpy(db, hb, 8, cudaMemcpyHostToDevice), "copy");
        mx::plan_blocks(db, 1, dblk, nullptr);
        mx::Product p{};
        p.base = w; p.w_rows = R; p.w_cols = K; p.n = 1; p.act = act; p.act_rows = rows; p.bounds = db; p.blk_off = dblk;
        p.blocks = mx::max_blocks(rows, 1); p.dst = y; p.ld_dst = R;
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        float ms[2];
        for (int sc = 0; sc < 2; ++sc) {
            mx::set_scalar_reference(sc == 1);
            mx::run(p, nullptr);
            cudaEventRecord(a);
            const int reps = sc ? 1 : 5;
            for (int i = 0; i < reps; ++i) mx::run(p, nullptr);
            cudaEventRecord(b); ck(cudaEventSynchronize(b), "bench");
            cudaEventElapsedTime(&ms[sc], a, b); ms[sc] /= (float) reps;
        }
        mx::set_scalar_reference(false);
        std::printf("mxfp8 dense [%5d x %d] x %d rows: %8.3f ms, scalar %9.3f ms (%.1fx)\n", R, K, rows, ms[0], ms[1], ms[1] / ms[0]);
        cudaEventDestroy(a); cudaEventDestroy(b);
        for (void* q : {(void*) w, act, (void*) y, (void*) db, (void*) dblk}) cudaFree(q);
    }
}
}  // namespace
int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;

    if (argc > 1 && std::strcmp(argv[1], "--edges") == 0) return edges_section(true) + edges_section(false);   // for the sanitizer
    if (argc > 1 && std::strcmp(argv[1], "--bench-mistral") == 0) {   // about 2.4 GiB of card memory
        mxfp4_bench(1884, false, true);
        mxfp4_bench(1884, true, true);
        mxfp8_dense_bench();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const int E = 2304, F = 1152, n = 128, rows = 4096, k_used = 8, pairs = rows * k_used;
        const size_t gu_bytes = (size_t) (2 * F) * (E / 128) * sizeof(block_mxfp8);
        const size_t d_bytes = (size_t) E * (F / 128) * sizeof(block_mxfp8);
        const size_t blob = gu_bytes + d_bytes;
        const size_t stride = ((blob + 15) / 16) * 16;
        uint8_t* dw; cudaMalloc(&dw, (size_t) n * stride + 64); cudaMemset(dw, 0x38, (size_t) n * stride);
        float *dx, *dout; cudaMalloc(&dx, (size_t) rows * E * 4); cudaMalloc(&dout, (size_t) pairs * E * 4);
        uint16_t* dh16; cudaMalloc(&dh16, (size_t) pairs * F * 2);
        void *da_x, *da_h;
        cudaMalloc(&da_x, mx::act_bytes(rows, E));
        cudaMalloc(&da_h, mx::act_bytes(pairs, F));
        std::vector<int32_t> hb(n + 1), hids(pairs), hdst(pairs);
        for (int j = 0; j <= n; ++j) hb[j] = j * (pairs / n);
        for (int i = 0; i < pairs; ++i) { hids[i] = i % rows; hdst[i] = i; }
        int32_t *db, *dids, *ddst, *dtile, *dblk;
        cudaMalloc(&db, (n + 1) * 4); cudaMalloc(&dids, pairs * 4); cudaMalloc(&ddst, pairs * 4);
        cudaMalloc(&dtile, (n + 1) * 4); cudaMalloc(&dblk, (n + 1) * 4);
        cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice);
        mx::plan_blocks(db, n, dblk, nullptr);

        mx::Product gu{};
        gu.base = dw; gu.stride = stride; gu.w_off = 0; gu.w_rows = 2 * F; gu.w_cols = E; gu.n = n;
        gu.act = da_x; gu.act_rows = rows; gu.bounds = db; gu.blk_off = dblk; gu.blocks = mx::max_blocks(pairs, n);
        gu.ids = dids; gu.dst_f16 = dh16; gu.ld_dst = F; gu.swiglu = true; gu.gate_softcap = 15.0f; gu.up_softcap = 15.0f;

        mx::Product dn{};
        dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = E; dn.w_cols = F; dn.n = n;
        dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = mx::max_blocks(pairs, n);
        dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = E; dn.swiglu = false;

        mx::quantize_tokens(dx, rows, E, E, da_x, nullptr);
        mx::run(gu, nullptr);
        mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
        mx::run(dn, nullptr);
        cudaDeviceSynchronize();

        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        auto meas = [&](const char* label, double ops, auto fn) {
            cudaEventRecord(a);
            for (int i = 0; i < 10; ++i) fn();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); ms /= 10.0f;
            std::printf("%-14s: %7.1f us (%5.1f TOP/s)\n", label, ms * 1e3, ops / (ms * 1e9));
        };
        meas("quant_x", 0.0, [&]{ mx::quantize_tokens(dx, rows, E, E, da_x, nullptr); });
        meas("gu+swiglu", 2.0 * pairs * (2 * F) * E, [&]{ mx::run(gu, nullptr); });
        meas("quant_h16", 0.0, [&]{ mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr); });
        meas("down", 2.0 * pairs * E * F, [&]{ mx::run(dn, nullptr); });
        meas("full_layer", 2.0 * pairs * (3 * F) * E, [&]{
            mx::quantize_tokens(dx, rows, E, E, da_x, nullptr);
            mx::run(gu, nullptr);
            mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
            mx::run(dn, nullptr);
        });
        return 0;
    }

    // Full parity test: 3 experts, uneven row counts (0, 67, 135 rows -> tests 0-row, 1-tile, 2-tile, tail masking)
    const int E = 256, F = 128, n = 3, tokens = 91;
    const int counts[3] = {0, 67, 271};
    const int pairs = counts[0] + counts[1] + counts[2];
    const size_t gu_bytes = (size_t) (2 * F) * (E / 128) * sizeof(block_mxfp8);
    const size_t d_bytes = (size_t) E * (F / 128) * sizeof(block_mxfp8);
    const size_t stride = ((gu_bytes + d_bytes + 15) / 16) * 16;

    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) {
        std::vector<uint8_t> tmp(gu_bytes + d_bytes);
        fill_blocks(tmp, 100 + j);
        std::memcpy(hw.data() + j * stride, tmp.data(), tmp.size());
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * E);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hb = {0, counts[0], counts[0] + counts[1], pairs};
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = pairs - 1 - i; }

    uint8_t* dw; float *dx, *dout; uint16_t* dh16; void *da_x, *da_h;
    int32_t *db, *dids, *ddst, *dtile, *dblk;
    ck(cudaMalloc(&dw, hw.size()), "malloc dw"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy dw");
    ck(cudaMalloc(&dx, hx.size() * 4), "malloc dx"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy dx");
    ck(cudaMalloc(&dh16, (size_t) pairs * F * 2), "malloc dh16");
    ck(cudaMalloc(&dout, (size_t) pairs * E * 4), "malloc dout");
    ck(cudaMalloc(&da_x, mx::act_bytes(tokens, E)), "malloc da_x");
    ck(cudaMalloc(&da_h, mx::act_bytes(pairs, F)), "malloc da_h");
    ck(cudaMalloc(&db, 4 * 4), "malloc db"); ck(cudaMemcpy(db, hb.data(), 16, cudaMemcpyHostToDevice), "copy db");
    ck(cudaMalloc(&dids, pairs * 4), "malloc dids"); ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy dids");
    ck(cudaMalloc(&ddst, pairs * 4), "malloc ddst"); ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy ddst");
    ck(cudaMalloc(&dtile, 16), "malloc dtile"); ck(cudaMalloc(&dblk, 16), "malloc dblk");

    mx::plan_blocks(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, E, E, da_x, nullptr);

    mx::Product gu{};
    gu.base = dw; gu.stride = stride; gu.w_off = 0; gu.w_rows = 2 * F; gu.w_cols = E; gu.n = n;
    gu.act = da_x; gu.act_rows = tokens; gu.bounds = db; gu.blk_off = dblk; gu.blocks = mx::max_blocks(pairs, n);
    gu.ids = dids; gu.dst_f16 = dh16; gu.ld_dst = F; gu.swiglu = true; gu.gate_softcap = 15.0f; gu.up_softcap = 15.0f;
    mx::run(gu, nullptr);

    mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
    mx::Product dn{};
    dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = E; dn.w_cols = F; dn.n = n;
    dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = mx::max_blocks(pairs, n);
    dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = E; dn.swiglu = false;
    mx::run(dn, nullptr);
    ck(cudaDeviceSynchronize(), "sync parity");

    // Read back quantized activations and outputs and compare against double-precision CPU reference on the exact same MXFP8 codes
    const size_t ax_bytes = mx::act_bytes(tokens, E);
    const size_t ah_bytes = mx::act_bytes(pairs, F);
    std::vector<uint8_t> hax(ax_bytes), hah(ah_bytes);
    std::vector<uint16_t> hh16((size_t) pairs * F);
    std::vector<float> hout((size_t) pairs * E);
    ck(cudaMemcpy(hax.data(), da_x, ax_bytes, cudaMemcpyDeviceToHost), "copy hax");
    ck(cudaMemcpy(hah.data(), da_h, ah_bytes, cudaMemcpyDeviceToHost), "copy hah");
    ck(cudaMemcpy(hh16.data(), dh16, hh16.size() * 2, cudaMemcpyDeviceToHost), "copy hh16");
    ck(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost), "copy hout");

    const size_t ax_soff = ((size_t) tokens * E + 15) & ~(size_t) 15;
    const size_t ah_soff = ((size_t) pairs * F + 15) & ~(size_t) 15;
    auto dot_row = [](const uint8_t* ac, const uint8_t* as, const block_mxfp8* wb, int cols) {
        double sum = 0.0;
        for (int b = 0; b < cols / 128; ++b) {
            for (int sb = 0; sb < 4; ++sb) {
                double d_a = ue8m0_d(as[b * 4 + sb]);
                double d_w = ue8m0_d(wb[b].d[sb]);
                double part = 0.0;
                for (int k = 0; k < 32; ++k) part += e4m3_d(ac[b * 128 + sb * 32 + k]) * e4m3_d(wb[b].qs[sb * 32 + k]);
                sum += part * d_a * d_w;
            }
        }
        return sum;
    };

    double max_h_err = 0.0, max_d_err = 0.0;
    int non_finite = 0;
    for (int j = 0; j < n; ++j) {
        const uint8_t* w_gu = hw.data() + j * stride;
        const uint8_t* w_dn = w_gu + gu_bytes;
        const int row_blks_gu = E / 128, row_blks_dn = F / 128;
        for (int i = hb[j]; i < hb[j + 1]; ++i) {
            const int tk = hids[i];
            for (int r = 0; r < F; ++r) {
                const double g = dot_row(hax.data() + tk * E, hax.data() + ax_soff + tk * (E / 32),
                                         reinterpret_cast<const block_mxfp8*>(w_gu) + r * row_blks_gu, E);
                const double u = dot_row(hax.data() + tk * E, hax.data() + ax_soff + tk * (E / 32),
                                         reinterpret_cast<const block_mxfp8*>(w_gu) + (F + r) * row_blks_gu, E);
                const double ref_h = (15.0 * std::tanh(g / 15.0)) * (1.0 / (1.0 + std::exp(-g))) * (15.0 * std::tanh(u / 15.0));
                const double got_h = h2d(hh16[(size_t) i * F + r]);
                const double err = std::abs(got_h - ref_h) / std::max(1.0, std::abs(ref_h));
                if (!std::isfinite(got_h) || !std::isfinite(err)) ++non_finite;
                else max_h_err = std::max(max_h_err, err);
            }
            const int out_r = hdst[i];
            for (int r = 0; r < E; ++r) {
                const double ref_d = dot_row(hah.data() + i * F, hah.data() + ah_soff + i * (F / 32),
                                             reinterpret_cast<const block_mxfp8*>(w_dn) + r * row_blks_dn, F);
                const double got_d = (double) hout[(size_t) out_r * E + r];
                const double err = std::abs(got_d - ref_d) / std::max(1.0, std::abs(ref_d));
                if (!std::isfinite(got_d) || !std::isfinite(err)) ++non_finite;
                else max_d_err = std::max(max_d_err, err);
            }
        }
    }
    ck(cudaGetLastError(), "final");
    std::printf("moe_mxfp8 parity: max_h_rel=%.3e (fp16), max_down_rel=%.3e (fp32), non_finite=%d\n", max_h_err, max_d_err, non_finite);
    if (non_finite > 0 || !std::isfinite(max_h_err) || !std::isfinite(max_d_err) || max_h_err > 2e-3 || max_d_err > 2e-5) {
        std::printf("FAIL parity!\n");
        return 1;
    }
    if (mxfp4_section() != 0) {
        std::printf("FAIL MXFP4 weights!\n");
        return 1;
    }
    if (edges_section(true) + edges_section(false) != 0) {
        std::printf("FAIL edges!\n");
        return 1;
    }
    std::printf("moe_mxfp8_test: PASS\n");
    return 0;
}
