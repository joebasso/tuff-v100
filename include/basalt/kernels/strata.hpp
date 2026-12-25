// strata.hpp - Strata Compact's expert matrices (tools/convert_compact.py writes the pack): S2_E8P and S3_K beside MXFP4.
// A matrix W in S2_E8P or S3_K is stored as code = W H, H the normalised Walsh-Hadamard transform of each 128 inputs, so
// W x = code (H x). Layout: codes [rows][cols / 64], then scales [rows][cols / 256]{fp16 D, u8 u[4]}; a group of 64 has the
// scale D u / 255.
// The two formats are Strata's (https://github.com/Niko1221/Strata, MIT, Copyright (c) 2026 Niko1221 and the Strata
// contributors): see NOTICES.md and THIRD_PARTY_LICENSES. The kernels here are written for this engine.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

constexpr int kTypeMx4 = 39;                      ///< ggml's MXFP4
constexpr int kTypeS2 = 1002, kTypeS3 = 1003;     ///< not ggml types: this pack's own ids
constexpr int kActStrata = 1000;                  ///< NativeFmt::gu_act / d_act of a transformed int8 activation

constexpr bool strata_type(int t) { return t == kTypeS2 || t == kTypeS3; }
/// Bytes a row takes in codes and scales together (they are not side by side: the scales follow all the codes).
constexpr size_t strata_row_bytes(int t, int64_t cols) {
    return t == kTypeMx4 ? (size_t) (cols / 32) * 17 : (size_t) (cols / 64) * (t == kTypeS2 ? 16 : 24) + (size_t) (cols / 256) * 6;
}
/// A matrix's codec in the low bits of its card address (blobs lie at multiples of 256, W2 at a multiple of 16).
constexpr unsigned strata_tag(int t) { return t == kTypeS2 ? 1u : t == kTypeS3 ? 2u : 0u; }

namespace cpu {
bool strata_ok();                                  ///< AVX-512 with VNNI
void strata_set_table(const uint8_t* e8p);         ///< the pack's 256 x 8 magnitudes
size_t strata_act_bytes(int64_t n);
void strata_prep(const float* x, int n, void* act);   ///< act: 64-byte aligned, strata_act_bytes(n)
/// out[t][r] = W_r . x_t for rows [r0, r1); a token's bits do not depend on nt or the range.
void strata_rows(int type, const uint8_t* m, int nrow, int cols, const void* const* act, int nt, float* const* out, int r0, int r1);
void strata_relu2(float* v, int r0, int r1, float cap);   ///< v = relu(cap tanh(v / cap))^2
}  // namespace cpu

/// The magnitudes on the current device; false when they did not get there.
bool compact_set_table(const uint8_t* e8p);

/// A decode window's experts: pair p = row k + slot takes expert ids[p], blob tab[e] = address | tag(W1) | tag(W2) << 2
/// (0: off the card, its row of `out` is left alone). x [rows][lt] floats, out [rows k][lt].
size_t compact_decode_scratch(int64_t rows, int k, int64_t lt, int64_t ff);
void compact_decode(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int lt, int ff, float cap,
                    void* scratch, float* out, void* stream);

/// A prompt chunk's experts on the tensor cores. compact_latent rounds the rows to fp16, plain and transformed.
size_t compact_latent_bytes(int64_t rows, int64_t lt);
void compact_latent(const float* lat, int rows, int lt, void* planes, void* stream);
struct CompactProducts {
    const unsigned long long *up = nullptr, *dn = nullptr;   ///< [n_expert] W1's and W2's address | its own tag
    const void* planes = nullptr;                            ///< compact_latent's, of plane_rows rows
    int64_t plane_rows = 0;
    int row0 = 0, rows = 0, k = 0, n_expert = 0;             ///< the rows [row0, row0 + rows) of the planes
    const int32_t *bounds = nullptr, *blk = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr;   ///< moe_sort's, plan_blocks'
    int64_t blocks = 0;
    int lt = 0, ff = 0;
    float cap = 0;
    void* h = nullptr;                                       ///< [rows k][ff] fp16
    float* out = nullptr;                                    ///< [rows k][lt]
};
void compact_products(const CompactProducts& p, void* stream);

}  // namespace basalt::kernels
