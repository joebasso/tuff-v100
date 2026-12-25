// src/kernels/cuda/mx_tiled.cuh - the Volta tensor-core tiled dense MXFP8 x Q8_1 window product (type 46).
//
// A block of four warps owns a 16-output-row x 16-token-column tile, each warp a quarter of its groups, on mma.sync.aligned.m8n8k4 (mma884.cuh, HMMA.884 on sm_70):
// a warp's four products cover the tile's four 8x8 quadrants (product p: token columns (p>>1)*8..+8, output rows
// (p&1)*8..+8), each product's fragments following the on-card-verified mma884 layout. A holds the Q8_1 activation
// codes (token columns as A rows), B holds the MXFP8 E4M3 codes (output rows as B columns).
//
// The bits are the software kernel's (native_mmvq_mx.cu's mx_mmvq_stage), at any width. Both compute, for every
// output, 32 partial sums - quarter q = group % 4, step j = 0..7 of the group's 32 values - each the fp32 fma chain,
// in group order, of (d_x d_w) times the step's 4-value dot, and add them up in one tree: the steps of a quarter
// (4 apart, 2, 1), then quarters (0 + 2) + (1 + 3). The 4-value dot is exact, rounded once to fp32. HMMA.884 does not
// round that way (on the card it matches neither an fma chain nor a single rounding), so the int8 operand is split into
// nibbles, 16 hi + lo: either part's dot is exact in fp32 and one fma joins them with the single rounding.
// A warp holds one quarter's 8 partial sums an output; the quarters meet in shared memory.
#pragma once

#include "basalt/kernels/mma884.cuh"
#include "basalt/kernels/mx_half_decode.cuh"
#include "mx_mma.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::kernels::mxtiled {

constexpr int kWarps = 4;   // a tile's warps, one a quarter

// Warp q's part of the tile, and after the barrier its share of the results: output rows [row0, row0 + 16) of W (row stride w_row_stride bytes) against token columns
// [col0, min(col0 + 16, ncols)) of the Q8_1 columns X (column stride x_col_stride words), into Y (column stride
// n_out floats).
__device__ __forceinline__ void mx_tiled_warp(const uint8_t* __restrict__ W, int64_t w_row_stride,
                                              const uint32_t* __restrict__ X, int64_t x_col_stride,
                                              float* __restrict__ Y, int n_in, int n_out, int ncols, int row0,
                                              int col0, int lane, int q, float (*quarter)[32][8]) {
    // This lane's product, its fragment row (A: token column) and column (B: output row), and its accumulators'
    // rows and columns (mma884.cuh's verified layout).
    const int p = (lane >> 2) & 3;
    const int ab = mma884_ab_index(lane);
    const int tok_base = (p >> 1) * 8;
    const int out_base = (p & 1) * 8;
    const int tok = col0 + tok_base + ab;
    const uint8_t* w_row = W + (int64_t)(row0 + out_base + ab) * w_row_stride;
    // Token columns past the last read the last one (never past it) and contribute zeros.
    const bool tok_ok = tok < ncols;
    const uint32_t* x_col = X + (int64_t)(tok_ok ? tok : ncols - 1) * x_col_stride;
    // The accumulators' activation scales: token columns col0 + ra and + 2 (the low half of the group's first word);
    // their weight scales: output rows row0 + out_base + (lane & 2) + {0, 1, 4, 5}.
    const int ra = tok_base + (lane & 1) + 4 * (lane >> 4);
    const uint32_t* xs0 = X + (int64_t) min(col0 + ra, ncols - 1) * x_col_stride;
    const uint32_t* xs1 = X + (int64_t) min(col0 + ra + 2, ncols - 1) * x_col_stride;
    const uint8_t* ws = W + (int64_t)(row0 + out_base + (lane & 2)) * w_row_stride;

    const int nblk = n_in / 128;
    {
        float part[8][8] = {};   // [step][accumulator]
        for (int b = 0; b < nblk; ++b) {
            const uint32_t* xg = x_col + 9 * (4 * b + q) + 1;
            const uint32_t* wg = reinterpret_cast<const uint32_t*>(w_row + (int64_t) b * 132 + 4 + 32 * q);
            const float sa[2] = {__half2float(__ushort_as_half((unsigned short) __ldg(xs0 + 9 * (4 * b + q)))),
                                 __half2float(__ushort_as_half((unsigned short) __ldg(xs1 + 9 * (4 * b + q))))};
            const uint8_t* sb = ws + (int64_t) b * 132 + q;
            const float sw[4] = {mxmma::ue8m0_f32(__ldg(sb)), mxmma::ue8m0_f32(__ldg(sb + w_row_stride)),
                                 mxmma::ue8m0_f32(__ldg(sb + 4 * w_row_stride)),
                                 mxmma::ue8m0_f32(__ldg(sb + 5 * w_row_stride))};
            float scale[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) scale[i] = sa[(i >> 1) & 1] * sw[((i & 4) >> 1) + (i & 1)];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t hi[2], lo[2], b0, b1;
                mxhalf::s8x4_split(tok_ok ? __ldg(xg + j) : 0u, hi, lo);
                mxhalf::e4m3x4(__ldg(wg + j), b0, b1);
                float dh[8] = {}, dl[8] = {};
                mma884(dh, hi[0], hi[1], b0, b1);
                mma884(dl, lo[0], lo[1], b0, b1);
#pragma unroll
                for (int i = 0; i < 8; ++i) part[j][i] = fmaf(scale[i], fmaf(16.0f, dh[i], dl[i]), part[j][i]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            quarter[q][lane][i] = ((part[0][i] + part[4][i]) + (part[2][i] + part[6][i])) +
                            ((part[1][i] + part[5][i]) + (part[3][i] + part[7][i]));
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 2; ++e) {   // each warp adds up and writes two of the lane's eight accumulators
        const int i = 2 * q + e;
        const int t = col0 + tok_base + mma884_c_row(lane, i);
        if (t < ncols)
            Y[(int64_t) t * n_out + row0 + out_base + mma884_c_col(lane, i)] =
                (quarter[0][lane][i] + quarter[2][lane][i]) + (quarter[1][lane][i] + quarter[3][lane][i]);
    }
}

}  // namespace basalt::kernels::mxtiled