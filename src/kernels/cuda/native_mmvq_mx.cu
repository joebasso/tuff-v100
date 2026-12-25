// Volta MXFP8 and BF16 projections over Q8_1 activations. One warp
// reduces a row with a fixed tree independent of the number of columns.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/mx_half_decode.cuh"
#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::kernels {

// Defined in native_mmvq_mx_tiled.cu: the tiled tensor-core product for 2..16 columns.
void launch_mx_tiled(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes
constexpr int kRowsPerBlock = 16;

// The tiled tensor-core product's selection. Both kernels give the same bits, so the choice is speed alone. Measured
// on the real Mistral shapes (mmvq_mx_tiled_parity --bench): the tiled one is level or ahead from 4 token columns on
// all eight (1.0x-1.5x at 4 columns, 3.1x-4.7x at 16) and behind at 1-2 columns. native_mmvq_set_mx_tiled forces it on
// or off for tests.
enum { kMxTiledAuto = 0, kMxTiledOn = 1, kMxTiledOff = 2 };
std::atomic<int> mx_tiled_mode{kMxTiledAuto};

// The measured winning region: enough token columns to amortize loading the weights once for the whole tile, at no
// fewer output rows than the smallest shape measured.
bool mx_tiled_wins(int n_out, int ncols) { return n_out >= 512 && ncols >= 4; }
bool mx_tiled_use(int n_out, int ncols) {
    const int mode = mx_tiled_mode.load(std::memory_order_relaxed);
    return mode == kMxTiledOn || (mode == kMxTiledAuto && mx_tiled_wins(n_out, ncols));
}

template <int TY>
__host__ __device__ constexpr int64_t row_bytes(int n_in) {
    return TY == 46 ? (int64_t) n_in / 128 * kMxBlock : (int64_t) n_in * 2;
}

int device_sms(cudaStream_t stream) {
    static std::atomic<int> known[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        // cudaStreamGetDevice is disallowed on a capturing stream (even under Relaxed mode) and invalidates the
        // capture; fall through to cudaGetDevice while capturing.
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    if (dev < 0 || dev >= 64) return 0;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

/// Stage: rows [row0, row0 + RPB) of `w_base` times columns [col0, col0 + 8 CT) of `x_base` (column c at
/// `x_base + c * x_col_words`), written to `y_base + (col0 + col) * y_col_stride + row0 + row`.
/// WPB is 8 (4 chains/warp), 16 (2 chains/warp), or 32 (1 chain/warp); RPB is 8 or 16 rows/block.
/// BF16_U4 uses 16-byte cache-streaming loads for BF16. GATHER: the block's rows are w_base's rows gather[row0 + i]
/// (written at row0 + i as before), each the bits it has in place.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, bool GATHER = false>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ w_base, const uint32_t* __restrict__ x_base,
                                              float* __restrict__ y_base, int n_in, int ncols, int64_t x_col_words,
                                              int64_t y_col_stride, int row0, int col0, int tid, float* s_part,
                                              const int* __restrict__ gather = nullptr) {
    // One Volta warp owns an output. Eight lanes each consume a Q8_1
    // block, four weight bytes per lane, with no padded activation columns.
    const int lane=tid&31, warp=tid>>5, q=lane/8, sub=lane%8;
    const int nc=min(ncols-col0,8*CT);
    for(int item=warp;item<RPB*nc;item+=WPB) {
        const int row=row0+item%RPB, col=col0+item/RPB;
        const auto* w=w_base+int64_t(GATHER ? gather[row] : row)*row_bytes<TY>(n_in);
        const auto* x=x_base+int64_t(col)*x_col_words;
        float sum=0;
        for(int u=q;u<n_in/32;u+=4){
            uint32_t xv=__ldg(x+9*u+1+sub);
            float scale=__half2float(__ushort_as_half(uint16_t(__ldg(x+9*u))));
            float d=0;
            if constexpr(TY==46){
                const uint8_t* blk=w+(u/4)*kMxBlock;
                scale*=mxmma::ue8m0_f32(__ldg(blk+q));
                uint32_t v=__ldg(reinterpret_cast<const uint32_t*>(blk+4)+lane);
                int e=0;   // the 4-value dot exactly, in units of 2^-9 (|e| < 2^27), rounded once: mx_tiled.cuh's bits
                #pragma unroll
                for(int j=0;j<4;j++) e+=mxhalf::e4m3_fixed(v,j)*int(int8_t(xv>>(8*j)));
                d=float(e)*0.001953125f;
            } else {
                const uint2 v=__ldg(reinterpret_cast<const uint2*>(w)+u*8+sub);
                #pragma unroll
                for(int j=0;j<4;j++){
                    unsigned code=((j<2?v.x:v.y)>>(16*(j%2)))&65535;
                    d=fmaf(__uint_as_float(code<<16),float(int8_t(xv>>(8*j))),d);
                }
            }
            sum=fmaf(scale,d,sum);
        }
        if constexpr(TY==46){   // a quarter's 8 lanes, then the quarters: the tree mx_tiled.cuh adds in
            sum+=__shfl_down_sync(0xffffffffu,sum,4);
            sum+=__shfl_down_sync(0xffffffffu,sum,2);
            sum+=__shfl_down_sync(0xffffffffu,sum,1);
            sum+=__shfl_down_sync(0xffffffffu,sum,16);
            sum+=__shfl_down_sync(0xffffffffu,sum,8);
        } else {
            #pragma unroll
            for(int step=16;step;step/=2) sum+=__shfl_down_sync(0xffffffffu,sum,step);
        }
        if(!lane) y_base[int64_t(col)*y_col_stride+row]=sum;
    }
}

/// Rows [RPB * blockIdx.x, + RPB) times columns [8 CT blockIdx.y, + 8 CT) of the Q8_1 activations X (column c's blocks at
/// X + 9 c (n_in / 32) words). TY 46: block_mxfp8 rows; TY 30: BF16 rows.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                           float* __restrict__ Y, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, BF16_U4, RPB>(W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out,
                                             (int) blockIdx.x * RPB, (int) blockIdx.y * 8 * CT, (int) threadIdx.x,
                                             s_part);
}

/// Two equal-shape matrices sharing one Q8_1 input: blockIdx.y selects matrix 0 or 1, blockIdx.z the column tile.
template <int TY, int CT, int WPB, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_pair_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, const uint32_t* __restrict__ X,
    float* __restrict__ Y0, float* __restrict__ Y1, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const uint8_t* W = blockIdx.y == 0 ? W0 : W1;
    float* Y = blockIdx.y == 0 ? Y0 : Y1;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out,
                                           (int) blockIdx.x * RPB, (int) blockIdx.z * 8 * CT, (int) threadIdx.x,
                                           s_part);
}

/// Block-diagonal grouped variant: group blockIdx.y, rows [RPB * blockIdx.x, + RPB), columns [8 CT blockIdx.z, + 8 CT).
template <int TY, int CT, int WPB = 8, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_grouped_kernel(const uint8_t* __restrict__ W,
                                                                   const uint32_t* __restrict__ X,
                                                                   float* __restrict__ Y, int n_in, int n_out,
                                                                   int n_groups, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int grp = (int) blockIdx.y;
    const int64_t rb = row_bytes<TY>(n_in);
    const int64_t group_x_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W + (int64_t) grp * n_out * rb, X + (int64_t) grp * group_x_words,
                                           Y + (int64_t) grp * n_out, n_in, ncols, (int64_t) n_groups * group_x_words,
                                           (int64_t) n_groups * n_out, (int) blockIdx.x * RPB,
                                           (int) blockIdx.z * 8 * CT, (int) threadIdx.x, s_part);
}

/// Listed rows: column blockIdx.y's rows list[c * cap + i] for i < count[c] (16 a block), their logits into
/// y[c * cap + i]. The list is padded with valid rows to a multiple of 16.
__global__ void __launch_bounds__(512) mx_mmvq_rows_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                           int n_in, const int* __restrict__ list,
                                                           const int* __restrict__ count, int cap, float* __restrict__ Y) {
    __shared__ float s_part[8 * 16 * (16 + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int c = (int) blockIdx.y, row0 = (int) blockIdx.x * 16;
    if (row0 >= count[c]) return;   // block-uniform
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<46, 1, 16, false, 16, true>(W, X + (int64_t) c * x_col_words, Y + (int64_t) c * cap, n_in, 1,
                                              x_col_words, 0, row0, 0, (int) threadIdx.x, s_part, list + (int64_t) c * cap);
}

// ---- One token column ------------------------------------------------------------------------------------------------
// The bits of mx_mmvq_stage's type 46 sum (each 4-value dot exact, rounded once, then fma(scale, dot, sum) and the same
// tree), with less work a weight: a weight's 8 bits become the fp32 w * 2^-120 by a shift and a mask (E4M3 subnormals
// become fp32 subnormals), and an activation is 16 hi + lo, both as fp32 times 2^120, made once a block in shared memory.
// Either part's dot has at most 24 bits, so fp32 holds it exactly, and one fma joins them with the single rounding.
__device__ __forceinline__ float w_small(int top) {   // the code in the top 8 bits -> w * 2^-120
    return __int_as_float((top >> 4) & 0x87F00000);
}

// Rows [R * blockIdx.x, + R), W warps a block, P rows a warp at once (they share the activations' loads), U blocks of
// 128 values loaded ahead at a time.
template <int KMAX, int W, int P, int U>
__global__ void __launch_bounds__(32 * W) mx_mmvq_one_kernel(const uint8_t* __restrict__ w, const uint32_t* __restrict__ x, float* __restrict__ y,
                                                 int K, int n_out, int R) {
    __shared__ float4 hi[KMAX / 4], lo[KMAX / 4];
    __shared__ float ds[KMAX / 32];
    pdl_launch_dependents();
    pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nb = K / 128;
    for (int i = tid; i < K / 4; i += 32 * W) {
        const int v = (int) __ldg(x + 9 * (i >> 3) + 1 + (i & 7));
        const float s = 1.329227995784916e36f;       // 2^120
        const int a = (v << 24) >> 24, b = (v << 16) >> 24, c = (v << 8) >> 24, d = v >> 24;
        hi[i] = make_float4((float) (a >> 4) * s, (float) (b >> 4) * s, (float) (c >> 4) * s, (float) (d >> 4) * s);
        lo[i] = make_float4((float) (a & 15) * s, (float) (b & 15) * s, (float) (c & 15) * s, (float) (d & 15) * s);
    }
    for (int i = tid; i < K / 32; i += 32 * W) ds[i] = __half2float(__ushort_as_half((uint16_t) __ldg(x + 9 * i)));
    __syncthreads();
    const int row0 = blockIdx.x * R, row1 = min(row0 + R, n_out), rb = nb * 132;   // n_out is a multiple of 16, so of P
    for (int r = row0 + warp * P; r < row1; r += W * P) {
        const uint8_t* p = w + (int64_t) r * rb;
        float sum[P];
#pragma unroll
        for (int q = 0; q < P; ++q) sum[q] = 0;
        for (int b = 0; b < nb; b += U, p += 132 * U) {
            uint32_t v[P][U], e[P][U];
#pragma unroll
            for (int q = 0; q < P; ++q)
#pragma unroll
                for (int k = 0; k < U; ++k) {
                    e[q][k] = __ldg(p + q * rb + k * 132 + (lane >> 3));
                    v[q][k] = __ldg((const uint32_t*) (p + q * rb + k * 132 + 4) + lane);
                }
#pragma unroll
            for (int k = 0; k < U; ++k) {
                const int at = (b + k) * 32 + lane;
                const float4 h = hi[at], l = lo[at];
                const float dx = ds[at >> 3];
#pragma unroll
                for (int q = 0; q < P; ++q) {
                    const uint32_t c = v[q][k];
                    const float w0 = w_small((int) (c << 24)), w1 = w_small((int) (c << 16)), w2 = w_small((int) (c << 8)), w3 = w_small((int) c);
                    const float dh = fmaf(w3, h.w, fmaf(w2, h.z, fmaf(w1, h.y, w0 * h.x)));
                    const float dl = fmaf(w3, l.w, fmaf(w2, l.z, fmaf(w1, l.y, w0 * l.x)));
                    sum[q] = fmaf(dx * mxmma::ue8m0_f32(e[q][k]), fmaf(16.f, dh, dl), sum[q]);
                }
            }
        }
#pragma unroll
        for (int q = 0; q < P; ++q) {
            float s = sum[q];
            s += __shfl_down_sync(0xffffffffu, s, 4);
            s += __shfl_down_sync(0xffffffffu, s, 2);
            s += __shfl_down_sync(0xffffffffu, s, 1);
            s += __shfl_down_sync(0xffffffffu, s, 16);
            s += __shfl_down_sync(0xffffffffu, s, 8);
            if (!lane) y[r + q] = s;
        }
    }
}

// BASALT_MX_ONE=old keeps the kernel above for one column too (the same bits; for comparing speed).
bool mx_one_on() {
    static const bool on = [] { const char* v = std::getenv("BASALT_MX_ONE"); return !(v && std::string(v) == "old"); }();
    return on;
}

// One column on the shared-activation kernel, where it was measured ahead (all Mistral 5 shapes with n_in <= 4096).
bool launch_one(const uint8_t* w, const uint32_t* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (n_in > 4096 || n_in % 512 != 0 || n_out < 512 || !mx_one_on()) return false;   // whole look-aheads of 4 blocks
    const bool narrow = n_out <= 1024 || n_in <= 1536;   // few or short rows: smaller blocks, longer look-ahead
    const int R = narrow ? 16 : 32;
    const dim3 grid((unsigned) ((n_out + R - 1) / R)), threads(256);
    if (n_in <= 1536) launch_pdl(mx_mmvq_one_kernel<1536, 8, 2, 4>, grid, threads, 0, s, w, x, y, n_in, n_out, R);
    else if (n_in <= 3072 && narrow) launch_pdl(mx_mmvq_one_kernel<3072, 8, 2, 4>, grid, threads, 0, s, w, x, y, n_in, n_out, R);
    else if (n_in <= 3072) launch_pdl(mx_mmvq_one_kernel<3072, 8, 4, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, R);
    else if (narrow) launch_pdl(mx_mmvq_one_kernel<4096, 8, 2, 4>, grid, threads, 0, s, w, x, y, n_in, n_out, R);
    else launch_pdl(mx_mmvq_one_kernel<4096, 8, 4, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, R);
    return true;
}

template <int TY>
void launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument(TY == 46 ? "native MXFP8 MMVQ requires n_in a positive multiple of 128"
                                             : "native BF16 MMVQ requires n_in a positive multiple of 32");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ: null or misaligned pointer");
    if constexpr (TY == 46) {
        if (ncols >= 2 && ncols <= 16 && mx_tiled_use(n_out, ncols)) {   // the tiled product, by measured shape
            launch_mx_tiled(weights, x_q8_1, y, n_in, n_out, ncols, stream);
            return;
        }
    }
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const dim3 grid((unsigned) row_blocks, (unsigned) y_tiles);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if constexpr (TY == 46) {
        if (ncols == 1 && launch_one(w, x, y, n_in, n_out, s)) {
            const cudaError_t e1 = cudaGetLastError();
            if (e1 != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 MMVQ launch: ") + cudaGetErrorString(e1));
            return;
        }
        const int sms = device_sms(s);
        const int blocks = row_blocks * y_tiles;
        // Wave-fit warp and row-block selection from SM count and K length:
        // - <= sms/4 blocks with long K (ct==1): 8 rows/block x 32 warps doubles active SM occupancy.
        // - <= sms blocks with long K: 32 warps/block fills a single wave at 1 block/SM.
        // - <= 2*sms blocks (nb>=48) or multi-wave rows of nb>=96: 16 warps/block fits 2 blocks/SM in one wave and
        //   widens contiguous per-row bursts without spilling into a partial 32-warp tail wave (a [18432 x 3072] at
        //   T=1: 41.0 -> 38.9 us; [3072 x 1536]: 8.2 -> 6.1 us; a [262144 x 3072] head: 537 -> 500 us).
        const bool narrow_32w = ct == 1 && nb >= 128 && sms > 0 && blocks <= sms / 4;
        const bool wide_32w = ct <= 2 && nb >= 128 && sms > 0 && blocks <= sms;
        const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
        if (ct == 1) {
            if (narrow_32w) {
                const dim3 grid8((unsigned) (n_out / 8), (unsigned) y_tiles);
                launch_pdl(mx_mmvq_kernel<46, 1, 32, false, 8>, grid8, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (wide_32w) {
                launch_pdl(mx_mmvq_kernel<46, 1, 32, false, 16>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w) {
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else {
                launch_pdl(mx_mmvq_kernel<46, 1, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            }
        } else if (ct == 2) {
            if (wide_32w) {
                launch_pdl(mx_mmvq_kernel<46, 2, 32, false, 16>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w) {
                launch_pdl(mx_mmvq_kernel<46, 2, 16, false, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else {
                launch_pdl(mx_mmvq_kernel<46, 2, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            }
        } else {
            launch_pdl(mx_mmvq_kernel<46, 4, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        }
    } else {
        const bool aligned16 = (reinterpret_cast<uintptr_t>(weights) & 15) == 0;
        if (ct == 1) {
            if (aligned16 && nb >= 128)
                launch_pdl(mx_mmvq_kernel<30, 1, 32, true>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            else if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 1, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 1, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        } else if (ct == 2) {
            if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 2, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 2, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        } else {
            launch_pdl(mx_mmvq_kernel<30, 4, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 / BF16 MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1, int n_in,
                 int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 paired MMVQ requires ncols > 0");
    if (!weights0 || !weights1 || !x_q8_1 || !y0 || !y1 || (reinterpret_cast<uintptr_t>(weights0) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(weights1) & 7) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(y0) & 3) != 0 || (reinterpret_cast<uintptr_t>(y1) & 3) != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const auto s = static_cast<cudaStream_t>(stream);
    const int sms = device_sms(s);
    const int blocks = 2 * row_blocks * y_tiles;
    const bool wide_32w = ct <= 2 && nb >= 128 && sms > 0 && blocks <= sms;
    const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
    const dim3 grid((unsigned) row_blocks, 2u, (unsigned) y_tiles);
    const auto* w0 = static_cast<const uint8_t*>(weights0);
    const auto* w1 = static_cast<const uint8_t*>(weights1);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    if (ct == 1) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else if (ct == 2) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else {
        launch_pdl(mx_mmvq_pair_kernel<TY, 4, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("native MXFP8 paired MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups, int ncols,
                    void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_out a multiple of 16");
    if (n_groups <= 0 || n_groups > 65535)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_groups in 1..65535");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 grouped MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const dim3 grid((unsigned) (n_out / kRowsPerBlock), (unsigned) n_groups,
                    (unsigned) ((ncols + 8 * ct - 1) / (8 * ct)));
    const dim3 threads(256);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ct == 1) launch_pdl(mx_mmvq_grouped_kernel<TY, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else if (ct == 2) launch_pdl(mx_mmvq_grouped_kernel<TY, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else launch_pdl(mx_mmvq_grouped_kernel<TY, 4>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 grouped MMVQ launch: ") + cudaGetErrorString(e));
}

}  // namespace

void native_mmvq_set_mx_tiled(bool on) {
    mx_tiled_mode.store(on ? kMxTiledOn : kMxTiledOff, std::memory_order_relaxed);
}
bool native_mmvq_mx_tiled() { return mx_tiled_mode.load(std::memory_order_relaxed) == kMxTiledOn; }

void native_mxfp8_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<46>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_mxfp8_mmvq_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1,
                            int n_in, int n_out, int ncols, void* stream) {
    launch_pair<46>(weights0, weights1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
}

void native_mxfp8_mmvq_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups,
                               int ncols, void* stream) {
    launch_grouped<46>(weights, x_q8_1, y, n_in, n_out, n_groups, ncols, stream);
}

void native_mxfp8_mmvq_rows(const void* weights, const void* x_q8_1, int n_in, const int* list, const int* count, int cap,
                            int ncols, float* y, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0 || cap <= 0 || cap % 16 != 0 || ncols <= 0)
        throw std::invalid_argument("native_mxfp8_mmvq_rows: n_in a multiple of 128, cap a multiple of 16");
    launch_pdl(mx_mmvq_rows_kernel, dim3((unsigned) (cap / 16), (unsigned) ncols), dim3(512), 0, (cudaStream_t) stream,
               (const uint8_t*) weights, (const uint32_t*) x_q8_1, n_in, list, count, cap, y);
}

void native_bf16_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<30>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

}  // namespace basalt::kernels
