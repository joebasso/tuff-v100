// src/kernels/cuda/native_mmvq_mx_tiled.cu - the host side of the Volta tensor-core tiled dense MXFP8 x Q8_1 window
// product (type 46). One launch covers any ncols: grid.y tiles the token columns 16 at a time, grid.x the output rows
// 16 at a time (one 16x16 tile a block, its four warps a quarter of the K groups each). The kernel body is mx_tiled.cuh.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "mx_tiled.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

__global__ void __launch_bounds__(128) mx_tiled_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                       float* __restrict__ Y, int n_in, int n_out, int ncols) {
    __shared__ float quarter[mxtiled::kWarps][32][8];
    pdl_launch_dependents();
    pdl_wait();
    mxtiled::mx_tiled_warp(W, (int64_t)(n_in / 128) * 132, X, (int64_t)(n_in / 32) * 9, Y, n_in, n_out, ncols,
                           (int) blockIdx.x * 16, (int) blockIdx.y * 16, (int) (threadIdx.x & 31), (int) (threadIdx.x >> 5),
                           quarter);
}

}  // namespace

void launch_mx_tiled(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                     void* stream) {
    if (n_in <= 0 || n_in % 128 != 0)
        throw std::invalid_argument("tiled MXFP8 MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % 16 != 0)
        throw std::invalid_argument("tiled MXFP8 MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("tiled MXFP8 MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("tiled MXFP8 MMVQ: null or misaligned pointer");
    const int row_tiles = n_out / 16;
    const int col_tiles = (ncols + 15) / 16;
    const dim3 grid((unsigned) row_tiles, (unsigned) col_tiles);
    const auto s = static_cast<cudaStream_t>(stream);
    launch_pdl(mx_tiled_kernel, grid, dim3(128), 0, s, (const uint8_t*) weights, (const uint32_t*) x_q8_1, y, n_in,
               n_out, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("tiled MXFP8 MMVQ launch: ") + cudaGetErrorString(e));
}

}  // namespace basalt::kernels