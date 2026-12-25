// basalt/kernels/dense16.hpp - a prompt chunk's MXFP8 products on the V100's fp16 tensor cores, through cuBLAS. A matrix is
// unpacked to fp16 (its scales are powers of two and its codes have 4 significant bits, so times one power of two a matrix all but
// values 2^-39 below its largest are exact) and the inputs are rounded to fp16; the sums are fp32.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

constexpr size_t kDense16Scratch = (size_t) 64 << 20;   ///< the unpacked rows of a matrix, a slice at a time

/// A cuBLAS handle for dense16, on the current device; null with the reason in *why.
void* dense16_open(const char** why);
void dense16_close(void* blas);
/// The power of two s: w 2^s fits fp16. Waits for the card: once a matrix.
int dense16_shift(const uint8_t* w, int64_t n_out, int64_t K, void* stream);
/// y = x as fp16.
void dense16_half(const float* x, uint16_t* y, size_t n, void* stream);
/// y [rows][ld] = x [rows][K] . w^T for the MXFP8 matrix w [n_out][K]; y fp32, or fp16 with `half`. False: cuBLAS refused.
bool dense16(void* blas, const uint8_t* w, int64_t n_out, int64_t K, int shift, const uint16_t* x, int rows, void* y, bool half,
             int64_t ld, void* scratch, void* stream);
/// y = max(cap tanh(y / cap), 0)^2 in place.
void dense16_relu2(uint16_t* y, size_t n, float cap, void* stream);

}  // namespace basalt::kernels
