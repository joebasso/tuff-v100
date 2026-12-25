// include/basalt/kernels/mx_half_decode.cuh - (V100) MXFP8 / MXFP4 codes and int8 nibbles as exact f16 pairs, the
// operands of mma884.cuh's HMMA.884. Each conversion handles two values an instruction: the code's bits land in the
// f16 exponent and mantissa fields, where they read as the value times a fixed power of two (subnormal codes as
// subnormal halves), and one half2 multiply restores the scale exactly.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::kernels::mxhalf {

__device__ __forceinline__ uint32_t mul2(uint32_t bits, unsigned short by) {
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&bits),
                              __halves2half2(__ushort_as_half(by), __ushort_as_half(by)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t sub2(uint32_t bits, unsigned short by) {
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&bits),
                              __halves2half2(__ushort_as_half(by), __ushort_as_half(by)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

/// Four E4M3 codes (byte j = value j) as two f16 pairs. Magnitude 0x7F reads as 480, as the software kernels read it.
__device__ __forceinline__ void e4m3x4(uint32_t v, uint32_t& lo, uint32_t& hi) {
    const uint32_t a = __byte_perm(v, 0u, 0x4140u), b = __byte_perm(v, 0u, 0x4342u);
    lo = mul2(((a & 0x007F007Fu) << 7) | ((a & 0x00800080u) << 8), 0x5C00);   // x 2^8
    hi = mul2(((b & 0x007F007Fu) << 7) | ((b & 0x00800080u) << 8), 0x5C00);
}

/// Four E2M1 codes, in the low nibble of each byte (the high nibbles zero), as two f16 pairs.
__device__ __forceinline__ void e2m1x4(uint32_t v, uint32_t& lo, uint32_t& hi) {
    const uint32_t a = __byte_perm(v, 0u, 0x4140u), b = __byte_perm(v, 0u, 0x4342u);
    lo = mul2(((a & 0x00070007u) << 9) | ((a & 0x00080008u) << 12), 0x7400);   // x 2^14
    hi = mul2(((b & 0x00070007u) << 9) | ((b & 0x00080008u) << 12), 0x7400);
}

/// Four int8 split as v = 16 hi + lo, hi in [-8, 7] and lo in [0, 15], each as two f16 pairs. A 4-term dot of either
/// part with E4M3 codes is a multiple of 2^-9 below 2^15, exact in fp32; the full int8's needs up to 27 bits.
__device__ __forceinline__ void s8x4_split(uint32_t v, uint32_t (&hi)[2], uint32_t (&lo)[2]) {
    const uint32_t l = v & 0x0F0F0F0Fu, h = ((v >> 4) & 0x0F0F0F0Fu) ^ 0x08080808u;   // h: hi + 8
    lo[0] = sub2(__byte_perm(l, 0x6464u, 0x5140u), 0x6400);   // 1024 + lo, less 1024
    lo[1] = sub2(__byte_perm(l, 0x6464u, 0x5342u), 0x6400);
    hi[0] = sub2(__byte_perm(h, 0x6464u, 0x5140u), 0x6408);   // 1024 + hi + 8, less 1032
    hi[1] = sub2(__byte_perm(h, 0x6464u, 0x5342u), 0x6408);
}

/// Byte j of v, an E4M3 code, as an exact integer multiple of 2^-9 (|result| <= 245760). The code lands in the fp32
/// exponent and mantissa fields, where it reads as the value times 2^-120 (subnormal codes as subnormal floats); one fma
/// scales it and adds 1.5 2^14, whose ulp is 2^-9, so the sum's low bits are the integer.
__device__ __forceinline__ int e4m3_fixed(uint32_t v, int j) {
    const uint32_t bits = (uint32_t) ((int32_t) (v << (24 - 8 * j)) >> 4) & 0x87F00000u;
    return (int) __float_as_uint(fmaf(__uint_as_float(bits), 0x1p120f, 24576.0f)) - 0x46C00000;
}

}  // namespace basalt::kernels::mxhalf
