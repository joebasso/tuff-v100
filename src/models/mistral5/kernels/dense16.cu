// dense16.cu - see basalt/kernels/dense16.hpp.
#include "basalt/kernels/dense16.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("dense16, ") + what + ": " + cudaGetErrorString(e));
}

// Four values a thread: value 4 i .. of the matrix, `mul` 2^shift.
__global__ void __launch_bounds__(256) unpack_kernel(const uint8_t* __restrict__ w, uint2* __restrict__ y, size_t n4, float mul) {
    for (size_t i = (size_t) blockIdx.x * 4096 + threadIdx.x; i < min(n4, (size_t) (blockIdx.x + 1) * 4096); i += blockDim.x) {
        const uint8_t* b = w + (i >> 5) * kBlock;
        const unsigned j = (unsigned) i & 31u, s = __ldg(b + (j >> 3));
        const uint32_t c = __ldg((const uint32_t*) (b + 4) + j);
        const float f = (s == 0xFFu ? 0.f : __uint_as_float(s ? s << 23 : 0x00400000u)) * mul;
        const auto v = [&](int k) {   // an E4M3 code's bits as an fp32 read as its value times 2^-120
            const uint32_t u = (uint32_t) ((int32_t) (c << (24 - 8 * k)) >> 4) & 0x87F00000u;
            return __uint_as_float(u) * 0x1p120f * f;
        };
        const __half2 lo = __floats2half2_rn(v(0), v(1)), hi = __floats2half2_rn(v(2), v(3));
        y[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    }
}
__global__ void top_scale_kernel(const uint8_t* __restrict__ w, size_t blocks, int* top) {
    int m = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < blocks; i += (size_t) gridDim.x * blockDim.x)
        for (int k = 0; k < 4; ++k) {
            const int s = w[i * kBlock + k];
            if (s != 255) m = max(m, s);
        }
    atomicMax(top, m);
}
__global__ void half_kernel(const float* __restrict__ x, __half* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * 4096 + threadIdx.x; i < min(n, (size_t) (blockIdx.x + 1) * 4096); i += blockDim.x)
        y[i] = __float2half(x[i]);
}
__global__ void relu2_kernel(__half* y, size_t n, float cap) {
    for (size_t i = (size_t) blockIdx.x * 4096 + threadIdx.x; i < min(n, (size_t) (blockIdx.x + 1) * 4096); i += blockDim.x) {
        const float h = fmaxf(cap * tanhf(__half2float(y[i]) / cap), 0.f);
        y[i] = __float2half(h * h);
    }
}
unsigned grid(size_t n) { return (unsigned) ((n + 4095) / 4096); }

}  // namespace

void* dense16_open(const char** why) {
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        *why = "cublasCreate failed";
        return nullptr;
    }
    // with an fp16 output the sums stay in fp32 too
    if (cublasSetMathMode(h, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) != CUBLAS_STATUS_SUCCESS) {
        *why = "cublasSetMathMode failed";
        cublasDestroy(h);
        return nullptr;
    }
    return h;
}
void dense16_close(void* blas) {
    if (blas) cublasDestroy((cublasHandle_t) blas);
}

int dense16_shift(const uint8_t* w, int64_t n_out, int64_t K, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    int *top = nullptr, m = 0;
    if (cudaMalloc(&top, sizeof(int)) != cudaSuccess) check("the scales' maximum");
    cudaMemsetAsync(top, 0, sizeof(int), st);
    top_scale_kernel<<<256, 256, 0, st>>>(w, (size_t) n_out * (size_t) (K / 128), top);
    const cudaError_t e = cudaMemcpyAsync(&m, top, sizeof(int), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaFree(top);
    if (e != cudaSuccess) throw std::runtime_error("dense16: the scales' maximum did not come back");
    check("the scales' maximum");
    return 7 - (m - 127);   // the largest code, 480, times 2^7 is 61,440
}

void dense16_half(const float* x, uint16_t* y, size_t n, void* stream) {
    half_kernel<<<grid(n), 256, 0, (cudaStream_t) stream>>>(x, (__half*) y, n);
}
void dense16_relu2(uint16_t* y, size_t n, float cap, void* stream) {
    relu2_kernel<<<grid(n), 256, 0, (cudaStream_t) stream>>>((__half*) y, n, cap);
}

bool dense16(void* blas, const uint8_t* w, int64_t n_out, int64_t K, int shift, const uint16_t* x, int rows, void* y, bool half,
             int64_t ld, void* scratch, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    const cublasHandle_t h = (cublasHandle_t) blas;
    if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return false;
    const int64_t most = std::max<int64_t>(8, (int64_t) (kDense16Scratch / ((size_t) K * 2)) / 128 * 128);
    const float alpha = std::ldexp(1.f, -shift), zero = 0.f;
    for (int64_t r = 0; r < n_out; r += most) {
        const int64_t n = std::min(most, n_out - r);
        const size_t n4 = (size_t) n * (size_t) K / 4;
        unpack_kernel<<<grid(n4), 256, 0, st>>>(w + (size_t) r * (size_t) (K / 128) * kBlock, (uint2*) scratch, n4, std::ldexp(1.f, shift));
        void* out = half ? (void*) ((uint16_t*) y + r) : (void*) ((float*) y + r);
        if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, rows, (int) K, &alpha, scratch, CUDA_R_16F, (int) K, x, CUDA_R_16F, (int) K,
                         &zero, out, half ? CUDA_R_16F : CUDA_R_32F, (int) ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return false;
    }
    check("the product");
    return true;
}

}  // namespace basalt::kernels
