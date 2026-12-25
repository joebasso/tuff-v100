#include "models/mistral5/prompt.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {
// Volta cannot feed BF16 to cuBLAS. Keep both inputs as stored and
// expand each 16-bit value exactly once per tile for FP32 accumulation.
__global__ void bf16_product(const uint16_t* w, const uint16_t* x, float* y,
                             int rows, int cols, int k, int ld, bool add) {
    __shared__ float a[16][16], b[16][17];
    int i=threadIdx.y, j=threadIdx.x;
    int row=blockIdx.y*16+i, col=blockIdx.x*16+j;
    float sum=0;
    for(int t=0;t<k;t+=16){
        int wr=blockIdx.x*16+i;
        a[i][j]=(row<rows && t+j<k) ? __uint_as_float(unsigned(x[size_t(row)*k+t+j])<<16) : 0;
        b[i][j]=(wr<cols && t+j<k) ? __uint_as_float(unsigned(w[size_t(wr)*k+t+j])<<16) : 0;
        __syncthreads();
        #pragma unroll
        for(int p=0;p<16;p++) sum=fmaf(a[i][p],b[j][p],sum);
        __syncthreads();
    }
    if(row<rows && col<cols){
        size_t pos=size_t(row)*ld+col;
        y[pos]=add ? y[pos]+sum : sum;
    }
}
}
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y,
                         int64_t ld_y, bool accumulate, cudaStream_t st) {
    if(!rows) return;
    bf16_product<<<dim3((n_out+15)/16,(rows+15)/16),dim3(16,16),0,st>>>
        (w,xb_,y,rows,int(n_out),int(K),int(ld_y),accumulate);
    if(auto error=cudaGetLastError();error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
