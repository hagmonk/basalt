// src/core/tp_cast.cu - PDL-enabled FP32 <-> BF16 wire cast kernels for TP=2 decode collectives.
#include "basalt/core/tensor_comm.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::core::detail {
namespace {

__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t count) {
    kernels::pdl_wait();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const __nv_bfloat16 b = __float2bfloat16_rn(src[i]);
        dst[i] = *reinterpret_cast<const uint16_t*>(&b);
    }
    kernels::pdl_launch_dependents();
}

__global__ void cast_bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t count) {
    kernels::pdl_wait();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(src + i);
        dst[i] = __bfloat162float(b);
    }
    kernels::pdl_launch_dependents();
}

void check_cuda(const char* op) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("tp_cast ") + op + ": " + cudaGetErrorString(e));
}

}  // namespace

void tp_cast_f32_to_bf16(const float* src, uint16_t* dst, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    kernels::launch_pdl(cast_f32_to_bf16_kernel, dim3((unsigned) ((count + 255) / 256)), dim3(256), 0, stream, src,
                        dst, count);
    check_cuda("cast_f32_to_bf16");
}

void tp_cast_bf16_to_f32(const uint16_t* src, float* dst, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    kernels::launch_pdl(cast_bf16_to_f32_kernel, dim3((unsigned) ((count + 255) / 256)), dim3(256), 0, stream, src,
                        dst, count);
    check_cuda("cast_bf16_to_f32");
}

}  // namespace basalt::core::detail
