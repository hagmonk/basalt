// src/models/mistral5/kernels/ops.cu - the wide residual, the glue between the products and the gated DeltaProduct
// (basalt/models/mistral5/kernels.hpp). A block per row (or per row and head), its sums in a fixed order, so a row's bits
// do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/pdl.hpp"
#include <cuda_pipeline.h>
#include "q8_1_put.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The block's sum of v (every thread gets it), in a fixed order.
__device__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// The table may sit in host memory (a read there is one round trip over the bus), so a thread issues all its row's loads
// before its first store, kUnroll values at a time.
__global__ void __launch_bounds__(kThreads) embed_streams_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                                  int width, int copies, float* __restrict__ out) {
    constexpr int kUnroll = 12;
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    float* o = out + (size_t) r * copies * width;
    for (int base = 0; base < width; base += kThreads * kUnroll) {
        uint16_t b[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            b[u] = i < width ? row[i] : (uint16_t) 0;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            if (i < width) {
                const float v = __uint_as_float((uint32_t) b[u] << 16);
                for (int s = 0; s < copies; ++s) o[(size_t) s * width + i] = v;
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads) embed_streams_bf16_kernel(const uint16_t* __restrict__ table,
                                                                       const int32_t* __restrict__ tokens, int width, int copies,
                                                                       uint16_t* __restrict__ out) {
    constexpr int kUnroll = 12;
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    uint16_t* o = out + (size_t) r * copies * width;
    for (int base = 0; base < width; base += kThreads * kUnroll) {
        uint16_t b[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            b[u] = i < width ? row[i] : (uint16_t) 0;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            if (i < width)
                for (int s = 0; s < copies; ++s) o[(size_t) s * width + i] = b[u];
        }
    }
}

__global__ void __launch_bounds__(kThreads) replicate_kernel(const float* __restrict__ x, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    float* o = out + (size_t) r * kStreams * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = x[(size_t) r * width + i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) o[(size_t) s * width + i] = v;
    }
}

__global__ void __launch_bounds__(kThreads) replicate_bf16_kernel(const float* __restrict__ x, int width,
                                                                  uint16_t* __restrict__ out) {
    const int r = blockIdx.x;
    uint16_t* o = out + (size_t) r * kStreams * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const uint16_t v = __bfloat16_as_ushort(__float2bfloat16_rn(x[(size_t) r * width + i]));
#pragma unroll
        for (int s = 0; s < kStreams; ++s) o[(size_t) s * width + i] = v;
    }
}

__global__ void relu2_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n, float cap) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = fmaxf(cap * tanhf(x[i] / cap), 0.0f);
        y[i] = v * v;
    }
}

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int64_t n) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = a[i] + b[i];
}

__global__ void bf16_lo_kernel(const float* __restrict__ x, uint16_t* __restrict__ hl, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float hi = __uint_as_float((uint32_t) hl[i] << 16);
        hl[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i] - hi));
    }
}

__global__ void bf16_lo_vec4_kernel(const float4* __restrict__ x, uint2* __restrict__ hl, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 xv = x[i];
        const uint2 hv = hl[i];
        const uint32_t h0 = hv.x & 0xFFFFu, h1 = hv.x >> 16, h2 = hv.y & 0xFFFFu, h3 = hv.y >> 16;
        const uint32_t l0 = __bfloat16_as_ushort(__float2bfloat16_rn(xv.x - __uint_as_float(h0 << 16)));
        const uint32_t l1 = __bfloat16_as_ushort(__float2bfloat16_rn(xv.y - __uint_as_float(h1 << 16)));
        const uint32_t l2 = __bfloat16_as_ushort(__float2bfloat16_rn(xv.z - __uint_as_float(h2 << 16)));
        const uint32_t l3 = __bfloat16_as_ushort(__float2bfloat16_rn(xv.w - __uint_as_float(h3 << 16)));
        hl[i] = make_uint2(l0 | (l1 << 16), l2 | (l3 << 16));
    }
}

constexpr int kMaxSlots = 16;   // latent_combine's slots a row at most

__global__ void __launch_bounds__(kThreads) latent_combine_bf16_from_bf16_kernel(
    const uint16_t* __restrict__ e, const float* __restrict__ w, int k, int width, const float* __restrict__ norm,
    float eps, uint16_t* __restrict__ out_bf16) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    uint16_t* o = out_bf16 + (size_t) r * width;
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    float vals[4] = {};
    float ss = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int i = t * kThreads + threadIdx.x;
        if (i < width) {
            uint16_t ev[kMaxSlots];
#pragma unroll
            for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : (uint16_t) 0;
            float v = 0.f;
#pragma unroll
            for (int j = 0; j < kMaxSlots; ++j)
                if (j < k) v += wj[j] * __bfloat162float(__ushort_as_bfloat16(ev[j]));
            vals[t] = v;
            ss += v * v;
        }
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int i = t * kThreads + threadIdx.x;
        if (i < width) o[i] = __bfloat16_as_ushort(__float2bfloat16_rn(vals[t] * inv * norm[i]));
    }
}

__global__ void __launch_bounds__(kThreads) latent_combine_bf16_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                                        int k, int width, const float* __restrict__ norm,
                                                                        float eps, uint16_t* __restrict__ out_bf16) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    uint16_t* o = out_bf16 + (size_t) r * width;
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    float vals[4] = {};
    float ss = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int i = t * kThreads + threadIdx.x;
        if (i < width) {
            float ev[kMaxSlots];
#pragma unroll
            for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
            float v = 0.f;
#pragma unroll
            for (int j = 0; j < kMaxSlots; ++j)
                if (j < k) v += wj[j] * ev[j];
            vals[t] = v;
            ss += v * v;
        }
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int i = t * kThreads + threadIdx.x;
        if (i < width) o[i] = __bfloat16_as_ushort(__float2bfloat16_rn(vals[t] * inv * norm[i]));
    }
}

__global__ void __launch_bounds__(kThreads) latent_sum_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                              int k, int width, float* __restrict__ out) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v += wj[j] * ev[j];
        o[i] = v;
    }
}

__global__ void __launch_bounds__(kThreads) latent_sum_from_bf16_kernel(const uint16_t* __restrict__ e,
                                                                        const float* __restrict__ w, int k, int width,
                                                                        float* __restrict__ out) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            ev[j] = j < k ? __uint_as_float((uint32_t) e[((size_t) r * k + j) * width + i] << 16) : 0.f;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v += wj[j] * ev[j];
        o[i] = v;
    }
}

__global__ void __launch_bounds__(kThreads) latent_sum_bf16_from_bf16_kernel(const uint16_t* __restrict__ e,
                                                                             const float* __restrict__ w, int k,
                                                                             int width, uint16_t* __restrict__ out_bf16) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    uint16_t* o = out_bf16 + (size_t) r * width;
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            ev[j] = j < k ? __uint_as_float((uint32_t) e[((size_t) r * k + j) * width + i] << 16) : 0.f;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v += wj[j] * ev[j];
        o[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
    }
}

__global__ void __launch_bounds__(kThreads) latent_sum_bf16_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                                   int k, int width, uint16_t* __restrict__ out_bf16) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    uint16_t* o = out_bf16 + (size_t) r * width;
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v += wj[j] * ev[j];
        o[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
    }
}

__global__ void __launch_bounds__(kThreads) rms_norm_bf16_rows_kernel(const uint16_t* __restrict__ x_bf16,
                                                                      const float* __restrict__ norm, int width,
                                                                      float eps, uint16_t* __restrict__ out_bf16) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const uint16_t* xr = x_bf16 + (size_t) r * width;
    uint16_t* o = out_bf16 + (size_t) r * width;
    float vals[16] = {};
    float ss = 0.f;
    int t = 0;
    for (int i = threadIdx.x; i < width; i += kThreads, ++t) {
        const float v = __uint_as_float((uint32_t) xr[i] << 16);
        vals[t] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss) / (float) width + eps);
    t = 0;
    for (int i = threadIdx.x; i < width; i += kThreads, ++t)
        o[i] = __bfloat16_as_ushort(__float2bfloat16_rn(vals[t] * inv * norm[i]));
}

__global__ void __launch_bounds__(kThreads) latent_combine_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                                   int k, int width, const float* __restrict__ norm,
                                                                   float eps, float* __restrict__ out) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    // the slots' loads unrolled (k <= kMaxSlots), so they are in flight together; the sum keeps its slot order
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v += wj[j] * ev[j];
        o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads) o[i] = o[i] * inv * norm[i];
}

__global__ void __launch_bounds__(kThreads) latent_combine_q8_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                                      int k, int width, const float* __restrict__ norm,
                                                                      float eps, Q81* __restrict__ out_q8) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    float vals[4] = {};
    float ss = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int i = t * kThreads + threadIdx.x;
        if (i < width) {
            float ev[kMaxSlots];
#pragma unroll
            for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
            float v = 0.f;
#pragma unroll
            for (int j = 0; j < kMaxSlots; ++j)
                if (j < k) v += wj[j] * ev[j];
            vals[t] = v;
            ss += v * v;
        }
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    Q81* oq = out_q8 + (size_t) r * (width / 32);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int i = t * kThreads + threadIdx.x;
        if (i < width) q8_1_put(vals[t] * inv * norm[i], oq, i);
    }
    bk::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kThreads) mtp_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                                                               const float* __restrict__ we, const float* __restrict__ wh,
                                                               float eps, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    const float* er = e + (size_t) r * width;
    const float* hr = h + (size_t) r * width;
    float se = 0.f, sh = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        se += er[i] * er[i];
        sh += hr[i] * hr[i];
    }
    const float ie = 1.0f / sqrtf(block_sum(se) / (float) width + eps);
    const float ih = 1.0f / sqrtf(block_sum(sh) / (float) width + eps);
    float* o = out + (size_t) r * 2 * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        o[i] = er[i] * ie * we[i];
        o[width + i] = hr[i] * ih * wh[i];
    }
}

// ---- the DeltaProduct

__global__ void gdp_conv_kernel(const float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                const float* __restrict__ state, int rows, int cols, int taps, float* __restrict__ out,
                                float* __restrict__ in_copy) {
    bk::pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= cols) return;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int t = r - (taps - 1) + j;   // the input j taps back
        const float x = t >= 0 ? proj[(size_t) t * ld + c] : state[(size_t) (taps - 1 + t) * cols + c];
        acc += w[(size_t) c * taps + j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) r * cols + c] = x;
    }
    out[(size_t) r * cols + c] = acc / (1.0f + expf(-acc));
}

__device__ __forceinline__ float load_proj_elem(const float* p) { return *p; }
__device__ __forceinline__ float load_proj_elem(const uint16_t* p) { return __uint_as_float((uint32_t) (*p) << 16); }

// Thread per (channel, layer): the layer's last taps - 1 inputs after `rows` more rows (before the call: the state's).
template <typename ProjT>
__global__ void gdp_conv_commit_kernel(const ProjT* __restrict__ in, int64_t ld, int64_t in_stride, float* __restrict__ state,
                                       int64_t state_stride, int rows, int cols, int taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const ProjT* src = in + (size_t) blockIdx.y * in_stride;
    float* st = state + (size_t) blockIdx.y * state_stride;
    float keep[4];
    const int n = taps - 1;
    for (int i = 0; i < n; ++i) {   // the inputs at rows - n + i (before the call: the state's)
        const int t = rows - n + i;
        keep[i] = t >= 0 ? load_proj_elem(src + (size_t) t * ld + c) : st[(size_t) (n + t) * cols + c];
    }
    for (int i = 0; i < n; ++i) st[(size_t) i * cols + c] = keep[i];
}

__global__ void gdp_conv_rotate_kernel(float* __restrict__ state, int64_t state_stride, int cols, int head) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float* st = state + (size_t) blockIdx.y * state_stride;
    const float s0 = st[(size_t) 0 * cols + c];
    const float s1 = st[(size_t) 1 * cols + c];
    const float s2 = st[(size_t) 2 * cols + c];
    if (head == 1) {
        st[(size_t) 0 * cols + c] = s1;
        st[(size_t) 1 * cols + c] = s2;
        st[(size_t) 2 * cols + c] = s0;
    } else if (head == 2) {
        st[(size_t) 0 * cols + c] = s2;
        st[(size_t) 1 * cols + c] = s0;
        st[(size_t) 2 * cols + c] = s1;
    }
}

// A row's DeltaProduct inputs made ready for the scan, in place: each head's q and each step's k L2-normed (a warp a
// vector, 4 values a lane, the reduction order the scan's own norms had), the decay input to the decay and the step
// inputs to their betas.
constexpr int kPrepThreads = 256;
__global__ void __launch_bounds__(kPrepThreads) gdp_prep_kernel(float* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab,
                                                                const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                int heads, int n) {
    bk::pdl_wait();
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int qc = heads * kGdpK, kc = heads * n * kGdpK, cols = qc + kc + heads * n * kGdpV;
    float* cr = conv + (size_t) r * cols;
    for (int vec = warp; vec < heads * (1 + n); vec += kPrepThreads / 32) {   // q of each head, then k of each (head, step)
        float* x = cr + (size_t) vec * kGdpK;
        float v[4], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            ss += v[i] * v[i];
        }
        const float inv = 1.0f / sqrtf(warp_sum(ss) + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane + 32 * i] = v[i] * inv;
    }
    float* abr = ab + (size_t) r * ld_ab;
    for (int i = threadIdx.x; i < heads * (1 + n); i += kPrepThreads) {
        const float x = abr[i];
        abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
    }
}

// gdp_conv and gdp_prep of a window's rows in one launch: a block a 128-column vector of a row (its channels' convolution;
// a q or k vector then L2-normed by warp 0 in gdp_prep's lane order, so the bits are the two calls'), the row's last
// block its decay and betas.
// Row r of a window (proj, state, out, in_copy and ab its own; the raw decay inputs and betas at ab_in, prepared into
// ab): the block's vector `vec`.
constexpr int kMaxTaps = 9;   // gdp_conv's taps at most

// The block's channel's taps (vector `vec`, thread t its column): weights, read before pdl_wait.
__device__ __forceinline__ void conv_taps(const float* __restrict__ w, int cols, int taps, int vec, float (&wt)[kMaxTaps]) {
    const int c = vec * kGdpK + threadIdx.x;
#pragma unroll
    for (int j = 0; j < kMaxTaps; ++j) wt[j] = j < taps && c < cols ? w[(size_t) c * taps + j] : 0.f;
}

__device__ __forceinline__ void conv_prep_row(const float* __restrict__ proj, int64_t ld, const float (&wt)[kMaxTaps],
                                              const float* __restrict__ state, int cols, int taps, float* __restrict__ out,
                                              float* __restrict__ in_copy, const float* ab_in, float* ab, int64_t ld_ab,
                                              const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads,
                                              int n, int r, int vec, float* v) {
    const int t = threadIdx.x;
    const int nvec = cols / kGdpK;
    if (vec == nvec) {   // the decay and the betas
        const float* abi = ab_in + (size_t) r * ld_ab;
        float* abr = ab + (size_t) r * ld_ab;
        for (int i = t; i < heads * (1 + n); i += kGdpK) {
            const float x = abi[i];
            abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float acc = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int tt = r - (taps - 1) + j;
        const float x = tt >= 0 ? proj[(size_t) tt * ld + c] : state[(size_t) (taps - 1 + tt) * cols + c];
        acc += wt[j] * x;
        if (in_copy && j == taps - 1) in_copy[(size_t) r * cols + c] = x;
    }
    float y = acc / (1.0f + expf(-acc));
    if (vec < heads * (1 + n)) {   // q of each head, then k of each (head, step): L2-normed
        v[t] = y;
        __syncthreads();
        if (t < 32) {
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
            ss = warp_sum(ss);
            if (t == 0) v[0] = 1.0f / sqrtf(ss + 1e-6f);   // after every lane has read v
        }
        __syncthreads();
        y = y * v[0];
    }
    out[(size_t) r * cols + c] = y;
}

__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_kernel(const float* __restrict__ proj, int64_t ld,
                                                              const float* __restrict__ w, const float* __restrict__ state,
                                                              int cols, int taps, float* __restrict__ out,
                                                              float* __restrict__ in_copy, float* __restrict__ ab,
                                                              int64_t ld_ab, const float* __restrict__ a_log,
                                                              const float* __restrict__ dt_bias, int heads, int n) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    conv_prep_row(proj, ld, wt, state, cols, taps, out, in_copy, ab, ab, ld_ab, a_log, dt_bias, heads, n, blockIdx.y, blockIdx.x, v);
}

// gdp_conv_prep for a prompt chunk: a block a 128-column vector of kConvRows consecutive rows, the convolution's taps
// sliding in registers (a window's row loads taps - 1 inputs the row before loaded too), the same sums and norms as
// conv_prep_row's (the bits of gdp_conv_prep_kernel).
constexpr int kConvRows = 8;
constexpr int kConvRowsFrom = 64;    // rows from which gdp_conv_prep runs kConvRows rows a block
template <int TAPS, typename ProjT = float, typename OutT = float>
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_rows_kernel(const ProjT* __restrict__ proj, int64_t ld,
                                                                   const float* __restrict__ w, const float* __restrict__ state,
                                                                   int cols, OutT* __restrict__ out, float* __restrict__ in_copy,
                                                                   float* __restrict__ ab, int64_t ld_ab,
                                                                   const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                   int heads, int n, int rows, int state_from_proj) {
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    __shared__ float inv_s;
    const int t = threadIdx.x, vec = blockIdx.x, nvec = cols / kGdpK;
    const int r0 = blockIdx.y * kConvRows, r1 = min(r0 + kConvRows, rows);
    if (vec == nvec) {   // the decays and the betas
        for (int r = r0; r < r1; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = t; i < heads * (1 + n); i += kGdpK) {
                const float x = abr[i];
                abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
            }
        }
        return;
    }
    const int c = vec * kGdpK + t;
    float wt[TAPS], xs[TAPS];
#pragma unroll
    for (int j = 0; j < TAPS; ++j) wt[j] = w[(size_t) c * TAPS + j];
#pragma unroll
    for (int j = 0; j < TAPS - 1; ++j) {
        const int tt = r0 - (TAPS - 1) + j;
        xs[j] = (tt >= 0 || state_from_proj) ? load_proj_elem(proj + (int64_t) tt * ld + c)
                                             : state[(size_t) (TAPS - 1 + tt) * cols + c];
    }
    const bool norm = vec < heads * (1 + n);   // q of each head, then k of each (head, step): L2-normed
    for (int r = r0; r < r1; ++r) {
        xs[TAPS - 1] = load_proj_elem(proj + (size_t) r * ld + c);
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) acc += wt[j] * xs[j];
        if (in_copy) in_copy[(size_t) r * cols + c] = xs[TAPS - 1];
#pragma unroll
        for (int j = 0; j < TAPS - 1; ++j) xs[j] = xs[j + 1];
        float y = acc / (1.0f + expf(-acc));
        if (norm) {
            v[t] = y;
            __syncthreads();
            if (t < 32) {
                float ss = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) ss += v[t + 32 * i] * v[t + 32 * i];
                ss = warp_sum(ss);
                if (t == 0) inv_s = 1.0f / sqrtf(ss + 1e-6f);
            }
            __syncthreads();
            y = y * inv_s;
        }
        if constexpr (std::is_same_v<OutT, uint16_t>)
            out[(size_t) r * cols + c] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        else
            out[(size_t) r * cols + c] = y;
    }
}

// A batch window's rows, each segment's on its own session's state and records (layer offsets `off`): a block resolves
// its row's segment, then runs the row as its own window's.
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_segs_kernel(const float* __restrict__ proj, int64_t ld,
                                                                   const float* __restrict__ w, int cols, int taps,
                                                                   const float* __restrict__ ab_in, int64_t ld_ab,
                                                                   const float* __restrict__ a_log,
                                                                   const float* __restrict__ dt_bias, int heads, int n,
                                                                   const GdpSeg* __restrict__ segs, int nseg, GdpOff off) {
    float wt[kMaxTaps];
    conv_taps(w, cols, taps, blockIdx.x, wt);
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    const int rg = blockIdx.y;
    int k = 0;
    while (k + 1 < nseg && rg >= segs[k + 1].row0) ++k;
    const GdpSeg sg = segs[k];
    conv_prep_row(proj + (size_t) sg.row0 * ld, ld, wt, sg.conv_state + off.conv_state, cols, taps, sg.rec_conv + off.rec,
                  sg.rec_in + off.rec, ab_in + (size_t) sg.row0 * ld_ab, sg.rec_ab + off.ab, ld_ab, a_log, dt_bias, heads, n,
                  rg - sg.row0, blockIdx.x, v);
}

// The inputs of one row for one (head, value row) warp, in registers.
template <int N>
struct ScanRow {
    float k[N][4], q[4], v[N], beta[N], decay;
};

template <int N>
__device__ __forceinline__ void scan_load(ScanRow<N>& x, const float* __restrict__ cr, const float* __restrict__ abr, int heads,
                                          int h, int v, int lane) {
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#pragma unroll
    for (int i = 0; i < 4; ++i) x.q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) x.k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
        x.v[j] = cr[qc + kc + ((size_t) h * N + j) * kGdpV + v];
        x.beta[j] = abr[heads + h * N + j];
    }
    x.decay = abr[h];
}

// A warp per (head, value row): the row of the state in registers (4 values a lane), the rows of the call in order, the
// next row's inputs loaded while this one runs.
constexpr int kScanWarps = 8;
template <int N>
__device__ __forceinline__ void scan_rows(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                                          const float* __restrict__ state, float* __restrict__ state_out, int rows, int heads,
                                          float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * kScanWarps + (threadIdx.x >> 5);   // head * kGdpV + v
    if (gw >= heads * kGdpV) return;
    const int h = gw / kGdpV, v = gw % kGdpV;
    const int cols = heads * kGdpK + heads * N * kGdpK + heads * N * kGdpV;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    // State comes from the previous token step (independent of gdp_conv_prep); stream it before pdl_wait().
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = __ldcs(&srow[lane + 32 * i]);
    bk::pdl_wait();
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    ScanRow<N> cur, nxt;
    scan_load<N>(cur, conv, ab, heads, h, v, lane);
    for (int r = 0; r < rows; ++r) {
        if (r + 1 < rows) scan_load<N>(nxt, conv + (size_t) (r + 1) * cols, ab + (size_t) (r + 1) * ld_ab, heads, h, v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= cur.decay;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sk += s[i] * cur.k[j][i];
            sk = warp_sum(sk);
            const float d = cur.beta[j] * (cur.v[j] - sk);
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += d * cur.k[j][i];
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += s[i] * cur.q[i];
        o = warp_sum(o);
        if (lane == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
        cur = nxt;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) __stcs(&orow[lane + 32 * i], s[i]);
}

template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_scan_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                                   int64_t ld_ab, const float* __restrict__ state,
                                                                   float* __restrict__ state_out, int rows, int heads,
                                                                   float* __restrict__ out) {
    scan_rows<N>(conv, ab, ld_ab, state, state_out, rows, heads, out);
}

// A batch window's segments (blockIdx.y), each its rows on its own session's records and state as its own window's.
template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_scan_segs_kernel(int64_t ld_ab, int heads, float* __restrict__ out,
                                                                        const GdpSeg* __restrict__ segs, GdpOff off) {
    const GdpSeg sg = segs[blockIdx.y];
    scan_rows<N>(sg.rec_conv + off.rec, sg.rec_ab + off.ab, ld_ab, sg.state + off.state, sg.state_win + off.state, sg.rows,
                 heads, out + (size_t) sg.row0 * heads * kGdpV);
}


// MV values summed over the warp together (MV a power of two at most 16): each stage swaps half of a lane's values with its
// partner's, so a stage costs half the shuffles of the one before, then the last sums over the lanes left; value j ends in
// every lane as the sum of all lanes' x[j]. The values' sums associate in this order, not warp_sum's.
template <int MV>
__device__ __forceinline__ void warp_sum_multi(float (&x)[MV], int lane) {
    constexpr int L = MV == 2 ? 1 : MV == 4 ? 2 : MV == 8 ? 3 : 4;
    int off = 16;
#pragma unroll
    for (int c = MV / 2; c >= 1; c >>= 1, off >>= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < c; ++i) {
            const float keep = hi ? x[i + c] : x[i];
            const float send = hi ? x[i] : x[i + c];
            x[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
        }
    }
#pragma unroll
    for (; off >= 1; off >>= 1) x[0] += __shfl_xor_sync(0xffffffffu, x[0], off);
    float r[MV];
#pragma unroll
    for (int j = 0; j < MV; ++j) {
        int src = 0;
#pragma unroll
        for (int t = 0; t < L; ++t) src |= ((j >> (L - 1 - t)) & 1) << (4 - t);
        r[j] = __shfl_sync(0xffffffffu, x[0], src);
    }
#pragma unroll
    for (int j = 0; j < MV; ++j) x[j] = r[j];
}

__host__ __device__ constexpr int constexpr_pow2(int n) { return n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16; }

// A warp per (row, head): the inner products k_i . k_j (i < j) and k_j . q of the prepared rows, to the tail of the row's ab.
template <int N, typename ConvT = float>
__global__ void __launch_bounds__(256) gdp_gram_kernel(const ConvT* __restrict__ conv, float* __restrict__ ab, int64_t ld_ab, int heads) {
    constexpr int G = N * (N - 1) / 2 + N, MV = constexpr_pow2(G);
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (h >= heads) return;
    const int qc = heads * kGdpK;
    const ConvT* cr = conv + (size_t) r * (qc + heads * N * kGdpK + heads * N * kGdpV);
    float q[4], k[N][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = load_proj_elem(cr + (size_t) h * kGdpK + lane + 32 * i);
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) k[j][i] = load_proj_elem(cr + qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i);
    float x[MV];
#pragma unroll
    for (int g = 0; g < MV; ++g) x[g] = 0.f;
    int g = 0;
#pragma unroll
    for (int a = 0; a < N; ++a)
#pragma unroll
        for (int b = a + 1; b < N; ++b, ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[g] += k[a][i] * k[b][i];
#pragma unroll
    for (int j = 0; j < N; ++j, ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[g] += k[j][i] * q[i];
    warp_sum_multi<MV>(x, lane);
    if (lane < 16) {
        const float* abr = ab + (size_t) r * ld_ab;
        float v = 0.f;   // decay, betas, inner products, zero
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float c = t == 0 ? abr[h] : t <= N ? abr[heads + h * N + t - 1] : t <= N + G ? x[t - 1 - N] : 0.f;
            v = lane == t ? c : v;
        }
        ab[(size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * 16 + lane] = v;
    }
}

// gdp_scan_kernel's recurrence for a prompt slice: a row's dots of the state with k_0..k_{n-1} and q are taken together
// before the row's steps (the state before the steps, decayed after the sum), the steps' coupling is the inner products
// of gdp_gram: step j sees k_j . s + sum_{i<j} d_i (k_i . k_j), and the output is q . s + sum_j d_j (k_j . q).
// A state row (kGdpK values) is spread over 8 lanes, 16 values each (4 float4 chunks, chunk c of lane p at c * 8 + p), a warp
// holds 4 value rows, a block 4 warps: 16 value rows of one head. A fifth warp feeds them: a lane copies each row's q, k's,
// record and the block's v values to a ring of kScanStages rows in shared memory with bulk copies and an mbarrier a row, the
// consumers' arrivals on a second one freeing the slot; the consumers' per-row reads are shared-memory ones and their 8
// lanes' dots are summed in 3 shuffle steps.
constexpr int kScanStages = 8;
constexpr int kScanRec = 16;    // a row's decay, betas and inner products
constexpr int kScanBlkWarps = 4;
constexpr int kScanRowsWarp = 4;
constexpr int kScanBlkRows = kScanBlkWarps * kScanRowsWarp;   // value rows of a block

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)), "l"(src),
                 "r"(bytes), "r"(su32(b))
                 : "memory");
}

template <int N>
__global__ void __launch_bounds__((kScanBlkWarps + 1) * 32) gdp_scan_prompt_kernel(const float* __restrict__ conv, const float* __restrict__ ab,
                                                                                   int64_t ld_ab, const float* __restrict__ state,
                                                                                   float* __restrict__ state_out, int rows, int heads,
                                                                                   float* __restrict__ out) {
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * kScanBlkRows;   // a staged row's floats
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + (size_t) kScanStages * RS);
    uint64_t* empty = full + kScanStages;
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / kScanBlkRows), v0 = blockIdx.x % (kGdpV / kScanBlkRows) * kScanBlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int cols = qc + kc + heads * N * kGdpV;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kScanStages; ++i) mbar_init(full + i, 1), mbar_init(empty + i, kScanBlkWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (wl == kScanBlkWarps) {   // the producer: one lane
        if (lane != 0) return;
        for (int r = 0; r < rows; ++r) {
            const int sl = r % kScanStages;
            if (r >= kScanStages) mbar_wait(empty + sl, ((r / kScanStages) - 1) & 1);
            float* dst = stage + (size_t) sl * RS;
            const float* cr = conv + (size_t) r * cols;
            mbar_expect(full + sl, RS * 4);
            bulk_copy(dst, cr + (size_t) h * kGdpK, kGdpK * 4, full + sl);
            bulk_copy(dst + kGdpK, cr + qc + (size_t) h * N * kGdpK, N * kGdpK * 4, full + sl);
            bulk_copy(dst + REC, ab + (size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec, kScanRec * 4, full + sl);
            for (int j = 0; j < N; ++j)
                bulk_copy(dst + VOFF + j * kScanBlkRows, cr + qc + kc + ((size_t) h * N + j) * kGdpV + v0, kScanBlkRows * 4, full + sl);
        }
        return;
    }
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const int sl = r % kScanStages;
        mbar_wait(full + sl, (r / kScanStages) & 1);
        const float* row = stage + (size_t) sl * RS;
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        float sc[kScanRec];
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (row[VOFF + j * kScanBlkRows + vl] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

template <int N>
__global__ void __launch_bounds__((kScanBlkWarps + 1) * 32) gdp_scan_prompt_bf16_kernel(
    const uint16_t* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab, const float* __restrict__ state,
    float* __restrict__ state_out, int rows, int heads, float* __restrict__ out) {
    // Packed 16B-aligned stage row in bytes: q[128 bf16] + k[N*128 bf16] + rec[16 fp32] + v[N*16 bf16]
    constexpr int kQKBytes = kGdpK * (1 + N) * 2;
    constexpr int kRecOff = kQKBytes;
    constexpr int kVOff = kRecOff + kScanRec * 4;
    constexpr int kRowBytes = kVOff + N * kScanBlkRows * 2;
    static_assert(kRowBytes % 16 == 0, "bf16 scan stage row 16B aligned");
    extern __shared__ __align__(16) uint8_t stage_u8[];
    uint64_t* full = reinterpret_cast<uint64_t*>(stage_u8 + (size_t) kScanStages * kRowBytes);
    uint64_t* empty = full + kScanStages;
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / kScanBlkRows), v0 = blockIdx.x % (kGdpV / kScanBlkRows) * kScanBlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int cols = qc + kc + heads * N * kGdpV;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kScanStages; ++i) mbar_init(full + i, 1), mbar_init(empty + i, kScanBlkWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (wl == kScanBlkWarps) {
        if (lane != 0) return;
        for (int r = 0; r < rows; ++r) {
            const int sl = r % kScanStages;
            if (r >= kScanStages) mbar_wait(empty + sl, ((r / kScanStages) - 1) & 1);
            uint8_t* dst = stage_u8 + (size_t) sl * kRowBytes;
            const uint16_t* cr = conv + (size_t) r * cols;
            mbar_expect(full + sl, kRowBytes);
            bulk_copy(dst, cr + (size_t) h * kGdpK, kGdpK * 2, full + sl);
            bulk_copy(dst + kGdpK * 2, cr + qc + (size_t) h * N * kGdpK, N * kGdpK * 2, full + sl);
            bulk_copy(dst + kRecOff, ab + (size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec, kScanRec * 4, full + sl);
            for (int j = 0; j < N; ++j)
                bulk_copy(dst + kVOff + j * kScanBlkRows * 2, cr + qc + kc + ((size_t) h * N + j) * kGdpV + v0,
                          kScanBlkRows * 2, full + sl);
        }
        return;
    }
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    auto load_bf16x4 = [](const uint16_t* p) -> float4 {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        return make_float4(__uint_as_float((u.x & 0xFFFFu) << 16), __uint_as_float(u.x & 0xFFFF0000u),
                           __uint_as_float((u.y & 0xFFFFu) << 16), __uint_as_float(u.y & 0xFFFF0000u));
    };
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const int sl = r % kScanStages;
        mbar_wait(full + sl, (r / kScanStages) & 1);
        const uint8_t* row_b = stage_u8 + (size_t) sl * kRowBytes;
        const uint16_t* qk = reinterpret_cast<const uint16_t*>(row_b);
        const float* rec_p = reinterpret_cast<const float*>(row_b + kRecOff);
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(row_b + kVOff);
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
            const uint16_t* kp = qk + kGdpK * (j == N ? 0 : 1 + j);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = load_bf16x4(kp + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        float sc[kScanRec];
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(rec_p + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (load_proj_elem(vp + j * kScanBlkRows + vl) - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = load_bf16x4(qk + kGdpK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

// ---- WY-factored chunkwise Tensor-Core GDP prefill (N=3, conv=4, K=128, V=64) ----------------------------------------

constexpr int kWyChunkB = 16;
constexpr int kWyChunkM = kWyChunkB * 3;   // 48 Householder updates per chunk
constexpr int kWyScFloats = 84;            // 16 exp(G) + 16 exp(G_end-G) + 48 beta*exp(G) + 1 exp(G_end) + 3 pad

__device__ __forceinline__ void gdp_mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void gdp_cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void gdp_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void gdp_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ float4 bf16u2_to_f4(uint2 u) {
    return make_float4(__uint_as_float((u.x & 0xFFFFu) << 16), __uint_as_float(u.x & 0xFFFF0000u),
                       __uint_as_float((u.y & 0xFFFFu) << 16), __uint_as_float(u.y & 0xFFFF0000u));
}

__device__ __forceinline__ void gdp_tri_inv_48(__half (*s_L16)[56], __half (*s_T16)[56], __half (*s_M16)[56],
                                               int warp, int lane, int group, int tig) {
    if (warp < 3 && lane < 16) {
        const int off = warp * 16;
        float m[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) m[k] = (k == lane) ? 1.0f : 0.0f;
#pragma unroll
        for (int r = 1; r < 16; ++r) {
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) sum = fmaf(__half2float(s_L16[off + r][off + j]), m[j], sum);
            if (lane < r) m[r] = -sum;
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const __half hv = __float2half(m[r]);
            s_M16[off + r][off + lane] = hv;
            s_T16[off + lane][off + r] = hv;
        }
    } else if (warp == 3) {
        for (int i = lane; i < 256; i += 32) {
            const int r = i >> 4, col = i & 15;
            s_M16[r][16 + col] = __float2half(0.0f);
            s_M16[r][32 + col] = __float2half(0.0f);
            s_M16[16 + r][32 + col] = __float2half(0.0f);
        }
    }
    __syncthreads();
    if (warp < 6) {
        const int blk = warp >> 1, nj = warp & 1;
        const int a_r = (blk == 0) ? 16 : 32, a_c = (blk == 1) ? 16 : 0;
        const uint32_t* ar0 = reinterpret_cast<const uint32_t*>(&s_L16[a_r + group][a_c]);
        const uint32_t* ar1 = reinterpret_cast<const uint32_t*>(&s_L16[a_r + group + 8][a_c]);
        const uint32_t* bc = reinterpret_cast<const uint32_t*>(&s_T16[a_c + nj * 8 + group][a_c]);
        float acc[4] = {};
        const uint32_t af[4] = {ar0[tig], ar1[tig], ar0[4 + tig], ar1[4 + tig]};
        gdp_mma_f16(acc, af, bc[tig], bc[4 + tig]);
        const int col = a_c + nj * 8 + tig * 2;
        if (blk == 2) {
            *reinterpret_cast<__half2*>(&s_M16[a_r + group][col]) = __floats2half2_rn(acc[0], acc[1]);
            *reinterpret_cast<__half2*>(&s_M16[a_r + group + 8][col]) = __floats2half2_rn(acc[2], acc[3]);
        } else {
            s_T16[col + 0][a_r + group] = __float2half(acc[0]);
            s_T16[col + 1][a_r + group] = __float2half(acc[1]);
            s_T16[col + 0][a_r + group + 8] = __float2half(acc[2]);
            s_T16[col + 1][a_r + group + 8] = __float2half(acc[3]);
        }
    }
    __syncthreads();
    if (warp < 4) {
        const int blk = warp >> 1, nj = warp & 1;
        const int r_off = blk ? 32 : 16, c_off = blk ? 16 : 0;
        const uint32_t* dr0 = reinterpret_cast<const uint32_t*>(&s_M16[r_off + group][r_off]);
        const uint32_t* dr1 = reinterpret_cast<const uint32_t*>(&s_M16[r_off + group + 8][r_off]);
        const uint32_t* tc = reinterpret_cast<const uint32_t*>(&s_T16[c_off + nj * 8 + group][r_off]);
        float acc[4] = {};
        const uint32_t af[4] = {dr0[tig], dr1[tig], dr0[4 + tig], dr1[4 + tig]};
        gdp_mma_f16(acc, af, tc[tig], tc[4 + tig]);
        const int col = c_off + nj * 8 + tig * 2;
        *reinterpret_cast<__half2*>(&s_M16[r_off + group][col]) = __floats2half2_rn(-acc[0], -acc[1]);
        *reinterpret_cast<__half2*>(&s_M16[r_off + group + 8][col]) = __floats2half2_rn(-acc[2], -acc[3]);
        if (blk == 0) {
            s_T16[32 + col + 0][group] = __float2half(-acc[0]);
            s_T16[32 + col + 1][group] = __float2half(-acc[1]);
            s_T16[32 + col + 0][group + 8] = __float2half(-acc[2]);
            s_T16[32 + col + 1][group + 8] = __float2half(-acc[3]);
        }
    }
    __syncthreads();
    if (warp < 2) {
        const int nj = warp, col = nj * 8 + tig * 2;
        const float2 t0 = __half22float2(*reinterpret_cast<const __half2*>(&s_M16[32 + group][col]));
        const float2 t1 = __half22float2(*reinterpret_cast<const __half2*>(&s_M16[32 + group + 8][col]));
        float acc[4] = {t0.x, t0.y, t1.x, t1.y};
        const uint32_t* lr0 = reinterpret_cast<const uint32_t*>(&s_L16[32 + group][16]);
        const uint32_t* lr1 = reinterpret_cast<const uint32_t*>(&s_L16[32 + group + 8][16]);
        const uint32_t* mc = reinterpret_cast<const uint32_t*>(&s_T16[32 + nj * 8 + group][0]);
        const uint32_t af[4] = {lr0[tig], lr1[tig], lr0[4 + tig], lr1[4 + tig]};
        gdp_mma_f16(acc, af, mc[tig], mc[4 + tig]);
        s_T16[col + 0][32 + group] = __float2half(acc[0]);
        s_T16[col + 1][32 + group] = __float2half(acc[1]);
        s_T16[col + 0][32 + group + 8] = __float2half(acc[2]);
        s_T16[col + 1][32 + group + 8] = __float2half(acc[3]);
    }
    __syncthreads();
    if (warp < 2) {
        const int nj = warp, col = nj * 8 + tig * 2;
        const uint32_t* dr0 = reinterpret_cast<const uint32_t*>(&s_M16[32 + group][32]);
        const uint32_t* dr1 = reinterpret_cast<const uint32_t*>(&s_M16[32 + group + 8][32]);
        const uint32_t* sc = reinterpret_cast<const uint32_t*>(&s_T16[nj * 8 + group][32]);
        float acc[4] = {};
        const uint32_t af[4] = {dr0[tig], dr1[tig], dr0[4 + tig], dr1[4 + tig]};
        gdp_mma_f16(acc, af, sc[tig], sc[4 + tig]);
        *reinterpret_cast<__half2*>(&s_M16[32 + group][col]) = __floats2half2_rn(-acc[0], -acc[1]);
        *reinterpret_cast<__half2*>(&s_M16[32 + group + 8][col]) = __floats2half2_rn(-acc[2], -acc[3]);
    }
    __syncthreads();
}

struct alignas(16) GdpWyPrepSmem {
    __half s_k[kWyChunkM][136];
    __half s_v[kWyChunkM][72];
    __half s_M16[kWyChunkM][56];
    float s_G[kWyChunkB];
    float s_beta[kWyChunkM];
    union {
        struct {
            __half s_q[kWyChunkB][136];
            uint16_t raw[kWyChunkB + 3][384];
        } p1;
        struct {
            __half s_q[kWyChunkB][136];
            __half s_L16[kWyChunkM][56];
            __half s_T16[kWyChunkM][56];
            __half s_P[kWyChunkB][56];
        } p2;
    } u;
};
static_assert(sizeof(GdpWyPrepSmem) <= 49152, "GdpWyPrepSmem fits 2 CTAs/SM");

__global__ void __launch_bounds__(256, 2) gdp_wy_prep_kernel(
    const uint16_t* __restrict__ proj, int64_t ld, const float* __restrict__ conv_w,
    const float* __restrict__ conv_state, const float* __restrict__ ab, int64_t ld_ab,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    __half* __restrict__ K_out, __half* __restrict__ V_out, __half* __restrict__ M16_out,
    __half* __restrict__ Q_out, __half* __restrict__ P_out, float* __restrict__ SC_out,
    int rows, int n_chunks, int heads, int state_from_proj) {
    bk::pdl_wait();
    constexpr int kWarps = 8;
    const int chunk = blockIdx.x, head = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int t0 = chunk * kWyChunkB;
    const int B = min(kWyChunkB, rows - t0);
    const int M = B * 3;
    const size_t hc = (size_t) head * n_chunks + chunk;

    __shared__ GdpWyPrepSmem sm;
    const int qc = heads * kGdpK, kc = heads * 3 * kGdpK, cols = qc + kc + heads * 3 * kGdpV;
    const int q_off = head * kGdpK;
    const int k_off = qc + head * (3 * kGdpK);
    const int v_off = qc + kc + head * (3 * kGdpV);

    if (tid < B) {
        const float* abr = ab + (size_t) (t0 + tid) * ld_ab;
        sm.s_G[tid] = -__expf(a_log[head]) * softplusf(abr[head] + dt_bias[head]);
        const float* bp = abr + heads + head * 3;
        sm.s_beta[tid * 3 + 0] = 1.0f / (1.0f + __expf(-bp[0]));
        sm.s_beta[tid * 3 + 1] = 1.0f / (1.0f + __expf(-bp[1]));
        sm.s_beta[tid * 3 + 2] = 1.0f / (1.0f + __expf(-bp[2]));
    }

    auto load_raw = [&](int g_off, int n_ch) {
        const int u4_per_row = n_ch >> 3;
        if (t0 >= 3 || state_from_proj) {
            const int tot = (B + 3) * u4_per_row;
            for (int i = tid; i < tot; i += 256) {
                const int r = i / u4_per_row, u = i - r * u4_per_row;
                *reinterpret_cast<uint4*>(&sm.u.p1.raw[r][u * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(proj + (int64_t) (t0 - 3 + r) * ld + g_off + u * 8));
            }
        } else {
            for (int r = 0; r < 3; ++r)
                for (int ch = tid; ch < n_ch; ch += 256)
                    sm.u.p1.raw[r][ch] = __bfloat16_as_ushort(__float2bfloat16_rn(conv_state[(size_t) r * cols + g_off + ch]));
            const int tot = B * u4_per_row;
            for (int i = tid; i < tot; i += 256) {
                const int r = i / u4_per_row, u = i - r * u4_per_row;
                *reinterpret_cast<uint4*>(&sm.u.p1.raw[r + 3][u * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(proj + (size_t) (t0 + r) * ld + g_off + u * 8));
            }
        }
        __syncthreads();
    };
    auto silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };
    auto conv4 = [&](int g_off, int b, int ch0) -> float4 {
        const float4 x0 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 0][ch0]));
        const float4 x1 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 1][ch0]));
        const float4 x2 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 2][ch0]));
        const float4 x3 = bf16u2_to_f4(*reinterpret_cast<const uint2*>(&sm.u.p1.raw[b + 3][ch0]));
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 0) * 4));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 1) * 4));
        const float4 w2 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 2) * 4));
        const float4 w3 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (g_off + ch0 + 3) * 4));
        return make_float4(
            silu(fmaf(x0.x, w0.x, fmaf(x1.x, w0.y, fmaf(x2.x, w0.z, x3.x * w0.w)))),
            silu(fmaf(x0.y, w1.x, fmaf(x1.y, w1.y, fmaf(x2.y, w1.z, x3.y * w1.w)))),
            silu(fmaf(x0.z, w2.x, fmaf(x1.z, w2.y, fmaf(x2.z, w2.z, x3.z * w2.w)))),
            silu(fmaf(x0.w, w3.x, fmaf(x1.w, w3.y, fmaf(x2.w, w3.z, x3.w * w3.w)))));
    };

    load_raw(q_off, 128);
    if (tid == 0) {
        float acc = 0.0f;
        for (int b = 0; b < B; ++b) { acc += sm.s_G[b]; sm.s_G[b] = acc; }
    }
    for (int b = warp; b < B; b += kWarps) {
        const float4 v = conv4(q_off, b, lane * 4);
        const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
        const float inv = rsqrtf(ss + 1e-6f) * 0.08838834764831845f;
        const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
        const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
        *reinterpret_cast<uint2*>(&sm.u.p1.s_q[b][lane * 4]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    __syncthreads();

    load_raw(k_off, 384);
    for (int b = warp; b < B; b += kWarps) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float4 v = conv4(k_off, b, r * 128 + lane * 4);
            const float ss = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
            const float inv = rsqrtf(ss + 1e-6f);
            const __half2 h0 = __floats2half2_rn(v.x * inv, v.y * inv);
            const __half2 h1 = __floats2half2_rn(v.z * inv, v.w * inv);
            *reinterpret_cast<uint2*>(&sm.s_k[b * 3 + r][lane * 4]) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        }
    }
    __syncthreads();

    load_raw(v_off, 192);
    for (int b = warp; b < B; b += kWarps) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int ch0 = r * 64 + lane * 2;
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 0][ch0]);
            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 1][ch0]);
            const uint32_t u2 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 2][ch0]);
            const uint32_t u3 = *reinterpret_cast<const uint32_t*>(&sm.u.p1.raw[b + 3][ch0]);
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (v_off + ch0 + 0) * 4));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) (v_off + ch0 + 1) * 4));
            const float a0 = fmaf(__uint_as_float((u0 & 0xFFFFu) << 16), w0.x,
                                  fmaf(__uint_as_float((u1 & 0xFFFFu) << 16), w0.y,
                                       fmaf(__uint_as_float((u2 & 0xFFFFu) << 16), w0.z,
                                            __uint_as_float((u3 & 0xFFFFu) << 16) * w0.w)));
            const float a1 = fmaf(__uint_as_float(u0 & 0xFFFF0000u), w1.x,
                                  fmaf(__uint_as_float(u1 & 0xFFFF0000u), w1.y,
                                       fmaf(__uint_as_float(u2 & 0xFFFF0000u), w1.z,
                                            __uint_as_float(u3 & 0xFFFF0000u) * w1.w)));
            const float bv = sm.s_beta[b * 3 + r];
            *reinterpret_cast<__half2*>(&sm.s_v[b * 3 + r][lane * 2]) = __floats2half2_rn(silu(a0) * bv, silu(a1) * bv);
        }
    }
    if (B < kWyChunkB) {
        for (int i = M + warp; i < kWyChunkM; i += kWarps) {
            if (lane < 16) reinterpret_cast<uint4*>(sm.s_k[i])[lane] = make_uint4(0, 0, 0, 0);
            if (lane < 8) reinterpret_cast<uint4*>(sm.s_v[i])[lane] = make_uint4(0, 0, 0, 0);
        }
        for (int i = B + warp; i < kWyChunkB; i += kWarps)
            if (lane < 16) reinterpret_cast<uint4*>(sm.u.p1.s_q[i])[lane] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    __half* Kd = K_out + hc * (kWyChunkM * kGdpK);
    for (int i = tid; i < 768; i += 256)
        *reinterpret_cast<uint4*>(Kd + (i >> 4) * kGdpK + (i & 15) * 8) =
            *reinterpret_cast<const uint4*>(&sm.s_k[i >> 4][(i & 15) * 8]);
    __half* Vd = V_out + hc * (kWyChunkM * kGdpV);
    for (int i = tid; i < 384; i += 256)
        *reinterpret_cast<uint4*>(Vd + (i >> 3) * kGdpV + (i & 7) * 8) =
            *reinterpret_cast<const uint4*>(&sm.s_v[i >> 3][(i & 7) * 8]);
    __half* Qd = Q_out + hc * (kWyChunkB * kGdpK);
    *reinterpret_cast<uint4*>(Qd + (tid >> 4) * kGdpK + (tid & 15) * 8) =
        *reinterpret_cast<const uint4*>(&sm.u.p2.s_q[tid >> 4][(tid & 15) * 8]);
    const float G_end = sm.s_G[B - 1];
    float* sc_dst = SC_out + hc * kWyScFloats;
    if (tid < 16) {
        sc_dst[tid] = (tid < B) ? __expf(sm.s_G[tid]) : 0.0f;
        sc_dst[16 + tid] = (tid < B) ? __expf(G_end - sm.s_G[tid]) : 0.0f;
    }
    if (tid < 48) sc_dst[32 + tid] = (tid < M) ? (sm.s_beta[tid] * __expf(sm.s_G[tid / 3])) : 0.0f;
    if (tid == 0) sc_dst[80] = __expf(G_end);

    for (int tile = warp; tile < 24; tile += kWarps) {
        if (tile < 18) {
            const int mi = tile / 6, nj = tile % 6;
            const int r0 = mi * 16 + group, r1 = r0 + 8, c0 = nj * 8 + tig * 2;
            if (mi * 16 + 15 <= nj * 8) {
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r0][c0]) = __floats2half2_rn(0.0f, 0.0f);
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r1][c0]) = __floats2half2_rn(0.0f, 0.0f);
            } else {
                float acc[4] = {};
                const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(sm.s_k[r0]);
                const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(sm.s_k[r1]);
                const uint32_t* kc_p = reinterpret_cast<const uint32_t*>(sm.s_k[nj * 8 + group]);
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                    gdp_mma_f16(acc, af, kc_p[ks * 8 + tig], kc_p[ks * 8 + 4 + tig]);
                }
                auto eL = [&](int r, int col, float val) -> float {
                    return (r > col && r < M && col < M)
                        ? (sm.s_beta[r] * __expf(sm.s_G[r / 3] - sm.s_G[col / 3]) * val)
                        : ((r == col) ? 1.0f : 0.0f);
                };
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r0][c0]) = __floats2half2_rn(eL(r0, c0, acc[0]), eL(r0, c0 + 1, acc[1]));
                *reinterpret_cast<__half2*>(&sm.u.p2.s_L16[r1][c0]) = __floats2half2_rn(eL(r1, c0, acc[2]), eL(r1, c0 + 1, acc[3]));
            }
        } else {
            const int nj = tile - 18, c0 = nj * 8 + tig * 2;
            float acc[4] = {};
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(sm.u.p2.s_q[group]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(sm.u.p2.s_q[group + 8]);
            const uint32_t* kc_p = reinterpret_cast<const uint32_t*>(sm.s_k[nj * 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc, af, kc_p[ks * 8 + tig], kc_p[ks * 8 + 4 + tig]);
            }
            auto eP = [&](int b, int j, float val) -> float {
                return (b < B && j <= b * 3 + 2 && j < M) ? (val * __expf(sm.s_G[b] - sm.s_G[j / 3])) : 0.0f;
            };
            *reinterpret_cast<__half2*>(&sm.u.p2.s_P[group][c0]) = __floats2half2_rn(eP(group, c0, acc[0]), eP(group, c0 + 1, acc[1]));
            *reinterpret_cast<__half2*>(&sm.u.p2.s_P[group + 8][c0]) = __floats2half2_rn(eP(group + 8, c0, acc[2]), eP(group + 8, c0 + 1, acc[3]));
        }
    }
    __syncthreads();
    if (tid < 96) {
        const int br = tid / 6, bu = tid - br * 6;
        *reinterpret_cast<uint4*>(P_out + hc * (kWyChunkB * kWyChunkM) + br * kWyChunkM + bu * 8) =
            *reinterpret_cast<const uint4*>(&sm.u.p2.s_P[br][bu * 8]);
    }
    gdp_tri_inv_48(sm.u.p2.s_L16, sm.u.p2.s_T16, sm.s_M16, warp, lane, group, tig);
    __half* Md = M16_out + hc * (kWyChunkM * kWyChunkM);
    for (int i = tid; i < 288; i += 256) {
        const int r = i / 6, u = i - r * 6;
        *reinterpret_cast<uint4*>(Md + r * kWyChunkM + u * 8) = *reinterpret_cast<const uint4*>(&sm.s_M16[r][u * 8]);
    }
}

struct alignas(16) GdpWyScanBuf {
    __half s_k[kWyChunkM][136];
    __half s_M16[kWyChunkM][56];
    __half s_q[kWyChunkB][136];
    __half s_P[kWyChunkB][56];
    __half s_v[kWyChunkM][32];
    float s_sc[kWyScFloats];
};

struct alignas(16) GdpWyScanSmem {
    GdpWyScanBuf buf[2];
    __half s_T[32][56];
    float s_O[kWyChunkB][33];
    union {
        __half s_S[32][136];
        __half s_VnewT[32][56];
    } u;
};

__global__ void __launch_bounds__(256, 1) gdp_wy_scan_kernel(
    const __half* __restrict__ K_in, const __half* __restrict__ V_in, const __half* __restrict__ M16_in,
    const __half* __restrict__ Q_in, const __half* __restrict__ P_in, const float* __restrict__ SC_in,
    float* __restrict__ ssm_state, float* __restrict__ out, int rows, int n_chunks, int heads) {
    bk::pdl_wait();
    extern __shared__ __align__(16) uint8_t smem_raw[];
    GdpWyScanSmem& sm = *reinterpret_cast<GdpWyScanSmem*>(smem_raw);
    const int v_blk = blockIdx.x, head = blockIdx.y, v0 = v_blk * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int k_w0 = warp * 16;
    const size_t s_head_base = (size_t) head * kGdpV * kGdpK;

    float S_reg[2][2][4];
#pragma unroll
    for (int vh = 0; vh < 2; ++vh)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2, vr = v0 + vh * 16 + group;
            S_reg[vh][nt][0] = ssm_state[s_head_base + (size_t) vr * kGdpK + kc + 0];
            S_reg[vh][nt][1] = ssm_state[s_head_base + (size_t) vr * kGdpK + kc + 1];
            S_reg[vh][nt][2] = ssm_state[s_head_base + (size_t) (vr + 8) * kGdpK + kc + 0];
            S_reg[vh][nt][3] = ssm_state[s_head_base + (size_t) (vr + 8) * kGdpK + kc + 1];
        }

    auto issue_chunk = [&](int c, int slot) {
        GdpWyScanBuf& bf = sm.buf[slot];
        const size_t hc = (size_t) head * n_chunks + c;
        const __half* Kp = K_in + hc * (kWyChunkM * kGdpK);
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int idx = tid + k * 256;
            gdp_cp16(&bf.s_k[idx >> 4][(idx & 15) * 8], Kp + idx * 8);
        }
        gdp_cp16(&bf.s_q[tid >> 4][(tid & 15) * 8], Q_in + hc * (kWyChunkB * kGdpK) + tid * 8);
        if (tid < 96) {
            const int r = tid / 6, u = tid - r * 6;
            gdp_cp16(&bf.s_P[r][u * 8], P_in + hc * (kWyChunkB * kWyChunkM) + tid * 8);
        }
        if (tid < 192) {
            const int r = tid >> 2, u = tid & 3;
            gdp_cp16(&bf.s_v[r][u * 8], V_in + hc * (kWyChunkM * kGdpV) + r * kGdpV + v0 + u * 8);
        }
        const __half* Mp = M16_in + hc * (kWyChunkM * kWyChunkM);
        gdp_cp16(&bf.s_M16[tid / 6][(tid % 6) * 8], Mp + tid * 8);
        if (tid < 32) {
            const int idx = 256 + tid;
            gdp_cp16(&bf.s_M16[idx / 6][(idx % 6) * 8], Mp + idx * 8);
        }
        if (tid < 21) gdp_cp16(&bf.s_sc[tid * 4], SC_in + hc * kWyScFloats + tid * 4);
        gdp_cp_commit();
    };

    issue_chunk(0, 0);
    for (int c = 0; c < n_chunks; ++c) {
        const int cur = c & 1, t_rel = c * kWyChunkB, B = min(kWyChunkB, rows - t_rel);
        if (c + 1 < n_chunks) issue_chunk(c + 1, cur ^ 1);
#pragma unroll
        for (int vh = 0; vh < 2; ++vh)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kc = k_w0 + nt * 8 + tig * 2;
                *reinterpret_cast<__half2*>(&sm.u.s_S[vh * 16 + group][kc]) = __floats2half2_rn(S_reg[vh][nt][0], S_reg[vh][nt][1]);
                *reinterpret_cast<__half2*>(&sm.u.s_S[vh * 16 + group + 8][kc]) = __floats2half2_rn(S_reg[vh][nt][2], S_reg[vh][nt][3]);
            }
        if (c + 1 < n_chunks) gdp_cp_wait<1>();
        else gdp_cp_wait<0>();
        __syncthreads();

        const GdpWyScanBuf& bf = sm.buf[cur];
        if (warp < 6) {
            const int mi = warp >> 1, vh = warp & 1, r0 = mi * 16 + group, r1 = r0 + 8;
            float acc0[4] = {}, acc1[4] = {};
            const uint32_t* kr0 = reinterpret_cast<const uint32_t*>(bf.s_k[r0]);
            const uint32_t* kr1 = reinterpret_cast<const uint32_t*>(bf.s_k[r1]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {kr0[ks * 8 + tig], kr1[ks * 8 + tig], kr0[ks * 8 + 4 + tig], kr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16(acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const float sc_w0 = bf.s_sc[32 + r0], sc_w1 = bf.s_sc[32 + r1];
            auto store_t = [&](int vc0, const float (&a)[4]) {
                const float2 v0f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r0][vc0]));
                const float2 v1f = __half22float2(*reinterpret_cast<const __half2*>(&bf.s_v[r1][vc0]));
                sm.s_T[vc0 + 0][r0] = __float2half(v0f.x - sc_w0 * a[0]);
                sm.s_T[vc0 + 1][r0] = __float2half(v0f.y - sc_w0 * a[1]);
                sm.s_T[vc0 + 0][r1] = __float2half(v1f.x - sc_w1 * a[2]);
                sm.s_T[vc0 + 1][r1] = __float2half(v1f.y - sc_w1 * a[3]);
            };
            store_t(vh * 16 + tig * 2, acc0);
            store_t(vh * 16 + 8 + tig * 2, acc1);
        } else {
            const int vh = warp - 6;
            float acc0[4] = {}, acc1[4] = {};
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(bf.s_q[group]);
            const uint32_t* qr1 = reinterpret_cast<const uint32_t*>(bf.s_q[group + 8]);
            const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + group]);
            const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(sm.u.s_S[vh * 16 + 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t af[4] = {qr0[ks * 8 + tig], qr1[ks * 8 + tig], qr0[ks * 8 + 4 + tig], qr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc0, af, sc0[ks * 8 + tig], sc0[ks * 8 + 4 + tig]);
                gdp_mma_f16(acc1, af, sc1[ks * 8 + tig], sc1[ks * 8 + 4 + tig]);
            }
            const float g0 = bf.s_sc[group], g1 = bf.s_sc[group + 8];
            const int vc0 = vh * 16 + tig * 2, vc1 = vc0 + 8;
            sm.s_O[group][vc0 + 0] = g0 * acc0[0]; sm.s_O[group][vc0 + 1] = g0 * acc0[1];
            sm.s_O[group + 8][vc0 + 0] = g1 * acc0[2]; sm.s_O[group + 8][vc0 + 1] = g1 * acc0[3];
            sm.s_O[group][vc1 + 0] = g0 * acc1[0]; sm.s_O[group][vc1 + 1] = g0 * acc1[1];
            sm.s_O[group + 8][vc1 + 0] = g1 * acc1[2]; sm.s_O[group + 8][vc1 + 1] = g1 * acc1[3];
        }
        __syncthreads();

        if (warp < 6) {
            const int mi = warp >> 1, vh = warp & 1, r0 = mi * 16 + group, r1 = r0 + 8;
            const uint32_t* mr0 = reinterpret_cast<const uint32_t*>(bf.s_M16[r0]);
            const uint32_t* mr1 = reinterpret_cast<const uint32_t*>(bf.s_M16[r1]);
            const uint32_t* tc0 = reinterpret_cast<const uint32_t*>(sm.s_T[vh * 16 + group]);
            const uint32_t* tc1 = reinterpret_cast<const uint32_t*>(sm.s_T[vh * 16 + 8 + group]);
            float acc0[4] = {}, acc1[4] = {};
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {mr0[ks * 8 + tig], mr1[ks * 8 + tig], mr0[ks * 8 + 4 + tig], mr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc0, af, tc0[ks * 8 + tig], tc0[ks * 8 + 4 + tig]);
                gdp_mma_f16(acc1, af, tc1[ks * 8 + tig], tc1[ks * 8 + 4 + tig]);
            }
            const int vc0 = vh * 16 + tig * 2, vc1 = vc0 + 8;
            sm.u.s_VnewT[vc0 + 0][r0] = __float2half(acc0[0]); sm.u.s_VnewT[vc0 + 1][r0] = __float2half(acc0[1]);
            sm.u.s_VnewT[vc0 + 0][r1] = __float2half(acc0[2]); sm.u.s_VnewT[vc0 + 1][r1] = __float2half(acc0[3]);
            sm.u.s_VnewT[vc1 + 0][r0] = __float2half(acc1[0]); sm.u.s_VnewT[vc1 + 1][r0] = __float2half(acc1[1]);
            sm.u.s_VnewT[vc1 + 0][r1] = __float2half(acc1[2]); sm.u.s_VnewT[vc1 + 1][r1] = __float2half(acc1[3]);
        }
        __syncthreads();

        if (warp < 4) {
            const int nj = warp, vc0 = nj * 8 + tig * 2;
            float acc[4] = {sm.s_O[group][vc0], sm.s_O[group][vc0 + 1], sm.s_O[group + 8][vc0], sm.s_O[group + 8][vc0 + 1]};
            const uint32_t* pr0 = reinterpret_cast<const uint32_t*>(bf.s_P[group]);
            const uint32_t* pr1 = reinterpret_cast<const uint32_t*>(bf.s_P[group + 8]);
            const uint32_t* vnt = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[nj * 8 + group]);
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
                const uint32_t af[4] = {pr0[ks * 8 + tig], pr1[ks * 8 + tig], pr0[ks * 8 + 4 + tig], pr1[ks * 8 + 4 + tig]};
                gdp_mma_f16(acc, af, vnt[ks * 8 + tig], vnt[ks * 8 + 4 + tig]);
            }
            if (group < B && out)
                *reinterpret_cast<float2*>(out + ((size_t) (t_rel + group) * heads + head) * kGdpV + v0 + vc0) =
                    make_float2(acc[0], acc[1]);
            if (group + 8 < B && out)
                *reinterpret_cast<float2*>(out + ((size_t) (t_rel + group + 8) * heads + head) * kGdpV + v0 + vc0) =
                    make_float2(acc[2], acc[3]);
        }

        const float cdec = bf.s_sc[80];
#pragma unroll
        for (int vh = 0; vh < 2; ++vh)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                S_reg[vh][nt][0] *= cdec; S_reg[vh][nt][1] *= cdec;
                S_reg[vh][nt][2] *= cdec; S_reg[vh][nt][3] *= cdec;
            }
#pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            const int i0 = ks * 16 + tig * 2, i1 = i0 + 8;
            const __half2 se0 = __floats2half2_rn(bf.s_sc[16 + (i0 / 3)], bf.s_sc[16 + ((i0 + 1) / 3)]);
            const __half2 se1 = __floats2half2_rn(bf.s_sc[16 + (i1 / 3)], bf.s_sc[16 + ((i1 + 1) / 3)]);
            const uint32_t* vr00 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group]);
            const uint32_t* vr01 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[group + 8]);
            const uint32_t* vr10 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[16 + group]);
            const uint32_t* vr11 = reinterpret_cast<const uint32_t*>(sm.u.s_VnewT[16 + group + 8]);
            const uint32_t af0[4] = {vr00[ks * 8 + tig], vr01[ks * 8 + tig], vr00[ks * 8 + 4 + tig], vr01[ks * 8 + 4 + tig]};
            const uint32_t af1[4] = {vr10[ks * 8 + tig], vr11[ks * 8 + tig], vr10[ks * 8 + 4 + tig], vr11[ks * 8 + 4 + tig]};
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kcol = k_w0 + nt * 8 + group;
                const __half2 bk0 = __hmul2(__halves2half2(bf.s_k[i0][kcol], bf.s_k[i0 + 1][kcol]), se0);
                const __half2 bk1 = __hmul2(__halves2half2(bf.s_k[i1][kcol], bf.s_k[i1 + 1][kcol]), se1);
                gdp_mma_f16(S_reg[0][nt], af0, *reinterpret_cast<const uint32_t*>(&bk0), *reinterpret_cast<const uint32_t*>(&bk1));
                gdp_mma_f16(S_reg[1][nt], af1, *reinterpret_cast<const uint32_t*>(&bk0), *reinterpret_cast<const uint32_t*>(&bk1));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int vh = 0; vh < 2; ++vh)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int kc = k_w0 + nt * 8 + tig * 2, vr = v0 + vh * 16 + group;
            ssm_state[s_head_base + (size_t) vr * kGdpK + kc + 0] = S_reg[vh][nt][0];
            ssm_state[s_head_base + (size_t) vr * kGdpK + kc + 1] = S_reg[vh][nt][1];
            ssm_state[s_head_base + (size_t) (vr + 8) * kGdpK + kc + 0] = S_reg[vh][nt][2];
            ssm_state[s_head_base + (size_t) (vr + 8) * kGdpK + kc + 1] = S_reg[vh][nt][3];
        }
}

// Single-launch fused decode/verify GDP megakernel (N==3, conv==4, K==128, V==64): 1 CTA per (head, seg), 512 threads.
__device__ __forceinline__ void gdp_decode_mega_stage(
    int h, int row0, int rows, int heads, const float* __restrict__ proj, int64_t ld, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, int conv_head, const float* __restrict__ ab_in, float* __restrict__ rec_ab,
    int64_t ld_ab, const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ state,
    float* __restrict__ state_out, float* __restrict__ rec_conv, float* __restrict__ rec_in,
    const float* __restrict__ norm_w, float eps, float* __restrict__ y_out, Q81* __restrict__ yq) {
    __shared__ float s_qk[4][kGdpK];
    __shared__ float s_v[3][kGdpV];
    __shared__ float s_o[kGdpV];
    __shared__ float s_norm[kGdpV];
    __shared__ float s_wsum[16];
    __shared__ float s_ab[4];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qc = heads * kGdpK, kc = heads * 3 * kGdpK, cols = qc + kc + heads * 3 * kGdpV;
    const int qk_grp = tid >> 7;        // 0: q, 1..3: k[0..2]
    const int qk_c = tid & 127;
    const int gcol_qk = (qk_grp == 0) ? (h * kGdpK + qk_c) : (qc + (h * 3 + (qk_grp - 1)) * kGdpK + qk_c);
    const int v_j = tid >> 6, v_c = tid & 63;
    const int gcol_v = qc + kc + (h * 3 + v_j) * kGdpV + v_c;

    // Preload state, norm weights, conv taps, and a_log/dt_bias before pdl_wait().
    float s[4][4];
    const size_t h_base = (size_t) h * kGdpV * kGdpK;
#pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
        const float* srow = state + h_base + (size_t) (warp * 4 + vi) * kGdpK;
#pragma unroll
        for (int i = 0; i < 4; ++i) s[vi][i] = __ldcs(&srow[lane + 32 * i]);
    }
    if (tid < kGdpV) s_norm[tid] = __ldg(&norm_w[h * kGdpV + tid]);
    const float4 wqk = __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) gcol_qk * 4));
    const float4 wv = (tid < 192) ? __ldg(reinterpret_cast<const float4*>(conv_w + (size_t) gcol_v * 4))
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
    const float al_h = (tid == 0) ? __ldg(&a_log[h]) : 0.f;
    const float dt_h = (tid == 0) ? __ldg(&dt_bias[h]) : 0.f;

    bk::pdl_wait();
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    const bool inplace_conv = (rows == 1 && rec_in == nullptr);
    const int h0 = conv_head;
    const int h1 = (h0 == 2) ? 0 : (h0 + 1);
    const int h2 = (h1 == 2) ? 0 : (h1 + 1);
    for (int r = 0; r < rows; ++r) {
        // 1. Conv1d + SiLU for q, k[0..2] (512 threads) and v[0..2] (192 threads), plus decay/betas (4 threads).
        auto conv_at = [&](int c, const float4& wt, float& x_cur) -> float {
            float x0, x1, x2;
            if (inplace_conv) {
                x0 = conv_state[(size_t) h0 * cols + c];
                x1 = conv_state[(size_t) h1 * cols + c];
                x2 = conv_state[(size_t) h2 * cols + c];
            } else {
                x0 = (r >= 3) ? proj[(size_t) (row0 + r - 3) * ld + c] : conv_state[(size_t) r * cols + c];
                x1 = (r >= 2) ? proj[(size_t) (row0 + r - 2) * ld + c] : conv_state[(size_t) (r + 1) * cols + c];
                x2 = (r >= 1) ? proj[(size_t) (row0 + r - 1) * ld + c] : conv_state[(size_t) (r + 2) * cols + c];
            }
            x_cur = proj[(size_t) (row0 + r) * ld + c];
            const float acc = wt.x * x0 + wt.y * x1 + wt.z * x2 + wt.w * x_cur;
            return acc / (1.0f + expf(-acc));
        };
        float x_cur_qk = 0.f;
        const float y_qk = conv_at(gcol_qk, wqk, x_cur_qk);
        if (inplace_conv) conv_state[(size_t) h0 * cols + gcol_qk] = x_cur_qk;
        else if (rec_in) rec_in[(size_t) r * cols + gcol_qk] = x_cur_qk;
        const float ws = warp_sum(y_qk * y_qk);
        if (lane == 0) s_wsum[warp] = ws;
        if (tid < 192) {
            float x_cur_v = 0.f;
            const float y_v = conv_at(gcol_v, wv, x_cur_v);
            if (inplace_conv) conv_state[(size_t) h0 * cols + gcol_v] = x_cur_v;
            else if (rec_in) rec_in[(size_t) r * cols + gcol_v] = x_cur_v;
            if (rec_conv) rec_conv[(size_t) r * cols + gcol_v] = y_v;
            s_v[v_j][v_c] = y_v;
        }
        if (tid < 4) {
            const float* abi = ab_in + (size_t) (row0 + r) * ld_ab;
            const float val = (tid == 0) ? expf(-expf(al_h) * softplusf(abi[h] + dt_h))
                                         : 1.0f / (1.0f + expf(-abi[heads + h * 3 + (tid - 1)]));
            s_ab[tid] = val;
            if (rec_ab) {
                float* abr = rec_ab + (size_t) r * ld_ab;
                if (tid == 0) abr[h] = val;
                else abr[heads + h * 3 + (tid - 1)] = val;
            }
        }
        __syncthreads();
        const float ss = s_wsum[qk_grp * 4 + 0] + s_wsum[qk_grp * 4 + 1] + s_wsum[qk_grp * 4 + 2] + s_wsum[qk_grp * 4 + 3];
        const float y_norm = y_qk * (1.0f / sqrtf(ss + 1e-6f));
        s_qk[qk_grp][qk_c] = y_norm;
        if (rec_conv) rec_conv[(size_t) r * cols + gcol_qk] = y_norm;
        __syncthreads();

        // 2. Rank-3 Householder state update (16 warps, 4 v-rows/warp, state in registers).
        float qr[4], kr[3][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qr[i] = s_qk[0][lane + 32 * i];
            kr[0][i] = s_qk[1][lane + 32 * i];
            kr[1][i] = s_qk[2][lane + 32 * i];
            kr[2][i] = s_qk[3][lane + 32 * i];
        }
        const float decay = s_ab[0], b0 = s_ab[1], b1 = s_ab[2], b2 = s_ab[3];
        const float betas[3] = {b0, b1, b2};
#pragma unroll
        for (int vi = 0; vi < 4; ++vi) {
            const int v_idx = warp * 4 + vi;
#pragma unroll
            for (int i = 0; i < 4; ++i) s[vi][i] *= decay;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                float sk = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) sk += s[vi][i] * kr[j][i];
                sk = warp_sum(sk);
                const float d = betas[j] * (s_v[j][v_idx] - sk);
#pragma unroll
                for (int i = 0; i < 4; ++i) s[vi][i] += d * kr[j][i];
            }
            float o = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o += s[vi][i] * qr[i];
            o = warp_sum(o);
            if (lane == 0) s_o[v_idx] = o * qscale;
        }
        __syncthreads();

        // 3. Head-wide gated RMSNorm + Q8_1 quantization directly in warp 0 (bit-exact with gdp_gate_norm_kernel).
        if (warp == 0) {
            const float* gr = proj + (size_t) (row0 + r) * ld + cols + (size_t) h * kGdpV;
            float t[2], ss_o = 0.f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float g = gr[lane + 32 * i];
                t[i] = s_o[lane + 32 * i] * (g / (1.0f + expf(-g)));
                ss_o += t[i] * t[i];
            }
            const float inv = 1.0f / sqrtf(warp_sum(ss_o) / (float) kGdpV + eps);
            const size_t base_out = ((size_t) (row0 + r) * heads + h) * kGdpV;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float val = t[i] * inv * s_norm[lane + 32 * i];
                if (y_out) y_out[base_out + lane + 32 * i] = val;
                if (yq) q8_1_put(val, yq, (int64_t) base_out + lane + 32 * i);
            }
        }
        if (r + 1 < rows) __syncthreads();
    }

#pragma unroll
    for (int vi = 0; vi < 4; ++vi) {
        float* orow = state_out + h_base + (size_t) (warp * 4 + vi) * kGdpK;
#pragma unroll
        for (int i = 0; i < 4; ++i) __stcs(&orow[lane + 32 * i], s[vi][i]);
    }
}

__global__ void __launch_bounds__(512) gdp_decode_mega_kernel(
    const float* __restrict__ proj, int64_t ld, const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    const float* __restrict__ ab_in, float* __restrict__ rec_ab, int64_t ld_ab, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, const float* __restrict__ state, float* __restrict__ state_out,
    float* __restrict__ rec_conv, float* __restrict__ rec_in, const float* __restrict__ norm_w, float eps, int rows,
    int heads, float* __restrict__ y_out, Q81* __restrict__ yq) {
    gdp_decode_mega_stage(blockIdx.x, 0, rows, heads, proj, ld, conv_w, const_cast<float*>(conv_state), 0, ab_in, rec_ab,
                          ld_ab, a_log, dt_bias, state, state_out, rec_conv, rec_in, norm_w, eps, y_out, yq);
}

__global__ void __launch_bounds__(512) gdp_decode_mega_segs_kernel(
    const float* __restrict__ proj, int64_t ld, const float* __restrict__ conv_w, const float* __restrict__ ab_in,
    int64_t ld_ab, const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ norm_w,
    float eps, int heads, float* __restrict__ y_out, Q81* __restrict__ yq, const GdpSeg* __restrict__ segs, GdpOff off) {
    const GdpSeg sg = segs[blockIdx.y];
    gdp_decode_mega_stage(blockIdx.x, sg.row0, sg.rows, heads, proj, ld, conv_w, sg.conv_state + off.conv_state,
                          sg.conv_head, ab_in, sg.rec_ab ? sg.rec_ab + off.ab : nullptr, ld_ab, a_log, dt_bias,
                          sg.state + off.state, sg.state_win + off.state,
                          sg.rec_conv ? sg.rec_conv + off.rec : nullptr,
                          sg.rec_in ? sg.rec_in + off.rec : nullptr, norm_w, eps, y_out, yq);
}

// A warp per (row, head): kGdpV values, 2 a lane.
__global__ void gdp_gate_norm_kernel(const float* __restrict__ x, const float* __restrict__ gate, int64_t ld,
                                     const float* __restrict__ w, float eps, int heads, float* __restrict__ y,
                                     Q81* __restrict__ yq) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    float wn[2] = {0.f, 0.f};   // the norm's weights, read before the wait
    if (h < heads)
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = w[h * kGdpV + lane + 32 * i];
    bk::pdl_wait();
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const float* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = gr[lane + 32 * i];
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    float* yr = y + ((size_t) r * heads + h) * kGdpV;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v = t[i] * inv * wn[i];
        yr[lane + 32 * i] = v;
        if (yq) q8_1_put(v, yq, ((int64_t) r * heads + h) * kGdpV + lane + 32 * i);
    }
}

__device__ __forceinline__ size_t sf_idx_128x4_ops(int r, int kb, int k_blocks) {
    const int kt = (k_blocks + 3) >> 2;
    return (((size_t) (r >> 7) * kt + (kb >> 2)) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (kb & 3);
}

template <typename ProjT = float, bool kSwizzleLt = false>
__global__ void gdp_gate_norm_mxfp8_kernel(const float* __restrict__ x, const ProjT* __restrict__ gate, int64_t ld,
                                           const float* __restrict__ w, float eps, int heads,
                                           uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, int row_off) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    float wn[2] = {0.f, 0.f};
    if (h < heads)
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = w[h * kGdpV + lane + 32 * i];
    bk::pdl_wait();
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const ProjT* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = load_proj_elem(gr + lane + 32 * i);
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    uint8_t* cr = codes + ((size_t) r * heads + h) * kGdpV;
    const int kb_total = heads * (kGdpV >> 5);
    uint8_t* sr = scales + ((size_t) r * heads + h) * (kGdpV >> 5);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v = t[i] * inv * wn[i];
        float amax = fabsf(v);
#pragma unroll
        for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        uint8_t sb = 0u;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            const float ratio = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(ratio);
            int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
            if (e < -127) e = -127;
            if (e > 127) e = 127;
            sb = (uint8_t) (e + 127);
            inv_s = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
        }
        cr[lane + 32 * i] = (uint8_t) __nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3);
        if (lane == 0) {
            if constexpr (kSwizzleLt)
                scales[sf_idx_128x4_ops(row_off + r, h * (kGdpV >> 5) + i, kb_total)] = sb;
            else
                sr[i] = sb;
        }
    }
}

template <typename ProjT = float>
__global__ void gdp_gate_norm_nvfp4_kernel(const float* __restrict__ x, const ProjT* __restrict__ gate, int64_t ld,
                                           const float* __restrict__ w, float eps, int heads,
                                           uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    float wn[2] = {0.f, 0.f};
    if (h < heads)
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = w[h * kGdpV + lane + 32 * i];
    bk::pdl_wait();
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const ProjT* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = load_proj_elem(gr + lane + 32 * i);
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
    const int sub = lane >> 4, tl = lane & 15;
    uint8_t* cr = codes + ((size_t) r * heads + h) * (kGdpV >> 1);
    uint8_t* sr = scales + ((size_t) r * heads + h) * (kGdpV >> 4);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v = t[i] * inv * wn[i];
        float amax = fabsf(v);
#pragma unroll
        for (int m = 8; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
        uint8_t sb = 0u;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            sb = (uint8_t) __nv_cvt_float_to_fp8(fminf(amax * (8.0f / 6.0f), 448.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
            const float s_real = __half2float(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3));
            inv_s = s_real > 0.0f ? (8.0f / s_real) : 0.0f;
        }
        const float v_odd = __shfl_xor_sync(0xffffffffu, v, 1);
        if ((tl & 1) == 0) {
#if __CUDA_ARCH__ >= 1200
            uint32_t out = 0;
            asm volatile("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; cvt.u32.u8 %0, b; }"
                         : "=r"(out) : "f"(v_odd * inv_s), "f"(v * inv_s));
            cr[i * 16 + sub * 8 + (tl >> 1)] = (uint8_t) out;
#else
            cr[i * 16 + sub * 8 + (tl >> 1)] = 0;
#endif
        }
        if (tl == 0) sr[i * 2 + sub] = sb;
    }
}

unsigned elems_grid(int64_t n) { return (unsigned) std::min<int64_t>((n + 255) / 256, 65535); }

}  // namespace

void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, kStreams, streams);
    check("embed_streams");
}

void embed_streams_bf16(const uint16_t* table, const int32_t* tokens, int rows, int width, uint16_t* streams, void* stream) {
    if (rows <= 0) return;
    embed_streams_bf16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, kStreams, streams);
    check("embed_streams_bf16");
}

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, 1, out);
    check("embed_rows");
}

void replicate_streams(const float* x, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    replicate_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, width, streams);
    check("replicate_streams");
}

void replicate_streams_bf16(const float* x, int rows, int width, uint16_t* streams, void* stream) {
    if (rows <= 0) return;
    replicate_bf16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, width, streams);
    check("replicate_streams_bf16");
}

void relu2(const float* x, float* y, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(relu2_kernel, dim3(elems_grid(n)), dim3(256), 0, (cudaStream_t) stream, x, y, n, cap);
    check("relu2");
}

void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_combine: more than 16 slots a row");
    bk::launch_pdl(latent_combine_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, norm,
        eps, out);
    check("latent_combine");
}

void latent_combine_q8(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps,
                       void* out_q8, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots || width > 4 * kThreads || (width % 32) != 0)
        throw std::runtime_error("mistral5 latent_combine_q8: k or width out of range");
    bk::launch_pdl(latent_combine_q8_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, norm,
        eps, static_cast<Q81*>(out_q8));
    check("latent_combine_q8");
}

void latent_sum(const float* e, const float* w, int rows, int k, int width, float* out, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_sum: more than 16 slots a row");
    bk::launch_pdl(latent_sum_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, out);
    check("latent_sum");
}

void latent_sum_from_bf16(const uint16_t* e, const float* w, int rows, int k, int width, float* out, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_sum_from_bf16: more than 16 slots a row");
    bk::launch_pdl(latent_sum_from_bf16_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, out);
    check("latent_sum_from_bf16");
}

void latent_sum_bf16(const float* e, const float* w, int rows, int k, int width, uint16_t* out_bf16, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_sum_bf16: more than 16 slots a row");
    bk::launch_pdl(latent_sum_bf16_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, out_bf16);
    check("latent_sum_bf16");
}

void latent_sum_bf16_from_bf16(const uint16_t* e, const float* w, int rows, int k, int width, uint16_t* out_bf16,
                               void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_sum_bf16_from_bf16: more than 16 slots a row");
    bk::launch_pdl(latent_sum_bf16_from_bf16_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width,
                   out_bf16);
    check("latent_sum_bf16_from_bf16");
}

void rms_norm_bf16_rows(const uint16_t* x_bf16, const float* norm, int rows, int width, float eps, uint16_t* out_bf16,
                        void* stream) {
    if (rows <= 0) return;
    if (width > 16 * kThreads) throw std::runtime_error("mistral5 rms_norm_bf16_rows: width out of range");
    bk::launch_pdl(rms_norm_bf16_rows_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, x_bf16, norm, width,
                   eps, out_bf16);
    check("rms_norm_bf16_rows");
}

void latent_combine_bf16(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps,
                         uint16_t* out_bf16, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots || width > 4 * kThreads)
        throw std::runtime_error("mistral5 latent_combine_bf16: k or width out of range");
    bk::launch_pdl(latent_combine_bf16_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width,
                   norm, eps, out_bf16);
    check("latent_combine_bf16");
}

void latent_combine_bf16_from_bf16(const uint16_t* e, const float* w, int rows, int k, int width, const float* norm,
                                   float eps, uint16_t* out_bf16, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots || width > 4 * kThreads)
        throw std::runtime_error("mistral5 latent_combine_bf16_from_bf16: k or width out of range");
    bk::launch_pdl(latent_combine_bf16_from_bf16_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k,
                   width, norm, eps, out_bf16);
    check("latent_combine_bf16_from_bf16");
}

void bf16_lo(const float* x, uint16_t* hi_lo, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0 && (reinterpret_cast<uintptr_t>(hi_lo) & 7u) == 0) {
        const int64_t n4 = n >> 2;
        bf16_lo_vec4_kernel<<<elems_grid(n4), 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(hi_lo), n4);
    } else {
        bf16_lo_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, hi_lo, n);
    }
    check("bf16_lo");
}

void add(const float* a, const float* b, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(add_kernel, dim3(elems_grid(n)), dim3(256), 0, (cudaStream_t) stream, a, b, y, n);
    check("add");
}

void mtp_concat(const float* e, const float* h, const float* we, const float* wh, float eps, int rows, int width,
                float* out, void* stream) {
    if (rows <= 0) return;
    mtp_concat_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(e, h, we, wh, eps, width, out);
    check("mtp_concat");
}

void gdp_conv(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s, float* out,
              float* in_copy, void* stream) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_kernel, dim3((unsigned) ((cols + 255) / 256), (unsigned) rows), dim3(256), 0,
        (cudaStream_t) stream, proj, ld, w, state, rows, cols, s.conv, out, in_copy);
    check("gdp_conv");
}

void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream) {
    if (rows <= 0 || layers <= 0) return;
    const int cols = s.conv_cols();
    gdp_conv_commit_kernel<float><<<dim3((unsigned) ((cols + 255) / 256), (unsigned) layers), 256, 0, (cudaStream_t) stream>>>(
        in, ld, in_stride, state, (int64_t) (s.conv - 1) * cols, rows, cols, s.conv);
    check("gdp_conv_commit");
}

void gdp_conv_commit_bf16(const uint16_t* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                          void* stream) {
    if (rows <= 0 || layers <= 0) return;
    const int cols = s.conv_cols();
    gdp_conv_commit_kernel<uint16_t><<<dim3((unsigned) ((cols + 255) / 256), (unsigned) layers), 256, 0, (cudaStream_t) stream>>>(
        in, ld, in_stride, state, (int64_t) (s.conv - 1) * cols, rows, cols, s.conv);
    check("gdp_conv_commit_bf16");
}

void gdp_conv_rotate(float* state, int layers, int head, const GdpShape& s, void* stream) {
    if (head == 0 || layers <= 0 || s.conv != 4) return;
    const int cols = s.conv_cols();
    gdp_conv_rotate_kernel<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) layers), 256, 0, (cudaStream_t) stream>>>(
        state, (int64_t) (s.conv - 1) * cols, cols, head);
    check("gdp_conv_rotate");
}

__global__ void uma_copy_u4_kernel(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t n16, size_t tail) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += stride)
        d4[i] = s4[i];
    if (blockIdx.x == 0 && threadIdx.x < tail) {
        const size_t base = n16 << 4;
        dst[base + threadIdx.x] = src[base + threadIdx.x];
    }
}

__global__ void uma_copy_u1_kernel(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t bytes) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += stride)
        dst[i] = src[i];
}

void uma_copy_bytes(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    if (((reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(s)) & 15u) == 0u) {
        const size_t n16 = bytes >> 4;
        const size_t tail = bytes & 15u;
        const unsigned blocks = (unsigned) std::max<size_t>(1, std::min<size_t>((n16 + 255u) >> 8, 1024u));
        uma_copy_u4_kernel<<<blocks, 256, 0, st>>>(d, s, n16, tail);
    } else {
        const unsigned blocks = (unsigned) std::max<size_t>(1, std::min<size_t>((bytes + 255u) >> 8, 1024u));
        uma_copy_u1_kernel<<<blocks, 256, 0, st>>>(d, s, bytes);
    }
    check("uma_copy_bytes");
}

void gdp_conv_prep(const float* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                   float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                   void* stream) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    if (rows >= kConvRowsFrom) {   // a prompt chunk's rows: a block a vector of kConvRows rows, the same bits
        const dim3 grid((unsigned) (cols / kGdpK + 1), (unsigned) ((rows + kConvRows - 1) / kConvRows));
        const auto go = [&](auto kernel) {
            bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, (cudaStream_t) stream, proj, ld, w, state, cols, out, in_copy, ab, ld_ab,
                           a_log, dt_bias, s.heads, s.n, rows, 0);
        };
        switch (s.conv) {
        case 2: go(gdp_conv_prep_rows_kernel<2, float, float>); break;
        case 3: go(gdp_conv_prep_rows_kernel<3, float, float>); break;
        case 4: go(gdp_conv_prep_rows_kernel<4, float, float>); break;
        case 5: go(gdp_conv_prep_rows_kernel<5, float, float>); break;
        case 6: go(gdp_conv_prep_rows_kernel<6, float, float>); break;
        case 7: go(gdp_conv_prep_rows_kernel<7, float, float>); break;
        case 8: go(gdp_conv_prep_rows_kernel<8, float, float>); break;
        default: go(gdp_conv_prep_rows_kernel<9, float, float>); break;
        }
    } else {
        bk::launch_pdl(gdp_conv_prep_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                       (cudaStream_t) stream, proj, ld, w, state, cols, s.conv, out, in_copy, ab, ld_ab, a_log, dt_bias,
                       s.heads, s.n);
    }
    check("gdp_conv_prep");
}

void gdp_conv_prep_bf16(const uint16_t* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                        float* out, float* in_copy, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                        void* stream, bool state_from_proj) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep_bf16: 2 to 9 taps");
    const int cols = s.conv_cols();
    const dim3 grid((unsigned) (cols / kGdpK + 1), (unsigned) ((rows + kConvRows - 1) / kConvRows));
    const auto go = [&](auto kernel) {
        bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, (cudaStream_t) stream, proj, ld, w, state, cols, out, in_copy, ab, ld_ab, a_log,
                       dt_bias, s.heads, s.n, rows, state_from_proj ? 1 : 0);
    };
    switch (s.conv) {
    case 2: go(gdp_conv_prep_rows_kernel<2, uint16_t, float>); break;
    case 3: go(gdp_conv_prep_rows_kernel<3, uint16_t, float>); break;
    case 4: go(gdp_conv_prep_rows_kernel<4, uint16_t, float>); break;
    case 5: go(gdp_conv_prep_rows_kernel<5, uint16_t, float>); break;
    case 6: go(gdp_conv_prep_rows_kernel<6, uint16_t, float>); break;
    case 7: go(gdp_conv_prep_rows_kernel<7, uint16_t, float>); break;
    case 8: go(gdp_conv_prep_rows_kernel<8, uint16_t, float>); break;
    default: go(gdp_conv_prep_rows_kernel<9, uint16_t, float>); break;
    }
    check("gdp_conv_prep_bf16");
}

void gdp_conv_prep_bf16_out(const uint16_t* proj, int64_t ld, const float* w, const float* state, int rows, const GdpShape& s,
                            uint16_t* out, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                            void* stream, bool state_from_proj) {
    if (rows <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep_bf16_out: 2 to 9 taps");
    const int cols = s.conv_cols();
    const dim3 grid((unsigned) (cols / kGdpK + 1), (unsigned) ((rows + kConvRows - 1) / kConvRows));
    const auto go = [&](auto kernel) {
        bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, (cudaStream_t) stream, proj, ld, w, state, cols, out, (float*) nullptr,
                       ab, ld_ab, a_log, dt_bias, s.heads, s.n, rows, state_from_proj ? 1 : 0);
    };
    switch (s.conv) {
    case 2: go(gdp_conv_prep_rows_kernel<2, uint16_t, uint16_t>); break;
    case 3: go(gdp_conv_prep_rows_kernel<3, uint16_t, uint16_t>); break;
    case 4: go(gdp_conv_prep_rows_kernel<4, uint16_t, uint16_t>); break;
    case 5: go(gdp_conv_prep_rows_kernel<5, uint16_t, uint16_t>); break;
    case 6: go(gdp_conv_prep_rows_kernel<6, uint16_t, uint16_t>); break;
    case 7: go(gdp_conv_prep_rows_kernel<7, uint16_t, uint16_t>); break;
    case 8: go(gdp_conv_prep_rows_kernel<8, uint16_t, uint16_t>); break;
    default: go(gdp_conv_prep_rows_kernel<9, uint16_t, uint16_t>); break;
    }
    check("gdp_conv_prep_bf16_out");
}

void gdp_conv_prep_segs(const float* proj, int64_t ld, const float* w, int rows, const GdpShape& s, const float* ab_in,
                        int64_t ld_ab, const float* a_log, const float* dt_bias, const GdpSeg* segs, int nseg, const GdpOff& off,
                        void* stream) {
    if (rows <= 0 || nseg <= 0) return;
    if (s.conv < 2 || s.conv > 9) throw std::runtime_error("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_prep_segs_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                   (cudaStream_t) stream, proj, ld, w, cols, s.conv, ab_in, ld_ab, a_log, dt_bias, s.heads, s.n, segs, nseg, off);
    check("gdp_conv_prep_segs");
}

void gdp_scan_segs(int64_t ld_ab, const GdpShape& s, float* out, const GdpSeg* segs, int nseg, const GdpOff& off, void* stream) {
    if (nseg <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps), (unsigned) nseg);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_scan_segs_kernel<1>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 2: bk::launch_pdl(gdp_scan_segs_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 3: bk::launch_pdl(gdp_scan_segs_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    case 4: bk::launch_pdl(gdp_scan_segs_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, ld_ab, s.heads, out, segs, off); break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan_segs");
}

void gdp_prep(float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, int rows, const GdpShape& s,
              void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_prep_kernel, dim3(rows), dim3(kPrepThreads), 0, (cudaStream_t) stream, conv, ab, ld_ab, a_log,
        dt_bias, s.heads, s.n);
    check("gdp_prep");
}

void gdp_scan(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
              const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const int warps = s.heads * kGdpV;
    const dim3 grid((unsigned) ((warps + kScanWarps - 1) / kScanWarps));
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1:
        bk::launch_pdl(gdp_scan_kernel<1>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 2:
        bk::launch_pdl(gdp_scan_kernel<2>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 3:
        bk::launch_pdl(gdp_scan_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    case 4:
        bk::launch_pdl(gdp_scan_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    default: throw std::runtime_error("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan");
}

void gdp_gram(const float* conv, float* ab, int64_t ld_ab, int rows, const GdpShape& s, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) ((s.heads + 7) / 8), (unsigned) rows), blk(256);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_gram_kernel<1, float>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 2: bk::launch_pdl(gdp_gram_kernel<2, float>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 3: bk::launch_pdl(gdp_gram_kernel<3, float>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 4: bk::launch_pdl(gdp_gram_kernel<4, float>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    default: throw std::runtime_error("mistral5 gdp_gram: 1 to 4 Householder steps");
    }
    check("gdp_gram");
}

void gdp_gram_bf16(const uint16_t* conv, float* ab, int64_t ld_ab, int rows, const GdpShape& s, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) ((s.heads + 7) / 8), (unsigned) rows), blk(256);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_gram_kernel<1, uint16_t>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 2: bk::launch_pdl(gdp_gram_kernel<2, uint16_t>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 3: bk::launch_pdl(gdp_gram_kernel<3, uint16_t>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    case 4: bk::launch_pdl(gdp_gram_kernel<4, uint16_t>, grid, blk, 0, st, conv, ab, ld_ab, s.heads); break;
    default: throw std::runtime_error("mistral5 gdp_gram_bf16: 1 to 4 Householder steps");
    }
    check("gdp_gram_bf16");
}

void gdp_scan_prompt(const float* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) (s.heads * (kGdpV / kScanBlkRows)));
    const cudaStream_t st = (cudaStream_t) stream;
    const auto go = [&](auto kernel, int n) {
        const size_t smem = (size_t) kScanStages * (kGdpK * (1 + n) + kScanRec + n * kScanBlkRows) * sizeof(float) + 2 * kScanStages * 8;
        bk::launch_pdl(kernel, grid, dim3((kScanBlkWarps + 1) * 32), smem, st, conv, ab, ld_ab, state, state_out, rows, s.heads, out);
    };
    switch (s.n) {
    case 1: go(gdp_scan_prompt_kernel<1>, 1); break;
    case 2: go(gdp_scan_prompt_kernel<2>, 2); break;
    case 3: go(gdp_scan_prompt_kernel<3>, 3); break;
    case 4: go(gdp_scan_prompt_kernel<4>, 4); break;
    default: throw std::runtime_error("mistral5 gdp_scan_prompt: 1 to 4 Householder steps");
    }
    check("gdp_scan_prompt");
}

void gdp_scan_prompt_bf16(const uint16_t* conv, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                          const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) (s.heads * (kGdpV / kScanBlkRows)));
    const cudaStream_t st = (cudaStream_t) stream;
    const auto go = [&](auto kernel, int n) {
        const size_t row_b = (size_t) kGdpK * (1 + n) * 2 + kScanRec * 4 + (size_t) n * kScanBlkRows * 2;
        const size_t smem = (size_t) kScanStages * row_b + 2 * kScanStages * 8;
        bk::launch_pdl(kernel, grid, dim3((kScanBlkWarps + 1) * 32), smem, st, conv, ab, ld_ab, state, state_out, rows, s.heads, out);
    };
    switch (s.n) {
    case 1: go(gdp_scan_prompt_bf16_kernel<1>, 1); break;
    case 2: go(gdp_scan_prompt_bf16_kernel<2>, 2); break;
    case 3: go(gdp_scan_prompt_bf16_kernel<3>, 3); break;
    case 4: go(gdp_scan_prompt_bf16_kernel<4>, 4); break;
    default: throw std::runtime_error("mistral5 gdp_scan_prompt_bf16: 1 to 4 Householder steps");
    }
    check("gdp_scan_prompt_bf16");
}

size_t gdp_wy_scratch_bytes(int rows, int heads) {
    const size_t hc = (size_t) heads * (size_t) ((rows + kWyChunkB - 1) / kWyChunkB);
    auto a256 = [](size_t x) { return (x + 255u) & ~(size_t) 255u; };
    return a256(hc * kWyChunkM * kGdpK * sizeof(__half)) + a256(hc * kWyChunkM * kGdpV * sizeof(__half)) +
           a256(hc * kWyChunkM * kWyChunkM * sizeof(__half)) + a256(hc * kWyChunkB * kGdpK * sizeof(__half)) +
           a256(hc * kWyChunkB * kWyChunkM * sizeof(__half)) + a256(hc * kWyScFloats * sizeof(float));
}

void gdp_wy_prefill_bf16(const uint16_t* proj, int64_t ld, const float* conv_w, const float* conv_state,
                         const float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                         float* state, int rows, const GdpShape& s, float* out, void* scratch, void* stream,
                         bool state_from_proj) {
    if (rows <= 0) return;
    const int n_chunks = (rows + kWyChunkB - 1) / kWyChunkB;
    const size_t hc = (size_t) s.heads * (size_t) n_chunks;
    auto a256 = [](size_t x) { return (x + 255u) & ~(size_t) 255u; };
    auto* base = static_cast<uint8_t*>(scratch);
    auto* K_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkM * kGdpK * sizeof(__half));
    auto* V_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkM * kGdpV * sizeof(__half));
    auto* M16_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkM * kWyChunkM * sizeof(__half));
    auto* Q_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkB * kGdpK * sizeof(__half));
    auto* P_buf = reinterpret_cast<__half*>(base);
    base += a256(hc * kWyChunkB * kWyChunkM * sizeof(__half));
    auto* SC_buf = reinterpret_cast<float*>(base);
    const cudaStream_t st = (cudaStream_t) stream;
    static bool scan_attr = false;
    if (!scan_attr) {
        cudaFuncSetAttribute(gdp_wy_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(GdpWyScanSmem));
        scan_attr = true;
    }
    bk::launch_pdl(gdp_wy_prep_kernel, dim3((unsigned) n_chunks, (unsigned) s.heads), dim3(256), 0, st,
                   proj, ld, conv_w, conv_state, ab, ld_ab, a_log, dt_bias, K_buf, V_buf, M16_buf, Q_buf, P_buf, SC_buf,
                   rows, n_chunks, s.heads, state_from_proj ? 1 : 0);
    bk::launch_pdl(gdp_wy_scan_kernel, dim3(2u, (unsigned) s.heads), dim3(256), sizeof(GdpWyScanSmem), st,
                   K_buf, V_buf, M16_buf, Q_buf, P_buf, SC_buf, state, out, rows, n_chunks, s.heads);
    check("gdp_wy_prefill_bf16");
}

void gdp_decode_mega(const float* proj, int64_t ld, const float* conv_w, const float* conv_state, const float* ab_in,
                     float* rec_ab, int64_t ld_ab, const float* a_log, const float* dt_bias, const float* state,
                     float* state_out, float* rec_conv, float* rec_in, const float* norm_w, float eps, int rows,
                     const GdpShape& s, float* y, void* yq, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_decode_mega_kernel, dim3((unsigned) s.heads), dim3(512), 0, (cudaStream_t) stream, proj, ld,
                   conv_w, conv_state, ab_in, rec_ab, ld_ab, a_log, dt_bias, state, state_out, rec_conv, rec_in,
                   norm_w, eps, rows, s.heads, y, static_cast<Q81*>(yq));
    check("gdp_decode_mega");
}

void gdp_decode_mega_segs(const float* proj, int64_t ld, const float* conv_w, const float* ab_in, int64_t ld_ab,
                          const float* a_log, const float* dt_bias, const float* norm_w, float eps, const GdpShape& s,
                          float* y, void* yq, const GdpSeg* segs, int nseg, GdpOff off, void* stream) {
    if (nseg <= 0) return;
    bk::launch_pdl(gdp_decode_mega_segs_kernel, dim3((unsigned) s.heads, (unsigned) nseg), dim3(512), 0,
                   (cudaStream_t) stream, proj, ld, conv_w, ab_in, ld_ab, a_log, dt_bias, norm_w, eps, s.heads, y,
                   static_cast<Q81*>(yq), segs, off);
    check("gdp_decode_mega_segs");
}

void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* yq, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_gate_norm_kernel, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
        (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, y, static_cast<Q81*>(yq));
    check("gdp_gate_norm");
}

void gdp_gate_norm_mxfp8(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                         uint8_t* codes, uint8_t* scales, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_gate_norm_mxfp8_kernel<float, false>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                   (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales, 0);
    check("gdp_gate_norm_mxfp8");
}

void gdp_gate_norm_mxfp8_bf16(const float* x, const uint16_t* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                              uint8_t* codes, uint8_t* scales, void* stream, bool swizzle_128x4, int row_off) {
    if (rows <= 0) return;
    if (swizzle_128x4)
        bk::launch_pdl(gdp_gate_norm_mxfp8_kernel<uint16_t, true>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                       (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales, row_off);
    else
        bk::launch_pdl(gdp_gate_norm_mxfp8_kernel<uint16_t, false>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                       (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales, 0);
    check("gdp_gate_norm_mxfp8_bf16");
}

void gdp_gate_norm_nvfp4(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                         uint8_t* codes, uint8_t* scales, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_gate_norm_nvfp4_kernel<float>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                   (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales);
    check("gdp_gate_norm_nvfp4");
}

void gdp_gate_norm_nvfp4_bf16(const float* x, const uint16_t* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                              uint8_t* codes, uint8_t* scales, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_gate_norm_nvfp4_kernel<uint16_t>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                   (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales);
    check("gdp_gate_norm_nvfp4_bf16");
}

namespace {

__device__ __forceinline__ float decode_mx8_elem(const uint8_t* blk, int idx_in_128) {
    const uint32_t u = blk[idx_in_128 >> 5];
    const float scale = u == 0xFFu ? 0.0f : u == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(u << 23);
    __nv_fp8_e4m3 c;
    c.__x = blk[4 + idx_in_128];
    const float v = (float) c * scale;
    return isfinite(v) ? v : 0.0f;
}

template <bool kMseClip>
__global__ void mx8_to_q4_0_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ q, int64_t blocks, int kb) {
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= blocks) return;
    const int lane = threadIdx.x & 31;
    const int64_t row = b / kb;
    const int j = (int) (b % kb);
    const uint8_t* blk = w + (row * (kb >> 2) + (j >> 2)) * 132;
    const float v = decode_mx8_elem(blk, (j & 3) * 32 + lane);
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    float d = 0.0f;
    if constexpr (kMseClip) {
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, fabsf(v) == amax);
        const float signed_max = __shfl_sync(0xFFFFFFFFu, v, __ffs(m) - 1);
        const float base_d = signed_max / -8.0f;
        const float shrinks[7] = {1.0f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
        float best_err = 1e38f;
#pragma unroll
        for (int si = 0; si < 7; ++si) {
            const float cand_d = __half2float(__float2half(base_d * shrinks[si]));
            const float id = cand_d != 0.0f ? 1.0f / cand_d : 0.0f;
            const int qi = max(0, min(15, (int) floorf(v * id + 8.5f)));
            const float diff = v - (float) (qi - 8) * cand_d;
            float err = diff * diff;
            for (int o = 16; o > 0; o >>= 1) err += __shfl_xor_sync(0xFFFFFFFFu, err, o);
            if (err < best_err) { best_err = err; d = cand_d; }
        }
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const int x0 = max(0, min(15, (int) floorf(v * id + 8.5f)));
        const int x1 = __shfl_sync(0xFFFFFFFFu, x0, (lane + 16) & 31);
        uint8_t* out = q + b * 18;
        if (lane < 16) out[2 + lane] = (uint8_t) (x0 | (x1 << 4));
        if (lane == 0) *reinterpret_cast<__half*>(out) = __float2half(d);
    } else {
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, fabsf(v) == amax);
        const float signed_max = __shfl_sync(0xFFFFFFFFu, v, __ffs(m) - 1);
        d = signed_max / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const float hi = __shfl_sync(0xFFFFFFFFu, v, (lane + 16) & 31);
        uint8_t* out = q + b * 18;
        if (lane < 16) {
            const int x0 = min(15, (int) (v * id + 8.5f));
            const int x1 = min(15, (int) (hi * id + 8.5f));
            out[2 + lane] = (uint8_t) (x0 | (x1 << 4));
        }
        if (lane == 0) *reinterpret_cast<__half*>(out) = __float2half(d);
    }
}

// One block (8 warps = 256 threads) per 256-value Q4_K super-block (144 bytes): 8 sub-blocks of 32 values.
template <bool kMseClip>
__global__ void mx8_to_q4_k_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ q, int64_t sblocks, int ksb) {
    const int64_t sb = (int64_t) blockIdx.x;
    if (sb >= sblocks) return;
    const int sub = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;  // 0..31
    const int64_t row = sb / ksb;
    const int sbi = (int) (sb % ksb);
    const uint8_t* blk = w + (row * (int64_t) (ksb * 2) + sbi * 2 + (sub >> 2)) * 132;
    const float v = decode_mx8_elem(blk, (sub & 3) * 32 + lane);

    float vmin = v, vmax = v;
    for (int o = 16; o > 0; o >>= 1) {
        vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, o));
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, o));
    }
    const float wmin = fminf(vmin, 0.0f), wmax = fmaxf(vmax, 0.0f);
    float sub_d = (wmax - wmin) / 15.0f;
    float sub_m = -wmin;
    if constexpr (kMseClip) {
        const float shrinks[7] = {1.0f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
        float best_err = 1e38f;
#pragma unroll
        for (int si = 0; si < 7; ++si) {
            const float lo = wmin * shrinks[si], hi = wmax * shrinks[si];
            const float cd = (hi - lo) / 15.0f;
            const float cm = -lo;
            const float id = cd > 0.0f ? 1.0f / cd : 0.0f;
            const int qi = max(0, min(15, (int) rintf((v + cm) * id)));
            const float diff = v - ((float) qi * cd - cm);
            float err = diff * diff;
            for (int o = 16; o > 0; o >>= 1) err += __shfl_xor_sync(0xFFFFFFFFu, err, o);
            if (err < best_err) { best_err = err; sub_d = cd; sub_m = cm; }
        }
    }
    __shared__ float sd[8], sm[8];
    __shared__ uint8_t qsc[8], qmn[8];
    __shared__ uint8_t qvals[8][32];
    if (lane == 0) { sd[sub] = sub_d; sm[sub] = sub_m; }
    __syncthreads();

    __shared__ float dall_s, dmin_s;
    if (threadIdx.x == 0) {
        float max_d = 0.0f, max_m = 0.0f;
        for (int i = 0; i < 8; ++i) { max_d = fmaxf(max_d, sd[i]); max_m = fmaxf(max_m, sm[i]); }
        const __half hd = __float2half(max_d / 63.0f);
        const __half hm = __float2half(max_m / 63.0f);
        dall_s = __half2float(hd);
        dmin_s = __half2float(hm);
        uint8_t* out = q + sb * 144;
        *reinterpret_cast<__half2*>(out) = make_half2(hd, hm);
        const float id = dall_s > 0.0f ? 1.0f / dall_s : 0.0f;
        const float im = dmin_s > 0.0f ? 1.0f / dmin_s : 0.0f;
        for (int i = 0; i < 8; ++i) {
            qsc[i] = (uint8_t) min(63, max(0, (int) rintf(sd[i] * id)));
            qmn[i] = (uint8_t) min(63, max(0, (int) rintf(sm[i] * im)));
        }
        uint8_t* sc = out + 4;
        for (int i = 0; i < 4; ++i) {
            sc[i]     = (uint8_t) ((qsc[i] & 63) | ((qsc[i + 4] >> 4) << 6));
            sc[i + 4] = (uint8_t) ((qmn[i] & 63) | ((qmn[i + 4] >> 4) << 6));
            sc[i + 8] = (uint8_t) ((qsc[i + 4] & 0xF) | ((qmn[i + 4] & 0xF) << 4));
        }
    }
    __syncthreads();

    const float eff_d = dall_s * (float) qsc[sub];
    const float eff_m = dmin_s * (float) qmn[sub];
    const float inv_d = eff_d > 0.0f ? 1.0f / eff_d : 0.0f;
    qvals[sub][lane] = (uint8_t) max(0, min(15, (int) rintf((v + eff_m) * inv_d)));
    __syncthreads();

    if (threadIdx.x < 128) {
        const int il = threadIdx.x >> 5;   // 0..3
        const int l = threadIdx.x & 31;    // 0..31
        uint8_t* qs = q + sb * 144 + 16;
        qs[32 * il + l] = (uint8_t) (qvals[2 * il][l] | (qvals[2 * il + 1][l] << 4));
    }
}

__global__ void bf16_to_mx8_kernel(const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t blocks128, int k128) {
    const int lane = threadIdx.x & 31;
    const int sub = (threadIdx.x >> 5) & 3;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 7) + (threadIdx.x >> 7);
    if (b >= blocks128) return;
    const int64_t row = b / k128;
    const int g = (int) (b % k128);
    const uint16_t h = src[(row * (int64_t) k128 + g) * 128 + sub * 32 + lane];
    float v = __uint_as_float((uint32_t) h << 16);
    if (!isfinite(v)) v = 0.0f;
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    uint8_t ue8m0 = 0;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const int e = (int) ceilf(log2f(amax / 448.0f));
        const int clamped = max(-126, min(127, e));
        ue8m0 = (uint8_t) (clamped + 127);
        inv = __uint_as_float((uint32_t) (127 - clamped) << 23);
    }
    uint8_t* out = dst + b * 132;
    if (lane == 0) out[sub] = ue8m0;
    out[4 + sub * 32 + lane] = (uint8_t) __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
}

}  // namespace

__device__ __forceinline__ uint8_t cvt_f32x2_e2m1_ops(float lo, float hi) {
#if __CUDA_ARCH__ >= 1200
    uint32_t out = 0;
    asm volatile("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; cvt.u32.u8 %0, b; }"
                 : "=r"(out) : "f"(hi), "f"(lo));
    return (uint8_t) out;
#else
    auto q1 = [](float x) -> uint8_t {
        uint8_t s = x < 0.0f ? 8u : 0u;
        float a = fabsf(x);
        uint8_t c = a < 0.25f ? 0u : a < 0.75f ? 1u : a < 1.25f ? 2u : a < 1.75f ? 3u :
                    a < 2.5f  ? 4u : a < 3.5f  ? 5u : a < 5.0f  ? 6u : 7u;
        return s | c;
    };
    return (uint8_t) (q1(lo) | (q1(hi) << 4));
#endif
}

__device__ __forceinline__ float e2m1_deq(uint8_t nib) {
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

void mx8_to_q4_0(const uint8_t* w, void* q4_0, int64_t rows, int64_t K, bool mse_clip, void* stream) {
    if (rows <= 0 || K <= 0 || K % 128 != 0) throw std::invalid_argument("mistral5 mx8_to_q4_0: K must be a multiple of 128");
    const int64_t blocks = rows * (K / 32);
    if (mse_clip)
        mx8_to_q4_0_kernel<true><<<(unsigned) ((blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            w, static_cast<uint8_t*>(q4_0), blocks, (int) (K / 32));
    else
        mx8_to_q4_0_kernel<false><<<(unsigned) ((blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            w, static_cast<uint8_t*>(q4_0), blocks, (int) (K / 32));
    check("mx8_to_q4_0");
}

// 16 half-warps/block, one half-warp (16 lanes) per 16-value NVFP4 block (8 contiguous E2M1 bytes + 1 UE4M3 scale boosted 64x).
template <bool kMseClip, bool kSwizzleLt = false>
__global__ void mx8_to_nvfp4_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                    int64_t blocks, int kb16) {
    constexpr float kBoost = 64.0f;
    const int64_t b = (int64_t) blockIdx.x * 16 + (threadIdx.x >> 4);
    if (b >= blocks) return;
    const int t = threadIdx.x & 15;
    const int64_t row = b / kb16;
    const int bi = (int) (b % kb16);
    const uint8_t* blk = w + (row * (int64_t) (kb16 >> 3) + (bi >> 3)) * 132;
    const float v = decode_mx8_elem(blk, (bi & 7) * 16 + t);
    const float vb = v * kBoost;

    float amax = fabsf(vb);
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));

    uint8_t best_sb = 0u;
    float best_inv = 0.0f;
    if (amax > 0.0f) {
        const float s0 = amax * (1.0f / 6.0f);
        if constexpr (kMseClip) {
            constexpr float kShrinks[7] = {1.0f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f, 0.64f};
            float best_err = 1e38f;
#pragma unroll
            for (int si = 0; si < 7; ++si) {
                const uint8_t sb = (uint8_t) __nv_cvt_float_to_fp8(fminf(s0 * kShrinks[si], 448.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
                const float sr = __half2float(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3));
                const float inv = sr > 0.0f ? (1.0f / sr) : 0.0f;
                const uint8_t qn = cvt_f32x2_e2m1_ops(vb * inv, 0.0f) & 15u;
                const float d = vb - e2m1_deq(qn) * sr;
                float err = d * d;
#pragma unroll
                for (int m = 8; m >= 1; m >>= 1) err += __shfl_xor_sync(0xFFFFFFFFu, err, m);
                if (err < best_err) { best_err = err; best_sb = sb; best_inv = inv; }
            }
        } else {
            best_sb = (uint8_t) __nv_cvt_float_to_fp8(fminf(s0, 448.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
            const float sr = __half2float(__nv_cvt_fp8_to_halfraw(best_sb, __NV_E4M3));
            best_inv = sr > 0.0f ? (1.0f / sr) : 0.0f;
        }
    }
    const float vb_odd = __shfl_xor_sync(0xFFFFFFFFu, vb, 1);
    if ((t & 1) == 0) codes[b * 8 + (t >> 1)] = cvt_f32x2_e2m1_ops(vb * best_inv, vb_odd * best_inv);
    if (t == 0) {
        if constexpr (kSwizzleLt)
            scales[sf_idx_128x4_ops((int) row, bi, kb16)] = best_sb;
        else
            scales[b] = best_sb;
    }
}

__global__ void mx8_to_lt_mx8_kernel(const uint8_t* __restrict__ w, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                     int64_t blocks128, int kb128) {
    // 256 threads = 2 superblocks of 128 elements (1 thread per E4M3 byte).
    const int64_t b = (int64_t) blockIdx.x * 2 + (threadIdx.x >> 7);
    if (b >= blocks128) return;
    const int t = threadIdx.x & 127;
    const int64_t row = b / kb128;
    const int bi = (int) (b % kb128);
    const uint8_t* blk = w + b * 132;
    codes[b * 128 + t] = blk[4 + t];
    if (t < 4) {
        const uint8_t s = blk[t];
        scales[sf_idx_128x4_ops((int) row, bi * 4 + t, kb128 * 4)] = (s == 0xFFu) ? 0u : s;
    }
}

__global__ void quantize_f32_to_mxfp8_lt_kernel(const float* __restrict__ x, int rows, int K,
                                                uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int kb = K >> 5;
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= (int64_t) rows * kb) return;
    const int lane = threadIdx.x & 31;
    const int r = (int) (b / kb);
    const int j = (int) (b % kb);
    const float v = x[b * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        e = max(-127, min(127, e));
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    codes[b * 32 + lane] = (uint8_t) __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) scales[sf_idx_128x4_ops(r, j, kb)] = sb;
}

__global__ void relu2_bf16_to_mxfp8_lt_kernel(const uint16_t* __restrict__ x, int rows, int K, float cap, float inv_cap,
                                              uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    // 16 lanes per 32-element MXFP8 block (each lane processes 2 adjacent BF16 elements via uint32_t load / uint16_t store).
    const int kb = K >> 5;
    const int64_t b = (int64_t) blockIdx.x * 16 + (threadIdx.x >> 4);
    if (b >= (int64_t) rows * kb) return;
    const int t = threadIdx.x & 15;
    const int r = (int) (b / kb);
    const int j = (int) (b % kb);
    const uint32_t u = reinterpret_cast<const uint32_t*>(x)[b * 16 + t];
    const float x0 = __uint_as_float((u & 0xFFFFu) << 16);
    const float x1 = __uint_as_float(u & 0xFFFF0000u);
    auto r2 = [&](float v) -> float {
        if (v <= 0.0f) return 0.0f;
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(v * inv_cap));
        const float c = cap * t;
        return c * c;
    };
    const float y0 = r2(x0), y1 = r2(x1);
    float amax = fmaxf(y0, y1);
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        e = max(-127, min(127, e));
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    const uint16_t c0 = (uint16_t) (uint8_t) __nv_cvt_float_to_fp8(y0 * inv, __NV_SATFINITE, __NV_E4M3);
    const uint16_t c1 = (uint16_t) (uint8_t) __nv_cvt_float_to_fp8(y1 * inv, __NV_SATFINITE, __NV_E4M3);
    reinterpret_cast<uint16_t*>(codes)[b * 16 + t] = (uint16_t) (c0 | (c1 << 8));
    if (t == 0) scales[sf_idx_128x4_ops(r, j, kb)] = sb;
}

void mx8_to_nvfp4(const uint8_t* w, void* nv4, int64_t rows, int64_t K, bool mse_clip, void* stream, bool swizzle_128x4) {
    if (rows <= 0 || K <= 0 || K % 128 != 0) throw std::invalid_argument("mistral5 mx8_to_nvfp4: K must be a multiple of 128");
    const int kb16 = (int) (K / 16);
    const int64_t blocks = rows * kb16;
    const size_t sc_off = ((size_t) rows * (size_t) (K >> 1) + 15) & ~(size_t) 15;
    auto* codes = static_cast<uint8_t*>(nv4);
    uint8_t* scales = codes + sc_off;
    const unsigned grid = (unsigned) ((blocks + 15) / 16);
    if (swizzle_128x4) {
        if (mse_clip) mx8_to_nvfp4_kernel<true, true><<<grid, 256, 0, (cudaStream_t) stream>>>(w, codes, scales, blocks, kb16);
        else mx8_to_nvfp4_kernel<false, true><<<grid, 256, 0, (cudaStream_t) stream>>>(w, codes, scales, blocks, kb16);
    } else {
        if (mse_clip) mx8_to_nvfp4_kernel<true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(w, codes, scales, blocks, kb16);
        else mx8_to_nvfp4_kernel<false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(w, codes, scales, blocks, kb16);
    }
    check("mx8_to_nvfp4");
}

void mx8_to_lt_mx8(const uint8_t* w, void* out, int64_t rows, int64_t K, void* stream) {
    if (rows <= 0 || K <= 0 || rows % 128 != 0 || K % 128 != 0)
        throw std::invalid_argument("mistral5 mx8_to_lt_mx8: rows and K must be multiples of 128");
    const int kb128 = (int) (K / 128);
    const int64_t blocks128 = rows * kb128;
    const size_t sc_off = ((size_t) rows * (size_t) K + 15) & ~(size_t) 15;
    auto* codes = static_cast<uint8_t*>(out);
    uint8_t* scales = codes + sc_off;
    mx8_to_lt_mx8_kernel<<<(unsigned) ((blocks128 + 1) / 2), 256, 0, (cudaStream_t) stream>>>(w, codes, scales, blocks128, kb128);
    check("mx8_to_lt_mx8");
}

void quantize_f32_to_mxfp8_lt(const float* x, int rows, int K, uint8_t* codes, uint8_t* scales, void* stream) {
    if (rows <= 0 || K <= 0 || K % 128 != 0) return;
    const int64_t blocks = (int64_t) rows * (K >> 5);
    quantize_f32_to_mxfp8_lt_kernel<<<(unsigned) ((blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, rows, K, codes, scales);
    check("quantize_f32_to_mxfp8_lt");
}

void relu2_bf16_to_mxfp8_lt(const uint16_t* x, int rows, int K, float cap, uint8_t* codes, uint8_t* scales, void* stream) {
    if (rows <= 0 || K <= 0 || K % 128 != 0) return;
    const int64_t blocks = (int64_t) rows * (K >> 5);
    relu2_bf16_to_mxfp8_lt_kernel<<<(unsigned) ((blocks + 15) / 16), 256, 0, (cudaStream_t) stream>>>(
        x, rows, K, cap, 1.0f / cap, codes, scales);
    check("relu2_bf16_to_mxfp8_lt");
}

void mx8_to_q4_k(const uint8_t* w, void* q4_k, int64_t rows, int64_t K, bool mse_clip, void* stream) {
    if (rows <= 0 || K <= 0 || K % 256 != 0) throw std::invalid_argument("mistral5 mx8_to_q4_k: K must be a multiple of 256");
    const int64_t sblocks = rows * (K / 256);
    if (mse_clip)
        mx8_to_q4_k_kernel<true><<<(unsigned) sblocks, 256, 0, (cudaStream_t) stream>>>(
            w, static_cast<uint8_t*>(q4_k), sblocks, (int) (K / 256));
    else
        mx8_to_q4_k_kernel<false><<<(unsigned) sblocks, 256, 0, (cudaStream_t) stream>>>(
            w, static_cast<uint8_t*>(q4_k), sblocks, (int) (K / 256));
    check("mx8_to_q4_k");
}

void bf16_to_mx8(const uint16_t* w, uint8_t* mx8, int64_t rows, int64_t K, void* stream) {
    if (rows <= 0 || K <= 0 || K % 128 != 0) throw std::invalid_argument("mistral5 bf16_to_mx8: K must be a multiple of 128");
    const int64_t blocks128 = rows * (K / 128);
    bf16_to_mx8_kernel<<<(unsigned) ((blocks128 + 1) / 2), 256, 0, (cudaStream_t) stream>>>(w, mx8, blocks128, (int) (K / 128));
    check("bf16_to_mx8");
}

}  // namespace basalt::models::mistral5
