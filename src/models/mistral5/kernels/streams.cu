// src/models/mistral5/kernels/streams.cu - the wide residual's step: a sublayer's write into the streams and the next
// reads through their norms, one launch; and the squared ReLU with its q8_1 codes
// (basalt/models/mistral5/kernels.hpp). A cluster of blocks per row, each a slice of it; a thread holds the same values of
// every stream, so the write and the reads need no other thread until the norms' sums, which add in a fixed order (the
// blocks' through each other's shared memory): a row's bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/pdl.hpp"
#include "q8_1_put.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;
namespace cg = cooperative_groups;

constexpr int kSplit = 8;      // blocks a row: a cluster, their norms' sums through each other's shared memory
constexpr int kThreads = 128;
constexpr int kStepRowsFrom = 256;   // rows from which stream_step runs a block a row
constexpr int kPer = 4;        // values a thread at most: rows of up to kSplit * kThreads * kPer = 4,096

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ size_t sf_idx_128x4_st(int r, int kb, int k_blocks) {
    const int kt = (k_blocks + 3) >> 2;
    return (((size_t) (r >> 7) * kt + (kb >> 2)) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (kb & 3);
}

__device__ __forceinline__ void mxfp8_put_warp32(float v, uint8_t* codes_dst, uint8_t* scale_dst) {
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    *codes_dst = (uint8_t) __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    if ((threadIdx.x & 31) == 0) *scale_dst = sb;
}

__device__ __forceinline__ void nvfp4_put_warp16(float v, uint8_t* codes_blk16, uint8_t* scale_dst) {
    const int t = threadIdx.x & 15;
    float amax = fabsf(v);
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        sb = (uint8_t) __nv_cvt_float_to_fp8(fminf(amax * (8.0f / 6.0f), 448.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
        const float sr = __half2float(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3));
        inv = sr > 0.0f ? (8.0f / sr) : 0.0f;
    }
    const float v_odd = __shfl_xor_sync(0xffffffffu, v, 1);
    if ((t & 1) == 0) {
#if __CUDA_ARCH__ >= 1200
        uint32_t out = 0;
        asm volatile("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %1, %2; cvt.u32.u8 %0, b; }"
                     : "=r"(out) : "f"(v_odd * inv), "f"(v * inv));
        codes_blk16[t >> 1] = (uint8_t) out;
#else
        codes_blk16[t >> 1] = 0;
#endif
    }
    if (t == 0) *scale_dst = sb;
}

template <typename StreamT, typename UpdateT = float>
struct StepArgs {
    StreamT* streams;
    const UpdateT *update, *update2;
    const float *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
};

__device__ __forceinline__ float load_stream(const float* p) { return *p; }
__device__ __forceinline__ float load_stream(const uint16_t* p) { return __uint_as_float((uint32_t) (*p) << 16); }
__device__ __forceinline__ void store_stream(float* p, float v) { *p = v; }
__device__ __forceinline__ void store_stream(uint16_t* p, float v) { *p = __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

// Row blockIdx.y, its slice blockIdx.x of width / kSplit values (thread t its values t + kThreads k).
template <typename StreamT, typename UpdateT = float>
__global__ void __cluster_dims__(kSplit, 1, 1) __launch_bounds__(kThreads) step_kernel(const StepArgs<StreamT, UpdateT> a) {
    __shared__ float2 part[kThreads / 32];
    __shared__ float2 slice_sum;
    const int r = blockIdx.y, W = a.width, n = W / kSplit, base = blockIdx.x * n;
    // the sublayers' gates and norms are weights: in registers before the wait, during the previous kernel's tail
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
    float f[2][kStreams], nrm[2][kPer];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
#pragma unroll
        for (int k = 0; k < kPer; ++k)
            nrm[j][k] = j < a.reads && threadIdx.x + k * kThreads < n ? a.read[j].norm[base + threadIdx.x + k * kThreads] : 0.f;
    }
    bk::pdl_wait();
    StreamT* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][kPer];
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = base + threadIdx.x + k * kThreads;
        if (threadIdx.x + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = load_stream(a.update + (size_t) r * W + i);
            if (a.update2) u += load_stream(a.update2 + (size_t) r * W + i);
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = load_stream(x + (size_t) s * W + i);
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                store_stream(x + (size_t) s * W + i, xs);
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;   // every block of the cluster returns here: no cluster barrier below is waited for
    float o[2][kPer], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const bool in = threadIdx.x + k * kThreads < n;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
    // the row's sums: each block's in warp order, then the cluster's in block order
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (threadIdx.x == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[w].x, t.y += part[w].y;
        slice_sum = t;
    }
    cg::cluster_group cl = cg::this_cluster();
    cl.sync();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) {
        const float2 t = *cl.map_shared_rank(&slice_sum, b);
        tot.x += t.x, tot.y += t.y;
    }
    cl.sync();   // no block leaves while another reads its sum
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            if (threadIdx.x + k * kThreads >= n) break;
            const int i = base + threadIdx.x + k * kThreads;
            const float y = o[j][k] * inv[j] * nrm[j][k];
            if (rd.out) rd.out[(size_t) r * W + i] = y;
            if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
            if (rd.out_bf16) {
                const __nv_bfloat16 h = __float2bfloat16_rn(y);
                rd.out_bf16[(size_t) r * W + i] = __bfloat16_as_ushort(h);
                if (rd.out_bf16_lo)
                    rd.out_bf16_lo[(size_t) r * W + i] = __bfloat16_as_ushort(__float2bfloat16_rn(y - __bfloat162float(h)));
            }
            if (rd.out_mx_codes) {
                if (rd.out_nv4) {
                    uint8_t* sc = rd.out_lt ? (rd.out_mx_scales + sf_idx_128x4_st(r, i >> 4, W >> 4))
                                            : (rd.out_mx_scales + (size_t) r * (W >> 4) + (i >> 4));
                    nvfp4_put_warp16(y, rd.out_mx_codes + (size_t) r * (W >> 1) + ((i >> 4) << 3), sc);
                } else {
                    uint8_t* sc = rd.out_lt ? (rd.out_mx_scales + sf_idx_128x4_st(r, i >> 5, W >> 5))
                                            : (rd.out_mx_scales + (size_t) r * (W >> 5) + (i >> 5));
                    mxfp8_put_warp32(y, rd.out_mx_codes + (size_t) r * W + i, sc);
                }
            }
        }
    }
}

// step_kernel for many rows: a row a block of kSplit * kThreads threads (no cluster), slice b of it threads b * kThreads ..
// and the sums in the same order (a slice's warps in order, then the slices in order), so the same bits.
template <typename StreamT, typename UpdateT = float>
__global__ void __launch_bounds__(kSplit * kThreads) step_rows_kernel(const StepArgs<StreamT, UpdateT> a) {
    __shared__ float2 part[kSplit][kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, n = W / kSplit, sl = threadIdx.x / kThreads, tt = threadIdx.x % kThreads;
    const int base = sl * n;
    StreamT* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][kPer];
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = base + tt + k * kThreads;
        if (tt + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = load_stream(a.update + (size_t) r * W + i);
            if (a.update2) u += load_stream(a.update2 + (size_t) r * W + i);
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = load_stream(x + (size_t) s * W + i);
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                store_stream(x + (size_t) s * W + i, xs);
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
    float o[2][kPer], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const bool in = tt + k * kThreads < n;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((tt & 31) == 0) part[sl][tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[sl][w].x, t.y += part[sl][w].y;
        slice_sum[sl] = t;
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            if (tt + k * kThreads >= n) break;
            const int i = base + tt + k * kThreads;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            if (rd.out) rd.out[(size_t) r * W + i] = y;
            if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
            if (rd.out_bf16) {
                const __nv_bfloat16 h = __float2bfloat16_rn(y);
                rd.out_bf16[(size_t) r * W + i] = __bfloat16_as_ushort(h);
                if (rd.out_bf16_lo)
                    rd.out_bf16_lo[(size_t) r * W + i] = __bfloat16_as_ushort(__float2bfloat16_rn(y - __bfloat162float(h)));
            }
            if (rd.out_mx_codes) {
                if (rd.out_nv4) {
                    uint8_t* sc = rd.out_lt ? (rd.out_mx_scales + sf_idx_128x4_st(r, i >> 4, W >> 4))
                                            : (rd.out_mx_scales + (size_t) r * (W >> 4) + (i >> 4));
                    nvfp4_put_warp16(y, rd.out_mx_codes + (size_t) r * (W >> 1) + ((i >> 4) << 3), sc);
                } else {
                    uint8_t* sc = rd.out_lt ? (rd.out_mx_scales + sf_idx_128x4_st(r, i >> 5, W >> 5))
                                            : (rd.out_mx_scales + (size_t) r * (W >> 5) + (i >> 5));
                    mxfp8_put_warp32(y, rd.out_mx_codes + (size_t) r * W + i, sc);
                }
            }
        }
    }
}

// y = relu(cap tanh(x / cap))^2 and its q8_1 codes: a warp a block of 32 values
__global__ void relu2_q8_1_kernel(const float* __restrict__ x, float* __restrict__ y, Q81* __restrict__ yq, int64_t n,
                                  float cap) {
    bk::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    const float v = fmaxf(cap * tanhf(x[i] / cap), 0.0f), r = v * v;
    y[i] = r;
    q8_1_put(r, yq, i);
}

}  // namespace

void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    if (n % 32 != 0) throw std::runtime_error("mistral5 relu2_q8_1: a multiple of 32 values");
    bk::launch_pdl(relu2_q8_1_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, x, y,
                   static_cast<Q81*>(yq), n, cap);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 relu2_q8_1: ") + cudaGetErrorString(e));
}

void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (kSplit * 32) != 0 || width > kSplit * kThreads * kPer || n_reads < 0 || n_reads > 2 ||
        (write && !update))
        throw std::runtime_error("mistral5 stream_step: width, reads or update");
    StepArgs<float> a{streams, update, update2, write, retain, max_forget, eps, width, n_reads, {}};
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
    if (rows >= kStepRowsFrom)   // a prompt chunk's rows: a block a row, the same sums in the same order
        bk::launch_pdl(step_rows_kernel<float>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    else
        bk::launch_pdl(step_kernel<float>, dim3(kSplit, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, a);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 stream_step: ") + cudaGetErrorString(e));
}

// Vectorized 512-thread (100% SM occupancy, 3 CTAs/SM) BF16-stream + BF16-update step kernel for prefill rows
struct StepVec2Ext {
    const uint16_t* update_prev = nullptr;
    const float* write_prev = nullptr;
    const float* retain_prev = nullptr;
    void* h_base_out = nullptr;
    const float* h_base_read = nullptr;
    const float* h_base_retain = nullptr;
    bool h_base_bf16 = false;
    bool skip_store = false;
    const float* ln_w = nullptr;
    const float* ln_b = nullptr;
    float ln_eps = 0.f;
    uint8_t* ln_mx_codes = nullptr;
    uint8_t* ln_mx_scales = nullptr;
};

__device__ __forceinline__ void emit_read_pair(const StreamRead& rd, int r, int p, int i, int W2, int lane, float y0,
                                               float y1) {
    auto pack2 = [](float a0, float a1) -> uint32_t {
        const uint32_t lo = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(a0));
        const uint32_t hi = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(a1));
        return lo | (hi << 16);
    };
    if (rd.out) {
        reinterpret_cast<float2*>(rd.out)[(size_t) r * W2 + p] = make_float2(y0, y1);
    }
    if (rd.out_bf16) {
        if (rd.out_bf16_lo) {
            const __nv_bfloat16 h0 = __float2bfloat16_rn(y0);
            const __nv_bfloat16 h1 = __float2bfloat16_rn(y1);
            reinterpret_cast<uint32_t*>(rd.out_bf16)[(size_t) r * W2 + p] =
                (uint32_t) __bfloat16_as_ushort(h0) | ((uint32_t) __bfloat16_as_ushort(h1) << 16);
            reinterpret_cast<uint32_t*>(rd.out_bf16_lo)[(size_t) r * W2 + p] =
                pack2(y0 - __bfloat162float(h0), y1 - __bfloat162float(h1));
        } else {
            reinterpret_cast<uint32_t*>(rd.out_bf16)[(size_t) r * W2 + p] = pack2(y0, y1);
        }
    }
    if (rd.out_mx_codes) {
        if (rd.out_nv4) {
            float amax = fmaxf(fabsf(y0), fabsf(y1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            uint8_t sb = 0u;
            float scale_inv = 0.f;
            if (amax > 0.f) {
                sb = (uint8_t) __nv_cvt_float_to_fp8(fminf(amax * (8.0f / 6.0f), 448.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
                const float sr = __half2float(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3));
                scale_inv = sr > 0.f ? (8.0f / sr) : 0.f;
            }
            uint8_t packed = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            {
                uint32_t out_u32 = 0u;
                asm("{\n"
                    "  .reg .b8 b;\n"
                    "  cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
                    "  cvt.u32.u8 %0, b;\n"
                    "}\n"
                    : "=r"(out_u32) : "f"(y0 * scale_inv), "f"(y1 * scale_inv));
                packed = (uint8_t) out_u32;
            }
#endif
            rd.out_mx_codes[(size_t) r * W2 + p] = packed;
            if ((lane & 7) == 0) {
                const size_t idx = rd.out_lt ? sf_idx_128x4_st(r, i >> 4, (W2 << 1) >> 4)
                                             : ((size_t) r * ((W2 << 1) >> 4) + (i >> 4));
                rd.out_mx_scales[idx] = sb;
            }
        } else {
            float amax = fmaxf(fabsf(y0), fabsf(y1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            uint8_t sb = 0u;
            float scale_inv = 0.f;
            if (amax > 0.f) {
                const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                int exp = (int) ((bits >> 23) & 0xffu);
                if (bits & 0x7fffffu) ++exp;
                if (exp < 0) exp = 0;
                if (exp > 254) exp = 254;
                sb = (uint8_t) exp;
                scale_inv = __uint_as_float((uint32_t) (254 - exp) << 23);
            }
            const uint16_t c0 = (uint16_t) ((uint8_t) __nv_cvt_float_to_fp8(y0 * scale_inv, __NV_SATFINITE, __NV_E4M3));
            const uint16_t c1 = (uint16_t) ((uint8_t) __nv_cvt_float_to_fp8(y1 * scale_inv, __NV_SATFINITE, __NV_E4M3));
            reinterpret_cast<uint16_t*>(rd.out_mx_codes)[(size_t) r * W2 + p] = (uint16_t) (c0 | (c1 << 8));
            if ((lane & 15) == 0) {
                const size_t idx = rd.out_lt ? sf_idx_128x4_st(r, i >> 5, (W2 << 1) >> 5)
                                             : ((size_t) r * ((W2 << 1) >> 5) + (i >> 5));
                rd.out_mx_scales[idx] = sb;
            }
        }
    }
}

// (W = 3072, 1536 bfloat162 pairs = 3 pairs/thread -> 128B full-cacheline coalesced loads/stores).
__global__ void __launch_bounds__(512, 2) step_rows_bf16_vec2_kernel(const StepArgs<uint16_t, uint16_t> a,
                                                                     const StepVec2Ext ext) {
    __shared__ float part[2][16];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, W2 = W >> 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t* upd2 = reinterpret_cast<const uint32_t*>(a.update) + (size_t) r * W2;
    const uint32_t* upd2b = a.update2 ? (reinterpret_cast<const uint32_t*>(a.update2) + (size_t) r * W2) : nullptr;
    const uint32_t* upd2p = ext.update_prev ? (reinterpret_cast<const uint32_t*>(ext.update_prev) + (size_t) r * W2) : nullptr;
    uint32_t* x2 = reinterpret_cast<uint32_t*>(a.streams) + (size_t) r * kStreams * W2;

    float wr_p[kStreams], ret_p[kStreams];
    if (ext.write_prev) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr_p[s] = 2.0f * sigmoidf(ext.write_prev[s]);
            ret_p[s] = 1.0f - a.max_forget * sigmoidf(-ext.retain_prev[s]);
        }
    }
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
    auto unpack2 = [](uint32_t u) -> float2 {
        return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
    };
    auto pack2 = [](float a0, float a1) -> uint32_t {
        const uint32_t lo = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(a0));
        const uint32_t hi = (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(a1));
        return lo | (hi << 16);
    };

    float hw[kStreams];
    if (ext.h_base_out) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s)
            hw[s] = sigmoidf(ext.h_base_read[s]) * (1.0f - a.max_forget * sigmoidf(-ext.h_base_retain[s]));
    }
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;

    const bool do_write = (ext.write_prev != nullptr || a.write != nullptr) && !ext.skip_store;
    float2 o[2][3];
    float ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int p = k * 512 + tid;
        float2 up = make_float2(0.f, 0.f);
        if (ext.write_prev) up = unpack2(upd2p[p]);
        float2 u = make_float2(0.f, 0.f);
        if (a.write) {
            u = unpack2(upd2[p]);
            if (upd2b) {
                const float2 ub = unpack2(upd2b[p]);
                u.x += ub.x;
                u.y += ub.y;
            }
        }
        float hx = 0.f, hy = 0.f;
        float tx0 = 0.f, ty0 = 0.f, tx1 = 0.f, ty1 = 0.f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float2 xs = unpack2(x2[(size_t) s * W2 + p]);
            if (ext.write_prev) {
                xs.x = xs.x * ret_p[s] + up.x * wr_p[s];
                xs.y = xs.y * ret_p[s] + up.y * wr_p[s];
            }
            if (a.write) {
                xs.x = xs.x * ret[s] + u.x * wr[s];
                xs.y = xs.y * ret[s] + u.y * wr[s];
            }
            if (do_write) x2[(size_t) s * W2 + p] = pack2(xs.x, xs.y);
            if (ext.h_base_out) {
                hx += hw[s] * xs.x;
                hy += hw[s] * xs.y;
            }
            if (a.reads > 0) {
                tx0 += f[0][s] * xs.x;
                ty0 += f[0][s] * xs.y;
                if (a.reads > 1) {
                    tx1 += f[1][s] * xs.x;
                    ty1 += f[1][s] * xs.y;
                }
            }
        }
        if (ext.h_base_out) {
            if (ext.h_base_bf16)
                __stcs(reinterpret_cast<uint32_t*>(ext.h_base_out) + (size_t) r * W2 + p, pack2(hx, hy));
            else
                __stcs(reinterpret_cast<float2*>(ext.h_base_out) + (size_t) r * W2 + p, make_float2(hx, hy));
        }
        o[0][k] = make_float2(tx0, ty0);
        o[1][k] = make_float2(tx1, ty1);
        ss[0] += tx0 * tx0 + ty0 * ty0;
        ss[1] += tx1 * tx1 + ty1 * ty1;
    }
    if (a.reads == 0) {
        bk::pdl_launch_dependents();
        return;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], off);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], off);
    }
    if (lane == 0) {
        part[0][warp] = ss[0];
        part[1][warp] = ss[1];
    }
    __syncthreads();
    float inv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) sum += part[j][w];
        inv[j] = rsqrtf(sum / (float) W + a.eps);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
        const float2* nrm2 = reinterpret_cast<const float2*>(rd.norm);
        const bool do_ln = (j == a.reads - 1) && (ext.ln_mx_codes != nullptr);
        float2 y_ln[3];
        float sum_y = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int p = k * 512 + tid;
            const int i = p << 1;
            const float2 nw = nrm2[p];
            const float y0 = o[j][k].x * inv[j] * nw.x;
            const float y1 = o[j][k].y * inv[j] * nw.y;
            emit_read_pair(rd, r, p, i, W2, lane, y0, y1);
            if (do_ln) {
                y_ln[k] = make_float2(y0, y1);
                sum_y += y0 + y1;
            }
        }
        if (do_ln) {
            __syncthreads();
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_y += __shfl_xor_sync(0xffffffffu, sum_y, off);
            if (lane == 0) part[0][warp] = sum_y;
            __syncthreads();
            float mean = 0.f;
#pragma unroll
            for (int w = 0; w < 16; ++w) mean += part[0][w];
            mean /= (float) W;
            float vsq = 0.f;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const float d0 = y_ln[k].x - mean;
                const float d1 = y_ln[k].y - mean;
                vsq += d0 * d0 + d1 * d1;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) vsq += __shfl_xor_sync(0xffffffffu, vsq, off);
            if (lane == 0) part[1][warp] = vsq;
            __syncthreads();
            float vsum = 0.f;
#pragma unroll
            for (int w = 0; w < 16; ++w) vsum += part[1][w];
            const float inv_std = rsqrtf(vsum / (float) W + ext.ln_eps);
            const float2* lnw2 = reinterpret_cast<const float2*>(ext.ln_w);
            const float2* lnb2 = reinterpret_cast<const float2*>(ext.ln_b);
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int p = k * 512 + tid;
                const int i = p << 1;
                const float2 lw = lnw2[p];
                const float2 lb = lnb2[p];
                const float z0 = (y_ln[k].x - mean) * inv_std * lw.x + lb.x;
                const float z1 = (y_ln[k].y - mean) * inv_std * lw.y + lb.y;
                float amax = fmaxf(fabsf(z0), fabsf(z1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                uint8_t sb = 0u;
                float scale_inv = 0.f;
                if (amax > 0.f) {
                    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                    int exp = (int) ((bits >> 23) & 0xffu);
                    if (bits & 0x7fffffu) ++exp;
                    if (exp < 0) exp = 0;
                    if (exp > 254) exp = 254;
                    sb = (uint8_t) exp;
                    scale_inv = __uint_as_float((uint32_t) (254 - exp) << 23);
                }
                const uint16_t c0 = (uint16_t) ((uint8_t) __nv_cvt_float_to_fp8(z0 * scale_inv, __NV_SATFINITE, __NV_E4M3));
                const uint16_t c1 = (uint16_t) ((uint8_t) __nv_cvt_float_to_fp8(z1 * scale_inv, __NV_SATFINITE, __NV_E4M3));
                __stcs(reinterpret_cast<uint16_t*>(ext.ln_mx_codes) + (size_t) r * W2 + p, (uint16_t) (c0 | (c1 << 8)));
                if ((lane & 15) == 0)
                    ext.ln_mx_scales[sf_idx_128x4_st(r, i >> 5, W >> 5)] = sb;
            }
        }
    }
    bk::pdl_launch_dependents();
}

__global__ void __launch_bounds__(512, 2) step_rows_deferred_bf16_vec2_kernel(const void* __restrict__ h_base,
                                                                              bool h_base_bf16,
                                                                              const uint16_t* __restrict__ update,
                                                                              const float* __restrict__ write,
                                                                              const StreamRead rd, float eps,
                                                                              int width) {
    __shared__ float part[16];
    bk::pdl_wait();
    const int r = blockIdx.x, W = width, W2 = W >> 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t* upd2 = reinterpret_cast<const uint32_t*>(update) + (size_t) r * W2;
    auto unpack2 = [](uint32_t u) -> float2 {
        return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
    };
    float cu = 0.f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) cu += sigmoidf(rd.logit[s]) * (2.0f * sigmoidf(write[s]));

    float2 o[3];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int p = k * 512 + tid;
        const float2 h = h_base_bf16
                             ? unpack2(__ldcs(reinterpret_cast<const uint32_t*>(h_base) + (size_t) r * W2 + p))
                             : __ldcs(reinterpret_cast<const float2*>(h_base) + (size_t) r * W2 + p);
        const float2 u = unpack2(upd2[p]);
        const float ox = h.x + cu * u.x;
        const float oy = h.y + cu * u.y;
        o[k] = make_float2(ox, oy);
        ss += ox * ox + oy * oy;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) sum += part[w];
    const float inv = rsqrtf(sum / (float) W + eps);
    const float2* nrm2 = reinterpret_cast<const float2*>(rd.norm);
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int p = k * 512 + tid;
        const int i = p << 1;
        const float2 nw = nrm2[p];
        emit_read_pair(rd, r, p, i, W2, lane, o[k].x * inv * nw.x, o[k].y * inv * nw.y);
    }
    bk::pdl_launch_dependents();
}

void stream_step_bf16(uint16_t* streams, const void* update, const void* update2, const float* write, const float* retain,
                      float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream,
                      bool update_bf16, const StreamStepExt* ext) {
    if (rows <= 0) return;
    if (width % (kSplit * 32) != 0 || width > kSplit * kThreads * kPer || n_reads < 0 || n_reads > 2 ||
        (write && !update))
        throw std::runtime_error("mistral5 stream_step_bf16: width, reads or update");
    if (update_bf16) {
        StepArgs<uint16_t, uint16_t> a{streams, static_cast<const uint16_t*>(update), static_cast<const uint16_t*>(update2),
                                       write, retain, max_forget, eps, width, n_reads, {}};
        bool vec2_ok = (rows >= kStepRowsFrom && width == 3072);
        for (int j = 0; j < n_reads; ++j) {
            a.read[j] = reads[j];
            if (reads[j].out_q) vec2_ok = false;
        }
        StepVec2Ext vx{};
        if (ext) {
            vx.update_prev = static_cast<const uint16_t*>(ext->update_prev);
            vx.write_prev = ext->write_prev;
            vx.retain_prev = ext->retain_prev;
            vx.h_base_out = ext->h_base_out;
            vx.h_base_read = ext->h_base_read;
            vx.h_base_retain = ext->h_base_retain;
            vx.h_base_bf16 = ext->h_base_bf16;
            vx.skip_store = ext->skip_store;
            vx.ln_w = ext->ln_w;
            vx.ln_b = ext->ln_b;
            vx.ln_eps = ext->ln_eps;
            vx.ln_mx_codes = ext->ln_mx_codes;
            vx.ln_mx_scales = ext->ln_mx_scales;
        }
        if (vec2_ok)
            bk::launch_pdl(step_rows_bf16_vec2_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream, a, vx);
        else if (rows >= kStepRowsFrom)
            bk::launch_pdl(step_rows_kernel<uint16_t, uint16_t>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
        else
            bk::launch_pdl(step_kernel<uint16_t, uint16_t>, dim3(kSplit, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, a);
    } else {
        StepArgs<uint16_t, float> a{streams, static_cast<const float*>(update), static_cast<const float*>(update2),
                                    write, retain, max_forget, eps, width, n_reads, {}};
        for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
        if (rows >= kStepRowsFrom)
            bk::launch_pdl(step_rows_kernel<uint16_t, float>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
        else
            bk::launch_pdl(step_kernel<uint16_t, float>, dim3(kSplit, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, a);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 stream_step_bf16: ") + cudaGetErrorString(e));
}

void stream_step_deferred_bf16(const void* h_base, bool h_base_bf16, const uint16_t* update, const float* write,
                               const StreamRead& read, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width != 3072) throw std::runtime_error("mistral5 stream_step_deferred_bf16: width != 3072");
    bk::launch_pdl(step_rows_deferred_bf16_vec2_kernel, dim3((unsigned) rows), dim3(512), 0, (cudaStream_t) stream,
                   h_base, h_base_bf16, update, write, read, eps, width);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 stream_step_deferred_bf16: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
