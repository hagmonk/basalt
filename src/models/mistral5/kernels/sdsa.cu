// src/models/mistral5/kernels/sdsa.cu - the sparse MQA (basalt/models/mistral5/kernels.hpp): cache rows, the FP8
// indexer's scores and top-k, and the attention over the chosen keys. A row's work is split by its own key count only, so
// its bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "sdsa_attend.cuh"
#include "sdsa_topk.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float pow2_scale(float amax) {
    const float s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    const uint32_t b = __float_as_uint(s);
    return __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint8_t to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float from_e4m3(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float) v;
}

__device__ float fp8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = to_e4m3(x[i] * inv);
    return s;
}

__device__ float int8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = warp_max(a) / 127.0f;
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = (uint8_t) (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(x[i] * inv)));
    return s;
}

// A warp per (row, group of 128): groups 0, 1 the key's, 2, 3 the value's.
__device__ void kv_store_stage(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                               const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    const int r = blockIdx.x, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* src = (g < 2 ? k : v) + (size_t) r * ld + (g & 1) * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
    const KvFmt f = (KvFmt) fmt;
    uint8_t* row = cache + (size_t) pos[r] * cs;
    if (f == KvFmt::Bf16) {
        uint16_t* b = reinterpret_cast<uint16_t*>(row) + g * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = __float_as_uint(x[i]);
            b[lane + 32 * i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        return;
    }
    const float s = f == KvFmt::Fp8 ? fp8_group(x, row + g * 128, lane) : int8_group(x, row + g * 128, lane);
    if (lane == 0) reinterpret_cast<float*>(row + 2 * kSdsaHeadDim)[g] = s;
}

__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                const int32_t* __restrict__ pos, uint8_t* __restrict__ cache, int64_t cs, int fmt) {
    bk::pdl_wait();
    kv_store_stage(k, v, ld, pos, cache, cs, fmt);
}

// Block per row: warp 0 the key's layernorm and codes, warps 1.. a head's q codes and weight each.
__device__ void idx_prepare_stage(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                  const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                  const int32_t* __restrict__ pos, int heads, float head_scale,
                                  uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    const int r = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (w == 0) {
        const float* x = kw + (size_t) r * ld_kw;
        float v[4], s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = x[lane + 32 * i];
            s += v[i];
        }
        const float mean = warp_sum(s) / (float) kIdxDim;
        float var = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) var += (v[i] - mean) * (v[i] - mean);
        const float inv = 1.0f / sqrtf(warp_sum(var) / (float) kIdxDim + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = (v[i] - mean) * inv * kn[lane + 32 * i] + kb[lane + 32 * i];
        uint8_t* row = idx + (size_t) pos[r] * cs;
        const float sc = fp8_group(v, row, lane);
        if (lane == 0) *reinterpret_cast<float*>(row + kIdxDim) = sc;
        return;
    }
    const int h = w - 1;
    if (h >= heads) return;
    const float* x = q + ((size_t) r * heads + h) * kIdxDim;
    float v[4], a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = x[lane + 32 * i];
        a = fmaxf(a, fabsf(v[i]));
    }
    const float s = pow2_scale(warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
    float* o = qf + ((size_t) r * heads + h) * kIdxDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[lane + 32 * i] = from_e4m3(to_e4m3(v[i] * inv));
    if (lane == 0) qw[(size_t) r * heads + h] = kw[(size_t) r * ld_kw + kIdxDim + h] * s * head_scale;
}

__global__ void idx_prepare_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                   const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                   const int32_t* __restrict__ pos, int heads, float head_scale,
                                   uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ qf, float* __restrict__ qw) {
    bk::pdl_wait();
    idx_prepare_stage(q, kw, ld_kw, kn, kb, eps, pos, heads, head_scale, idx, cs, qf, qw);
}

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    constexpr unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0x7Fu), "h"(z), "h"(z), "r"(0x7Fu), "h"(z),
                   "h"(z));
}

// ---- indexer scores ---------------------------------------------------------------------------------------------------
constexpr int kIdxHeads = 4;
constexpr int kScoreKeys = 128, kScoreWarps = 8, kScoreRows = kScoreWarps * 16 / kIdxHeads;
constexpr int kScoreLd = kIdxDim + 16;

// A tile's keys are read as 4-byte words (a key's codes, then its scale). Every word of a tile is loaded into registers
// before any is stored to shared memory, so all of a thread's loads are in flight together.
constexpr int kKeyWords = kIdxDim / 4 + 1;
template <int kKeys, int kThreads>
constexpr int kKeyTileLoads = (kKeys * kKeyWords + kThreads - 1) / kThreads;

template <int kKeys, int kThreads>
__device__ __forceinline__ void key_tile_load(uint32_t (&kw)[kKeyTileLoads<kKeys, kThreads>],
                                              const uint8_t* __restrict__ idx, int64_t cs, int64_t key0, int64_t n) {
#pragma unroll
    for (int it = 0; it < kKeyTileLoads<kKeys, kThreads>; ++it) {
        // The address is clamped into the cache and the word selected afterwards, so no load sits behind a branch.
        const int i = min(threadIdx.x + it * kThreads, kKeys * kKeyWords - 1), kk = i / kKeyWords, c = i % kKeyWords;
        const int64_t key = key0 + kk;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(idx + (size_t) min(key, n - 1) * cs + 4 * c);
        kw[it] = key < n ? w : 0u;
    }
}

template <int kKeys, int kThreads>
__device__ __forceinline__ void key_tile_store(const uint32_t (&kw)[kKeyTileLoads<kKeys, kThreads>],
                                               uint8_t (*sb)[kScoreLd], float* sks) {
#pragma unroll
    for (int it = 0; it < kKeyTileLoads<kKeys, kThreads>; ++it) {
        const int i = threadIdx.x + it * kThreads, kk = i / kKeyWords, c = i % kKeyWords;
        if (i < kKeys * kKeyWords) {
            if (c < kIdxDim / 4) *reinterpret_cast<uint32_t*>(&sb[kk][4 * c]) = kw[it];
            else sks[kk] = __uint_as_float(kw[it]);
        }
    }
}

__device__ void idx_scores_wide_stage(const float* __restrict__ qf, const float* __restrict__ qw,
                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                      const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld) {
    const int r0 = blockIdx.y * kScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t key0 = (int64_t) blockIdx.x * kScoreKeys;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint8_t sa[kScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kScoreKeys][kScoreLd];
    __shared__ float sks[kScoreKeys];
    __syncthreads();
    if (key0 >= s_n) return;
    uint32_t kw[kKeyTileLoads<kScoreKeys, kScoreWarps * 32>];
    key_tile_load<kScoreKeys, kScoreWarps * 32>(kw, idx, cs, key0, s_n);
    for (int i = threadIdx.x; i < kScoreRows * kIdxHeads * kIdxDim / 4; i += kScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }
    key_tile_store<kScoreKeys, kScoreWarps * 32>(kw, sb, sks);
    __syncthreads();
    const int g = lane >> 2, t = lane & 3;
    float acc[kScoreKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[warp * 16 + g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kScoreKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }
    const int h = g & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + warp * (16 / kIdxHeads) + (g >> 2) + 2 * half;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        const float w = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        const int64_t n = live ? (int64_t) pos[r] + 1 : 0;
#pragma unroll
        for (int j = 0; j < kScoreKeys / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int kk = j * 8 + 2 * t + e;
                if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + key0 + kk] = v * sks[kk];
            }
    }
}

__global__ void __launch_bounds__(kScoreWarps * 32) idx_scores_kernel(const float* __restrict__ qf,
                                                                      const float* __restrict__ qw,
                                                                      const int32_t* __restrict__ pos, int rows, int top_k,
                                                                      const uint8_t* __restrict__ idx, int64_t cs,
                                                                      float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    idx_scores_wide_stage(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}

// Narrow (decode) stage: 4 rows x 64 keys per block, 4 warps (16 keys/warp), 4 blocks/SM occupancy.
constexpr int kDecScoreWarps = 4, kDecScoreRows = 4, kDecScoreKeys = 64, kDecWarpKeys = kDecScoreKeys / kDecScoreWarps;
__device__ void idx_scores_decode_stage(const float* __restrict__ qf, const float* __restrict__ qw,
                                        const int32_t* __restrict__ pos, int rows, int top_k,
                                        const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores,
                                        int64_t ld) {
    const int r0 = blockIdx.y * kDecScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t key0 = (int64_t) blockIdx.x * kDecScoreKeys;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kDecScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint8_t sa[kDecScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kDecScoreKeys][kScoreLd];
    __shared__ float sks[kDecScoreKeys];
    __syncthreads();
    if (key0 >= s_n) return;
    uint32_t kw[kKeyTileLoads<kDecScoreKeys, kDecScoreWarps * 32>];
    key_tile_load<kDecScoreKeys, kDecScoreWarps * 32>(kw, idx, cs, key0, s_n);
    for (int i = threadIdx.x; i < kDecScoreRows * kIdxHeads * (kIdxDim / 4); i += kDecScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }
    key_tile_store<kDecScoreKeys, kDecScoreWarps * 32>(kw, sb, sks);
    __syncthreads();
    const int g = lane >> 2, t = lane & 3;
    const int wbase = warp * kDecWarpKeys;
    float acc[kDecWarpKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kDecWarpKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }
    const int h = g & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + (g >> 2) + 2 * half;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        const float w = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
        const int64_t n = live ? (int64_t) pos[r] + 1 : 0;
#pragma unroll
        for (int j = 0; j < kDecWarpKeys / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int kk = wbase + j * 8 + 2 * t + e;
                if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + key0 + kk] = v * sks[kk];
            }
    }
}

__global__ void __launch_bounds__(kDecScoreWarps * 32, 4) idx_scores_decode_kernel(
    const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos, int rows, int top_k,
    const uint8_t* __restrict__ idx, int64_t cs, float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    idx_scores_decode_stage(qf, qw, pos, rows, top_k, idx, cs, scores, ld);
}

// Key-range sharded decode indexer scores over [key_start, key_end) (64-key aligned).
__global__ void __launch_bounds__(kDecScoreWarps * 32, 4) idx_scores_range_kernel(
    const float* __restrict__ qf, const float* __restrict__ qw, const int32_t* __restrict__ pos, int rows, int top_k,
    const uint8_t* __restrict__ idx, int64_t cs, int64_t key_start, int64_t key_end, float* __restrict__ scores,
    int64_t ld) {
    bk::pdl_wait();
    const int r0 = blockIdx.y * kDecScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t key0 = key_start + (int64_t) blockIdx.x * kDecScoreKeys;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kDecScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n < key_end ? n : key_end;
    }
    __shared__ __align__(16) uint8_t sa[kDecScoreRows * kIdxHeads][kScoreLd];
    __shared__ __align__(16) uint8_t sb[kDecScoreKeys][kScoreLd];
    __shared__ float sks[kDecScoreKeys];
    __syncthreads();
    if (key0 >= s_n) return;
    uint32_t kw[kKeyTileLoads<kDecScoreKeys, kDecScoreWarps * 32>];
    key_tile_load<kDecScoreKeys, kDecScoreWarps * 32>(kw, idx, cs, key0, s_n);
    for (int i = threadIdx.x; i < kDecScoreRows * kIdxHeads * (kIdxDim / 4); i += kDecScoreWarps * 32) {
        const int ar = i / (kIdxDim / 4), c = i % (kIdxDim / 4);
        uint32_t w = 0;
        if (r0 + ar / kIdxHeads < rows) {
            const float4 v = *reinterpret_cast<const float4*>(qf + ((size_t) r0 * kIdxHeads + ar) * kIdxDim + 4 * c);
            w = (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
                (uint32_t) to_e4m3(v.w) << 24;
        }
        *reinterpret_cast<uint32_t*>(&sa[ar][4 * c]) = w;
    }
    key_tile_store<kDecScoreKeys, kDecScoreWarps * 32>(kw, sb, sks);
    __syncthreads();
    const int g = lane >> 2, t = lane & 3;
    const int wbase = warp * kDecWarpKeys;
    float acc[kDecWarpKeys / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < kIdxDim / 32; ++ks) {
        uint32_t a[4];
        a[0] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 4 * t]);
        a[1] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 4 * t]);
        a[2] = *reinterpret_cast<const uint32_t*>(&sa[g][ks * 32 + 16 + 4 * t]);
        a[3] = *reinterpret_cast<const uint32_t*>(&sa[g + 8][ks * 32 + 16 + 4 * t]);
#pragma unroll
        for (int j = 0; j < kDecWarpKeys / 8; ++j) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 4 * t]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sb[wbase + j * 8 + g][ks * 32 + 16 + 4 * t]);
            mma_e4m3(acc[j], a, b0, b1);
        }
    }
    const int h = g & 3;
    const int64_t loc_base = key0 - key_start;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = r0 + (g >> 2) + 2 * half;
        const bool live = r < rows && (int64_t) pos[r < rows ? r : 0] + 1 > top_k;
        const int64_t n = live ? min((int64_t) pos[r] + 1, key_end) : 0;
        const float w = live ? qw[(size_t) r * kIdxHeads + h] : 0.f;
#pragma unroll
        for (int j = 0; j < kDecWarpKeys / 8; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = w * fmaxf(acc[j][2 * half + e], 0.0f);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                const int kk = wbase + j * 8 + 2 * t + e;
                if (h == 0 && key0 + kk < n) scores[(size_t) r * ld + loc_base + kk] = v * sks[kk];
            }
    }
}

__global__ void __launch_bounds__(kTopThreads)
idx_pack_local_pairs_kernel(const float* __restrict__ scores, int64_t ld, const int32_t* __restrict__ pos,
                            const int32_t* __restrict__ local_sel, int rows, int top_k, int64_t key_start,
                            int64_t key_end, int tp_rank, float* __restrict__ pack_buf) {
    bk::pdl_wait();
    const int r = (int) blockIdx.x;
    const int64_t n_valid = min((int64_t) pos[r] + 1, key_end) - key_start;
    const int64_t n_loc = n_valid > 0 ? n_valid : 0;
    const size_t stride_row = (size_t) (2 * top_k);
    float* sc_mine = pack_buf + (size_t) r * stride_row + (size_t) tp_rank * top_k;
    float* sc_peer = pack_buf + (size_t) r * stride_row + (size_t) (1 - tp_rank) * top_k;
    float* id_base = pack_buf + (size_t) rows * stride_row;
    float* id_mine = id_base + (size_t) r * stride_row + (size_t) tp_rank * top_k;
    float* id_peer = id_base + (size_t) r * stride_row + (size_t) (1 - tp_rank) * top_k;
    const float* srow = scores + (size_t) r * ld;
    const int32_t* sel_r = local_sel + (size_t) r * top_k;
    for (int i = threadIdx.x; i < top_k; i += kTopThreads) {
        sc_peer[i] = 0.0f;
        id_peer[i] = 0.0f;
        if (n_loc <= 0 || (n_loc <= top_k && i >= (int) n_loc)) {
            sc_mine[i] = -1e30f;
            id_mine[i] = 0.0f;
        } else {
            const int32_t loc_idx = (n_loc <= top_k) ? i : sel_r[i];
            sc_mine[i] = srow[loc_idx];
            id_mine[i] = (float) (key_start + (int64_t) loc_idx);
        }
    }
}

__global__ void __launch_bounds__(kTopThreads)
idx_merge_topk_pairs_kernel(const float* __restrict__ pack_buf, const int32_t* __restrict__ pos, int rows, int top_k,
                            int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = (int) blockIdx.x;
    if ((int64_t) pos[r] + 1 <= top_k) return;
    const size_t stride_row = (size_t) (2 * top_k);
    const float* s = pack_buf + (size_t) r * stride_row;
    const float* id_f = pack_buf + (size_t) rows * stride_row + (size_t) r * stride_row;
    __shared__ TopRadixShared sm;
    top_select_f32_reg8k_stage(sm, s, 2 * top_k, (uint32_t) top_k, [&](int rank, int64_t i, uint32_t) {
        sel[(size_t) r * top_k + rank] = (int32_t) lrintf(id_f[i]);
    });
}

__global__ void idx_shift_pos_kernel(const int32_t* __restrict__ pos, int rows, int64_t key_start, int64_t key_end,
                                     int32_t* __restrict__ loc_pos) {
    const int r = (int) threadIdx.x;
    if (r >= rows) return;
    const int64_t n = min((int64_t) pos[r] + 1, key_end) - key_start;
    loc_pos[r] = n > 0 ? (int32_t) (n - 1) : -1;
}

// ---- thin top-k and attention kernel wrappers -------------------------------------------------------------------------

__global__ void __launch_bounds__(kTopThreads) idx_topk_reg8k_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k,
                                                                     int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int n = (int) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    top_select_f32_reg8k_stage(sm, s, n, (uint32_t) top_k,
                               [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_kernel(const float* __restrict__ scores, int64_t ld,
                                                               const int32_t* __restrict__ pos, int top_k,
                                                               int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const float* s = scores + (size_t) r * ld;
    __shared__ TopRadixShared sm;
    top_select_f32_stage(sm, s, n, (uint32_t) top_k,
                         [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) i; });
}

template <bool REG8K>
__global__ void __launch_bounds__(kTopThreads) idx_topk_chunk_kernel(const float* __restrict__ scores, int64_t ld,
                                                                     const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, uint64_t* __restrict__ cand,
                                                                     int* __restrict__ count) {
    bk::pdl_wait();
    const int c = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1, c0 = (int64_t) c * chunk;
    if (n <= top_k || c0 >= n) return;
    const int64_t m = min((int64_t) chunk, n - c0);
    const uint32_t take = (uint32_t) min((int64_t) top_k, m);
    const float* s = scores + (size_t) r * ld + c0;
    if (threadIdx.x == 0) count[(size_t) r * chunks + c] = (int) take;
    if (m <= (int64_t) take) {
        uint64_t* o = cand + ((size_t) r * chunks + c) * top_k;
        const uint32_t c0_u = (uint32_t) c0;
        for (int64_t i = threadIdx.x; i < m; i += kTopThreads)
            o[i] = ((uint64_t) order_key(s[i]) << 32) | (c0_u + (uint32_t) i);
        return;
    }
    __shared__ TopRadixShared sm;
    auto emit = [&](int rank, int64_t i, uint32_t k) {
        const size_t base = ((size_t) blockIdx.y * chunks + blockIdx.x) * top_k;
        const uint32_t off = (uint32_t) ((int64_t) blockIdx.x * chunk);
        cand[base + rank] = ((uint64_t) k << 32) | (off + (uint32_t) i);
    };
    if constexpr (REG8K) top_select_f32_reg8k_stage(sm, s, (int) m, take, emit);
    else top_select_f32_stage(sm, s, m, take, emit);
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                     int chunks, const uint64_t* __restrict__ cand,
                                                                     const int* __restrict__ count,
                                                                     int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const uint64_t* cr = cand + (size_t) r * chunks * top_k;
    const int* nr = count + (size_t) r * chunks;
    const int64_t total_valid = (int64_t) (used - 1) * top_k + (int64_t) nr[used - 1];
    __shared__ TopRadixShared sm;
    top_select_cand_stage(sm, cr, total_valid, (uint32_t) top_k,
                          [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

// The merge in two levels once there are more chunks than one block merges well: first each block takes the top_k of up
// to kTopMergeFan consecutive chunks' candidates, then one block per row takes the top_k of those lists. A candidate list
// is in ascending position order and a tie goes to the lower candidate, so both levels keep the lower position: the
// selection is the one a single merge makes.
constexpr int kTopMergeFan = 8;

__global__ void __launch_bounds__(kTopThreads) idx_topk_group_kernel(const int32_t* __restrict__ pos, int top_k, int chunk,
                                                                    int chunks, int groups,
                                                                    const uint64_t* __restrict__ cand,
                                                                    const int* __restrict__ count,
                                                                    uint64_t* __restrict__ gcand, int* __restrict__ gcount) {
    bk::pdl_wait();
    const int g = blockIdx.x, r = blockIdx.y;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const int c0 = g * kTopMergeFan;
    if (c0 >= used) return;
    const int c1 = min(used, c0 + kTopMergeFan);
    const uint64_t* cr = cand + ((size_t) r * chunks + c0) * top_k;
    const int64_t total_valid = (int64_t) (c1 - c0 - 1) * top_k + count[(size_t) r * chunks + c1 - 1];
    const uint32_t take = (uint32_t) min((int64_t) top_k, total_valid);
    uint64_t* o = gcand + ((size_t) r * groups + g) * top_k;
    if (threadIdx.x == 0) gcount[(size_t) r * groups + g] = (int) take;
    if (total_valid <= (int64_t) take) {
        for (int64_t i = threadIdx.x; i < total_valid; i += kTopThreads) o[i] = cr[i];
        return;
    }
    __shared__ TopRadixShared sm;
    top_select_cand_stage(sm, cr, total_valid, take, [&](int rank, int64_t i, uint32_t) { o[rank] = cr[i]; });
}

__global__ void __launch_bounds__(kTopThreads) idx_topk_merge_groups_kernel(
    const int32_t* __restrict__ pos, int top_k, int chunk, int groups, const uint64_t* __restrict__ gcand,
    const int* __restrict__ gcount, int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const int used = (int) ((n + chunk - 1) / chunk);
    const int used_groups = (used + kTopMergeFan - 1) / kTopMergeFan;
    const uint64_t* cr = gcand + (size_t) r * groups * top_k;
    const int64_t total_valid = (int64_t) (used_groups - 1) * top_k + gcount[(size_t) r * groups + used_groups - 1];
    __shared__ TopRadixShared sm;
    top_select_cand_stage(sm, cr, total_valid, (uint32_t) top_k,
                          [&](int rank, int64_t i, uint32_t) { sel[(size_t) r * top_k + rank] = (int32_t) (cr[i] & 0xffffffffu); });
}

template <KvFmt F>
__global__ void __launch_bounds__(kAttnThreads, 2) attend_kernel(const float* __restrict__ q, int64_t ld_q,
                                                                 const int32_t* __restrict__ pos,
                                                                 const int32_t* __restrict__ sel, int heads, int top_k,
                                                                 float scale, const uint8_t* __restrict__ cache0,
                                                                 const uint8_t* const* __restrict__ row_cache, int64_t cs,
                                                                 int chunks, Part* __restrict__ parts,
                                                                 float* __restrict__ outs, int r0) {
    bk::pdl_wait();
    const uint8_t* __restrict__ cache = row_cache ? row_cache[r0 + blockIdx.y] : cache0;
    attend_tiles_stage<F, false>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, chunks, parts, outs, nullptr, r0);
}

template <KvFmt F>
__global__ void __launch_bounds__(kAttnThreads, 2) attend_rows_kernel(const float* __restrict__ q, int64_t ld_q,
                                                                      const int32_t* __restrict__ pos,
                                                                      const int32_t* __restrict__ sel, int heads,
                                                                      int top_k, float scale,
                                                                      const uint8_t* __restrict__ cache, int64_t cs,
                                                                      float* __restrict__ out, int r0) {
    attend_tiles_stage<F, true>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, 1, nullptr, nullptr, out, r0);
}

__global__ void __launch_bounds__(kAttnThreads, 2) attend_rows_fp8_mxfp8_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int heads, int top_k, float scale, const uint8_t* __restrict__ cache, int64_t cs, uint8_t* __restrict__ mx_codes,
    uint8_t* __restrict__ mx_scales, int row_off) {
    bk::pdl_wait();
    attend_tiles_stage<KvFmt::Fp8, true, true>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, 1, nullptr,
                                               nullptr, nullptr, 0, mx_codes, mx_scales, row_off);
}

__global__ void __launch_bounds__(kAttnThreads, 3) attend_rows_fp8_e4m3_mxfp8_kernel(
    const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos, const int32_t* __restrict__ sel,
    int heads, int top_k, float scale, const uint8_t* __restrict__ cache, int64_t cs, uint8_t* __restrict__ mx_codes,
    uint8_t* __restrict__ mx_scales, int row_off) {
    bk::pdl_wait();
    attend_tiles_fp8_e4m3_mxfp8_stage<false>(q, ld_q, pos, sel, heads, top_k, scale, cache, (size_t) cs, mx_codes,
                                             mx_scales, row_off);
}

template <bool Q8>
__global__ void __launch_bounds__(kAttnThreads) merge_kernel(const int32_t* __restrict__ pos, int heads, int top_k,
                                                             int chunks, const Part* __restrict__ parts,
                                                             const float* __restrict__ outs, float* __restrict__ out,
                                                             bk::Q81Fm* __restrict__ out_q8, int r0) {
    bk::pdl_wait();
    merge_stage<Q8>(pos, heads, top_k, chunks, parts, outs, out, out_q8, r0);
}

int attn_chunks(int top_k, int64_t max_keys) {
    const int64_t nk = std::min<int64_t>(top_k, max_keys);
    return (int) ((nk + kAttnChunk - 1) / kAttnChunk);
}

int multiprocessors(cudaStream_t stream) {
    static std::atomic<int> known[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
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
        return 1;
    }
    if (dev < 0 || dev >= 64) return 1;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = 1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v;
}

int top_chunks(int rows, int top_k, int64_t max_keys, cudaStream_t stream) {
    if (max_keys < kTopChunkMinKeys) return 1;
    const int sms = multiprocessors(stream);
    const int64_t min_chunk = std::max<int64_t>(kTopChunkKeys, top_k);
    const int64_t by_keys = (max_keys + min_chunk - 1) / min_chunk;
    return (int) std::max<int64_t>(1, std::min<int64_t>({by_keys, sms / std::max(rows, 1), kTopMaxChunks}));
}

template <bool Q8>
void launch_sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads,
                        int top_k, float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out,
                        bk::Q81Fm* out_q8, void* stream, const uint8_t* const* row_kv) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend: too many heads");
    const int chunks = attn_chunks(top_k, max_keys);
    const int slice = std::min(rows, kAttnSlice);
    Part* parts = static_cast<Part*>(scratch);
    float* outs = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) +
                                           (((size_t) slice * chunks * kSdsaMaxHeads * sizeof(Part) + 255) & ~(size_t) 255));
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    for (int r0 = 0; r0 < rows; r0 += slice) {
        const int n = std::min(slice, rows - r0);
        const dim3 agrid((unsigned) chunks, (unsigned) n);
        switch (c.fmt) {
            case KvFmt::Fp8:
                bk::launch_pdl(attend_kernel<KvFmt::Fp8>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads, top_k,
                               scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
            case KvFmt::Int8:
                bk::launch_pdl(attend_kernel<KvFmt::Int8>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads, top_k,
                               scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
            case KvFmt::Bf16:
                bk::launch_pdl(attend_kernel<KvFmt::Bf16>, agrid, dim3(kAttnThreads), 0, st, q, ld_q, pos, sel, heads, top_k,
                               scale, c.kv, row_kv, cs, chunks, parts, outs, r0);
                break;
        }
        const dim3 mgrid((unsigned) heads, (unsigned) n);
        bk::launch_pdl(merge_kernel<Q8>, mgrid, dim3(kAttnThreads), 0, st, pos, heads, top_k, chunks, parts, outs, out,
                       out_q8, r0);
    }
    check(Q8 ? "sdsa_attend_q8_1" : "sdsa_attend");
}

bool sdsa_opt_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("MISTRAL5_SDSA_OPT");
        if (e && e[0] == '0') return false;
        int dev = 0, maj = 0, min = 0;
        return cudaGetDevice(&dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    return on;
}

template <typename ScoreT = float>
__global__ void __launch_bounds__(256, 2)
idx_scores_tile_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                       const int32_t* __restrict__ pos, int rows, int top_k,
                       const uint8_t* __restrict__ idx, int64_t cs,
                       ScoreT* __restrict__ scores, int64_t ld, int tiles) {
    bk::pdl_wait();
    // Row groups on blockIdx.x so concurrent CTAs share each idx key tile in L2 before advancing key0.
    const int r0 = blockIdx.x * kScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int64_t key0 = (int64_t) blockIdx.y * kScoreKeys * tiles;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint32_t stage[2][128][36];
    __syncthreads();
    if (key0 >= s_n) return;
    auto fetch = [&](int buf, int64_t base) {
#pragma unroll
        for (int j = 0; j < 17; j++) {
            const int flat = threadIdx.x + 256 * j, kk = flat / 33, col = flat % 33;
            const int64_t i = base + kk;
            if (flat < 4224) {
                const uint8_t* p = idx + (size_t) min(i, s_n - 1) * cs + col * 4;
                const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&stage[buf][kk][col]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(addr), "l"(p), "r"(i < s_n ? 4 : 0) : "memory");
            }
            if (j == 15 || j == 16) asm volatile("cp.async.commit_group;" ::: "memory");
        }
    };
    fetch(0, key0);
    for (int i = threadIdx.x; i < 4096; i += 256) {
        const int ar = i / 32;
        uint32_t w = 0;
        if (r0 + ar / 4 < rows) {
            const float4 v = reinterpret_cast<const float4*>(qf + (size_t) r0 * 512)[i];
            w = (uint32_t) to_e4m3(v.x) | ((uint32_t) to_e4m3(v.y) << 8) |
                ((uint32_t) to_e4m3(v.z) << 16) | ((uint32_t) to_e4m3(v.w) << 24);
        }
        stage[1][ar][i % 32] = w;
    }
    __syncthreads();
    const int g = lane / 4, t = lane % 4, ar = ((warp % 4) * 8 + g) * 4, r = r0 + ar / 4;
    const int64_t live = (r < rows && pos[r] >= top_k) ? (int64_t) pos[r] + 1 : 0;
    uint32_t aq[2][4][4];
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int z = 0; z < 4; z++) {
#pragma unroll
            for (int j = 0; j < 4; j++) aq[h][z][j] = stage[1][ar + h * 2 + (j & 1)][8 * z + 4 * (j >> 1) + t];
        }
    }
    const float4 w = live ? reinterpret_cast<const float4*>(qw)[r] : make_float4(0, 0, 0, 0);
    const int bank = (warp / 4) * 64;
    for (int iter = 0; iter < tiles && key0 < s_n; ++iter, key0 += 128) {
        const int b = iter & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (iter + 1 < tiles && key0 + 128 < s_n) fetch(1 - b, key0 + 128);
#pragma unroll 1
        for (int jj = 0; jj < 8; jj += 4) {
            uint64_t u8_bits = 0ull;
#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                float acc[2][2][4] = {};
#pragma unroll
                for (int z = 0; z < 4; z++) {
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const uint32_t* sk = stage[b][bank + (jj + sub * 2 + j) * 8 + g];
                        const uint32_t x = sk[z * 8 + t], y = sk[z * 8 + 4 + t];
                        mma_e4m3(acc[j][0], aq[0][z], x, y);
                        mma_e4m3(acc[j][1], aq[1][z], x, y);
                    }
                }
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int j4 = sub * 2 + j;
                    float vals[2];
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int kk = bank + (jj + j4) * 8 + 2 * t + e;
                        const float a = __fmul_rn(w.x, fmaxf(0.f, acc[j][0][e]));
                        const float b1 = __fmul_rn(w.y, fmaxf(0.f, acc[j][0][2 + e]));
                        const float c = __fmul_rn(w.z, fmaxf(0.f, acc[j][1][e]));
                        const float d = __fmul_rn(w.w, fmaxf(0.f, acc[j][1][2 + e]));
                        vals[e] = ((a + b1) + (c + d)) * __uint_as_float(stage[b][kk][32]);
                    }
                    const int kk0 = bank + (jj + j4) * 8 + 2 * t;
                    if constexpr (std::is_same_v<ScoreT, uint8_t>) {
                        auto f_to_u8 = [](float v) -> uint8_t {
                            if (v <= 0.f) return 0u;
                            const uint16_t h = __half_as_ushort(__float2half_rn(fminf(v, 65504.f)));
                            if (h < 0x2400u) return 1u;
                            if (h >= 0x63C0u) return 255u;
                            return (uint8_t) (1u + ((h - 0x2400u) >> 6));
                        };
                        const uint64_t pair16 = (uint64_t) f_to_u8(vals[0]) | ((uint64_t) f_to_u8(vals[1]) << 8);
                        u8_bits |= pair16 << (j4 * 16);
                    } else if constexpr (std::is_same_v<ScoreT, uint16_t>) {
                        const uint16_t h0 = __half_as_ushort(__float2half_rn(fminf(fmaxf(vals[0], -65504.f), 65504.f)));
                        const uint16_t h1 = __half_as_ushort(__float2half_rn(fminf(fmaxf(vals[1], -65504.f), 65504.f)));
                        uint16_t* dst = scores + (size_t) r * ld + key0 + kk0;
                        if (key0 + kk0 + 1 < live && (((uintptr_t) dst) & 3u) == 0u) {
                            __stcs(reinterpret_cast<uint32_t*>(dst), (uint32_t) h0 | ((uint32_t) h1 << 16));
                        } else {
                            if (key0 + kk0 < live) dst[0] = h0;
                            if (key0 + kk0 + 1 < live) dst[1] = h1;
                        }
                    } else {
                        if (key0 + kk0 < live) __stcs(&scores[(size_t) r * ld + key0 + kk0], vals[0]);
                        if (key0 + kk0 + 1 < live) __stcs(&scores[(size_t) r * ld + key0 + kk0 + 1], vals[1]);
                    }
                }
            }
            if constexpr (std::is_same_v<ScoreT, uint8_t>) {
                // 4-lane warp transpose: pack 8 contiguous uint8_t scores into one 64-bit uint2 coalesced __stcs (32B full sector/4 lanes)!
                const int p = t & 1, q = (t >> 1) & 1;
                const uint32_t p0 = (uint32_t) (u8_bits & 0xFFFFu), p1 = (uint32_t) ((u8_bits >> 16) & 0xFFFFu);
                const uint32_t p2 = (uint32_t) ((u8_bits >> 32) & 0xFFFFu), p3 = (uint32_t) ((u8_bits >> 48) & 0xFFFFu);
                const uint32_t b0 = __shfl_xor_sync(0xffffffffu, p ? p0 : p1, 1);
                const uint32_t b1 = __shfl_xor_sync(0xffffffffu, p ? p2 : p3, 1);
                const uint32_t x0 = (p ? b0 : p0) | ((p ? p1 : b0) << 16);
                const uint32_t y0 = (p ? b1 : p2) | ((p ? p3 : b1) << 16);
                const uint32_t r0_t = __shfl_xor_sync(0xffffffffu, q ? x0 : y0, 2);
                const uint2 out2 = q ? make_uint2(r0_t, y0) : make_uint2(x0, r0_t);
                const int kk8 = bank + jj * 8 + t * 8;
                uint8_t* dst = scores + (size_t) r * ld + key0 + kk8;
                if (key0 + kk8 + 7 < live && (((uintptr_t) dst) & 7u) == 0u) {
                    __stcs(reinterpret_cast<uint2*>(dst), out2);
                } else {
                    const uint32_t ws[2] = {out2.x, out2.y};
#pragma unroll
                    for (int m = 0; m < 8; ++m)
                        if (key0 + kk8 + m < live) dst[m] = (uint8_t) ((ws[m >> 2] >> ((m & 3) * 8)) & 0xFFu);
                }
            }
        }
    }
}

constexpr int kTwoPassK = 2048;
constexpr int kTwoPassCap = 6144;
struct TwoPassLists {
    uint2 hi[kTwoPassK], bin[kTwoPassCap];
};

__device__ int two_pass_lower(const uint2* a, int n, uint32_t key) {
    int i = 0;
    while (i < n) {
        const int mid = (i + n) >> 1;
        if (a[mid].x < key) i = mid + 1;
        else n = mid;
    }
    return i;
}

__device__ __forceinline__ uint32_t order_key_elem(float v) { return order_key(v); }
__device__ __forceinline__ uint32_t order_key_elem(uint16_t h) {
    const uint16_t k = (h & 0x8000u) ? (uint16_t) (~h) : (uint16_t) (h ^ 0x8000u);
    return (uint32_t) k << 16;
}

template <typename ScoreT>
__device__ __forceinline__ uint4 two_pass_get4_keys(const ScoreT* s, int64_t i, int64_t n) {
    if constexpr (std::is_same_v<ScoreT, uint16_t>) {
        if (i + 3 < n && !((uintptr_t) s & 7u)) {
            const uint2 u = *reinterpret_cast<const uint2*>(s + i);
            return make_uint4(order_key_elem((uint16_t) (u.x & 0xFFFFu)), order_key_elem((uint16_t) (u.x >> 16)),
                              order_key_elem((uint16_t) (u.y & 0xFFFFu)), order_key_elem((uint16_t) (u.y >> 16)));
        }
        return make_uint4(i < n ? order_key_elem(s[i]) : 0u, i + 1 < n ? order_key_elem(s[i + 1]) : 0u,
                          i + 2 < n ? order_key_elem(s[i + 2]) : 0u, i + 3 < n ? order_key_elem(s[i + 3]) : 0u);
    } else {
        if (i + 3 < n && !((uintptr_t) s & 15u)) {
            const float4 f = *reinterpret_cast<const float4*>(s + i);
            return make_uint4(order_key(f.x), order_key(f.y), order_key(f.z), order_key(f.w));
        }
        return make_uint4(i < n ? order_key(s[i]) : 0u, i + 1 < n ? order_key(s[i + 1]) : 0u,
                          i + 2 < n ? order_key(s[i + 2]) : 0u, i + 3 < n ? order_key(s[i + 3]) : 0u);
    }
}

template <typename ScoreT, class Out>
__device__ void two_pass_resume(TopRadixShared& sm, const ScoreT* __restrict__ s, int64_t n, uint32_t take, Out out) {
    if (take == 0u) return;
    const int tid = (int) threadIdx.x, lane = tid & 31;
    auto scan_hist = [&](uint32_t cur_mask, uint32_t cur_pre, int shift, uint32_t bmask) {
        for (int64_t c0 = 0; c0 < n; c0 += 4 * kTopThreads) {
            const int64_t bidx = c0 + (int64_t) tid * 4;
            const uint4 kv = two_pass_get4_keys(s, bidx, n);
            const uint32_t ks[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool ok = (bidx + q < n) && ((ks[q] & cur_mask) == cur_pre);
                hist_add_warp(sm.hist, ok, ok ? ((ks[q] >> shift) & bmask) : 0u, lane);
            }
        }
        __syncthreads();
    };
    uint32_t pre = sm.thr_bin << 21, mask = 0xFFE00000u, want = sm.need;
    if (want < sm.eq_total) {
        sm.hist[tid] = 0u;
        sm.hist[tid + kTopThreads] = 0u;
        __syncthreads();
        scan_hist(mask, pre, 10, 0x7FFu);
        find_thr_bin_2048(sm, want);
        pre |= sm.thr_bin << 10;
        mask |= 0x001FFC00u;
        want = sm.need;
    }
    if constexpr (!std::is_same_v<ScoreT, uint16_t>) {
        if (want < sm.eq_total) {
            sm.hist[tid] = 0u;
            __syncthreads();
            scan_hist(mask, pre, 0, 0x3FFu);
            find_thr_bin_1024(sm, want);
            pre |= sm.thr_bin;
            mask = 0xFFFFFFFFu;
            want = sm.need;
        }
    }
    int ties_taken = 0, out_base = 0;
    for (int64_t c0 = 0; c0 < n; c0 += 4 * kTopThreads) {
        const int64_t bidx = c0 + (int64_t) tid * 4;
        const uint4 kv = two_pass_get4_keys(s, bidx, n);
        const uint32_t ks[4] = {kv.x, kv.y, kv.z, kv.w};
        uint8_t vm = 0u;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (bidx + q < n) vm |= (uint8_t) (1u << q);
        emit_4x_ordered(sm, ks, vm, bidx, pre, mask, want, ties_taken, out_base, out);
    }
}

template <bool Gather, typename ScoreT>
__device__ void two_pass_sweep(const ScoreT* s, int64_t n, TopRadixShared& sm, TwoPassLists& l, uint32_t cut) {
    const int t = threadIdx.x, first = t * 4;
    uint4 pre = two_pass_get4_keys(s, first, n);
    int base = 0;
    for (int64_t j = 0; j < n; j += 4096) {
        const int64_t i = j + first;
        const uint4 kv = pre;
        if (j + 4096 < n) pre = two_pass_get4_keys(s, i + 4096, n);
        const uint32_t keys[4] = {kv.x, kv.y, kv.z, kv.w};
        int count = 0;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t b = keys[k] >> 21;
            if constexpr (Gather) count += (i + k < n) ? (b > cut ? 1 : b == cut ? 65536 : 0) : 0;
            else if (i + k < n) atomicAdd(sm.hist + b, 1u);
        }
        if constexpr (Gather) {
            int total = 0;
            const int rank = base + block_excl_scan(sm.wsum, count, total);
            int x = rank & 65535, y = rank >> 16;
#pragma unroll
            for (int k = 0; k < 4; k++)
                if (i + k < n) {
                    const uint2 item = make_uint2((uint32_t) (i + k), keys[k]);
                    if ((keys[k] >> 21) > cut) l.hi[x++] = item;
                    else if ((keys[k] >> 21) == cut) l.bin[y++] = item;
                }
            base += total;
            __syncthreads();
        }
    }
    __syncthreads();
}

template <typename ScoreT = float>
__global__ void __launch_bounds__(1024)
idx_topk_twopass_kernel(const ScoreT* __restrict__ scores, int64_t ld, const int32_t* __restrict__ pos,
                        int chunk, int chunks, uint64_t* __restrict__ cand, int* __restrict__ cnt,
                        int32_t* __restrict__ ids) {
    bk::pdl_wait();
    __shared__ TopRadixShared sm;
    extern __shared__ TwoPassLists scratch[];
    TwoPassLists& l = *scratch;
    const int r = blockIdx.y, c = blockIdx.x, t = threadIdx.x;
    const int64_t off = (int64_t) chunk * c;
    if ((int64_t) pos[r] < kTwoPassK || off > (int64_t) pos[r]) return;
    const int64_t n = min((int64_t) chunk, (int64_t) pos[r] + 1 - off);
    auto emit = [&](int rank, int64_t i, uint32_t key) {
        if (chunks > 1) cand[((size_t) r * chunks + c) * kTwoPassK + rank] = ((uint64_t) key << 32) | (uint32_t) (off + i);
        else ids[(size_t) r * kTwoPassK + rank] = (int32_t) i;
    };
    const ScoreT* s = scores + (size_t) r * ld + off;
    if (chunks > 1 && t == 0) cnt[(size_t) r * chunks + c] = (int) min((int64_t) kTwoPassK, n);
    if (n <= kTwoPassK) {
        for (int64_t i = t; i < n; i += 1024) emit((int) i, i, order_key_elem(s[i]));
        return;
    }
    sm.hist[t] = 0u;
    sm.hist[t + 1024] = 0u;
    __syncthreads();
    two_pass_sweep<false>(s, n, sm, l, 0u);
    find_thr_bin_2048(sm, kTwoPassK);
    const uint32_t bin = sm.thr_bin;
    const int m = (int) sm.eq_total, take = (int) sm.need, nh = kTwoPassK - take;
    if (m > kTwoPassCap) {
        two_pass_resume(sm, s, n, kTwoPassK, emit);
        return;
    }
    two_pass_sweep<true>(s, n, sm, l, bin);
    uint32_t prefix = bin << 21, mask = 0xFFE00000u, need = (uint32_t) take;
    for (int shift = 10; shift >= 0; shift -= 10) {
        if (need == sm.eq_total) break;
        if constexpr (std::is_same_v<ScoreT, uint16_t>) {
            if (shift == 0) break;
        }
        __syncthreads();
        sm.hist[t] = 0u;
        sm.hist[t + 1024] = 0u;
        __syncthreads();
        for (int i = t; i < m; i += 1024) {
            const uint32_t key = l.bin[i].y;
            if ((key & mask) == prefix) atomicAdd(&sm.hist[(key >> shift) & (shift ? 2047u : 1023u)], 1u);
        }
        __syncthreads();
        if (shift) find_thr_bin_2048(sm, need);
        else find_thr_bin_1024(sm, need);
        need = sm.need;
        prefix |= sm.thr_bin << shift;
        mask = ~0u << shift;
    }
    int ties = 0, kept = 0;
    for (int i = 0; i < m; i += 1024) {
        const uint2 item = (i + t < m) ? l.bin[i + t] : make_uint2(0u, 0u);
        const bool eq = (i + t < m) && ((item.y & mask) == prefix);
        int total = 0;
        const int rank = block_excl_scan(sm.wt, eq ? 1 : 0, total);
        const bool live = (i + t < m) && (((item.y & mask) > prefix) || (eq && ties + rank < (int) need));
        ties += total;
        const int dst = block_excl_scan(sm.wsum, live ? 1 : 0, total);
        if (live) l.bin[kept + dst] = item;
        kept += total;
        __syncthreads();
    }
    for (int i = t; i < kTwoPassK; i += 1024) {
        const bool hi = i < nh;
        const uint2 v = hi ? l.hi[i] : l.bin[i - nh];
        const int rank = (hi ? i : i - nh) + two_pass_lower(hi ? l.bin : l.hi, hi ? take : nh, v.x);
        emit(rank, v.x, v.y);
    }
}

// Ultra-fast 8-bit (unsigned E5M3 = FP16 >> 7) top-k kernel: only 1 KiB SMEM (high occupancy!),
// 128-bit uint4 loads (16 scores/load = 16,384 keys/iter), zero TwoPassLists sorting, direct ordered emit!
__global__ void __launch_bounds__(1024)
idx_topk_u8_kernel(const uint8_t* __restrict__ scores, int64_t ld, const int32_t* __restrict__ pos, int top_k,
                   int32_t* __restrict__ sel) {
    bk::pdl_wait();
    const int r = blockIdx.x, t = threadIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const uint8_t* s = scores + (size_t) r * ld;
    int32_t* out = sel + (size_t) r * top_k;

    __shared__ uint32_t hist[256];
    __shared__ int32_t wsum[32];
    __shared__ int32_t wt[32];
    __shared__ uint32_t s_cut, s_need;
    if (t < 256) hist[t] = 0u;
    __syncthreads();

    const bool aligned16 = !((uintptr_t) s & 15u);
    auto load16 = [&](int64_t idx, uint8_t (&v)[16]) {
        if (aligned16 && idx + 15 < n) {
            const uint4 u = *reinterpret_cast<const uint4*>(s + idx);
            const uint32_t ws[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                v[4 * m + 0] = (uint8_t) (ws[m] & 0xFFu);
                v[4 * m + 1] = (uint8_t) ((ws[m] >> 8) & 0xFFu);
                v[4 * m + 2] = (uint8_t) ((ws[m] >> 16) & 0xFFu);
                v[4 * m + 3] = (uint8_t) (ws[m] >> 24);
            }
        } else {
#pragma unroll
            for (int m = 0; m < 16; ++m) v[m] = (idx + m < n) ? s[idx + m] : 0u;
        }
    };

    // Pass 1: 256-bin histogram with 16-byte uint4 loads (16,384 scores per iteration!)
    for (int64_t j = 0; j < n; j += 16384) {
        const int64_t i = j + (int64_t) t * 16;
        uint8_t v[16];
        load16(i, v);
#pragma unroll
        for (int m = 0; m < 16; ++m)
            if (i + m < n) atomicAdd(&hist[v[m]], 1u);
    }
    __syncthreads();

    if (t == 0) {
        uint32_t acc = 0u, cut = 0u, need = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint32_t c = hist[b];
            if (acc + c >= (uint32_t) top_k) {
                cut = (uint32_t) b;
                need = (uint32_t) top_k - acc;
                break;
            }
            acc += c;
        }
        s_cut = cut;
        s_need = need;
    }
    __syncthreads();

    // Pass 2: direct ascending-position emit (no TwoPassLists, no binary search!)
    const uint32_t cut = s_cut, need = s_need;
    int ties_taken = 0, out_base = 0;
    for (int64_t j = 0; j < n; j += 16384) {
        const int64_t i = j + (int64_t) t * 16;
        uint8_t v[16];
        load16(i, v);
        int eq_cnt = 0, hi_cnt = 0;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            if (i + m < n) {
                if (v[m] > cut) ++hi_cnt;
                else if (v[m] == cut) ++eq_cnt;
            }
        }
        int eq_tot = 0;
        const int eq_off = ties_taken + block_excl_scan(wt, eq_cnt, eq_tot);
        ties_taken += eq_tot;
        int keep_eq = 0;
        if (eq_off < (int) need) {
            const int rem = (int) need - eq_off;
            keep_eq = eq_cnt < rem ? eq_cnt : rem;
        }
        int keep_tot = 0;
        int dst = out_base + block_excl_scan(wsum, hi_cnt + keep_eq, keep_tot);
        out_base += keep_tot;
        if (hi_cnt + keep_eq > 0) {
            int eq_seen = 0;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (i + m < n) {
                    if (v[m] > cut) {
                        out[dst++] = (int32_t) (i + m);
                    } else if (v[m] == cut) {
                        if (eq_seen < keep_eq) out[dst++] = (int32_t) (i + m);
                        ++eq_seen;
                    }
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(kv_store_kernel, dim3(rows), dim3(128), 0, (cudaStream_t) stream, k, v, ld, pos, c.kv, kv_stride(c),
                   (int) c.fmt);
    check("kv_store");
}

void idx_prepare(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                 const int32_t* pos, int rows, int heads, float head_scale, const SdsaCache& c, float* qf, float* qw,
                 void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    bk::launch_pdl(idx_prepare_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw, k_norm,
                   k_bias, eps, pos, heads, head_scale, c.idx, idx_stride(c), qf, qw);
    check("idx_prepare");
}

void idx_scores(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                int64_t max_keys, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores: the indexer has 4 heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    if (rows <= 8) {
        const dim3 grid((unsigned) ((max_keys + kDecScoreKeys - 1) / kDecScoreKeys),
                        (unsigned) ((rows + kDecScoreRows - 1) / kDecScoreRows));
        bk::launch_pdl(idx_scores_decode_kernel, grid, dim3(kDecScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k, c.idx, cs,
                       scores, ld);
    } else if (sdsa_opt_enabled() && top_k == kTwoPassK && (cs & 3) == 0) {
        const int tiles = max_keys <= 65536 ? 8 : 16;
        const int64_t width = (int64_t) kScoreKeys * tiles;
        const dim3 grid((unsigned) ((rows + kScoreRows - 1) / kScoreRows),
                        (unsigned) ((max_keys + width - 1) / width));
        bk::launch_pdl(idx_scores_tile_kernel<float>, grid, dim3(256), 0, st, qf, qw, pos, rows, top_k, c.idx, cs, scores, ld,
                       tiles);
    } else {
        const dim3 grid((unsigned) ((max_keys + kScoreKeys - 1) / kScoreKeys),
                        (unsigned) ((rows + kScoreRows - 1) / kScoreRows));
        bk::launch_pdl(idx_scores_kernel, grid, dim3(kScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k, c.idx, cs, scores,
                       ld);
    }
    check("idx_scores");
}

void idx_scores_f16(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                    int64_t max_keys, uint16_t* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores_f16: the indexer has 4 heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    const int tiles = max_keys <= 65536 ? 8 : 16;
    const int64_t width = (int64_t) kScoreKeys * tiles;
    const dim3 grid((unsigned) ((rows + kScoreRows - 1) / kScoreRows),
                    (unsigned) ((max_keys + width - 1) / width));
    bk::launch_pdl(idx_scores_tile_kernel<uint16_t>, grid, dim3(256), 0, st, qf, qw, pos, rows, top_k, c.idx, cs, scores, ld,
                   tiles);
    check("idx_scores_f16");
}

void idx_scores_u8(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k, const SdsaCache& c,
                   int64_t max_keys, uint8_t* scores, int64_t ld, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores_u8: the indexer has 4 heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    const int tiles = max_keys <= 65536 ? 8 : 16;
    const int64_t width = (int64_t) kScoreKeys * tiles;
    const dim3 grid((unsigned) ((rows + kScoreRows - 1) / kScoreRows),
                    (unsigned) ((max_keys + width - 1) / width));
    bk::launch_pdl(idx_scores_tile_kernel<uint8_t>, grid, dim3(256), 0, st, qf, qw, pos, rows, top_k, c.idx, cs, scores, ld,
                   tiles);
    check("idx_scores_u8");
}

size_t idx_topk_scratch_bytes(int rows, int top_k, int64_t max_keys) {
    if (max_keys < kTopChunkMinKeys) return 0;
    const int sms = multiprocessors(nullptr);
    const int64_t min_chunk = std::max<int64_t>(kTopChunkKeys, top_k);
    const int64_t by_keys = std::min<int64_t>((max_keys + min_chunk - 1) / min_chunk, kTopMaxChunks);
    if (by_keys < 2) return 0;   // any row count: a batch's segments, fewer rows each, split under its sizing
    const int64_t blocks = std::min<int64_t>(sms, (int64_t) rows * by_keys);
    // the candidates, then (when the merge takes two levels) the lists of at most a quarter as many groups of chunks
    const int64_t group_lists = (blocks + 3) / 4;
    return (size_t) (blocks + group_lists) * (top_k * sizeof(uint64_t) + sizeof(int)) + 512;
}

void idx_topk(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys, int32_t* sel,
              void* scratch, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    const cudaStream_t st = (cudaStream_t) stream;
    if (sdsa_opt_enabled() && top_k == kTwoPassK && max_keys > 8192) {
        static bool tp_attr = false;
        if (!tp_attr) {
            cudaFuncSetAttribute(idx_topk_twopass_kernel<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(TwoPassLists));
            tp_attr = true;
        }
        int chunks = 1;
        if (scratch && max_keys > 32768) {
            if (rows <= 8) {
                if (max_keys <= 65536) chunks = 4;
                else if (rows <= 4 && max_keys <= 131072) chunks = 4;
                else if (rows == 1) chunks = 8;
                else if (rows <= 4) chunks = 4;
                else chunks = top_chunks(rows, top_k, max_keys, st);
                chunks = std::min(chunks, top_chunks(rows, top_k, max_keys, st));
            } else {
                chunks = top_chunks(rows, top_k, max_keys, st);
            }
        }
        if (chunks < 2) {
            bk::launch_pdl(idx_topk_twopass_kernel<float>, dim3(1, (unsigned) rows), dim3(kTopThreads), sizeof(TwoPassLists), st,
                           scores, ld, pos, (int) max_keys, 1, nullptr, nullptr, sel);
            check("idx_topk");
            return;
        }
        const int chunk = (int) ((((max_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024);
        if (chunk >= top_k) {
            auto* cand = static_cast<uint64_t*>(scratch);
            auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
            const dim3 cgrid((unsigned) chunks, (unsigned) rows);
            if (chunk <= 8192) {
                bk::launch_pdl(idx_topk_chunk_kernel<true>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                               chunks, cand, count);
            } else {
                bk::launch_pdl(idx_topk_twopass_kernel<float>, cgrid, dim3(kTopThreads), sizeof(TwoPassLists), st, scores, ld, pos,
                               chunk, chunks, cand, count, nullptr);
            }
            if (chunks > kTopMergeFan) {
                const int groups = (chunks + kTopMergeFan - 1) / kTopMergeFan;
                const size_t listed = ((size_t) rows * chunks * (top_k * sizeof(uint64_t) + sizeof(int)) + 255) & ~(size_t) 255;
                auto* gcand = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch) + listed);
                auto* gcount = reinterpret_cast<int*>(gcand + (size_t) rows * groups * top_k);
                bk::launch_pdl(idx_topk_group_kernel, dim3((unsigned) groups, (unsigned) rows), dim3(kTopThreads), 0, st, pos,
                               top_k, chunk, chunks, groups, (const uint64_t*) cand, (const int*) count, gcand, gcount);
                bk::launch_pdl(idx_topk_merge_groups_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, groups,
                               (const uint64_t*) gcand, (const int*) gcount, sel);
            } else {
                bk::launch_pdl(idx_topk_merge_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, chunks,
                               (const uint64_t*) cand, (const int*) count, sel);
            }
            check("idx_topk");
            return;
        }
    }
    const int chunks = top_chunks(rows, top_k, max_keys, st);
    const int chunk = chunks >= 2 ? (int) ((((max_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024) : 0;
    if (chunks < 2 || !scratch || chunk < top_k) {
        if (max_keys <= 8192) {
            bk::launch_pdl(idx_topk_reg8k_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        } else {
            bk::launch_pdl(idx_topk_kernel, dim3(rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
        }
    } else {
        auto* cand = static_cast<uint64_t*>(scratch);
        auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
        const dim3 cgrid((unsigned) chunks, (unsigned) rows);
        if (chunk <= 8192) {
            bk::launch_pdl(idx_topk_chunk_kernel<true>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                           chunks, cand, count);
        } else {
            bk::launch_pdl(idx_topk_chunk_kernel<false>, cgrid, dim3(kTopThreads), 0, st, scores, ld, pos, top_k, chunk,
                           chunks, cand, count);
        }
        if (chunks > kTopMergeFan) {
            const int groups = (chunks + kTopMergeFan - 1) / kTopMergeFan;
            const size_t listed = ((size_t) rows * chunks * (top_k * sizeof(uint64_t) + sizeof(int)) + 255) & ~(size_t) 255;
            auto* gcand = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch) + listed);
            auto* gcount = reinterpret_cast<int*>(gcand + (size_t) rows * groups * top_k);
            bk::launch_pdl(idx_topk_group_kernel, dim3((unsigned) groups, (unsigned) rows), dim3(kTopThreads), 0, st, pos,
                           top_k, chunk, chunks, groups, (const uint64_t*) cand, (const int*) count, gcand, gcount);
            bk::launch_pdl(idx_topk_merge_groups_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, groups,
                           (const uint64_t*) gcand, (const int*) gcount, sel);
        } else {
            bk::launch_pdl(idx_topk_merge_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, chunks,
                           (const uint64_t*) cand, (const int*) count, sel);
        }
    }
    check("idx_topk");
}

void idx_topk_f16(const uint16_t* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys,
                  int32_t* sel, void* scratch, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    const cudaStream_t st = (cudaStream_t) stream;
    static bool tp16_attr = false;
    if (!tp16_attr) {
        cudaFuncSetAttribute(idx_topk_twopass_kernel<uint16_t>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(TwoPassLists));
        tp16_attr = true;
    }
    int chunks = (scratch && max_keys > 32768) ? top_chunks(rows, top_k, max_keys, st) : 1;
    const int chunk = chunks >= 2 ? (int) ((((max_keys + chunks - 1) / chunks) + 1023) / 1024 * 1024) : (int) max_keys;
    if (chunks < 2 || chunk < top_k) {
        bk::launch_pdl(idx_topk_twopass_kernel<uint16_t>, dim3(1, (unsigned) rows), dim3(kTopThreads), sizeof(TwoPassLists), st,
                       scores, ld, pos, (int) max_keys, 1, nullptr, nullptr, sel);
        check("idx_topk_f16");
        return;
    }
    auto* cand = static_cast<uint64_t*>(scratch);
    auto* count = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + (size_t) rows * chunks * top_k * sizeof(uint64_t));
    bk::launch_pdl(idx_topk_twopass_kernel<uint16_t>, dim3((unsigned) chunks, (unsigned) rows), dim3(kTopThreads),
                   sizeof(TwoPassLists), st, scores, ld, pos, chunk, chunks, cand, count, nullptr);
    if (chunks > kTopMergeFan) {
        const int groups = (chunks + kTopMergeFan - 1) / kTopMergeFan;
        const size_t listed = ((size_t) rows * chunks * (top_k * sizeof(uint64_t) + sizeof(int)) + 255) & ~(size_t) 255;
        auto* gcand = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(scratch) + listed);
        auto* gcount = reinterpret_cast<int*>(gcand + (size_t) rows * groups * top_k);
        bk::launch_pdl(idx_topk_group_kernel, dim3((unsigned) groups, (unsigned) rows), dim3(kTopThreads), 0, st, pos,
                       top_k, chunk, chunks, groups, (const uint64_t*) cand, (const int*) count, gcand, gcount);
        bk::launch_pdl(idx_topk_merge_groups_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, groups,
                       (const uint64_t*) gcand, (const int*) gcount, sel);
    } else {
        bk::launch_pdl(idx_topk_merge_kernel, dim3(rows), dim3(kTopThreads), 0, st, pos, top_k, chunk, chunks,
                       (const uint64_t*) cand, (const int*) count, sel);
    }
    check("idx_topk_f16");
}

void idx_topk_u8(const uint8_t* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t max_keys,
                 int32_t* sel, void* stream) {
    if (rows <= 0 || max_keys <= top_k) return;
    const cudaStream_t st = (cudaStream_t) stream;
    bk::launch_pdl(idx_topk_u8_kernel, dim3((unsigned) rows), dim3(kTopThreads), 0, st, scores, ld, pos, top_k, sel);
    check("idx_topk_u8");
}

void idx_scores_range(const float* qf, const float* qw, const int32_t* pos, int rows, int heads, int top_k,
                      const SdsaCache& c, int64_t key_start, int64_t key_end, float* scores, int64_t ld, void* stream) {
    if (rows <= 0 || key_end <= key_start) return;
    if (heads != kIdxHeads) throw std::runtime_error("mistral5 idx_scores_range: the indexer has 4 heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = idx_stride(c);
    const int64_t n_keys = key_end - key_start;
    const dim3 grid((unsigned) ((n_keys + kDecScoreKeys - 1) / kDecScoreKeys),
                    (unsigned) ((rows + kDecScoreRows - 1) / kDecScoreRows));
    bk::launch_pdl(idx_scores_range_kernel, grid, dim3(kDecScoreWarps * 32), 0, st, qf, qw, pos, rows, top_k, c.idx, cs,
                   key_start, key_end, scores, ld);
    check("idx_scores_range");
}

void idx_topk_range_pack(const float* scores, int64_t ld, const int32_t* pos, int rows, int top_k, int64_t key_start,
                         int64_t key_end, int tp_rank, int32_t* local_sel, void* scratch, float* pack_buf,
                         void* stream) {
    if (rows <= 0 || key_end <= key_start) return;
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t n_keys = key_end - key_start;
    // Place shifted local pos array at the end of pack_buf? No, use a tiny tail after pack_buf? Better:
    // put shifted local pos in the peer half of pack_buf before idx_pack_local_pairs overwrites it (zero extra memory!).
    auto* loc_pos = reinterpret_cast<int32_t*>(pack_buf + (size_t) (1 - tp_rank) * top_k);
    idx_shift_pos_kernel<<<1, (unsigned) std::min(rows, 256), 0, st>>>(pos, rows, key_start, key_end, loc_pos);
    if (n_keys > top_k) idx_topk(scores, ld, loc_pos, rows, top_k, n_keys, local_sel, scratch, stream);
    bk::launch_pdl(idx_pack_local_pairs_kernel, dim3((unsigned) rows), dim3(kTopThreads), 0, st, scores, ld, pos,
                   local_sel, rows, top_k, key_start, key_end, tp_rank, pack_buf);
    check("idx_topk_range_pack");
}

void idx_merge_topk_pairs(const float* pack_buf, const int32_t* pos, int rows, int top_k, int32_t* sel, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    bk::launch_pdl(idx_merge_topk_pairs_kernel, dim3((unsigned) rows), dim3(kTopThreads), 0, st, pack_buf, pos, rows,
                   top_k, sel);
    check("idx_merge_topk_pairs");
}

size_t attn_scratch_bytes(int rows, int heads, int top_k, int64_t max_keys) {
    (void) heads;
    const size_t slice = (size_t) std::min(rows, kAttnSlice);
    const size_t chunks = (size_t) attn_chunks(top_k, max_keys);
    return slice * chunks * kSdsaMaxHeads * (sizeof(Part) + kSdsaHeadDim * sizeof(float)) + 256;
}

void sdsa_attend_rows(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, float* out, void* stream) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads) throw std::runtime_error("mistral5 sdsa_attend_rows: too many heads");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    switch (c.fmt) {
        case KvFmt::Fp8:
            attend_rows_kernel<KvFmt::Fp8><<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                                     c.kv, cs, out, 0);
            break;
        case KvFmt::Int8:
            attend_rows_kernel<KvFmt::Int8><<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                                      c.kv, cs, out, 0);
            break;
        case KvFmt::Bf16:
            attend_rows_kernel<KvFmt::Bf16><<<(unsigned) rows, kAttnThreads, 0, st>>>(q, ld_q, pos, sel, heads, top_k, scale,
                                                                                      c.kv, cs, out, 0);
            break;
    }
    check("sdsa_attend_rows");
}

void sdsa_attend_rows_mxfp8(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads,
                            int top_k, float scale, const SdsaCache& c, uint8_t* mx_codes, uint8_t* mx_scales,
                            int row_off, void* stream) {
    if (rows <= 0) return;
    if (heads > kSdsaMaxHeads || c.fmt != KvFmt::Fp8)
        throw std::runtime_error("mistral5 sdsa_attend_rows_mxfp8: unsupported geometry");
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    static const bool use_e4m3 = [] {
        if (const char* e = std::getenv("MISTRAL5_SDSA_ATTEND_E4M3")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    const bool aligned16 = (((uintptr_t) c.kv | (size_t) cs) & 15u) == 0;
    if (use_e4m3 && aligned16) {
        bk::launch_pdl(attend_rows_fp8_e4m3_mxfp8_kernel, dim3((unsigned) rows), dim3(kAttnThreads), 0, st, q, ld_q, pos,
                       sel, heads, top_k, scale, c.kv, cs, mx_codes, mx_scales, row_off);
    } else {
        bk::launch_pdl(attend_rows_fp8_mxfp8_kernel, dim3((unsigned) rows), dim3(kAttnThreads), 0, st, q, ld_q, pos, sel,
                       heads, top_k, scale, c.kv, cs, mx_codes, mx_scales, row_off);
    }
    check("sdsa_attend_rows_mxfp8");
}

void sdsa_attend(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                 float scale, const SdsaCache& c, int64_t max_keys, void* scratch, float* out, void* stream,
                 const uint8_t* const* row_kv) {
    launch_sdsa_attend<false>(q, ld_q, pos, sel, rows, heads, top_k, scale, c, max_keys, scratch, out, nullptr, stream,
                              row_kv);
}

void sdsa_attend_q8_1(const float* q, int64_t ld_q, const int32_t* pos, const int32_t* sel, int rows, int heads, int top_k,
                      float scale, const SdsaCache& c, int64_t max_keys, void* scratch, void* out_q8, void* stream,
                      const uint8_t* const* row_kv) {
    launch_sdsa_attend<true>(q, ld_q, pos, sel, rows, heads, top_k, scale, c, max_keys, scratch, nullptr,
                             static_cast<bk::Q81Fm*>(out_q8), stream, row_kv);
}

}  // namespace basalt::models::mistral5
