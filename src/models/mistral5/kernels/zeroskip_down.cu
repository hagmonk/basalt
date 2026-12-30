// src/models/mistral5/kernels/zeroskip_down.cu - Single-copy neuron-major MXFP4 zero-skipping routed-expert
// kernels for Clamped-ReLU^2 MoE experts (n_latent = 768, n_ff_exp = 4096 at TP=1 or 2048 at TP=2).
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"
#include "q8_1_put.cuh"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

constexpr int kLat = 768;

template <int Nff>
__host__ __device__ constexpr size_t mx_codes() { return (size_t) Nff * kLat / 2; }

template <int Nff>
__host__ __device__ constexpr size_t mx_bytes() { return mx_codes<Nff>() + (size_t) Nff / 32 * kLat; }

__device__ __forceinline__ float e8m0_scale_dev(uint8_t e) {
    return e == 0 ? ldexpf(1.0f, -127) : __uint_as_float(((uint32_t) e) << 23);
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 %s: %s", what, cudaGetErrorString(e));
}

// Keep each K32 scale on its original output channel. Pair channels 16 apart so a warp
// can read 256 outputs of a single active neuron and prefill can reuse both nibbles.
template <int Nff>
__global__ void pack_mx4(const unsigned long long* blobs, size_t off, uint8_t* tmp) {
    constexpr size_t kMxCodes = mx_codes<Nff>();
    constexpr size_t kMxBytes = mx_bytes<Nff>();
    const int b = blockIdx.x, tile = blockIdx.y, expert = blockIdx.z;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(blobs[expert]) + off;
    uint8_t* dst = tmp + expert * kMxBytes;
    __shared__ uint8_t rows[128][20];
    const int t = threadIdx.x;
    for (int i = t; i < 128 * 17; i += blockDim.x) {
        const int r = i / 17, c = i % 17;
        rows[r][c] = src[((tile * 128 + r) * (Nff / 32) + b) * 17 + c];
    }
    __syncthreads();
    if (t < 128) dst[kMxCodes + b * kLat + tile * 128 + t] = rows[t][0];
#pragma unroll
    for (int i = t; i < 64 * 16; i += 256) {
        const int p = i % 64, c = i / 64;
        const int r = p + (p / 16) * 16;
        const unsigned a = rows[r][1 + c], h = rows[r + 16][1 + c];
        uint8_t* q = dst + (32 * b + c) * (kLat / 2) + tile * 64 + p;
        q[0] = (a & 15) | (h << 4);
        q[16 * (kLat / 2)] = (a >> 4) | (h & 240);
    }
}

template <int Nff>
__global__ void store_mx4(const unsigned long long* blobs, size_t off, const uint8_t* tmp) {
    constexpr size_t kMxBytes = mx_bytes<Nff>();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int) (kMxBytes / sizeof(uint4))) {
        auto dst = reinterpret_cast<uint4*>(blobs[blockIdx.y] + off);
        dst[i] = reinterpret_cast<const uint4*>(tmp + blockIdx.y * kMxBytes)[i];
    }
}

template <int Nff, bool SPLIT_K2 = false>
__global__ void __launch_bounds__(512)
relu2_compact_groups_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                            const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                            float cap, float* __restrict__ h_compact,
                                            uint16_t* __restrict__ active_ids, int32_t* __restrict__ active_cnt,
                                            int np_stride = 0) {
    kernels::pdl_wait();
    const int g = (int) blockIdx.x;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int ne = e1 - e0;
    if (ne <= 0) {
        if (threadIdx.x == 0) active_cnt[g] = 0;
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;
    const float inv_cap = 1.0f / cap;
    float* h_base = h_compact + (size_t) e0 * Nff;
    uint16_t* ids_g = active_ids + (size_t) g * Nff;

    __shared__ int woff[16];
    __shared__ int total_cnt;
    if (tid == 0) total_cnt = 0;
    __syncthreads();

    for (int base_j = 0; base_j < Nff; base_j += 512) {
        const int j = base_j + tid;
        const bool hi = j >= (Nff / 2);
        const int c = hi ? (j - Nff / 2) : j;
        const float* src = hi ? up : gate;

        bool any_pos = false;
        float hv_small[6];
        auto load_u = [&](int el) -> float {
            const size_t idx = (size_t) (e0 + el) * (Nff / 2) + c;
            if constexpr (SPLIT_K2) return src[idx] + src[idx + (size_t) np_stride * (Nff / 2)];
            else return src[idx];
        };
        if (ne <= 6) {
#pragma unroll
            for (int el = 0; el < 6; ++el) {
                if (el < ne) {
                    const float u = load_u(el);
                    if (u > 0.0f) {
                        const float t = cap * tanhf(u * inv_cap);
                        hv_small[el] = t * t;
                        any_pos = true;
                    } else {
                        hv_small[el] = 0.0f;
                    }
                }
            }
        } else {
            for (int el = 0; el < ne; ++el) {
                if (load_u(el) > 0.0f) {
                    any_pos = true;
                    break;
                }
            }
        }

        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, any_pos);
        if (lane == 0) woff[warp] = __popc(mask);
        __syncthreads();
        if (warp == 0) {
            int wc = lane < 16 ? woff[lane] : 0;
            int sum = wc;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                const int t = __shfl_up_sync(0xFFFFFFFFu, sum, o);
                if (lane >= o) sum += t;
            }
            const int base = total_cnt;
            if (lane < 16) woff[lane] = base + sum - wc;
            if (lane == 15) total_cnt = base + sum;
        }
        __syncthreads();

        if (any_pos) {
            const int slot = woff[warp] + __popc(mask & lane_mask);
            ids_g[slot] = (uint16_t) j;
            float* dst = h_base + (size_t) slot * ne;
            if (ne <= 6) {
#pragma unroll
                for (int el = 0; el < 6; ++el)
                    if (el < ne) dst[el] = hv_small[el];
            } else {
                for (int el = 0; el < ne; ++el) {
                    const float u = load_u(el);
                    if (u > 0.0f) {
                        const float t = cap * tanhf(u * inv_cap);
                        dst[el] = t * t;
                    } else {
                        dst[el] = 0.0f;
                    }
                }
            }
        }
    }
    if (tid == 0) active_cnt[g] = total_cnt;
}

template <int Nff>
__device__ __forceinline__ void load_row8_mx4(const void* wt_void, int j, int ob, int blk, int lane, int widx,
                                              float& w0, float& w1, float& w2, float& w3,
                                              float& w4, float& w5, float& w6, float& w7) {
    constexpr size_t kMxCodes = mx_codes<Nff>();
    const auto* p = static_cast<const uint8_t*>(wt_void);
    const uint32_t qw = __ldcs(reinterpret_cast<const uint32_t*>(p + j * (kLat / 2) + ob * 128) + lane);
    const auto* sc = p + kMxCodes + (j >> 5) * kLat + blk * 32 + widx * 4;
    const uint32_t sl = __ldg(reinterpret_cast<const uint32_t*>(sc));
    const uint32_t sh = __ldg(reinterpret_cast<const uint32_t*>(sc + 16));
    // Match the W4A8 prefill treatment of reserved UE8M0 bytes (255 -> 0).
    const uint32_t lo = sl & ~__vcmpeq4(sl, 0xffffffffu);
    const uint32_t hi = sh & ~__vcmpeq4(sh, 0xffffffffu);
    float a[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h = __nv_cvt_fp4x2_to_halfraw2((uint8_t) (qw >> (8 * i)), __NV_E2M1);
        const float2 v = __half22float2(h);
        a[i] = v.x * e8m0_scale_dev((uint8_t) (lo >> (8 * i)));
        a[i + 4] = v.y * e8m0_scale_dev((uint8_t) (hi >> (8 * i)));
    }
    w0 = a[0]; w1 = a[1]; w2 = a[2]; w3 = a[3];
    w4 = a[4]; w5 = a[5]; w6 = a[6]; w7 = a[7];
}

template <int Nff>
__global__ void __launch_bounds__(256)
zeroskip_wdown_mx4_kernel(const unsigned long long* __restrict__ grp_wt_ptr,
                          const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                          const int32_t* __restrict__ ent_dst,
                          const float* __restrict__ h_compact,
                          const uint16_t* __restrict__ active_ids, const int32_t* __restrict__ active_cnt,
                          float* __restrict__ out) {
    kernels::pdl_wait();
    const int g = (int) blockIdx.x;
    if (g >= *n_groups) return;
    const int ob = (int) blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_local = lane >> 2;
    const int blk = ob * 8 + blk_local;
    const int widx = lane & 3;
    const int r_lo_local = blk_local * 32 + widx * 4;
    const int r_hi_local = r_lo_local + 16;

    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int ne = e1 - e0;
    const int cnt = active_cnt[g];
    const void* wt = reinterpret_cast<const void*>(grp_wt_ptr[g]);
    const uint16_t* ids_g = active_ids + (size_t) g * Nff;
    const float* h_base = h_compact + (size_t) e0 * Nff;

    __shared__ float smem[8][256];

    auto reduce_and_store = [&](int dst_row, float a0, float a1, float a2, float a3,
                                float a4, float a5, float a6, float a7) {
        smem[warp][r_lo_local + 0] = a0; smem[warp][r_lo_local + 1] = a1;
        smem[warp][r_lo_local + 2] = a2; smem[warp][r_lo_local + 3] = a3;
        smem[warp][r_hi_local + 0] = a4; smem[warp][r_hi_local + 1] = a5;
        smem[warp][r_hi_local + 2] = a6; smem[warp][r_hi_local + 3] = a7;
        __syncthreads();
        const int c = threadIdx.x;
        const float sum = smem[0][c] + smem[1][c] + smem[2][c] + smem[3][c]
                        + smem[4][c] + smem[5][c] + smem[6][c] + smem[7][c];
        out[(size_t) dst_row * kLat + ob * 256 + c] = sum;
        __syncthreads();
    };

    if (ne == 1) {
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        for (int idx = warp; idx < cnt; idx += 8) {
            const int j = (int) __ldg(&ids_g[idx]);
            const float hv = __ldg(&h_base[idx]);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            load_row8_mx4<Nff>(wt, j, ob, blk, lane, widx, w0, w1, w2, w3, w4, w5, w6, w7);
            a0 = fmaf(hv, w0, a0); a1 = fmaf(hv, w1, a1); a2 = fmaf(hv, w2, a2); a3 = fmaf(hv, w3, a3);
            a4 = fmaf(hv, w4, a4); a5 = fmaf(hv, w5, a5); a6 = fmaf(hv, w6, a6); a7 = fmaf(hv, w7, a7);
        }
        reduce_and_store(ent_dst[e0], a0, a1, a2, a3, a4, a5, a6, a7);
    } else {
        for (int eb = 0; eb < ne; eb += 2) {
            const bool has1 = (eb + 1) < ne;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
            float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
            for (int idx = warp; idx < cnt; idx += 8) {
                const float* hs = h_base + (size_t) idx * ne + eb;
                const float h0 = __ldg(&hs[0]);
                const float h1 = has1 ? __ldg(&hs[1]) : 0.0f;
                if (h0 == 0.0f && h1 == 0.0f) continue;
                const int j = (int) __ldg(&ids_g[idx]);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                load_row8_mx4<Nff>(wt, j, ob, blk, lane, widx, w0, w1, w2, w3, w4, w5, w6, w7);
                a0 = fmaf(h0, w0, a0); a1 = fmaf(h0, w1, a1); a2 = fmaf(h0, w2, a2); a3 = fmaf(h0, w3, a3);
                a4 = fmaf(h0, w4, a4); a5 = fmaf(h0, w5, a5); a6 = fmaf(h0, w6, a6); a7 = fmaf(h0, w7, a7);
                if (has1) {
                    b0 = fmaf(h1, w0, b0); b1 = fmaf(h1, w1, b1); b2 = fmaf(h1, w2, b2); b3 = fmaf(h1, w3, b3);
                    b4 = fmaf(h1, w4, b4); b5 = fmaf(h1, w5, b5); b6 = fmaf(h1, w6, b6); b7 = fmaf(h1, w7, b7);
                }
            }
            reduce_and_store(ent_dst[e0 + eb], a0, a1, a2, a3, a4, a5, a6, a7);
            if (has1) reduce_and_store(ent_dst[e0 + eb + 1], b0, b1, b2, b3, b4, b5, b6, b7);
        }
    }
}

template <int Nff, int MAX_NE>
__global__ void __launch_bounds__(256)
a37_split_k(const unsigned long long* __restrict__ grp_wt_ptr,
            const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
            const int32_t* __restrict__ ent_dst,
            const float* __restrict__ h_compact,
            const uint16_t* __restrict__ active_ids, const int32_t* __restrict__ active_cnt,
            float* __restrict__ out) {
    constexpr size_t kMxCodes = mx_codes<Nff>();
    kernels::pdl_wait();
    const int g = (int) blockIdx.x;
    if (g >= *n_groups) return;
    const int ob = (int) blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_local = lane >> 2;
    const int blk = ob * 8 + blk_local;
    const int widx = lane & 3;
    const int r_lo_local = blk_local * 32 + widx * 4;
    const int r_hi_local = r_lo_local + 16;

    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int ne = e1 - e0;
    const int cnt = active_cnt[g];
    const void* wt = reinterpret_cast<const void*>(grp_wt_ptr[g]);
    const uint16_t* ids_g = active_ids + (size_t) g * Nff;
    const float* h_base = h_compact + (size_t) e0 * Nff;

    __shared__ float smem[8][256];

    auto reduce_and_store = [&](int dst_row, float a0, float a1, float a2, float a3,
                                float a4, float a5, float a6, float a7) {
        smem[warp][r_lo_local + 0] = a0; smem[warp][r_lo_local + 1] = a1;
        smem[warp][r_lo_local + 2] = a2; smem[warp][r_lo_local + 3] = a3;
        smem[warp][r_hi_local + 0] = a4; smem[warp][r_hi_local + 1] = a5;
        smem[warp][r_hi_local + 2] = a6; smem[warp][r_hi_local + 3] = a7;
        __syncthreads();
        const int c = threadIdx.x;
        const float sum = smem[0][c] + smem[1][c] + smem[2][c] + smem[3][c]
                        + smem[4][c] + smem[5][c] + smem[6][c] + smem[7][c];
        out[((size_t) dst_row * 4 + blockIdx.z) * kLat + ob * 256 + c] = sum;
        __syncthreads();
    };

    const auto* wp8 = static_cast<const uint8_t*>(wt);
    auto unpack_and_fma = [&](uint32_t qw, uint32_t sl, uint32_t sh, float hv,
                              float& r0, float& r1, float& r2, float& r3,
                              float& r4, float& r5, float& r6, float& r7) {
        const uint32_t lo = sl & ~__vcmpeq4(sl, 0xffffffffu);
        const uint32_t hi = sh & ~__vcmpeq4(sh, 0xffffffffu);
        float a[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 h = __nv_cvt_fp4x2_to_halfraw2((uint8_t) (qw >> (8 * i)), __NV_E2M1);
            const float2 v = __half22float2(h);
            a[i] = v.x * e8m0_scale_dev((uint8_t) (lo >> (8 * i)));
            a[i + 4] = v.y * e8m0_scale_dev((uint8_t) (hi >> (8 * i)));
        }
        r0 = fmaf(hv, a[0], r0); r1 = fmaf(hv, a[1], r1); r2 = fmaf(hv, a[2], r2); r3 = fmaf(hv, a[3], r3);
        r4 = fmaf(hv, a[4], r4); r5 = fmaf(hv, a[5], r5); r6 = fmaf(hv, a[6], r6); r7 = fmaf(hv, a[7], r7);
    };

    if (ne == 1) {
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        const int idx0 = warp + blockIdx.z * 8;
        int idx = idx0;
        // 2-wide software-pipelined prefetch: overlaps 2 DRAM fetches of W_down per warp!
        for (; idx + 32 < cnt; idx += 64) {
            const int j0 = (int) __ldg(&ids_g[idx]);
            const int j1 = (int) __ldg(&ids_g[idx + 32]);
            const float h0 = __ldg(&h_base[idx]);
            const float h1 = __ldg(&h_base[idx + 32]);
            const uint32_t qw0 = __ldcs(reinterpret_cast<const uint32_t*>(wp8 + j0 * (kLat / 2) + ob * 128) + lane);
            const uint32_t qw1 = __ldcs(reinterpret_cast<const uint32_t*>(wp8 + j1 * (kLat / 2) + ob * 128) + lane);
            const auto* sc0 = wp8 + kMxCodes + (j0 >> 5) * kLat + blk * 32 + widx * 4;
            const auto* sc1 = wp8 + kMxCodes + (j1 >> 5) * kLat + blk * 32 + widx * 4;
            const uint32_t sl0 = __ldg(reinterpret_cast<const uint32_t*>(sc0));
            const uint32_t sh0 = __ldg(reinterpret_cast<const uint32_t*>(sc0 + 16));
            const uint32_t sl1 = __ldg(reinterpret_cast<const uint32_t*>(sc1));
            const uint32_t sh1 = __ldg(reinterpret_cast<const uint32_t*>(sc1 + 16));
            unpack_and_fma(qw0, sl0, sh0, h0, a0, a1, a2, a3, a4, a5, a6, a7);
            unpack_and_fma(qw1, sl1, sh1, h1, a0, a1, a2, a3, a4, a5, a6, a7);
        }
        if (idx < cnt) {
            const int j = (int) __ldg(&ids_g[idx]);
            const float hv = __ldg(&h_base[idx]);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            load_row8_mx4<Nff>(wt, j, ob, blk, lane, widx, w0, w1, w2, w3, w4, w5, w6, w7);
            a0 = fmaf(hv, w0, a0); a1 = fmaf(hv, w1, a1); a2 = fmaf(hv, w2, a2); a3 = fmaf(hv, w3, a3);
            a4 = fmaf(hv, w4, a4); a5 = fmaf(hv, w5, a5); a6 = fmaf(hv, w6, a6); a7 = fmaf(hv, w7, a7);
        }
        reduce_and_store(ent_dst[e0], a0, a1, a2, a3, a4, a5, a6, a7);
    } else if (ne == 2) {
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
        int idx = warp + blockIdx.z * 8;
        for (; idx + 32 < cnt; idx += 64) {
            const int j0 = (int) __ldg(&ids_g[idx]);
            const int j1 = (int) __ldg(&ids_g[idx + 32]);
            const float2 h0 = __ldg(reinterpret_cast<const float2*>(h_base + (size_t) idx * 2));
            const float2 h1 = __ldg(reinterpret_cast<const float2*>(h_base + (size_t) (idx + 32) * 2));
            const uint32_t qw0 = __ldcs(reinterpret_cast<const uint32_t*>(wp8 + j0 * (kLat / 2) + ob * 128) + lane);
            const uint32_t qw1 = __ldcs(reinterpret_cast<const uint32_t*>(wp8 + j1 * (kLat / 2) + ob * 128) + lane);
            const auto* sc0 = wp8 + kMxCodes + (j0 >> 5) * kLat + blk * 32 + widx * 4;
            const auto* sc1 = wp8 + kMxCodes + (j1 >> 5) * kLat + blk * 32 + widx * 4;
            const uint32_t sl0 = __ldg(reinterpret_cast<const uint32_t*>(sc0));
            const uint32_t sh0 = __ldg(reinterpret_cast<const uint32_t*>(sc0 + 16));
            const uint32_t sl1 = __ldg(reinterpret_cast<const uint32_t*>(sc1));
            const uint32_t sh1 = __ldg(reinterpret_cast<const uint32_t*>(sc1 + 16));
            auto step2 = [&](uint32_t qw, uint32_t sl, uint32_t sh, float2 h) {
                const uint32_t lo = sl & ~__vcmpeq4(sl, 0xffffffffu);
                const uint32_t hi = sh & ~__vcmpeq4(sh, 0xffffffffu);
                float w[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const __half2 hp = __nv_cvt_fp4x2_to_halfraw2((uint8_t) (qw >> (8 * i)), __NV_E2M1);
                    const float2 v = __half22float2(hp);
                    w[i] = v.x * e8m0_scale_dev((uint8_t) (lo >> (8 * i)));
                    w[i + 4] = v.y * e8m0_scale_dev((uint8_t) (hi >> (8 * i)));
                }
                a0 = fmaf(h.x, w[0], a0); a1 = fmaf(h.x, w[1], a1); a2 = fmaf(h.x, w[2], a2); a3 = fmaf(h.x, w[3], a3);
                a4 = fmaf(h.x, w[4], a4); a5 = fmaf(h.x, w[5], a5); a6 = fmaf(h.x, w[6], a6); a7 = fmaf(h.x, w[7], a7);
                b0 = fmaf(h.y, w[0], b0); b1 = fmaf(h.y, w[1], b1); b2 = fmaf(h.y, w[2], b2); b3 = fmaf(h.y, w[3], b3);
                b4 = fmaf(h.y, w[4], b4); b5 = fmaf(h.y, w[5], b5); b6 = fmaf(h.y, w[6], b6); b7 = fmaf(h.y, w[7], b7);
            };
            step2(qw0, sl0, sh0, h0);
            step2(qw1, sl1, sh1, h1);
        }
        if (idx < cnt) {
            const float2 h = __ldg(reinterpret_cast<const float2*>(h_base + (size_t) idx * 2));
            const int j = (int) __ldg(&ids_g[idx]);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            load_row8_mx4<Nff>(wt, j, ob, blk, lane, widx, w0, w1, w2, w3, w4, w5, w6, w7);
            a0 = fmaf(h.x, w0, a0); a1 = fmaf(h.x, w1, a1); a2 = fmaf(h.x, w2, a2); a3 = fmaf(h.x, w3, a3);
            a4 = fmaf(h.x, w4, a4); a5 = fmaf(h.x, w5, a5); a6 = fmaf(h.x, w6, a6); a7 = fmaf(h.x, w7, a7);
            b0 = fmaf(h.y, w0, b0); b1 = fmaf(h.y, w1, b1); b2 = fmaf(h.y, w2, b2); b3 = fmaf(h.y, w3, b3);
            b4 = fmaf(h.y, w4, b4); b5 = fmaf(h.y, w5, b5); b6 = fmaf(h.y, w6, b6); b7 = fmaf(h.y, w7, b7);
        }
        reduce_and_store(ent_dst[e0 + 0], a0, a1, a2, a3, a4, a5, a6, a7);
        reduce_and_store(ent_dst[e0 + 1], b0, b1, b2, b3, b4, b5, b6, b7);
    } else if (ne <= 4) {
        // 2..4 tokens sharing one expert: read W_down ONCE across all ne tokens (bit-exact!).
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
        const bool has2 = ne > 2, has3 = ne > 3;
        for (int idx = warp + blockIdx.z * 8; idx < cnt; idx += 32) {
            const float* hs = h_base + (size_t) idx * ne;
            const float h0 = __ldg(&hs[0]);
            const float h1 = __ldg(&hs[1]);
            const float h2 = has2 ? __ldg(&hs[2]) : 0.0f;
            const float h3 = has3 ? __ldg(&hs[3]) : 0.0f;
            const int j = (int) __ldg(&ids_g[idx]);
            float w0, w1, w2, w3, w4, w5, w6, w7;
            load_row8_mx4<Nff>(wt, j, ob, blk, lane, widx, w0, w1, w2, w3, w4, w5, w6, w7);
            a0 = fmaf(h0, w0, a0); a1 = fmaf(h0, w1, a1); a2 = fmaf(h0, w2, a2); a3 = fmaf(h0, w3, a3);
            a4 = fmaf(h0, w4, a4); a5 = fmaf(h0, w5, a5); a6 = fmaf(h0, w6, a6); a7 = fmaf(h0, w7, a7);
            b0 = fmaf(h1, w0, b0); b1 = fmaf(h1, w1, b1); b2 = fmaf(h1, w2, b2); b3 = fmaf(h1, w3, b3);
            b4 = fmaf(h1, w4, b4); b5 = fmaf(h1, w5, b5); b6 = fmaf(h1, w6, b6); b7 = fmaf(h1, w7, b7);
            if (has2) {
                c0 = fmaf(h2, w0, c0); c1 = fmaf(h2, w1, c1); c2 = fmaf(h2, w2, c2); c3 = fmaf(h2, w3, c3);
                c4 = fmaf(h2, w4, c4); c5 = fmaf(h2, w5, c5); c6 = fmaf(h2, w6, c6); c7 = fmaf(h2, w7, c7);
            }
            if (has3) {
                d0 = fmaf(h3, w0, d0); d1 = fmaf(h3, w1, d1); d2 = fmaf(h3, w2, d2); d3 = fmaf(h3, w3, d3);
                d4 = fmaf(h3, w4, d4); d5 = fmaf(h3, w5, d5); d6 = fmaf(h3, w6, d6); d7 = fmaf(h3, w7, d7);
            }
        }
        reduce_and_store(ent_dst[e0 + 0], a0, a1, a2, a3, a4, a5, a6, a7);
        reduce_and_store(ent_dst[e0 + 1], b0, b1, b2, b3, b4, b5, b6, b7);
        if (has2) reduce_and_store(ent_dst[e0 + 2], c0, c1, c2, c3, c4, c5, c6, c7);
        if (has3) reduce_and_store(ent_dst[e0 + 3], d0, d1, d2, d3, d4, d5, d6, d7);
    } else if (MAX_NE >= 6 && ne <= 6) {
        // 5..6 tokens sharing one expert: single-pass W_down read unpacking 2 weights at a time (eliminates 2-pass DRAM re-read).
        float a[6][8] = {};
        const bool has5 = ne > 5;
        for (int idx = warp + blockIdx.z * 8; idx < cnt; idx += 32) {
            const float* hs = h_base + (size_t) idx * ne;
            const float h0 = __ldg(&hs[0]), h1 = __ldg(&hs[1]), h2 = __ldg(&hs[2]);
            const float h3 = __ldg(&hs[3]), h4 = __ldg(&hs[4]), h5 = has5 ? __ldg(&hs[5]) : 0.f;
            const int j = (int) __ldg(&ids_g[idx]);
            const uint32_t qw = __ldcs(reinterpret_cast<const uint32_t*>(wp8 + j * (kLat / 2) + ob * 128) + lane);
            const auto* sc = wp8 + kMxCodes + (j >> 5) * kLat + blk * 32 + widx * 4;
            const uint32_t sl = __ldg(reinterpret_cast<const uint32_t*>(sc));
            const uint32_t sh = __ldg(reinterpret_cast<const uint32_t*>(sc + 16));
            const uint32_t lo = sl & ~__vcmpeq4(sl, 0xffffffffu);
            const uint32_t hi = sh & ~__vcmpeq4(sh, 0xffffffffu);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 hp = __nv_cvt_fp4x2_to_halfraw2((uint8_t) (qw >> (8 * i)), __NV_E2M1);
                const float2 v = __half22float2(hp);
                const float wl = v.x * e8m0_scale_dev((uint8_t) (lo >> (8 * i)));
                const float wh = v.y * e8m0_scale_dev((uint8_t) (hi >> (8 * i)));
                a[0][i] = fmaf(h0, wl, a[0][i]); a[0][i + 4] = fmaf(h0, wh, a[0][i + 4]);
                a[1][i] = fmaf(h1, wl, a[1][i]); a[1][i + 4] = fmaf(h1, wh, a[1][i + 4]);
                a[2][i] = fmaf(h2, wl, a[2][i]); a[2][i + 4] = fmaf(h2, wh, a[2][i + 4]);
                a[3][i] = fmaf(h3, wl, a[3][i]); a[3][i + 4] = fmaf(h3, wh, a[3][i + 4]);
                a[4][i] = fmaf(h4, wl, a[4][i]); a[4][i + 4] = fmaf(h4, wh, a[4][i + 4]);
                if (has5) { a[5][i] = fmaf(h5, wl, a[5][i]); a[5][i + 4] = fmaf(h5, wh, a[5][i + 4]); }
            }
        }
        reduce_and_store(ent_dst[e0 + 0], a[0][0], a[0][1], a[0][2], a[0][3], a[0][4], a[0][5], a[0][6], a[0][7]);
        reduce_and_store(ent_dst[e0 + 1], a[1][0], a[1][1], a[1][2], a[1][3], a[1][4], a[1][5], a[1][6], a[1][7]);
        reduce_and_store(ent_dst[e0 + 2], a[2][0], a[2][1], a[2][2], a[2][3], a[2][4], a[2][5], a[2][6], a[2][7]);
        reduce_and_store(ent_dst[e0 + 3], a[3][0], a[3][1], a[3][2], a[3][3], a[3][4], a[3][5], a[3][6], a[3][7]);
        reduce_and_store(ent_dst[e0 + 4], a[4][0], a[4][1], a[4][2], a[4][3], a[4][4], a[4][5], a[4][6], a[4][7]);
        if (has5) reduce_and_store(ent_dst[e0 + 5], a[5][0], a[5][1], a[5][2], a[5][3], a[5][4], a[5][5], a[5][6], a[5][7]);
    } else {
        for (int eb = 0; eb < ne; eb += 4) {
            const bool has1 = (eb + 1) < ne, has2 = (eb + 2) < ne, has3 = (eb + 3) < ne;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
            float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
            float c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
            for (int idx = warp + blockIdx.z * 8; idx < cnt; idx += 32) {
                const float* hs = h_base + (size_t) idx * ne + eb;
                const float h0 = __ldg(&hs[0]);
                const float h1 = has1 ? __ldg(&hs[1]) : 0.0f;
                const float h2 = has2 ? __ldg(&hs[2]) : 0.0f;
                const float h3 = has3 ? __ldg(&hs[3]) : 0.0f;
                if (h0 == 0.0f && h1 == 0.0f && h2 == 0.0f && h3 == 0.0f) continue;
                const int j = (int) __ldg(&ids_g[idx]);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                load_row8_mx4<Nff>(wt, j, ob, blk, lane, widx, w0, w1, w2, w3, w4, w5, w6, w7);
                a0 = fmaf(h0, w0, a0); a1 = fmaf(h0, w1, a1); a2 = fmaf(h0, w2, a2); a3 = fmaf(h0, w3, a3);
                a4 = fmaf(h0, w4, a4); a5 = fmaf(h0, w5, a5); a6 = fmaf(h0, w6, a6); a7 = fmaf(h0, w7, a7);
                if (has1) {
                    b0 = fmaf(h1, w0, b0); b1 = fmaf(h1, w1, b1); b2 = fmaf(h1, w2, b2); b3 = fmaf(h1, w3, b3);
                    b4 = fmaf(h1, w4, b4); b5 = fmaf(h1, w5, b5); b6 = fmaf(h1, w6, b6); b7 = fmaf(h1, w7, b7);
                }
                if (has2) {
                    c0 = fmaf(h2, w0, c0); c1 = fmaf(h2, w1, c1); c2 = fmaf(h2, w2, c2); c3 = fmaf(h2, w3, c3);
                    c4 = fmaf(h2, w4, c4); c5 = fmaf(h2, w5, c5); c6 = fmaf(h2, w6, c6); c7 = fmaf(h2, w7, c7);
                }
                if (has3) {
                    d0 = fmaf(h3, w0, d0); d1 = fmaf(h3, w1, d1); d2 = fmaf(h3, w2, d2); d3 = fmaf(h3, w3, d3);
                    d4 = fmaf(h3, w4, d4); d5 = fmaf(h3, w5, d5); d6 = fmaf(h3, w6, d6); d7 = fmaf(h3, w7, d7);
                }
            }
            reduce_and_store(ent_dst[e0 + eb + 0], a0, a1, a2, a3, a4, a5, a6, a7);
            if (has1) reduce_and_store(ent_dst[e0 + eb + 1], b0, b1, b2, b3, b4, b5, b6, b7);
            if (has2) reduce_and_store(ent_dst[e0 + eb + 2], c0, c1, c2, c3, c4, c5, c6, c7);
            if (has3) reduce_and_store(ent_dst[e0 + eb + 3], d0, d1, d2, d3, d4, d5, d6, d7);
        }
    }
    kernels::pdl_launch_dependents();
}

__global__ void a37_join_k(const float* partial, float* out) {
    kernels::pdl_wait();
    const int e = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
    float val = partial[e * 4 * kLat + c];
    for (int i = 1; i < 4; i++) val += partial[(e * 4 + i) * kLat + c];
    out[e * kLat + c] = val;
    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(256)
a37_join_combine_q8_kernel(const float* __restrict__ partial, const float* __restrict__ rw, int k,
                           const float* __restrict__ norm, float eps, Q81* __restrict__ out_q8) {
    const int r = blockIdx.x, tid = threadIdx.x;
    float nrm[3];
#pragma unroll
    for (int m = 0; m < 3; ++m) nrm[m] = __ldg(&norm[m * 256 + tid]);
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    constexpr int kMaxK = 16;
    float wj[kMaxK];
#pragma unroll
    for (int j = 0; j < kMaxK; ++j) wj[j] = j < k ? rw[(size_t) r * k + j] : 0.f;
    float vals[3];
    float ss = 0.f;
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        const int c = m * 256 + tid;
        float v = 0.f;
        for (int j = 0; j < k; ++j) {
            const size_t e = (size_t) r * k + j;
            const float p0 = partial[(e * 4 + 0) * kLat + c];
            const float p1 = partial[(e * 4 + 1) * kLat + c];
            const float p2 = partial[(e * 4 + 2) * kLat + c];
            const float p3 = partial[(e * 4 + 3) * kLat + c];
            v += wj[j] * ((p0 + p1) + (p2 + p3));
        }
        vals[m] = v;
        ss += v * v;
    }
    __shared__ float part[8];
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
        for (int w = 0; w < 8; ++w) t += part[w];
        part[0] = 1.0f / sqrtf(t / (float) kLat + eps);
    }
    __syncthreads();
    const float inv = part[0];
    Q81* oq = out_q8 + (size_t) r * (kLat / 32);
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        const int c = m * 256 + tid;
        q8_1_put(vals[m] * inv * nrm[m], oq, c);
    }
}

__global__ void __launch_bounds__(256)
a37_join_sum_kernel(const float* __restrict__ partial, const float* __restrict__ rw, int k,
                    float* __restrict__ out_sum) {
    kernels::pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x;
    constexpr int kMaxK = 16;
    float wj[kMaxK];
#pragma unroll
    for (int j = 0; j < kMaxK; ++j) wj[j] = j < k ? rw[(size_t) r * k + j] : 0.f;
    float* dst = out_sum + (size_t) r * kLat;
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        const int c = m * 256 + tid;
        float v = 0.f;
        for (int j = 0; j < k; ++j) {
            const size_t e = (size_t) r * k + j;
            const float p0 = partial[(e * 4 + 0) * kLat + c];
            const float p1 = partial[(e * 4 + 1) * kLat + c];
            const float p2 = partial[(e * 4 + 2) * kLat + c];
            const float p3 = partial[(e * 4 + 3) * kLat + c];
            v += wj[j] * ((p0 + p1) + (p2 + p3));
        }
        dst[c] = v;
    }
    kernels::pdl_launch_dependents();
}

template <int Nff>
void repack_mx4_down_impl(const unsigned long long* blobs, int count, size_t off, void* stream) {
    constexpr int batch = 16;
    constexpr size_t kMxBytes = mx_bytes<Nff>();
    auto s = static_cast<cudaStream_t>(stream);
    uint8_t* tmp = nullptr;
    cudaError_t status = cudaMalloc(&tmp, batch * kMxBytes);
    if (status != cudaSuccess) basalt::throw_runtime("%s", cudaGetErrorString(status));
    for (int i = 0; i < count && status == cudaSuccess; i += batch) {
        const int n = count - i < batch ? count - i : batch;
        pack_mx4<Nff><<<dim3(Nff / 32, kLat / 128, n), 256, 0, s>>>(blobs + i, off, tmp);
        status = cudaGetLastError();
        if (status != cudaSuccess) break;
        store_mx4<Nff><<<dim3((unsigned) ((kMxBytes / 16 + 255) / 256), n), 256, 0, s>>>(blobs + i, off, tmp);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) status = cudaStreamSynchronize(s);
    const auto freed = cudaFree(tmp);
    if (status == cudaSuccess) status = freed;
    if (status != cudaSuccess) basalt::throw_runtime("%s", cudaGetErrorString(status));
}

template <int Nff>
__global__ void pack_mx4_up_kernel(const unsigned long long* blobs, size_t off, uint8_t* tmp) {
    constexpr size_t kMxCodes = mx_codes<Nff>();
    constexpr size_t kMxBytes = mx_bytes<Nff>();
    const int b = blockIdx.x, tile = blockIdx.y, expert = blockIdx.z;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(blobs[expert]) + off;
    uint8_t* dst = tmp + (size_t) expert * kMxBytes;
    __shared__ uint8_t rows[128][20];
    const int t = threadIdx.x;
    for (int i = t; i < 128 * 17; i += blockDim.x) {
        const int r = i / 17, c = i % 17;
        rows[r][c] = src[((tile * 128 + r) * (kLat / 32) + b) * 17 + c];
    }
    __syncthreads();
    if (t < 128) dst[kMxCodes + (size_t) tile * ((kLat / 32) * 128) + (size_t) b * 128 + t] = rows[t][0];
#pragma unroll
    for (int i = t; i < 64 * 16; i += 256) {
        const int p = i & 63, c = i >> 6;
        const int r = p + (p >> 4) * 16;
        const unsigned a = rows[r][1 + c], h = rows[r + 16][1 + c];
        uint8_t* q = dst + (size_t) tile * (kLat * 64) + (size_t) (32 * b + c) * 64 + p;
        q[0] = (uint8_t) ((a & 15u) | (h << 4));
        q[16 * 64] = (uint8_t) ((a >> 4) | (h & 240u));
    }
}

template <int Nff>
void repack_mx4_up_impl(const unsigned long long* blobs, int count, size_t off, void* stream) {
    constexpr int batch = 16;
    constexpr size_t kMxBytes = mx_bytes<Nff>();
    auto s = static_cast<cudaStream_t>(stream);
    uint8_t* tmp = nullptr;
    cudaError_t status = cudaMalloc(&tmp, batch * kMxBytes);
    if (status != cudaSuccess) basalt::throw_runtime("%s", cudaGetErrorString(status));
    for (int i = 0; i < count && status == cudaSuccess; i += batch) {
        const int n = count - i < batch ? count - i : batch;
        pack_mx4_up_kernel<Nff><<<dim3(kLat / 32, Nff / 128, n), 256, 0, s>>>(blobs + i, off, tmp);
        status = cudaGetLastError();
        if (status != cudaSuccess) break;
        store_mx4<Nff><<<dim3((unsigned) ((kMxBytes / 16 + 255) / 256), n), 256, 0, s>>>(blobs + i, off, tmp);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) status = cudaStreamSynchronize(s);
    const auto freed = cudaFree(tmp);
    if (status == cudaSuccess) status = freed;
    if (status != cudaSuccess) basalt::throw_runtime("%s", cudaGetErrorString(status));
}

template <int Nff>
void zeroskip_relu2_down_impl(const unsigned long long* grp_wt_ptr, const int32_t* grp_start, const int32_t* n_groups,
                              const int32_t* ent_dst, int cap_groups, int cap_entries, float cap,
                              void* ex_scr, uint16_t* active_ids, int32_t* active_cnt, float* out, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) Nff * sizeof(float);
    const size_t fa = (f + 255) & ~(size_t) 255;
    const float* gate = static_cast<const float*>(ex_scr);
    const float* up = reinterpret_cast<const float*>(static_cast<const uint8_t*>(ex_scr) + fa);
    float* h_compact = reinterpret_cast<float*>(static_cast<uint8_t*>(ex_scr) + 2 * fa);

    kernels::launch_pdl(relu2_compact_groups_kernel<Nff, false>, dim3((unsigned) cap_groups), dim3(512), 0, s,
                        gate, up, grp_start, n_groups, cap, h_compact, active_ids, active_cnt, 0);
    check("relu2_compact_groups");

    kernels::launch_pdl(zeroskip_wdown_mx4_kernel<Nff>, dim3((unsigned) cap_groups, 3), dim3(256), 0, s,
                        grp_wt_ptr, grp_start, n_groups, ent_dst, h_compact, active_ids, active_cnt, out);
    check("zeroskip_wdown");
}

}  // namespace

void repack_mx4_down(const unsigned long long* blobs, int count, size_t off, void* stream, int n_ff_exp) {
    if (n_ff_exp == 4096) return repack_mx4_down_impl<4096>(blobs, count, off, stream);
    if (n_ff_exp == 2048) return repack_mx4_down_impl<2048>(blobs, count, off, stream);
    basalt::throw_runtime("mistral5 repack_mx4_down: unsupported n_ff_exp %d", n_ff_exp);
}

void repack_mx4_up(const unsigned long long* blobs, int count, size_t off, void* stream, int n_ff_exp) {
    if (n_ff_exp == 4096) return repack_mx4_up_impl<4096>(blobs, count, off, stream);
    if (n_ff_exp == 2048) return repack_mx4_up_impl<2048>(blobs, count, off, stream);
    basalt::throw_runtime("mistral5 repack_mx4_up: unsupported n_ff_exp %d", n_ff_exp);
}

void zeroskip_relu2_down(const unsigned long long* grp_wt_ptr, const int32_t* grp_start, const int32_t* n_groups,
                         const int32_t* ent_dst, int cap_groups, int cap_entries, float cap,
                         void* ex_scr, uint16_t* active_ids, int32_t* active_cnt, float* out, void* stream,
                         int n_ff_exp) {
    if (n_ff_exp == 4096)
        return zeroskip_relu2_down_impl<4096>(grp_wt_ptr, grp_start, n_groups, ent_dst, cap_groups, cap_entries, cap,
                                              ex_scr, active_ids, active_cnt, out, stream);
    if (n_ff_exp == 2048)
        return zeroskip_relu2_down_impl<2048>(grp_wt_ptr, grp_start, n_groups, ent_dst, cap_groups, cap_entries, cap,
                                              ex_scr, active_ids, active_cnt, out, stream);
    basalt::throw_runtime("mistral5 zeroskip_relu2_down: unsupported n_ff_exp %d", n_ff_exp);
}

}  // namespace basalt::models::mistral5

#define IQ_DEV_ONLY
#include "kernels/cuda/iq_kernels.cu"

namespace basalt::kernels {
namespace {
template <int Nff>
__global__ void a37_fast_up(const unsigned long long* blobs, const int* gs, const int* ng, const int* tok,
                            const block_q8_1* xq, int np, float* s) {
    constexpr int kHalfBlocks = Nff / 64;
    constexpr int kHalfNff = Nff / 2;
    pdl_wait();
    if ((int) blockIdx.y >= *ng) return;
    const int g = blockIdx.y, b = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first = gs[g], ne = gs[g + 1] - first;
    __shared__ alignas(16) uint8_t sw[8 * 1632];
    __shared__ alignas(16) uint8_t sx[8 * 864];
    const auto* src = reinterpret_cast<const uint8_t*>(blobs[g]) + b * 32 * 408;
    for (int i = threadIdx.x; i < 816; i += 256) { unsigned sa = (unsigned)__cvta_generic_to_shared(sw + 16 * i); asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(src + 16 * i)); }
    mxfp4_cp_async_commit();
    mxfp4_cp_async_wait<0>();
    __syncthreads();
    for (int l0 = 0; l0 < ne; l0 += 8) {
        if (l0 > 0) __syncthreads();
        const int nc = (ne - l0) < 8 ? (ne - l0) : 8;
        for (int i = threadIdx.x; i < nc * 54; i += 256)
            mxfp4_cp_async_ca_16(sx + 16 * i, reinterpret_cast<const uint8_t*>(xq + tok[first + l0 + i / 54] * 24) + 16 * (i % 54));
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();
        for (int lc = 0; lc < nc; lc++) {
            float v[4] = {};
#pragma unroll
            for (int p = 0; p < 2; p++) {
                const int k = p * 16 + lane / 2, iq = (lane & 1) * 2;
                if (k < 24) {
                    const auto x = st_load_q8_half(reinterpret_cast<const block_q8_1*>(sx) + lc * 24 + k, iq);
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        v[j] += mxfp4_apply_q8_half(mxfp4_load_smem(sw + (warp * 4 + j) * 408, k, iq), x);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) v[j] += __shfl_xor_sync(~0u, v[j], 16);
            float a = (lane & 16) ? v[1] : v[0], c = (lane & 16) ? v[3] : v[2];
            a += __shfl_xor_sync(~0u, a, 8);
            c += __shfl_xor_sync(~0u, c, 8);
            a = (lane & 8) ? c : a;
#pragma unroll
            for (int o = 4; o; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
            if (lane % 8 == 0) {
                const int t = warp * 4 + ((lane & 16) >> 4) + ((lane & 8) >> 2);
                s[(b >= kHalfBlocks ? (size_t) np * Nff : 0) + (size_t) (first + l0 + lc) * kHalfNff + (b % kHalfBlocks) * 32 + t] = a;
            }
        }
    }
}

__device__ __forceinline__ int e2m1_x2_pack4_u32(uint32_t w4_nibs) {
    // w4_nibs has 4 nibbles in low 4 bits of each byte (0x0n0n0n0n).
    // Branchless 6-insn SIMD LUT: {0,1,2,3,4,6,8,12} and negated {0,-1,-2,-3,-4,-6,-8,-12}.
    const uint32_t sel = (w4_nibs & 7u) | (((w4_nibs >> 8) & 7u) << 4) |
                         (((w4_nibs >> 16) & 7u) << 8) | (((w4_nibs >> 24) & 7u) << 12);
    const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const uint32_t s = w4_nibs & 0x08080808u;
    const uint32_t mask = ((s << 4) - (s >> 3)) | (s << 4);
    return (int) ((neg & mask) | (mag & ~mask));
}

// Contiguous tile128 W_up decode kernel: each tile is 128 output rows x 768 K = 49,152 contiguous bytes
// ([tile 0..31][K 0..767][64 B]) + 3,072 contiguous scale bytes ([tile 0..31][bk 0..23][128 B]).
// Single-CTA (SPLIT_K2=false) processes both K halves sequentially for rows > 8 (zeroskip_up_nm);
// Split-K2 (SPLIT_K2=true) launches dim3(32, 2, np) = 64 CTAs/expert, each doing ONE linear 24,576 B
// cp.async.cg.16 burst, ONE __syncthreads(), warp-shuffle reduction (0 red[] SMEM), and 3 CTAs/SM!
template <int Nff, bool SPLIT_K2, bool USE_TMA = false>
__global__ void __launch_bounds__(256, 3)
a37_fast_up_nm_tiled(const unsigned long long* blobs, const int* gs, const int* ng, const int* tok,
                     const block_q8_1* xq, int np, float* s) {
    constexpr int kTiles = Nff / 128;
    constexpr int kHalfTiles = kTiles / 2;
    constexpr int kHalfNff = Nff / 2;
    constexpr size_t kMxCodes = (size_t) Nff * 768 / 2;
    __shared__ alignas(16) uint8_t sw[384][64];         // 24,576 B (100% linear contiguous!)
    __shared__ alignas(16) uint8_t ss[12][128];         //  1,536 B (100% linear contiguous!)
    __shared__ alignas(16) uint8_t sx[8 * 432];         //  3,456 B (up to 8 tokens x 12 K32 blocks; total 29,576 B -> 3 CTAs/SM!)
    const int tid = threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ alignas(8) uint64_t mbar;
    uint32_t mb_phase = 0u;
    if constexpr (USE_TMA) {
        if (tid == 0) {
            const unsigned mb = (unsigned) __cvta_generic_to_shared(&mbar);
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mb) : "memory");
        }
        __syncthreads();
    }
#endif
    pdl_wait();
    const int g = SPLIT_K2 ? (int) blockIdx.z : (int) blockIdx.y;
    if (g >= *ng) return;
    const int tile = (int) blockIdx.x;                  // 0..(kTiles-1) (128 output rows)
    const int ks0 = SPLIT_K2 ? (int) blockIdx.y : 0;    // 0 or 1 (384 K each = 12 K32 blocks)
    const int ks1 = SPLIT_K2 ? (ks0 + 1) : 2;
    const int warp = tid >> 5, lane = tid & 31;
    const int p = warp * 8 + (lane & 7);                // 64 pairs across 8 warps
    const int kq = lane >> 3;                           // 4 K-quarters (3 K32 blocks each) inside each warp
    const int r_lo = (p & 15) + ((p >> 4) << 5);
    const int r_hi = r_lo + 16;
    const int first = gs[g], ne = gs[g + 1] - first;
    if (ne <= 0) return;

    const uint8_t* w_src = reinterpret_cast<const uint8_t*>(blobs[g]);
    const size_t half_off = (tile >= kHalfTiles ? (size_t) np * Nff : 0) + (SPLIT_K2 && ks0 ? (size_t) np * kHalfNff : 0);
    const int row_off = (tile & (kHalfTiles - 1)) * 128;
    auto e8m0_half = [](uint8_t e) -> float {
        return e >= 2 ? __uint_as_float(((uint32_t) (e - 1)) << 23) : ldexpf(0.5f, (int) e - 127);
    };

    for (int l0 = 0; l0 < ne; l0 += 8) {
        const int nc = (ne - l0) < 8 ? (ne - l0) : 8;
        for (int ks = ks0; ks < ks1; ++ks) {
            if (l0 > 0 || ks > ks0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                if constexpr (USE_TMA) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
                __syncthreads();
            }
            const uint8_t* w_tile = w_src + (size_t) tile * 49152 + (size_t) ks * 24576;
            const uint8_t* s_tile = w_src + kMxCodes + (size_t) tile * 3072 + (size_t) ks * 1536;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if constexpr (USE_TMA) {
                // 2 TMA 1D bulk transfers with L2::evict_first keep one-shot W_up from evicting
                // split-K2 s[], gs_, and KV out of L2, while replacing 1,632 per-thread cp.async instructions.
                if (tid == 0) {
                    uint64_t pol;
                    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
                    const unsigned mb = (unsigned) __cvta_generic_to_shared(&mbar);
                    const unsigned sw_a = (unsigned) __cvta_generic_to_shared(&sw[0][0]);
                    const unsigned ss_a = (unsigned) __cvta_generic_to_shared(&ss[0][0]);
                    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], 26112;" ::"r"(mb) : "memory");
                    asm volatile(
                        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], 24576, [%2], %3;"
                        ::"r"(sw_a), "l"(w_tile), "r"(mb), "l"(pol) : "memory");
                    asm volatile(
                        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], 1536, [%2], %3;"
                        ::"r"(ss_a), "l"(s_tile), "r"(mb), "l"(pol) : "memory");
                    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(mb) : "memory");
                }
            } else
#endif
            {
#pragma unroll
                for (int it = 0; it < 6; ++it) {
                    const int i = tid + it * 256;
                    const unsigned sa = (unsigned) __cvta_generic_to_shared(&sw[0][0] + 16 * i);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(w_tile + 16 * i));
                }
                if (tid < 96) {
                    const unsigned sa = (unsigned) __cvta_generic_to_shared(&ss[0][0] + 16 * tid);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(s_tile + 16 * tid));
                }
            }
            for (int i = tid; i < nc * 27; i += 256)
                mxfp4_cp_async_ca_16(
                    sx + 16 * i,
                    reinterpret_cast<const uint8_t*>(xq + tok[first + l0 + i / 27] * 24 + ks * 12) + 16 * (i % 27));
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if constexpr (USE_TMA) {
                const unsigned mb = (unsigned) __cvta_generic_to_shared(&mbar);
                asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                             "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                             "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n"
                             ::"r"(mb), "r"(mb_phase), "r"(0x989680u) : "memory");
                mb_phase ^= 1u;
            }
#endif
            __syncthreads();

            for (int lc = 0; lc < nc; ++lc) {
                float alo = 0.f, ahi = 0.f;
                const block_q8_1* x_tok = reinterpret_cast<const block_q8_1*>(sx) + lc * 12;
#pragma unroll
                for (int db = 0; db < 3; ++db) {
                    const int bi = kq * 3 + db;
                    const float sl = e8m0_half(ss[bi][r_lo]);
                    const float sh = e8m0_half(ss[bi][r_hi]);
                    const block_q8_1* q8 = x_tok + bi;
                    const float xd = __low2float(q8->ds);
                    const int* x4 = reinterpret_cast<const int*>(q8->qs);
                    int ilo = 0, ihi = 0;
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const int k0 = bi * 32 + q * 16;
                        const uint32_t b03 = (uint32_t) sw[k0 + 0][p] | ((uint32_t) sw[k0 + 1][p] << 8) |
                                             ((uint32_t) sw[k0 + 2][p] << 16) | ((uint32_t) sw[k0 + 3][p] << 24);
                        const uint32_t b47 = (uint32_t) sw[k0 + 4][p] | ((uint32_t) sw[k0 + 5][p] << 8) |
                                             ((uint32_t) sw[k0 + 6][p] << 16) | ((uint32_t) sw[k0 + 7][p] << 24);
                        const uint32_t b8b = (uint32_t) sw[k0 + 8][p] | ((uint32_t) sw[k0 + 9][p] << 8) |
                                             ((uint32_t) sw[k0 + 10][p] << 16) | ((uint32_t) sw[k0 + 11][p] << 24);
                        const uint32_t bcf = (uint32_t) sw[k0 + 12][p] | ((uint32_t) sw[k0 + 13][p] << 8) |
                                             ((uint32_t) sw[k0 + 14][p] << 16) | ((uint32_t) sw[k0 + 15][p] << 24);
                        const int xv0 = x4[q * 4 + 0], xv1 = x4[q * 4 + 1], xv2 = x4[q * 4 + 2], xv3 = x4[q * 4 + 3];
                        ilo = __dp4a(e2m1_x2_pack4_u32(b03 & 0x0F0F0F0Fu), xv0, ilo);
                        ilo = __dp4a(e2m1_x2_pack4_u32(b47 & 0x0F0F0F0Fu), xv1, ilo);
                        ilo = __dp4a(e2m1_x2_pack4_u32(b8b & 0x0F0F0F0Fu), xv2, ilo);
                        ilo = __dp4a(e2m1_x2_pack4_u32(bcf & 0x0F0F0F0Fu), xv3, ilo);
                        ihi = __dp4a(e2m1_x2_pack4_u32((b03 >> 4) & 0x0F0F0F0Fu), xv0, ihi);
                        ihi = __dp4a(e2m1_x2_pack4_u32((b47 >> 4) & 0x0F0F0F0Fu), xv1, ihi);
                        ihi = __dp4a(e2m1_x2_pack4_u32((b8b >> 4) & 0x0F0F0F0Fu), xv2, ihi);
                        ihi = __dp4a(e2m1_x2_pack4_u32((bcf >> 4) & 0x0F0F0F0Fu), xv3, ihi);
                    }
                    alo += (float) ilo * (xd * sl);
                    ahi += (float) ihi * (xd * sh);
                }
                alo += __shfl_xor_sync(0xFFFFFFFFu, alo, 16);
                alo += __shfl_xor_sync(0xFFFFFFFFu, alo, 8);
                ahi += __shfl_xor_sync(0xFFFFFFFFu, ahi, 16);
                ahi += __shfl_xor_sync(0xFFFFFFFFu, ahi, 8);
                if (kq == 0) {
                    float* dst = s + half_off + (size_t) (first + l0 + lc) * kHalfNff + row_off;
                    if (!SPLIT_K2 && ks > 0) {
                        dst[r_lo] += alo;
                        dst[r_hi] += ahi;
                    } else {
                        dst[r_lo] = alo;
                        dst[r_hi] = ahi;
                    }
                }
            }
        }
    }
    pdl_launch_dependents();
}
}  // namespace
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
namespace {

static bool up_tma_enabled() {
    static const bool on = [] {
        if (const char* e = std::getenv("MISTRAL5_UP_TMA")) return e[0] != '0';
        int dev = 0, maj = 0, min = 0;
        return cudaGetDevice(&dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    return on;
}

template <int Nff>
void zeroskip_up_nm_impl(const unsigned long long* bp, const int32_t* gs, const int32_t* ng, const int32_t* et,
                         int cap_groups, int cap_entries, const void* xq, void* scr, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((unsigned) (Nff / 128), (unsigned) cap_groups);
    if (up_tma_enabled() && cap_entries >= 24)
        kernels::launch_pdl(kernels::a37_fast_up_nm_tiled<Nff, false, true>, grid, dim3(256), 0, st,
                            bp, gs, ng, et, static_cast<const block_q8_1*>(xq), cap_entries, static_cast<float*>(scr));
    else
        kernels::launch_pdl(kernels::a37_fast_up_nm_tiled<Nff, false, false>, grid, dim3(256), 0, st,
                            bp, gs, ng, et, static_cast<const block_q8_1*>(xq), cap_entries, static_cast<float*>(scr));
    check("zeroskip_up_nm");
}

template <int Nff>
void zeroskip_a37_moe_stage(const unsigned long long* bp, const unsigned long long* wp,
                            const int32_t* gs, const int32_t* ng, const int32_t* ds, const int32_t* et, int np,
                            const void* xq, float* s, uint16_t* ids, int32_t* cnt, cudaStream_t st, bool up_nm,
                            int rows_hint = 0) {
    static_assert(4 * kLat <= 2 * Nff);
    float* const h_compact = s + (size_t) 2 * np * Nff;
    if (up_nm && (rows_hint <= 0 || rows_hint <= 8)) {
        const dim3 grid((unsigned) (Nff / 128), 2, (unsigned) np);
        if (up_tma_enabled() && np >= 24)
            kernels::launch_pdl(kernels::a37_fast_up_nm_tiled<Nff, true, true>, grid, dim3(256), 0, st,
                                bp, gs, ng, et, static_cast<const block_q8_1*>(xq), np, s);
        else
            kernels::launch_pdl(kernels::a37_fast_up_nm_tiled<Nff, true, false>, grid, dim3(256), 0, st,
                                bp, gs, ng, et, static_cast<const block_q8_1*>(xq), np, s);
        kernels::launch_pdl(relu2_compact_groups_kernel<Nff, true>, dim3((unsigned) np), dim3(512), 0, st,
                            s, s + (size_t) np * Nff, gs, ng, 16.f, h_compact, ids, cnt, np);
    } else if (up_nm) {
        const dim3 grid((unsigned) (Nff / 128), (unsigned) np);
        if (up_tma_enabled() && np >= 24)
            kernels::launch_pdl(kernels::a37_fast_up_nm_tiled<Nff, false, true>, grid, dim3(256), 0, st,
                                bp, gs, ng, et, static_cast<const block_q8_1*>(xq), np, s);
        else
            kernels::launch_pdl(kernels::a37_fast_up_nm_tiled<Nff, false, false>, grid, dim3(256), 0, st,
                                bp, gs, ng, et, static_cast<const block_q8_1*>(xq), np, s);
        kernels::launch_pdl(relu2_compact_groups_kernel<Nff, false>, dim3((unsigned) np), dim3(512), 0, st,
                            s, s + (size_t) np * Nff, gs, ng, 16.f, h_compact, ids, cnt, 0);
    } else {
        kernels::launch_pdl(kernels::a37_fast_up<Nff>, dim3((unsigned) (Nff / 32), (unsigned) np), dim3(256), 0, st,
                            bp, gs, ng, et, static_cast<const block_q8_1*>(xq), np, s);
        kernels::launch_pdl(relu2_compact_groups_kernel<Nff, false>, dim3((unsigned) np), dim3(512), 0, st,
                            s, s + (size_t) np * Nff, gs, ng, 16.f, h_compact, ids, cnt, 0);
    }
    if (rows_hint > 0 && rows_hint <= 4)
        kernels::launch_pdl(a37_split_k<Nff, 4>, dim3((unsigned) np, 3, 4), dim3(256), 0, st,
                            wp, gs, ng, ds, h_compact, ids, cnt, s);
    else
        kernels::launch_pdl(a37_split_k<Nff, 6>, dim3((unsigned) np, 3, 4), dim3(256), 0, st,
                            wp, gs, ng, ds, h_compact, ids, cnt, s);
}

template <int Nff>
void zeroskip_a37_moe_impl(const unsigned long long* bp, const unsigned long long* wp,
                           const int32_t* gs, const int32_t* ng, const int32_t* ds, const int32_t* et, int np,
                           const void* xq, void* scr, uint16_t* ids, int32_t* cnt, float* out, void* stream,
                           bool up_nm) {
    cudaStream_t st = (cudaStream_t) stream;
    float* s = static_cast<float*>(scr);
    zeroskip_a37_moe_stage<Nff>(bp, wp, gs, ng, ds, et, np, xq, s, ids, cnt, st, up_nm, 0);
    kernels::launch_pdl(a37_join_k, dim3((unsigned) np, 3), dim3(256), 0, st, s, out);
    check("zeroskip_a37_moe");
}

template <int Nff>
void zeroskip_a37_moe_combine_q8_impl(const unsigned long long* bp, const unsigned long long* wp,
                                      const int32_t* gs, const int32_t* ng, const int32_t* ds, const int32_t* et,
                                      int rows, int k, const void* xq, void* scr, uint16_t* ids, int32_t* cnt,
                                      const float* rw, const float* lat_norm, float eps, void* out_q8, void* stream,
                                      bool up_nm) {
    cudaStream_t st = (cudaStream_t) stream;
    const int np = rows * k;
    float* s = static_cast<float*>(scr);
    zeroskip_a37_moe_stage<Nff>(bp, wp, gs, ng, ds, et, np, xq, s, ids, cnt, st, up_nm, rows);
    kernels::launch_pdl(a37_join_combine_q8_kernel, dim3((unsigned) rows), dim3(256), 0, st,
                        s, rw, k, lat_norm, eps, static_cast<Q81*>(out_q8));
    check("zeroskip_a37_moe_combine_q8");
}

template <int Nff>
void zeroskip_a37_moe_sum_impl(const unsigned long long* bp, const unsigned long long* wp,
                               const int32_t* gs, const int32_t* ng, const int32_t* ds, const int32_t* et,
                               int rows, int k, const void* xq, void* scr, uint16_t* ids, int32_t* cnt,
                               const float* rw, float* out_sum, void* stream, bool up_nm) {
    cudaStream_t st = (cudaStream_t) stream;
    const int np = rows * k;
    float* s = static_cast<float*>(scr);
    zeroskip_a37_moe_stage<Nff>(bp, wp, gs, ng, ds, et, np, xq, s, ids, cnt, st, up_nm, rows);
    kernels::launch_pdl(a37_join_sum_kernel, dim3((unsigned) rows), dim3(256), 0, st, s, rw, k, out_sum);
    check("zeroskip_a37_moe_sum");
}

}  // namespace

void zeroskip_up_nm(const unsigned long long* bp, const int32_t* gs, const int32_t* ng, const int32_t* et,
                    int cap_groups, int cap_entries, const void* xq, void* scr, void* stream, int n_ff_exp) {
    if (n_ff_exp == 4096) return zeroskip_up_nm_impl<4096>(bp, gs, ng, et, cap_groups, cap_entries, xq, scr, stream);
    if (n_ff_exp == 2048) return zeroskip_up_nm_impl<2048>(bp, gs, ng, et, cap_groups, cap_entries, xq, scr, stream);
    basalt::throw_runtime("mistral5 zeroskip_up_nm: unsupported n_ff_exp %d", n_ff_exp);
}

void zeroskip_a37_moe(const unsigned long long* bp, const unsigned long long* wp,
                      const int32_t* gs, const int32_t* ng, const int32_t* ds, const int32_t* et, int np,
                      const void* xq, void* scr, uint16_t* ids, int32_t* cnt, float* out, void* stream,
                      bool up_nm, int n_ff_exp) {
    if (n_ff_exp == 4096)
        return zeroskip_a37_moe_impl<4096>(bp, wp, gs, ng, ds, et, np, xq, scr, ids, cnt, out, stream, up_nm);
    if (n_ff_exp == 2048)
        return zeroskip_a37_moe_impl<2048>(bp, wp, gs, ng, ds, et, np, xq, scr, ids, cnt, out, stream, up_nm);
    basalt::throw_runtime("mistral5 zeroskip_a37_moe: unsupported n_ff_exp %d", n_ff_exp);
}

void zeroskip_a37_moe_combine_q8(const unsigned long long* bp, const unsigned long long* wp,
                                 const int32_t* gs, const int32_t* ng, const int32_t* ds, const int32_t* et,
                                 int rows, int k, const void* xq, void* scr, uint16_t* ids, int32_t* cnt,
                                 const float* rw, const float* lat_norm, float eps, void* out_q8, void* stream,
                                 bool up_nm, int n_ff_exp) {
    if (n_ff_exp == 4096)
        return zeroskip_a37_moe_combine_q8_impl<4096>(bp, wp, gs, ng, ds, et, rows, k, xq, scr, ids, cnt, rw, lat_norm,
                                                      eps, out_q8, stream, up_nm);
    if (n_ff_exp == 2048)
        return zeroskip_a37_moe_combine_q8_impl<2048>(bp, wp, gs, ng, ds, et, rows, k, xq, scr, ids, cnt, rw, lat_norm,
                                                      eps, out_q8, stream, up_nm);
    basalt::throw_runtime("mistral5 zeroskip_a37_moe_combine_q8: unsupported n_ff_exp %d", n_ff_exp);
}

void zeroskip_a37_moe_sum(const unsigned long long* bp, const unsigned long long* wp,
                          const int32_t* gs, const int32_t* ng, const int32_t* ds, const int32_t* et,
                          int rows, int k, const void* xq, void* scr, uint16_t* ids, int32_t* cnt,
                          const float* rw, float* out_sum, void* stream, bool up_nm, int n_ff_exp) {
    if (n_ff_exp == 4096)
        return zeroskip_a37_moe_sum_impl<4096>(bp, wp, gs, ng, ds, et, rows, k, xq, scr, ids, cnt, rw, out_sum, stream,
                                               up_nm);
    if (n_ff_exp == 2048)
        return zeroskip_a37_moe_sum_impl<2048>(bp, wp, gs, ng, ds, et, rows, k, xq, scr, ids, cnt, rw, out_sum, stream,
                                               up_nm);
    basalt::throw_runtime("mistral5 zeroskip_a37_moe_sum: unsupported n_ff_exp %d", n_ff_exp);
}

}  // namespace basalt::models::mistral5
