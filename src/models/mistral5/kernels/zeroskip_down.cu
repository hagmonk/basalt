// src/models/mistral5/kernels/zeroskip_down.cu - Single-copy neuron-major MXFP4 zero-skipping routed-expert
// kernels for Clamped-ReLU^2 MoE experts (n_latent = 768, n_ff_exp = 4096 at TP=1 or 2048 at TP=2).
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"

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
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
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

template <int Nff>
__global__ void __launch_bounds__(512)
relu2_compact_groups_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                            const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                            float cap, float* __restrict__ h_compact,
                            uint16_t* __restrict__ active_ids, int32_t* __restrict__ active_cnt) {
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
        float hv_small[4];
        if (ne <= 4) {
#pragma unroll
            for (int el = 0; el < 4; ++el) {
                if (el < ne) {
                    const float u = src[(size_t) (e0 + el) * (Nff / 2) + c];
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
                if (src[(size_t) (e0 + el) * (Nff / 2) + c] > 0.0f) {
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
            if (ne <= 4) {
#pragma unroll
                for (int el = 0; el < 4; ++el)
                    if (el < ne) dst[el] = hv_small[el];
            } else {
                for (int el = 0; el < ne; ++el) {
                    const float u = src[(size_t) (e0 + el) * (Nff / 2) + c];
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

template <int Nff>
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
}

__global__ void a37_join_k(const float* partial, float* out) {
    kernels::pdl_wait();
    const int e = blockIdx.x, c = blockIdx.y * 256 + threadIdx.x;
    float val = partial[e * 4 * kLat + c];
    for (int i = 1; i < 4; i++) val += partial[(e * 4 + i) * kLat + c];
    out[e * kLat + c] = val;
}

template <int Nff>
void repack_mx4_down_impl(const unsigned long long* blobs, int count, size_t off, void* stream) {
    constexpr int batch = 16;
    constexpr size_t kMxBytes = mx_bytes<Nff>();
    auto s = static_cast<cudaStream_t>(stream);
    uint8_t* tmp = nullptr;
    cudaError_t status = cudaMalloc(&tmp, batch * kMxBytes);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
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
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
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

    kernels::launch_pdl(relu2_compact_groups_kernel<Nff>, dim3((unsigned) cap_groups), dim3(512), 0, s,
                        gate, up, grp_start, n_groups, cap, h_compact, active_ids, active_cnt);
    check("relu2_compact_groups");

    kernels::launch_pdl(zeroskip_wdown_mx4_kernel<Nff>, dim3((unsigned) cap_groups, 3), dim3(256), 0, s,
                        grp_wt_ptr, grp_start, n_groups, ent_dst, h_compact, active_ids, active_cnt, out);
    check("zeroskip_wdown");
}

}  // namespace

void repack_mx4_down(const unsigned long long* blobs, int count, size_t off, void* stream, int n_ff_exp) {
    if (n_ff_exp == 4096) return repack_mx4_down_impl<4096>(blobs, count, off, stream);
    if (n_ff_exp == 2048) return repack_mx4_down_impl<2048>(blobs, count, off, stream);
    throw std::runtime_error("mistral5 repack_mx4_down: unsupported n_ff_exp " + std::to_string(n_ff_exp));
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
    throw std::runtime_error("mistral5 zeroskip_relu2_down: unsupported n_ff_exp " + std::to_string(n_ff_exp));
}

}  // namespace basalt::models::mistral5

#define IQ_DEV_ONLY
#include "iq_kernels.cu"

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
    for (int i = threadIdx.x; i < ne * 54; i += 256)
        mxfp4_cp_async_ca_16(sx + 16 * i, reinterpret_cast<const uint8_t*>(xq + tok[first + i / 54] * 24) + 16 * (i % 54));
    mxfp4_cp_async_commit();
    mxfp4_cp_async_wait<0>();
    __syncthreads();
    for (int l = 0; l < ne; l++) {
        float v[4] = {};
#pragma unroll
        for (int p = 0; p < 2; p++) {
            const int k = p * 16 + lane / 2, iq = (lane & 1) * 2;
            if (k < 24) {
                const auto x = st_load_q8_half(reinterpret_cast<const block_q8_1*>(sx) + l * 24 + k, iq);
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
            s[(b >= kHalfBlocks ? (size_t) np * Nff : 0) + (size_t) (first + l) * kHalfNff + (b % kHalfBlocks) * 32 + t] = a;
        }
    }
}
}  // namespace
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
namespace {
template <int Nff>
void zeroskip_a37_moe_impl(const unsigned long long* bp, const unsigned long long* wp,
                           const int32_t* gs, const int32_t* ng, const int32_t* ds, const int32_t* et, int np,
                           const void* xq, void* scr, uint16_t* ids, int32_t* cnt, float* out, void* stream) {
    static_assert(4 * kLat <= 2 * Nff);
    cudaStream_t st = (cudaStream_t) stream;
    float* s = static_cast<float*>(scr);
    kernels::a37_fast_up<Nff><<<dim3((unsigned) (Nff / 32), (unsigned) np), 256, 0, st>>>(
        bp, gs, ng, et, static_cast<const block_q8_1*>(xq), np, s);
    kernels::launch_pdl(relu2_compact_groups_kernel<Nff>, dim3((unsigned) np), dim3(512), 0, st,
                        s, s + (size_t) np * Nff, gs, ng, 16.f, s + (size_t) 2 * np * Nff, ids, cnt);
    kernels::launch_pdl(a37_split_k<Nff>, dim3((unsigned) np, 3, 4), dim3(256), 0, st,
                        wp, gs, ng, ds, s + (size_t) 2 * np * Nff, ids, cnt, s);
    kernels::launch_pdl(a37_join_k, dim3((unsigned) np, 3), dim3(256), 0, st, s, out);
    check("zeroskip_a37_moe");
}
}  // namespace

void zeroskip_a37_moe(const unsigned long long* bp, const unsigned long long* wp,
                      const int32_t* gs, const int32_t* ng, const int32_t* ds, const int32_t* et, int np,
                      const void* xq, void* scr, uint16_t* ids, int32_t* cnt, float* out, void* stream,
                      int n_ff_exp) {
    if (n_ff_exp == 4096)
        return zeroskip_a37_moe_impl<4096>(bp, wp, gs, ng, ds, et, np, xq, scr, ids, cnt, out, stream);
    if (n_ff_exp == 2048)
        return zeroskip_a37_moe_impl<2048>(bp, wp, gs, ng, ds, et, np, xq, scr, ids, cnt, out, stream);
    throw std::runtime_error("mistral5 zeroskip_a37_moe: unsupported n_ff_exp " + std::to_string(n_ff_exp));
}

}  // namespace basalt::models::mistral5
