// src/models/mistral5/kernels/sdsa_attend.cuh - pipelined BF16 MMA attention stages (chunked decode and whole-row
// prompt) and parallel (head, row) merge stage (fp32 and bit-exact fused Q8_1) for Mistral 5 sparse MQA.
#pragma once

#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/models/mistral5/kernels.hpp"
#include "kernels/cuda/fp4_cvt.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

constexpr int kAttnThreads = 256;
constexpr int kAttnKeys = 32;
constexpr int kAttnChunk = 64;
constexpr int kAttnSlice = 128;           // rows a scratch holds
constexpr int kKvLd = kSdsaHeadDim + 8;   // bf16 a staged row: 528 B, so ldmatrix's 8 rows hit 32 banks
constexpr int kPLd = kAttnKeys + 8;
constexpr int kMaxCachedChunks = 64;

struct Part {
    float m, l;
};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint2 e4m3x4_to_bf16x4(uint32_t c4) {
    uint32_t h0, h1;
    ::basalt::kernels::e4m3x4_f16x2(c4, h0, h1);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    return make_uint2(pack_bf16(f0.x, f0.y), pack_bf16(f1.x, f1.y));
}

__device__ __forceinline__ uint2 int8x4_to_bf16x4(uint32_t c4) {
    const uint32_t u4 = c4 ^ 0x80808080u;
    const uint32_t h0u = __byte_perm(u4, 0x00006400u, 0x5150u);
    const uint32_t h1u = __byte_perm(u4, 0x00006400u, 0x5352u);
    const __half2 bias = __float2half2_rn(-1152.0f);
    const float2 f0 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h0u), bias));
    const float2 f1 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h1u), bias));
    return make_uint2(pack_bf16(f0.x, f0.y), pack_bf16(f1.x, f1.y));
}

template <KvFmt F>
__device__ __forceinline__ void unpack16_to_smem(uint4 raw, __nv_bfloat16* dst) {
    const uint2 p0 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.x) : int8x4_to_bf16x4(raw.x);
    const uint2 p1 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.y) : int8x4_to_bf16x4(raw.y);
    *reinterpret_cast<uint4*>(dst) = make_uint4(p0.x, p0.y, p1.x, p1.y);
    const uint2 p2 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.z) : int8x4_to_bf16x4(raw.z);
    const uint2 p3 = F == KvFmt::Fp8 ? e4m3x4_to_bf16x4(raw.w) : int8x4_to_bf16x4(raw.w);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(p2.x, p2.y, p3.x, p3.y);
}

// Single K/V staging buffer plus unioned s/p keeps static block smem below half of the 48 KiB carveout for 2 blocks/SM.
struct AttnSmem {
    __nv_bfloat16 kv[kAttnKeys][kKvLd];
    union {
        float s[2][kSdsaMaxHeads][kAttnKeys];
        __nv_bfloat16 p[2][kSdsaMaxHeads][kPLd];
    };
    float ks[2][kAttnKeys], vs[2][kAttnKeys];
    float m[kSdsaMaxHeads], l[kSdsaMaxHeads], alpha[kSdsaMaxHeads];
};
static_assert(sizeof(AttnSmem) <= 22528, "AttnSmem must fit 2 blocks per SM in 48 KiB static smem");

template <KvFmt F>
struct RawTile {
    uint4 a0, a1;
};
template <>
struct RawTile<KvFmt::Bf16> {
    uint4 a0, a0b, a1, a1b;
};

__device__ __forceinline__ uint4 load_u4_checked(const uint8_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const uint4*>(p);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(p);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ float4 load_f4_checked(const uint8_t* p, bool aligned16) {
    if (aligned16) return *reinterpret_cast<const float4*>(p);
    const float* f = reinterpret_cast<const float*>(p);
    return make_float4(f[0], f[1], f[2], f[3]);
}

template <KvFmt F>
__device__ __forceinline__ RawTile<F> load_raw_part(const uint8_t* __restrict__ cache, size_t rb, bool aligned16,
                                                    int32_t k_idx0, int32_t k_idx1, int part, int e_off) {
    RawTile<F> r{};
    if constexpr (F == KvFmt::Bf16) {
        const size_t boff = (size_t) (part * kSdsaHeadDim + e_off) * 2;
        if (k_idx0 >= 0) {
            const uint8_t* p = cache + (size_t) k_idx0 * rb + boff;
            r.a0 = load_u4_checked(p, aligned16);
            r.a0b = load_u4_checked(p + 16, aligned16);
        }
        if (k_idx1 >= 0) {
            const uint8_t* p = cache + (size_t) k_idx1 * rb + boff;
            r.a1 = load_u4_checked(p, aligned16);
            r.a1b = load_u4_checked(p + 16, aligned16);
        }
    } else {
        const size_t boff = (size_t) (part * kSdsaHeadDim + e_off);
        if (k_idx0 >= 0) r.a0 = load_u4_checked(cache + (size_t) k_idx0 * rb + boff, aligned16);
        if (k_idx1 >= 0) r.a1 = load_u4_checked(cache + (size_t) k_idx1 * rb + boff, aligned16);
    }
    return r;
}

template <KvFmt F>
__device__ __forceinline__ void store_raw_tile(const RawTile<F>& r, AttnSmem& sm, int kk0, int kk1, int e_off) {
    if constexpr (F == KvFmt::Bf16) {
        *reinterpret_cast<uint4*>(&sm.kv[kk0][e_off]) = r.a0;
        *reinterpret_cast<uint4*>(&sm.kv[kk0][e_off + 8]) = r.a0b;
        *reinterpret_cast<uint4*>(&sm.kv[kk1][e_off]) = r.a1;
        *reinterpret_cast<uint4*>(&sm.kv[kk1][e_off + 8]) = r.a1b;
    } else {
        unpack16_to_smem<F>(r.a0, &sm.kv[kk0][e_off]);
        unpack16_to_smem<F>(r.a1, &sm.kv[kk1][e_off]);
    }
}

// Warps 0-3 take dims 0-127 (scale group 0), 4-7 dims 128-255; K and V global gathers overlap with PV and QK^T MMAs.
// WHOLE_ROW == false: chunk c of row r0 + blockIdx.y into parts/outs; WHOLE_ROW == true: all keys of row r0 + blockIdx.x
// normalised directly into out.
__device__ __forceinline__ size_t sdsa_sf_idx_128x4(int r, int kb, int k_blocks) {
    const int kt = (k_blocks + 3) >> 2;
    return (((size_t) (r >> 7) * kt + (kb >> 2)) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (kb & 3);
}

__device__ __forceinline__ void sdsa_emit_mxfp8_block32(const float (&v)[8], int r_glob, int h, int grp, int wq, int t,
                                                        int heads, uint8_t* __restrict__ mx_codes,
                                                        uint8_t* __restrict__ mx_scales) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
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
    uint16_t p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint16_t c0 = (uint16_t) ((uint8_t) __nv_cvt_float_to_fp8(v[2 * j] * scale_inv, __NV_SATFINITE, __NV_E4M3));
        const uint16_t c1 = (uint16_t) ((uint8_t) __nv_cvt_float_to_fp8(v[2 * j + 1] * scale_inv, __NV_SATFINITE, __NV_E4M3));
        p[j] = (uint16_t) (c0 | (c1 << 8));
    }
    const uint16_t s0 = __shfl_xor_sync(0xffffffffu, (t & 1) ? p[0] : p[1], 1);
    const uint32_t a0 = (t & 1) ? ((uint32_t) s0 | ((uint32_t) p[1] << 16))
                                : ((uint32_t) p[0] | ((uint32_t) s0 << 16));
    const uint16_t s1 = __shfl_xor_sync(0xffffffffu, (t & 1) ? p[2] : p[3], 1);
    const uint32_t a1 = (t & 1) ? ((uint32_t) s1 | ((uint32_t) p[3] << 16))
                                : ((uint32_t) p[2] | ((uint32_t) s1 << 16));
    const uint32_t u0 = __shfl_xor_sync(0xffffffffu, (t & 2) ? a0 : a1, 2);
    const uint2 out2 = (t & 2) ? make_uint2(u0, a1) : make_uint2(a0, u0);
    const size_t base = ((size_t) r_glob * heads + h) * kSdsaHeadDim + grp * 128 + wq * 32 + t * 8;
    __stcs(reinterpret_cast<uint2*>(mx_codes + base), out2);
    if (t == 0) {
        const int kb = h * (kSdsaHeadDim >> 5) + grp * 4 + wq;
        mx_scales[sdsa_sf_idx_128x4(r_glob, kb, (heads * kSdsaHeadDim) >> 5)] = sb;
    }
}

template <KvFmt F, bool WHOLE_ROW, bool MX8_OUT = false>
__device__ void attend_tiles_stage(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                   const int32_t* __restrict__ sel, int heads, int top_k, float scale,
                                   const uint8_t* __restrict__ cache, size_t rb, int chunks, Part* __restrict__ parts,
                                   float* __restrict__ outs, float* __restrict__ out, int r0,
                                   uint8_t* __restrict__ mx_codes = nullptr, uint8_t* __restrict__ mx_scales = nullptr,
                                   int row_off = 0) {
    const int rs = WHOLE_ROW ? (int) blockIdx.x : (int) blockIdx.y;
    const int r = r0 + rs;
    const int c = WHOLE_ROW ? 0 : (int) blockIdx.x;
    const int32_t n = pos[r] + 1;
    const int32_t nk = n > top_k ? top_k : n;
    const int32_t k0 = WHOLE_ROW ? 0 : c * kAttnChunk;
    if (k0 >= nk) return;
    const int32_t k1 = WHOLE_ROW ? nk : min(nk, k0 + kAttnChunk);
    const bool aligned16 = ((((uintptr_t) cache) | rb) & 15u) == 0u;
    __shared__ __align__(16) AttnSmem sm;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int grp = warp >> 2, wq = warp & 3;
    const int kk0 = tid >> 4, kk1 = kk0 + 16;
    const int e_off = (tid & 15) * 16;
    const bool use_sel = n > top_k;
    const int32_t* sel_r = sel + (size_t) r * top_k;

    auto key_at = [&](int32_t t_base, int kk) -> int32_t {
        return use_sel ? __ldg(sel_r + t_base + kk) : t_base + kk;
    };
    auto load_scales = [&](int32_t t_base, int nt_cur) -> float4 {
        if (tid >= kAttnKeys || tid >= nt_cur) return make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (F == KvFmt::Bf16) return make_float4(1.f, 1.f, 1.f, 1.f);
        const int32_t key = key_at(t_base, tid);
        return load_f4_checked(cache + (size_t) key * rb + 2 * kSdsaHeadDim, aligned16);
    };

    uint32_t qa[8][4];
    {
        const float* qr = q + (size_t) r * ld_q;
        auto at = [&](int h, int d) { return h < heads ? qr[(size_t) h * kSdsaHeadDim + d] : 0.f; };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = grp * 128 + ks * 16 + 2 * t;
            qa[ks][0] = pack_bf16(at(g, d), at(g, d + 1));
            qa[ks][1] = pack_bf16(at(g + 8, d), at(g + 8, d + 1));
            qa[ks][2] = pack_bf16(at(g, d + 8), at(g, d + 9));
            qa[ks][3] = pack_bf16(at(g + 8, d + 8), at(g + 8, d + 9));
        }
    }
    if (tid < kSdsaMaxHeads) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }

    int nt = min(kAttnKeys, k1 - k0);
    int32_t k_idx0 = kk0 < nt ? key_at(k0, kk0) : -1;
    int32_t k_idx1 = kk1 < nt ? key_at(k0, kk1) : -1;
    RawTile<F> rk = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 0, e_off);
    float4 sc_reg = load_scales(k0, nt);

    float o[4][4] = {};
    for (int32_t t0 = k0; t0 < k1; t0 += kAttnKeys) {
        store_raw_tile<F>(rk, sm, kk0, kk1, e_off);
        if (tid < kAttnKeys) {
            sm.ks[0][tid] = sc_reg.x;
            sm.ks[1][tid] = sc_reg.y;
            sm.vs[0][tid] = sc_reg.z;
            sm.vs[1][tid] = sc_reg.w;
        }
        __syncthreads();

        // Issue V global loads into registers so memory latency overlaps with QK^T MMA.
        const RawTile<F> rv = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 1, e_off);

        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t b0, b1;
                ldsm_x2(b0, b1, &sm.kv[wq * 8 + (lane & 7)][grp * 128 + ks * 16 + ((lane >> 3) & 1) * 8]);
                mma_bf16(acc, qa[ks], b0, b1);
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * sm.ks[grp][kk];
            sm.s[grp][g][kk + 1] = acc[1] * sm.ks[grp][kk + 1];
            sm.s[grp][g + 8][kk] = acc[2] * sm.ks[grp][kk];
            sm.s[grp][g + 8][kk + 1] = acc[3] * sm.ks[grp][kk + 1];
        }
        __syncthreads();

        {
            const int h = tid >> 4, kp = (tid & 15) * 2;
            float sv[2], mx = -INFINITY;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sv[e] = h < heads && kp + e < nt ? (sm.s[0][h][kp + e] + sm.s[1][h][kp + e]) * scale : -INFINITY;
                mx = fmaxf(mx, sv[e]);
            }
            __syncthreads();   // sm.s is read by all threads before sm.p reuses its union storage
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
            const float mo = sm.m[h], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float pv = sv[e] == -INFINITY ? 0.f : expf(sv[e] - mn);
                ps += pv;
                sm.p[0][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[0][kp + e]);
                sm.p[1][h][kp + e] = __float2bfloat16_rn(pv * sm.vs[1][kp + e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
            __syncwarp();
            if ((tid & 15) == 0) {
                const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                sm.alpha[h] = a;
                sm.l[h] = sm.l[h] * a + ps;
                sm.m[h] = mn;
            }
        }
        store_raw_tile<F>(rv, sm, kk0, kk1, e_off);
        __syncthreads();

        const int32_t t_next = t0 + kAttnKeys;
        const bool has_next = t_next < k1;
        if (has_next) {
            nt = min(kAttnKeys, k1 - t_next);
            k_idx0 = kk0 < nt ? key_at(t_next, kk0) : -1;
            k_idx1 = kk1 < nt ? key_at(t_next, kk1) : -1;
            rk = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 0, e_off);
            sc_reg = load_scales(t_next, nt);
        }

        {
            const float a0 = sm.alpha[g], a1 = sm.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[j][0] *= a0; o[j][1] *= a0; o[j][2] *= a1; o[j][3] *= a1;
            }
#pragma unroll
            for (int ks = 0; ks < kAttnKeys / 16; ++ks) {
                uint32_t pa[4];
                ldsm_x4(pa, &sm.p[grp][lane & 15][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b0, b1;
                    ldsm_x2_t(b0, b1, &sm.kv[ks * 16 + (lane & 15)][grp * 128 + wq * 32 + j * 8]);
                    mma_bf16(o[j], pa, b0, b1);
                }
            }
        }
        if (has_next) __syncthreads();
    }

    if constexpr (WHOLE_ROW) {
        const float l0 = sm.l[g], l1 = g + 8 < kSdsaMaxHeads ? sm.l[g + 8] : 1.f;
        if constexpr (MX8_OUT) {
            float v0[8], v1[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v0[2 * j] = o[j][0] / l0;
                v0[2 * j + 1] = o[j][1] / l0;
                v1[2 * j] = o[j][2] / l1;
                v1[2 * j + 1] = o[j][3] / l1;
            }
            const int r_glob = row_off + r;
            if (g < heads) sdsa_emit_mxfp8_block32(v0, r_glob, g, grp, wq, t, heads, mx_codes, mx_scales);
            if (g + 8 < heads) sdsa_emit_mxfp8_block32(v1, r_glob, g + 8, grp, wq, t, heads, mx_codes, mx_scales);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
                if (g < heads)
                    *reinterpret_cast<float2*>(out + ((size_t) r * heads + g) * kSdsaHeadDim + d) =
                        make_float2(o[j][0] / l0, o[j][1] / l0);
                if (g + 8 < heads)
                    *reinterpret_cast<float2*>(out + ((size_t) r * heads + g + 8) * kSdsaHeadDim + d) =
                        make_float2(o[j][2] / l1, o[j][3] / l1);
            }
        }
    } else {
        const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = grp * 128 + wq * 32 + j * 8 + 2 * t;
            if (g < heads) *reinterpret_cast<float2*>(outs + (pi + g) * kSdsaHeadDim + d) = make_float2(o[j][0], o[j][1]);
            if (g + 8 < heads)
                *reinterpret_cast<float2*>(outs + (pi + g + 8) * kSdsaHeadDim + d) = make_float2(o[j][2], o[j][3]);
        }
        if (tid < heads) parts[pi + tid] = {sm.m[tid], sm.l[tid]};
    }
}

__device__ __forceinline__ void mma_e4m3_s(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
    return (uint32_t) (uint8_t) __nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3) |
           ((uint32_t) (uint8_t) __nv_cvt_float_to_fp8(b, __NV_SATFINITE, __NV_E4M3) << 8) |
           ((uint32_t) (uint8_t) __nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3) << 16) |
           ((uint32_t) (uint8_t) __nv_cvt_float_to_fp8(d, __NV_SATFINITE, __NV_E4M3) << 24);
}

template <bool USE_CG = false>
__device__ __forceinline__ void sdsa_cp_async_16(void* smem_dst, const void* gmem_src, bool pred) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem_dst);
    const int src_bytes = pred ? 16 : 0;
    if constexpr (USE_CG)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem_src), "r"(src_bytes));
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem_src), "r"(src_bytes));
}
__device__ __forceinline__ void sdsa_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void sdsa_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

struct AttnSmemFp8 {
    alignas(16) uint8_t k[kAttnKeys][272];        //  8,704 B (272 B stride -> 32-way bank-conflict-free mma_e4m3!)
    alignas(16) uint8_t v[kAttnKeys][272];        //  8,704 B (cp.async directly from cache -> 0 register pressure!)
    float s[2][kSdsaMaxHeads][kAttnKeys];         //  4,096 B (separate from p -> deletes 1 __syncthreads()/tile!)
    alignas(16) uint8_t p[2][kSdsaMaxHeads][kAttnKeys]; // 1,024 B
    alignas(16) float sc[kAttnKeys][4];           //    512 B
    float ps_sc[2][kSdsaMaxHeads];
    float m[kSdsaMaxHeads];
    float l[kSdsaMaxHeads];
    float alpha[kSdsaMaxHeads];
};

// Native SM89+/SM121 E4M3 tensor-core SDSA attention for FP8 KV cache (MXFP8 output).
// Uses cp.async.16 directly into smem, native m16n8k32 E4M3 MMA for QK^T and P@V,
// separate sm.s/sm.p (only 4 __syncthreads()/tile), and broadcast LDS.32 + __byte_perm for V transpose.
template <bool USE_CG = false>
__device__ void attend_tiles_fp8_e4m3_mxfp8_stage(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                                  const int32_t* __restrict__ sel, int heads, int top_k, float scale,
                                                  const uint8_t* __restrict__ cache, size_t rb, uint8_t* __restrict__ mx_codes,
                                                  uint8_t* __restrict__ mx_scales, int row_off) {
    __shared__ AttnSmemFp8 sm;
    const int r = (int) blockIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int32_t k1 = (int32_t) (n > top_k ? top_k : n);
    const bool direct = n <= top_k;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int grp = warp >> 2, wq = warp & 3, g = lane >> 2, t = lane & 3;
    const int kk0 = tid >> 4, kk1 = kk0 + 16, e_off = (tid & 15) * 16;

    auto key_at = [&](int32_t base, int kk) -> int32_t {
        return direct ? (base + kk) : sel[(size_t) r * top_k + base + kk];
    };
    auto issue_k_sc = [&](int32_t t_base, int nt, int32_t& ki0, int32_t& ki1) {
        ki0 = kk0 < nt ? key_at(t_base, kk0) : -1;
        ki1 = kk1 < nt ? key_at(t_base, kk1) : -1;
        sdsa_cp_async_16<USE_CG>(&sm.k[kk0][e_off], cache + (size_t) (ki0 >= 0 ? ki0 : 0) * rb + e_off, ki0 >= 0);
        sdsa_cp_async_16<USE_CG>(&sm.k[kk1][e_off], cache + (size_t) (ki1 >= 0 ? ki1 : 0) * rb + e_off, ki1 >= 0);
        if (tid < kAttnKeys) {
            const int32_t ks_key = tid < nt ? key_at(t_base, tid) : -1;
            sdsa_cp_async_16<USE_CG>(&sm.sc[tid][0], cache + (size_t) (ks_key >= 0 ? ks_key : 0) * rb + 2 * kSdsaHeadDim,
                                     ks_key >= 0);
        }
        sdsa_cp_async_commit();
    };
    auto issue_v = [&](int32_t ki0, int32_t ki1) {
        sdsa_cp_async_16<USE_CG>(&sm.v[kk0][e_off], cache + (size_t) (ki0 >= 0 ? ki0 : 0) * rb + kSdsaHeadDim + e_off,
                                 ki0 >= 0);
        sdsa_cp_async_16<USE_CG>(&sm.v[kk1][e_off], cache + (size_t) (ki1 >= 0 ? ki1 : 0) * rb + kSdsaHeadDim + e_off,
                                 ki1 >= 0);
        sdsa_cp_async_commit();
    };

    int nt = min(kAttnKeys, k1);
    int32_t k_idx0 = -1, k_idx1 = -1;
    // Start tile 0 K+scales cp.async BEFORE Q quantization so Q load overlaps with tile 0 K fetch!
    if (k1 > 0) issue_k_sc(0, nt, k_idx0, k_idx1);

    uint32_t qa[4][4];
    float qs0 = 0.f, qs1 = 0.f;
    {
        const float* qr = q + (size_t) r * ld_q;
        float am0 = 0.f, am1 = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = grp * 128 + ks * 32 + 4 * t;
            const int d1 = d0 + 16;
            if (g < heads) {
                const float4 v0a = *reinterpret_cast<const float4*>(qr + (size_t) g * kSdsaHeadDim + d0);
                const float4 v0b = *reinterpret_cast<const float4*>(qr + (size_t) g * kSdsaHeadDim + d1);
                am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(v0a.x), fabsf(v0a.y)), fmaxf(fabsf(v0a.z), fabsf(v0a.w))));
                am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(v0b.x), fabsf(v0b.y)), fmaxf(fabsf(v0b.z), fabsf(v0b.w))));
            }
            if (g + 8 < heads) {
                const float4 v1a = *reinterpret_cast<const float4*>(qr + (size_t) (g + 8) * kSdsaHeadDim + d0);
                const float4 v1b = *reinterpret_cast<const float4*>(qr + (size_t) (g + 8) * kSdsaHeadDim + d1);
                am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v1a.x), fabsf(v1a.y)), fmaxf(fabsf(v1a.z), fabsf(v1a.w))));
                am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(v1b.x), fabsf(v1b.y)), fmaxf(fabsf(v1b.z), fabsf(v1b.w))));
            }
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        qs0 = am0 * (scale / 448.f);
        qs1 = am1 * (scale / 448.f);
        const float iq0 = am0 > 0.f ? (448.f / am0) : 0.f;
        const float iq1 = am1 > 0.f ? (448.f / am1) : 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = grp * 128 + ks * 32 + 4 * t;
            const int d1 = d0 + 16;
            const float4 v0a = g < heads ? *reinterpret_cast<const float4*>(qr + (size_t) g * kSdsaHeadDim + d0) : make_float4(0, 0, 0, 0);
            const float4 v0b = g < heads ? *reinterpret_cast<const float4*>(qr + (size_t) g * kSdsaHeadDim + d1) : make_float4(0, 0, 0, 0);
            const float4 v1a = (g + 8) < heads ? *reinterpret_cast<const float4*>(qr + (size_t) (g + 8) * kSdsaHeadDim + d0) : make_float4(0, 0, 0, 0);
            const float4 v1b = (g + 8) < heads ? *reinterpret_cast<const float4*>(qr + (size_t) (g + 8) * kSdsaHeadDim + d1) : make_float4(0, 0, 0, 0);
            qa[ks][0] = pack_e4m3x4(v0a.x * iq0, v0a.y * iq0, v0a.z * iq0, v0a.w * iq0);
            qa[ks][1] = pack_e4m3x4(v1a.x * iq1, v1a.y * iq1, v1a.z * iq1, v1a.w * iq1);
            qa[ks][2] = pack_e4m3x4(v0b.x * iq0, v0b.y * iq0, v0b.z * iq0, v0b.w * iq0);
            qa[ks][3] = pack_e4m3x4(v1b.x * iq1, v1b.y * iq1, v1b.z * iq1, v1b.w * iq1);
        }
    }
    if (tid < kSdsaMaxHeads) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }

    float o[4][4] = {};
    for (int32_t t0 = 0; t0 < k1; t0 += kAttnKeys) {
        // Launch V cp.async BEFORE waiting on K so V overlaps with QK^T + Softmax!
        issue_v(k_idx0, k_idx1);
        sdsa_cp_async_wait<1>();
        __syncthreads();

        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k[wq * 8 + g][grp * 128 + ks * 32 + 4 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k[wq * 8 + g][grp * 128 + ks * 32 + 16 + 4 * t]);
                mma_e4m3_s(acc, qa[ks], b0, b1);
            }
            const int kk = wq * 8 + 2 * t;
            sm.s[grp][g][kk] = acc[0] * (qs0 * sm.sc[kk][grp]);
            sm.s[grp][g][kk + 1] = acc[1] * (qs0 * sm.sc[kk + 1][grp]);
            sm.s[grp][g + 8][kk] = acc[2] * (qs1 * sm.sc[kk][grp]);
            sm.s[grp][g + 8][kk + 1] = acc[3] * (qs1 * sm.sc[kk + 1][grp]);
        }
        __syncthreads();

        {
            const int h = tid >> 4, kp = (tid & 15) * 2;
            const int cur_nt = t0 + kAttnKeys <= k1 ? kAttnKeys : k1 - t0;
            float sv[2], mx = -INFINITY;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                sv[e] = h < heads && kp + e < cur_nt ? (sm.s[0][h][kp + e] + sm.s[1][h][kp + e]) : -INFINITY;
                mx = fmaxf(mx, sv[e]);
            }
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
            const float mo = sm.m[h], mn = fmaxf(mo, mx);
            const float pv0 = sv[0] == -INFINITY ? 0.f : expf(sv[0] - mn);
            const float pv1 = sv[1] == -INFINITY ? 0.f : expf(sv[1] - mn);
            float ps = pv0 + pv1;
            const float p0a = pv0 * sm.sc[kp + 0][2], p0b = pv1 * sm.sc[kp + 1][2];
            const float p1a = pv0 * sm.sc[kp + 0][3], p1b = pv1 * sm.sc[kp + 1][3];
            float am_p0 = fmaxf(p0a, p0b), am_p1 = fmaxf(p1a, p1b);
#pragma unroll
            for (int o2 = 8; o2; o2 >>= 1) {
                ps += __shfl_xor_sync(0xffffffffu, ps, o2);
                am_p0 = fmaxf(am_p0, __shfl_xor_sync(0xffffffffu, am_p0, o2));
                am_p1 = fmaxf(am_p1, __shfl_xor_sync(0xffffffffu, am_p1, o2));
            }
            const float inv_p0 = am_p0 > 0.f ? (448.f / am_p0) : 0.f;
            const float inv_p1 = am_p1 > 0.f ? (448.f / am_p1) : 0.f;
            sm.p[0][h][kp + 0] = (uint8_t) __nv_cvt_float_to_fp8(p0a * inv_p0, __NV_SATFINITE, __NV_E4M3);
            sm.p[0][h][kp + 1] = (uint8_t) __nv_cvt_float_to_fp8(p0b * inv_p0, __NV_SATFINITE, __NV_E4M3);
            sm.p[1][h][kp + 0] = (uint8_t) __nv_cvt_float_to_fp8(p1a * inv_p1, __NV_SATFINITE, __NV_E4M3);
            sm.p[1][h][kp + 1] = (uint8_t) __nv_cvt_float_to_fp8(p1b * inv_p1, __NV_SATFINITE, __NV_E4M3);
            if ((tid & 15) == 0) {
                const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                sm.alpha[h] = a;
                sm.l[h] = sm.l[h] * a + ps;
                sm.m[h] = mn;
                sm.ps_sc[0][h] = am_p0 * (1.f / 448.f);
                sm.ps_sc[1][h] = am_p1 * (1.f / 448.f);
            }
        }
        // Wait for V cp.async; then launch NEXT tile's K+scales BEFORE P@V MMA so next K overlaps with P@V!
        sdsa_cp_async_wait<0>();
        __syncthreads();
        const int32_t t_next = t0 + kAttnKeys;
        const bool has_next = t_next < k1;
        if (has_next) {
            nt = min(kAttnKeys, k1 - t_next);
            issue_k_sc(t_next, nt, k_idx0, k_idx1);
        }

        {
            const float a0 = sm.alpha[g], a1 = sm.alpha[g + 8];
            const float psc0 = sm.ps_sc[grp][g], psc1 = sm.ps_sc[grp][g + 8];
            uint32_t pa[4];
            pa[0] = *reinterpret_cast<const uint32_t*>(&sm.p[grp][g][4 * t]);
            pa[1] = *reinterpret_cast<const uint32_t*>(&sm.p[grp][g + 8][4 * t]);
            pa[2] = *reinterpret_cast<const uint32_t*>(&sm.p[grp][g][16 + 4 * t]);
            pa[3] = *reinterpret_cast<const uint32_t*>(&sm.p[grp][g + 8][16 + 4 * t]);
            const uint32_t bsel = (uint32_t) (g & 3) | ((uint32_t) ((g & 3) + 4) << 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d4 = grp * 128 + wq * 32 + j * 8 + (g & 4);
                const uint32_t r0 = *reinterpret_cast<const uint32_t*>(&sm.v[4 * t + 0][d4]);
                const uint32_t r1 = *reinterpret_cast<const uint32_t*>(&sm.v[4 * t + 1][d4]);
                const uint32_t r2 = *reinterpret_cast<const uint32_t*>(&sm.v[4 * t + 2][d4]);
                const uint32_t r3 = *reinterpret_cast<const uint32_t*>(&sm.v[4 * t + 3][d4]);
                const uint32_t b0 = __byte_perm(__byte_perm(r0, r1, bsel), __byte_perm(r2, r3, bsel), 0x5410u);
                const uint32_t s0 = *reinterpret_cast<const uint32_t*>(&sm.v[16 + 4 * t + 0][d4]);
                const uint32_t s1 = *reinterpret_cast<const uint32_t*>(&sm.v[16 + 4 * t + 1][d4]);
                const uint32_t s2 = *reinterpret_cast<const uint32_t*>(&sm.v[16 + 4 * t + 2][d4]);
                const uint32_t s3 = *reinterpret_cast<const uint32_t*>(&sm.v[16 + 4 * t + 3][d4]);
                const uint32_t b1 = __byte_perm(__byte_perm(s0, s1, bsel), __byte_perm(s2, s3, bsel), 0x5410u);
                float ot[4] = {};
                mma_e4m3_s(ot, pa, b0, b1);
                o[j][0] = o[j][0] * a0 + ot[0] * psc0;
                o[j][1] = o[j][1] * a0 + ot[1] * psc0;
                o[j][2] = o[j][2] * a1 + ot[2] * psc1;
                o[j][3] = o[j][3] * a1 + ot[3] * psc1;
            }
        }
        if (has_next) __syncthreads();
    }

    const float l0 = sm.l[g], l1 = g + 8 < kSdsaMaxHeads ? sm.l[g + 8] : 1.f;
    float v0[8], v1[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v0[2 * j] = o[j][0] / l0;
        v0[2 * j + 1] = o[j][1] / l0;
        v1[2 * j] = o[j][2] / l1;
        v1[2 * j + 1] = o[j][3] / l1;
    }
    const int r_glob = row_off + r;
    if (g < heads) sdsa_emit_mxfp8_block32(v0, r_glob, g, grp, wq, t, heads, mx_codes, mx_scales);
    if (g + 8 < heads) sdsa_emit_mxfp8_block32(v1, r_glob, g + 8, grp, wq, t, heads, mx_codes, mx_scales);
}

// Block per (head, row), 256 threads (1 per head dim): computes per-head chunk weights once in smem, reduces coalesced,
// and writes fp32 (Q8 == false) or bit-exact Q8_1 blocks (Q8 == true, 1 warp = 32 values = 1 block).
template <bool Q8>
__device__ void merge_stage(const int32_t* __restrict__ pos, int heads, int top_k, int chunks,
                            const Part* __restrict__ parts, const float* __restrict__ outs, float* __restrict__ out,
                            ::basalt::kernels::Q81Fm* __restrict__ out_q8, int r0) {
    const int h = (int) blockIdx.x, rs = (int) blockIdx.y, r = r0 + rs;
    const int d = (int) threadIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    const int nc = (int) ((nk + kAttnChunk - 1) / kAttnChunk);
    __shared__ float s_a[kMaxCachedChunks];
    __shared__ float s_M, s_L;
    if (d == 0) {
        float M = -INFINITY;
        for (int c = 0; c < nc; ++c) M = fmaxf(M, parts[((size_t) rs * chunks + c) * kSdsaMaxHeads + h].m);
        float L = 0.f;
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            const float a = expf(parts[pi].m - M);
            if (c < kMaxCachedChunks) s_a[c] = a;
            L += parts[pi].l * a;
        }
        s_M = M;
        s_L = L;
    }
    __syncthreads();
    const float M = s_M, L = s_L;
    float O = 0.f;
    if (nc <= kMaxCachedChunks) {
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            O += outs[pi * kSdsaHeadDim + d] * s_a[c];
        }
    } else {
        for (int c = 0; c < nc; ++c) {
            const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads + h;
            O += outs[pi * kSdsaHeadDim + d] * expf(parts[pi].m - M);
        }
    }
    const float val = O / L;
    if constexpr (Q8) {
        const size_t blk_idx = ((size_t) r * heads + h) * (kSdsaHeadDim / 32) + (size_t) (d >> 5);
        ::basalt::kernels::q8_1_store_fm(val, out_q8, blk_idx, d & 31);
    } else {
        out[((size_t) r * heads + h) * kSdsaHeadDim + d] = val;
    }
}

}  // namespace
}  // namespace basalt::models::mistral5
