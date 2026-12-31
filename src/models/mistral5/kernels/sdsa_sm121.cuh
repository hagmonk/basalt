// SM121 native E4M3 tensor-core SDSA prefill attention (direct 128x4 MXFP8 output) and 8-bit E4M4 long-context
// indexer scoring/top-k (>32K). Included by sdsa.cu inside namespace basalt::models::mistral5.
#pragma once

namespace basalt::models::mistral5 {
namespace {

constexpr int kSm121ScoreRows = 32;
constexpr int kSm121ScoreKeys = 128;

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

__device__ __forceinline__ void mma_e4m3_sm121(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ uint32_t pack_e4m3x4_sm121(float a, float b, float c, float d) {
    return (uint32_t) (uint8_t) __nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3) |
           ((uint32_t) (uint8_t) __nv_cvt_float_to_fp8(b, __NV_SATFINITE, __NV_E4M3) << 8) |
           ((uint32_t) (uint8_t) __nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3) << 16) |
           ((uint32_t) (uint8_t) __nv_cvt_float_to_fp8(d, __NV_SATFINITE, __NV_E4M3) << 24);
}

template <bool USE_CG = true>
__device__ __forceinline__ void sdsa_cp_async_16_sm121(void* smem_dst, const void* gmem_src, bool pred) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem_dst);
    const int src_bytes = pred ? 16 : 0;
    if constexpr (USE_CG)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem_src), "r"(src_bytes));
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem_src), "r"(src_bytes));
}

struct AttnSmemFp8Sm121 {
    alignas(16) uint8_t k[kAttnKeys][272];
    alignas(16) uint8_t v[kAttnKeys][272];
    float s[2][kSdsaMaxHeads][kAttnKeys];
    alignas(16) uint8_t p[2][kSdsaMaxHeads][kAttnKeys];
    alignas(16) float sc[kAttnKeys][4];
    float ps_sc[2][kSdsaMaxHeads];
    float m[kSdsaMaxHeads];
    float l[kSdsaMaxHeads];
    float alpha[kSdsaMaxHeads];
};

template <bool USE_CG = false>
__global__ void __launch_bounds__(256, 3)
attend_rows_fp8_e4m3_mxfp8_kernel(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                  const int32_t* __restrict__ sel, int heads, int top_k, float scale,
                                  const uint8_t* __restrict__ cache, size_t rb, uint8_t* __restrict__ mx_codes,
                                  uint8_t* __restrict__ mx_scales, int row_off, int rows, int num_sms) {
    ::basalt::kernels::pdl_wait();
    __shared__ AttnSmemFp8Sm121 sm;
    int r = (int) blockIdx.x;
    if (num_sms > 0) {
        const int wave_sz = num_sms * 3;
        const int wave_base = (r / wave_sz) * wave_sz;
        if (rows - wave_base >= wave_sz) {
            const int in_w = r - wave_base;
            r = wave_base + (in_w % num_sms) * 3 + (in_w / num_sms);
        }
    }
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
        sdsa_cp_async_16_sm121<USE_CG>(&sm.k[kk0][e_off], cache + (size_t) (ki0 >= 0 ? ki0 : 0) * rb + e_off, ki0 >= 0);
        sdsa_cp_async_16_sm121<USE_CG>(&sm.k[kk1][e_off], cache + (size_t) (ki1 >= 0 ? ki1 : 0) * rb + e_off, ki1 >= 0);
        if (tid < kAttnKeys) {
            const int32_t ks_key = tid < nt ? key_at(t_base, tid) : -1;
            sdsa_cp_async_16_sm121<USE_CG>(&sm.sc[tid][0], cache + (size_t) (ks_key >= 0 ? ks_key : 0) * rb + 2 * kSdsaHeadDim,
                                           ks_key >= 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    auto issue_v = [&](int32_t ki0, int32_t ki1) {
        sdsa_cp_async_16_sm121<USE_CG>(&sm.v[kk0][e_off], cache + (size_t) (ki0 >= 0 ? ki0 : 0) * rb + kSdsaHeadDim + e_off,
                                       ki0 >= 0);
        sdsa_cp_async_16_sm121<USE_CG>(&sm.v[kk1][e_off], cache + (size_t) (ki1 >= 0 ? ki1 : 0) * rb + kSdsaHeadDim + e_off,
                                       ki1 >= 0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    int nt = min(kAttnKeys, k1);
    int32_t k_idx0 = -1, k_idx1 = -1;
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
        // Bound the reciprocal away from FLT_MAX overflow on subnormal tiles far below the running
        // softmax max so 0 * inv cannot produce NaN (matching kTcMinAmax in sdsa_attend_tc.cuh).
        constexpr float kSm121MinAmax = 0x1p-119f;
        qs0 = am0 * (scale / 448.f);
        qs1 = am1 * (scale / 448.f);
        const float iq0 = am0 >= kSm121MinAmax ? (448.f / am0) : 0.f;
        const float iq1 = am1 >= kSm121MinAmax ? (448.f / am1) : 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = grp * 128 + ks * 32 + 4 * t;
            const int d1 = d0 + 16;
            const float4 v0a = g < heads ? *reinterpret_cast<const float4*>(qr + (size_t) g * kSdsaHeadDim + d0) : make_float4(0, 0, 0, 0);
            const float4 v0b = g < heads ? *reinterpret_cast<const float4*>(qr + (size_t) g * kSdsaHeadDim + d1) : make_float4(0, 0, 0, 0);
            const float4 v1a = (g + 8) < heads ? *reinterpret_cast<const float4*>(qr + (size_t) (g + 8) * kSdsaHeadDim + d0) : make_float4(0, 0, 0, 0);
            const float4 v1b = (g + 8) < heads ? *reinterpret_cast<const float4*>(qr + (size_t) (g + 8) * kSdsaHeadDim + d1) : make_float4(0, 0, 0, 0);
            qa[ks][0] = pack_e4m3x4_sm121(v0a.x * iq0, v0a.y * iq0, v0a.z * iq0, v0a.w * iq0);
            qa[ks][1] = pack_e4m3x4_sm121(v1a.x * iq1, v1a.y * iq1, v1a.z * iq1, v1a.w * iq1);
            qa[ks][2] = pack_e4m3x4_sm121(v0b.x * iq0, v0b.y * iq0, v0b.z * iq0, v0b.w * iq0);
            qa[ks][3] = pack_e4m3x4_sm121(v1b.x * iq1, v1b.y * iq1, v1b.z * iq1, v1b.w * iq1);
        }
    }
    if (tid < kSdsaMaxHeads) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }

    float o[4][4] = {};
    for (int32_t t0 = 0; t0 < k1; t0 += kAttnKeys) {
        issue_v(k_idx0, k_idx1);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();

        {
            float acc[4] = {};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.k[wq * 8 + g][grp * 128 + ks * 32 + 4 * t]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.k[wq * 8 + g][grp * 128 + ks * 32 + 16 + 4 * t]);
                mma_e4m3_sm121(acc, qa[ks], b0, b1);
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
            const float inv_p0 = am_p0 >= kSm121MinAmax ? (448.f / am_p0) : 0.f;
            const float inv_p1 = am_p1 >= kSm121MinAmax ? (448.f / am_p1) : 0.f;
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
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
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
                mma_e4m3_sm121(ot, pa, b0, b1);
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

__global__ void __launch_bounds__(256)
idx_pack_keys_kernel(const uint8_t* __restrict__ src, int64_t cs, const int32_t* __restrict__ pos_last,
                     int64_t max_keys, uint8_t* __restrict__ dst) {
    ::basalt::kernels::pdl_wait();
    const int64_t n_keys = min(max_keys, (int64_t) pos_last[0] + 1);
    const int64_t k = (int64_t) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (k >= n_keys) return;
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + (size_t) k * (size_t) cs);
    uint32_t* dp = reinterpret_cast<uint32_t*>(dst + (size_t) k * 144u);
    dp[lane] = sp[lane];
    if (lane == 0) dp[32] = sp[32];
}

template <bool Packed144 = false>
__global__ void __launch_bounds__(256, 2)
idx_scores_u8_kernel(const float* __restrict__ qf, const float* __restrict__ qw,
                     const int32_t* __restrict__ pos, int rows, int top_k,
                     const uint8_t* __restrict__ idx, int64_t cs,
                     uint8_t* __restrict__ scores, int64_t ld, int tiles) {
    ::basalt::kernels::pdl_wait();
    const int r0 = blockIdx.x * kSm121ScoreRows, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int64_t key0 = (int64_t) blockIdx.y * kSm121ScoreKeys * tiles;
    __shared__ int64_t s_n;
    if (threadIdx.x == 0) {
        int64_t n = 0;
        for (int i = 0; i < kSm121ScoreRows && r0 + i < rows; ++i) {
            const int64_t ni = (int64_t) pos[r0 + i] + 1;
            if (ni > top_k && ni > n) n = ni;
        }
        s_n = n;
    }
    __shared__ __align__(16) uint32_t stage[2][128][36];
    __syncthreads();
    if (key0 >= s_n) return;
    auto fetch = [&](int buf, int64_t base) {
        if constexpr (Packed144) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx16 = threadIdx.x + 256 * j;
                const int kk = idx16 >> 3, c4 = idx16 & 7;
                const int64_t i = base + kk;
                const uint8_t* p = idx + (size_t) min(i, s_n - 1) * 144u + c4 * 16;
                const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&stage[buf][kk][c4 * 4]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr), "l"(p), "r"(i < s_n ? 16 : 0) : "memory");
            }
            if (threadIdx.x < 128) {
                const int kk = threadIdx.x;
                const int64_t i = base + kk;
                const uint8_t* p = idx + (size_t) min(i, s_n - 1) * 144u + 128;
                const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&stage[buf][kk][32]));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(addr), "l"(p), "r"(i < s_n ? 4 : 0) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else {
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
        }
    };
    fetch(0, key0);
    for (int i = threadIdx.x; i < 4096; i += 256) {
        const int ar = i / 32;
        uint32_t w = 0;
        if (r0 + ar / 4 < rows) {
            const float4 v = reinterpret_cast<const float4*>(qf + (size_t) r0 * 512)[i];
            w = pack_e4m3x4_sm121(v.x, v.y, v.z, v.w);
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
                        mma_e4m3_sm121(acc[j][0], aq[0][z], x, y);
                        mma_e4m3_sm121(acc[j][1], aq[1][z], x, y);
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
                    auto f_to_u8 = [](float v) -> uint8_t {
                        if (v <= 0.f) return 0u;
                        const uint16_t h = __half_as_ushort(__float2half_rn(fminf(v, 65504.f)));
                        if (h < 0x2400u) return 1u;
                        if (h >= 0x63C0u) return 255u;
                        return (uint8_t) (1u + ((h - 0x2400u) >> 6));
                    };
                    const uint64_t pair16 = (uint64_t) f_to_u8(vals[0]) | ((uint64_t) f_to_u8(vals[1]) << 8);
                    u8_bits |= pair16 << (j4 * 16);
                }
            }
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

__device__ __forceinline__ int block_excl_scan_u8(int32_t* ws, int val, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int wv = lane < 16 ? ws[lane] : 0;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += y;
        }
        if (lane < 16) ws[lane] = wv;
    }
    __syncthreads();
    total = ws[15];
    return (warp > 0 ? ws[warp - 1] : 0) + x - val;
}

__global__ void __launch_bounds__(512, 3)
idx_topk_u8_kernel(const uint8_t* __restrict__ scores, int64_t ld, const int32_t* __restrict__ pos, int top_k,
                   int32_t* __restrict__ sel) {
    ::basalt::kernels::pdl_wait();
    const int r = blockIdx.x, t = threadIdx.x;
    const int64_t n = (int64_t) pos[r] + 1;
    if (n <= top_k) return;
    const uint8_t* s = scores + (size_t) r * ld;
    int32_t* out = sel + (size_t) r * top_k;

    __shared__ uint32_t hist[256];
    __shared__ int32_t wsum[16];
    __shared__ int32_t wt[16];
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

    uint32_t zero_cnt = 0u;
    for (int64_t j = 0; j < n; j += 8192) {
        const int64_t i = j + (int64_t) t * 16;
        uint8_t v[16];
        load16(i, v);
#pragma unroll
        for (int m = 0; m < 16; ++m)
            if (i + m < n) {
                if (v[m] == 0u) ++zero_cnt;
                else atomicAdd(&hist[v[m]], 1u);
            }
    }
    const uint32_t wz = __reduce_add_sync(0xffffffffu, zero_cnt);
    if ((t & 31) == 0 && wz > 0u) atomicAdd(&hist[0], wz);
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

    const uint32_t cut = s_cut, need = s_need;
    int ties_taken = 0, out_base = 0;
    for (int64_t j = 0; j < n; j += 8192) {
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
        const int eq_off = ties_taken + block_excl_scan_u8(wt, eq_cnt, eq_tot);
        ties_taken += eq_tot;
        int keep_eq = 0;
        if (eq_off < (int) need) {
            const int rem = (int) need - eq_off;
            keep_eq = eq_cnt < rem ? eq_cnt : rem;
        }
        int keep_tot = 0;
        int dst = out_base + block_excl_scan_u8(wsum, hi_cnt + keep_eq, keep_tot);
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
}  // namespace basalt::models::mistral5
