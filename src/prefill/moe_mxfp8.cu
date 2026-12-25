// src/prefill/moe_mxfp8.cu - see include/basalt/prefill/moe_mxfp8.hpp.
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::prefill::mxfp8 {
namespace {

constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;
constexpr int kBT = kBlockTiles * kTileTokens;   // 128 tokens per CTA
constexpr int kBR = 128;                         // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kBK = 128;                         // 128 K per stage (= 1 block_mxfp8 = 4 x k32 MMA)
constexpr int kThreads = 256;                    // 8 warps: 2 (tokens) x 4 (weight rows)
constexpr int kNS = 2;                           // double-buffered cp.async stages
constexpr int kBlockBytes = 132;                 // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3
constexpr int kBRowStride = 144;                 // 16B-aligned staging per weight row (covers pad <= 12 + 132)
constexpr int kACodeBytes = kBT * kBK;           // 16384 B
constexpr int kAScaleBytes = kBT * 4;            // 512 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage = kACodeBytes + kAScaleBytes;
constexpr int kBStage = kBR * kBRowStride;       // 18432 B
constexpr int kSmemBytes = kNS * (kAStage + kBStage);   // 70656 B (< 99 KiB)
// MXFP4 weights (ggml block_mxfp4: a UE8M0 scale, then 16 bytes of E2M1 pairs, value j low nibble of byte j and value
// j + 16 its high nibble): a stage's 4 blocks a row land raw, and the MMA takes them as E2M1 (kind::mxf8f6f4 with B
// in E2M1, a code in bits 5..2 of its byte): the k32 step's b0 (values 4t..4t+3) and b1 (values 16+4t..16+4t+3) are the
// low and high nibbles of the same 4 bytes, each moved into place by a shift and a mask.
constexpr int kB4Block = 17;
constexpr int kB4Row = 4 * kB4Block;                      // 68 B a row a stage
constexpr int kB4Stage = kBR * kB4Row;                    // 8704 B
constexpr int kTileTokensW4 = 48;
constexpr int kBlockTilesW4 = 2;
constexpr int kBT4 = kBlockTilesW4 * kTileTokensW4;      // 96 tokens per CTA
static_assert(kBT == kBlockTokens, "non-W4 block tokens must match the header's kBlockTokens");
static_assert(kBT4 == kBlockTokensW4, "W4 block tokens must match the header's kBlockTokensW4");
constexpr int kACodeBytes4 = kBT4 * kBK;                 // 12288 B
constexpr int kAScaleBytes4 = kBT4 * 4;                  // 384 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage4 = kACodeBytes4 + kAScaleBytes4;
constexpr int kNS4 = 2;
constexpr int kSmemBytes4 = kNS4 * (kAStage4 + kB4Stage);   // 42752 B

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }
size_t scale_off_w4(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) (cols >> 1) + 15) & ~(size_t) 15; }

__device__ __forceinline__ int swa4(int rr, int lb) { return rr * 64 + (lb ^ ((rr & 3) << 4)); }

__device__ __forceinline__ uint8_t cvt_f32x2_e2m1(float lo, float hi) {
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

template <unsigned short BID>
__device__ __forceinline__ void mma_mxf4_2x(float* c, const unsigned* a, unsigned b0, unsigned b1,
                                            unsigned sfa, unsigned sfb) {
#if __CUDA_ARCH__ >= 1200
    constexpr unsigned short kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(BID), "h"(kTid), "r"(sfb), "h"(BID), "h"(kTid));
#else
    (void) c; (void) a; (void) b0; (void) b1; (void) sfa; (void) sfb;
#endif
}

__device__ __forceinline__ void mma_nvf4_4x(float* c, const unsigned* a, unsigned b0, unsigned b1,
                                            unsigned sfa, unsigned sfb) {
#if __CUDA_ARCH__ >= 1200
    constexpr unsigned short kBid = 0, kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
#else
    (void) c; (void) a; (void) b0; (void) b1; (void) sfa; (void) sfb;
#endif
}

__device__ __forceinline__ void ldsm2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    unsigned s;
    asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }\n" : "=r"(s) : "l"(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(s), "l"(src));
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ int swa(int rr, int lb) { return rr * kBK + (lb ^ ((rr & 7) << 4)); }

// B's type: E4M3, or E2M1 (a code in bits 5..2 of each byte, the rest zero).
template <int KS, bool BF4 = false>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
    constexpr unsigned short kBid = (unsigned short) KS;
    constexpr unsigned short kTid = 0;
    if constexpr (BF4)
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
    else
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

// ---------------------------------------------------------------------------------------- planning & quantizer

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off,
                                   int block_tokens) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + block_tokens - 1) / block_tokens;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}

// GELU in its tanh form, as the decode path's grouped experts
__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

// One warp's 128 contiguous elements of row r (4 MXFP8 32-element blocks, 4 elements a lane) as E4M3 codes and UE8M0
// block scales: packed uint32_t (4x E4M3) stores and one coalesced uint32_t (4x UE8M0) scale store a warp.
__device__ __forceinline__ void store_mxfp8_4(float4 v, int64_t r, int64_t cols, int g, int lane, uint8_t* __restrict__ codes,
                                              uint8_t* __restrict__ scales) {
    const int col = (g << 7) + (lane << 2);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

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

    const uint16_t p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = (uint32_t) p0 | ((uint32_t) p1 << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// One warp processes 128 contiguous elements of a row via vectorized float4 / uint2 loads.
// `first` / `end` (device): only rows [*first, *end), block x being row *first + x; null: rows [0, rows).
// `ids` (device, optional): row r reads row ids[r] of x.
template <typename T>
__global__ void quantize_mxfp8_kernel(const T* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                      const int32_t* __restrict__ first, const int32_t* __restrict__ end,
                                      const int32_t* __restrict__ ids) {
    const int gpr = (int) (cols >> 7);   // 128-element groups per row
    const int64_t r = (int64_t) blockIdx.x + (first ? (int64_t) *first : 0);
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= (end ? (int64_t) *end : rows) || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const int64_t src = ids ? (int64_t) ids[r] : r;

    float4 v;
    if constexpr (sizeof(T) == 4) {
        v = *reinterpret_cast<const float4*>(x + src * ld + col);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + src * ld + col);
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    store_mxfp8_4(v, r, cols, g, lane, codes, scales);
}

__global__ void quantize_mxfp4_split_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                            uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int nblks = (int) (cols >> 5);
    const int64_t r = (int64_t) blockIdx.x;
    const int blk = (int) blockIdx.y * (blockDim.x >> 4) + (int) (threadIdx.x >> 4);
    if (r >= rows || blk >= nblks) return;
    const int t = threadIdx.x & 15;
    const float* xr = x + r * ld + (blk << 5);
    const float lo = xr[t];
    const float hi = xr[t + 16];
    float amax = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 6.0f));
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        e = max(-127, min(127, e));
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    codes[r * (cols >> 1) + (blk << 4) + t] = cvt_f32x2_e2m1(lo * inv, hi * inv);
    if (t == 0) scales[r * nblks + blk] = sb;
}

__global__ void quantize_nvfp4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int nblks = (int) (cols >> 4);
    const int64_t r = (int64_t) blockIdx.x;
    const int blk = (int) blockIdx.y * (blockDim.x >> 4) + (int) (threadIdx.x >> 4);
    if (r >= rows || blk >= nblks) return;
    const int t = threadIdx.x & 15;
    const float v = x[r * ld + (blk << 4) + t];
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
    if ((t & 1) == 0) codes[r * (cols >> 1) + (blk << 3) + (t >> 1)] = cvt_f32x2_e2m1(v * inv, v_odd * inv);
    if (t == 0) scales[r * nblks + blk] = sb;
}

__device__ __forceinline__ uint8_t ue8m0_to_ue4m3_boost6(uint8_t sb) {
    const int e = (int) sb - 114;
    const uint32_t hi = (uint32_t) min(e, 15) << 3;
    const uint32_t d = (uint32_t) (114 - (int) sb);
    const uint32_t lo = d < 3u ? (4u >> d) : 0u;
    return (uint8_t) (e >= 1 ? hi : lo);
}

__global__ void quantize_nvfp4_split_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                            uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    // 16 half-warps/block, one half-warp (16 lanes) per 32-value ggml block:
    // lanes 0..7 -> sub-block 0 ({0..7, 16..23}, bytes 0..7), lanes 8..15 -> sub-block 1 ({8..15, 24..31}, bytes 8..15).
    const int nblks32 = (int) (cols >> 5);
    const int64_t r = (int64_t) blockIdx.x;
    const int blk = (int) blockIdx.y * (blockDim.x >> 4) + (int) (threadIdx.x >> 4);
    if (r >= rows || blk >= nblks32) return;
    const int t = threadIdx.x & 15;
    const int sub = t >> 3;   // 0 or 1
    const float* xr = x + r * ld + (blk << 5);
    const float lo = xr[t];
    const float hi = xr[t + 16];
    float amax = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        sb = (uint8_t) __nv_cvt_float_to_fp8(fminf(amax * (8.0f / 6.0f), 448.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
        const float sr = __half2float(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3));
        inv = sr > 0.0f ? (8.0f / sr) : 0.0f;
    }
    codes[r * (cols >> 1) + (blk << 4) + t] = cvt_f32x2_e2m1(lo * inv, hi * inv);
    if ((t & 7) == 0) scales[r * (cols >> 4) + blk * 2 + sub] = sb;
}

// The clamped SwiGLU of the prompt path's dense FFN (llama.cpp's MMQ quantizer's clamped_swiglu_val, fast exp), each row's
// n_ff values then quantized as quantize_mxfp8_kernel quantizes a row: gate [rows][2 n_ff] (gate, then up) when up is
// null, else gate and up [rows][n_ff].
__global__ void swiglu_clamped_mxfp8_kernel(const float* __restrict__ gate, const float* __restrict__ up, int64_t rows,
                                            int64_t n_ff, float limit, uint8_t* __restrict__ codes,
                                            uint8_t* __restrict__ scales) {
    const int gpr = (int) (n_ff >> 7);
    const int64_t r = blockIdx.x;
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= rows || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const float4 gv = *reinterpret_cast<const float4*>(gate + r * (up ? n_ff : 2 * n_ff) + col);
    const float4 uv = up ? *reinterpret_cast<const float4*>(up + r * n_ff + col)
                         : *reinterpret_cast<const float4*>(gate + r * 2 * n_ff + n_ff + col);
    const auto h = [limit](float gx, float ux) {
        gx = fminf(gx, limit);
        ux = fminf(fmaxf(ux, -limit), limit);
        return __fdiv_rn(gx, 1.0f + __expf(-gx)) * ux;
    };
    store_mxfp8_4(make_float4(h(gv.x, uv.x), h(gv.y, uv.y), h(gv.z, uv.z), h(gv.w, uv.w)), r, n_ff, g, lane, codes, scales);
}

// ---------------------------------------------------------------------------------------- GEMM

struct GemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids;
    float* dst;
    uint16_t* dst_f16;
    uint16_t* dst_bf16;
    int64_t ld_dst;
    int n, w_cols, half, row_tiles, swizzle_n, swizzle_blocks;
    float gate_softcap, up_softcap;
    bool gelu;
    uint8_t* mx_codes;   // the plain product's squared-ReLU rows as MXFP8 (or MXFP4/NVFP4) planes, in place of dst
    uint8_t* mx_scales;
    float relu2_cap;
    bool relu2_mxfp4;
    bool relu2_nvfp4;
    const uint8_t* b_scales;
    float out_scale;
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

template <bool GATHER, bool SWIGLU, bool W4, bool NeuronMajor = false>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                           int brow0, int cnt, int first, const uint8_t* a_codes,
                                           const uint8_t* a_scales, int w_cols, const uint8_t* w_src,
                                           size_t row_bytes, int rb, int half) {
    constexpr int Tile = W4 ? kTileTokensW4 : kTileTokens;
    constexpr int ACodeBytes = W4 ? kACodeBytes4 : kACodeBytes;
    constexpr int AStage = W4 ? kAStage4 : kAStage;
    constexpr int NS = W4 ? kNS4 : kNS;
    constexpr int BStage = W4 ? kB4Stage : kBStage;
    uint8_t* as = smem + stage * AStage;
    uint8_t* bs = smem + NS * AStage + stage * BStage;
    const int n_rows = ntiles * Tile;
    for (int i = threadIdx.x; i < n_rows * 8; i += kThreads) {
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa(r, q << 4), a_codes + (size_t) src_row * (size_t) w_cols + (size_t) kt * kBK + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async4(as + ACodeBytes + r * 4, a_scales + (size_t) src_row * (size_t) (w_cols >> 5) + (size_t) kt * 4);
    }
    if constexpr (NeuronMajor) {
        const int pitch = half * 2;
#pragma unroll
        for (int i = threadIdx.x; i < kBK * kBR / 32; i += kThreads) {
            const int k = kt * kBK + i / 4;
#if __CUDA_ARCH__ == 1210
            const int dst = i ^ ((k >> 1) & 3);
#else
            const int dst = i;
#endif
            cp_async16(bs + 16 * dst, w_src + (size_t) k * half + rb * 64 + (i % 4) * 16);
        }
        if (threadIdx.x < 32) {
            const int b = kt * 4 + threadIdx.x / 8;
            cp_async16(bs + 8192 + threadIdx.x * 16,
                       w_src + (size_t) w_cols * half + b * pitch + rb * kBR + (threadIdx.x % 8) * 16);
        }
    } else if constexpr (W4) {
        for (int i = threadIdx.x; i < kBR * (kB4Row / 4); i += kThreads) {
            const int row = i / (kB4Row / 4), w = i - row * (kB4Row / 4);
            cp_async4(bs + row * kB4Row + 4 * w,
                      w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kB4Row + 4 * w);
        }
    } else {
        for (int i = threadIdx.x; i < kBR * 9; i += kThreads) {
            const int row = i / 9, part = i - row * 9;
            const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes + (size_t) kt * kBlockBytes;
            const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
            cp_async16(bs + row * kBRowStride + part * 16, src_al + part * 16);
        }
    }
}

template <bool GATHER, bool SWIGLU, bool W4, bool NeuronMajor = false>
__global__ __launch_bounds__(kThreads, W4 ? 2 : 1) void gemm_kernel(const GemmArgs a) {
    constexpr int BT = W4 ? kBT4 : kBT;
    constexpr int Tile = W4 ? kTileTokensW4 : kTileTokens;
    constexpr int BlockTiles = W4 ? kBlockTilesW4 : kBlockTiles;
    constexpr int MT = Tile / 16;
    static_assert(!W4 || (MT >= 1 && MT <= 3), "W4 LiveMT dispatch covers 1..3 16-token steps per tile");
    constexpr int ACodeBytes = W4 ? kACodeBytes4 : kACodeBytes;
    constexpr int AStage = W4 ? kAStage4 : kAStage;
    constexpr int NS = W4 ? kNS4 : kNS;
    constexpr int BStage = W4 ? kB4Stage : kBStage;
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[BT];

    // W4 tasks are one 1D grid in expert-major order, row tile outer and token block inner: each row tile's
    // weight slice stays hot across an expert's token blocks.
    const int rt = a.row_tiles;
    int bx = (int) blockIdx.x, by = (int) blockIdx.y;
    if constexpr (!W4) {
        if (a.swizzle_n > 0) {
            const int n_tp = a.swizzle_blocks;
            const int linear = by * rt + bx;
            const int group_blocks = a.swizzle_n * n_tp;
            const int grp = linear / group_blocks;
            const int rem = linear - grp * group_blocks;
            const int r0 = grp * a.swizzle_n;
            const int r_cnt = min(a.swizzle_n, rt - r0);
            int stp = rem / r_cnt;
            bx = r0 + (rem - stp * r_cnt);
            by = (grp & 1) ? (n_tp - 1 - stp) : stp;
        }
    }
    const int key = W4 ? bx : by;
    if (key >= (W4 ? a.blk_off[a.n] * rt : a.blk_off[a.n])) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if ((W4 ? a.blk_off[mid] * rt : a.blk_off[mid]) <= key) lo = mid; else hi = mid;
    }
    const int j = lo;
    int tp, rb;
    if constexpr (W4) {
        const int nb = a.blk_off[j + 1] - a.blk_off[j];
        const int local = key - a.blk_off[j] * rt;
        rb = local / nb;
        tp = local - rb * nb;
    } else {
        tp = key - a.blk_off[j];
        rb = bx;
    }
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * BT;
    if (first >= cnt) return;
    const int ntiles = min(BlockTiles, (cnt - first + Tile - 1) / Tile);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * (W4 ? kB4Row : kBlockBytes);
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * Tile)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token tiles x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;


    bool mt_live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        mt_live[mt] = true;
        if constexpr (W4) mt_live[mt] = first + warp_m * Tile + mt * 16 < cnt;
    }
    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
        b_base_mod16[r] = W4 ? 0u : (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }

    float acc[MT][4][4] = {};
#pragma unroll
    for (int s0 = 0; s0 < NS - 1; ++s0) {
        if (s0 < nkt)
            load_stage<GATHER, SWIGLU, W4, NeuronMajor>(s0, s0, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes, a.a_scales, a.w_cols,
                                       w_src, row_bytes, rb, a.half);
        cp_commit();
    }

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + NS - 1 < nkt)
            load_stage<GATHER, SWIGLU, W4, NeuronMajor>((kt + NS - 1) % NS, kt + NS - 1, smem, tok_s, ntiles, brow0, cnt, first,
                                       a.a_codes, a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
        cp_commit();
        cp_wait<NS - 1>();
        __syncthreads();

        if (live) {
            const int st = kt % NS;
            const uint8_t* as = smem + st * AStage;
            const uint8_t* bs = smem + NS * AStage + st * BStage;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + ACodeBytes);

            auto compute = [&]<int LiveMT>() {
                unsigned sfa[LiveMT];
#pragma unroll
                for (int mt = 0; mt < LiveMT; ++mt) sfa[mt] = asc[warp_m * Tile + mt * 16 + sfa_row];

                unsigned sfb[4];
                const uint8_t* bp[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                    unsigned v;
                    if constexpr (NeuronMajor) {
                        const uint8_t* scales = bs + 8192 + sr;
                        v = scales[0] | (unsigned) scales[128] << 8 | (unsigned) scales[256] << 16 |
                            (unsigned) scales[384] << 24;
                        bp[r] = bs + warp_n * 16 + (sr & 15) + tig * 256;
                    } else if constexpr (W4) {   // the row's 4 raw blocks: their scales at 0, 17, 34, 51
                        const uint8_t* p = bs + sr * kB4Row;
                        bp[r] = p;
                        v = (unsigned) p[0] | (unsigned) p[kB4Block] << 8 | (unsigned) p[2 * kB4Block] << 16 |
                            (unsigned) p[3 * kB4Block] << 24;
                    } else {
                        const unsigned kt_pad = (unsigned) (kt * kBlockBytes);
                        const int pad = (int) ((b_base_mod16[r] + kt_pad) & 15u);
                        const uint8_t* p = bs + sr * kBRowStride + pad;
                        bp[r] = p + 4;
                        v = *reinterpret_cast<const uint32_t*>(p);
                    }
                    sfb[r] = v & ~__vcmpeq4(v, 0xffffffffu);
                }

                auto step = [&]<int KS>() {
                    unsigned af[LiveMT][4];
#pragma unroll
                    for (int mt = 0; mt < LiveMT; ++mt)
                        ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                              smem_addr(as + swa(warp_m * Tile + mt * 16 + a_row, KS * 32 + a_col)));
                    [[maybe_unused]] unsigned pairs[4];
                    if constexpr (NeuronMajor) {
#if __CUDA_ARCH__ == 1210
                        const unsigned addr = smem_addr(bs + (KS * 32 + lane) * 64 + (warp_n ^ ((lane >> 1) & 3)) * 16);
                        asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(pairs[0]), "=r"(pairs[1]), "=r"(pairs[2]), "=r"(pairs[3]) : "r"(addr));
#else
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint8_t* t = bp[i & 1] + (KS * 32 + (i / 2) * 16) * 64;
                            pairs[i] = t[0] | (unsigned) t[64] << 8 | (unsigned) t[128] << 16 | (unsigned) t[192] << 24;
                        }
#endif
                    }
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        unsigned b0, b1;
                        if constexpr (NeuronMajor) {
                            b0 = ((pairs[r & 1] >> ((r / 2) * 4)) & 0x0F0F0F0Fu) << 2;
                            b1 = ((pairs[2 + (r & 1)] >> ((r / 2) * 4)) & 0x0F0F0F0Fu) << 2;
                        } else if constexpr (W4) {   // bytes 4t..4t+3 of block KS's pairs (from a 4-byte-aligned row: funnel two words)
                            constexpr int kOff = (KS * kB4Block + 1) & 3;
                            const uint32_t* w = reinterpret_cast<const uint32_t*>(bp[r] + KS * kB4Block + 1 - kOff + 4 * tig);
                            const uint32_t x = kOff ? __funnelshift_r(w[0], w[1], 8 * kOff) : w[0];
                            b0 = (x & 0x0F0F0F0Fu) << 2;   // E2M1 codes where the MMA reads them: bits 5..2
                            b1 = (x >> 2) & 0x3C3C3C3Cu;
                        } else {
                            const uint8_t* q = bp[r] + KS * 32;
                            b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
                            b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
                        }
#pragma unroll
                        for (int mt = 0; mt < LiveMT; ++mt)
                            mma_mxfp8<KS, W4>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                    }
                };
                step.template operator()<0>();
                step.template operator()<1>();
                step.template operator()<2>();
                step.template operator()<3>();
            };
            if constexpr (W4) {
                if constexpr (MT == 1) compute.template operator()<1>();
                else if constexpr (MT == 2) {
                    if (mt_live[1]) compute.template operator()<2>();
                    else compute.template operator()<1>();
                } else {
                    if (mt_live[2]) compute.template operator()<MT>();
                    else if (mt_live[1]) compute.template operator()<2>();
                    else compute.template operator()<1>();
                }
            } else {
                compute.template operator()<MT>();
            }
        }
        __syncthreads();
    }
    cp_wait<0>();

    if (!live) return;

    const int base_m = warp_m * Tile + group;
    if constexpr (SWIGLU) {
        const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
        const float cg = a.gate_softcap, cu = a.up_softcap;
        const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = acc[mt][r][2 * h], g1 = acc[mt][r][2 * h + 1];
                    const float u0 = acc[mt][r + 2][2 * h], u1 = acc[mt][r + 2][2 * h + 1];
                    float v0, v1;
                    if (a.gelu) {
                        v0 = __fmul_rn(gelu_tanh(g0), u0);
                        v1 = __fmul_rn(gelu_tanh(g1), u1);
                    } else {
                        const float gc0 = scg ? cg * fast_tanh(g0 * inv_cg) : g0;
                        const float gc1 = scg ? cg * fast_tanh(g1 * inv_cg) : g1;
                        const float uc0 = scu ? cu * fast_tanh(u0 * inv_cu) : u0;
                        const float uc1 = scu ? cu * fast_tanh(u1 * inv_cu) : u1;
                        v0 = __fmul_rn(__fmul_rn(gc0, fast_sigmoid(g0)), uc0);
                        v1 = __fmul_rn(__fmul_rn(gc1, fast_sigmoid(g1)), uc1);
                    }
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                    else if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else if (a.mx_codes) {
        // A warp's 32 columns of a row are one MXFP8 block, spread over the 4 lanes of its group (8 values each):
        // the block's amax over those lanes, then each lane's codes, and lane 0 of the group the scale (the same
        // codes and scale as relu2 followed by quantize_tokens).
        const float cap = a.relu2_cap;
        const float inv_cap = 1.0f / cap;
        const int64_t F = (int64_t) a.row_tiles * kBR;
        const int blk = rb * (kBR / 32) + warp_n;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                const bool row_live = first + lr < cnt;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float x = acc[mt][r][2 * h + e];
                        if (x > 0.0f) {
                            const float c = cap * tanhf(x * inv_cap);
                            v[2 * r + e] = c * c;
                            amax = fmaxf(amax, v[2 * r + e]);
                        } else {
                            v[2 * r + e] = 0.0f;
                        }
                    }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if (a.relu2_mxfp4) {
                    uint8_t sb = 0u;
                    float inv = 0.0f;
                    if (amax > 0.0f) {
                        const uint32_t bits = __float_as_uint(amax * (1.0f / 6.0f));
                        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                        e = max(-127, min(127, e));
                        sb = (uint8_t) (e + 127);
                        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
                    }
                    uint32_t p0 = 0u, p1 = 0u;
                    if (amax > 0.0f) {
                        const uint8_t b0 = cvt_f32x2_e2m1(v[0] * inv, v[4] * inv);
                        const uint8_t b1 = cvt_f32x2_e2m1(v[1] * inv, v[5] * inv);
                        const uint8_t b2 = cvt_f32x2_e2m1(v[2] * inv, v[6] * inv);
                        const uint8_t b3 = cvt_f32x2_e2m1(v[3] * inv, v[7] * inv);
                        p0 = (uint32_t) b0 | ((uint32_t) b1 << 8);
                        p1 = (uint32_t) b2 | ((uint32_t) b3 << 8);
                    }
                    const uint32_t lo_w = p0 | (__shfl_xor_sync(0xffffffffu, p0, 1) << 16);
                    const uint32_t hi_w = p1 | (__shfl_xor_sync(0xffffffffu, p1, 1) << 16);
                    const int grp0 = lane & ~3;
                    const uint32_t w0 = __shfl_sync(0xffffffffu, lo_w, grp0 + 0);
                    const uint32_t w1 = __shfl_sync(0xffffffffu, lo_w, grp0 + 2);
                    const uint32_t w2 = __shfl_sync(0xffffffffu, hi_w, grp0 + 0);
                    const uint32_t w3 = __shfl_sync(0xffffffffu, hi_w, grp0 + 2);
                    const uint32_t my_w = (tig == 0) ? w0 : (tig == 1) ? w1 : (tig == 2) ? w2 : w3;
                    if (!row_live) continue;
                    const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                    uint8_t* row_base = a.mx_codes + out_row * (F >> 1) + rb * (kBR >> 1) + warp_n * 16;
                    __stcs(reinterpret_cast<uint32_t*>(row_base + tig * 4), my_w);
                    if (tig == 0) __stcs(a.mx_scales + out_row * (F >> 5) + blk, sb);
                    continue;
                }
                uint8_t sb = 0u;
                float inv = 0.0f;
                if (amax > 0.0f) {
                    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                    int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                    e = max(-127, min(127, e));
                    sb = (uint8_t) (e + 127);
                    inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
                }
                // Transpose 4x uint16_t across tig=0..3 via 3 XOR shuffles so each 4-lane group emits one coalesced 32B sector.
                uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
                if (amax > 0.0f) {
                    p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
                    p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
                    p2 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv, v[5] * inv), __NV_SATFINITE, __NV_E4M3);
                    p3 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv, v[7] * inv), __NV_SATFINITE, __NV_E4M3);
                }
                const uint32_t a0 = (tig & 1) ? p1 : p0, b0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? p0 : p1, 1);
                const uint32_t c0 = (tig & 1) ? p3 : p2, d0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? p2 : p3, 1);
                const uint32_t lo32 = (tig & 1) ? (b0 | (a0 << 16)) : (a0 | (b0 << 16));
                const uint32_t hi32 = (tig & 1) ? (d0 | (c0 << 16)) : (c0 | (d0 << 16));
                const uint32_t x0 = (tig & 2) ? hi32 : lo32;
                const uint32_t y0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? lo32 : hi32, 2);
                if (!row_live) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                uint8_t* row_base = a.mx_codes + out_row * F + rb * kBR + warp_n * 32;
                *reinterpret_cast<uint2*>(row_base + tig * 8) = (tig & 2) ? make_uint2(y0, x0) : make_uint2(x0, y0);
                if (tig == 0) a.mx_scales[out_row * (F >> 5) + blk] = sb;
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                    else if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

constexpr int kACodeBytesW4A4 = kBT * 64;                  // 8192 B (128 tokens x 128 K / 2)
constexpr int kAScaleBytesW4A4 = kBT * 4;                // 512 B (128 tokens x 4 UE8M0)
constexpr int kAStageW4A4 = kACodeBytesW4A4 + kAScaleBytesW4A4;  // 8704 B
constexpr int kB4RowStride = 80;                         // 16B-aligned staging stride for 68-byte MXFP4 K=128 row
constexpr int kB4StageAl = kBR * kB4RowStride;           // 10240 B (vs 8704 B for NeuronMajor)
constexpr int kSmemBytesW4A4 = kNS4 * (kAStageW4A4 + kB4Stage);       // 34816 B (NeuronMajor, 2 CTAs/SM)
constexpr int kSmemBytesW4A4Al = kNS4 * (kAStageW4A4 + kB4StageAl);   // 37888 B (row-major 16B cp.async, 2 CTAs/SM)
constexpr int kAStageW4Nv4 = kACodeBytesW4A4 + kBT * 8;               // 9216 B (128x64 codes + 128x8 ue4m3 scales)
constexpr int kSmemBytesW4Nv4 = kNS4 * (kAStageW4Nv4 + kB4StageAl);   // 38912 B (< 48 KiB, 2 CTAs/SM)
constexpr int kSmemBytesW4Nv4Nm = kNS4 * (kAStageW4Nv4 + kB4Stage);   // 35840 B (NeuronMajor, 2 CTAs/SM)

template <bool GATHER, bool NeuronMajor, bool ActNvfp4 = false>
__device__ __forceinline__ void load_stage_w4a4(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                                int brow0, int cnt, int first, const uint8_t* a_codes,
                                                const uint8_t* a_scales, int w_cols, const uint8_t* w_src,
                                                size_t row_bytes, int rb, int half) {
    constexpr int kAStg = ActNvfp4 ? kAStageW4Nv4 : kAStageW4A4;
    constexpr int kBStg = NeuronMajor ? kB4Stage : kB4StageAl;
    uint8_t* as = smem + stage * kAStg;
    uint8_t* bs = smem + kNS4 * kAStg + stage * kBStg;
    const int n_rows = ntiles * kTileTokens;
    for (int i = threadIdx.x; i < n_rows * 4; i += kThreads) {
        const int r = i >> 2, q = i & 3;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa4(r, q << 4), a_codes + (size_t) src_row * (size_t) (w_cols >> 1) + (size_t) kt * 64 + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        if constexpr (ActNvfp4)
            cp_async8(as + kACodeBytesW4A4 + r * 8, a_scales + (size_t) src_row * (size_t) (w_cols >> 4) + (size_t) kt * 8);
        else
            cp_async4(as + kACodeBytesW4A4 + r * 4, a_scales + (size_t) src_row * (size_t) (w_cols >> 5) + (size_t) kt * 4);
    }
    if constexpr (NeuronMajor) {
        const int pitch = half * 2;
        if constexpr (ActNvfp4) {
            const uint8_t* w_tile = w_src + (size_t) rb * (size_t) w_cols * 64 + (size_t) kt * kBK * 64;
#pragma unroll
            for (int i = threadIdx.x; i < kBK * kBR / 32; i += kThreads) {
                const int k = kt * kBK + (i >> 2);
#if __CUDA_ARCH__ == 1210
                const int dst = i ^ ((k >> 1) & 3);
#else
                const int dst = i;
#endif
                cp_async16(bs + 16 * dst, w_tile + (size_t) i * 16);
            }
            if (threadIdx.x < 32) {
                cp_async16(bs + 8192 + threadIdx.x * 16,
                           w_src + (size_t) w_cols * half + (size_t) rb * (size_t) (w_cols >> 5) * kBR +
                               (size_t) kt * 512 + threadIdx.x * 16);
            }
        } else {
#pragma unroll
            for (int i = threadIdx.x; i < kBK * kBR / 32; i += kThreads) {
                const int k = kt * kBK + i / 4;
#if __CUDA_ARCH__ == 1210
                const int dst = i ^ ((k >> 1) & 3);
#else
                const int dst = i;
#endif
                cp_async16(bs + 16 * dst, w_src + (size_t) k * half + rb * 64 + (i % 4) * 16);
            }
            if (threadIdx.x < 32) {
                const int b = kt * 4 + threadIdx.x / 8;
                cp_async16(bs + 8192 + threadIdx.x * 16,
                           w_src + (size_t) w_cols * half + b * pitch + rb * kBR + (threadIdx.x % 8) * 16);
            }
        }
    } else {
        // 5x 16-byte aligned cp.async per 68-byte row (640 total vs 2176 4-byte cp.async4).
        for (int i = threadIdx.x; i < kBR * 5; i += kThreads) {
            const int row = i / 5, part = i - row * 5;
            const uint8_t* src = w_src + (size_t) (rb * kBR + row) * row_bytes + (size_t) kt * kB4Row;
            const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
            cp_async16(bs + row * kB4RowStride + part * 16, src_al + part * 16);
        }
    }
}

template <bool GATHER, bool NeuronMajor, bool ActNvfp4 = false>
__global__ __launch_bounds__(kThreads, 2) void gemm_w4a4_kernel(const GemmArgs a) {
    constexpr int MT = kTileTokens / 16;   // 4
    constexpr int kAStg = ActNvfp4 ? kAStageW4Nv4 : kAStageW4A4;
    constexpr int kBStg = NeuronMajor ? kB4Stage : kB4StageAl;
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kBT];

    const int rt = a.row_tiles;
    const int key = (int) blockIdx.x;
    if (key >= a.blk_off[a.n] * rt) return;
    int j, rb, tp;
    if (a.swizzle_n > 0 && a.n == 1) {
        j = 0;
        const int nb = a.blk_off[1];
        const int sw = a.swizzle_n;
        const int grp_sz = sw * nb;
        const int grp = key / grp_sz;
        const int r0 = grp * sw;
        const int r_cnt = min(sw, rt - r0);
        const int rem = key - grp * grp_sz;
        const int stp = rem / r_cnt;
        rb = r0 + rem - stp * r_cnt;
        tp = (grp & 1) ? (nb - 1 - stp) : stp;
    } else {
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] * rt <= key) lo = mid; else hi = mid;
        }
        j = lo;
        const int nb = a.blk_off[j + 1] - a.blk_off[j];
        const int local = key - a.blk_off[j] * rt;
        if constexpr (NeuronMajor && !ActNvfp4) {
            tp = local / rt;
            rb = local - tp * rt;
        } else {
            rb = local / nb;
            tp = local - rb * nb;
        }
    }
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * kBT;
    if (first >= cnt) return;
    const int ntiles = min(kBlockTiles, (cnt - first + kTileTokens - 1) / kTileTokens);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * kB4Row;
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;

    int b_pad0[4];
    if constexpr (!NeuronMajor) {
        const uintptr_t w_base = reinterpret_cast<uintptr_t>(w_src);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int sr = warp_n * 32 + r * 8 + group;
            b_pad0[r] = (int) ((w_base + (size_t) (rb * kBR + sr) * row_bytes) & 15u);
        }
    }

    bool mt_live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) mt_live[mt] = first + warp_m * kTileTokens + mt * 16 < cnt;

    float acc[MT][4][4] = {};
    if (0 < nkt)
        load_stage_w4a4<GATHER, NeuronMajor, ActNvfp4>(0, 0, smem, tok_s, ntiles, brow0, cnt, first, a.a_codes, a.a_scales,
                                                       a.w_cols, w_src, row_bytes, rb, a.half);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + 1 < nkt)
            load_stage_w4a4<GATHER, NeuronMajor, ActNvfp4>((kt + 1) & 1, kt + 1, smem, tok_s, ntiles, brow0, cnt, first,
                                                           a.a_codes, a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        if (live) {
            const int st = kt & 1;
            const uint8_t* as = smem + st * kAStg;
            const uint8_t* bs = smem + kNS4 * kAStg + st * kBStg;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + kACodeBytesW4A4);

            auto compute = [&]<int LiveMT>() {
                unsigned sfa[LiveMT];
                if constexpr (!ActNvfp4) {
#pragma unroll
                    for (int mt = 0; mt < LiveMT; ++mt) sfa[mt] = asc[warp_m * kTileTokens + mt * 16 + sfa_row];
                }

                unsigned sfb[4];
                const uint8_t* bp[4];
                int pad[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int sr = warp_n * 32 + r * 8 + group;
                    unsigned v;
                    if constexpr (NeuronMajor) {
                        const uint8_t* scales = bs + 8192 + sr;
                        v = scales[0] | (unsigned) scales[128] << 8 | (unsigned) scales[256] << 16 |
                            (unsigned) scales[384] << 24;
                        bp[r] = bs + warp_n * 16 + (sr & 15) + tig * 256;
                        pad[r] = 0;
                    } else {
                        pad[r] = (b_pad0[r] + (kt << 2)) & 15;   // 68 % 16 == 4
                        const uint8_t* row_p = bs + sr * kB4RowStride;
                        const uint8_t* p = row_p + pad[r];
                        bp[r] = row_p;
                        v = (unsigned) p[0] | (unsigned) p[kB4Block] << 8 | (unsigned) p[2 * kB4Block] << 16 |
                            (unsigned) p[3 * kB4Block] << 24;
                    }
                    v = v & ~__vcmpeq4(v, 0xffffffffu);
                    if constexpr (ActNvfp4) {
                        const uint32_t u0 = (v & 0xFFu) ? ue8m0_to_ue4m3_boost6((uint8_t) (v & 0xFFu)) : 0u;
                        const uint32_t u1 = ((v >> 8) & 0xFFu) ? ue8m0_to_ue4m3_boost6((uint8_t) ((v >> 8) & 0xFFu)) : 0u;
                        const uint32_t u2 = ((v >> 16) & 0xFFu) ? ue8m0_to_ue4m3_boost6((uint8_t) ((v >> 16) & 0xFFu)) : 0u;
                        const uint32_t u3 = ((v >> 24) & 0xFFu) ? ue8m0_to_ue4m3_boost6((uint8_t) ((v >> 24) & 0xFFu)) : 0u;
                        sfb[r] = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
                    } else {
                        sfb[r] = v;
                    }
                }

                auto step2 = [&]<int KPAIR>() {
                    constexpr int kBlk0 = KPAIR * 2;
                    constexpr int kBlk1 = KPAIR * 2 + 1;
                    [[maybe_unused]] constexpr unsigned short kBid = (unsigned short) (KPAIR * 2);
                    unsigned af[LiveMT][4];
#pragma unroll
                    for (int mt = 0; mt < LiveMT; ++mt) {
                        ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                              smem_addr(as + swa4(warp_m * kTileTokens + mt * 16 + a_row, KPAIR * 32 + a_col)));
                        if constexpr (ActNvfp4)
                            sfa[mt] = asc[(warp_m * kTileTokens + mt * 16 + sfa_row) * 2 + KPAIR];
                    }
                    [[maybe_unused]] unsigned pA[4], pB[4];
                    if constexpr (NeuronMajor) {
#if __CUDA_ARCH__ == 1210
                        const unsigned addr0 = smem_addr(bs + (kBlk0 * 32 + lane) * 64 + (warp_n ^ ((lane >> 1) & 3)) * 16);
                        const unsigned addr1 = smem_addr(bs + (kBlk1 * 32 + lane) * 64 + (warp_n ^ ((lane >> 1) & 3)) * 16);
                        asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(pA[0]), "=r"(pA[1]), "=r"(pA[2]), "=r"(pA[3]) : "r"(addr0));
                        asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(pB[0]), "=r"(pB[1]), "=r"(pB[2]), "=r"(pB[3]) : "r"(addr1));
#else
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint8_t* t0 = bp[i & 1] + (kBlk0 * 32 + (i / 2) * 16) * 64;
                            const uint8_t* t1 = bp[i & 1] + (kBlk1 * 32 + (i / 2) * 16) * 64;
                            pA[i] = t0[0] | (unsigned) t0[64] << 8 | (unsigned) t0[128] << 16 | (unsigned) t0[192] << 24;
                            pB[i] = t1[0] | (unsigned) t1[64] << 8 | (unsigned) t1[128] << 16 | (unsigned) t1[192] << 24;
                        }
#endif
                    }
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        unsigned b0, b1;
                        if constexpr (NeuronMajor) {
                            if (r < 2) {
                                b0 = (pA[r] & 0x0F0F0F0Fu) | ((pA[2 + r] & 0x0F0F0F0Fu) << 4);
                                b1 = (pB[r] & 0x0F0F0F0Fu) | ((pB[2 + r] & 0x0F0F0F0Fu) << 4);
                            } else {
                                b0 = ((pA[r - 2] >> 4) & 0x0F0F0F0Fu) | (pA[r] & 0xF0F0F0F0u);
                                b1 = ((pB[r - 2] >> 4) & 0x0F0F0F0Fu) | (pB[r] & 0xF0F0F0F0u);
                            }
                        } else {
                            const int off0 = pad[r] + kBlk0 * kB4Block + 1 + 4 * tig;
                            const int off1 = pad[r] + kBlk1 * kB4Block + 1 + 4 * tig;
                            const int rem0 = off0 & 3, rem1 = off1 & 3;
                            const uint32_t* w0 = reinterpret_cast<const uint32_t*>(bp[r] + (off0 - rem0));
                            const uint32_t* w1 = reinterpret_cast<const uint32_t*>(bp[r] + (off1 - rem1));
                            b0 = rem0 ? __funnelshift_r(w0[0], w0[1], 8 * rem0) : w0[0];
                            b1 = rem1 ? __funnelshift_r(w1[0], w1[1], 8 * rem1) : w1[0];
                        }
                        unsigned sfb_use = sfb[r];
                        if constexpr (ActNvfp4) {
                            sfb_use = __byte_perm(sfb[r], sfb[r], KPAIR == 0 ? 0x1100u : 0x3322u);
                        }
#pragma unroll
                        for (int mt = 0; mt < LiveMT; ++mt) {
                            if constexpr (ActNvfp4) mma_nvf4_4x(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb_use);
                            else                    mma_mxf4_2x<kBid>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb_use);
                        }
                    }
                };
                step2.template operator()<0>();
                step2.template operator()<1>();
            };
            if (mt_live[3]) compute.template operator()<4>();
            else if (mt_live[2]) compute.template operator()<3>();
            else if (mt_live[1]) compute.template operator()<2>();
            else compute.template operator()<1>();
        }
        __syncthreads();
    }
    cp_wait<0>();
    if (!live) return;

    const int base_m = warp_m * kTileTokens + group;
    if (a.mx_codes) {
        const float cap = a.relu2_cap;
        const float inv_cap = 1.0f / cap;
        const int64_t F = (int64_t) a.row_tiles * kBR;
        const int blk = rb * (kBR / 32) + warp_n;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (!mt_live[mt]) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                const bool row_live = first + lr < cnt;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float x = ActNvfp4 ? (acc[mt][r][2 * h + e] * a.out_scale) : acc[mt][r][2 * h + e];
                        if (x > 0.0f) {
                            const float c = cap * fast_tanh(x * inv_cap);
                            v[2 * r + e] = c * c;
                            amax = fmaxf(amax, v[2 * r + e]);
                        } else {
                            v[2 * r + e] = 0.0f;
                        }
                    }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if (a.relu2_mxfp4) {
                    uint8_t sb = 0u;
                    float inv = 0.0f;
                    if (amax > 0.0f) {
                        const uint32_t bits = __float_as_uint(amax * (1.0f / 6.0f));
                        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                        e = max(-127, min(127, e));
                        sb = (uint8_t) (e + 127);
                        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
                    }
                    uint32_t p0 = 0u, p1 = 0u;
                    if (amax > 0.0f) {
                        const uint8_t b0 = cvt_f32x2_e2m1(v[0] * inv, v[4] * inv);
                        const uint8_t b1 = cvt_f32x2_e2m1(v[1] * inv, v[5] * inv);
                        const uint8_t b2 = cvt_f32x2_e2m1(v[2] * inv, v[6] * inv);
                        const uint8_t b3 = cvt_f32x2_e2m1(v[3] * inv, v[7] * inv);
                        p0 = (uint32_t) b0 | ((uint32_t) b1 << 8);
                        p1 = (uint32_t) b2 | ((uint32_t) b3 << 8);
                    }
                    const uint32_t lo_w = p0 | (__shfl_xor_sync(0xffffffffu, p0, 1) << 16);
                    const uint32_t hi_w = p1 | (__shfl_xor_sync(0xffffffffu, p1, 1) << 16);
                    const int grp0 = lane & ~3;
                    const uint32_t w0 = __shfl_sync(0xffffffffu, lo_w, grp0 + 0);
                    const uint32_t w1 = __shfl_sync(0xffffffffu, lo_w, grp0 + 2);
                    const uint32_t w2 = __shfl_sync(0xffffffffu, hi_w, grp0 + 0);
                    const uint32_t w3 = __shfl_sync(0xffffffffu, hi_w, grp0 + 2);
                    const uint32_t my_w = (tig == 0) ? w0 : (tig == 1) ? w1 : (tig == 2) ? w2 : w3;
                    if (!row_live) continue;
                    const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                    uint8_t* row_base = a.mx_codes + out_row * (F >> 1) + rb * (kBR >> 1) + warp_n * 16;
                    __stcs(reinterpret_cast<uint32_t*>(row_base + tig * 4), my_w);
                    if (tig == 0) __stcs(a.mx_scales + out_row * (F >> 5) + blk, sb);
                } else {
                    uint8_t sb = 0u;
                    float inv = 0.0f;
                    if (amax > 0.0f) {
                        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                        e = max(-127, min(127, e));
                        sb = (uint8_t) (e + 127);
                        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
                    }
                    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
                    if (amax > 0.0f) {
                        p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
                        p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
                        p2 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv, v[5] * inv), __NV_SATFINITE, __NV_E4M3);
                        p3 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv, v[7] * inv), __NV_SATFINITE, __NV_E4M3);
                    }
                    const uint32_t a0 = (tig & 1) ? p1 : p0, b0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? p0 : p1, 1);
                    const uint32_t c0 = (tig & 1) ? p3 : p2, d0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? p2 : p3, 1);
                    const uint32_t lo32 = (tig & 1) ? (b0 | (a0 << 16)) : (a0 | (b0 << 16));
                    const uint32_t hi32 = (tig & 1) ? (d0 | (c0 << 16)) : (c0 | (d0 << 16));
                    const uint32_t x0 = (tig & 2) ? hi32 : lo32;
                    const uint32_t y0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? lo32 : hi32, 2);
                    if (!row_live) continue;
                    const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                    uint8_t* row_base = a.mx_codes + out_row * F + rb * kBR + warp_n * 32;
                    __stcs(reinterpret_cast<uint2*>(row_base + tig * 8), (tig & 2) ? make_uint2(y0, x0) : make_uint2(x0, y0));
                    if (tig == 0) __stcs(a.mx_scales + out_row * (F >> 5) + blk, sb);
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (!mt_live[mt]) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                    else if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

constexpr int kAStageNv4 = kBT * 64 + kBT * 8;               // 9216 B (128x64 codes + 128x8 ue4m3 scales)
constexpr int kBStageNv4 = kBR * 64 + kBR * 8;               // 9216 B (128x64 codes + 128x8 ue4m3 scales)
constexpr int kSmemBytesNv4 = kNS4 * (kAStageNv4 + kBStageNv4);  // 36864 B (< 48 KiB, 2 CTAs/SM)

__device__ __forceinline__ void load_stage_nvf4(int stage, int kt, uint8_t* smem, int ntiles, int brow0, int cnt,
                                                int first, const uint8_t* a_codes, const uint8_t* a_scales, int w_cols,
                                                const uint8_t* b_codes, const uint8_t* b_scales, int rb) {
    uint8_t* as = smem + stage * kAStageNv4;
    uint8_t* bs = smem + kNS4 * kAStageNv4 + stage * kBStageNv4;
    const int n_rows = ntiles * kTileTokens;
    for (int i = threadIdx.x; i < n_rows * 4; i += kThreads) {
        const int r = i >> 2, q = i & 3;
        const int src_row = brow0 + (first + r < cnt ? r : 0);
        cp_async16(as + swa4(r, q << 4), a_codes + (size_t) src_row * (size_t) (w_cols >> 1) + (size_t) kt * 64 + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = brow0 + (first + r < cnt ? r : 0);
        cp_async8(as + 8192 + r * 8, a_scales + (size_t) src_row * (size_t) (w_cols >> 4) + (size_t) kt * 8);
    }
    for (int i = threadIdx.x; i < kBR * 4; i += kThreads) {
        const int row = i >> 2, q = i & 3;
        cp_async16(bs + swa4(row, q << 4),
                   b_codes + (size_t) (rb * kBR + row) * (size_t) (w_cols >> 1) + (size_t) kt * 64 + (q << 4));
    }
    if ((int) threadIdx.x < kBR) {
        const int row = threadIdx.x;
        cp_async8(bs + 8192 + row * 8, b_scales + (size_t) (rb * kBR + row) * (size_t) (w_cols >> 4) + (size_t) kt * 8);
    }
}

__global__ __launch_bounds__(kThreads, 2) void gemm_nvf4_kernel(const GemmArgs a) {
    constexpr int MT = kTileTokens / 16;   // 4
    extern __shared__ __align__(1024) uint8_t smem[];

    const int rt = a.row_tiles;
    const int key = (int) blockIdx.x;
    const int nb = a.blk_off[1];
    if (key >= nb * rt) return;
    int rb, tp;
    if (a.swizzle_n > 0) {
        const int sw = a.swizzle_n;
        const int grp_sz = sw * nb;
        const int grp = key / grp_sz;
        const int r0 = grp * sw;
        const int r_cnt = min(sw, rt - r0);
        const int rem = key - grp * grp_sz;
        const int stp = rem / r_cnt;
        rb = r0 + rem - stp * r_cnt;
        tp = (grp & 1) ? (nb - 1 - stp) : stp;
    } else {
        rb = key / nb;
        tp = key - rb * nb;
    }
    const int cnt = a.bounds[1] - a.bounds[0];
    const int first = tp * kBT;
    if (first >= cnt) return;
    const int ntiles = min(kBlockTiles, (cnt - first + kTileTokens - 1) / kTileTokens);
    const int nkt = a.w_cols / kBK;
    const int brow0 = a.bounds[0] + first;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;

    bool mt_live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) mt_live[mt] = first + warp_m * kTileTokens + mt * 16 < cnt;

    float acc[MT][4][4] = {};
    if (0 < nkt)
        load_stage_nvf4(0, 0, smem, ntiles, brow0, cnt, first, a.a_codes, a.a_scales, a.w_cols, a.base, a.b_scales, rb);
    cp_commit();

    for (int kt = 0; kt < nkt; ++kt) {
        if (kt + 1 < nkt)
            load_stage_nvf4((kt + 1) & 1, kt + 1, smem, ntiles, brow0, cnt, first, a.a_codes, a.a_scales, a.w_cols,
                            a.base, a.b_scales, rb);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        if (live) {
            const int st = kt & 1;
            const uint8_t* as = smem + st * kAStageNv4;
            const uint8_t* bs = smem + kNS4 * kAStageNv4 + st * kBStageNv4;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + 8192);
            const uint32_t* bsc = reinterpret_cast<const uint32_t*>(bs + 8192);

            auto compute = [&]<int LiveMT>() {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    unsigned af[LiveMT][4], sfa[LiveMT];
#pragma unroll
                    for (int mt = 0; mt < LiveMT; ++mt) {
                        ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                              smem_addr(as + swa4(warp_m * kTileTokens + mt * 16 + a_row, ks * 32 + a_col)));
                        sfa[mt] = asc[(warp_m * kTileTokens + mt * 16 + sfa_row) * 2 + ks];
                    }
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int sr = warp_n * 32 + r * 8 + group;
                        const unsigned sfb = bsc[sr * 2 + ks];
                        const int b_row = warp_n * 32 + r * 8 + (lane & 7);
                        const int b_col = ks * 32 + (((lane >> 3) & 1) << 4);
                        unsigned b0, b1;
                        ldsm2(b0, b1, smem_addr(bs + swa4(b_row, b_col)));
#pragma unroll
                        for (int mt = 0; mt < LiveMT; ++mt)
                            mma_nvf4_4x(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb);
                    }
                }
            };
            if (mt_live[3]) compute.template operator()<4>();
            else if (mt_live[2]) compute.template operator()<3>();
            else if (mt_live[1]) compute.template operator()<2>();
            else compute.template operator()<1>();
        }
        __syncthreads();
    }
    cp_wait<0>();
    if (!live) return;

    const float os = a.out_scale;
    const int base_m = warp_m * kTileTokens + group;
    if (a.mx_codes) {
        const float cap = a.relu2_cap;
        const float inv_cap = 1.0f / cap;
        const int64_t F = (int64_t) a.row_tiles * kBR;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (!mt_live[mt]) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                const bool row_live = first + lr < cnt;
                float v[8];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float x = acc[mt][r][2 * h + e] * os;
                        if (x > 0.0f) {
                            const float c = cap * tanhf(x * inv_cap);
                            v[2 * r + e] = c * c;
                        } else {
                            v[2 * r + e] = 0.0f;
                        }
                    }
                if (a.relu2_nvfp4) {
                    float amax0 = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
                    float amax1 = fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7]));
                    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
                    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
                    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
                    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
                    uint8_t sb0 = 0u, sb1 = 0u;
                    float inv0 = 0.0f, inv1 = 0.0f;
                    if (amax0 > 0.0f) {
                        sb0 = (uint8_t) __nv_cvt_float_to_fp8(fminf(amax0 * (1.0f / 6.0f), 448.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
                        const float sr0 = __half2float(__nv_cvt_fp8_to_halfraw(sb0, __NV_E4M3));
                        inv0 = sr0 > 0.0f ? (1.0f / sr0) : 0.0f;
                    }
                    if (amax1 > 0.0f) {
                        sb1 = (uint8_t) __nv_cvt_float_to_fp8(fminf(amax1 * (1.0f / 6.0f), 448.0f), __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
                        const float sr1 = __half2float(__nv_cvt_fp8_to_halfraw(sb1, __NV_E4M3));
                        inv1 = sr1 > 0.0f ? (1.0f / sr1) : 0.0f;
                    }
                    const uint32_t b0 = amax0 > 0.0f ? cvt_f32x2_e2m1(v[0] * inv0, v[1] * inv0) : 0u;
                    const uint32_t b1 = amax0 > 0.0f ? cvt_f32x2_e2m1(v[2] * inv0, v[3] * inv0) : 0u;
                    const uint32_t b2 = amax1 > 0.0f ? cvt_f32x2_e2m1(v[4] * inv1, v[5] * inv1) : 0u;
                    const uint32_t b3 = amax1 > 0.0f ? cvt_f32x2_e2m1(v[6] * inv1, v[7] * inv1) : 0u;
                    const int grp0 = lane & ~3;
                    auto pack4 = [&](uint32_t b) {
                        return (__shfl_sync(0xffffffffu, b, grp0 + 0)) |
                               (__shfl_sync(0xffffffffu, b, grp0 + 1) << 8) |
                               (__shfl_sync(0xffffffffu, b, grp0 + 2) << 16) |
                               (__shfl_sync(0xffffffffu, b, grp0 + 3) << 24);
                    };
                    const uint32_t w0 = pack4(b0), w1 = pack4(b1), w2 = pack4(b2), w3 = pack4(b3);
                    const uint32_t my_w = (tig == 0) ? w0 : (tig == 1) ? w1 : (tig == 2) ? w2 : w3;
                    if (!row_live) continue;
                    const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                    uint8_t* row_base = a.mx_codes + out_row * (F >> 1) + rb * (kBR >> 1) + warp_n * 16;
                    *reinterpret_cast<uint32_t*>(row_base + tig * 4) = my_w;
                    if (tig == 0) {
                        const int blk16 = rb * (kBR >> 4) + warp_n * 2;
                        a.mx_scales[out_row * (F >> 4) + blk16] = sb0;
                        a.mx_scales[out_row * (F >> 4) + blk16 + 1] = sb1;
                    }
                } else {
                    float amax = 0.0f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, v[k]);
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    uint8_t sb = 0u;
                    float inv = 0.0f;
                    if (amax > 0.0f) {
                        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
                        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                        e = max(-127, min(127, e));
                        sb = (uint8_t) (e + 127);
                        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
                    }
                    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
                    if (amax > 0.0f) {
                        p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
                        p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
                        p2 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv, v[5] * inv), __NV_SATFINITE, __NV_E4M3);
                        p3 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv, v[7] * inv), __NV_SATFINITE, __NV_E4M3);
                    }
                    const uint32_t a0 = (tig & 1) ? p1 : p0, b0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? p0 : p1, 1);
                    const uint32_t c0 = (tig & 1) ? p3 : p2, d0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? p2 : p3, 1);
                    const uint32_t lo32 = (tig & 1) ? (b0 | (a0 << 16)) : (a0 | (b0 << 16));
                    const uint32_t hi32 = (tig & 1) ? (d0 | (c0 << 16)) : (c0 | (d0 << 16));
                    const uint32_t x0 = (tig & 2) ? hi32 : lo32;
                    const uint32_t y0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? lo32 : hi32, 2);
                    if (!row_live) continue;
                    const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                    uint8_t* row_base = a.mx_codes + out_row * F + rb * kBR + warp_n * 32;
                    *reinterpret_cast<uint2*>(row_base + tig * 8) = (tig & 2) ? make_uint2(y0, x0) : make_uint2(x0, y0);
                    if (tig == 0) a.mx_scales[out_row * (F >> 5) + rb * (kBR >> 5) + warp_n] = sb;
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (!mt_live[mt]) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h] * os, v1 = acc[mt][r][2 * h + 1] * os;
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                    else if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * (size_t) (cols >> 5); }

static void plan_blocks_for(const int32_t* bounds, int n, int32_t* blk_off, void* stream, const char* name,
                            int block_tokens) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: %s n=%d", name, n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, blk_off, block_tokens);
    ck("plan_blocks");
}

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_for(bounds, n, blk_off, stream, "plan_blocks", kBT);
}

void plan_blocks_w4(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_for(bounds, n, blk_off, stream, "plan_blocks_w4", kBT4);
}

void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_tokens");
}

void quantize_tokens_mxfp4(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens_mxfp4 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int nblks = (int) (cols >> 5);
    const dim3 grid((unsigned) rows, (unsigned) ((nblks + 15) / 16));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp4_split_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off_w4(rows, cols));
    ck("quantize_tokens_mxfp4");
}

void quantize_tokens_nvfp4(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens_nvfp4 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int nblks = (int) (cols >> 4);
    const dim3 grid((unsigned) rows, (unsigned) ((nblks + 15) / 16));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_nvfp4_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off_w4(rows, cols));
    ck("quantize_tokens_nvfp4");
}

void quantize_tokens_nvfp4_split(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens_nvfp4_split cols %lld", (long long) cols);
        std::exit(1);
    }
    const int nblks32 = (int) (cols >> 5);
    const dim3 grid((unsigned) rows, (unsigned) ((nblks32 + 15) / 16));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_nvfp4_split_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off_w4(rows, cols));
    ck("quantize_tokens_nvfp4_split");
}

void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_f16 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<uint16_t><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_f16");
}

void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream) {
    if (max_rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_range cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) max_rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, act_rows, cols, ld, codes, codes + scale_off(act_rows, cols), first, end, nullptr);
    ck("quantize_range");
}

void quantize_rows(const float* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_rows cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, ids);
    ck("quantize_rows");
}

void swiglu_clamped_quantize(const float* gate, const float* up, int64_t rows, int64_t n_ff, float limit, void* act,
                             void* stream) {
    if (rows <= 0) return;
    if (n_ff % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: swiglu_clamped_quantize n_ff %lld", (long long) n_ff);
        std::exit(1);
    }
    const int gpr = (int) (n_ff >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    swiglu_clamped_mxfp8_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, rows, n_ff, limit, codes,
                                                                             codes + scale_off(rows, n_ff));
    ck("swiglu_clamped_quantize");
}

namespace {
__global__ void write_table_kernel(const BlobTable t, unsigned long long* __restrict__ dst) {
    if ((int) threadIdx.x < t.n) dst[threadIdx.x] = (unsigned long long) (uintptr_t) t.blob[threadIdx.x];
}
}  // namespace

void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    if (t.n > kTableMax) {
        basalt::log::error("basalt", "prefill mxfp8: write_table n=%d", t.n);
        std::exit(1);
    }
    write_table_kernel<<<1, kTableMax, 0, (cudaStream_t) stream>>>(t, dst);
    ck("write_table");
}

void run(const Product& p, void* stream) {
    if (p.blocks <= 0 || p.n <= 0) return;
    if (p.w_rows % kBR != 0 || p.w_cols % kBK != 0 || p.n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: bad shape [%lld x %lld] n=%d",
                           (long long) p.w_rows, (long long) p.w_cols, p.n);
        std::exit(1);
    }
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) != cudaSuccess) {
                basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
                std::exit(1);
            }
        };
        opt(gemm_kernel<true, true, false>);
        opt(gemm_kernel<false, true, false>);
        opt(gemm_kernel<true, false, false>);
        opt(gemm_kernel<false, false, false>);
        if (cudaFuncSetAttribute(gemm_kernel<true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes4) !=
                cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes4) !=
                cudaSuccess) {
            basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    GemmArgs a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + ((p.a_mxfp4 || p.nvfp4 || p.a_nvfp4_split) ? scale_off_w4(p.act_rows, p.w_cols) : scale_off(p.act_rows, p.w_cols));
    a.b_scales = p.nvfp4 && p.base ? (p.base + scale_off_w4(p.w_rows, p.w_cols)) : nullptr;
    a.out_scale = p.out_scale;
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.dst_bf16 = p.dst_bf16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.row_tiles = (int) (p.w_rows / kBR);
    static const bool swiz_on = [] {
        const char* e = std::getenv("MISTRAL5_PREFILL_SWIZ");
        if (e && e[0] == '0') return false;
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    a.swizzle_n = 0;
    a.swizzle_blocks = 0;
    if (swiz_on && (!p.w_mxfp4 || p.a_mxfp4 || p.nvfp4) && p.n == 1 && p.blocks >= 4 && a.row_tiles >= 16) {
        a.swizzle_n = 10;
        a.swizzle_blocks = p.blocks;
    }
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    a.gelu = p.gelu;
    if (p.relu2_act) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: the squared-ReLU planes take the plain product");
            std::exit(1);
        }
        a.mx_codes = static_cast<uint8_t*>(p.relu2_act);
        a.mx_scales = a.mx_codes + ((p.relu2_mxfp4 || p.relu2_nvfp4) ? scale_off_w4(p.relu2_rows, p.w_rows)
                                                                     : scale_off(p.relu2_rows, p.w_rows));
        a.relu2_cap = p.relu2_cap;
        a.relu2_mxfp4 = p.relu2_mxfp4;
        a.relu2_nvfp4 = p.relu2_nvfp4;
    }
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks);
    cudaStream_t s = (cudaStream_t) stream;
    if (p.nvfp4) {
        const dim3 wgrid((unsigned) (p.blocks * a.row_tiles));
        gemm_nvf4_kernel<<<wgrid, kThreads, kSmemBytesNv4, s>>>(a);
    } else if (p.w_mxfp4) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: MXFP4 weights take the plain product");
            std::exit(1);
        }
        const dim3 wgrid((unsigned) (p.blocks * a.row_tiles));
        if (p.a_nvfp4_split) {
            if (p.neuron_major) {
                if (p.ids) gemm_w4a4_kernel<true, true, true><<<wgrid, kThreads, kSmemBytesW4Nv4Nm, s>>>(a);
                else       gemm_w4a4_kernel<false, true, true><<<wgrid, kThreads, kSmemBytesW4Nv4Nm, s>>>(a);
            } else {
                if (p.ids) gemm_w4a4_kernel<true, false, true><<<wgrid, kThreads, kSmemBytesW4Nv4, s>>>(a);
                else       gemm_w4a4_kernel<false, false, true><<<wgrid, kThreads, kSmemBytesW4Nv4, s>>>(a);
            }
        } else if (p.a_mxfp4) {
            if (p.neuron_major && !p.ids) gemm_w4a4_kernel<false, true><<<wgrid, kThreads, kSmemBytesW4A4, s>>>(a);
            else if (p.ids) gemm_w4a4_kernel<true, false><<<wgrid, kThreads, kSmemBytesW4A4Al, s>>>(a);
            else            gemm_w4a4_kernel<false, false><<<wgrid, kThreads, kSmemBytesW4A4Al, s>>>(a);
        } else if (p.neuron_major && !p.ids) gemm_kernel<false, false, true, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
        else if (p.ids) gemm_kernel<true, false, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
        else       gemm_kernel<false, false, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
    }
    else if (p.ids && p.swiglu)  gemm_kernel<true, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (!p.ids && p.swiglu) gemm_kernel<false, true, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else if (p.ids && !p.swiglu) gemm_kernel<true, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    else                         gemm_kernel<false, false, false><<<grid, kThreads, kSmemBytes, s>>>(a);
    ck("run");
}

}  // namespace basalt::prefill::mxfp8
