// src/models/mistral5/kernels/ops.cu - the wide residual, the glue between the products and the gated DeltaProduct
// (basalt/models/mistral5/kernels.hpp). A block per row (or per row and head), its sums in a fixed order, so a row's bits
// do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "basalt/throw.hpp"
#include <cuda_pipeline.h>
#include "bf16_split.cuh"
#include "q8_1_put.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>


namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 %s: %s", what, cudaGetErrorString(e));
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

__global__ void __launch_bounds__(kThreads) replicate_kernel(const float* __restrict__ x, int width, float* __restrict__ out) {
    const int r = blockIdx.x;
    float* o = out + (size_t) r * kStreams * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = x[(size_t) r * width + i];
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

constexpr int kMaxSlots = 16;   // latent_combine's slots a row at most

template <bool Full>
__global__ void __launch_bounds__(kThreads) latent_combine_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                                   int k, int width, const float* __restrict__ norm,
                                                                   float eps, float* __restrict__ out) {
    bk::pdl_wait();
    // Ten experts at width 768 fill three columns per thread. Keep their weighted sums
    // through the norm reduction, in the same column and slot order for every row count.
    if constexpr (Full) k = 10, width = 3 * kThreads;
    const int count = Full ? 3 : (width + kThreads - 1 - (int) threadIdx.x) / kThreads;
    float saved[3];
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    // the slots' loads unrolled (k <= kMaxSlots), so they are in flight together; the sum keeps its slot order
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = j < k ? w[(size_t) r * k + j] : 0.f;
    float ss = 0.f;
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (j < k) v += wj[j] * ev[j];
        if constexpr (Full) saved[c] = v;
        else o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        o[i] = (Full ? saved[c] : o[i]) * inv * norm[i];
    }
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

// Thread per (channel, layer): the layer's last taps - 1 inputs after `rows` more rows (before the call: the state's).
__global__ void gdp_conv_commit_kernel(const float* __restrict__ in, int64_t ld, int64_t in_stride, float* __restrict__ state,
                                       int64_t state_stride, int rows, int cols, int taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    const float* src = in + (size_t) blockIdx.y * in_stride;
    float* st = state + (size_t) blockIdx.y * state_stride;
    float keep[8];
    const int n = taps - 1;
    for (int i = 0; i < n; ++i) {   // the inputs at rows - n + i (before the call: the state's)
        const int t = rows - n + i;
        keep[i] = t >= 0 ? src[(size_t) t * ld + c] : st[(size_t) (n + t) * cols + c];
    }
    for (int i = 0; i < n; ++i) st[(size_t) i * cols + c] = keep[i];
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
                                              float* state, int cols, int taps, float* __restrict__ out,
                                              float* __restrict__ in_copy, const float* ab_in, float* ab, int64_t ld_ab,
                                              const float* __restrict__ a_log, const float* __restrict__ dt_bias, int heads,
                                              int n, int r, int vec, float* v, float* keep = nullptr) {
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
    if (keep && taps > 1) {   // a window of one row (r == 0) leaves the history as gdp_conv_commit does: shifted, then the row
        for (int i = 0; i + 2 < taps; ++i) keep[(size_t) i * cols + c] = keep[(size_t) (i + 1) * cols + c];
        keep[(size_t) (taps - 2) * cols + c] = proj[(size_t) r * ld + c];
    }
}

__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_kernel(const float* __restrict__ proj, int64_t ld,
                                                              const float* __restrict__ w, float* state,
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

// Before the projection is overwritten, save each tile's incoming taps and advance the layer's state.
// Only tile zero reads or writes state. Every other tile reads the ends of the preceding projection rows.
template <typename ProjT>
__device__ __forceinline__ float proj_load_f32(const ProjT* p) {
    if constexpr (std::is_same_v<ProjT, uint16_t>) return __bfloat162float(__ushort_as_bfloat16(*p));
    else return *p;
}
template <typename ProjT>
__device__ __forceinline__ void proj_store_f32(ProjT* p, float v) {
    if constexpr (std::is_same_v<ProjT, uint16_t>) *p = __bfloat16_as_ushort(__float2bfloat16_rn(v));
    else *p = v;
}

template <typename ProjT = float>
__global__ void gdp_history_kernel(const ProjT* __restrict__ proj, int64_t ld, float* __restrict__ state,
                                   float* __restrict__ history, int cols, int n, int rows) {
    bk::pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * cols) return;
    const int tile = blockIdx.y, r = (tile ? tile * GdpShape::kConvRows : rows) - n + i / cols;
    const float x = proj_load_f32(proj + (size_t) r * ld + i % cols);
    if (tile == 0) {
        history[i] = state[i];
        state[i] = x;
    } else {
        history[(size_t) tile * n * cols + i] = x;
    }
}

// Each block consumes a 128-column vector of one tile. Its taps slide in registers so an input
// can be overwritten as soon as the thread has loaded it. Norms use conv_prep_row's reduction order.
template <int TAPS>
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_rows_kernel(float* __restrict__ proj, int64_t ld, const float* __restrict__ w,
                                                                   const float* __restrict__ history, int cols,
                                                                   float* __restrict__ ab, int64_t ld_ab,
                                                                   const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                                                   int heads, int n, int rows) {
    bk::pdl_wait();
    __shared__ float v[kGdpK];
    __shared__ float inv_s;
    const int t = threadIdx.x, vec = blockIdx.x, nvec = cols / kGdpK;
    const int r0 = blockIdx.y * GdpShape::kConvRows, r1 = min(r0 + GdpShape::kConvRows, rows);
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
    for (int j = 0; j < TAPS - 1; ++j)
        xs[j] = history[((size_t) blockIdx.y * (TAPS - 1) + j) * cols + c];
    const bool norm = vec < heads * (1 + n);   // q of each head, then k of each (head, step): L2-normed
    for (int r = r0; r < r1; ++r) {
        xs[TAPS - 1] = proj[(size_t) r * ld + c];
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < TAPS; ++j) acc += wt[j] * xs[j];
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
        proj[(size_t) r * ld + c] = y;
    }
}

template <typename ProjT = float>
__global__ void __launch_bounds__(kGdpK) gdp_conv_prep_rows4_kernel(ProjT* __restrict__ proj, int64_t ld,
                                                                    const float* __restrict__ w,
                                                                    const float* __restrict__ history, int cols,
                                                                    float* __restrict__ ab, int64_t ld_ab,
                                                                    const float* __restrict__ a_log,
                                                                    const float* __restrict__ dt_bias, int heads, int n,
                                                                    int rows) {
    bk::pdl_wait();
    const int tid = threadIdx.x;
    const int nvec = cols / kGdpK;
    const int vec_blocks = (nvec + 3) >> 2;
    const int r0 = blockIdx.y * GdpShape::kConvRows, r1 = min(r0 + GdpShape::kConvRows, rows);
    if ((int) blockIdx.x == vec_blocks) {   // the decays and the betas
        for (int r = r0; r < r1; ++r) {
            float* abr = ab + (size_t) r * ld_ab;
            for (int i = tid; i < heads * (1 + n); i += kGdpK) {
                const float x = abr[i];
                abr[i] = i < heads ? expf(-expf(a_log[i]) * softplusf(x + dt_bias[i])) : 1.0f / (1.0f + expf(-x));
            }
        }
        return;
    }
    const int wl = tid >> 5, lane = tid & 31;
    const int vec = (int) blockIdx.x * 4 + wl;
    if (vec >= nvec) return;
    const int c0 = vec * kGdpK + lane;
    float4 wt[4];
    float xs[4][3];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = c0 + 32 * i;
        wt[i] = *reinterpret_cast<const float4*>(w + (size_t) c * 4);
#pragma unroll
        for (int j = 0; j < 3; ++j)
            xs[i][j] = history[((size_t) blockIdx.y * 3 + j) * cols + c];
    }
    const bool norm = vec < heads * (1 + n);
    for (int r = r0; r < r1; ++r) {
        ProjT* pr = proj + (size_t) r * ld;
        float y[4];
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float cur = proj_load_f32(pr + c0 + 32 * i);
            float acc = 0.f;
            acc += wt[i].x * xs[i][0];
            acc += wt[i].y * xs[i][1];
            acc += wt[i].z * xs[i][2];
            acc += wt[i].w * cur;
            xs[i][0] = xs[i][1];
            xs[i][1] = xs[i][2];
            xs[i][2] = cur;
            const float yi = acc / (1.0f + expf(-acc));
            y[i] = yi;
            if (norm) ss += yi * yi;
        }
        if (norm) {
            ss = warp_sum(ss);
            const float inv_s = __shfl_sync(0xffffffffu, 1.0f / sqrtf(ss + 1e-6f), 0);
#pragma unroll
            for (int i = 0; i < 4; ++i) y[i] *= inv_s;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) proj_store_f32(pr + c0 + 32 * i, y[i]);
    }
}

#include "gdp_scan.cuh"
// A warp per (row, head): kGdpV values, 2 a lane.
template <bool MX, typename GateT = float>
__global__ void gdp_gate_norm_kernel(const float* __restrict__ x, const GateT* __restrict__ gate, int64_t ld,
                                     const float* __restrict__ w, float eps, int heads, float* __restrict__ y,
                                     void* __restrict__ codes) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    float wn[2] = {0.f, 0.f};   // the norm's weights, read before the wait
    if (h < heads)
#pragma unroll
        for (int i = 0; i < 2; ++i) wn[i] = w[h * kGdpV + lane + 32 * i];
    bk::pdl_wait();
    if constexpr (!MX) bk::pdl_launch_dependents();   // a window's output projection may launch while the norm runs
    if (h >= heads) return;
    const float* xr = x + ((size_t) r * heads + h) * kGdpV;
    const GateT* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = proj_load_f32(gr + lane + 32 * i);
        t[i] = xr[lane + 32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float v = t[i] * inv * wn[i];
        const size_t col = ((size_t) r * heads + h) * kGdpV + lane + 32 * i;
        if (y) y[col] = v;
        if constexpr (MX) prefill::mxfp8::put_block(v, codes, col, gridDim.y, heads * kGdpV);
        else q8_1_put(v, static_cast<Q81*>(codes), col);
    }
}

unsigned elems_grid(int64_t n) { return (unsigned) std::min<int64_t>((n + 255) / 256, 65535); }

}  // namespace

namespace {
__global__ void __launch_bounds__(256) embed_streams_bf16_kernel(const uint16_t* __restrict__ table,
                                                                 const int32_t* __restrict__ tokens, int width,
                                                                 uint16_t* __restrict__ streams) {
    const int r = blockIdx.x;
    const uint16_t* src = table + (size_t) tokens[r] * width;
    uint16_t* dst = streams + (size_t) r * kStreams * width;
    const int w4 = width >> 2;
    const uint2* s4 = reinterpret_cast<const uint2*>(src);
    for (int i = threadIdx.x; i < w4; i += blockDim.x) {
        const uint2 v = s4[i];
#pragma unroll
        for (int s = 0; s < kStreams; ++s) reinterpret_cast<uint2*>(dst + (size_t) s * width)[i] = v;
    }
}

__global__ void __launch_bounds__(256) replicate_streams_bf16_kernel(const float* __restrict__ x, int width,
                                                                     uint16_t* __restrict__ streams) {
    const int r = blockIdx.x;
    const float4* s4 = reinterpret_cast<const float4*>(x + (size_t) r * width);
    uint16_t* dst = streams + (size_t) r * kStreams * width;
    const int w4 = width >> 2;
    for (int i = threadIdx.x; i < w4; i += blockDim.x) {
        const float4 f = s4[i];
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(f.x, f.y);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(f.z, f.w);
        const uint2 v = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
#pragma unroll
        for (int s = 0; s < kStreams; ++s) reinterpret_cast<uint2*>(dst + (size_t) s * width)[i] = v;
    }
}
}  // namespace

void embed_streams_bf16(const uint16_t* table, const int32_t* tokens, int rows, int width, uint16_t* streams, void* stream) {
    if (rows <= 0) return;
    embed_streams_bf16_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(table, tokens, width, streams);
    check("embed_streams_bf16");
}

void replicate_streams_bf16(const float* x, int rows, int width, uint16_t* streams, void* stream) {
    if (rows <= 0) return;
    replicate_streams_bf16_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(x, width, streams);
    check("replicate_streams_bf16");
}

void embed_streams(const uint16_t* table, const int32_t* tokens, int rows, int width, float* streams, void* stream) {
    if (rows <= 0) return;
    embed_streams_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, kStreams, streams);
    check("embed_streams");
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

void relu2(const float* x, float* y, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(relu2_kernel, dim3(elems_grid(n)), dim3(256), 0, (cudaStream_t) stream, x, y, n, cap);
    check("relu2");
}

void latent_combine(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps, float* out,
                    void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) basalt::throw_runtime("mistral5 latent_combine: more than 16 slots a row");
    auto kernel = k == 10 && width == 3 * kThreads ? latent_combine_kernel<true> : latent_combine_kernel<false>;
    bk::launch_pdl(kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, norm, eps, out);
    check("latent_combine");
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

void latent_combine_q8(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps,
                       void* out_q8, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots || width > 4 * kThreads || (width % 32) != 0)
        basalt::throw_runtime("mistral5 latent_combine_q8: k or width out of range");
    bk::launch_pdl(latent_combine_q8_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, norm,
                   eps, static_cast<Q81*>(out_q8));
    check("latent_combine_q8");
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

void latent_sum(const float* e, const float* w, int rows, int k, int width, float* out, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) basalt::throw_runtime("mistral5 latent_sum: more than 16 slots a row");
    bk::launch_pdl(latent_sum_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, out);
    check("latent_sum");
}

void latent_sum_from_bf16(const uint16_t* e, const float* w, int rows, int k, int width, float* out, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) basalt::throw_runtime("mistral5 latent_sum_from_bf16: more than 16 slots a row");
    bk::launch_pdl(latent_sum_from_bf16_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, out);
    check("latent_sum_from_bf16");
}

void latent_sum_bf16(const float* e, const float* w, int rows, int k, int width, uint16_t* out_bf16, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) basalt::throw_runtime("mistral5 latent_sum_bf16: more than 16 slots a row");
    bk::launch_pdl(latent_sum_bf16_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, out_bf16);
    check("latent_sum_bf16");
}

void latent_sum_bf16_from_bf16(const uint16_t* e, const float* w, int rows, int k, int width, uint16_t* out_bf16,
                               void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) basalt::throw_runtime("mistral5 latent_sum_bf16_from_bf16: more than 16 slots a row");
    bk::launch_pdl(latent_sum_bf16_from_bf16_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width,
                   out_bf16);
    check("latent_sum_bf16_from_bf16");
}

void rms_norm_bf16_rows(const uint16_t* x_bf16, const float* norm, int rows, int width, float eps, uint16_t* out_bf16,
                        void* stream) {
    if (rows <= 0) return;
    if (width > 16 * kThreads) basalt::throw_runtime("mistral5 rms_norm_bf16_rows: width out of range");
    bk::launch_pdl(rms_norm_bf16_rows_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, x_bf16, norm, width,
                   eps, out_bf16);
    check("rms_norm_bf16_rows");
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

void latent_combine_bf16(const float* e, const float* w, int rows, int k, int width, const float* norm, float eps,
                         uint16_t* out_bf16, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots || width > 4 * kThreads)
        basalt::throw_runtime("mistral5 latent_combine_bf16: k or width out of range");
    bk::launch_pdl(latent_combine_bf16_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k, width, norm,
                   eps, out_bf16);
    check("latent_combine_bf16");
}

void latent_combine_bf16_from_bf16(const uint16_t* e, const float* w, int rows, int k, int width, const float* norm,
                                   float eps, uint16_t* out_bf16, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots || width > 4 * kThreads)
        basalt::throw_runtime("mistral5 latent_combine_bf16_from_bf16: k or width out of range");
    bk::launch_pdl(latent_combine_bf16_from_bf16_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, w, k,
                   width, norm, eps, out_bf16);
    check("latent_combine_bf16_from_bf16");
}

void bf16_split(const float* x, uint16_t* out, int64_t n, void* stream) {
    if (n <= 0) return;
    bf16_split_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, out, n);
    check("bf16_split");
}

void bf16_lo(const float* x, uint16_t* hi_lo, int64_t n, void* stream) {
    if (n <= 0) return;
    bf16_lo_kernel<<<elems_grid(n), 256, 0, (cudaStream_t) stream>>>(x, hi_lo, n);
    check("bf16_lo");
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
    if (s.conv < 2 || s.conv > 9) basalt::throw_runtime("mistral5 gdp_conv: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_kernel, dim3((unsigned) ((cols + 255) / 256), (unsigned) rows), dim3(256), 0,
        (cudaStream_t) stream, proj, ld, w, state, rows, cols, s.conv, out, in_copy);
    check("gdp_conv");
}

void gdp_conv_commit(const float* in, int64_t ld, int64_t in_stride, float* state, int layers, int rows, const GdpShape& s,
                     void* stream) {
    if (rows <= 0 || layers <= 0) return;
    const int cols = s.conv_cols();
    gdp_conv_commit_kernel<<<dim3((unsigned) ((cols + 255) / 256), (unsigned) layers), 256, 0, (cudaStream_t) stream>>>(
        in, ld, in_stride, state, (int64_t) (s.conv - 1) * cols, rows, cols, s.conv);
    check("gdp_conv_commit");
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
    if (s.conv < 2 || s.conv > 9) basalt::throw_runtime("mistral5 gdp_conv_prep: 2 to 9 taps");
    const int cols = s.conv_cols();
    bk::launch_pdl(gdp_conv_prep_kernel, dim3((unsigned) (cols / kGdpK + 1), (unsigned) rows), dim3(kGdpK), 0,
                   (cudaStream_t) stream, proj, ld, w, const_cast<float*>(state), cols, s.conv, out, in_copy, ab, ld_ab, a_log, dt_bias,
                   s.heads, s.n);
    check("gdp_conv_prep");
}

void gdp_conv_prompt(float* proj, int64_t ld, const float* w, float* state, int rows, const GdpShape& s,
                     float* history, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, void* stream) {
    const int cols = s.conv_cols(), n = s.conv - 1;
    if (n < 1 || n > 8 || rows < n || ld < cols) basalt::throw_runtime("mistral5 gdp_conv_prompt: taps, rows or stride");
    const auto st = (cudaStream_t) stream;
    const unsigned tiles = (unsigned) s.tiles(rows);
    bk::launch_pdl(gdp_history_kernel<float>, dim3((unsigned) ((cols * n + 255) / 256), tiles), dim3(256), 0, st,
                   proj, ld, state, history, cols, n, rows);
    const dim3 grid((unsigned) (cols / kGdpK + 1), tiles);
    const auto go = [&](auto kernel) {
        bk::launch_pdl(kernel, grid, dim3(kGdpK), 0, st, proj, ld, w, history, cols, ab, ld_ab, a_log, dt_bias, s.heads, s.n, rows);
    };
    switch (s.conv) {
    case 2: go(gdp_conv_prep_rows_kernel<2>); break;
    case 3: go(gdp_conv_prep_rows_kernel<3>); break;
    case 4:
        if ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) {
            const dim3 grid4((unsigned) (((cols / kGdpK) + 3) / 4 + 1), tiles);
            bk::launch_pdl(gdp_conv_prep_rows4_kernel<float>, grid4, dim3(kGdpK), 0, st, proj, ld, w, history, cols, ab, ld_ab,
                           a_log, dt_bias, s.heads, s.n, rows);
        } else {
            go(gdp_conv_prep_rows_kernel<4>);
        }
        break;
    case 5: go(gdp_conv_prep_rows_kernel<5>); break;
    case 6: go(gdp_conv_prep_rows_kernel<6>); break;
    case 7: go(gdp_conv_prep_rows_kernel<7>); break;
    case 8: go(gdp_conv_prep_rows_kernel<8>); break;
    default: go(gdp_conv_prep_rows_kernel<9>); break;
    }
    check("gdp_conv_prompt");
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
    default: basalt::throw_runtime("mistral5 gdp_scan: 1 to 4 Householder steps");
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
    case 3: {
        // A multi-row scan keeps two sets of inputs live. Four warps per
        // block give the scheduler smaller units for that longer recurrence.
        constexpr int W = 4;
        if (rows > 1)
            bk::launch_pdl(gdp_scan_kernel<3, W>, dim3((warps + W - 1) / W), dim3(W * 32), 0, st, conv, ab, ld_ab,
                           state, state_out, rows, s.heads, out);
        else
            bk::launch_pdl(gdp_scan_kernel<3>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                           s.heads, out);
        break;
    }
    case 4:
        bk::launch_pdl(gdp_scan_kernel<4>, grid, dim3(kScanWarps * 32), 0, st, conv, ab, ld_ab, state, state_out, rows,
                       s.heads, out);
        break;
    default: basalt::throw_runtime("mistral5 gdp_scan: 1 to 4 Householder steps");
    }
    check("gdp_scan");
}

void gdp_commit(const float* conv, const float* ab, float* state, int layers, int kept, const GdpShape& s, void* stream) {
    if (layers <= 0 || kept <= 0) return;
    const dim3 grid((unsigned) ((s.heads * kGdpV + kScanWarps - 1) / kScanWarps), (unsigned) layers);
    const auto launch = [&](auto kernel) {
        bk::launch_pdl(kernel, grid, dim3(kScanWarps * 32), 0, (cudaStream_t) stream, conv, ab, state, kept, s.heads);
    };
    switch (s.n) {
    case 1: launch(gdp_commit_kernel<1>); break;
    case 2: launch(gdp_commit_kernel<2>); break;
    case 3: launch(gdp_commit_kernel<3>); break;
    case 4: launch(gdp_commit_kernel<4>); break;
    default: basalt::throw_runtime("mistral5 gdp_commit: 1 to 4 Householder steps");
    }
    check("gdp_commit");
}

void gdp_gram(const float* conv, int64_t ld, float* ab, int64_t ld_ab, int rows, const GdpShape& s, void* stream) {
    if (rows <= 0) return;
    const dim3 grid((unsigned) ((s.heads + 7) / 8), (unsigned) rows), blk(256);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (s.n) {
    case 1: bk::launch_pdl(gdp_gram_kernel<1>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    case 2: bk::launch_pdl(gdp_gram_kernel<2>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    case 3: bk::launch_pdl(gdp_gram_kernel<3>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    case 4: bk::launch_pdl(gdp_gram_kernel<4>, grid, blk, 0, st, conv, ld, ab, ld_ab, s.heads); break;
    default: basalt::throw_runtime("mistral5 gdp_gram: 1 to 4 Householder steps");
    }
    check("gdp_gram");
}

void gdp_scan_prompt(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                     const GdpShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    // Share each staged query, key and record across twice as many values when two blocks per head fill the device.
    int dev = 0, sms = 0;
    const bool wide = core::current_device_integrated() && cudaGetDevice(&dev) == cudaSuccess &&
                      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0 && s.heads * 2 >= sms;
    const auto go = [&]<int Warps>() {
        constexpr int values = Warps * kScanRowsWarp;
        const dim3 grid((unsigned) (s.heads * (kGdpV / values)));
        const size_t smem = (size_t) kScanStages * ((kGdpK * (1 + s.n) + kScanRec + s.n * values) * sizeof(float) + 16);
        const auto launch = [&](auto kernel) {
            bk::launch_pdl(kernel, grid, dim3((Warps + 1) * 32), smem, st, conv, ld, ab, ld_ab, state, state_out, rows, s.heads, out);
        };
        switch (s.n) {
        case 1: launch(gdp_scan_prompt_kernel<1, Warps>); break;
        case 2: launch(gdp_scan_prompt_kernel<2, Warps>); break;
        case 3: launch(gdp_scan_prompt_kernel<3, Warps>); break;
        case 4: launch(gdp_scan_prompt_kernel<4, Warps>); break;
        default: basalt::throw_runtime("mistral5 gdp_scan_prompt: 1 to 4 Householder steps");
        }
    };
    if (wide) go.template operator()<8>();
    else go.template operator()<4>();
    check("gdp_scan_prompt");
}

void gdp_conv_prompt_bf16(uint16_t* proj, int64_t ld, const float* w, float* state, int rows, const GdpShape& s,
                          float* history, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias,
                          void* stream) {
    const int cols = s.conv_cols(), n = s.conv - 1;
    if (s.conv != 4 || rows < n || ld < cols)
        basalt::throw_runtime("mistral5 gdp_conv_prompt_bf16: requires conv=4");
    const auto st = (cudaStream_t) stream;
    const unsigned tiles = (unsigned) s.tiles(rows);
    bk::launch_pdl(gdp_history_kernel<uint16_t>, dim3((unsigned) ((cols * n + 255) / 256), tiles), dim3(256), 0, st,
                   proj, ld, state, history, cols, n, rows);
    const unsigned vec_blocks = (unsigned) (((cols / kGdpK) + 3) >> 2);
    bk::launch_pdl(gdp_conv_prep_rows4_kernel<uint16_t>, dim3(vec_blocks + 1, tiles), dim3(kGdpK), 0, st,
                   proj, ld, w, history, cols, ab, ld_ab, a_log, dt_bias, s.heads, s.n, rows);
    check("gdp_conv_prompt_bf16");
}

__device__ __forceinline__ size_t sf_idx_128x4_gn(int r, int kb, int k_blocks) {
    const int kt = (k_blocks + 3) >> 2;
    return (((size_t) (r >> 7) * kt + (kb >> 2)) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (kb & 3);
}

template <bool kSwizzleLt>
__global__ void gdp_gate_norm_mxfp8_bf16_kernel(const float* __restrict__ x, const uint16_t* __restrict__ gate,
                                                int64_t ld, const float* __restrict__ w, float eps, int heads,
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
    const uint16_t* gr = gate + (size_t) r * ld + (size_t) h * kGdpV;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = __bfloat162float(__ushort_as_bfloat16(gr[lane + 32 * i]));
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
                scales[sf_idx_128x4_gn(row_off + r, h * (kGdpV >> 5) + i, kb_total)] = sb;
            else
                sr[i] = sb;
        }
    }
}

void gdp_gate_norm_mxfp8_bf16(const float* x, const uint16_t* gate, int64_t ld, const float* w, float eps, int rows,
                              const GdpShape& s, uint8_t* codes, uint8_t* scales, void* stream,
                              bool swizzle_128x4, int row_off) {
    if (rows <= 0) return;
    if (swizzle_128x4)
        bk::launch_pdl(gdp_gate_norm_mxfp8_bf16_kernel<true>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows),
                       dim3(256), 0, (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales, row_off);
    else
        bk::launch_pdl(gdp_gate_norm_mxfp8_bf16_kernel<false>, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows),
                       dim3(256), 0, (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, codes, scales, 0);
    check("gdp_gate_norm_mxfp8_bf16");
}

void gdp_gate_norm_bf16_gate(const float* x, const uint16_t* gate, int64_t ld, const float* w, float eps, int rows,
                             const GdpShape& s, float* y, void* codes, GdpCodes format, void* stream) {
    if (rows <= 0) return;
    const auto kernel = format == GdpCodes::MXFP8 ? gdp_gate_norm_kernel<true, uint16_t> : gdp_gate_norm_kernel<false, uint16_t>;
    bk::launch_pdl(kernel, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                   (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, y, codes);
    check("gdp_gate_norm_bf16_gate");
}

namespace {
__global__ void bf16_to_f32_vec4_kernel(const uint2* __restrict__ src, float4* __restrict__ dst, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 v = src[i];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    dst[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
}
}  // namespace

void bf16_to_f32(const uint16_t* src, float* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n >> 2;
    bf16_to_f32_vec4_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint2*>(src), reinterpret_cast<float4*>(dst), n4);
    check("bf16_to_f32");
}

void gdp_gate_norm(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s,
                   float* y, void* codes, GdpCodes format, void* stream) {
    if (rows <= 0) return;
    const auto kernel = format == GdpCodes::MXFP8 ? gdp_gate_norm_kernel<true> : gdp_gate_norm_kernel<false>;
    bk::launch_pdl(kernel, dim3((unsigned) ((s.heads + 7) / 8), (unsigned) rows), dim3(256), 0,
                   (cudaStream_t) stream, x, gate, ld, w, eps, s.heads, y, codes);
    check("gdp_gate_norm");
}

#include "gdp_conv_segs.cuh"


namespace {

__device__ __forceinline__ size_t sf_idx_128x4_ops(int r, int kb, int k_blocks) {
    const int kt = (k_blocks + 3) >> 2;
    return (((size_t) (r >> 7) * kt + (kb >> 2)) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (kb & 3);
}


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
    if (rows <= 0 || K <= 0 || K % 128 != 0) basalt::throw_invalid("mistral5 mx8_to_q4_0: K must be a multiple of 128");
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
    basalt::kernels::pdl_wait();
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
    if (rows <= 0 || K <= 0 || K % 128 != 0) basalt::throw_invalid("mistral5 mx8_to_nvfp4: K must be a multiple of 128");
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
        basalt::throw_invalid("mistral5 mx8_to_lt_mx8: rows and K must be multiples of 128");
    uint8_t* codes = static_cast<uint8_t*>(out);
    const size_t sc_off = ((size_t) rows * (size_t) K + 15) & ~(size_t) 15;
    uint8_t* scales = codes + sc_off;
    const int64_t blocks128 = rows * (K >> 7);
    mx8_to_lt_mx8_kernel<<<(unsigned) ((blocks128 + 1) / 2), 256, 0, (cudaStream_t) stream>>>(
        w, codes, scales, blocks128, (int) (K >> 7));
    check("mx8_to_lt_mx8");
}

namespace {
__global__ void swizzle_ue8m0_128x4_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                           int rows, int rows_pad, int k_blocks) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) rows_pad * k_blocks;
    if (idx >= total) return;
    const int r = (int) (idx / k_blocks);
    const int kb = (int) (idx - (int64_t) r * k_blocks);
    const uint8_t s = (r < rows) ? src[(size_t) r * k_blocks + kb] : 0u;
    dst[sf_idx_128x4_ops(r, kb, k_blocks)] = (s == 0xFFu) ? 0u : s;
}
// Single-launch fused decode/verify GDP megakernel (N==3, conv==4, K==128, V==64): 1 CTA per (head, seg), 512 threads.
__device__ __forceinline__ void gdp_decode_mega_stage(
    int h, int row0, int rows, int heads, const float* __restrict__ proj, int64_t ld, const float* __restrict__ conv_w,
    float* __restrict__ conv_state, bool conv_inplace, const float* __restrict__ ab_in, float* __restrict__ rec_ab,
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
    const int qk_grp = tid >> 7;
    const int qk_c = tid & 127;
    const int gcol_qk = (qk_grp == 0) ? (h * kGdpK + qk_c) : (qc + (h * 3 + (qk_grp - 1)) * kGdpK + qk_c);
    const int v_j = tid >> 6, v_c = tid & 63;
    const int gcol_v = qc + kc + (h * 3 + v_j) * kGdpV + v_c;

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
    const bool shift_inplace = conv_inplace && rows == 1;
    for (int r = 0; r < rows; ++r) {
        auto conv_at = [&](int c, const float4& wt, float& x_cur, float& x1_out, float& x2_out) -> float {
            const float x0 = (r >= 3) ? proj[(size_t) (row0 + r - 3) * ld + c] : conv_state[(size_t) r * cols + c];
            const float x1 = (r >= 2) ? proj[(size_t) (row0 + r - 2) * ld + c] : conv_state[(size_t) (r + 1) * cols + c];
            const float x2 = (r >= 1) ? proj[(size_t) (row0 + r - 1) * ld + c] : conv_state[(size_t) (r + 2) * cols + c];
            x_cur = proj[(size_t) (row0 + r) * ld + c];
            x1_out = x1;
            x2_out = x2;
            const float acc = wt.x * x0 + wt.y * x1 + wt.z * x2 + wt.w * x_cur;
            return acc / (1.0f + expf(-acc));
        };
        float x_cur_qk = 0.f, x1_qk = 0.f, x2_qk = 0.f;
        const float y_qk = conv_at(gcol_qk, wqk, x_cur_qk, x1_qk, x2_qk);
        if (shift_inplace) {
            conv_state[(size_t) 0 * cols + gcol_qk] = x1_qk;
            conv_state[(size_t) 1 * cols + gcol_qk] = x2_qk;
            conv_state[(size_t) 2 * cols + gcol_qk] = x_cur_qk;
        } else if (rec_in) {
            rec_in[(size_t) r * cols + gcol_qk] = x_cur_qk;
        }
        const float ws = warp_sum(y_qk * y_qk);
        if (lane == 0) s_wsum[warp] = ws;
        if (tid < 192) {
            float x_cur_v = 0.f, x1_v = 0.f, x2_v = 0.f;
            const float y_v = conv_at(gcol_v, wv, x_cur_v, x1_v, x2_v);
            if (shift_inplace) {
                conv_state[(size_t) 0 * cols + gcol_v] = x1_v;
                conv_state[(size_t) 1 * cols + gcol_v] = x2_v;
                conv_state[(size_t) 2 * cols + gcol_v] = x_cur_v;
            } else if (rec_in) {
                rec_in[(size_t) r * cols + gcol_v] = x_cur_v;
            }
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

__global__ void __launch_bounds__(512, 2) gdp_decode_mega_kernel(
    const float* __restrict__ proj, int64_t ld, const float* __restrict__ conv_w, float* __restrict__ conv_state,
    bool conv_inplace, const float* __restrict__ ab_in, float* __restrict__ rec_ab, int64_t ld_ab,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ state,
    float* __restrict__ state_out, float* __restrict__ rec_conv, float* __restrict__ rec_in,
    const float* __restrict__ norm_w, float eps, int rows, int heads, float* __restrict__ y_out, Q81* __restrict__ yq) {
    gdp_decode_mega_stage(blockIdx.x, 0, rows, heads, proj, ld, conv_w, conv_state, conv_inplace, ab_in, rec_ab,
                          ld_ab, a_log, dt_bias, state, state_out, rec_conv, rec_in, norm_w, eps, y_out, yq);
}

__global__ void __launch_bounds__(512, 2) gdp_decode_mega_segs_kernel(
    const float* __restrict__ proj, int64_t ld, const float* __restrict__ conv_w, const float* __restrict__ ab_in,
    int64_t ld_ab, const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* __restrict__ norm_w,
    float eps, int heads, float* __restrict__ y_out, Q81* __restrict__ yq, const GdpSeg* __restrict__ segs, GdpOff off) {
    __shared__ GdpSeg s_sg;
    if (threadIdx.x == 0) s_sg = segs[blockIdx.y];
    __syncthreads();
    const bool inplace = (s_sg.rows == 1);
    gdp_decode_mega_stage(blockIdx.x, s_sg.row0, s_sg.rows, heads, proj, ld, conv_w, s_sg.conv_state + off.conv_state,
                          inplace, ab_in, inplace ? nullptr : (s_sg.rec_ab + off.ab), ld_ab, a_log, dt_bias,
                          s_sg.state + off.state, s_sg.state_win + off.state,
                          inplace ? nullptr : (s_sg.rec_conv + off.rec), inplace ? nullptr : (s_sg.rec_in + off.rec),
                          norm_w, eps, y_out, yq);
}

__global__ void quantize_bf16_to_nvfp4_lt_kernel(const uint16_t* __restrict__ x, int rows, int K,
                                                   uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    // 16 lanes per 16-element NVFP4 block, 16 blocks per 256-thread CTA; kABoost = 8.0f matches kWBoost = 64.0f (alpha = 1/512).
    const int64_t blk = (int64_t) blockIdx.x * 16 + (threadIdx.x >> 4);
    const int kb16 = K >> 4;
    const int64_t total_blks = (int64_t) rows * kb16;
    const int lane = threadIdx.x & 15;
    if (blk >= total_blks) return;
    const int r = (int) (blk / kb16);
    const int kb = (int) (blk - (int64_t) r * kb16);
    const uint32_t bits = (uint32_t) x[(size_t) r * K + (kb << 4) + lane] << 16;
    const float v = __uint_as_float(bits);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    constexpr float kABoost = 8.0f;
    uint8_t s_code = 0u;
    float inv_s = 0.0f;
    if (amax > 0.0f) {
        const float s_want = fminf(amax * (kABoost / 6.0f), 448.0f);
        uint32_t u = __float_as_uint(s_want);
        const int exp_f = (int) ((u >> 23) & 0xffu) - 127;
        const int mant_f = (int) (u & 0x7fffffu);
        int e = exp_f + 7;
        int m = (mant_f + (1 << 19)) >> 20;
        if (m == 8) { m = 0; ++e; }
        if (e <= 0) {
            s_code = (uint8_t) max(1, (int) lroundf(s_want * 512.0f));
        } else if (e >= 15) {
            s_code = 0x7eu;
        } else {
            s_code = (uint8_t) ((e << 3) | m);
        }
        const int se = (s_code >> 3) & 15, sm = s_code & 7;
        const float s_dec = (se == 0) ? ldexpf((float) sm, -9) : ldexpf((float) (8 + sm), se - 10);
        inv_s = kABoost / s_dec;
    }
    const float q = v * inv_s;
    const float aq = fabsf(q);
    uint8_t mag = (aq < 0.25f) ? 0u : (aq < 0.75f) ? 1u : (aq < 1.25f) ? 2u : (aq < 1.75f) ? 3u
                : (aq < 2.5f) ? 4u : (aq < 3.5f) ? 5u : (aq < 5.0f) ? 6u : 7u;
    const uint8_t nib = mag | ((q < 0.0f && mag != 0u) ? 8u : 0u);
    const uint8_t hi = (uint8_t) __shfl_down_sync(0xffffffffu, (unsigned) nib, 1);
    if ((lane & 1) == 0) codes[(size_t) blk * 8 + (lane >> 1)] = (uint8_t) (nib | (hi << 4));
    if (lane == 0) scales[sf_idx_128x4_ops(r, kb, kb16)] = s_code;
}

}  // namespace

void quantize_bf16_to_nvfp4_lt(const uint16_t* x, int rows, int K, uint8_t* codes, uint8_t* scales, void* stream) {
    if (rows <= 0 || K <= 0 || K % 128 != 0) return;
    const int kb16 = K >> 4;
    const int rows_pad = (rows + 127) & ~127;
    if (rows_pad > rows) {
        // Zero padding scale rows so cuBLASLt 128x4 scale blocks never read uninitialized scales.
        cudaMemsetAsync(scales, 0, (size_t) rows_pad * kb16, (cudaStream_t) stream);
    }
    const int64_t total_blks = (int64_t) rows * kb16;
    quantize_bf16_to_nvfp4_lt_kernel<<<(unsigned) ((total_blks + 15) / 16), 256, 0, (cudaStream_t) stream>>>(
        x, rows, K, codes, scales);
    check("quantize_bf16_to_nvfp4_lt");
}

void gdp_decode_mega(const float* proj, int64_t ld, const float* conv_w, float* conv_state, const float* ab_in,
                     float* rec_ab, int64_t ld_ab, const float* a_log, const float* dt_bias, const float* state,
                     float* state_out, float* rec_conv, float* rec_in, const float* norm_w, float eps, int rows,
                     const GdpShape& s, float* y, void* yq, bool conv_inplace, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gdp_decode_mega_kernel, dim3((unsigned) s.heads), dim3(512), 0, (cudaStream_t) stream, proj, ld,
                   conv_w, conv_state, conv_inplace, ab_in, rec_ab, ld_ab, a_log, dt_bias, state, state_out, rec_conv,
                   rec_in, norm_w, eps, rows, s.heads, y, static_cast<Q81*>(yq));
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

void swizzle_ue8m0_128x4(const uint8_t* src, uint8_t* dst, int rows, int k_blocks, void* stream) {
    if (rows <= 0 || k_blocks <= 0) return;
    const int rows_pad = (rows + 127) & ~127;
    const int64_t total = (int64_t) rows_pad * k_blocks;
    swizzle_ue8m0_128x4_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        src, dst, rows, rows_pad, k_blocks);
    check("swizzle_ue8m0_128x4");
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
    basalt::kernels::launch_pdl(relu2_bf16_to_mxfp8_lt_kernel, dim3((unsigned) ((blocks + 15) / 16)), dim3(256), 0,
                   (cudaStream_t) stream, x, rows, K, cap, 1.0f / cap, codes, scales);
    check("relu2_bf16_to_mxfp8_lt");
}

void mx8_to_q4_k(const uint8_t* w, void* q4_k, int64_t rows, int64_t K, bool mse_clip, void* stream) {
    if (rows <= 0 || K <= 0 || K % 256 != 0) basalt::throw_invalid("mistral5 mx8_to_q4_k: K must be a multiple of 256");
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
    if (rows <= 0 || K <= 0 || K % 128 != 0) basalt::throw_invalid("mistral5 bf16_to_mx8: K must be a multiple of 128");
    const int64_t blocks128 = rows * (K / 128);
    bf16_to_mx8_kernel<<<(unsigned) ((blocks128 + 1) / 2), 256, 0, (cudaStream_t) stream>>>(w, mx8, blocks128, (int) (K / 128));
    check("bf16_to_mx8");
}


}  // namespace basalt::models::mistral5
