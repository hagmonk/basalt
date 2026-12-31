#include "models/mistral5/prompt.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

bool PromptPath::mx8_bf16(const Mx8& m, const float* x, int rows, uint16_t* y_bf16, cudaStream_t st) {
    if (!m_.prefill_lt() || !lt_ || !m.mx8_lt || !lt_sc_ || rows < 512 || m.K % 128 != 0 || m.rows % 128 != 0)
        return false;
    void* planes = out_act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    return mx8_planes_bf16(m, planes, rows, y_bf16, st);
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes, uint16_t* bf16_tmp) {
    if (!planes) planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st, bf16_tmp);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st) {
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

bool PromptPath::bf16_proj_ready(const GdpWeights& g, int rows) const {
    return m_.prefill_lt() && lt_ && (g.in.mx8_lt || g.in.nv4) && lt_sc_ && rows >= 512 &&
           g.in.K % 128 == 0 && g.in.rows % 128 == 0 && gdp_tc_scr_ != nullptr;
}

void PromptPath::gdp_input_bf16(const GdpWeights& g, const uint16_t* xa, int rows, uint16_t* proj, float* ab, int64_t ld,
                                cudaStream_t st, bool pre_swizzled) {
    if (g.in.nv4) {
        auto* nv4_codes = reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(xa) + (size_t) rows * g.in.K);
        quantize_bf16_to_nvfp4_lt(xa, rows, (int) g.in.K, nv4_codes, lt_sc_, st);
        const size_t wsc_off = ((size_t) g.in.rows * (size_t) (g.in.K >> 1) + 15u) & ~(size_t) 15u;
        lt_gemm(true, g.in.nv4, g.in.nv4 + wsc_off, nv4_codes, lt_sc_, (int) g.in.rows, rows, (int) g.in.K,
                1.0f / 512.0f, proj, true, st);
        gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
        return;
    }
    const auto* codes = reinterpret_cast<const uint8_t*>(xa + (size_t) rows * g.in.K);
    const uint8_t* sc = lt_sc_;
    if (pre_swizzled) {
        const size_t sc_off = (((size_t) rows * (size_t) g.in.K) + 255u) & ~(size_t) 255u;
        sc = codes + sc_off;
    } else {
        const size_t asc_off = ((size_t) rows * (size_t) g.in.K + 15) & ~(size_t) 15;
        swizzle_ue8m0_128x4(codes + asc_off, lt_sc_, rows, (int) (g.in.K >> 5), st);
    }
    const size_t wsc_off = ((size_t) g.in.rows * (size_t) g.in.K + 15) & ~(size_t) 15;
    lt_gemm(false, g.in.mx8_lt, g.in.mx8_lt + wsc_off, codes, sc, (int) g.in.rows, rows, (int) g.in.K,
            1.0f, proj, true, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

namespace {
struct LtPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayout_t lB = nullptr;
    cublasLtMatrixLayout_t lC = nullptr;
    cublasLtMatmulAlgo_t algo{};
};
using LtPlanMap = std::unordered_map<uint64_t, LtPlan>;
}  // namespace

void PromptPath::destroy_lt_plans(void* p) {
    auto* m = static_cast<LtPlanMap*>(p);
    if (!m) return;
    for (auto& kv : *m) {
        if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
        if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
        if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
        if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
    }
    delete m;
}

void PromptPath::lt_gemm(bool nv4, const void* w_codes, const void* w_scales, const void* a_codes, const void* a_scales,
                         int M, int N, int K, float alpha, void* y, bool out_bf16, cudaStream_t st) {
    // Optional L2-resident M-chunking (aligned to 128-row UE8M0 scale tiles) to keep activations hot across N-tiles.
    static const int lt_mchunk = [] {
        if (const char* e = std::getenv("MISTRAL5_LT_MCHUNK")) return std::atoi(e);
        return 0;
    }();
    if (!nv4 && lt_mchunk >= 512 && (lt_mchunk & 127) == 0 && M >= 4096 && N > lt_mchunk) {
        const size_t kt = (size_t) (((K >> 5) + 3) >> 2);
        const size_t sc_per_128 = kt << 9;
        const size_t y_elem = out_bf16 ? 2u : 4u;
        for (int n0 = 0; n0 < N; n0 += lt_mchunk) {
            const int nc = std::min(lt_mchunk, N - n0);
            lt_gemm(false, w_codes, w_scales,
                    static_cast<const uint8_t*>(a_codes) + (size_t) n0 * (size_t) K,
                    static_cast<const uint8_t*>(a_scales) + (size_t) (n0 >> 7) * sc_per_128,
                    M, nc, K, alpha,
                    static_cast<uint8_t*>(y) + (size_t) n0 * (size_t) M * y_elem,
                    out_bf16, st);
        }
        return;
    }
    const auto lt = static_cast<cublasLtHandle_t>(lt_);
    if (!lt_cache_) lt_cache_ = new LtPlanMap();
    auto* cache = static_cast<LtPlanMap*>(lt_cache_);
    const uint64_t key = ((uint64_t) nv4 << 63) | ((uint64_t) out_bf16 << 62) |
                         ((uint64_t) (M & 0xFFFFFu) << 40) | ((uint64_t) (N & 0xFFFFFu) << 20) | (uint64_t) (K & 0xFFFFFu);
    LtPlan* plan = nullptr;
    if (auto it = cache->find(key); it != cache->end()) plan = &it->second;
    if (!plan) {
        LtPlan local{};
        if (cublasLtMatmulDescCreate(&local.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("mistral5 prompt lt_gemm: desc create failed");
        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        const cublasLtMatmulMatrixScale_t sm = nv4 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                                                   : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scales, sizeof(w_scales));
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scales, sizeof(a_scales));

        const cudaDataType_t dt_in = nv4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
        const cudaDataType_t dt_out = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
        cublasLtMatrixLayoutCreate(&local.lA, dt_in, (uint64_t) K, (uint64_t) M, (int64_t) K);
        cublasLtMatrixLayoutCreate(&local.lB, dt_in, (uint64_t) K, (uint64_t) N, (int64_t) K);
        cublasLtMatrixLayoutCreate(&local.lC, dt_out, (uint64_t) M, (uint64_t) N, (int64_t) M);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        const size_t ws_b = kBlasWorkspace;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_b, sizeof(ws_b));
        static const bool sm121_lt_tune = [] {
            if (const char* e = std::getenv("MISTRAL5_PREFILL_LT_TUNE")) return e[0] != '0';
            int dev = 0, maj = 0, min = 0;
            return cudaGetDevice(&dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                   maj == 12 && min == 1;
        }();
        cublasLtMatmulHeuristicResult_t res[8]{};
        int nres = 0;
        const int want = sm121_lt_tune && !nv4 && N >= 4096 ? 8 : 1;
        const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, local.desc, local.lA, local.lB, local.lC, local.lC,
                                                                 pref, want, res, &nres);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs != CUBLAS_STATUS_SUCCESS || nres == 0) {
            cublasLtMatrixLayoutDestroy(local.lA);
            cublasLtMatrixLayoutDestroy(local.lB);
            cublasLtMatrixLayoutDestroy(local.lC);
            cublasLtMatmulDescDestroy(local.desc);
            throw std::runtime_error("mistral5 prompt lt_gemm: heuristic failed (" + std::to_string((int) hs) + ")");
        }
        int pick = 0;
        if (sm121_lt_tune && !nv4 && N >= 4096 && nres > 1) {
            const bool want_id70 = (K <= 4096) && ((N & 127) == 0 || M >= 4096);
            const bool want_id67_t20 = (K > 4096);
            for (int i = 0; i < nres; ++i) {
                int id = 0, tile = 0, sk = 1;
                size_t sz = 0;
                cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &sz);
                cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile), &sz);
                cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk), &sz);
                if (want_id70 && id == 70 && tile == 20 && sk == 1) { pick = i; break; }
                if (want_id67_t20 && id == 67 && tile == 20 && sk == 1) { pick = i; break; }
            }
        }
        local.algo = res[pick].algo;
        plan = &cache->emplace(key, local).first->second;
    } else {
        cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scales, sizeof(w_scales));
        cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scales, sizeof(a_scales));
    }
    const float beta = 0.0f;
    const cublasStatus_t ms = cublasLtMatmul(lt, plan->desc, &alpha, w_codes, plan->lA, a_codes, plan->lB, &beta,
                                             y, plan->lC, y, plan->lC, &plan->algo, blas_ws_, kBlasWorkspace, st);
    if (ms != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("mistral5 prompt lt_gemm: matmul failed (" + std::to_string((int) ms) + ")");
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st, uint16_t* bf16_tmp) {
    if (m_.prefill_lt() && lt_ && m.mx8_lt && lt_sc_ && rows >= 512 &&
        m.K % 128 == 0 && m.rows % 128 == 0) {
        const size_t asc_off = ((size_t) rows * (size_t) m.K + 15) & ~(size_t) 15;
        swizzle_ue8m0_128x4(static_cast<const uint8_t*>(planes) + asc_off, lt_sc_, rows, (int) (m.K >> 5), st);
        const size_t wsc_off = ((size_t) m.rows * (size_t) m.K + 15) & ~(size_t) 15;
        if (bf16_tmp) {
            lt_gemm(false, m.mx8_lt, m.mx8_lt + wsc_off, planes, lt_sc_, (int) m.rows, rows, (int) m.K, 1.0f, bf16_tmp, true, st);
            bf16_to_f32(bf16_tmp, y, (int64_t) rows * m.rows, st);
        } else {
            lt_gemm(false, m.mx8_lt, m.mx8_lt + wsc_off, planes, lt_sc_, (int) m.rows, rows, (int) m.K, 1.0f, y, false, st);
        }
        return;
    }
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

bool PromptPath::mx8_planes_bf16(const Mx8& m, const void* planes, int rows, uint16_t* y_bf16, cudaStream_t st) {
    if (!m_.prefill_lt() || !lt_ || !m.mx8_lt || !lt_sc_ || rows < 512 || m.K % 128 != 0 || m.rows % 128 != 0)
        return false;
    const size_t asc_off = ((size_t) rows * (size_t) m.K + 15) & ~(size_t) 15;
    swizzle_ue8m0_128x4(static_cast<const uint8_t*>(planes) + asc_off, lt_sc_, rows, (int) (m.K >> 5), st);
    const size_t wsc_off = ((size_t) m.rows * (size_t) m.K + 15) & ~(size_t) 15;
    lt_gemm(false, m.mx8_lt, m.mx8_lt + wsc_off, planes, lt_sc_, (int) m.rows, rows, (int) m.K, 1.0f, y_bf16, true, st);
    return true;
}

bool PromptPath::mx8_lt(const Mx8& m, const void* codes, const uint8_t* scales, int rows, float* y, cudaStream_t st) {
    if (!m_.prefill_lt() || !lt_ || !m.mx8_lt || !scales || rows < 512 || m.K % 128 != 0 || m.rows % 128 != 0)
        return false;
    const size_t wsc_off = ((size_t) m.rows * (size_t) m.K + 15) & ~(size_t) 15;
    lt_gemm(false, m.mx8_lt, m.mx8_lt + wsc_off, codes, scales, (int) m.rows, rows, (int) m.K, 1.0f, y, false, st);
    return true;
}

bool PromptPath::mx8_lt_bf16(const Mx8& m, const void* codes, const uint8_t* scales, int rows, uint16_t* y_bf16,
                             cudaStream_t st) {
    if (!m_.prefill_lt() || !lt_ || !m.mx8_lt || !scales || rows < 512 || m.K % 128 != 0 || m.rows % 128 != 0)
        return false;
    const size_t wsc_off = ((size_t) m.rows * (size_t) m.K + 15) & ~(size_t) 15;
    lt_gemm(false, m.mx8_lt, m.mx8_lt + wsc_off, codes, scales, (int) m.rows, rows, (int) m.K, 1.0f, y_bf16, true, st);
    return true;
}

static bool mlp_fused_up_on() {
    static const bool on = [] {
        if (const char* e = std::getenv("MISTRAL5_MLP_FUSED_UP")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    return on;
}

bool PromptPath::mlp_bf16(const Mx8& up, const Mx8& down, int rows, uint16_t* y_bf16, cudaStream_t st) {
    const bool has_up = up.mx8_lt != nullptr || (mlp_fused_up_on() && up.w && up.K % 512 == 0);
    if (!m_.prefill_lt() || !lt_ || !has_up || !down.mx8_lt || !lt_sc_ || rows < 512 ||
        up.K % 128 != 0 || up.rows % 128 != 0 || down.K != up.rows || down.rows % 128 != 0)
        return false;
    const void* planes = input_planes();
    const size_t asc_off = ((size_t) rows * (size_t) up.K + 15) & ~(size_t) 15;
    swizzle_ue8m0_128x4(static_cast<const uint8_t*>(planes) + asc_off, lt_sc_, rows, (int) (up.K >> 5), st);
    return mlp_bf16_lt(up, down, rows, planes, lt_sc_, y_bf16, st);
}

bool PromptPath::mlp_bf16_lt(const Mx8& up, const Mx8& down, int rows, const void* codes, const uint8_t* scales,
                             uint16_t* y_bf16, cudaStream_t st) {
    auto* base = reinterpret_cast<uint8_t*>(w_->proj);
    const bool use_fused = mlp_fused_up_on() && up.w && mx::dense_relu2_fits(up.K, up.w, up.rows, base);
    if (!m_.prefill_lt() || !lt_ || (!up.mx8_lt && !use_fused) || !down.mx8_lt || !scales || rows < 512 ||
        up.K % 128 != 0 || up.rows % 128 != 0 || down.K != up.rows || down.rows % 128 != 0)
        return false;
    uint8_t* hc = nullptr;
    uint8_t* hs = nullptr;
    if (use_fused) {
        hc = base;
        const size_t hc_b = (((size_t) rows * (size_t) up.rows) + 255u) & ~(size_t) 255u;
        hs = hc + hc_b;
        mx::dense_relu2_mxfp8_lt(up.w, up.rows, up.K, codes, scales, rows, m_.geo().clamp, hc, hs, st);
    } else {
        const size_t u_wsc = ((size_t) up.rows * (size_t) up.K + 15) & ~(size_t) 15;
        auto* h_bf16 = reinterpret_cast<uint16_t*>(base);
        const size_t h_bf16_b = (((size_t) rows * (size_t) up.rows * 2u) + 255u) & ~(size_t) 255u;
        hc = base + h_bf16_b;
        const size_t hc_b = (((size_t) rows * (size_t) up.rows) + 15u) & ~(size_t) 15u;
        hs = hc + hc_b;
        lt_gemm(false, up.mx8_lt, up.mx8_lt + u_wsc, codes, scales, (int) up.rows, rows, (int) up.K, 1.0f, h_bf16, true, st);
        relu2_bf16_to_mxfp8_lt(h_bf16, rows, (int) up.rows, m_.geo().clamp, hc, hs, st);
    }
    const size_t d_wsc = ((size_t) down.rows * (size_t) down.K + 15) & ~(size_t) 15;
    lt_gemm(false, down.mx8_lt, down.mx8_lt + d_wsc, hc, hs, (int) down.rows, rows, (int) down.K, 1.0f, y_bf16, true, st);
    return true;
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    auto* base = reinterpret_cast<uint8_t*>(w_->proj);
    const bool use_fused = mlp_fused_up_on() && up.w && mx::dense_relu2_fits(up.K, up.w, up.rows, base);
    if (m_.prefill_lt() && lt_ && (up.mx8_lt || use_fused) && down.mx8_lt && lt_sc_ &&
        rows >= 512 && up.K % 128 == 0 && up.rows % 128 == 0 && down.K == up.rows && down.rows % 128 == 0) {
        const void* planes = input_planes();
        const size_t asc_off = ((size_t) rows * (size_t) up.K + 15) & ~(size_t) 15;
        swizzle_ue8m0_128x4(static_cast<const uint8_t*>(planes) + asc_off, lt_sc_, rows, (int) (up.K >> 5), st);
        uint16_t* y_bf16 = nullptr;
        uint8_t* hc = nullptr;
        uint8_t* hs = nullptr;
        if (use_fused) {
            hc = base;
            const size_t hc_b = (((size_t) rows * (size_t) up.rows) + 255u) & ~(size_t) 255u;
            hs = hc + hc_b;
            const size_t hs_b = ((((size_t) ((rows + 127) & ~127) * (size_t) (up.rows >> 5))) + 255u) & ~(size_t) 255u;
            y_bf16 = reinterpret_cast<uint16_t*>(hs + hs_b);
            mx::dense_relu2_mxfp8_lt(up.w, up.rows, up.K, planes, lt_sc_, rows, m_.geo().clamp, hc, hs, st);
        } else {
            const size_t u_wsc = ((size_t) up.rows * (size_t) up.K + 15) & ~(size_t) 15;
            y_bf16 = reinterpret_cast<uint16_t*>(base);
            const size_t h_bf16_b = (((size_t) rows * (size_t) up.rows * 2u) + 255u) & ~(size_t) 255u;
            hc = base + h_bf16_b;
            const size_t hc_b = (((size_t) rows * (size_t) up.rows) + 15u) & ~(size_t) 15u;
            hs = hc + hc_b;
            lt_gemm(false, up.mx8_lt, up.mx8_lt + u_wsc, planes, lt_sc_, (int) up.rows, rows, (int) up.K, 1.0f, y_bf16, true, st);
            relu2_bf16_to_mxfp8_lt(y_bf16, rows, (int) up.rows, m_.geo().clamp, hc, hs, st);
        }
        const size_t d_wsc = ((size_t) down.rows * (size_t) down.K + 15) & ~(size_t) 15;
        lt_gemm(false, down.mx8_lt, down.mx8_lt + d_wsc, hc, hs, (int) down.rows, rows, (int) down.K, 1.0f, y_bf16, true, st);
        bf16_to_f32(y_bf16, y, (int64_t) rows * down.rows, st);
        return;
    }
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    mx8_planes(down, eb_.xq_h, rows, y, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, act_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, act_, rows, y, ld_y, false, st);
}

void PromptPath::bf16_preq_out(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, void* y,
                               int64_t ld_y, bool out_bf16, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &zero, y, out_bf16 ? CUDA_R_16BF : CUDA_R_32F, (int) ld_y,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    // after the stream, which resets a handle to the default pool this model's start shrinks (blas_own_workspaces)
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const uint16_t* x_hi, const uint16_t* x_lo, int rows, const uint16_t* router, const float* bias,
                       const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw,
                       float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        std::string err;
        if (!issue(0, rows, st, err)) throw std::runtime_error(err);
        first_pending_ = false;
    }
    gemm_xb(lat_down, g.n_latent, E, x_hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, x_hi, rows, rlog, g.n_expert, false, st);
    if (x_lo) gemm_xb(router, g.n_expert, E, x_lo, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

namespace {
int prefill_w4a4_mode(bool reproducible) {
    if (reproducible) return 0;
    static const int mode = [] {
        if (const char* e = std::getenv("MISTRAL5_PREFILL_W4A4")) return std::atoi(e);
        int d = 0, maj = 0, min = 0;
        if (cudaGetDevice(&d) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
            maj == 12 && min == 1)
            return 3;
        return 0;
    }();
    return mode;
}

int prefill_short_w4a8_max_rows() {
    static const int cap = [] {
        if (const char* e = std::getenv("MISTRAL5_PREFILL_SHORT_W4A8")) return std::atoi(e);
        int d = 0, maj = 0, min = 0;
        if (cudaGetDevice(&d) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
            maj == 12 && min == 1)
            return 1024;
        return 0;
    }();
    return cap;
}

int prefill_w4a4_for_rows(int rows, bool reproducible) {
    const int mode = prefill_w4a4_mode(reproducible);
    if (mode > 0 && rows <= prefill_short_w4a8_max_rows()) return 0;
    return mode;
}
}  // namespace

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw, uint16_t* out_bf16) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    const bool use_nm = b.neuron_major && !colmajor_down && !down_sectors && !rw;
    const int w4a4 = use_nm ? prefill_w4a4_for_rows(rows, false) : 0;
    const bool up_nv4 = w4a4 >= 3;
    const bool up_w4a4 = w4a4 == 2;
    const bool up_fast = up_nv4 || up_w4a4;
    const bool dn_w4a4 = w4a4 >= 1;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    if (up_fast) mx::plan_blocks(b.bounds, NE, b.blk, st);
    else mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8 or SM121 W4A4/NVFP4
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = up_fast ? mx::max_blocks(max_pairs, NE) : mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.neuron_major = use_nm && b.up_neuron_major;
    up.a_mxfp4 = up_w4a4;
    up.a_nvfp4_split = up_nv4;
    up.out_scale = up_nv4 ? (1.0f / 512.0f) : 1.0f;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8/MXFP4 in the product's epilogue: H never lands in FP32
    up.relu2_mxfp4 = dn_w4a4;
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    if (dn_w4a4 != up_fast) mx::plan_blocks(b.bounds, NE, b.blk, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.relu2_mxfp4 = false;
    dn.a_nvfp4_split = false;
    dn.out_scale = 1.0f;
    dn.a_mxfp4 = dn_w4a4;
    dn.blocks = dn_w4a4 ? mx::max_blocks(max_pairs, NE) : mx::max_blocks_w4(max_pairs, NE);
    dn.neuron_major = use_nm;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out_bf16 ? nullptr : out;
    dn.dst_bf16 = out_bf16;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

bool PromptPath::experts_write_bf16(int l) const {
    return eb_.neuron_major && !staging_ && !(m_.tier() && (m_.tier()->fmt(l).sparse_down || m_.tier()->fmt(l).down_sectors));
}

void PromptPath::quantize_latent(const float* lat, int rows, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    const bool use_nm = eb_.neuron_major && !staging_;
    const int w4a4 = use_nm ? prefill_w4a4_for_rows(rows, m_.flags().reproducible) : 0;
    if (w4a4 >= 3) mx::quantize_tokens_nvfp4_split(lat, rows, LT, LT, route_act_, st);
    else if (w4a4 == 2) mx::quantize_tokens_mxfp4(lat, rows, LT, LT, route_act_, st);
    else mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st, bool lat_ready,
                         uint16_t* out_bf16) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (!lat_ready) quantize_latent(lat, rows, st);
    if (staging_ && routed_) return experts_routed(l, lat, ids, rows, out, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l % banks_], 0);
    const bool colmajor_dn = m_.tier() && m_.tier()->fmt(l).sparse_down;
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, ids, rows,
                    (int64_t) rows * g.n_used, out, st, colmajor_dn, m_.tier() && m_.tier()->fmt(l).down_sectors, nullptr,
                    out_bf16);
    if (l == 0) pass_rows_ += rows;
    if (staging_ && !hold_ && l + 1 == g.n_moe && pass_timed_ && cudaEventRecord(pass_ev_[1], st) == cudaSuccess) timed_rows_ = pass_rows_;
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l % banks_], st);   // only the last chunk releases the layer's staging
        // Let the first sort and products launch before another transfer can block their first use.
        if (l + 1 < g.n_moe) {
            std::string err;
            if (!issue(l + 1, rows, st, err)) throw std::runtime_error(err);
        }
    }
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    if (key_aligned + q_bytes > go_bytes) return false;
    // w_->go is dead once idx_prepare finishes, but verify qf does not overlap [w_->go, w_->go + go_bytes).
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    if (qf0 < go1 && qf1 > go0) return false;
    k_panels = reinterpret_cast<uint32_t*>(w_->go);
    q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w_->go) + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

}  // namespace basalt::models::mistral5
