// src/models/mistral5/kernels/sm121_opt_parity.cpp - Parity tests for SM121 decode optimizations:
//   1. native_q4_0_mmvq 32-block cp.async staging (T=1..8 bitwise vs single-column calls at Nano trunk shapes)
//   2. native_mxfp8_mmvq 16-byte staged tiles (T=1..8 bitwise vs single-column calls at Nano projection shapes)
//   3. Single-copy neuron-major MXFP4 repack + zeroskip_a37_moe vs zeroskip_relu2_down (rows=1,4,8)
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace bk = basalt::kernels;
namespace m5 = basalt::models::mistral5;

namespace {

void die(const char* msg) {
    std::fprintf(stderr, "sm121_opt_parity: FAIL: %s\n", msg);
    std::exit(1);
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "sm121_opt_parity: CUDA %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void test_q40_staged32(cudaStream_t st) {
    std::mt19937 rng(101);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(-0.5f, 0.5f);

    struct Shape { const char* name; int m, k; } shapes[] = {
        {"gdp_in", 18432, 3072},
        {"gdp_out", 3072, 12288},
        {"mlp_up", 12288, 3072},
        {"sh_up", 4096, 3072},
        {"sh_dn", 3072, 4096},
    };
    const int max_m = 18432, max_k = 12288, max_t = 8;
    const size_t wb = size_t(max_m) * (max_k / 32);
    const size_t xb = size_t(max_t) * (max_k / 32);
    std::vector<uint8_t> hw(wb * 18), hx(xb * 36);
    for (size_t i = 0; i < wb; ++i) {
        half d = __float2half(scale_dist(rng));
        std::memcpy(&hw[i * 18], &d, 2);
        for (int b = 0; b < 16; ++b) hw[i * 18 + 2 + b] = uint8_t(byte_dist(rng));
    }
    for (size_t i = 0; i < xb; ++i) {
        half2 ds = __floats2half2_rn(scale_dist(rng), scale_dist(rng));
        std::memcpy(&hx[i * 36], &ds, 4);
        for (int b = 0; b < 32; ++b) hx[i * 36 + 4 + b] = uint8_t(byte_dist(rng));
    }
    void *dw = nullptr, *dx = nullptr;
    float *dy_ref = nullptr, *dy_bat = nullptr;
    ck(cudaMalloc(&dw, hw.size()), "malloc q40 w");
    ck(cudaMalloc(&dx, hx.size()), "malloc q40 x");
    ck(cudaMalloc(&dy_ref, size_t(max_m) * max_t * 4), "malloc q40 yref");
    ck(cudaMalloc(&dy_bat, size_t(max_m) * max_t * 4), "malloc q40 ybat");
    ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "h2d q40 w");
    ck(cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice), "h2d q40 x");

    for (const auto& s : shapes) {
        const size_t x_col_bytes = size_t(s.k / 32) * 36;
        for (int c = 0; c < max_t; ++c) {
            bk::native_q4_0_mmvq(dw, static_cast<const uint8_t*>(dx) + c * x_col_bytes,
                                 dy_ref + size_t(c) * s.m, s.k, s.m, 1, st);
        }
        ck(cudaStreamSynchronize(st), "sync q40 ref");
        std::vector<uint32_t> href(size_t(s.m) * max_t), hbat(size_t(s.m) * max_t);
        ck(cudaMemcpy(href.data(), dy_ref, href.size() * 4, cudaMemcpyDeviceToHost), "d2h q40 ref");
        for (int t = 1; t <= max_t; ++t) {
            bk::native_q4_0_mmvq(dw, dx, dy_bat, s.k, s.m, t, st);
            ck(cudaStreamSynchronize(st), "sync q40 bat");
            ck(cudaMemcpy(hbat.data(), dy_bat, size_t(s.m) * t * 4, cudaMemcpyDeviceToHost), "d2h q40 bat");
            int diffs = 0, nonfin = 0;
            for (size_t i = 0; i < size_t(s.m) * t; ++i) {
                float v = 0;
                std::memcpy(&v, &hbat[i], 4);
                if (!std::isfinite(v)) ++nonfin;
                if (hbat[i] != href[i]) ++diffs;
            }
            if (diffs || nonfin) {
                std::fprintf(stderr, "Q4_0 staged32 %s T=%d: diffs=%d nonfin=%d\n", s.name, t, diffs, nonfin);
                die("Q4_0 staged32 parity failed");
            }
        }
    }
    cudaFree(dw); cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_bat);
    std::printf("sm121_opt_parity: Q4_0 staged32 40/40 shape x T=1..8 bitwise 0-diff OK\n");
}

void test_mx8_staged(cudaStream_t st) {
    std::mt19937 rng(202);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(120, 132);
    std::uniform_real_distribution<float> scale_dist(-0.5f, 0.5f);

    struct Shape { const char* name; int m, k; } shapes[] = {
        {"qkv", 4608, 3072},
        {"sdsa_out", 3072, 4096},
        {"lat_down", 768, 3072},
        {"lat_up", 3072, 768},
    };
    const int max_m = 4608, max_k = 4096, max_t = 8;
    // MXFP8: 132 bytes per 128 elements (4 UE8M0 scales + 128 E4M3 codes)
    const size_t w_bytes = size_t(max_m) * (max_k / 128) * 132;
    const size_t xb = size_t(max_t) * (max_k / 32);
    std::vector<uint8_t> hw(w_bytes), hx(xb * 36);
    for (size_t i = 0; i < w_bytes; i += 132) {
        for (int b = 0; b < 4; ++b) hw[i + b] = uint8_t(exp_dist(rng));
        for (int b = 4; b < 132; ++b) {
            uint8_t v = uint8_t(byte_dist(rng));
            if ((v & 0x7f) == 0x7f) v &= 0x7e;  // avoid E4M3 NaN
            hw[i + b] = v;
        }
    }
    for (size_t i = 0; i < xb; ++i) {
        half2 ds = __floats2half2_rn(scale_dist(rng), scale_dist(rng));
        std::memcpy(&hx[i * 36], &ds, 4);
        for (int b = 0; b < 32; ++b) hx[i * 36 + 4 + b] = uint8_t(byte_dist(rng));
    }
    void *dw = nullptr, *dx = nullptr;
    float *dy_ref = nullptr, *dy_bat = nullptr;
    ck(cudaMalloc(&dw, hw.size()), "malloc mx8 w");
    ck(cudaMalloc(&dx, hx.size()), "malloc mx8 x");
    ck(cudaMalloc(&dy_ref, size_t(max_m) * max_t * 4), "malloc mx8 yref");
    ck(cudaMalloc(&dy_bat, size_t(max_m) * max_t * 4), "malloc mx8 ybat");
    ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "h2d mx8 w");
    ck(cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice), "h2d mx8 x");

    for (const auto& s : shapes) {
        const size_t x_col_bytes = size_t(s.k / 32) * 36;
        for (int c = 0; c < max_t; ++c) {
            bk::native_mxfp8_mmvq(dw, static_cast<const uint8_t*>(dx) + c * x_col_bytes,
                                  dy_ref + size_t(c) * s.m, s.k, s.m, 1, st);
        }
        ck(cudaStreamSynchronize(st), "sync mx8 ref");
        std::vector<uint32_t> href(size_t(s.m) * max_t), hbat(size_t(s.m) * max_t);
        ck(cudaMemcpy(href.data(), dy_ref, href.size() * 4, cudaMemcpyDeviceToHost), "d2h mx8 ref");
        for (int t : {1, 2, 4, 8}) {
            bk::native_mxfp8_mmvq(dw, dx, dy_bat, s.k, s.m, t, st);
            ck(cudaStreamSynchronize(st), "sync mx8 bat");
            ck(cudaMemcpy(hbat.data(), dy_bat, size_t(s.m) * t * 4, cudaMemcpyDeviceToHost), "d2h mx8 bat");
            int diffs = 0, nonfin = 0;
            for (size_t i = 0; i < size_t(s.m) * t; ++i) {
                float v = 0;
                std::memcpy(&v, &hbat[i], 4);
                if (!std::isfinite(v)) ++nonfin;
                if (hbat[i] != href[i]) ++diffs;
            }
            if (diffs || nonfin) {
                std::fprintf(stderr, "MXFP8 staged %s T=%d: diffs=%d nonfin=%d\n", s.name, t, diffs, nonfin);
                die("MXFP8 staged parity failed");
            }
        }
    }
    cudaFree(dw); cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_bat);
    std::printf("sm121_opt_parity: MXFP8 staged 16/16 shape x T={1,2,4,8} bitwise 0-diff OK\n");
}

template <int NFF>
void test_zeroskip_a37_nff(cudaStream_t st) {
    constexpr int LT = 768, K_TOP = 10, N_EXP = 16;
    const bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, NFF);
    bk::NativeExpertLayout Lg = L;
    bk::native_expert_gateless(Lg, 16.0f);

    std::mt19937 rng(303);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(121, 130);
    std::uniform_real_distribution<float> act_dist(-2.0f, 2.0f);

    // Allocate N_EXP synthetic MXFP4 expert blobs on device
    const size_t blob_bytes = Lg.bytes;
    uint8_t* d_blobs = nullptr;
    ck(cudaMalloc(&d_blobs, size_t(N_EXP) * blob_bytes), "malloc blobs");
    std::vector<uint8_t> h_blobs(size_t(N_EXP) * blob_bytes);
    for (int e = 0; e < N_EXP; ++e) {
        uint8_t* b = h_blobs.data() + size_t(e) * blob_bytes;
        for (size_t off = 0; off < blob_bytes; off += 17) {
            if (off < blob_bytes) b[off] = uint8_t(exp_dist(rng));
            for (size_t j = 1; j < 17 && off + j < blob_bytes; ++j) b[off + j] = uint8_t(byte_dist(rng));
        }
    }
    ck(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice), "h2d blobs");

    std::vector<unsigned long long> h_tab(N_EXP), h_wtab(N_EXP);
    for (int e = 0; e < N_EXP; ++e) {
        h_tab[e] = reinterpret_cast<unsigned long long>(d_blobs + size_t(e) * blob_bytes);
        h_wtab[e] = h_tab[e] + Lg.down_off;
    }
    unsigned long long *d_tab = nullptr, *d_wtab = nullptr;
    ck(cudaMalloc(&d_tab, N_EXP * sizeof(unsigned long long)), "malloc tab");
    ck(cudaMalloc(&d_wtab, N_EXP * sizeof(unsigned long long)), "malloc wtab");
    ck(cudaMemcpy(d_tab, h_tab.data(), N_EXP * sizeof(unsigned long long), cudaMemcpyHostToDevice), "h2d tab");
    ck(cudaMemcpy(d_wtab, h_wtab.data(), N_EXP * sizeof(unsigned long long), cudaMemcpyHostToDevice), "h2d wtab");

    // In-place repack of down weights
    m5::repack_mx4_down(d_tab, N_EXP, Lg.down_off, st, NFF);

    const int max_rows = 16, max_pairs = max_rows * K_TOP;
    float *d_x = nullptr, *d_out_ref = nullptr, *d_out_a37 = nullptr;
    void *d_xq = nullptr, *d_scr = nullptr;
    int32_t *d_ids = nullptr, *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_cnt = nullptr;
    uint16_t* d_act_ids = nullptr;
    unsigned long long *d_ptr = nullptr, *d_wptr = nullptr;

    ck(cudaMalloc(&d_x, size_t(max_rows) * LT * 4), "malloc x");
    ck(cudaMalloc(&d_xq, size_t(max_rows) * (LT / 32) * 36), "malloc xq");
    const size_t f = size_t(max_pairs) * NFF * 4;
    const size_t fa = (f + 255) & ~size_t(255);
    ck(cudaMalloc(&d_scr, 3 * fa), "malloc scr");
    ck(cudaMalloc(&d_out_ref, size_t(max_pairs) * LT * 4), "malloc out_ref");
    ck(cudaMalloc(&d_out_a37, size_t(max_pairs) * LT * 4), "malloc out_a37");
    ck(cudaMalloc(&d_ids, size_t(max_pairs) * 4), "malloc ids");
    ck(cudaMalloc(&d_start, size_t(max_pairs + 1) * 4), "malloc start");
    ck(cudaMalloc(&d_ng, 4), "malloc ng");
    ck(cudaMalloc(&d_dst, size_t(max_pairs) * 4), "malloc dst");
    ck(cudaMalloc(&d_tok, size_t(max_pairs) * 4), "malloc tok");
    ck(cudaMalloc(&d_cnt, size_t(max_pairs) * 4), "malloc cnt");
    ck(cudaMalloc(&d_act_ids, size_t(max_pairs) * NFF * 2), "malloc act_ids");
    ck(cudaMalloc(&d_ptr, size_t(max_pairs) * 8), "malloc ptr");
    ck(cudaMalloc(&d_wptr, size_t(max_pairs) * 8), "malloc wptr");

    std::vector<float> hx(size_t(max_rows) * LT);
    for (float& v : hx) v = act_dist(rng);
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "h2d x");

    for (int rows : {1, 4, 8, 16}) {
        const int pairs = rows * K_TOP;
        std::vector<int32_t> h_ids(pairs);
        for (int r = 0; r < rows; ++r)
            for (int k = 0; k < K_TOP; ++k) h_ids[r * K_TOP + k] = (r * 3 + k) % N_EXP;
        ck(cudaMemcpy(d_ids, h_ids.data(), pairs * 4, cudaMemcpyHostToDevice), "h2d ids");

        bk::native_quantize_q8_1(d_x, d_xq, LT, rows, st);
        bk::moe_plan(d_ids, rows, K_TOP, N_EXP, d_tab, d_ptr, d_start, d_ng, d_dst, d_tok, st,
                     nullptr, nullptr, nullptr, d_wtab, d_wptr);
        const int cap_g = std::min(pairs, N_EXP);

        bk::native_expert_grouped_gu_only(Lg, d_ptr, d_start, d_ng, d_tok, cap_g, pairs, d_xq, d_scr, st);
        m5::zeroskip_relu2_down(d_wtab ? d_wptr : d_wptr, d_start, d_ng, d_dst, cap_g, pairs, 16.0f, d_scr, d_act_ids, d_cnt, d_out_ref, st, NFF);
        m5::zeroskip_a37_moe(d_ptr, d_wptr, d_start, d_ng, d_dst, d_tok, pairs, d_xq, d_scr, d_act_ids, d_cnt, d_out_a37, st, false, NFF);
        ck(cudaStreamSynchronize(st), "sync a37");

        std::vector<float> href(size_t(pairs) * LT), ha37(size_t(pairs) * LT);
        ck(cudaMemcpy(href.data(), d_out_ref, href.size() * 4, cudaMemcpyDeviceToHost), "d2h out_ref");
        ck(cudaMemcpy(ha37.data(), d_out_a37, ha37.size() * 4, cudaMemcpyDeviceToHost), "d2h out_a37");
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < href.size(); ++i) {
            if (!std::isfinite(ha37[i]) || !std::isfinite(href[i])) die("non-finite in a37/zeroskip");
            const double d = double(ha37[i]) - double(href[i]);
            num += d * d;
            den += double(href[i]) * double(href[i]);
        }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        if (rel > 1e-5) {
            std::fprintf(stderr, "zeroskip_a37_moe rows=%d: rel_l2=%.3e > 1e-5\n", rows, rel);
            die("zeroskip_a37_moe parity failed");
        }
        std::printf("sm121_opt_parity: zeroskip_a37_moe<%d> rows=%d pairs=%d rel_l2=%.3e OK\n", NFF, rows, pairs, rel);
    }

    cudaFree(d_blobs); cudaFree(d_tab); cudaFree(d_wtab);
    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_scr);
    cudaFree(d_out_ref); cudaFree(d_out_a37);
    cudaFree(d_ids); cudaFree(d_start); cudaFree(d_ng);
    cudaFree(d_dst); cudaFree(d_tok); cudaFree(d_cnt);
    cudaFree(d_act_ids); cudaFree(d_ptr); cudaFree(d_wptr);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 12 || prop.minor != 1) return 77;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream create");
    test_q40_staged32(st);
    test_mx8_staged(st);
    test_zeroskip_a37_nff<4096>(st);
    test_zeroskip_a37_nff<2048>(st);
    cudaStreamDestroy(st);
    std::printf("mistral5_sm121_opt_parity: all passed\n");
    return 0;
}
