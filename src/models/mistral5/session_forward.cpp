// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <cmath>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A window of `rows` rows at pos0 (rows <= kRows): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err,
                      bool use_vhead, const float* host_embeds) {
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err) || !ex->launch_peers(rows, err)) return false;
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    const uint64_t key = ((uint64_t) gs_parity_ << 57) | ((use_vhead ? 1ull : 0ull) << 56) | ((uint64_t) keys << 17) |
                         ((uint64_t) ex->all_on_card() << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    TpGraphMode gmode = TpGraphMode::Direct;
    if (!embeds && m_.tp_graph_ok()) {
        constexpr size_t kMaxTpGraphs = 32;
        if (graphs_.find(key) != graphs_.end()) {
            gmode = TpGraphMode::Replay;
        } else if (direct_.insert(key).second || nocapture_.count(key) != 0 ||
                   (m_.tp_active() && graphs_.size() >= kMaxTpGraphs)) {
            gmode = TpGraphMode::Direct;
        } else {
            gmode = TpGraphMode::CaptureAndLaunch;
        }
    }
    if (m_.tp_leader()) {
        TpHeader h{};
        h.op = (uint8_t) TpOp::Forward;
        h.flags = (uint8_t) gmode | (embeds ? 0x80u : 0u);
        h.slot = (uint16_t) slot_id_;
        h.aux = (uint32_t) rows;
        h.pos = pos0;
        h.key = key;
        if (embeds) {
            std::vector<float> tmp;
            const float* src = host_embeds;
            if (!src) {
                tmp.resize((size_t) rows * g_.n_embd);
                if (cudaStreamSynchronize(stream_) != cudaSuccess ||
                    cudaMemcpy(tmp.data(), embeds, tmp.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = "cannot stage picture rows for TP worker";
                    return false;
                }
                src = tmp.data();
            }
            if (!m_.tp_send(h, src, (size_t) rows * g_.n_embd * sizeof(float), false, &err)) return false;
        } else {
            int32_t tbuf[kRows] = {};
            if (tokens) std::copy(tokens, tokens + rows, tbuf);
            if (!m_.tp_send(h, tbuf, (size_t) rows * sizeof(int32_t), false, &err)) return false;
        }
    }
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true, -1, use_vhead);
        } else if (gmode == TpGraphMode::Replay) {
            ok = graphs_.find(key)->second.launch(stream_, err);
        } else if (gmode == TpGraphMode::Direct) {
            embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true, -1, use_vhead);
        } else {
            core::CapturedGraph gr;
            ok = gr.begin(stream_, err);
            if (ok) {
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true, -1, use_vhead);
                ok = gr.end(stream_, err) && gr.launch(stream_, err);
            }
            if (ok) {
                graphs_.emplace(key, std::move(gr));
            } else if (!m_.tp_active() && gr.status() == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                err.clear();
                graphs_.clear();
                nocapture_.insert(key);
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true, -1, use_vhead);
                ok = true;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    ex->issue_copies();
    ex->end_window(rows, stream_);
    win_pos_ = pos0;
    win_rows_ = rows;
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return ok && check(err) && !ex->failed(err);
}

void Session::mx8_xq(const Mx8& m, const void* xq_in, int rows, float* y) {
    if (m.q4 || m.q4k) {
        const size_t xq_row_b = (size_t) (m.K / 32) * 36;
        for (int r0 = 0; r0 < rows; r0 += 8) {
            const int n = std::min(8, rows - r0);
            const void* xq = static_cast<const uint8_t*>(xq_in) + (size_t) r0 * xq_row_b;
            float* yr = y + (size_t) r0 * m.rows;
            if (m.q4) bk::native_q4_0_mmvq(m.q4, xq, yr, (int) m.K, (int) m.rows, n, stream_);
            else bk::native_q4_k_mmvq(m.q4k, xq, yr, (int) m.K, (int) m.rows, n, stream_);
        }
        return;
    }
    bk::native_mxfp8_mmvq(m.w, xq_in, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize) {
    if (prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (quantize) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    mx8_xq(m, w.xq, rows, y);
}

void Session::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (prompt_rows(rows)) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go. A batch window's products run over every row, the recurrence over each
// segment's rows on its session's state and records.
namespace {
bool prefill_fuse_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("MISTRAL5_PREFILL_FUSE");
        return !e || e[0] != '0';
    }();
    return on;
}
}  // namespace

void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq, bool out_bf16) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    const bool preq = prompt_rows(rows) && xq && prompt_ != nullptr;
    static const bool bf16_proj_on = [] {
        if (const char* e = std::getenv("MISTRAL5_PREFILL_BF16_PROJ")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    static const int gdp_slice_rows_cfg = [] {
        const char* e = std::getenv("MISTRAL5_GDP_SLICE");
        if (e) {
            const int v = std::atoi(e);
            return v <= 0 ? 0 : (v == 1 ? 128 : v);
        }
        int dev = 0, l2_bytes = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev) == cudaSuccess &&
            l2_bytes > 0 && l2_bytes <= 32 * 1024 * 1024) {
            return 128;
        }
        return 128;
    }();
    const bool use_bf16_proj = !window && preq && prefill_fuse_enabled() && bf16_proj_on &&
                               gdp_slice_rows_cfg > 0 && rows > gdp_slice_rows_cfg;
    if (use_bf16_proj) prompt_->mx8_preq_bf16(b.gdp.in, rows, reinterpret_cast<uint16_t*>(w.proj), stream_);
    else if (preq) prompt_->mx8_preq(b.gdp.in, rows, w.proj, stream_);
    else mx8(w, b.gdp.in, w.xa, rows, w.proj, !xq);
    const bool batch = !segs_.empty();
    float* ab = window && !batch ? rec_ab_ + (size_t) b.state * kRows * abw : w.ab;
    static const bool use_wy = [] {
        if (const char* e = std::getenv("MISTRAL5_GDP_WY")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    const bool wy_compact_ab = use_bf16_proj && use_wy && s.n == 3 && s.conv == 4;
    const int64_t lab = (window || wy_compact_ab) ? abw : abw + (int64_t) s.heads * s.rec_n();   // WY skips Gram tail in w.ab
    if (preq) prompt_->bf16_preq(b.gdp.ab.w, abw, E, rows, ab, lab, stream_);
    else bf16(b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    if (window) {
        if (gdp_decode_mega_on() && s.n == 3 && s.conv == 4 && !prompt_rows(rows)) {
            if (batch) {
                const GdpOff off{(int64_t) b.state * (s.conv - 1) * cc, (int64_t) b.state * kRows * cc,
                                 (int64_t) b.state * kRows * abw, (int64_t) b.state * (int64_t) sf};
                gdp_decode_mega_segs(w.proj, P, b.gdp.conv, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, b.gdp.norm,
                                     g_.rms_eps, s, nullptr, w.xq, m_.batch().gseg, (int) segs_.size(), off, stream_);
            } else {
                normalize_gconv();
                gconv_inplace_ = false;
                float* in = rec_in_ + (size_t) b.state * kRows * cc;
                float* conv = rows > 1 ? (rec_conv_ + (size_t) b.state * kRows * cc) : nullptr;
                float* rab = rows > 1 ? ab : nullptr;
                gdp_decode_mega(w.proj, P, b.gdp.conv, cst, ab, rab, abw, b.gdp.a_log, b.gdp.dt_bias, st,
                                gs_win_ + (size_t) b.state * sf, conv, in, b.gdp.norm, g_.rms_eps, rows, s, nullptr,
                                w.xq, stream_);
            }
            mx8(w, b.gdp.out, w.gn, rows, w.upd, false);
            return;
        }
        if (!batch) {
            normalize_gconv();
            gconv_inplace_ = false;
        }
        if (batch) {   // every segment in one launch each, on its own session's history, records and states
            const GdpOff off{(int64_t) b.state * (s.conv - 1) * cc, (int64_t) b.state * kRows * cc, (int64_t) b.state * kRows * abw,
                             (int64_t) b.state * (int64_t) sf};
            const int nseg = (int) segs_.size();
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, m_.batch().gseg, nseg, off,
                               stream_);
            gdp_scan_segs(abw, s, w.go, m_.batch().gseg, nseg, off, stream_);
        } else {
            float* in = rec_in_ + (size_t) b.state * kRows * cc;
            float* conv = rec_conv_ + (size_t) b.state * kRows * cc;
            // the records keep the inputs and the prepared rows
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            gdp_scan(conv, ab, abw, st, gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);
        }
    } else {
        if (batch) {
            for (const Seg& sg : segs_) {
                sg.s->normalize_gconv();
                sg.s->gconv_inplace_ = false;
            }
        } else {
            normalize_gconv();
            gconv_inplace_ = false;
        }
        const int gdp_slice_rows = gdp_slice_rows_cfg;
        if (gdp_slice_rows > 0 && rows > gdp_slice_rows && prompt_rows(rows)) {
            if (prefill_fuse_enabled() && prompt_ != nullptr) {
                const int64_t oc = s.out_cols();
                const bool out_nv4 = b.gdp.out.nv4 != nullptr;
                const bool out_lt = m_.prefill_lt() && (b.gdp.out.mx8_lt != nullptr);
                uint8_t* xq_c = prompt_->xq_codes();
                uint8_t* xq_s = out_nv4 ? prompt_->xq_scales_w4(rows, (int) oc) : prompt_->xq_scales(rows, (int) oc);
                const auto run_gdp_range = [&](float* st_s, float* cst_s, int seg_r0, int seg_rows) {
                    static const bool conv_bf16 = [] {
                        if (const char* e = std::getenv("MISTRAL5_GDP_CONV_BF16")) return e[0] != '0';
                        int d = 0, maj = 0, min = 0;
                        return cudaGetDevice(&d) == cudaSuccess &&
                               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                               maj == 12 && min == 1;
                    }();
                    if (use_bf16_proj) {
                        const uint16_t* proj_b = reinterpret_cast<const uint16_t*>(w.proj);
                        uint16_t* conv_b = reinterpret_cast<uint16_t*>(w.conv);
                        const bool wy_ok = use_wy && s.n == 3 && s.conv == 4;
                        for (int off = 0; off < seg_rows; off += gdp_slice_rows) {
                            const int r0 = seg_r0 + off;
                            const int n = std::min(gdp_slice_rows, seg_rows - off);
                            const bool from_proj = (off >= s.conv - 1);
                            if (wy_ok) {
                                gdp_wy_prefill_bf16(proj_b + (size_t) r0 * P, P, b.gdp.conv, cst_s,
                                                    ab + (size_t) r0 * lab, lab, b.gdp.a_log, b.gdp.dt_bias,
                                                    st_s, n, s, w.go, w.conv, stream_, from_proj);
                            } else if (conv_bf16) {
                                gdp_conv_prep_bf16_out(proj_b + (size_t) r0 * P, P, b.gdp.conv, cst_s, n, s, conv_b,
                                                       ab + (size_t) r0 * lab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_, from_proj);
                                gdp_gram_bf16(conv_b, ab + (size_t) r0 * lab, lab, n, s, stream_);
                                gdp_scan_prompt_bf16(conv_b, ab + (size_t) r0 * lab, lab, st_s, st_s, n, s, w.go, stream_);
                            } else {
                                gdp_conv_prep_bf16(proj_b + (size_t) r0 * P, P, b.gdp.conv, cst_s, n, s, w.conv, nullptr,
                                                   ab + (size_t) r0 * lab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_, from_proj);
                                gdp_gram(w.conv, ab + (size_t) r0 * lab, lab, n, s, stream_);
                                gdp_scan_prompt(w.conv, ab + (size_t) r0 * lab, lab, st_s, st_s, n, s, w.go, stream_);
                            }
                            if (out_nv4)
                                gdp_gate_norm_nvfp4_bf16(w.go, proj_b + (size_t) r0 * P + cc, P, b.gdp.norm, g_.rms_eps, n, s,
                                                         xq_c + (size_t) r0 * (oc >> 1), xq_s + (size_t) r0 * (oc >> 4), stream_);
                            else if (out_lt)
                                gdp_gate_norm_mxfp8_bf16(w.go, proj_b + (size_t) r0 * P + cc, P, b.gdp.norm, g_.rms_eps, n, s,
                                                         xq_c + (size_t) r0 * oc, xq_s, stream_, true, r0);
                            else
                                gdp_gate_norm_mxfp8_bf16(w.go, proj_b + (size_t) r0 * P + cc, P, b.gdp.norm, g_.rms_eps, n, s,
                                                         xq_c + (size_t) r0 * oc, xq_s + (size_t) r0 * (oc >> 5), stream_);
                        }
                        if (seg_rows > 0)
                            gdp_conv_commit_bf16(proj_b + (size_t) seg_r0 * P, P, 0, cst_s, 1, seg_rows, s, stream_);
                    } else {
                        for (int off = 0; off < seg_rows; off += gdp_slice_rows) {
                            const int r0 = seg_r0 + off;
                            const int n = std::min(gdp_slice_rows, seg_rows - off);
                            gdp_conv_prep(w.proj + (size_t) r0 * P, P, b.gdp.conv, cst_s, n, s, w.conv, nullptr,
                                          ab + (size_t) r0 * lab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
                            gdp_conv_commit(w.proj + (size_t) r0 * P, P, 0, cst_s, 1, n, s, stream_);
                            gdp_gram(w.conv, ab + (size_t) r0 * lab, lab, n, s, stream_);
                            gdp_scan_prompt(w.conv, ab + (size_t) r0 * lab, lab, st_s, st_s, n, s, w.go, stream_);
                            if (out_nv4)
                                gdp_gate_norm_nvfp4(w.go, w.proj + (size_t) r0 * P + cc, P, b.gdp.norm, g_.rms_eps, n, s,
                                                    xq_c + (size_t) r0 * (oc >> 1), xq_s + (size_t) r0 * (oc >> 4), stream_);
                            else
                                gdp_gate_norm_mxfp8(w.go, w.proj + (size_t) r0 * P + cc, P, b.gdp.norm, g_.rms_eps, n, s,
                                                    xq_c + (size_t) r0 * oc, xq_s + (size_t) r0 * (oc >> 5), stream_);
                        }
                    }
                };
                if (segs_.empty()) {
                    run_gdp_range(st, cst, 0, rows);
                } else {
                    for (const Seg& sg : segs_) {
                        float* st_s = sg.s->gs_ + (size_t) b.state * sf;
                        float* cst_s = sg.s->gconv_ + (size_t) b.state * (s.conv - 1) * cc;
                        run_gdp_range(st_s, cst_s, sg.row0, sg.rows);
                    }
                }
                if (out_bf16) prompt_->mx8_preq_bf16(b.gdp.out, rows, reinterpret_cast<uint16_t*>(w.upd), stream_);
                else prompt_->mx8_preq(b.gdp.out, rows, w.upd, stream_);
                return;
            }
            for (int r0 = 0; r0 < rows; r0 += gdp_slice_rows) {
                const int n = std::min(gdp_slice_rows, rows - r0);
                gdp_conv_prep(w.proj + (size_t) r0 * P, P, b.gdp.conv, cst, n, s, w.conv, nullptr,
                              ab + (size_t) r0 * lab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
                gdp_conv_commit(w.proj + (size_t) r0 * P, P, 0, cst, 1, n, s, stream_);
                gdp_gram(w.conv, ab + (size_t) r0 * lab, lab, n, s, stream_);
                gdp_scan_prompt(w.conv, ab + (size_t) r0 * lab, lab, st, st, n, s,
                                w.go + (size_t) r0 * s.out_cols(), stream_);
                gdp_gate_norm(w.go + (size_t) r0 * s.out_cols(), w.proj + (size_t) r0 * P + cc, P,
                              b.gdp.norm, g_.rms_eps, n, s, w.gn + (size_t) r0 * s.out_cols(), nullptr, stream_);
            }
            mx8(w, b.gdp.out, w.gn, rows, w.upd, true);
            return;
        }
        gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, nullptr, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        gdp_conv_commit(w.proj, P, 0, cst, 1, rows, s, stream_);
        gdp_gram(w.conv, ab, lab, rows, s, stream_);
        gdp_scan_prompt(w.conv, ab, lab, st, st, rows, s, w.go, stream_);
    }
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, prompt_rows(rows) ? nullptr : w.xq, stream_);
    if (out_bf16 && prompt_rows(rows) && prompt_ != nullptr)
        prompt_->mx8_bf16(b.gdp.out, w.gn, rows, reinterpret_cast<uint16_t*>(w.upd), stream_);
    else
        mx8(w, b.gdp.out, w.gn, rows, w.upd, prompt_rows(rows));
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->caches_[(size_t) state];
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`. In a batch window (`state` the layer's cache index) each segment's rows go
// to its session's cache; the products run over every row.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, bool xq, int state, bool idx_q_preq) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, kwr = s.idx_kw.rows;
    const bool kv_only = keys_only && s.qkv_kv.w != nullptr && (!prompt_rows(rows) || s.qkv_kv.mx8_lt != nullptr);
    const int64_t ld = kv_only ? s.qkv_kv.rows : s.qkv.rows;
    const int64_t kv_off = kv_only ? 0 : qd;
    const int H = keys_only ? 0 : g_.idx_heads;
    const bool preq = prompt_rows(rows) && xq && prompt_ != nullptr;
    if (kv_only) mx8(w, s.qkv_kv, x, rows, w.proj, !xq);
    else if (preq) prompt_->mx8_preq(s.qkv, rows, w.proj, stream_);
    else mx8(w, s.qkv, x, rows, w.proj, !xq);
    if (preq) prompt_->bf16_preq(s.idx_kw.w, kwr, E, rows, w.kw, kwr, stream_);
    else bf16(s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        if (idx_q_preq && preq && m_.prefill_lt() && s.idx_q.mx8_lt != nullptr) {
            const uint8_t* lc = reinterpret_cast<const uint8_t*>(w.xln);
            const uint8_t* ls = lc + (((size_t) rows * (size_t) E + 15) & ~(size_t) 15);
            prompt_->mx8_lt_from(s.idx_q, lc, ls, rows, w.iq, stream_);
        } else {
            bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
            mx8(w, s.idx_q, w.xln, rows, w.iq);
        }
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    const auto keys_of_rows = [&](const SdsaCache& sc, int r0, int n) {
        kv_store(w.proj + (size_t) r0 * ld + kv_off, w.proj + (size_t) r0 * ld + kv_off + g_.head_dim, ld, pos + r0, n, sc, stream_);
        idx_prepare(w.iq + (size_t) r0 * g_.idx_heads * g_.idx_dim, w.kw + (size_t) r0 * kwr, kwr, s.k_norm, s.k_norm_b,
                    g_.idx_eps, pos + r0, n, H, head_scale, sc, w.qf + (size_t) r0 * g_.idx_heads * g_.idx_dim,
                    w.qw + (size_t) r0 * g_.idx_heads, stream_);
    };
    if (segs_.empty() || state == -1) keys_of_rows(c, 0, rows);
    else
        for (const Seg& sg : segs_) keys_of_rows(seg_cache(sg, state), sg.row0, sg.rows);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`. In a batch window each
// segment's rows read its session's cache (layer `state`) up to its own keys' bound.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, int64_t keys,
                   float* out, bool xq, int state, bool out_bf16, bool idx_q_preq) {
    sdsa_keys(w, s, c, x, rows, pos, false, xq, state, idx_q_preq);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const bool use_q8 = !prompt_rows(rows);
    static const int sdsa_mx8_fuse = [] {
        if (const char* e = std::getenv("MISTRAL5_SDSA_MX8_FUSE")) return std::atoi(e);
        int dev = 0, maj = 0, min = 0;
        return (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                maj == 12 && min == 1)
                   ? 1
                   : 0;
    }();
    const bool att_mx8 = (sdsa_mx8_fuse == 1 || sdsa_mx8_fuse == 3) && !use_q8 && prompt_ != nullptr && m_.prefill_lt() &&
                         s.out.mx8_lt != nullptr && !s.out.nv4 && c.fmt == KvFmt::Fp8 && segs_.empty() &&
                         g_.n_head >= 1 && g_.n_head <= kSdsaMaxHeads && g_.head_dim == 256;
    uint8_t* att_mc = att_mx8 ? prompt_->xq_codes() : nullptr;
    uint8_t* att_ms = att_mx8 ? prompt_->xq_scales(rows, (int) qd) : nullptr;
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    const auto attend = [&](const SdsaCache& sc, int row0, int nrows, int64_t kb) {
        static const bool scores_f16 = [] {
            if (const char* e = std::getenv("MISTRAL5_SDSA_SCORES_FP16")) return e[0] != '0';
            int dev = 0, maj = 0, min = 0;
            return cudaGetDevice(&dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                   maj == 12 && min == 1;
        }();
        static const bool scores_u8 = [] {
            if (const char* e = std::getenv("MISTRAL5_SDSA_SCORES_U8")) return e[0] != '0';
            int dev = 0, maj = 0, min = 0;
            return cudaGetDevice(&dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                   maj == 12 && min == 1;
        }();
        const bool use_u8 = scores_u8 && !use_q8 && g_.top_k == 2048 && kb > 32768 && (idx_stride(sc) & 3) == 0;
        const bool use_f16 = !use_u8 && scores_f16 && !use_q8 && g_.top_k == 2048 && kb > 8192 && (idx_stride(sc) & 3) == 0;
        const int64_t cap = use_u8 ? w.score_cap * 4 : (use_f16 ? w.score_cap * 2 : w.score_cap);
        const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, cap / std::max<int64_t>(kb, 1)));
        static const bool tp_shard_idx = [] {
            const char* e = std::getenv("MISTRAL5_TP_SHARD_IDX");
            return !e || e[0] != '0';
        }();
        auto run_idx_local = [&](int row_off, int n, int32_t* sel_out) {
            if (use_u8) {
                uint8_t* s8 = reinterpret_cast<uint8_t*>(w.scores);
                idx_scores_u8(w.qf + (size_t) row_off * H * g_.idx_dim, w.qw + (size_t) row_off * H, pos + row_off, n, H,
                              g_.top_k, sc, kb, s8, kb, stream_);
                idx_topk_u8(s8, kb, pos + row_off, n, g_.top_k, kb, sel_out, stream_);
            } else if (use_f16) {
                uint16_t* s16 = reinterpret_cast<uint16_t*>(w.scores);
                idx_scores_f16(w.qf + (size_t) row_off * H * g_.idx_dim, w.qw + (size_t) row_off * H, pos + row_off, n, H,
                               g_.top_k, sc, kb, s16, kb, stream_);
                idx_topk_f16(s16, kb, pos + row_off, n, g_.top_k, kb, sel_out, w.top_scr, stream_);
            } else {
                idx_scores(w.qf + (size_t) row_off * H * g_.idx_dim, w.qw + (size_t) row_off * H, pos + row_off, n, H,
                           g_.top_k, sc, kb, w.scores, kb, stream_);
                idx_topk(w.scores, kb, pos + row_off, n, g_.top_k, kb, sel_out, w.top_scr, stream_);
            }
        };
        auto run_idx = [&](int row_off, int n, int32_t* sel_out) {
            if (m_.tp_active() && tp_shard_idx && segs_.empty() && kb > g_.top_k) {
                if (!use_q8 && n >= 64) {
                    // Prefill: row-parallel SDSA indexer across both ranks + INT32 all-reduce sum of selected indices.
                    const int r_mid = (n / 2) & ~15;
                    const int my_r0 = m_.tp_rank() == 0 ? 0 : r_mid;
                    const int my_n = m_.tp_rank() == 0 ? r_mid : (n - r_mid);
                    cudaMemsetAsync(sel_out, 0, (size_t) n * (size_t) g_.top_k * sizeof(int32_t), stream_);
                    run_idx_local(row_off + my_r0, my_n, sel_out + (size_t) my_r0 * g_.top_k);
                    m_.tp_all_reduce_i32(sel_out, (size_t) n * (size_t) g_.top_k, stream_);
                    return;
                }
                if (use_q8 && kb > 8192 && g_.top_k <= 4096) {
                    // Long-context decode: key-range-parallel SDSA indexer across both ranks + top-k merge.
                    const int64_t kb_mid = ((kb / 2) + 63) & ~63LL;
                    const int64_t k_start = m_.tp_rank() == 0 ? 0 : kb_mid;
                    const int64_t k_end = m_.tp_rank() == 0 ? kb_mid : kb;
                    const int64_t ld_loc = std::max(kb_mid, kb - kb_mid);
                    const int64_t pack_floats = (int64_t) n * 4LL * g_.top_k;
                    if ((int64_t) n * ld_loc + pack_floats <= w.score_cap) {
                        float* pack_buf = w.scores + (size_t) n * (size_t) ld_loc;
                        idx_scores_range(w.qf + (size_t) row_off * H * g_.idx_dim, w.qw + (size_t) row_off * H,
                                         pos + row_off, n, H, g_.top_k, sc, k_start, k_end, w.scores, ld_loc, stream_);
                        idx_topk_range_pack(w.scores, ld_loc, pos + row_off, n, g_.top_k, k_start, k_end, m_.tp_rank(),
                                            sel_out, w.top_scr, pack_buf, stream_);
                        m_.tp_all_reduce(pack_buf, (size_t) pack_floats, stream_);
                        idx_merge_topk_pairs(pack_buf, pos + row_off, n, g_.top_k, sel_out, stream_);
                        return;
                    }
                }
            }
            run_idx_local(row_off, n, sel_out);
        };
        static const bool e6_on = [] {
            const char* e = std::getenv("MISTRAL5_E6");
            if (e && e[0] == '0') return false;
            int dev = 0, maj = 0, min = 0;
            return cudaGetDevice(&dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                   maj == 12 && min == 1;
        }();
        if (e6_on && !use_q8 && nrows > pass && row0 == 0 && w.pass > pass) {
            const int limit = std::min(nrows, w.pass);
            for (int start = 0; start < nrows; start += limit) {
                const int count = std::min(nrows - start, limit);
                for (int r = 0; r < count; r += pass) {
                    const int n = std::min(pass, count - r), i = start + r;
                    run_idx(i, n, w.sel + (size_t) r * g_.top_k);
                }
                if (att_mx8)
                    sdsa_attend_rows_mxfp8(w.proj + (size_t) start * ld, ld, pos + start, w.sel, count, g_.n_head,
                                           g_.top_k, scale, sc, att_mc, att_ms, start, stream_);
                else
                    sdsa_attend_rows(w.proj + (size_t) start * ld, ld, pos + start, w.sel, count, g_.n_head, g_.top_k,
                                     scale, sc, w.att + (size_t) start * qd, stream_);
            }
            return;
        }
        for (int r0 = row0; r0 < row0 + nrows; r0 += pass) {   // the scores' scratch holds a pass
            const int n = std::min(pass, row0 + nrows - r0);
            run_idx(r0, n, w.sel);
            if (use_q8)
                sdsa_attend_q8_1(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb,
                                 w.attn_scr, static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, stream_);
            else if (att_mx8)
                sdsa_attend_rows_mxfp8(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale,
                                       sc, att_mc, att_ms, r0, stream_);
            else   // a prompt chunk: a block per row, no chunk scratch
                sdsa_attend_rows(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc,
                                 w.att + (size_t) r0 * qd, stream_);
        }
    };
    if (segs_.empty() || state == -1) {
        attend(c, 0, rows, keys);
    } else if (batch_prompt_) {
        for (const Seg& sg : segs_) attend(seg_cache(sg, state), sg.row0, sg.rows, sg.keys);
    } else {
        // each segment's indexer picks into its rows of w.sel, then one attention over every row, each on its own
        // session's cache (the batch's row table): a row's chunks and merge are what its own window's are
        int64_t most = 1;
        for (const Seg& sg : segs_) {
            const SdsaCache& sc = seg_cache(sg, state);
            idx_scores(w.qf + (size_t) sg.row0 * H * g_.idx_dim, w.qw + (size_t) sg.row0 * H, pos + sg.row0, sg.rows, H, g_.top_k,
                       sc, sg.keys, w.scores, sg.keys, stream_);
            idx_topk(w.scores, sg.keys, pos + sg.row0, sg.rows, g_.top_k, sg.keys, w.sel + (size_t) sg.row0 * g_.top_k, w.top_scr,
                     stream_);
            most = std::max(most, sg.keys);
        }
        const SdsaCache& c0 = seg_cache(segs_[0], state);
        sdsa_attend_q8_1(w.proj, ld, pos, w.sel, rows, g_.n_head, g_.top_k, scale, c0, most, w.attn_scr, w.xq, stream_,
                         m_.batch().row_kv + (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap);
    }
    if (att_mx8) {
        if (out_bf16) prompt_->mx8_preq_bf16(s.out, rows, reinterpret_cast<uint16_t*>(out), stream_);
        else prompt_->mx8_preq(s.out, rows, out, stream_);
    } else if (out_bf16 && prompt_rows(rows) && prompt_ != nullptr)
        prompt_->mx8_bf16(s.out, w.att, rows, reinterpret_cast<uint16_t*>(out), stream_);
    else
        mx8(w, s.out, w.att, rows, out, !use_q8);
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out) {
    moe_start(w, mw, x, rows, ring);
    moe_finish(w, mw, rows, ring, out);
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    const int E = g_.n_embd, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    if (prompt_rows(rows)) {   // a prompt chunk: the products on the tensor cores, every expert on the card or staged
        prompt_->route(x, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw, w.lat, stream_);
        prompt_->latent(w.lat, rows, stream_);
        prompt_->experts(mw.layer, w.ids, rows, w.ex_rows, stream_);
    } else {
        moe_route(w, mw, x, rows, ring);
        decode_own(w, mw, rows);
    }
}

namespace {
int effective_moe_k(const Geometry& g, int layer, int rows) {
    if (layer < g.n_moe) return g.n_used;
    // Speculative verification is exact: trimming MTP drafter experts to 6 on SM121 cuts 40% of draft expert reads
    // across both solo and batched draft steps without hurting acceptance rate.
    static const int mtp_k = [] {
        if (const char* e = std::getenv("MISTRAL5_MTP_TOP_K")) return std::atoi(e);
        int dev = 0;
        cudaDeviceProp prop{};
        const bool is_sm121 = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                              prop.major == 12 && prop.minor == 1;
        return is_sm121 ? 6 : 0;
    }();
    (void) rows;
    return (mtp_k >= 1 && mtp_k <= g.n_used) ? mtp_k : g.n_used;
}
}  // namespace

// `warm`: the next block's first matrix, pulled into L2 while the merge waits on the host.
void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm) {
    const int E = g_.n_embd, LT = g_.n_latent, k = prompt_rows(rows) ? g_.n_used : effective_moe_k(g_, mw.layer, rows);
    if (!prompt_rows(rows) && ring && m_.experts()->off_card())
        m_.experts()->merge(mw.layer, rows, w.ids, w.ex_rows, stream_, warm ? warm->w : nullptr,
                            warm ? (size_t) warm->rows * (size_t) (warm->K / 128) * 132 : 0);
    else if (!prompt_rows(rows) && m_.experts()->off_card() && m_.experts()->peer())
        m_.experts()->merge_peer(mw.layer, rows, w.ids, w.ex_rows, stream_);
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    if (!prompt_rows(rows) && mw.lat_up.mx8.w) mx8(w, mw.lat_up.mx8, w.latn, rows, out);
    else bf16(mw.lat_up.w, E, LT, w.latn, rows, out, E);
}

void Session::moe_sum_only(Work& w, const MoeWeights& mw, int rows, bool ring, float* lat_partial, cudaStream_t st,
                           const Mx8* warm) {
    const int LT = g_.n_latent, k = prompt_rows(rows) ? g_.n_used : effective_moe_k(g_, mw.layer, rows);
    if (!prompt_rows(rows) && ring && m_.experts()->off_card())
        m_.experts()->merge(mw.layer, rows, w.ids, w.ex_rows, st, warm ? warm->w : nullptr,
                            warm && warm->w ? (size_t) warm->rows * (size_t) (warm->K / 128) * 132 : 0);
    else if (!prompt_rows(rows) && m_.experts()->off_card() && m_.experts()->peer())
        m_.experts()->merge_peer(mw.layer, rows, w.ids, w.ex_rows, st);
    latent_sum(w.ex_rows, w.rw, rows, k, LT, lat_partial, st);
}

void Session::moe_reduce_and_up(Work& w, const MoeWeights& mw, int rows, float* sh_and_lat, float* out, bool bf16_upd) {
    const int E = g_.n_embd, LT = g_.n_latent;
    if (bf16_upd && prompt_ != nullptr) {
        auto* u16 = reinterpret_cast<uint16_t*>(sh_and_lat);
        m_.tp_all_reduce_bf16(u16, (size_t) rows * (E + LT), stream_);
        rms_norm_bf16_rows(u16 + (size_t) rows * E, mw.lat_norm, rows, LT, g_.rms_eps, prompt_->xb_buf(), stream_);
        prompt_->bf16_preq_bf16(mw.lat_up.w, E, LT, rows, reinterpret_cast<uint16_t*>(out), E, stream_);
        return;
    }
    if (!prompt_rows(rows)) m_.tp_all_reduce_decode(sh_and_lat, (size_t) rows * (E + LT), stream_);
    else m_.tp_all_reduce(sh_and_lat, (size_t) rows * (E + LT), stream_);
    bk::rms_norm_rows(sh_and_lat + (size_t) rows * E, mw.lat_norm, rows, LT, g_.rms_eps, w.latn, stream_);
    if (!prompt_rows(rows) && mw.lat_up.mx8.w) mx8(w, mw.lat_up.mx8, w.latn, rows, out);
    else bf16(mw.lat_up.w, E, LT, w.latn, rows, out, E);
}

// A window's routed experts: the router, the latent projection and what leaves the card (the doorbell), then the card's own
// experts from the tier's table. Those off the card are rung through the doorbell (merged by moe_finish); without `ring` (the
// drafter's: a draft only has to be likely, and the window verifies it) those in RAM add nothing and a second card's still come
// (its doorbell visit costs no CPU pool).
void Session::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    const int E = g_.n_embd, LT = g_.n_latent, k = effective_moe_k(g_, mw.layer, rows);
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, w.ids, w.rw, stream_);
    if (mw.lat_down.mx8.w && w.lat_xq) {
        if (!ring) bk::native_quantize_q8_1(x, w.lat_xq, E, rows, stream_);
        bk::native_mxfp8_mmvq(mw.lat_down.mx8.w, w.lat_xq, w.lat, E, LT, rows, stream_);
    } else {
        bf16(mw.lat_down.w, LT, E, x, rows, w.lat, LT);
    }
    decode_send(w, mw, rows, ring);
}

void Session::decode_send(Work& w, const MoeWeights& mw, int rows, bool ring) {
    const int LT = g_.n_latent, k = effective_moe_k(g_, mw.layer, rows);
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    if (ring) ex.peer_send(mw.layer, rows, w.lat, w.ids, stream_);   // the second card starts before the card's own experts
    if (off) ex.ring(mw.layer, rows, w.lat, w.ids, stream_);
    else if (ex.off_card()) {   // the cards' alone: a second card's pairs through the doorbell, the RAM tier's left out
        cudaMemsetAsync(w.ex_rows, 0, (size_t) rows * k * LT * 4, stream_);
        if (ex.peer()) ex.ring_peer(mw.layer, rows, w.lat, w.ids, stream_);
    }
}

void Session::decode_own(Work& w, const MoeWeights& mw, int rows) {
    const int LT = g_.n_latent, k = effective_moe_k(g_, mw.layer, rows);
    TierExperts& ex = *m_.experts();
    const int zs_mode = ex.all_on_card() ? ex.zeroskip_mode() : 0;
    bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);   // the card's own: after the doorbell, which the CPU waits on
    bk::moe_plan(w.ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_,
                 nullptr, nullptr, nullptr, zs_mode ? ex.wt_tab(mw.layer) : nullptr, zs_mode ? w.ex_wt_ptr : nullptr);
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    const int pairs = rows * k;
    const int cap_g = std::min(pairs, g_.n_expert);
    static const bool a37_on = [] {
        const char* e = std::getenv("MISTRAL5_A37");
        return !e || e[0] != '0';
    }();
    const bool up_nm = ex.all_on_card() && ex.up_neuron_major();
    if (a37_on && zs_mode == 3 && rows <= 16 && LT == 768 && (g_.n_ff_exp == 4096 || g_.n_ff_exp == 2048) &&
        g_.clamp == 16.f && cap_g == pairs) {
        zeroskip_a37_moe(w.ex_ptr, w.ex_wt_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, pairs, w.exq, w.ex_scr,
                         w.ex_act_ids, w.ex_act_cnt, w.ex_rows, stream_, up_nm, g_.n_ff_exp);
    } else if (zs_mode == 3) {
        if (up_nm)
            zeroskip_up_nm(w.ex_ptr, w.ex_start, w.ex_ng, w.ex_tok, cap_g, pairs, w.exq, w.ex_scr, stream_, g_.n_ff_exp);
        else
            bk::native_expert_grouped_gu_only(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_tok, cap_g, pairs, w.exq, w.ex_scr, stream_);
        zeroskip_relu2_down(w.ex_wt_ptr, w.ex_start, w.ex_ng, w.ex_dst, cap_g, pairs, g_.clamp, w.ex_scr,
                            w.ex_act_ids, w.ex_act_cnt, w.ex_rows, stream_, g_.n_ff_exp);
    } else {
        bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, cap_g, pairs, w.exq,
                                  w.ex_scr, w.ex_rows, stream_);
    }
}

void Session::decode_own_fused(Work& w, const MoeWeights& mw, int rows, float* out) {
    const int LT = g_.n_latent, k = effective_moe_k(g_, mw.layer, rows);
    TierExperts& ex = *m_.experts();
    const int zs_mode = ex.all_on_card() ? ex.zeroskip_mode() : 0;
    bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);
    bk::moe_plan(w.ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_,
                 nullptr, nullptr, nullptr, zs_mode ? ex.wt_tab(mw.layer) : nullptr, zs_mode ? w.ex_wt_ptr : nullptr);
    const int pairs = rows * k;
    const int cap_g = std::min(pairs, g_.n_expert);
    static const bool a37_on = [] {
        const char* e = std::getenv("MISTRAL5_A37");
        return !e || e[0] != '0';
    }();
    const bool up_nm = ex.all_on_card() && ex.up_neuron_major();
    if (a37_on && zs_mode == 3 && rows <= 16 && LT == 768 && (g_.n_ff_exp == 4096 || g_.n_ff_exp == 2048) &&
        g_.clamp == 16.f && cap_g == pairs) {
        zeroskip_a37_moe_combine_q8(w.ex_ptr, w.ex_wt_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, rows, k, w.exq, w.ex_scr,
                                    w.ex_act_ids, w.ex_act_cnt, w.rw, mw.lat_norm, g_.rms_eps, w.exq, stream_, up_nm, g_.n_ff_exp);
    } else {
        if (zs_mode == 3) {
            if (up_nm)
                zeroskip_up_nm(w.ex_ptr, w.ex_start, w.ex_ng, w.ex_tok, cap_g, pairs, w.exq, w.ex_scr, stream_, g_.n_ff_exp);
            else {
                bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
                bk::native_expert_gateless(L, g_.clamp);
                bk::native_expert_grouped_gu_only(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_tok, cap_g, pairs, w.exq, w.ex_scr, stream_);
            }
            zeroskip_relu2_down(w.ex_wt_ptr, w.ex_start, w.ex_ng, w.ex_dst, cap_g, pairs, g_.clamp, w.ex_scr,
                                w.ex_act_ids, w.ex_act_cnt, w.ex_rows, stream_, g_.n_ff_exp);
        } else {
            bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
            bk::native_expert_gateless(L, g_.clamp);
            bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, cap_g, pairs, w.exq,
                                      w.ex_scr, w.ex_rows, stream_);
        }
        latent_combine_q8(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.exq, stream_);
    }
    mx8_xq(mw.lat_up.mx8, w.exq, rows, out);
}

void Session::decode_own_tp_sum(Work& w, const MoeWeights& mw, int rows, float* lat_partial) {
    const int LT = g_.n_latent, k = effective_moe_k(g_, mw.layer, rows);
    TierExperts& ex = *m_.experts();
    const int zs_mode = ex.all_on_card() ? ex.zeroskip_mode() : 0;
    const int pairs = rows * k;
    const int cap_g = std::min(pairs, g_.n_expert);
    static const bool a37_on = [] {
        const char* e = std::getenv("MISTRAL5_A37");
        return !e || e[0] != '0';
    }();
    const bool up_nm = ex.all_on_card() && ex.up_neuron_major();
    if (a37_on && zs_mode == 3 && rows <= 16 && LT == 768 && (g_.n_ff_exp == 4096 || g_.n_ff_exp == 2048) &&
        g_.clamp == 16.f && cap_g == pairs) {
        bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);
        bk::moe_plan(w.ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_,
                     nullptr, nullptr, nullptr, ex.wt_tab(mw.layer), w.ex_wt_ptr);
        zeroskip_a37_moe_sum(w.ex_ptr, w.ex_wt_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, rows, k, w.exq, w.ex_scr,
                             w.ex_act_ids, w.ex_act_cnt, w.rw, lat_partial, stream_, up_nm, g_.n_ff_exp);
        return;
    }
    decode_own(w, mw, rows);
    latent_sum(w.ex_rows, w.rw, rows, k, LT, lat_partial, stream_);
}

// A window's squared ReLU in place, its q8_1 codes in w.xq for the product after it.
void Session::glu(Work& w, float* h, int64_t n) {
    relu2_q8_1(h, h, w.xq, n, g_.clamp, stream_);
}

void Session::shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out, bool xq, bool out_bf16) {
    if (prompt_rows(rows)) {
        if (xq && prompt_ != nullptr) {
            if (out_bf16) prompt_->mlp_preq_bf16(mw.sh_up, mw.sh_down, rows, reinterpret_cast<uint16_t*>(out), stream_);
            else prompt_->mlp_preq(mw.sh_up, mw.sh_down, rows, out, stream_);
        } else {
            prompt_->mlp(mw.sh_up, mw.sh_down, x, rows, out, stream_);
        }
        return;
    }
    mx8(w, mw.sh_up, x, rows, w.ffh, !xq);
    glu(w, w.ffh, (int64_t) rows * mw.sh_up.rows);
    mx8(w, mw.sh_down, w.ffh, rows, out, false);
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into w.hn (and the session's tap with `window`), the head over the last `head` rows into the logits. A
// sublayer's write into the streams waits for the next reads, and goes with them in one stream_step; a window's reads
// for a product also leave their q8_1 codes in w.xq.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, int only_block, bool use_vhead) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    void* xq = prompt_rows(rows) ? nullptr : w.xq;   // a window's, a batch window's too (w.xq holds its rows)
    static const bool prompt_overlap = [] {
        const char* e = std::getenv("MISTRAL5_SHORTCUT_OVERLAP");
        return !e || e[0] != '0';
    }();
    const bool fork = !prompt_rows(rows);
    const bool prompt_fork = prompt_overlap && prompt_rows(rows) && prompt_ != nullptr && prompt_->aux_ready();
    const bool pfuse = prefill_fuse_enabled() && prompt_rows(rows) && prompt_ != nullptr;
    struct Write {
        const float *u = nullptr, *u2 = nullptr, *write = nullptr, *retain = nullptr;
    } pend;
    const bool bf16_streams = !window && prefill_bf16_streams_enabled();
    static const bool bf16_upd_cfg = [] {
        if (const char* e = std::getenv("MISTRAL5_PREFILL_BF16_UPD")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    const bool bf16_upd = bf16_streams && pfuse && prompt_fork && bf16_upd_cfg;
    static const int stream_k2_cfg = [] {
        if (const char* e = std::getenv("MISTRAL5_STREAM_K2")) return std::atoi(e);
        int d = 0, maj = 0, min = 0;
        return (cudaGetDevice(&d) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                maj == 12 && min == 1)
                   ? 2
                   : 0;
    }();
    const bool stream_k2 = bf16_upd && stream_k2_cfg > 0 && rows >= 512 && E == 3072;
    const bool stream_k2_bf16 = stream_k2_cfg >= 2;
    static const int sdsa_mx8_fuse = [] {
        if (const char* e = std::getenv("MISTRAL5_SDSA_MX8_FUSE")) return std::atoi(e);
        int d = 0, maj = 0, min = 0;
        return (cudaGetDevice(&d) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                maj == 12 && min == 1)
                   ? 1
                   : 0;
    }();
    const bool fuse_idx_q = (sdsa_mx8_fuse == 1 || sdsa_mx8_fuse == 2) && bf16_upd && m_.prefill_lt() && rows >= 256 && E == 3072;
    struct PendingPrev {
        const float* u = nullptr;
        const float* write = nullptr;
        const float* retain = nullptr;
    } pend_prev{};
    const auto step = [&](StreamRead a, StreamRead b, int n, void* h_base_out = nullptr,
                          const float* h_base_read = nullptr, const float* h_base_retain = nullptr,
                          bool skip_store = false, const SdsaWeights* ln_sdsa = nullptr) {
        const StreamRead rd[2] = {a, b};
        if (bf16_streams) {
            StreamStepExt ext{};
            ext.update_prev = pend_prev.u;
            ext.write_prev = pend_prev.write;
            ext.retain_prev = pend_prev.retain;
            ext.h_base_out = h_base_out;
            ext.h_base_read = h_base_read;
            ext.h_base_retain = h_base_retain;
            ext.h_base_bf16 = stream_k2_bf16;
            ext.skip_store = skip_store;
            if (ln_sdsa) {
                ext.ln_w = ln_sdsa->q_norm;
                ext.ln_b = ln_sdsa->q_norm_b;
                ext.ln_eps = g_.idx_eps;
                ext.ln_mx_codes = reinterpret_cast<uint8_t*>(w.xln);
                ext.ln_mx_scales = ext.ln_mx_codes + (((size_t) rows * (size_t) E + 15) & ~(size_t) 15);
            }
            const bool has_ext = ext.write_prev || ext.h_base_out || ext.skip_store || ext.ln_mx_codes != nullptr;
            stream_step_bf16(reinterpret_cast<uint16_t*>(w.streams), pend.u, pend.u2, pend.write, pend.retain, g_.max_forget,
                             rd, n, eps, rows, E, stream_, bf16_upd, has_ext ? &ext : nullptr);
        } else {
            stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g_.max_forget, rd, n, eps, rows, E, stream_);
        }
        pend = {};
        pend_prev = {};
    };
    const auto& blocks = m_.blocks();
    const size_t first = only_block < 0 ? 0 : (size_t) only_block;
    const size_t end = only_block < 0 ? blocks.size() : first + 1;
    for (size_t bi = first; bi < end; ++bi) {
        const BlockWeights& b = blocks[bi];
        if (b.b.kind == Kind::Mlp) {
            if (pfuse) {
                const bool nv4_u = b.up.nv4 != nullptr;
                const bool lt_u = m_.prefill_lt() && (b.up.nv4 != nullptr || b.up.mx8_lt != nullptr);
                step({b.ffn.read, b.ffn_norm, nullptr, nullptr, nullptr, nullptr, prompt_->xq_codes(),
                      nv4_u ? prompt_->xq_scales_w4(rows, E) : prompt_->xq_scales(rows, E), nv4_u, lt_u},
                     {}, 1);
                if (bf16_upd) prompt_->mlp_preq_bf16(b.up, b.down, rows, reinterpret_cast<uint16_t*>(w.upd), stream_);
                else prompt_->mlp_preq(b.up, b.down, rows, w.upd, stream_);
            } else {
                step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
                if (prompt_rows(rows)) {
                    prompt_->mlp(b.up, b.down, w.xf, rows, w.upd, stream_);
                } else {
                    mx8(w, b.up, w.xf, rows, w.ffh, !xq);
                    glu(w, w.ffh, (int64_t) rows * b.up.rows);
                    mx8(w, b.down, w.ffh, rows, w.upd, false);
                }
            }
            if (bf16_upd) m_.tp_all_reduce_bf16(reinterpret_cast<uint16_t*>(w.upd), (size_t) rows * E, stream_);
            else if (!prompt_rows(rows)) m_.tp_all_reduce_decode(w.upd, (size_t) rows * E, stream_);
            else m_.tp_all_reduce(w.upd, (size_t) rows * E, stream_);
            pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain};
            continue;
        }
        const bool mixer_preq = pfuse;
        const bool idx_q_fused = fuse_idx_q && b.b.kind == Kind::Sdsa && b.sdsa.idx_q.mx8_lt != nullptr;
        const bool xa_unused = b.b.kind == Kind::Gdp || idx_q_fused;
        bool side_finish = false;
        bool tp_side_done = false;
        if (b.moe.layer >= 0) {
            void* lat_xq = (!prompt_rows(rows) && b.moe.lat_down.mx8.w) ? w.lat_xq : nullptr;
            if (pfuse) {
                // GDP and idx_q-fused SDSA never read FP32 w.xa.
                float* xa_fp32 = xa_unused ? nullptr : w.xa;
                const Mx8& in_m = b.b.kind == Kind::Gdp ? b.gdp.in : b.sdsa.qkv;
                const bool nv4_in = in_m.nv4 != nullptr;
                const bool lt_in = m_.prefill_lt() && (in_m.nv4 != nullptr || in_m.mx8_lt != nullptr);
                static const bool router_bf16_single = [] {
                    if (const char* e = std::getenv("MISTRAL5_ROUTER_BF16_SINGLE")) return e[0] != '0';
                    int d = 0, maj = 0, min = 0;
                    return cudaGetDevice(&d) == cudaSuccess &&
                           cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                           cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                           maj == 12 && min == 1;
                }();
                uint16_t* r_bf16 = prompt_fork ? prompt_->aux_xb_buf() : nullptr;
                uint16_t* r_bf16_lo = (prompt_fork && !router_bf16_single) ? reinterpret_cast<uint16_t*>(w.xr) : nullptr;
                float* r_fp32 = prompt_fork ? nullptr : w.xr;
                step({b.moe.read, b.moe.norm, r_fp32, nullptr, r_bf16, r_bf16_lo},
                     {b.attn.read, b.attn_norm, xa_fp32, nullptr, prompt_->xb_buf(), nullptr, prompt_->xq_codes(),
                      nv4_in ? prompt_->xq_scales_w4(rows, E) : prompt_->xq_scales(rows, E), nv4_in, lt_in},
                     2, stream_k2 ? static_cast<void*>(w.xf) : nullptr, stream_k2 ? b.ffn.read : nullptr,
                     stream_k2 ? b.attn.retain : nullptr, false, idx_q_fused ? &b.sdsa : nullptr);
            } else {
                step({b.moe.read, b.moe.norm, w.xr, lat_xq}, {b.attn.read, b.attn_norm, w.xa, xq}, 2);
            }
            static const bool moe_decode_fuse = [] {
                if (const char* e = std::getenv("MISTRAL5_MOE_DECODE_FUSE")) return e[0] != '0';
                int d = 0, maj = 0, min = 0;
                return cudaGetDevice(&d) == cudaSuccess &&
                       cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                       cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                       maj == 12 && min == 1;
            }();
            side_finish = !m_.tp_active() && fork && moe_decode_fuse && m_.experts()->all_on_card() &&
                          b.moe.lat_up.mx8.w != nullptr && g_.n_latent == 768;
            tp_side_done = m_.tp_side_reduce_on() && fork && m_.experts()->all_on_card();
            if (fork) {
                const bool route_first = !m_.experts()->all_on_card();
                if (route_first) moe_route(w, b.moe, w.xr, rows, true);
                cudaEventRecord(fork_ev_, stream_);
                cudaStreamWaitEvent(side_, fork_ev_, 0);
                std::swap(stream_, side_);
                {
                    const bk::PdlScope pdl(true, true);
                    if (route_first) {
                        decode_own(w, b.moe, rows);
                        if (m_.tp_active()) moe_sum_only(w, b.moe, rows, true, w.upd + (size_t) rows * E, stream_);
                    } else if (side_finish) {
                        moe_route(w, b.moe, w.xr, rows, true);
                        decode_own_fused(w, b.moe, rows, w.routed);
                    } else if (tp_side_done) {
                        // Overlap routed-expert collective + lat_norm + lat_up directly on side_ using disjoint w.latn/w.exq.
                        moe_route(w, b.moe, w.xr, rows, true);
                        decode_own_tp_sum(w, b.moe, rows, w.latn);
                        m_.tp_side_all_reduce_decode(w.latn, (size_t) rows * g_.n_latent, stream_);
                        bk::rms_norm_rows(w.latn, b.moe.lat_norm, rows, g_.n_latent, eps, w.lat, stream_);
                        if (b.moe.lat_up.mx8.w) {
                            bk::native_quantize_q8_1(w.lat, w.exq, g_.n_latent, rows, stream_);
                            mx8_xq(b.moe.lat_up.mx8, w.exq, rows, w.routed);
                        } else {
                            bf16(b.moe.lat_up.w, E, g_.n_latent, w.lat, rows, w.routed, E);
                        }
                    } else if (m_.tp_active()) {
                        moe_route(w, b.moe, w.xr, rows, true);
                        decode_own_tp_sum(w, b.moe, rows, w.upd + (size_t) rows * E);
                    } else {
                        moe_start(w, b.moe, w.xr, rows, true);
                    }
                }
                std::swap(stream_, side_);
                cudaEventRecord(join_ev_, side_);
            } else if (prompt_fork) {
                cudaStream_t aux = prompt_->aux_stream();
                cudaEventRecord(prompt_->fork_ev(), stream_);
                cudaStreamWaitEvent(aux, prompt_->fork_ev(), 0);
                bk::RouterArgs ra;
                ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = g_.n_used, ra.weight_scale = g_.routed_scale,
                ra.gate = bk::RouterGate::Sigmoid;
                if (pfuse) {
                    static const bool router_bf16_single = [] {
                        if (const char* e = std::getenv("MISTRAL5_ROUTER_BF16_SINGLE")) return e[0] != '0';
                        int d = 0, maj = 0, min = 0;
                        return cudaGetDevice(&d) == cudaSuccess &&
                               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                               maj == 12 && min == 1;
                    }();
                    prompt_->aux_route_preq_lo(router_bf16_single ? nullptr : reinterpret_cast<const uint16_t*>(w.xr), rows,
                                               b.moe.router.w, b.moe.bias, ra, b.moe.lat_down.w, w.rlog, w.ids, w.rw, w.lat);
                    prompt_->latent(w.lat, rows, aux);
                    static const bool ex_rows_bf16 = [] {
                        if (const char* e = std::getenv("MISTRAL5_EX_ROWS_BF16")) return e[0] != '0';
                        int d = 0, maj = 0, min = 0;
                        return cudaGetDevice(&d) == cudaSuccess &&
                               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                               maj == 12 && min == 1;
                    }();
                    // At rows > 512, FP32 w.ex_rows (>15 MiB) evicts GB10's 24 MiB L2; BF16 halves R+W traffic with no range risk.
                    const bool use_ex_bf16 = ex_rows_bf16 && rows > 512;
                    if (m_.tp_active()) {
                        uint16_t* lat_dst16 = (stream_k2 && xa_unused)
                                                  ? (reinterpret_cast<uint16_t*>(w.xa) + (size_t) rows * E)
                                                  : (reinterpret_cast<uint16_t*>(w.upd) + (size_t) rows * E);
                        if (use_ex_bf16) {
                            uint16_t* ex_b = reinterpret_cast<uint16_t*>(w.ex_rows);
                            prompt_->experts_bf16(b.moe.layer, w.ids, rows, ex_b, aux);
                            if (bf16_upd)
                                latent_sum_bf16_from_bf16(ex_b, w.rw, rows, g_.n_used, g_.n_latent, lat_dst16, aux);
                            else
                                latent_sum_from_bf16(ex_b, w.rw, rows, g_.n_used, g_.n_latent, w.upd + (size_t) rows * E, aux);
                        } else {
                            prompt_->experts(b.moe.layer, w.ids, rows, w.ex_rows, aux);
                            if (bf16_upd)
                                latent_sum_bf16(w.ex_rows, w.rw, rows, g_.n_used, g_.n_latent, lat_dst16, aux);
                            else
                                latent_sum(w.ex_rows, w.rw, rows, g_.n_used, g_.n_latent, w.upd + (size_t) rows * E, aux);
                        }
                    } else {
                        if (use_ex_bf16) {
                            uint16_t* ex_b = reinterpret_cast<uint16_t*>(w.ex_rows);
                            prompt_->experts_bf16(b.moe.layer, w.ids, rows, ex_b, aux);
                            latent_combine_bf16_from_bf16(ex_b, w.rw, rows, g_.n_used, g_.n_latent, b.moe.lat_norm, eps,
                                                          prompt_->aux_xb_buf(), aux);
                        } else {
                            prompt_->experts(b.moe.layer, w.ids, rows, w.ex_rows, aux);
                            latent_combine_bf16(w.ex_rows, w.rw, rows, g_.n_used, g_.n_latent, b.moe.lat_norm, eps,
                                                prompt_->aux_xb_buf(), aux);
                        }
                        if (bf16_upd) prompt_->aux_bf16_preq_bf16(b.moe.lat_up.w, E, g_.n_latent, rows,
                                                                  reinterpret_cast<uint16_t*>(w.routed), E);
                        else prompt_->aux_bf16_preq(b.moe.lat_up.w, E, g_.n_latent, rows, w.routed, E);
                    }
                } else {
                    prompt_->aux_route(w.xr, rows, b.moe.router.w, b.moe.bias, ra, b.moe.lat_down.w, w.rlog, w.ids, w.rw,
                                       w.lat);
                    prompt_->latent(w.lat, rows, aux);
                    prompt_->experts(b.moe.layer, w.ids, rows, w.ex_rows, aux);
                    if (m_.tp_active()) {
                        latent_sum(w.ex_rows, w.rw, rows, g_.n_used, g_.n_latent, w.upd + (size_t) rows * E, aux);
                    } else {
                        latent_combine(w.ex_rows, w.rw, rows, g_.n_used, g_.n_latent, b.moe.lat_norm, eps, w.latn, aux);
                        prompt_->aux_bf16(b.moe.lat_up.w, E, g_.n_latent, w.latn, rows, w.routed, E);
                    }
                }
                cudaEventRecord(prompt_->join_ev(), aux);
            } else {
                moe_start(w, b.moe, w.xr, rows, true);
            }
        } else {
            if (pfuse) {
                float* xa_fp32 = xa_unused ? nullptr : w.xa;
                const Mx8& in_m = b.b.kind == Kind::Gdp ? b.gdp.in : b.sdsa.qkv;
                const bool nv4_in = in_m.nv4 != nullptr;
                const bool lt_in = m_.prefill_lt() && (in_m.nv4 != nullptr || in_m.mx8_lt != nullptr);
                step({b.attn.read, b.attn_norm, xa_fp32, nullptr, prompt_->xb_buf(), nullptr, prompt_->xq_codes(),
                      nv4_in ? prompt_->xq_scales_w4(rows, E) : prompt_->xq_scales(rows, E), nv4_in, lt_in},
                     {}, 1, nullptr, nullptr, nullptr, false, idx_q_fused ? &b.sdsa : nullptr);
            } else {
                step({b.attn.read, b.attn_norm, w.xa, xq}, {}, 1);
            }
        }
        if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window, mixer_preq || xq != nullptr, bf16_upd);
        else sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd, mixer_preq || xq != nullptr, b.state, bf16_upd, idx_q_fused);
        if (bf16_upd) m_.tp_all_reduce_bf16(reinterpret_cast<uint16_t*>(w.upd), (size_t) rows * E, stream_);
        else if (!prompt_rows(rows)) m_.tp_all_reduce_decode(w.upd, (size_t) rows * E, stream_);
        else m_.tp_all_reduce(w.upd, (size_t) rows * E, stream_);
        pend = {w.upd, nullptr, b.attn.write, b.attn.retain};
        if (b.moe.layer < 0) continue;
        if (pfuse) {
            const bool nv4_sh = b.moe.sh_up.nv4 != nullptr;
            const bool lt_sh = m_.prefill_lt() && (b.moe.sh_up.nv4 != nullptr || b.moe.sh_up.mx8_lt != nullptr);
            const StreamRead sh_rd{b.ffn.read, b.ffn_norm, nullptr, nullptr, nullptr, nullptr, prompt_->xq_codes(),
                                   nv4_sh ? prompt_->xq_scales_w4(rows, E) : prompt_->xq_scales(rows, E), nv4_sh, lt_sh};
            if (stream_k2) {
                stream_step_deferred_bf16(w.xf, stream_k2_bf16, reinterpret_cast<const uint16_t*>(w.upd), b.attn.write,
                                          sh_rd, eps, rows, E, stream_);
                shared_expert(w, b.moe, w.xf, rows, w.xa, true, bf16_upd);
            } else {
                step(sh_rd, {}, 1);
                shared_expert(w, b.moe, w.xf, rows, w.upd, true, bf16_upd);
            }
        } else {
            step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
            shared_expert(w, b.moe, w.xf, rows, w.upd, xq != nullptr);
        }
        if (tp_side_done) {
            // Reduce shared_expert output concurrently while side_ finishes lat_up, then wait on join_ev_.
            m_.tp_all_reduce_decode(w.upd, (size_t) rows * E, stream_);
            cudaStreamWaitEvent(stream_, join_ev_, 0);
        } else {
            if (fork) cudaStreamWaitEvent(stream_, join_ev_, 0);
            if (prompt_fork) {
                cudaStreamWaitEvent(stream_, prompt_->join_ev(), 0);
                if (m_.tp_active()) {
                    if (stream_k2 && !xa_unused) {
                        cudaMemcpyAsync(reinterpret_cast<uint16_t*>(w.xa) + (size_t) rows * E,
                                        reinterpret_cast<const uint16_t*>(w.upd) + (size_t) rows * E,
                                        (size_t) rows * g_.n_latent * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream_);
                    }
                    moe_reduce_and_up(w, b.moe, rows, stream_k2 ? w.xa : w.upd, w.routed, bf16_upd);
                }
            } else if (!side_finish) {
                const BlockWeights* nb = bi + 1 < blocks.size() ? &blocks[bi + 1] : nullptr;
                const Mx8* warm = !nb ? nullptr : nb->b.kind == Kind::Gdp ? &nb->gdp.in : nb->b.kind == Kind::Mlp ? &nb->up : &nb->sdsa.qkv;
                if (m_.tp_active()) {
                    if (!fork) moe_sum_only(w, b.moe, rows, true, w.upd + (size_t) rows * E, stream_, warm);
                    moe_reduce_and_up(w, b.moe, rows, w.upd, w.routed);
                } else {
                    moe_finish(w, b.moe, rows, true, w.routed, warm);
                }
            }
        }
        if (stream_k2) {
            pend_prev = {w.upd, b.attn.write, b.attn.retain};
            pend = {w.xa, w.routed, b.ffn.write, b.ffn.retain};
        } else {
            pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain};
        }
    }
    if (only_block >= 0) {
        step({}, {}, 0);   // commit the pending residual before another chunk reuses the scratch
        return;
    }
    step({m_.readout(), m_.output_norm(), w.hn, nullptr}, {}, 1, nullptr, nullptr, nullptr, stream_k2);
    if (!segs_.empty()) {   // a batch window: each segment's taps to its session, every row's logits to the shared rows
        for (const Seg& sg : segs_) {
            const int take = std::min(sg.rows, kRows);
            cudaMemcpyAsync(sg.s->tap_, w.hn + (size_t) (sg.row0 + sg.rows - take) * E, (size_t) take * E * 4,
                            cudaMemcpyDeviceToDevice, stream_);
        }
        if (head > 0) run_head(w, w.hn, rows, m_.batch().logits, use_vhead);
        return;
    }
    if (window) cudaMemcpyAsync(tap_, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    if (head > 0) run_head(w, w.hn + (size_t) (rows - head) * E, head, logits_, use_vhead);
}

void Session::run_head(Work& w, const float* hx, int rows, float* out_logits, bool use_vhead) {
    const int E = g_.n_embd, V = g_.n_vocab;
    const int n_local = (int) m_.head().rows;
    if (!m_.head_sharded()) {
        if (use_vhead && m_.head_vproxy() && m_.vhead_ws() && bk::mx_vhead_supported(E, n_local, rows)) {
            bk::native_quantize_q8_1(hx, w.xq, E, rows, stream_);
            bk::mx_vhead(m_.head_vproxy(), m_.head().w, w.xq, out_logits, E, n_local, rows, m_.vhead_ws(), stream_);
        } else {
            mx8(w, m_.head(), hx, rows, out_logits);
        }
        return;
    }
    if (use_vhead && m_.head_vproxy() && m_.vhead_ws() && bk::mx_vhead_supported(E, n_local, rows)) {
        bk::native_quantize_q8_1(hx, w.xq, E, rows, stream_);
        bk::mx_vhead(m_.head_vproxy(), m_.head().w, w.xq, m_.head_local(), E, n_local, rows, m_.vhead_ws(), stream_);
        bk::mx_vhead_pack_topk64(m_.head_local(), n_local, rows, m_.tp_rank() * n_local, m_.tp_rank(), m_.vhead_pack(),
                                 stream_);
        m_.tp_all_reduce(m_.vhead_pack(), (size_t) rows * bk::kMxVheadPackFloatsPerCol, stream_);
        if (out_logits) bk::mx_vhead_scatter_merged(m_.vhead_pack(), rows, V, out_logits, stream_);
        return;
    }
    mx8(w, m_.head(), hx, rows, m_.head_local());
    float* dst = out_logits ? out_logits : logits_;
    bk::mx_head_pack_shard(m_.head_local(), n_local, rows, m_.tp_rank(), dst, stream_);
    m_.tp_all_reduce(dst, (size_t) rows * (size_t) V, stream_);
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        st);
    }
    sampling_ = sp;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5
