// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/cuda_fatal.hpp"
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
#include "basalt/kernels/sampler_compact.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// A call's tokens and positions (pos0..) to the card.
static bool sm121_gdp_mega_on() {
    static const bool on = [] {
        if (const char* e = std::getenv("MISTRAL5_BATCH_GDP_MEGA")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    return on;
}

void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 3 * w.R;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    adapted_ = adapter_ >= 0;
    if (adapted_) std::fill_n(io + 2 * w.R, rows, adapter_);
    cudaMemcpyAsync(w.io, io, (size_t) (adapted_ ? 3 : 2) * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        (void) core::note_sticky_cuda_error(e, "mistral5 Session::check");
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A window of `rows` rows at pos0 (rows <= w_.R): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err, int vhead,
                      const float* host_embeds) {
    batch_logits_ = nullptr;
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err) || !ex->launch_peers(rows, err)) return false;
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    const uint64_t key = single_window_graph_key(keys, ex->all_on_card(), head, rows, vhead, adapted_);
    TpGraphMode gmode = TpGraphMode::Direct;
    if (!embeds && m_.tp_graph_ok()) {
        if (graphs_.find(key) != graphs_.end()) {
            gmode = TpGraphMode::Replay;
        } else if (direct_.insert(key).second || nocapture_.count(key) != 0) {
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
            int32_t tbuf[kSoloRows] = {};
            if (tokens) std::copy(tokens, tokens + rows, tbuf);
            if (!m_.tp_send(h, tbuf, (size_t) rows * sizeof(int32_t), false, &err)) return false;
        }
    }
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true, -1, vhead);
        } else if (gmode == TpGraphMode::Replay) {
            ok = graphs_.find(key)->second.launch(stream_, err);
        } else if (gmode == TpGraphMode::Direct) {   // a shape's first window runs direct, as does one whose graph found no device memory
            embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true, -1, vhead);
        } else {
            // Keep only the active keys bucket's captured graphs so dead past buckets never pin VRAM.
            bool stale_bucket = false;
            for (const auto& kv : graphs_)
                if (single_window_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
            if (stale_bucket && cudaStreamSynchronize(stream_) == cudaSuccess) evict_graphs(keys);
            core::CapturedGraph gr;
            ok = gr.begin(stream_, err);
            if (ok) {
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true, -1, vhead);
                using Priority = core::CapturedGraph::Priority;
                ok = gr.end(stream_, err, Priority::Captured) && gr.launch(stream_, err);
            }
            if (ok) {
                graphs_.emplace(key, std::move(gr));
            } else if (!m_.tp_active() && gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran: run the window direct
                (void) cudaGetLastError();
                err.clear();
                (void) cudaStreamSynchronize(stream_);
                evict_graphs();
                nocapture_.insert(key);
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true, -1, vhead);
                ok = true;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    // A failed launch can leave a group's event pointing at the preceding window.
    // Do not release promotions or publish a choice log against that stale event.
    if (!ok || !check(err) || ex->failed(err)) {
        ex->abort_window(err, stream_);
        (void) cudaStreamSynchronize(side_);
        (void) cudaStreamSynchronize(stream_);
        return false;
    }
    ex->issue_copies();
    ex->end_window(rows, stream_);
    head_exact_ = head == 0 || !vhead;
    win_pos_ = pos0;
    win_rows_ = rows;
    win_inplace_ = rows == 1;
    win_conv_inplace_ = rows == 1 && sm121_gdp_mega_on() && g_.gdp.n == 3 && g_.gdp.conv == 4 && !adapted_;
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return check(err) && !ex->failed(err);
}

bool Session::touched(const Work& w, At at) const {
    if (layer_ < 0) return false;
    const int place = place_of(layer_, at);
    return w.prompt ? adapter_ >= 0 && m_.adapters()->host(place, adapter_) != nullptr : adapted_ && m_.adapters()->touches(place);
}

void Session::adapt(const Work& w, std::initializer_list<std::pair<At, float*>> to, int64_t ld, const float* x, int rows, float* z,
                    adapter::Num x_num) {
    if (layer_ < 0) return;
    std::vector<adapter::Step> steps;
    for (const auto& [at, y] : to) steps.push_back({place_of(layer_, at), y, ld});
    const bool streams = to.begin()->first == At::Stream;   // each row's, one after another
    if (streams) rows *= kStreams;
    if (w.prompt) adapter::chunk(*m_.adapters(), m_.device(), adapter_, steps, x, x_num, adapter::Num::F32, rows, z, stream_);
    else if (adapted_)
        adapter::window(*m_.adapters(), m_.device(), steps, x, x_num, adapter::Num::F32, rows, w.io + 2 * w.R, z, stream_, streams ? kStreams : 1);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y) {
    if (w.prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (x) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    if (m.q4k) {
        bk::native_q4_k_mmvq(m.q4k, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
        return;
    }
    if (m.q4) {
        bk::native_q4_0_mmvq(m.q4, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
        return;
    }
    if (rows == 32 && bk::native_mxfp8_full32(m.w, w.xq, y, (int) m.K, (int) m.rows, m.paired, w.scores,
                                              (size_t) w.score_cap * sizeof(float), stream_))
        return;
    if (m.paired) {
        if (rows > 32) throw std::runtime_error("mistral5 decode: paired MXFP8 weight exceeds 32 rows");
        bk::native_mxfp8_paired_mmvq(m.w, w.xq, y, (int) m.K, rows, stream_);
        return;
    }
    if (rows > kRows && w.xp) {   // a batch window of more than one tile of columns: one pass over the activations, then the product reads them packed
        bk::native_mxfp8_pack_act(w.xq, w.xp, (int) m.K, rows, stream_);
        bk::native_mxfp8_mmvq_packed(m.w, w.xp, y, (int) m.K, (int) m.rows, rows, stream_);
        return;
    }
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::bf16(const Work& work, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (work.prompt_rows(rows)) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go. A batch window's products run over every row, the recurrence over each
// segment's rows on its session's state and records.
bool Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq, bool allow_bf16_upd,
                  bool pre_swizzled) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    const bool batch = !segs_.empty();
    const int stride = rows > kRows ? kSoloRows : kRows;
    float* ab = window && !batch ? rec_ab_ + (size_t) b.state * stride * abw : w.ab;
    const bool bf16_proj = !window && w.prompt_rows(rows) && prompt_ && prompt_->bf16_proj_ready(b.gdp, rows) &&
                           s.conv == 4 && s.n == 3 && !touched(w, At::Q) && !touched(w, At::K) &&
                           !touched(w, At::V) && !touched(w, At::Gate);
    static const bool use_wy = [] {
        if (const char* e = std::getenv("MISTRAL5_GDP_WY")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    static const int gdp_slice_cfg = [] {
        if (const char* e = std::getenv("MISTRAL5_GDP_SLICE")) {
            const int v = std::atoi(e);
            return v <= 0 ? 128 : v;
        }
        return 128;
    }();
    const bool wy_fused_slice = bf16_proj && use_wy && scan_fork_ < 0 && prompt_->gdp_tc_scratch() != nullptr &&
                                gdp_wy_scratch_bytes(gdp_slice_cfg, s.heads) <= prompt_->gdp_tc_bytes() &&
                                !touched(w, At::Out) && prompt_->lt_scales() != nullptr && b.gdp.out.mx8_lt != nullptr &&
                                b.gdp.out.K % 128 == 0 && b.gdp.out.rows % 128 == 0;
    const int64_t lab = (window || wy_fused_slice) ? abw : abw + (int64_t) s.heads * s.rec_n();
    if (bf16_proj) {
        prompt_->gdp_input_bf16(b.gdp, reinterpret_cast<const uint16_t*>(w.xa), rows,
                                reinterpret_cast<uint16_t*>(w.proj), ab, lab, stream_, pre_swizzled);
    } else if (w.prompt_rows(rows)) {
        prompt_->gdp_input(b.gdp, reinterpret_cast<const uint16_t*>(w.xa), rows, w.proj, ab, lab, stream_);
    } else {
        mx8(w, b.gdp.in, xq ? nullptr : w.xa, rows, w.proj);
        bf16(w, b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    }
    if (!bf16_proj)
        adapt(w, {{At::Q, w.proj}, {At::K, w.proj + s.q_cols()}, {At::V, w.proj + s.q_cols() + s.k_cols()}, {At::Gate, w.proj + cc}}, P, w.xa, rows,
              w.ad_z, w.prompt_rows(rows) ? adapter::Num::BF16 : adapter::Num::F32);
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    if (window) {
        if (batch) {   // every segment in one launch each, on its own session's history, records and states
            const GdpOff off{(int64_t) b.state * (s.conv - 1) * cc, (int64_t) b.state * kRows * cc, (int64_t) b.state * kRows * abw,
                             (int64_t) b.state * (int64_t) sf};
            const int nseg = (int) segs_.size();
            if (sm121_gdp_mega_on() && s.n == 3 && s.conv == 4 && !touched(w, At::Out)) {
                // Force non-PDL barrier so gdp.in finishes before gdp_decode_mega_segs reads w.proj and overwrites w.xq.
                if (bk::pdl_state().on) bk::pdl_state().plain = 1;
                gdp_decode_mega_segs(w.proj, P, b.gdp.conv, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, b.gdp.norm,
                                     g_.rms_eps, s, nullptr, w.xq, m_.batch().gseg, nseg, off, stream_);
                mx8(w, b.gdp.out, nullptr, rows, w.upd);
                adapt(w, {{At::OutAfter, w.upd}}, E, w.upd, rows, w.ad_z);
                return false;
            }
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, m_.batch().gseg, nseg, off,
                               stream_, m_.batch().seg_of);
            gdp_scan_segs(abw, s, w.go, m_.batch().gseg, nseg, off, stream_);
        } else {
            float* in = rec_in_ + (size_t) b.state * stride * cc;
            float* conv = rec_conv_ + (size_t) b.state * stride * cc;
            if (sm121_gdp_mega_on() && s.n == 3 && s.conv == 4 && !touched(w, At::Out)) {
                const bool inplace = (rows == 1);
                if (bk::pdl_state().on) bk::pdl_state().plain = 1;
                gdp_decode_mega(w.proj, P, b.gdp.conv, cst, ab, inplace ? nullptr : ab, abw, b.gdp.a_log, b.gdp.dt_bias,
                                st, inplace ? st : (gs_win_ + (size_t) b.state * sf), inplace ? nullptr : conv,
                                inplace ? nullptr : in, b.gdp.norm, g_.rms_eps, rows, s, nullptr, w.xq, inplace,
                                stream_);
                mx8(w, b.gdp.out, nullptr, rows, w.upd);
                adapt(w, {{At::OutAfter, w.upd}}, E, w.upd, rows, w.ad_z);
                return false;
            }
            // the records keep the inputs and the prepared rows
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            gdp_scan(conv, ab, abw, st, rows == 1 ? st : gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);   // one row: in place
        }
    } else if (bf16_proj) {
        auto* p16 = reinterpret_cast<uint16_t*>(w.proj);
        void* tc_scr = prompt_->gdp_tc_scratch();
        const size_t tc_bytes = prompt_->gdp_tc_bytes();
        const int64_t oc = s.out_cols();
        if (wy_fused_slice) {
            // 128-row L2-resident WY + immediate gate_norm -> direct 128x4 swizzled scales (6.3 MiB live << 24 MiB L2).
            auto* xq_c = static_cast<uint8_t*>(prompt_->input_planes());
            uint8_t* lt_sc = prompt_->lt_scales();
            const auto run_l2_range = [&](float* st_s, float* cst_s, int seg_r0, int seg_rows) {
                for (int off = 0; off < seg_rows; off += gdp_slice_cfg) {
                    const int r0 = seg_r0 + off;
                    const int n = std::min(gdp_slice_cfg, seg_rows - off);
                    gdp_wy_prefill_bf16(p16 + (size_t) r0 * P, P, b.gdp.conv, cst_s, ab + (size_t) r0 * lab, lab,
                                        b.gdp.a_log, b.gdp.dt_bias, st_s, n, s, w.go, tc_scr, stream_,
                                        off >= s.conv - 1);
                    gdp_gate_norm_mxfp8_bf16(w.go, p16 + (size_t) r0 * P + cc, P, b.gdp.norm, g_.rms_eps, n, s,
                                             xq_c + (size_t) r0 * oc, lt_sc, stream_, true, r0);
                }
                gdp_conv_commit_bf16(p16 + (size_t) seg_r0 * P, P, cst_s, seg_rows, s, stream_);
            };
            if (segs_.empty()) {
                run_l2_range(st, cst, 0, rows);
            } else {
                for (const Seg& sg : segs_)
                    run_l2_range(sg.s->gs_ + (size_t) b.state * sf, sg.s->gconv_ + (size_t) b.state * (s.conv - 1) * cc,
                                 sg.row0, sg.rows);
            }
            if (allow_bf16_upd && !touched(w, At::OutAfter) &&
                prompt_->mx8_lt_bf16(b.gdp.out, xq_c, lt_sc, rows, reinterpret_cast<uint16_t*>(w.upd), stream_)) {
                return true;
            }
            prompt_->mx8_lt_bf16(b.gdp.out, xq_c, lt_sc, rows, reinterpret_cast<uint16_t*>(w.go), stream_);
            bf16_to_f32(reinterpret_cast<const uint16_t*>(w.go), w.upd, (int64_t) rows * E, stream_);
            adapt(w, {{At::OutAfter, w.upd}}, E, w.upd, rows, w.ad_z);
            return false;
        }
        const auto run_bf16_range = [&](float* st_s, float* cst_s, int seg_r0, int seg_rows) {
            gdp_conv_prompt_bf16(p16 + (size_t) seg_r0 * P, P, b.gdp.conv, cst_s, seg_rows, s, w.conv,
                                 ab + (size_t) seg_r0 * lab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
            if (scan_fork_ >= 0 && segs_.empty()) experts_beside(w, seg_rows);
            const bool tc_used = gdp_scan_tc_prompt_bf16(p16 + (size_t) seg_r0 * P, P, ab + (size_t) seg_r0 * lab, lab,
                                                         st_s, st_s, seg_rows, s, w.go + (size_t) seg_r0 * oc, stream_,
                                                         tc_scr, tc_bytes);
            prompt_->note_gdp_tc(tc_used);
            if (!tc_used) throw std::runtime_error("mistral5 gdp: bf16 tensor-core scan rejected");
        };
        if (segs_.empty()) {
            run_bf16_range(st, cst, 0, rows);
        } else {
            for (const Seg& sg : segs_)
                run_bf16_range(sg.s->gs_ + (size_t) b.state * sf, sg.s->gconv_ + (size_t) b.state * (s.conv - 1) * cc,
                               sg.row0, sg.rows);
        }
    } else {
        const auto run_f32_range = [&](float* st_s, float* cst_s, int seg_r0, int seg_rows) {
            const int64_t oc = s.out_cols();
            float* pr = w.proj + (size_t) seg_r0 * P;
            float* abr = ab + (size_t) seg_r0 * lab;
            float* gor = w.go + (size_t) seg_r0 * oc;
            if (seg_rows < s.conv - 1) {
                // Short batched segment (< 3 rows): use decode conv_prep + scan on this segment's state.
                gdp_conv_prep(pr, P, b.gdp.conv, cst_s, seg_rows, s, w.conv, nullptr, abr, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
                gdp_conv_commit(pr, P, 0, cst_s, 1, seg_rows, s, stream_);
                gdp_scan(w.conv, abr, lab, st_s, st_s, seg_rows, s, gor, stream_);
                return;
            }
            gdp_conv_prompt(pr, P, b.gdp.conv, cst_s, seg_rows, s, w.conv, abr, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
            if (scan_fork_ >= 0 && segs_.empty()) experts_beside(w, seg_rows);
            void* tc_scr = prompt_ ? prompt_->gdp_tc_scratch() : nullptr;
            const size_t tc_bytes = tc_scr ? prompt_->gdp_tc_bytes() : 0;
            const bool tc_used = tc_scr && gdp_scan_tc_prompt(pr, P, abr, lab, st_s, st_s, seg_rows, s, gor, stream_, tc_scr, tc_bytes);
            if (prompt_) prompt_->note_gdp_tc(tc_used);
            if (!tc_used) {
                gdp_gram(pr, P, abr, lab, seg_rows, s, stream_);
                gdp_scan_prompt(pr, P, abr, lab, st_s, st_s, seg_rows, s, gor, stream_);
            }
        };
        if (segs_.empty()) {
            run_f32_range(st, cst, 0, rows);
        } else {
            for (const Seg& sg : segs_)
                run_f32_range(sg.s->gs_ + (size_t) b.state * sf, sg.s->gconv_ + (size_t) b.state * (s.conv - 1) * cc,
                              sg.row0, sg.rows);
        }
    }
    const bool chunk = w.prompt_rows(rows);
    if (bf16_proj) {
        gdp_gate_norm_bf16_gate(w.go, reinterpret_cast<const uint16_t*>(w.proj) + cc, P, b.gdp.norm, g_.rms_eps, rows, s,
                                touched(w, At::Out) ? w.go : nullptr, prompt_->input_planes(), GdpCodes::MXFP8, stream_);
    } else {
        gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, touched(w, At::Out) ? w.go : nullptr,
                      chunk ? prompt_->input_planes() : w.xq, chunk ? GdpCodes::MXFP8 : GdpCodes::Q8_1, stream_);
    }
    if (join_pending_) {
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        join_pending_ = false;
    }
    if (allow_bf16_upd && bf16_proj && !touched(w, At::Out) && !touched(w, At::OutAfter) &&
        prompt_->mx8_planes_bf16(b.gdp.out, prompt_->input_planes(), rows, reinterpret_cast<uint16_t*>(w.upd), stream_)) {
        return true;
    }
    if (bf16_proj && !touched(w, At::Out)) {
        prompt_->mx8_planes(b.gdp.out, prompt_->input_planes(), rows, w.upd, stream_, reinterpret_cast<uint16_t*>(w.go));
    } else {
        mx8(w, b.gdp.out, nullptr, rows, w.upd);
    }
    adapt(w, {{At::Out, w.upd}}, E, w.go, rows, w.ad_z);
    adapt(w, {{At::OutAfter, w.upd}}, E, w.upd, rows, w.ad_z);
    return false;
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->caches_[(size_t) state];
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`. In a batch window (`state` the layer's cache index) each segment's rows go
// to its session's cache; the products run over every row.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, bool xq, int state, bool pre_mx8) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, kv_rows = 2LL * g_.head_dim, kwr = s.idx_kw.rows;
    const int H = keys_only ? 0 : g_.idx_heads;
    const bool mx_slice = keys_only && !w.prompt && rows <= kRows && !s.qkv.paired &&
                          s.qkv.K % 128 == 0 && qd % 16 == 0 && s.qkv.rows == qd + kv_rows && kv_rows % 16 == 0;
    const int64_t ld = mx_slice ? kv_rows : s.qkv.rows;
    const int64_t k_off = mx_slice ? 0 : qd;
    if (pre_mx8 && !keys_only && !mx_slice && prompt_) {
        // Fused stream_step emitted BF16 x in w.xa (first half), 128x4 qkv MXFP8 in out_planes() (second half of w.xa),
        // and LN+128x4 idx_q MXFP8 in dedicated ln_planes() — all 100% disjoint from moe() and w.iq.
        auto* qkv_c = static_cast<uint8_t*>(prompt_->out_planes());
        const size_t qkv_sc_off = (((size_t) rows * (size_t) E) + 255u) & ~(size_t) 255u;
        uint8_t* qkv_s = qkv_c + qkv_sc_off;
        uint8_t* ln_c = prompt_->ln_planes();
        uint8_t* ln_s = ln_c + qkv_sc_off;
        prompt_->mx8_lt(s.qkv, qkv_c, qkv_s, rows, w.proj, stream_);
        prompt_->bf16_preq_out(s.idx_kw.w, kwr, E, reinterpret_cast<const uint16_t*>(x), rows, w.kw, kwr, false, stream_);
        prompt_->mx8_lt(s.idx_q, ln_c, ln_s, rows, w.iq, stream_);
    } else {
        if (mx_slice) {
            Mx8 kv = s.qkv;
            kv.w += static_cast<size_t>(qd) * static_cast<size_t>(kv.K / 128) * 132u;
            kv.rows = kv_rows;
            mx8(w, kv, xq ? nullptr : x, rows, w.proj);
            adapt(w, {{At::K, w.proj}, {At::V, w.proj + g_.head_dim}}, ld, x, rows, w.ad_z);
        } else {
            mx8(w, s.qkv, xq ? nullptr : x, rows, w.proj);
            adapt(w, {{At::Q, w.proj}, {At::K, w.proj + qd}, {At::V, w.proj + qd + g_.head_dim}}, ld, x, rows, w.ad_z);
        }
        bf16(w, s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
        if (!keys_only) {
            bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
            mx8(w, s.idx_q, w.xln, rows, w.iq);
        }
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    const auto keys_of_rows = [&](const SdsaCache& sc, int r0, int n) {
        const float* key = w.proj + (size_t) r0 * ld + k_off;
        kv_store(key, key + g_.head_dim, ld, pos + r0, n, sc, stream_);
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
bool Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos, int64_t keys,
                   float* out, bool xq, int state, int64_t prompt_end, bool allow_bf16_upd, bool pre_mx8) {
    sdsa_keys(w, s, c, x, rows, pos, false, xq, state, pre_mx8);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const bool use_q8 = !w.prompt_rows(rows);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    const bool rows_f32 = !use_q8 || touched(w, At::Out);   // an adapter's step reads the attention's rows, not their codes
    const auto window_attend = [&](int r0, int n, const SdsaCache& sc, int64_t kb, const uint8_t* const* row_kv) {
        const float* q = w.proj + (size_t) r0 * ld;
        if (rows_f32)
            sdsa_attend(q, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb, w.attn_scr, w.att + (size_t) r0 * qd, stream_, row_kv);
        else
            sdsa_attend_q8_1(q, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb, w.attn_scr,
                             static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, stream_, row_kv);
    };
    float* att = w.att;
    static const bool sdsa_attend_e4m3_cfg = [] {
        if (const char* e = std::getenv("MISTRAL5_SDSA_ATTEND_E4M3")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    static const bool sdsa_scores_u8_cfg = [] {
        if (const char* e = std::getenv("MISTRAL5_SDSA_SCORES_U8")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    const bool att_mx8 = sdsa_attend_e4m3_cfg && !m_.flags().reproducible && allow_bf16_upd && !use_q8 && prompt_ != nullptr &&
                         m_.prefill_lt() && s.out.mx8_lt != nullptr && s.out.K % 128 == 0 && s.out.rows % 128 == 0 &&
                         rows >= 512 && c.fmt == KvFmt::Fp8 && (segs_.empty() || batch_prompt_) &&
                         g_.n_head >= 1 && g_.n_head <= kSdsaMaxHeads && g_.head_dim == 256 &&
                         !touched(w, At::Out) && !touched(w, At::OutAfter) &&
                         prompt_->out_planes() != nullptr && prompt_->lt_scales() != nullptr;
    static const bool tp_shard_idx = [] {
        const char* e = std::getenv("MISTRAL5_TP_SHARD_IDX");
        return !e || e[0] != '0';
    }();
    uint8_t* att_ms = att_mx8 ? prompt_->lt_scales() : nullptr;
    const auto run_attend_rows = [&](const SdsaCache& att_sc, int g0, int gn) {
        if (att_mx8)
            sdsa_attend_rows_mxfp8(w.proj + (size_t) g0 * ld, ld, pos + g0, w.sel, gn, g_.n_head, g_.top_k, scale,
                                   att_sc, reinterpret_cast<uint8_t*>(att), att_ms, g0, stream_);
        else
            sdsa_attend_rows(w.proj + (size_t) g0 * ld, ld, pos + g0, w.sel, gn, g_.n_head, g_.top_k, scale, att_sc,
                             att + (size_t) g0 * qd, stream_);
    };
    const auto attend = [&](const SdsaCache& sc, int row0, int nrows, int64_t kb) {
        const bool use_u8 = sdsa_scores_u8_cfg && !m_.flags().reproducible && !use_q8 && g_.top_k == 2048 && kb > 32768 &&
                            H == 4 && g_.idx_dim == kIdxDim && (idx_stride(sc) & 3) == 0;
        uint32_t* k_panels = nullptr;
        uint32_t* k_panels_hi = nullptr;
        int64_t k_split = 0;
        float* q_panels = nullptr;
        const int64_t pos_end = std::min(kb, backed_);
        float* scores = w.scores;
        bool screen = false;
        const bool panel_ctx = !use_u8 && !use_q8 && prompt_ && row0 == 0 && segs_.empty() && &w == &prompt_->work();
        if (panel_ctx) {
            // Only QKV remains live in the projection after idx_prepare. Lay out attention just past
            // QKV, followed by a whole score panel for retries, then the packed keys and queries.
            const int64_t width = g_.gdp.conv_cols() + g_.gdp.out_cols();
            const int64_t spare = (int64_t) w.R * (width - ld - qd) - 32 * kb;
            screen = (kb == (1 << 20) || (kb == (1 << 19) && w.pass >= 128)) &&
                     prompt_end <= pos_end && prompt_end - nrows >= kb / 2 &&
                     nrows >= 2048 && nrows % 32 == 0 && w.pass >= 32 && H == 4 && g_.idx_dim == kIdxDim &&
                     g_.top_k == 2048 && m_.slots() == 1 && !m_.experts()->peer() && spare > 0 &&
                     (size_t) spare * sizeof(float) >= idx_panel_key_bytes((int) prompt_end) + idx_panel_query_bytes(nrows);
            if (screen) {
                att = w.proj + w.R * ld;
                scores = att + w.R * qd;
                k_panels = reinterpret_cast<uint32_t*>(scores + 32 * kb);
                q_panels = reinterpret_cast<float*>(k_panels + idx_panel_key_bytes((int) prompt_end) / sizeof(*k_panels));
                idx_panels(sc, (int) prompt_end, w.qf, nrows, k_panels, q_panels, stream_);
            } else {
                prompt_->prepare_idx_panels(sc, pos_end, w.qf, nrows, H, k_panels, q_panels, stream_);
            }
        }
        const int nr_panel = (nrows / 32) * 32;
        SdsaCache att_sc = sc;
        if (!use_q8 && m_.kv_host_vmm() && kb > 0) {
            const int64_t stage_kb = prompt_->kv_chunk_end() > 0 ? std::min(kb, prompt_->kv_chunk_end()) : kb;
            const int64_t pass_kb = prompt_->kv_pass_end() > 0 ? std::max(stage_kb, prompt_->kv_pass_end()) : stage_kb;
            if (uint8_t* stg = prompt_->stage_kv_begin(state, sc.kv, stage_kb, pass_kb, kv_row_bytes(sc.fmt), stream_)) {
                att_sc.kv = stg;
                att_sc.cs = (int64_t) kv_row_bytes(sc.fmt);
            }
        }
        if (use_u8) {
            // 8-bit E4M4 long-context indexer (>32K): pack scattered idx keys into contiguous 144B rows inside dead first
            // half of w.xa (18.9 MiB at 131K << 192 MiB, disjoint from out_planes() in second half of w.xa).
            SdsaCache idx_sc = sc;
            const size_t xa_half_bytes = (size_t) w.R * (size_t) g_.n_embd * 2u;
            if (idx_stride(sc) != 144 && (size_t) kb * 144u <= xa_half_bytes) {
                auto* dst144 = reinterpret_cast<uint8_t*>(w.xa);
                idx_pack_keys(sc, pos + row0 + nrows - 1, kb, dst144, stream_);
                idx_sc.idx = dst144;
                idx_sc.idx_cs = 144;
            }
            const int64_t u8_cap = w.score_cap * 4;
            const int u8_pass = (int) std::max<int64_t>(1, std::min<int64_t>(1024, u8_cap / std::max<int64_t>(kb, 1)));
            const int u8_group = std::min(nrows, w.pass);
            auto* s8 = reinterpret_cast<uint8_t*>(w.scores);
            for (int off = 0; off < nrows; off += u8_group) {
                const int g0 = row0 + off;
                const int gn = std::min(u8_group, nrows - off);
                if (m_.tp_active() && tp_shard_idx && segs_.empty() && kb > g_.top_k && gn >= 64) {
                    const int r_mid = (gn / 2) & ~31;
                    const int rk_r0 = m_.tp_rank() == 0 ? 0 : r_mid;
                    const int rk_end = m_.tp_rank() == 0 ? r_mid : gn;
                    cudaMemsetAsync(w.sel, 0, (size_t) gn * g_.top_k * sizeof(int32_t), stream_);
                    for (int r = rk_r0; r < rk_end; r += u8_pass) {
                        const int n = std::min(u8_pass, rk_end - r);
                        int32_t* selected = w.sel + (size_t) r * g_.top_k;
                        idx_scores_u8(w.qf + (size_t) (g0 + r) * H * g_.idx_dim, w.qw + (size_t) (g0 + r) * H,
                                      pos + g0 + r, n, H, g_.top_k, idx_sc, kb, s8, kb, stream_);
                        idx_topk_u8(s8, kb, pos + g0 + r, n, g_.top_k, kb, selected, stream_);
                    }
                    m_.tp_all_reduce_i32(w.sel, (size_t) gn * g_.top_k, stream_);
                } else {
                    for (int r = 0; r < gn; r += u8_pass) {
                        const int n = std::min(u8_pass, gn - r);
                        int32_t* selected = w.sel + (size_t) r * g_.top_k;
                        idx_scores_u8(w.qf + (size_t) (g0 + r) * H * g_.idx_dim, w.qw + (size_t) (g0 + r) * H,
                                      pos + g0 + r, n, H, g_.top_k, idx_sc, kb, s8, kb, stream_);
                        idx_topk_u8(s8, kb, pos + g0 + r, n, g_.top_k, kb, selected, stream_);
                    }
                }
                prompt_->stage_kv_wait(stream_);
                run_attend_rows(att_sc, g0, gn);
            }
            return;
        }
        const int limit = (int) std::max<int64_t>(1, std::min<int64_t>(std::min(w.pass, 1024), w.score_cap / std::max<int64_t>(kb, 1)));
        const int pass = screen ? 32 : !use_q8 && nrows > limit ? sdsa_pass_rows(limit, stream_) : limit;
        // A prompt chunk's passes pick into w.sel side by side (it holds w.pass rows) and one attention takes the group: a
        // launch of one pass's rows (few of them deep into a long prompt) leaves most of the card idle.
        const bool kc_eligible = !screen && panel_ctx && prompt_->began() && nr_panel >= 32 && pos_end > g_.top_k &&
                                 pos_end <= INT32_MAX && H == 4 && g_.idx_dim == kIdxDim && w.scores == w.upd;
        const int kc_g = kc_eligible ? idx_kchunk_rows(w.pass, stream_) : 0;
        const int64_t k_chunk = kc_g >= 32 ? (((w.score_cap / kc_g) / 1024) * 1024) : 0;
        const int kc_n = k_chunk >= g_.top_k && (k_chunk % 128 == 0) ? (int) ((pos_end + k_chunk - 1) / k_chunk) : 0;
        const int kc_grps = kc_n > kIdxTopkMergeFan ? (kc_n + kIdxTopkMergeFan - 1) / kIdxTopkMergeFan : 0;
        const size_t kc_item = (size_t) g_.top_k * sizeof(uint64_t) + sizeof(int);
        const size_t kc_list = (((size_t) kc_g * kc_n * kc_item) + 255) & ~(size_t) 255;
        const size_t kc_gbytes = kc_grps ? ((((size_t) kc_g * kc_grps * kc_item) + 255) & ~(size_t) 255) : 0;
        const size_t kc_score_b = (size_t) w.score_cap * sizeof(float);
        const size_t kc_upd_b = (size_t) w.R * (size_t) g_.n_embd * sizeof(float);
        const bool kc_fit = kc_eligible && kc_g >= 32 && pass < kc_g && kc_n >= 2 &&
                            kc_upd_b >= kc_score_b + kc_list + kc_gbytes;
        if (!k_panels && kc_fit) {
            // Above ~699K keys, all k_panels plus q_panels exceed w.go (96 MiB). Keep q_panels and the first
            // <= 5 k_chunks in w.go, and spill the upper k_panels slice into the dead tail of w.upd past scores +
            // kc_scr so K-chunking stays active through 1M with zero extra VRAM.
            const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
            const size_t q_aligned = align256_b(idx_panel_query_bytes(nr_panel));
            const size_t go_bytes =
                (size_t) w.R * (size_t) std::max<int64_t>(g_.gdp.out_cols(), (int64_t) H * g_.idx_dim) * 4u;
            const int64_t split = std::min<int64_t>(kc_n - 1, 5) * k_chunk;
            const size_t lo_bytes = idx_panel_key_bytes((int) split);
            const size_t hi_off = align256_b(kc_score_b + kc_list + kc_gbytes);
            const size_t hi_bytes = idx_panel_key_bytes((int) (pos_end - split));
            const uintptr_t go0 = reinterpret_cast<uintptr_t>(w.go), go1 = go0 + go_bytes;
            const uintptr_t qf0 = reinterpret_cast<uintptr_t>(w.qf);
            const uintptr_t qf1 = qf0 + (size_t) nrows * (size_t) H * (size_t) g_.idx_dim * 4u;
            const bool disjoint = !(qf0 < go1 && qf1 > go0);
            auto* q_p = reinterpret_cast<float*>(w.go);
            auto* lo_p = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(w.go) + q_aligned);
            auto* hi_p = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(w.upd) + hi_off);
            if (disjoint && q_aligned + lo_bytes <= go_bytes && hi_off + hi_bytes <= kc_upd_b &&
                (((uintptr_t) q_p | (uintptr_t) lo_p | (uintptr_t) hi_p | (uintptr_t) w.qf) & 15u) == 0u) {
                idx_panels_split(sc, (int) split, (int) pos_end, w.qf, nr_panel, q_p, lo_p, hi_p, stream_);
                q_panels = q_p;
                k_panels = lo_p;
                k_panels_hi = hi_p;
                k_split = split;
            }
        }
        const bool use_kchunk = k_panels && q_panels && kc_fit;
        int start_row = row0;
        if (use_kchunk) {
            // Flip the loop over key chunks so one L2-resident 64 MiB score buffer serves kc_g aligned rows at a time,
            // removing unaligned fallback launches, cutting k_panels re-reads, and halving merge waves.
            const int kgroup = std::max(kc_g, (w.pass / kc_g) * kc_g);
            void* const kc_scr = reinterpret_cast<uint8_t*>(w.scores) + kc_score_b;
            for (int g0 = 0; g0 < nr_panel; g0 += kgroup) {
                const int gn = std::min(kgroup, nr_panel - g0);
                const int r_mid = (m_.tp_active() && tp_shard_idx && segs_.empty() && kb > g_.top_k && gn >= 2 * kc_g)
                                      ? ((gn / (2 * kc_g)) * kc_g)
                                      : 0;
                if (r_mid >= kc_g && gn - r_mid >= kc_g) {
                    const int rk_r0 = m_.tp_rank() == 0 ? g0 : (g0 + r_mid);
                    const int rk_end = m_.tp_rank() == 0 ? (g0 + r_mid) : (g0 + gn);
                    cudaMemsetAsync(w.sel, 0, (size_t) gn * g_.top_k * sizeof(int32_t), stream_);
                    for (int r0 = rk_r0; r0 < rk_end; r0 += kc_g) {
                        const int n = std::min(kc_g, rk_end - r0);
                        for (int kc = 0; kc < kc_n; ++kc) {
                            const int k0 = (int) ((int64_t) kc * k_chunk);
                            const int kcnt = (int) std::min<int64_t>(k_chunk, pos_end - k0);
                            const bool use_hi = k_panels_hi && k0 >= k_split;
                            idx_panel_scores_kchunk(q_panels + (size_t) r0 * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0,
                                                    n, g_.top_k, use_hi ? k_panels_hi : k_panels, k0, kcnt, w.scores,
                                                    k_chunk, stream_, use_hi ? (int) k_split : 0);
                            idx_topk_kchunk(w.scores, k_chunk, pos + r0, n, g_.top_k, (int) k_chunk, kc, kc_n, kc_scr,
                                            stream_);
                        }
                        idx_topk_kchunk_merge(pos + r0, n, g_.top_k, (int) k_chunk, kc_n,
                                              w.sel + (size_t) (r0 - g0) * g_.top_k, kc_scr, stream_);
                    }
                    m_.tp_all_reduce_i32(w.sel, (size_t) gn * g_.top_k, stream_);
                } else {
                    for (int r0 = g0; r0 < g0 + gn; r0 += kc_g) {
                        const int n = std::min(kc_g, g0 + gn - r0);
                        for (int kc = 0; kc < kc_n; ++kc) {
                            const int k0 = (int) ((int64_t) kc * k_chunk);
                            const int kcnt = (int) std::min<int64_t>(k_chunk, pos_end - k0);
                            const bool use_hi = k_panels_hi && k0 >= k_split;
                            idx_panel_scores_kchunk(q_panels + (size_t) r0 * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0,
                                                    n, g_.top_k, use_hi ? k_panels_hi : k_panels, k0, kcnt, w.scores,
                                                    k_chunk, stream_, use_hi ? (int) k_split : 0);
                            idx_topk_kchunk(w.scores, k_chunk, pos + r0, n, g_.top_k, (int) k_chunk, kc, kc_n, kc_scr,
                                            stream_);
                        }
                        idx_topk_kchunk_merge(pos + r0, n, g_.top_k, (int) k_chunk, kc_n,
                                              w.sel + (size_t) (r0 - g0) * g_.top_k, kc_scr, stream_);
                    }
                }
                prompt_->stage_kv_wait(stream_);
                run_attend_rows(att_sc, g0, gn);
            }
            if (k_panels_hi) { k_panels = nullptr; q_panels = nullptr; }   // tail rows fall back safely to idx_scores
            start_row = nr_panel;
        }
        const int group = use_q8 ? pass : std::max(pass, w.pass / pass * pass);
        for (int g0 = start_row; g0 < row0 + nrows; g0 += group) {
            const int gn = std::min(group, row0 + nrows - g0);
            const bool row_shard = !use_q8 && !screen && m_.tp_active() && tp_shard_idx && segs_.empty() &&
                                   kb > g_.top_k && gn >= 64;
            const int r_mid = row_shard ? ((gn / 2) & ~31) : 0;
            const int loop_r0 = row_shard ? (m_.tp_rank() == 0 ? g0 : (g0 + r_mid)) : g0;
            const int loop_end = row_shard ? (m_.tp_rank() == 0 ? (g0 + r_mid) : (g0 + gn)) : (g0 + gn);
            if (row_shard) cudaMemsetAsync(w.sel, 0, (size_t) gn * g_.top_k * sizeof(int32_t), stream_);
            for (int r0 = loop_r0, n = 0; r0 < loop_end; r0 += n) {
                n = std::min(pass, loop_end - r0);
                int32_t* selected = w.sel + (size_t) (r0 - g0) * g_.top_k;
                if (use_q8 && m_.tp_active() && tp_shard_idx && segs_.empty() && kb > 8192 && g_.top_k <= 4096) {
                    const int64_t kb_mid = ((kb / 2) + 63) & ~63LL;
                    const int64_t k_start = m_.tp_rank() == 0 ? 0 : kb_mid;
                    const int64_t k_end = m_.tp_rank() == 0 ? kb_mid : kb;
                    const int64_t ld_loc = std::max(kb_mid, kb - kb_mid);
                    const size_t pack_floats = (size_t) n * 4 * (size_t) g_.top_k;
                    if ((k_end - k_start) >= g_.top_k && pack_floats + (size_t) n * (size_t) ld_loc <= (size_t) w.score_cap) {
                        float* pair_pack = scores;
                        float* loc_scores = scores + pack_floats;
                        idx_scores_range(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H,
                                         g_.top_k, sc, k_start, k_end, loc_scores, ld_loc, stream_);
                        idx_topk_range_pack(loc_scores, ld_loc, pos + r0, n, g_.top_k, k_start, k_end, m_.tp_rank(),
                                            selected, w.top_scr, pair_pack, stream_);
                        m_.tp_all_reduce(pair_pack, pack_floats, stream_);
                        idx_merge_topk_pairs(pair_pack, pos + r0, n, g_.top_k, selected, stream_);
                        window_attend(r0, n, sc, kb, nullptr);
                        continue;
                    }
                }
                if (screen) {
                    // Group complete panels inside one attention launch. A declined group
                    // falls back to one ordinary pass, which always fits the score buffer.
                    const int take = g0 + gn - r0 >= 128 ? 128 : n;
                    if (idx_panel_select(q_panels + (size_t) r0 * kIdxDim, w.qw + (size_t) r0 * H,
                                         pos + r0, k_panels, take, (int) (prompt_end - nrows + r0 + take),
                                         scores, (int) kb, selected, w.top_scr, stream_)) {
                        n = take;
                        continue;
                    }
                }
                const int lead = (k_panels && q_panels) ? std::min(n, (32 - (r0 & 31)) & 31) : n;
                const int p_off = r0 + lead;
                const int n_panel = (k_panels && q_panels && p_off < nr_panel)
                                        ? (std::min(n - lead, nr_panel - p_off) / 32) * 32
                                        : 0;
                if (n_panel > 0) {
                    if (lead > 0)
                        idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, lead, H, g_.top_k,
                                   sc, kb, scores, kb, stream_);
                    idx_panel_scores(q_panels + (size_t) p_off * g_.idx_dim, w.qw + (size_t) p_off * H, pos + p_off,
                                     n_panel, g_.top_k, k_panels, (int) pos_end, scores + (size_t) lead * kb, kb, stream_);
                    const int done = lead + n_panel;
                    if (done < n)
                        idx_scores(w.qf + (size_t) (r0 + done) * H * g_.idx_dim, w.qw + (size_t) (r0 + done) * H,
                                   pos + r0 + done, n - done, H, g_.top_k, sc, kb, scores + (size_t) done * kb, kb,
                                   stream_);
                } else {
                    idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, sc,
                               kb, scores, kb, stream_);
                }
                idx_topk(scores, kb, pos + r0, n, g_.top_k, kb, selected, w.top_scr, stream_);
                if (use_q8) window_attend(r0, n, sc, kb, nullptr);
            }
            if (row_shard) m_.tp_all_reduce_i32(w.sel, (size_t) gn * g_.top_k, stream_);
            if (!use_q8) {   // a prompt chunk: a block per row, no chunk scratch
                prompt_->stage_kv_wait(stream_);
                run_attend_rows(att_sc, g0, gn);
            }
        }
    };
    if (segs_.empty() || state == -1) {
        attend(c, 0, rows, keys);
    } else if (batch_prompt_) {
        for (const Seg& sg : segs_) attend(seg_cache(sg, state), sg.row0, sg.rows, sg.keys);
    } else {
        // The graph key already includes the ordered sessions, widths and key buckets. Positions remain staged
        // device data, including each step of a batched MTP chain. Only the indexer tiles; attention stays whole.
        IdxSeg index[kBatchCap];
        int count = 0;
        int64_t most = 1;
        for (const Seg& sg : segs_) {
            index[count++] = {&seg_cache(sg, state), sg.row0, sg.rows, sg.keys};
            most = std::max(most, sg.keys);
        }
        idx_select_segs(w.qf, w.qw, pos, index, count, H, g_.top_k, w.scores, w.score_cap, w.sel, w.top_scr, stream_);
        const SdsaCache& c0 = seg_cache(segs_[0], state);
        window_attend(0, rows, c0, most, m_.batch().row_kv + (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap);
    }
    if (att_mx8 && prompt_->mx8_lt_bf16(s.out, reinterpret_cast<const uint8_t*>(att), att_ms, rows,
                                        reinterpret_cast<uint16_t*>(out), stream_)) {
        return true;
    }
    if (allow_bf16_upd && rows_f32 && w.prompt_rows(rows) && prompt_ && !touched(w, At::Out) && !touched(w, At::OutAfter) &&
        prompt_->mx8_bf16(s.out, att, rows, reinterpret_cast<uint16_t*>(out), stream_)) {
        return true;
    }
    mx8(w, s.out, rows_f32 ? att : nullptr, rows, out);
    adapt(w, {{At::Out, out}}, g_.n_embd, att, rows, w.ad_z);
    adapt(w, {{At::OutAfter, out}}, g_.n_embd, out, rows, w.ad_z);
    return false;
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
namespace {
bool sm121_router_bf16_single(bool reproducible) {
    if (reproducible) return false;
    static const bool on = [] {
        if (const char* e = std::getenv("MISTRAL5_ROUTER_BF16_SINGLE")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    return on;
}

bool sm121_ex_rows_bf16(bool reproducible) {
    if (reproducible) return false;
    static const bool on = [] {
        if (const char* e = std::getenv("MISTRAL5_EX_ROWS_BF16")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    return on;
}
}  // namespace

void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out, bool out_bf16) {
    const bool ex_bf16 = w.prompt_rows(rows) && rows >= 512 && !m_.adapters() && m_.experts()->all_on_card() &&
                         prompt_ && prompt_->experts_write_bf16(mw.layer) &&
                         sm121_ex_rows_bf16(m_.flags().reproducible);
    moe_start(w, mw, x, rows, ring, false, ex_bf16);
    moe_finish(w, mw, rows, ring, out, nullptr, ex_bf16, out_bf16);
}

// A prompt chunk's routed experts of layer scan_fork_: forked to side_ from the start of gdp_scan_prompt and joined
// before gdp.out (keeping w.upd aliased).
void Session::experts_beside(Work& w, int rows) {
    cudaEventRecord(fork_ev_, stream_);
    cudaStreamWaitEvent(side_, fork_ev_, 0);
    join_pending_ = true;
    prompt_->experts(scan_fork_, nullptr, w.ids, rows, w.ex_rows, side_, true);
    cudaEventRecord(join_ev_, side_);
    scan_fork_ = -1;
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, bool beside, bool ex_bf16) {
    const int E = g_.n_embd, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    if (w.prompt_rows(rows)) {   // a prompt chunk: the products on the tensor cores, every expert on the card or staged
        const auto* x_hi = reinterpret_cast<const uint16_t*>(x);
        const bool single_r = sm121_router_bf16_single(m_.flags().reproducible);
        prompt_->route(x_hi, single_r ? nullptr : x_hi + (size_t) rows * E, rows, mw.router.w, mw.bias, ra, mw.lat_down.w,
                       w.rlog, w.ids, w.rw, w.lat, stream_);
        adapt(w, {{At::LatDown, w.lat}}, g_.n_latent, x, rows, w.ad_zr, adapter::Num::BF16);
        if (beside) {   // quantize after adapt(At::LatDown) before gdp_input reuses w.proj (which holds w.lat)
            prompt_->quantize_latent(w.lat, rows, stream_);
            scan_fork_ = mw.layer;
        } else {
            prompt_->experts(mw.layer, w.lat, w.ids, rows, w.ex_rows, stream_, false,
                             ex_bf16 ? reinterpret_cast<uint16_t*>(w.ex_rows) : nullptr);
        }
    } else {
        const int32_t* ids = moe_route(w, mw, x, rows, ring);
        decode_own(w, mw, rows, ids);
    }
}

namespace {
int effective_moe_k(const Geometry& g, int layer) {
    if (layer < g.n_moe) return g.n_used;
    // Speculative verification is exact: trimming MTP drafter experts to 6 on SM121 cuts 40% of draft expert reads
    // across both solo and batched draft steps without hurting acceptance rate.
    static const int mtp_k = [] {
        if (const char* e = std::getenv("MISTRAL5_MTP_TOP_K")) return std::atoi(e);
        int dev = 0;
        cudaDeviceProp prop{};
        const bool is_sm121 = cudaGetDevice(&dev) == cudaSuccess &&
                              cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                              prop.major == 12 && prop.minor == 1;
        return is_sm121 ? 6 : 0;
    }();
    return (mtp_k >= 1 && mtp_k <= g.n_used) ? mtp_k : g.n_used;
}
}  // namespace

// `warm`: the next block's first matrix, pulled into L2 while the merge waits on the host.
void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm,
                         bool ex_bf16, bool out_bf16) {
    const int E = g_.n_embd, LT = g_.n_latent;
    const int k = w.prompt_rows(rows) ? g_.n_used : effective_moe_k(g_, mw.layer);
    if (w.prompt_rows(rows)) prompt_->cpu_merge(w.ex_rows, stream_);   // the pool's rows of a routed read
    if (m_.tp_active() && w.prompt_rows(rows)) {
        if ((ex_bf16 || out_bf16) && !m_.adapters()) {
            auto* xb = reinterpret_cast<uint16_t*>(w.latn);
            if (ex_bf16)
                latent_sum_bf16_from_bf16(reinterpret_cast<const uint16_t*>(w.ex_rows), w.rw, rows, k, LT, xb, stream_);
            else
                latent_sum_bf16(w.ex_rows, w.rw, rows, k, LT, xb, stream_);
            m_.tp_all_reduce_bf16(xb, (size_t) rows * LT, stream_);
            rms_norm_bf16_rows(xb, mw.lat_norm, rows, LT, g_.rms_eps, xb, stream_);
            prompt_->bf16_preq_out(mw.lat_up.w, E, LT, xb, rows, out, E, out_bf16, stream_);
            return;
        }
        latent_sum(w.ex_rows, w.rw, rows, k, LT, w.latn, stream_);
        m_.tp_all_reduce(w.latn, (size_t) rows * LT, stream_);
        bk::rms_norm_rows(w.latn, mw.lat_norm, rows, LT, g_.rms_eps, w.latn, stream_);
        bf16(w, mw.lat_up.w, E, LT, w.latn, rows, out, E);
        adapt(w, {{At::LatUp, out}}, E, w.latn, rows, w.ad_zr);
        adapt(w, {{At::LatUpAfter, out}}, E, out, rows, w.ad_zr);
        return;
    }
    if (!w.prompt_rows(rows) && ring && m_.experts()->off_card()) {
        m_.experts()->merge(mw.layer, rows, w.ex_rows, stream_, warm ? warm->w : nullptr,
                            warm ? (size_t) warm->rows * (size_t) (warm->K / 128) * 132 : 0);
        // When moe_merge is elided on all-resident single-card main layers, keep latent_combine plain across the join.
        if (mw.layer < g_.n_moe && m_.experts()->all_on_card() && !m_.experts()->peer() && bk::pdl_state().on)
            bk::pdl_state().plain = 1;
    } else if (!w.prompt_rows(rows) && m_.experts()->off_card() && m_.experts()->peer())
        m_.experts()->merge_peer(mw.layer, rows, w.ids, w.ex_rows, stream_);
    if (w.prompt_rows(rows) && (ex_bf16 || out_bf16) && !m_.adapters()) {
        // Combine into w.latn (w.xr, strictly before scratch/w.ex_rows and disjoint from w.upd/w.routed).
        auto* xb = reinterpret_cast<uint16_t*>(w.latn);
        if (ex_bf16)
            latent_combine_bf16_from_bf16(reinterpret_cast<const uint16_t*>(w.ex_rows), w.rw, rows, k, LT, mw.lat_norm,
                                          g_.rms_eps, xb, stream_);
        else
            latent_combine_bf16(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, xb, stream_);
        prompt_->bf16_preq_out(mw.lat_up.w, E, LT, xb, rows, out, E, out_bf16, stream_);
        return;
    }
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    if (!w.prompt_rows(rows) && mw.lat_up.mx8.w) {
        // Use w.exq (side-stream-private, dead after experts finish) instead of w.xq (shared with main stream mixer).
        bk::native_quantize_q8_1(w.latn, w.exq, LT, rows, stream_);
        bk::native_mxfp8_mmvq(mw.lat_up.mx8.w, w.exq, out, LT, E, rows, stream_);
    } else {
        bf16(w, mw.lat_up.w, E, LT, w.latn, rows, out, E);
    }
    adapt(w, {{At::LatUp, out}}, E, w.latn, rows, w.ad_zr);
    adapt(w, {{At::LatUpAfter, out}}, E, out, rows, w.ad_zr);
}

// A window's routed experts: the router, the latent projection and what leaves the card (the doorbell), then the card's own
// experts from the tier's table. Those off the card are rung through the doorbell (merged by moe_finish); without `ring` (the
// drafter's: a draft only has to be likely, and the window verifies it) those in RAM add nothing and a second card's still come
// (its doorbell visit costs no CPU pool).
const int32_t* Session::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    const int E = g_.n_embd, LT = g_.n_latent;
    const int k = w.prompt_rows(rows) ? g_.n_used : effective_moe_k(g_, mw.layer);
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    int32_t* ids = off ? ex.choices(mw.layer, rows) : w.ids;
    if (!w.prompt_rows(rows) && !mw.lat_down.mx8.w && bk::router_select_latent_rows(rows) && k == 10 && LT == 768 && E == 3072 &&
        g_.n_expert == 512 && !(reinterpret_cast<uintptr_t>(x) & 7u) && !(reinterpret_cast<uintptr_t>(mw.lat_down.w) & 3u)) {
        if (ring && rows <= 4 && !(reinterpret_cast<uintptr_t>(x) & 15u) &&
            !(reinterpret_cast<uintptr_t>(mw.router.w) & 7u))
            bk::router_logits_3072(x, mw.router.w, rows, w.rlog, stream_);
        else
            bk::router_logits_bf16(x, mw.router.w, rows, ra, w.rlog, stream_);
        bk::router_select_latent(w.rlog, mw.bias, rows, ra.weight_scale, ids, w.rw, x, mw.lat_down.w, w.lat, stream_);
    } else {
        if (ring && !w.prompt_rows(rows) && rows <= 4 && E == 3072 && g_.n_expert == 512 &&
            !(reinterpret_cast<uintptr_t>(x) & 15u) && !(reinterpret_cast<uintptr_t>(mw.router.w) & 7u)) {
            bk::router_logits_3072(x, mw.router.w, rows, w.rlog, stream_);
            bk::router_select(w.rlog, mw.bias, rows, ra, ids, w.rw, stream_);
        } else {
            bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, ids, w.rw, stream_);
        }
        if (!w.prompt_rows(rows) && mw.lat_down.mx8.w) {
            // Use w.ex_rows (side-stream-private, dead before experts run) instead of w.xq (shared with main stream mixer).
            bk::native_quantize_q8_1(x, w.ex_rows, E, rows, stream_);
            bk::native_mxfp8_mmvq(mw.lat_down.mx8.w, w.ex_rows, w.lat, E, LT, rows, stream_);
        } else {
            bf16(w, mw.lat_down.w, LT, E, x, rows, w.lat, LT);
        }
    }
    adapt(w, {{At::LatDown, w.lat}}, LT, x, rows, w.ad_zr);
    if (ring) ex.peer_send(mw.layer, rows, w.lat, ids, stream_);   // the second card starts before the card's own experts
    if (off) ex.ring(mw.layer, rows, w.lat, stream_);
    else if (ex.off_card()) {   // the cards' alone: a second card's pairs through the doorbell, the RAM tier's left out
        cudaMemsetAsync(w.ex_rows, 0, (size_t) rows * k * LT * 4, stream_);
        if (ex.peer()) ex.ring_peer(mw.layer, rows, w.lat, ids, stream_);
    }
    return ids;
}

void Session::decode_own(Work& w, const MoeWeights& mw, int rows, const int32_t* ids) {
    const int LT = g_.n_latent;
    const int k = effective_moe_k(g_, mw.layer);
    TierExperts& ex = *m_.experts();
    const int zs_mode = ex.all_on_card() ? ex.zeroskip_mode() : 0;
    if (rows <= 32 && k == 10 && g_.n_expert == 512 && LT == 768) {
        moe_plan_q8(ids, rows, ex.tab(mw.layer), w.lat, w.exq, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_,
                    zs_mode ? ex.wt_tab(mw.layer) : nullptr, zs_mode ? w.ex_wt_ptr : nullptr);
    } else {
        bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);   // the card's own: after the doorbell, which the CPU waits on
        bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_,
                     nullptr, nullptr, nullptr, zs_mode ? ex.wt_tab(mw.layer) : nullptr, zs_mode ? w.ex_wt_ptr : nullptr);
    }
    const int pairs = rows * k;
    const int cap_g = std::min(pairs, g_.n_expert);
    static const bool a37_on = [] {
        const char* e = std::getenv("MISTRAL5_A37");
        return !e || e[0] != '0';
    }();
    const bool up_nm = ex.all_on_card() && ex.up_neuron_major();
    if (a37_on && zs_mode == 3 && rows <= 24 && LT == 768 && (g_.n_ff_exp == 4096 || g_.n_ff_exp == 2048) &&
        g_.clamp == 16.f && cap_g == pairs) {
        zeroskip_a37_moe(w.ex_ptr, w.ex_wt_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, pairs, w.exq, w.ex_scr,
                         w.ex_act_ids, w.ex_act_cnt, w.ex_rows, stream_, up_nm, g_.n_ff_exp);
        return;
    }
    if (zs_mode == 3) {
        if (up_nm) {
            zeroskip_up_nm(w.ex_ptr, w.ex_start, w.ex_ng, w.ex_tok, cap_g, pairs, w.exq, w.ex_scr, stream_, g_.n_ff_exp);
        } else {
            bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
            bk::native_expert_gateless(L, g_.clamp);
            bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, cap_g, pairs, w.exq,
                                      w.ex_scr, w.ex_rows, stream_);
            return;
        }
        zeroskip_relu2_down(w.ex_wt_ptr, w.ex_start, w.ex_ng, w.ex_dst, cap_g, pairs, g_.clamp, w.ex_scr,
                            w.ex_act_ids, w.ex_act_cnt, w.ex_rows, stream_, g_.n_ff_exp);
        return;
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    L.colmajor_down = m_.tier() && m_.tier()->fmt(mw.layer).sparse_down;
    L.down_sectors = m_.tier() && m_.tier()->fmt(mw.layer).down_sectors;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, cap_g, pairs, w.exq,
                              w.ex_scr, w.ex_rows, stream_);
}

void Session::decode_own_fused(Work& w, const MoeWeights& mw, int rows, const int32_t* ids, float* out) {
    const int LT = g_.n_latent;
    const int k = effective_moe_k(g_, mw.layer);
    TierExperts& ex = *m_.experts();
    const int zs_mode = ex.all_on_card() ? ex.zeroskip_mode() : 0;
    if (rows <= 32 && k == 10 && g_.n_expert == 512 && LT == 768) {
        moe_plan_q8(ids, rows, ex.tab(mw.layer), w.lat, w.exq, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_,
                    zs_mode ? ex.wt_tab(mw.layer) : nullptr, zs_mode ? w.ex_wt_ptr : nullptr);
    } else {
        bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);
        bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_,
                     nullptr, nullptr, nullptr, zs_mode ? ex.wt_tab(mw.layer) : nullptr, zs_mode ? w.ex_wt_ptr : nullptr);
    }
    const int pairs = rows * k;
    const int cap_g = std::min(pairs, g_.n_expert);
    static const bool a37_on = [] {
        const char* e = std::getenv("MISTRAL5_A37");
        return !e || e[0] != '0';
    }();
    const bool up_nm = ex.all_on_card() && ex.up_neuron_major();
    if (a37_on && zs_mode == 3 && rows <= 32 && LT == 768 && (g_.n_ff_exp == 4096 || g_.n_ff_exp == 2048) &&
        g_.clamp == 16.f && cap_g == pairs) {
        zeroskip_a37_moe_combine_q8(w.ex_ptr, w.ex_wt_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, rows, k, w.exq, w.ex_scr,
                                    w.ex_act_ids, w.ex_act_cnt, w.rw, mw.lat_norm, g_.rms_eps, w.exq, stream_, up_nm, g_.n_ff_exp);
    } else {
        if (zs_mode == 3) {
            if (up_nm) {
                zeroskip_up_nm(w.ex_ptr, w.ex_start, w.ex_ng, w.ex_tok, cap_g, pairs, w.exq, w.ex_scr, stream_, g_.n_ff_exp);
            } else {
                bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
                bk::native_expert_gateless(L, g_.clamp);
                bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, cap_g, pairs, w.exq,
                                          w.ex_scr, w.ex_rows, stream_);
                latent_combine_q8(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.exq, stream_);
                bk::native_mxfp8_mmvq(mw.lat_up.mx8.w, w.exq, out, LT, g_.n_embd, rows, stream_);
                return;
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
    bk::native_mxfp8_mmvq(mw.lat_up.mx8.w, w.exq, out, LT, g_.n_embd, rows, stream_);
}

void Session::decode_own_tp_sum(Work& w, const MoeWeights& mw, int rows, const int32_t* ids, float* lat_partial) {
    const int LT = g_.n_latent;
    const int k = effective_moe_k(g_, mw.layer);
    TierExperts& ex = *m_.experts();
    const int zs_mode = ex.all_on_card() ? ex.zeroskip_mode() : 0;
    const int pairs = rows * k;
    const int cap_g = std::min(pairs, g_.n_expert);
    static const bool a37_on = [] {
        const char* e = std::getenv("MISTRAL5_A37");
        return !e || e[0] != '0';
    }();
    const bool up_nm = ex.all_on_card() && ex.up_neuron_major();
    if (a37_on && zs_mode == 3 && rows <= 32 && LT == 768 && (g_.n_ff_exp == 4096 || g_.n_ff_exp == 2048) &&
        g_.clamp == 16.f && cap_g == pairs) {
        if (k == 10 && g_.n_expert == 512) {
            moe_plan_q8(ids, rows, ex.tab(mw.layer), w.lat, w.exq, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_,
                        ex.wt_tab(mw.layer), w.ex_wt_ptr);
        } else {
            bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);
            bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_,
                         nullptr, nullptr, nullptr, ex.wt_tab(mw.layer), w.ex_wt_ptr);
        }
        zeroskip_a37_moe_sum(w.ex_ptr, w.ex_wt_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, rows, k, w.exq, w.ex_scr,
                             w.ex_act_ids, w.ex_act_cnt, w.rw, lat_partial, stream_, up_nm, g_.n_ff_exp);
        return;
    }
    decode_own(w, mw, rows, ids);
    latent_sum(w.ex_rows, w.rw, rows, k, LT, lat_partial, stream_);
}

// A window's squared ReLU in place, its q8_1 codes in w.xq for the product after it.
void Session::glu(Work& w, float* h, int64_t n) {
    relu2_q8_1(h, h, w.xq, n, g_.clamp, stream_);
}

void Session::window_mlp(Work& w, const Mx8& up, const Mx8& down, int rows, bool xq) {
    const bool apart = touched(w, At::Up) || touched(w, At::Down);   // the fused call shows no hidden row
    if (!apart && !up.paired && !up.q4 && !up.q4k && !down.q4 && !down.q4k &&
        rows <= 16 && up.K % 128 == 0 && up.rows % 16 == 0) {
        if (!xq) bk::native_quantize_q8_1(w.xf, w.xq, (int) up.K, rows, stream_);
        bk::native_mxfp8_mmvq_relu2_q8_1(up.w, w.xq, w.ffh, (int) up.K, (int) up.rows, rows, g_.clamp, stream_);
        if (down.paired) bk::native_mxfp8_paired_mmvq(down.w, w.ffh, w.upd, (int) down.K, rows, stream_);
        else bk::native_mxfp8_mmvq(down.w, w.ffh, w.upd, (int) down.K, (int) down.rows, rows, stream_);
        return;
    }
    mx8(w, up, xq ? nullptr : w.xf, rows, w.ffh);
    adapt(w, {{At::Up, w.ffh}}, up.rows, w.xf, rows, w.ad_z);
    glu(w, w.ffh, (int64_t) rows * up.rows);
    mx8(w, down, nullptr, rows, w.upd);
    adapt(w, {{At::Down, w.upd}}, down.rows, w.ffh, rows, w.ad_z);
}

void Session::adapted_mlp(Work& w, const Mx8& up, const Mx8& down, int rows) {
    void* planes = prompt_->hidden_planes();
    for (int t0 = 0; t0 < rows; t0 += kAdaptedRows) {
        const int n = std::min(kAdaptedRows, rows - t0);
        const float* x = w.xf + (size_t) t0 * up.K;
        float* y = w.upd + (size_t) t0 * down.rows;
        prompt_->mx8(up, x, n, w.ffh, stream_, planes);
        adapt(w, {{At::Up, w.ffh}}, up.rows, x, n, w.ad_z);
        relu2(w.ffh, w.ffh, (int64_t) n * up.rows, g_.clamp, stream_);
        prompt_->mx8(down, w.ffh, n, y, stream_, planes);
        adapt(w, {{At::Down, y}}, down.rows, w.ffh, n, w.ad_z);
    }
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into the session's tap for a window or w.hn for a prompt, the head over the last `head` rows into the logits. A
// sublayer's write into the streams waits for the next reads, and goes with them in one stream_step; a window's reads
// for a product also leave their q8_1 codes in w.xq.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, int only_block, int vhead,
                   int64_t prompt_end, const std::function<void(size_t)>& progress, bool bf16_streams) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    scan_fork_ = -1;
    join_pending_ = false;
    void* xq = w.prompt_rows(rows) ? nullptr : w.xq;   // a window's, a batch window's too (w.xq holds its rows)
    const bool fork = !w.prompt_rows(rows);
    struct Write {
        const void* u = nullptr;
        const void* u2 = nullptr;
        const float *write = nullptr, *retain = nullptr;
        bool u_bf16 = false;
    } pend, pend_prev;
    static const bool stream_k2_env = [] {
        if (const char* e = std::getenv("MISTRAL5_STREAM_K2")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    const bool use_k2 = bf16_streams && !fork && stream_k2_env && rows >= 512 && prompt_ && prompt_->h_base() != nullptr &&
                        prompt_->lt_scales() != nullptr && !m_.adapters();
    const auto step = [&](StreamRead a, StreamRead b, int n, const StreamStepExt* ext_in = nullptr) {
        const StreamRead rd[2] = {a, b};
        if (bf16_streams) {
            StreamStepExt ext = ext_in ? *ext_in : StreamStepExt{};
            const bool has_prev = pend_prev.write != nullptr;
            if (has_prev) {
                ext.update_prev = pend_prev.u;
                ext.write_prev = pend_prev.write;
                ext.retain_prev = pend_prev.retain;
            }
            const bool use_ext = has_prev || ext_in != nullptr;
            stream_step_bf16(reinterpret_cast<uint16_t*>(w.streams), pend.u, pend.u_bf16, pend.u2, pend.write,
                             pend.retain, g_.max_forget, rd, n, eps, rows, E, stream_, use_ext ? &ext : nullptr);
        } else {
            stream_step(w.streams, static_cast<const float*>(pend.u), static_cast<const float*>(pend.u2), pend.write,
                        pend.retain, g_.max_forget, rd, n, eps, rows, E, stream_);
        }
        pend = {};
        pend_prev = {};
    };
    // Both dense and shared MLPs consume the read in its product's activation format.
    const auto ffn = [&](const BlockWeights& b, const Mx8& up, const Mx8& down, auto&& mid) -> bool {
        bool upd_bf16 = false;
        if (xq) {
            step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
            window_mlp(w, up, down, rows, true);
        } else if (touched(w, At::Up) || touched(w, At::Down)) {
            step({b.ffn.read, b.ffn_norm, w.xf}, {}, 1);
            mid();
            adapted_mlp(w, up, down, rows);
        } else if (bf16_streams && !touched(w, At::DownAfter) && rows >= 512 && prompt_ && prompt_->lt_scales() &&
                   (up.mx8_lt || (up.w && up.K % 512 == 0)) && down.mx8_lt && up.K % 128 == 0 && up.rows % 128 == 0 && down.rows % 128 == 0) {
            StreamRead rd{b.ffn.read, b.ffn_norm};
            rd.out_mx_codes = static_cast<uint8_t*>(prompt_->input_planes());
            rd.out_mx_scales = prompt_->lt_scales();
            rd.out_lt = true;
            step(rd, {}, 1);
            mid();
            upd_bf16 = prompt_->mlp_bf16_lt(up, down, rows, rd.out_mx_codes, rd.out_mx_scales,
                                            reinterpret_cast<uint16_t*>(w.upd), stream_);
        } else {
            step({b.ffn.read, b.ffn_norm, nullptr, nullptr, prompt_->input_planes()}, {}, 1);
            mid();
            if (bf16_streams && !touched(w, At::DownAfter) &&
                prompt_->mlp_bf16(up, down, rows, reinterpret_cast<uint16_t*>(w.upd), stream_)) {
                upd_bf16 = true;
            } else {
                prompt_->mlp(up, down, rows, w.upd, stream_);
            }
        }
        if (!upd_bf16) adapt(w, {{At::DownAfter, w.upd}}, E, w.upd, rows, w.ad_z);
        return upd_bf16;
    };
    const auto& blocks = m_.blocks();
    // The residual after a layer whose adapters steer it: the pending write goes in first.
    const auto steer = [&](size_t bi) {
        if (!touched(w, At::Stream) || (bi + 1 < blocks.size() && blocks[bi + 1].b.kind == Kind::Mlp)) return;
        step({}, {}, 0);
        adapt(w, {{At::Stream, w.streams}}, E, w.streams, rows, w.ad_z);
    };
    struct Layer {
        int& at;
        ~Layer() { at = -1; }   // the drafter's block runs the same functions and takes no steps
    } in_layer{layer_};
    const size_t first = only_block < 0 ? 0 : (size_t) only_block;
    const size_t end = only_block < 0 ? blocks.size() : first + 1;
    for (size_t bi = first; bi < end; ++bi) {
        if (progress) progress(bi);
        const BlockWeights& b = blocks[bi];
        if (m_.adapters()) layer_ = b.b.mixer;
        if (b.b.kind == Kind::Mlp) {
            const bool u_bf16 = ffn(b, b.up, b.down, [] {});
            if (m_.tp_active()) {
                if (u_bf16) m_.tp_all_reduce_bf16(reinterpret_cast<uint16_t*>(w.upd), (size_t) rows * E, stream_);
                else if (!w.prompt_rows(rows)) m_.tp_all_reduce_decode(w.upd, (size_t) rows * E, stream_);
                else m_.tp_all_reduce(w.upd, (size_t) rows * E, stream_);
            }
            pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain, u_bf16};
            steer(bi);
            continue;
        }
        static const bool moe_decode_fuse = [] {
            if (const char* e = std::getenv("MISTRAL5_MOE_DECODE_FUSE")) return e[0] != '0';
            int d = 0, maj = 0, min = 0;
            return cudaGetDevice(&d) == cudaSuccess &&
                   cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                   cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                   maj == 12 && min == 1;
        }();
        const bool side_finish = !m_.tp_active() && fork && moe_decode_fuse && b.moe.layer >= 0 && m_.experts()->all_on_card() &&
                                 b.moe.lat_up.mx8.w != nullptr && g_.n_latent == 768 && !w.prompt_rows(rows);
        const bool tp_side_done = m_.tp_side_reduce_on() && fork && b.moe.layer >= 0 && m_.experts()->all_on_card() &&
                                  !m_.adapters() && !w.prompt_rows(rows);
        // After sparse attention the card's experts can finish before the shared MLP. Collect
        // and project the routed rows on their own stream while the mixer writes its update.
        const bool overlap = !m_.tp_active() && fork && b.moe.layer >= 0 && (b.b.kind == Kind::Sdsa || side_finish);
        const auto finish = [&] {
            Mx8 warm;
            if (bi + 1 < blocks.size()) {
                const BlockWeights& next = blocks[bi + 1];
                warm = next.b.kind == Kind::Gdp ? next.gdp.in : next.b.kind == Kind::Mlp ? next.up : next.sdsa.qkv;
                if (overlap) warm.rows /= 4;   // leave bandwidth for the shared MLP
            }
            moe_finish(w, b.moe, rows, true, w.routed, &warm);
        };
        const bool sdsa_pre_mx8 = !fork && bf16_streams && b.b.kind == Kind::Sdsa && rows >= 512 && prompt_ != nullptr &&
                                  m_.prefill_lt() && b.sdsa.qkv.mx8_lt != nullptr && b.sdsa.idx_q.mx8_lt != nullptr &&
                                  b.sdsa.qkv.K % 128 == 0 && b.sdsa.qkv.rows % 128 == 0 &&
                                  b.sdsa.idx_q.K % 128 == 0 && b.sdsa.idx_q.rows % 128 == 0 &&
                                  !touched(w, At::Q) && !touched(w, At::K) && !touched(w, At::V) &&
                                  prompt_->out_planes() != nullptr && prompt_->ln_planes() != nullptr &&
                                  (b.moe.layer < 0 || prompt_->out_planes_outlive_experts()) &&
                                  ((size_t) rows * (size_t) E * 2u >= ((((size_t) rows * (size_t) E) + 255u) & ~(size_t) 255u) +
                                                                          (size_t) ((rows + 127) >> 7) * (size_t) ((((E >> 5) + 3) >> 2) << 9));
        const bool gdp_pre_lt = !fork && bf16_streams && b.b.kind == Kind::Gdp && rows >= 512 && prompt_ != nullptr &&
                                prompt_->bf16_proj_ready(b.gdp, rows) && g_.gdp.conv == 4 && g_.gdp.n == 3 &&
                                !touched(w, At::Q) && !touched(w, At::K) && !touched(w, At::V) && !touched(w, At::Gate) &&
                                ((size_t) rows * (size_t) E * 2u >= ((((size_t) rows * (size_t) E) + 255u) & ~(size_t) 255u) +
                                                                        (size_t) ((rows + 127) >> 7) * (size_t) ((((E >> 5) + 3) >> 2) << 9));
        StreamRead attn{b.attn.read, b.attn_norm, w.xa, xq};
        StreamStepExt entry_ext{};
        bool use_entry_ext = false;
        if (!fork && b.b.kind == Kind::Gdp) {
            // Both projections read after the routed branch has used the prompt's own input planes.
            // When gdp.in uses deep-layer NVFP4 prefill, skip emitting unused MXFP8 planes from stream_step.
            attn.out = nullptr;
            attn.out_bf16 = reinterpret_cast<uint16_t*>(w.xa);
            if (gdp_pre_lt && b.gdp.in.nv4 != nullptr) {
                // NVFP4 path quantizes BF16 w.xa directly in gdp_input_bf16.
            } else if (gdp_pre_lt) {
                const size_t sc_off = (((size_t) rows * (size_t) E) + 255u) & ~(size_t) 255u;
                attn.out_mx_codes = reinterpret_cast<uint8_t*>(attn.out_bf16 + (size_t) rows * E);
                attn.out_mx_scales = attn.out_mx_codes + sc_off;
                attn.out_lt = true;
            } else {
                attn.out_mx = attn.out_bf16 + (size_t) rows * E;
            }
        } else if (sdsa_pre_mx8) {
            // Fuse SDSA prefill input: BF16 x -> w.xa first half, 128x4 qkv MXFP8 -> out_planes() (second half),
            // LN+128x4 idx_q MXFP8 -> dedicated ln_planes().
            const size_t qkv_sc_off = (((size_t) rows * (size_t) E) + 255u) & ~(size_t) 255u;
            attn.out = nullptr;
            attn.out_bf16 = reinterpret_cast<uint16_t*>(w.xa);
            attn.out_mx_codes = static_cast<uint8_t*>(prompt_->out_planes());
            attn.out_mx_scales = attn.out_mx_codes + qkv_sc_off;
            attn.out_lt = true;
            entry_ext.ln_w = b.sdsa.q_norm;
            entry_ext.ln_b = b.sdsa.q_norm_b;
            entry_ext.ln_eps = g_.idx_eps;
            entry_ext.ln_mx_codes = prompt_->ln_planes();
            entry_ext.ln_mx_scales = entry_ext.ln_mx_codes + qkv_sc_off;
            use_entry_ext = true;
        }
        // Keep synchronous when At::Up/At::Down adapters run: with inp_alias_, w.xf == w.xr == w.latn,
        // so mid()'s latent_combine(..., w.latn) would overwrite w.xf before adapted_mlp() reads it.
        const bool scan_beside = !m_.tp_active() && !fork && b.b.kind == Kind::Gdp && prompt_->own_scan_bufs() &&
                                 !touched(w, At::Up) && !touched(w, At::Down);
        const bool block_k2 = use_k2 && b.moe.layer >= 0 && !scan_beside &&
                              (b.moe.sh_up.mx8_lt || (b.moe.sh_up.w && b.moe.sh_up.K % 512 == 0)) && b.moe.sh_down.mx8_lt &&
                              b.moe.sh_up.K % 128 == 0 && b.moe.sh_up.rows % 128 == 0 && b.moe.sh_down.rows % 128 == 0;
        if (b.moe.layer >= 0) {
            StreamRead routed_rd{b.moe.read, b.moe.norm, w.xr, nullptr};
            if (!fork) {
                // Pack BF16 hi (+ optional lo when !router_bf16_single) directly into w.xr.
                routed_rd.out = nullptr;
                routed_rd.out_bf16 = reinterpret_cast<uint16_t*>(w.xr);
                routed_rd.out_bf16_lo = sm121_router_bf16_single(m_.flags().reproducible)
                                            ? nullptr
                                            : routed_rd.out_bf16 + (size_t) rows * E;
            }
            if (block_k2) {
                entry_ext.h_base_out = prompt_->h_base();
                entry_ext.h_base_read = b.ffn.read;
                entry_ext.h_base_retain = b.attn.retain;
                entry_ext.h_base_bf16 = true;
                use_entry_ext = true;
            }
            step(routed_rd, attn, 2, use_entry_ext ? &entry_ext : nullptr);
            if (fork) {
                const bool route_first = !m_.experts()->all_on_card();
                // When any expert is off the card, the router, the latent projection and what leaves the card go first,
                // on this stream: the mixer's first product fills every SM for a while, and a kernel forked behind it waits
                // for that. The route ends with the doorbell when experts are off the card, otherwise with the latent
                // projection, a kernel that calls pdl_wait before it reads or writes anything; the product's own pdl_wait
                // therefore still covers everything before it. When every expert is on the card there is no hand-off to
                // start early, so the whole routed branch runs beside the mixer instead of delaying it.
                const int32_t* ids = route_first ? moe_route(w, b.moe, w.xr, rows, true) : nullptr;
                cudaEventRecord(fork_ev_, stream_);
                cudaStreamWaitEvent(side_, fork_ev_, 0);
                std::swap(stream_, side_);
                {
                    const bk::PdlScope pdl(true, true);
                    if (route_first) {
                        decode_own(w, b.moe, rows, ids);
                        if (m_.tp_active()) {
                            if (m_.experts()->off_card()) m_.experts()->merge(b.moe.layer, rows, w.ex_rows, stream_, nullptr, 0);
                            latent_sum(w.ex_rows, w.rw, rows, effective_moe_k(g_, b.moe.layer), g_.n_latent,
                                       w.upd + (size_t) rows * E, stream_);
                        }
                    } else if (side_finish) {
                        const int32_t* fids = moe_route(w, b.moe, w.xr, rows, true);
                        decode_own_fused(w, b.moe, rows, fids, w.routed);
                    } else if (tp_side_done) {
                        const int32_t* fids = moe_route(w, b.moe, w.xr, rows, true);
                        decode_own_tp_sum(w, b.moe, rows, fids, w.latn);
                        m_.tp_side_all_reduce_decode(w.latn, (size_t) rows * g_.n_latent, stream_);
                        bk::rms_norm_rows(w.latn, b.moe.lat_norm, rows, g_.n_latent, eps, w.lat, stream_);
                        if (b.moe.lat_up.mx8.w) {
                            bk::native_quantize_q8_1(w.lat, w.exq, g_.n_latent, rows, stream_);
                            bk::native_mxfp8_mmvq(b.moe.lat_up.mx8.w, w.exq, w.routed, g_.n_latent, E, rows, stream_);
                        } else {
                            bf16(w, b.moe.lat_up.w, E, g_.n_latent, w.lat, rows, w.routed, E);
                        }
                    } else if (m_.tp_active()) {
                        const int32_t* fids = moe_route(w, b.moe, w.xr, rows, true);
                        decode_own_tp_sum(w, b.moe, rows, fids, w.upd + (size_t) rows * E);
                    } else moe_start(w, b.moe, w.xr, rows, true);
                    if (overlap && !side_finish) finish();
                }
                std::swap(stream_, side_);
                cudaEventRecord(join_ev_, side_);
            } else if (scan_beside) {
                moe_start(w, b.moe, w.xr, rows, true, true);
            } else {
                moe(w, b.moe, w.xr, rows, true, w.routed, bf16_streams);   // release the expert rows for the mixer
            }
        } else {
            step(attn, {}, 1, use_entry_ext ? &entry_ext : nullptr);
        }
        bool mixer_bf16 = false;
        if (b.b.kind == Kind::Gdp) mixer_bf16 = gdp(w, b, rows, window, xq != nullptr, bf16_streams, gdp_pre_lt);
        else mixer_bf16 = sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd, xq != nullptr, b.state, prompt_end, bf16_streams, sdsa_pre_mx8);
        if (m_.tp_active()) {
            if (mixer_bf16) m_.tp_all_reduce_bf16(reinterpret_cast<uint16_t*>(w.upd), (size_t) rows * E, stream_);
            else if (!w.prompt_rows(rows)) m_.tp_all_reduce_decode(w.upd, (size_t) rows * E, stream_);
            else m_.tp_all_reduce(w.upd, (size_t) rows * E, stream_);
        }
        pend = {w.upd, nullptr, b.attn.write, b.attn.retain, mixer_bf16};
        if (b.moe.layer < 0) {
            steer(bi);
            continue;
        }
        if (block_k2 && mixer_bf16) {
            // Deferred K=2 shared_expert: skip reading/writing w.streams; emit direct 128x4 MXFP8 into out_planes()
            // (second half of w.xa, disjoint from w.upd=pend_prev) and write shared_expert BF16 output to first half of w.xa.
            StreamRead sh_rd{b.ffn.read, b.ffn_norm};
            sh_rd.out_mx_codes = static_cast<uint8_t*>(prompt_->out_planes());
            sh_rd.out_mx_scales = prompt_->lt_scales();
            sh_rd.out_lt = true;
            stream_step_deferred_bf16(prompt_->h_base(), true, reinterpret_cast<const uint16_t*>(w.upd), b.attn.write,
                                      sh_rd, eps, rows, E, stream_);
            prompt_->mlp_bf16_lt(b.moe.sh_up, b.moe.sh_down, rows, sh_rd.out_mx_codes, sh_rd.out_mx_scales,
                                 reinterpret_cast<uint16_t*>(w.xa), stream_);
            if (m_.tp_active()) m_.tp_all_reduce_bf16(reinterpret_cast<uint16_t*>(w.xa), (size_t) rows * E, stream_);
            pend_prev = pend;
            pend = {w.xa, w.routed, b.ffn.write, b.ffn.retain, true};
            continue;
        }
        // In the prompt path, moe_finish uses act_ (w.upd), which is dead after the ffn step consumes the mixer update.
        const bool ffn_bf16 = ffn(b, b.moe.sh_up, b.moe.sh_down, [&] {
            if (scan_beside) finish();
        });
        if (fork) {
            if (m_.tp_active()) {
                if (tp_side_done) {
                    m_.tp_all_reduce_decode(w.upd, (size_t) rows * E, stream_);
                    cudaStreamWaitEvent(stream_, join_ev_, 0);
                    bk::pdl_state().plain = 1;
                } else {
                    cudaStreamWaitEvent(stream_, join_ev_, 0);
                    float* lat_sum = w.upd + (size_t) rows * E;
                    m_.tp_all_reduce_decode(w.upd, (size_t) rows * (E + g_.n_latent), stream_);
                    bk::rms_norm_rows(lat_sum, b.moe.lat_norm, rows, g_.n_latent, eps, w.latn, stream_);
                    if (b.moe.lat_up.mx8.w && !m_.adapters()) {
                        bk::native_quantize_q8_1(w.latn, w.exq, g_.n_latent, rows, stream_);
                        bk::native_mxfp8_mmvq(b.moe.lat_up.mx8.w, w.exq, w.routed, g_.n_latent, E, rows, stream_);
                    } else {
                        bf16(w, b.moe.lat_up.w, E, g_.n_latent, w.latn, rows, w.routed, E);
                        adapt(w, {{At::LatUp, w.routed}}, E, w.latn, rows, w.ad_zr);
                        adapt(w, {{At::LatUpAfter, w.routed}}, E, w.routed, rows, w.ad_zr);
                    }
                }
            } else {
                cudaStreamWaitEvent(stream_, join_ev_, 0);
                if (overlap) bk::pdl_state().plain = 1;   // the next residual reads both streams
                else finish();
            }
        } else if (m_.tp_active()) {
            if (ffn_bf16) m_.tp_all_reduce_bf16(reinterpret_cast<uint16_t*>(w.upd), (size_t) rows * E, stream_);
            else m_.tp_all_reduce(w.upd, (size_t) rows * E, stream_);
        }
        pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain, ffn_bf16};
        steer(bi);
    }
    if (join_pending_) {
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        join_pending_ = false;
    }
    if (only_block >= 0) {
        if (pend.write) step({}, {}, 0);   // commit the pending residual before another chunk reuses the scratch
        return;
    }
    float* hn = window && segs_.empty() ? tap_ : w.hn;
    if (bf16_streams && !fork) {
        StreamStepExt ext{};
        ext.skip_store = true;   // residual streams are dead after readout
        step({m_.readout(), m_.output_norm(), hn, nullptr}, {}, 1, &ext);
    } else {
        step({m_.readout(), m_.output_norm(), hn, nullptr}, {}, 1);
    }
    if (!segs_.empty() && !batch_prompt_) {   // a batch window: each segment's taps to its session, every row's logits to the shared rows
        copy_rows_to_ptrs(w.hn, m_.batch().tap_row, rows, E, stream_);
        if (head > 0) run_head(w, w.hn, rows, m_.batch().logits, vhead);
        return;
    }
    if (head == 0) return;
    run_head(w, hn + (size_t) (rows - head) * E, head, logits_, vhead);
}

void Session::run_head(Work& w, const float* hx, int rows, float* out_logits, int vhead) {
    const int E = g_.n_embd, V = g_.n_vocab;
    const int n_local = (int) m_.head().rows;
    if (!m_.head_sharded()) {
        if (vhead && m_.vproxy() && m_.vhead_scratch() && bk::mx_vhead_supported(E, n_local, rows)) {
            bk::native_quantize_q8_1(hx, w.xq, E, rows, stream_);
            bk::mx_vhead(m_.vproxy(), m_.head().w, w.xq, out_logits, E, n_local, rows, m_.vhead_scratch(), stream_,
                         nullptr, 0, vhead > 1 ? kVheadDepth : 0.0f);
        } else {
            mx8(w, m_.head(), hx, rows, out_logits);
        }
        return;
    }
    if (vhead == 1 && m_.vproxy() && m_.vhead_scratch() && bk::mx_vhead_supported(E, n_local, rows)) {
        bk::native_quantize_q8_1(hx, w.xq, E, rows, stream_);
        bk::mx_vhead(m_.vproxy(), m_.head().w, w.xq, m_.head_local(), E, n_local, rows, m_.vhead_scratch(), stream_);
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

bool Session::ensure_exact_logits(std::string& err) {
    if (m_.tp2()) return ensure_full_logits_tp2(err);
    if (head_exact_ || head_rows_ <= 0) return true;
    if (win_rows_ < head_rows_) {
        err = "the window's states are gone";
        return false;
    }
    if (m_.head_sharded() && m_.tp_leader()) {
        TpHeader h{};
        h.op = (uint8_t) TpOp::ExactHead;
        h.flags = 0u;   // from_end = true
        h.slot = (uint16_t) slot_id_;
        h.aux = (uint32_t) head_rows_;
        h.pos = 0;
        if (!m_.tp_send(h, nullptr, 0, false, &err)) return false;
    }
    run_head(w_, tap_ + (size_t) (win_rows_ - head_rows_) * g_.n_embd, head_rows_, active_logits(), 0);
    head_exact_ = check(err) && cudaStreamSynchronize(stream_) == cudaSuccess;
    if (!head_exact_ && err.empty()) err = "the head failed";
    return head_exact_;
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err,
                             bool* compact) {
    if (batch_logits_stale()) {
        err = "batch logits were overwritten by a later batch round";
        return nullptr;
    }
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) w_.R * history_len_;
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
    if (compact) {
        *compact = m_.slots() == 1 && m_.batch_rows() == 0 && !history_len_ &&
                   bk::try_sample_compact(logits_, rows, g_.n_vocab, sp, pick_, w_.xa,
                                          (size_t) w_.R * g_.n_embd * sizeof(float), st);
    }
    if (!compact || !*compact)
        bk::sample_tokens(active_logits(), rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5
