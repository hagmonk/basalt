// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry
// reads the next token's embedding and the model's final state there) and its chain of drafts after an anchor.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/capture_or_direct.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/draft_batch_collect.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// The MTP caches of positions pos0 .. pos0 + rows: row i reads the embedding of next[i] and the final state h[i].
bool Session::mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err) {
    const MtpWeights& mt = *m_.mtp();
    const int E = g_.n_embd;
    const bool chunk = &w != &w_;
    for (int r0 = 0; r0 < rows; r0 += w.R) {
        const int n = std::min(w.R, rows - r0);
        if (chunk) prompt_->stage(next + r0, n, pos0 + r0, stream_);
        else stage(w, next + r0, n, pos0 + r0);
        embed_rows(m_.embedding(), w.io, n, E, w.xr, stream_);
        mtp_concat(w.xr, h + (size_t) r0 * E, mt.enorm, mt.hnorm, g_.rms_eps, n, E, w.proj, stream_);   // proj: 2 E a row and more
        mx8(w, mt.eh, w.proj, n, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, n, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, n, w.io + w.R, true);
    }
    return check(err);
}

// A draft_batch settles its slots one after the other: each slot's MTP rows join one call instead of a call of their own
// (about ten small kernels each). The rows' states are copied now, before the slot's last-state copy overwrites h_last_.
bool Session::history_queue(int64_t pos0, int rows, const int32_t* next, const float* h) {
    BatchScratch& b = m_.batch();
    BatchScratch::History& q = b.hist;
    if (!q.on || q.rows + rows > q.cap || (int) q.items.size() >= bk::kWindowSegsMax) return false;
    const size_t E = (size_t) g_.n_embd;
    float* dst = b.dr.cat + (size_t) q.rows * E;
    cudaMemcpyAsync(dst, h, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    for (int i = 0; i < rows; ++i) {
        q.tok.push_back(next[i]);
        q.pos.push_back((int32_t) (pos0 + i));
    }
    q.items.push_back({this, q.rows, rows});
    q.rows += rows;
    return true;
}

// The queued slots' MTP cache rows in one pass over every row, each segment's keys to its own session's cache (the rows
// are what mtp_history makes of them alone, row by row).
bool Session::history_flush(std::string& err) {
    BatchScratch& b = m_.batch();
    BatchScratch::History& q = b.hist;
    if (q.items.empty()) return true;
    const MtpWeights& mt = *m_.mtp();
    Work& w = b.w;
    const int E = g_.n_embd, rows = q.rows;
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    int32_t* io = b.io_h + batch_io_slot_offset(slot, w.R);
    std::fill(io, io + (size_t) kHistoryIoPlanes * w.R, 0);
    std::copy(q.tok.begin(), q.tok.end(), io);
    std::copy(q.pos.begin(), q.pos.end(), io + w.R);
    cudaMemcpyAsync(w.io, io, (size_t) kHistoryIoPlanes * w.R * 4, cudaMemcpyHostToDevice, stream_);
    segs_.clear();
    for (const BatchScratch::History::Item& it : q.items) segs_.push_back({it.s, it.row0, it.rows, (int64_t) q.pos[(size_t) it.row0], 1});
    stage_row_kv(slot, true);   // the MTP block's row table for these rows: each row's own session's cache
    cudaEventRecord(b.stage_ev[slot], stream_);
    try {
        embed_rows(m_.embedding(), w.io, rows, E, w.xr, stream_);
        mtp_concat(w.xr, b.dr.cat, mt.enorm, mt.hnorm, g_.rms_eps, rows, E, w.proj, stream_);
        mx8(w, mt.eh, w.proj, rows, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, rows, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, rows, w.io + w.R, true, false, kMtpState);
    } catch (const std::exception& e) {
        segs_.clear();
        err = e.what();
        return false;
    }
    segs_.clear();
    q.items.clear(), q.tok.clear(), q.pos.clear();
    q.rows = 0;
    return check(err);
}

// The chain of `n` drafts of `rows` slots, a row each (the segments segs_ name, launches only), on the batch window's scratch:
// draft_chain's steps on the window kernels, each slot's attention on its own MTP cache.
void Session::draft_rows(int rows, int n, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    BatchScratch& b = m_.batch();
    Work& w = b.w;
    const int E = g_.n_embd, S = m_.batch_rows();
    const float eps = g_.rms_eps;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = b.dr.io + (size_t) j * S;
        const int32_t* tok = b.dr.io + (size_t) (kMaxDrafts + j) * S;
        int32_t* pick = b.dr.io + (size_t) (kMaxDrafts + 1 + j) * S;
        embed_rows(m_.embedding(), tok, rows, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? b.dr.hin : w.hn, mt.enorm, mt.hnorm, eps, rows, E, b.dr.cat, stream_);
        mx8(w, mt.eh, b.dr.cat, rows, b.dr.x);
        bk::rms_norm_rows(b.dr.x, mt.moe.norm, rows, E, eps, w.xr, stream_);
        // the routed experts read the block's input before its mixer: with a peer card the route goes first on this
        // stream and the card's own experts run beside the mixer and the shared expert on the side stream (hiding the
        // the routed experts read the block's input before its mixer: run them on the side stream beside attention and shared MLP
        const bool fork = m_.experts()->all_on_card() || (m_.experts()->off_card() && m_.experts()->peer());
        const bool fused_moe = !m_.tp_active() && fork && mt.moe.lat_up.mx8.w != nullptr && m_.experts()->all_on_card() &&
                               g_.n_latent == 768;
        const bool tp_side_done = m_.tp_side_reduce_on() && fork && m_.experts()->all_on_card();
        if (fork) {
            const bool route_first = !m_.experts()->all_on_card();
            const int32_t* ids = route_first ? moe_route(w, mt.moe, w.xr, rows, false) : nullptr;
            cudaEventRecord(fork_ev_, stream_);
            cudaStreamWaitEvent(side_, fork_ev_, 0);
            std::swap(stream_, side_);
            {
                const bk::PdlScope pdl(true, true);
                if (route_first) {
                    decode_own(w, mt.moe, rows, ids);
                    if (m_.tp_active())
                        latent_sum(w.ex_rows, w.rw, rows, g_.n_used, g_.n_latent, w.upd + (size_t) rows * E, stream_);
                } else if (fused_moe) {
                    const int32_t* fids = moe_route(w, mt.moe, w.xr, rows, false);
                    decode_own_fused(w, mt.moe, rows, fids, w.routed);
                } else if (tp_side_done) {
                    const int32_t* fids = moe_route(w, mt.moe, w.xr, rows, false);
                    decode_own_tp_sum(w, mt.moe, rows, fids, w.latn);
                    m_.tp_side_all_reduce_decode(w.latn, (size_t) rows * g_.n_latent, stream_);
                    bk::rms_norm_rows(w.latn, mt.moe.lat_norm, rows, g_.n_latent, eps, w.lat, stream_);
                    if (mt.moe.lat_up.mx8.w) {
                        bk::native_quantize_q8_1(w.lat, w.exq, g_.n_latent, rows, stream_);
                        bk::native_mxfp8_mmvq(mt.moe.lat_up.mx8.w, w.exq, w.routed, g_.n_latent, E, rows, stream_);
                    } else {
                        bf16(w, mt.moe.lat_up.w, E, g_.n_latent, w.lat, rows, w.routed, E);
                    }
                } else if (m_.tp_active()) {
                    const int32_t* fids = moe_route(w, mt.moe, w.xr, rows, false);
                    decode_own_tp_sum(w, mt.moe, rows, fids, w.upd + (size_t) rows * E);
                } else moe_start(w, mt.moe, w.xr, rows, false);
            }
            std::swap(stream_, side_);
            cudaEventRecord(join_ev_, side_);
        }
        bk::rms_norm_rows(b.dr.x, mt.attn_norm, rows, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, w.xa, rows, pos, keys, w.upd, false, kMtpState);
        if (m_.tp_active()) m_.tp_all_reduce_decode(w.upd, (size_t) rows * E, stream_);
        bk::add_rms_norm(b.dr.x, w.upd, nullptr, mt.ffn_norm, rows, E, eps, b.dr.res, w.xf, stream_);
        window_mlp(w, mt.moe.sh_up, mt.moe.sh_down, rows);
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
                    bk::rms_norm_rows(lat_sum, mt.moe.lat_norm, rows, g_.n_latent, eps, w.latn, stream_);
                    if (mt.moe.lat_up.mx8.w) {
                        bk::native_quantize_q8_1(w.latn, w.exq, g_.n_latent, rows, stream_);
                        bk::native_mxfp8_mmvq(mt.moe.lat_up.mx8.w, w.exq, w.routed, g_.n_latent, E, rows, stream_);
                    } else {
                        bf16(w, mt.moe.lat_up.w, E, g_.n_latent, w.latn, rows, w.routed, E);
                    }
                }
            } else {
                cudaStreamWaitEvent(stream_, join_ev_, 0);
                if (!fused_moe) moe_finish(w, mt.moe, rows, false, w.routed);
                else bk::pdl_state().plain = 1;
            }
        } else {
            moe(w, mt.moe, w.xr, rows, false, w.routed);
        }
        bk::add_rms_norm(w.routed, w.upd, b.dr.res, mt.norm, rows, E, eps, nullptr, w.hn, stream_);
        const Mx8& head = m_.draft_head();
        float* lp = b.dr.lp + (size_t) j * S * bk::kLogprobStride;   // a subset's probabilities side by side
        static const bool screen_multi = [] {
            if (const char* e = std::getenv("MISTRAL5_DRAFT_SCREEN_MULTI")) return e[0] != '0';
            int dev = 0, maj = 0, min = 0;
            return cudaGetDevice(&dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                   cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                   maj == 12 && min == 1;
        }();
        if (screen_multi && rows >= 1 && m_.head_screen() && m_.draft_map() && b.dr.screen &&
            bk::mx_screen_supported(E)) {
            bk::native_quantize_q8_1(w.hn, w.xq, E, rows, stream_);
            const auto* xq_base = static_cast<const uint8_t*>(w.xq);
            const size_t q8_row_bytes = bk::native_q8_1_bytes(E, 1);
            for (int r0 = 0; r0 < rows; r0 += 8) {
                const int slab = std::min(8, rows - r0);
                bk::mx_screen_top1_multi(m_.head_screen(), head.w, xq_base + (size_t) r0 * q8_row_bytes, E, head.rows,
                                         slab, m_.draft_map(), b.dr.screen, pick + r0, lp + r0, nullptr, stream_);
            }
            continue;
        }
        mx8(w, head, w.hn, rows, b.logits);
        if (m_.draft_map() && bk::sample_greedy_top_prob(b.logits, rows, (int) head.rows, m_.draft_map(), pick, lp, stream_))
            continue;
        if (m_.draft_map()) {
            // the fused pick cannot run on this device: its three steps unfused, as qwen4exp's slots do
            bk::sample_tokens(b.logits, rows, (int) head.rows, nullptr, 0, greedy, pick, stream_);
            bk::row_top_prob(b.logits, rows, (int) head.rows, pick, lp, stream_);
            bk::map_ids(pick, m_.draft_map(), rows, stream_);
            continue;
        }
        bk::sample_tokens(b.logits, rows, (int) head.rows, nullptr, 0, greedy, pick, stream_);
        bk::row_logprobs(b.logits, rows, (int) head.rows, pick, 0, lp, b.dr.lp_scr, stream_);
    }
}

std::vector<uint64_t> Session::draft_batch_key(int most) const {
    std::vector<uint64_t> key{(uint64_t) most};
    for (const Seg& sg : segs_) key.push_back(((uint64_t) sg.s->slot_id() << 40) | (uint64_t) sg.keys);
    return key;
}

model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                                   int count) {
    if (count <= 1 || !m_.mtp() || m_.batch_rows() < count) return model::ModelSession::draft_batch(peers, anchors, pos, n, count);
    BatchScratch& b = m_.batch();
    const int S = m_.batch_rows();
    std::vector<Session*> on;
    std::vector<int> at;   // the peers' indices
    int most = 0;
    {
        const int hist_cap = std::min(kHistoryRows, b.w.R);
        if (m_.tp_leader()) {
            TpHeader hh{};
            hh.op = (uint8_t) TpOp::HistoryBegin;
            hh.aux = (uint32_t) hist_cap;
            if (std::string herr; !m_.tp_send(hh, nullptr, 0, false, &herr))
                return {model::Status::Error, "mistral5 tp history_begin: " + herr};
        }
        // the slots' settles queue their MTP rows (history_queue); they run as one call once every slot is settled
        struct Collect {
            BatchScratch::History& q;
            Mistral5Model& model;
            bool tp_flushed = false;
            Collect(BatchScratch::History& h, Mistral5Model& m, int cap) : q(h), model(m) {
                q.on = true, q.cap = cap;
                q.items.clear(), q.tok.clear(), q.pos.clear();
                q.rows = 0;
            }
            ~Collect() {
                if (!tp_flushed && model.tp_leader()) {
                    TpHeader hf{};
                    hf.op = (uint8_t) TpOp::HistoryFlush;
                    hf.flags = 1u;
                    (void) model.tp_send(hf, nullptr, 0, false);
                }
                q.on = false;
                q.items.clear(), q.tok.clear(), q.pos.clear();
                q.rows = 0;
            }
        } collect(b.hist, m_, hist_cap);
        const model::Result r = collect_draft_batch<model::Result>(
            count,
            [&](int i) -> model::Result {
                Session* s = static_cast<Session*>(peers[i]);
                int k = std::min(n[i], 3);   // batched MTP stays capped at <=3 drafts per slot
                if (model::Result dr = s->draft_ready(pos[i], k); !dr.ok()) return dr;
                if (k == 0) return {};
                m_.draft_ctx(nullptr, 0, anchors[i], stream_);
                on.push_back(s), at.push_back(i);
                s->ds_.pending = k;
                most = std::max(most, k);
                return {};
            },
            [&](std::string& herr) {
                b.hist.on = false;
                collect.tp_flushed = true;
                if (m_.tp_leader()) {
                    TpHeader hf{};
                    hf.op = (uint8_t) TpOp::HistoryFlush;
                    hf.flags = 0u;
                    if (!m_.tp_send(hf, nullptr, 0, false, &herr)) return false;
                }
                return history_flush(herr);   // the settled slots' rows, also when a later slot failed
            },
            [&] {
                for (Session* s : on) s->ds_.pending = 0;
                on.clear(), at.clear();
            },
            [](const std::string& herr) {
                return model::Result{model::Status::Error, "mistral5: the drafter: " + herr};
            });
        if (!r.ok()) return r;
    }
    // a row of fewer drafts runs the chain's later steps too, its keys at positions its cells must back
    for (size_t r = 0; r < on.size();) {
        const int i = at[r];
        if (on[r]->ds_.pending == most || (pos[i] + most <= m_.context() && on[r]->ensured(pos[i] + most).ok())) {
            ++r;
            continue;
        }
        on[r]->ds_.pending = 0;
        on.erase(on.begin() + (std::ptrdiff_t) r), at.erase(at.begin() + (std::ptrdiff_t) r);
    }
    int64_t most_keys = 1;
    for (size_t r = 0; r < on.size(); ++r) {
        const int i = at[r];
        for (int j = 0; j < kMaxDrafts; ++j) b.dr.io_h[(size_t) j * S + r] = (int32_t) (pos[i] - 1 + j);
        b.dr.io_h[(size_t) kMaxDrafts * S + r] = anchors[i];
        cudaMemcpyAsync(b.dr.hin + r * (size_t) g_.n_embd, on[r]->h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        const int64_t sg_keys = on[r]->keys_of(pos[i] + most - 2);
        most_keys = std::max(most_keys, sg_keys);
        segs_.push_back({on[r], (int) r, 1, pos[i], sg_keys});
    }
    if (on.empty()) return {};
    const int rows = (int) on.size();
    std::string err;
    const auto fail = [&](const std::string& e) {
        segs_.clear();
        for (Session* s : on) s->ds_.pending = 0;
        return model::Result{model::Status::Error, "mistral5: the drafter: " + e};
    };
    cudaMemcpyAsync(b.dr.io, b.dr.io_h, (size_t) (kMaxDrafts + 1) * S * 4, cudaMemcpyHostToDevice, stream_);
    const int slot = (int) (b.stage_n++ % kStage);   // the MTP caches' row table, staged as a window's
    core::window_sync::host_sync(b.stage_ev[slot]);
    stage_row_kv(slot, true);
    cudaEventRecord(b.stage_ev[slot], stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) return fail(err);
    static const bool draft_batch_graph_on = [] {
        if (const char* e = std::getenv("MISTRAL5_DRAFT_BATCH_GRAPH")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    static const size_t max_dr_graphs = [] {
        if (const char* e = std::getenv("MISTRAL5_DRAFT_BATCH_GRAPHS")) {
            const int v = std::atoi(e);
            return v > 0 ? (size_t) v : (size_t) 0;
        }
        return (size_t) 64;
    }();
    const std::vector<uint64_t> dkey = draft_batch_key(most);
    TpGraphMode gmode = TpGraphMode::Direct;
    if (m_.tp_active() && draft_batch_graph_on && max_dr_graphs > 0 && m_.tp_graph_ok() && m_.experts()->all_on_card() && !adapted_) {
        const auto it = b.dr.graphs.find(dkey);
        if (it != b.dr.graphs.end()) gmode = TpGraphMode::Replay;
        else if (b.dr.seen.count(dkey) != 0) gmode = TpGraphMode::CaptureAndLaunch;
        else {   // slots come and go: a composition is captured once it comes back
            if (b.dr.seen.size() >= 1024) b.dr.seen.clear();
            b.dr.seen.insert(dkey);
        }
    }
    if (m_.tp_leader()) {
        std::vector<TpDraftBatchItem> items((size_t) rows);
        for (int r = 0; r < rows; ++r) {
            const int i = at[(size_t) r];
            items[(size_t) r] = TpDraftBatchItem{on[(size_t) r]->slot_id(), anchors[i], pos[i], segs_[(size_t) r].keys,
                                                 on[(size_t) r]->ds_.pending, 0};
        }
        TpHeader h{};
        h.op = (uint8_t) TpOp::DraftBatch;
        h.flags = (uint8_t) gmode;
        h.slot = (uint16_t) slot_id_;
        h.aux = (uint32_t) rows;
        h.pos = most_keys;
        h.key = (uint64_t) most;
        if (!m_.tp_send(h, items.data(), items.size() * sizeof(TpDraftBatchItem), false, &err)) return fail(err);
    }
    try {
        const bk::PdlScope pdl(true, true);
        m_.bump_batch_round_gen();
        if (gmode == TpGraphMode::Replay) {
            auto it = b.dr.graphs.find(dkey);
            b.dr.graph_lru.splice(b.dr.graph_lru.begin(), b.dr.graph_lru, it->second.second);
            if (!it->second.first.launch(stream_, err)) return fail(err);
        } else if (gmode == TpGraphMode::CaptureAndLaunch) {
            if (max_dr_graphs > 0 && b.dr.graphs.size() >= max_dr_graphs && !b.dr.graph_lru.empty()) {
                const std::vector<uint64_t> victim = b.dr.graph_lru.back();
                b.dr.graph_lru.pop_back();
                b.dr.graphs.erase(victim);
            }
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return fail(err);
            draft_rows(rows, most, most_keys);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return fail(err);
            b.dr.graph_lru.push_front(dkey);
            b.dr.graphs.emplace(dkey, std::make_pair(std::move(gr), b.dr.graph_lru.begin()));
        } else {
            draft_rows(rows, most, most_keys);
        }
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    segs_.clear();
    for (int r = 0; r < rows; ++r) {   // each slot's picks and their log probabilities, read by its draft_end
        Drafts& d = on[(size_t) r]->ds_;
        cudaMemcpy2DAsync(d.io_h + kMaxDrafts + 1, 4, b.dr.io + (size_t) (kMaxDrafts + 1) * S + r, (size_t) S * 4, 4,
                          (size_t) d.pending, cudaMemcpyDeviceToHost, stream_);
        cudaMemcpy2DAsync(d.lp_h, bk::kLogprobStride * 4, b.dr.lp + (size_t) r * (m_.draft_map() ? 1 : bk::kLogprobStride),
                          (size_t) S * bk::kLogprobStride * 4, bk::kLogprobStride * 4, (size_t) d.pending, cudaMemcpyDeviceToHost,
                          stream_);
    }
    return {};
}

// `n` drafts in a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state (the
// model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_step(int j, int64_t keys) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = ds_.io + j;
    const int32_t* tok = ds_.io + kMaxDrafts + j;
    embed_rows(m_.embedding(), tok, 1, E, w.xa, stream_);
    mtp_concat(w.xa, j == 0 ? ds_.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds_.cat, stream_);
    mx8(w, mt.eh, ds_.cat, 1, ds_.x);
    bk::rms_norm_rows(ds_.x, mt.moe.norm, 1, E, eps, w.xr, stream_);
    const bool ring = j == 0 && m_.experts()->draft_ram_step0();
    const bool fused_moe = !m_.tp_active() && mt.moe.lat_up.mx8.w != nullptr && m_.experts()->all_on_card() && g_.n_latent == 768;
    const bool tp_side_done = m_.tp_side_reduce_on() && m_.experts()->all_on_card();
    cudaEventRecord(fork_ev_, stream_);
    cudaStreamWaitEvent(side_, fork_ev_, 0);
    std::swap(stream_, side_);
    if (fused_moe) {
        const bk::PdlScope pdl(true, true);
        const int32_t* fids = moe_route(w, mt.moe, w.xr, 1, ring);
        decode_own_fused(w, mt.moe, 1, fids, w.routed);
    } else if (tp_side_done) {
        const bk::PdlScope pdl(true, true);
        const int32_t* fids = moe_route(w, mt.moe, w.xr, 1, ring);
        decode_own_tp_sum(w, mt.moe, 1, fids, w.latn);
        m_.tp_side_all_reduce_decode(w.latn, (size_t) g_.n_latent, stream_);
        bk::rms_norm_rows(w.latn, mt.moe.lat_norm, 1, g_.n_latent, eps, w.lat, stream_);
        if (mt.moe.lat_up.mx8.w) {
            bk::native_quantize_q8_1(w.lat, w.exq, g_.n_latent, 1, stream_);
            bk::native_mxfp8_mmvq(mt.moe.lat_up.mx8.w, w.exq, w.routed, g_.n_latent, E, 1, stream_);
        } else {
            bf16(w, mt.moe.lat_up.w, E, g_.n_latent, w.lat, 1, w.routed, E);
        }
    } else if (m_.tp_active() && m_.experts()->all_on_card()) {
        const bk::PdlScope pdl(true, true);
        const int32_t* fids = moe_route(w, mt.moe, w.xr, 1, ring);
        decode_own_tp_sum(w, mt.moe, 1, fids, w.upd + (size_t) E);
    } else {
        moe_start(w, mt.moe, w.xr, 1, ring);
        if (m_.tp_active()) {
            if (ring && m_.experts()->off_card()) m_.experts()->merge(mt.moe.layer, 1, w.ex_rows, stream_, nullptr, 0);
            latent_sum(w.ex_rows, w.rw, 1, g_.n_used, g_.n_latent, w.upd + (size_t) E, stream_);
        }
    }
    std::swap(stream_, side_);
    cudaEventRecord(join_ev_, side_);
    bk::rms_norm_rows(ds_.x, mt.attn_norm, 1, E, eps, w.xa, stream_);
    sdsa(w, mt.sdsa, mtp_cache_, w.xa, 1, pos, keys, w.upd);
    if (m_.tp_active()) m_.tp_all_reduce_decode(w.upd, (size_t) E, stream_);
    bk::add_rms_norm(ds_.x, w.upd, nullptr, mt.ffn_norm, 1, E, eps, ds_.res, w.xf, stream_);
    window_mlp(w, mt.moe.sh_up, mt.moe.sh_down, 1);
    if (m_.tp_active()) {
        if (tp_side_done) {
            m_.tp_all_reduce_decode(w.upd, (size_t) E, stream_);
            cudaStreamWaitEvent(stream_, join_ev_, 0);
            bk::pdl_state().plain = 1;
        } else {
            cudaStreamWaitEvent(stream_, join_ev_, 0);
            float* lat_sum = w.upd + (size_t) E;
            m_.tp_all_reduce_decode(w.upd, (size_t) (E + g_.n_latent), stream_);
            bk::rms_norm_rows(lat_sum, mt.moe.lat_norm, 1, g_.n_latent, eps, w.latn, stream_);
            if (mt.moe.lat_up.mx8.w) {
                bk::native_quantize_q8_1(w.latn, w.exq, g_.n_latent, 1, stream_);
                bk::native_mxfp8_mmvq(mt.moe.lat_up.mx8.w, w.exq, w.routed, g_.n_latent, E, 1, stream_);
            } else {
                bf16(w, mt.moe.lat_up.w, E, g_.n_latent, w.latn, 1, w.routed, E);
            }
        }
    } else {
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        if (!fused_moe) moe_finish(w, mt.moe, 1, ring, w.routed);
        else bk::pdl_state().plain = 1;
    }
    bk::add_rms_norm(w.routed, w.upd, ds_.res, mt.norm, 1, E, eps, nullptr, w.hn, stream_);
    const Mx8& head = m_.draft_head();
    float* lp = ds_.lp + (size_t) j * bk::kLogprobStride;
    bk::native_quantize_q8_1(w.hn, w.xq, E, 1, stream_);
    bk::mx_screen_top1(m_.head_screen(), head.w, w.xq, E, head.rows, m_.draft_map(), ds_.screen, ds_.io + kMaxDrafts + 1 + j,
                       m_.draft_map() ? lp : nullptr, m_.draft_map() ? nullptr : lp, stream_);
}

void Session::draft_chain(int n, int64_t keys) {
    for (int j = 0; j < n; ++j) draft_step(j, keys);
}

model::Result Session::draft_ready(int64_t pos, int& n) {
    ds_.pending = 0;
    ds_.tail_n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    n = std::min({n, m_.drafts(), kMaxDrafts});
    if (n < 1 || pos < 1 || pos + n > m_.context() || !ensured(pos + n).ok()) {   // unbacked: no drafts
        n = 0;
        return {};
    }
    std::string err;
    if (!prompt_end(err, /*defer_peer=*/true)) return {model::Status::Error, "mistral5: " + err};
    if (stale_ || !settle(pos, err) || mtp_next_ != pos - 1) n = 0;   // the next window reports what is wrong; no state for
    return {};                                                        // the row before the anchor
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    if (m_.tp2()) return draft_begin_tp2(anchor, pos, n);
    if (model::Result r = draft_ready(pos, n); !r.ok() || n == 0) return r;
    std::string err;
    const int base_n = std::min(n, 3);
    ds_.pos = pos;
    ds_.tail_n = (base_n == 3 && m_.drafts() > 3 && w_.R > 4) ? std::min(m_.drafts(), kMaxDrafts) : 0;
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    m_.draft_ctx(nullptr, 0, anchor, stream_);
    cudaMemcpyAsync(ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(ds_.hin, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) return {model::Status::Error, "mistral5: the drafter: " + err};
    const int64_t keys = keys_of(pos + base_n - 2);
    const uint64_t key = draft_graph_key(keys, base_n, m_.experts()->draft_ram_step0(), m_.experts()->off_card());
    TpGraphMode gmode = TpGraphMode::Direct;
    if (m_.tp_graph_ok()) {
        if (ds_.graphs.find(key) != ds_.graphs.end()) gmode = TpGraphMode::Replay;
        else if (ds_.direct.insert(key).second || ds_nocapture_.count(key) != 0) gmode = TpGraphMode::Direct;
        else gmode = TpGraphMode::CaptureAndLaunch;
    }
    if (m_.tp_leader()) {
        TpHeader h{};
        h.op = (uint8_t) TpOp::DraftBegin;
        h.flags = (uint8_t) gmode;
        h.slot = (uint16_t) slot_id_;
        h.aux = (uint32_t) base_n;
        h.pos = pos;
        h.key = key;
        if (!m_.tp_send(h, &anchor, sizeof(anchor), false, &err))
            return {model::Status::Error, "mistral5: the drafter: " + err};
    }
    try {
        const bk::PdlScope pdl(true, true);
        if (gmode == TpGraphMode::Replay) {
            if (!ds_.graphs.find(key)->second.launch(stream_, err))
                return {model::Status::Error, "mistral5: the drafter: " + err};
        } else if (gmode == TpGraphMode::Direct) {
            draft_chain(base_n, keys);
        } else {
            bool stale_bucket = false;
            for (const auto& kv : ds_.graphs)
                if (draft_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
            if (stale_bucket) {
                if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
                evict_graphs(keys);
            }
            core::CapturedGraph gr;
            if (m_.tp_active()) {
                if (!gr.begin(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
                draft_chain(base_n, keys);
                if (!gr.end(stream_, err) || !gr.launch(stream_, err))
                    return {model::Status::Error, "mistral5: the drafter: " + err};
                ds_.graphs.emplace(key, std::move(gr));
            } else {
                const core::CaptureRun ran = core::capture_or_direct(gr, stream_, [&] { draft_chain(base_n, keys); },
                                                                     [&](std::string& e) { return core::capture_dropped(stream_, e); }, err);
                if (ran == core::CaptureRun::Failed) return {model::Status::Error, "mistral5: the drafter: " + err};
                if (ran == core::CaptureRun::Captured) ds_.graphs.emplace(key, std::move(gr));
                else ds_nocapture_.insert(key);
            }
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("mistral5: the drafter: ") + e.what()};
    }
    cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1, ds_.io + kMaxDrafts + 1, (size_t) base_n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) base_n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    ds_.pending = base_n;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (m_.tp2()) return draft_end_tp2(ids, conf, max_n, n);
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    std::string err;
    if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
        const float v = ds_.lp_h[(size_t) i * bk::kLogprobStride];
        conf[i] = m_.draft_map() ? v : std::exp(v);   // a subset's probability, else a log probability
    }
    const int tail_cap = std::min(ds_.tail_n, max_n);
    ds_.pending = 0;
    ds_.tail_n = 0;
    if (n == 3 && tail_cap >= 4) {
        static const float t5_thresh = [] {
            const char* e = std::getenv("MISTRAL5_T5_THRESH");
            return e ? (float) std::atof(e) : 0.95f;
        }();
        static const float step_thresh = [] {
            const char* e = std::getenv("MISTRAL5_T5_STEP_THRESH");
            return e ? (float) std::atof(e) : 0.95f;
        }();
        float joint = conf[0] * conf[1] * conf[2];
        for (int j = 3; j < tail_cap && joint >= t5_thresh && conf[j - 1] >= step_thresh; ++j) {
            if (ds_.pos + j + 1 > m_.context() || !ensured(ds_.pos + j + 1).ok()) break;
            const int64_t keys = keys_of(ds_.pos + j - 1);
            const uint64_t key = draft_graph_key(keys, 0x80 | j, m_.experts()->draft_ram_step0(), m_.experts()->off_card());
            TpGraphMode gmode = TpGraphMode::Direct;
            if (m_.tp_graph_ok()) {
                if (ds_.graphs.find(key) != ds_.graphs.end()) gmode = TpGraphMode::Replay;
                else if (ds_.direct.insert(key).second || ds_nocapture_.count(key) != 0) gmode = TpGraphMode::Direct;
                else gmode = TpGraphMode::CaptureAndLaunch;
            }
            if (m_.tp_leader()) {
                TpHeader h{};
                h.op = (uint8_t) TpOp::DraftTail;
                h.flags = (uint8_t) gmode;
                h.slot = (uint16_t) slot_id_;
                h.aux = (uint32_t) j;
                h.pos = keys;
                h.key = key;
                if (!m_.tp_send(h, nullptr, 0, false, &err))
                    return {model::Status::Error, "mistral5: the drafter: " + err};
            }
            try {
                const bk::PdlScope pdl(true, true);
                if (gmode == TpGraphMode::Replay) {
                    if (!ds_.graphs.find(key)->second.launch(stream_, err))
                        return {model::Status::Error, "mistral5: the drafter: " + err};
                } else if (gmode == TpGraphMode::Direct) {
                    draft_step(j, keys);
                } else {
                    core::CapturedGraph gr;
                    if (m_.tp_active()) {
                        if (!gr.begin(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
                        draft_step(j, keys);
                        if (!gr.end(stream_, err) || !gr.launch(stream_, err))
                            return {model::Status::Error, "mistral5: the drafter: " + err};
                        ds_.graphs.emplace(key, std::move(gr));
                    } else {
                        const core::CaptureRun ran = core::capture_or_direct(gr, stream_, [&] { draft_step(j, keys); },
                                                                             [&](std::string& e) { return core::capture_dropped(stream_, e); }, err);
                        if (ran == core::CaptureRun::Failed) return {model::Status::Error, "mistral5: the drafter: " + err};
                        if (ran == core::CaptureRun::Captured) ds_.graphs.emplace(key, std::move(gr));
                        else ds_nocapture_.insert(key);
                    }
                }
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("mistral5: the drafter: ") + e.what()};
            }
            cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1 + j, ds_.io + kMaxDrafts + 1 + j, 4, cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(ds_.lp_h + (size_t) j * bk::kLogprobStride, ds_.lp + (size_t) j * bk::kLogprobStride,
                            bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
            if (cudaStreamSynchronize(stream_) != cudaSuccess)
                return {model::Status::Error, "mistral5: the drafter failed"};
            if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            ids[j] = ds_.io_h[kMaxDrafts + 1 + j];
            const float v = ds_.lp_h[(size_t) j * bk::kLogprobStride];
            conf[j] = m_.draft_map() ? v : std::exp(v);
            n = j + 1;
            joint *= conf[j];
        }
    }
    return {};
}

}  // namespace basalt::models::mistral5
