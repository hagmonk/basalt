// src/models/mistral5/session_batch.cpp - a Mistral 5 session's hooks for the batch driver (model/batch_driver.hpp): the
// running slots' windows as one forward on the shared batch scratch. The products, the router, the latent projections and
// the experts run once over every row (each row bitwise what it is in its own window: the window kernels' columns do not
// depend on each other); each segment's DeltaProduct recurrence and sparse attention run on its own session's state and
// caches (session_forward.cpp, segs_). Every session runs on the model's one stream.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/cuda_fatal.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler_compact.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>

namespace bk = basalt::kernels;

namespace basalt::models::mistral5 {

model::BatchShared& Session::batch_shared() { return m_.batch().shared; }

bool Session::batch_captured() const {
    static const bool on = [] {
        if (const char* e = std::getenv("MISTRAL5_BATCH_GRAPH")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    // On TP=2, lockstep graph capture/replay is coordinated inside batch_forward()/tp_batch_decode().
    return on && !m_.tp_active() && batch_capture_ok_ && !adapted_ && m_.experts()->all_on_card();
}

// The session's last window settled and its prompt's room back, as a window of its own starts.
bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (m_.tp2()) {   // a tensor pair runs one slot: its windows are the session's own (decode_window)
        err = "--gpu-mode tensor runs no batch windows";
        return false;
    }
    if (stale_ && r.pos > 0) {
        err = "a failed read left the conversation's state unknown: start it over";
        return false;
    }
    bool refused = false;
    if (!ensure(r.pos + r.n_tokens, refused, err)) return false;   // a refusal leaves the state as it was
    if (!prompt_end(err)) return false;
    stale_ = true;   // until the window is in (batch_end)
    cells_valid_ = std::min(cells_valid_, r.pos);
    if (!settle(r.pos, err)) return false;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    return true;
}

// On the leader: the experts' tables follow the last window's choices, the segments and their keys' bounds (the graph's
// launches depend on them), every row's token and position to the card.
int Session::batch_capacity() const {
    if (m_.slots() <= 1 || m_.tp2() || !m_.experts()->all_on_card()) return m_.batch_rows();
    return std::max(m_.batch_rows(), kGridRows);
}

int Session::prompt_fold_window() const {
    static const int fw = [] {
        if (const char* e = std::getenv("MISTRAL5_BATCH_PROMPT_FOLD")) {
            const int v = std::atoi(e);
            return v <= 0 ? kRows : (v == 1 ? 256 : v);
        }
        int d = 0, maj = 0, min = 0;
        const bool is_sm121 = cudaGetDevice(&d) == cudaSuccess &&
                              cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                              cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                              maj == 12 && min == 1;
        return is_sm121 ? 8192 : kRows;
    }();
    return (fw > kRows && m_.slots() > 1 && !m_.tp2() && !m_.adapters() && m_.experts()->all_on_card()) ? fw : kRows;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    m_.bump_batch_round_gen();
    for (const int32_t t : v.w.tokens)
        if (t < 0 || t >= g_.n_vocab) {
            err = "token " + std::to_string(t) + " is out of the vocabulary";
            return false;
        }
    BatchScratch& b = m_.batch();
    batch_prompt_ = v.w.rows > b.w.R;
    batch_capture_ok_ = false;
    batch_vhead_ = 0;
    if (batch_prompt_) {
        if (!prompt_) {
            err = "batched prompt requires PromptPath";
            return false;
        }
        bool windows = false;
        if (!prompt_->begin(stream_, v.w.rows, windows, err)) return false;
        if (windows) {
            err = "out of device memory for batched prompt";
            return false;
        }
        segs_.clear();
        any_head_ = false;
        for (int i = 0; i < v.n; ++i) {
            Session* s = static_cast<Session*>(v.ss[i]);
            const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
            if (!s->settle(sg.pos0, err)) return false;
            const int64_t keys = s->keys_of(sg.pos0 + sg.rows - 1);
            segs_.push_back({s, sg.row0, sg.rows, sg.pos0, keys});
            any_head_ = any_head_ || v.head[i] > 0;
        }
        prompt_->stage_batch(v.w.tokens.data(), v.w.positions.data(), v.w.rows, stream_);
        return check(err);
    }
    if (v.w.rows > b.w.R) {
        err = "a batch window of " + std::to_string(v.w.rows) + " rows (at most " + std::to_string(b.w.R) + ")";
        return false;
    }
    if (!m_.experts()->begin_window(stream_, err) || !m_.experts()->launch_peers(v.w.rows, err)) return false;
    segs_.clear();
    any_head_ = false;
    bool all_uniform = true;
    int max_seg_rows = 0;
    const int rows0 = v.n > 0 ? v.w.segs[0].rows : 0;
    bool all_vhead_greedy = true;
    bool all_vhead_safe = true;
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const int64_t keys = s->keys_of(sg.pos0 + sg.rows - 1);
        segs_.push_back({s, sg.row0, sg.rows, sg.pos0, keys});
        key.push_back((uint64_t) keys);
        any_head_ = any_head_ || v.head[i] > 0;
        all_uniform = all_uniform && sg.rows == rows0;
        max_seg_rows = std::max(max_seg_rows, sg.rows);
        if (v.head[i] > 0) {
            const model::DecodeRequest& r = v.reqs[i];
            const bool no_mod = s->draws_.bias() == nullptr &&
                                (r.sampling == nullptr ||
                                 (r.sampling->logit_bias == nullptr && r.sampling->allow_mask == nullptr &&
                                  r.sampling->top_ids == nullptr &&
                                  (r.sampling->penalty_last_n == 0 ||
                                   (r.sampling->penalty_repeat == 1.0f && r.sampling->penalty_freq == 0.0f &&
                                    r.sampling->penalty_present == 0.0f))));
            const bool greedy_only = !r.logits && no_mod && (r.history == nullptr || r.history_len == 0) &&
                                     (r.sampling == nullptr ||
                                      ((r.sampling->greedy || r.sampling->temperature <= 0.0f) &&
                                       r.sampling->think_temperature <= 0.0f));
            const bool safe = greedy_only ||
                              (!r.logits && no_mod && r.sampling != nullptr &&
                               r.sampling->top_k > 0 && r.sampling->top_k <= bk::kSamplerNarrowMax);
            all_vhead_greedy = all_vhead_greedy && greedy_only;
            all_vhead_safe = all_vhead_safe && safe;
        }
    }
    batch_capture_ok_ = m_.tp_active() ? (max_seg_rows >= 1 && max_seg_rows <= 4)
                                       : (all_uniform && (rows0 == 1 || rows0 == 2));
    const bool can_vh = any_head_ && m_.vproxy() && m_.vhead_scratch() &&
                        bk::mx_vhead_supported(g_.n_embd, (int) m_.head().rows, v.w.rows);
    batch_vhead_ = (can_vh && all_vhead_greedy) ? 1 : ((can_vh && all_vhead_safe && !m_.head_sharded()) ? 2 : 0);
    append_batch_graph_key(key, any_head_, m_.experts()->all_on_card());
    key.push_back((uint64_t) batch_vhead_);
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    int32_t* io = b.io_h + batch_io_slot_offset(slot, b.w.R);
    std::fill(io, io + 2 * b.w.R, 0);
    std::copy(v.w.tokens.begin(), v.w.tokens.end(), io);
    std::copy(v.w.positions.begin(), v.w.positions.end(), io + b.w.R);
    adapted_ = adapter_ >= 0;   // (a batch's rows are all the base model's or all adapters')
    for (const Seg& sg : segs_)
        if (adapted_) std::fill_n(io + 2 * b.w.R + sg.row0, sg.rows, sg.s->adapter_);
    cudaMemcpyAsync(b.w.io, io, (size_t) (adapted_ ? 3 : 2) * b.w.R * 4, cudaMemcpyHostToDevice, stream_);
    stage_row_kv(slot, false);
    cudaEventRecord(b.stage_ev[slot], stream_);
    return check(err);
}

// The row tables of the segments (staging `slot`): every sparse attention layer's cache of each row, and with `mtp` the
// MTP block's.
void Session::stage_row_kv(int slot, bool mtp) {
    BatchScratch& b = m_.batch();
    const int L = g_.sdsa_layers() + 1;
    const uint8_t** h = b.row_kv_h + (size_t) slot * L * kBatchCap;
    for (const Seg& sg : segs_)
        for (int r = sg.row0; r < sg.row0 + sg.rows; ++r) {
            if (mtp) h[(size_t) (L - 1) * kBatchCap + r] = sg.s->mtp_cache_.kv;
            else
                for (int l = 0; l + 1 < L; ++l) h[(size_t) l * kBatchCap + r] = sg.s->caches_[(size_t) l].kv;
        }
    const size_t first = mtp ? (size_t) (L - 1) * kBatchCap : 0, n = mtp ? kBatchCap : (size_t) (L - 1) * kBatchCap;
    cudaMemcpyAsync(b.row_kv + first, h + first, n * sizeof(void*), cudaMemcpyHostToDevice, stream_);
    if (mtp) return;
    GdpSeg* gs = b.gseg_h + (size_t) slot * basalt::kernels::kWindowSegsMax;
    uint8_t* seg_of = b.seg_of_h + (size_t) slot * kBatchCap;
    float** tap_row = b.tap_row_h + (size_t) slot * kBatchCap;
    int end = 0;
    for (size_t i = 0; i < segs_.size(); ++i) {
        const Session& t = *segs_[i].s;
        // a one-row segment cannot be rolled back (the next call keeps its row), so its scan updates the kept state in place
        gs[i] = GdpSeg{t.gconv_, t.rec_in_, t.rec_conv_, t.rec_ab_, t.gs_, segs_[i].rows == 1 ? t.gs_ : t.gs_win_, segs_[i].row0,
                       segs_[i].rows};
        for (int r = 0; r < segs_[i].rows; ++r) {
            const int wr = segs_[i].row0 + r;
            seg_of[wr] = (uint8_t) i;
            tap_row[wr] = t.tap_ + (size_t) r * g_.n_embd;
        }
        end = std::max(end, segs_[i].row0 + segs_[i].rows);
    }
    cudaMemcpyAsync(b.gseg, gs, segs_.size() * sizeof(GdpSeg), cudaMemcpyHostToDevice, stream_);
    if (end > 0) {
        cudaMemcpyAsync(b.seg_of, seg_of, (size_t) end, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(b.tap_row, tap_row, (size_t) end * sizeof(float*), cudaMemcpyHostToDevice, stream_);
    }
}

// On the leader: every row through the blocks (launches only), each segment's state its own session's.
bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    const auto send_tp_batch = [&](TpOp op, int64_t pos_meta, uint8_t flags = 0) -> bool {
        if (!m_.tp_leader()) return true;
        const size_t nseg = segs_.size();
        const size_t seg_b = nseg * sizeof(TpBatchSeg);
        const size_t tok_b = (size_t) v.w.rows * sizeof(int32_t);
        std::vector<uint8_t> payload(seg_b + 2 * tok_b);
        auto* ps = reinterpret_cast<TpBatchSeg*>(payload.data());
        for (size_t i = 0; i < nseg; ++i)
            ps[i] = TpBatchSeg{segs_[i].s->slot_id(), segs_[i].row0, segs_[i].rows,
                               i < (size_t) v.n ? v.head[i] : 0, segs_[i].pos, segs_[i].keys};
        std::memcpy(payload.data() + seg_b, v.w.tokens.data(), tok_b);
        std::memcpy(payload.data() + seg_b + tok_b, v.w.positions.data(), tok_b);
        TpHeader h{};
        h.op = (uint8_t) op;
        h.flags = flags;
        h.slot = (uint16_t) slot_id_;
        h.aux = (uint32_t) v.w.rows;
        h.pos = pos_meta;
        h.key = (uint64_t) nseg;
        return m_.tp_send(h, payload.data(), payload.size(), false, &err);
    };
    if (batch_prompt_) {
        if (!send_tp_batch(TpOp::BatchPrompt, (int64_t) prompt_->chunk_rows())) return false;
        Work& w = prompt_->work();
        try {
            const int E = g_.n_embd;
            const bool bf16_s = m_.prefill_lt() && E == 3072 && !m_.adapters() && v.w.rows >= 512;
            if (bf16_s) embed_streams_bf16(m_.embedding(), w.io, v.w.rows, E, reinterpret_cast<uint16_t*>(w.streams), stream_);
            else embed_streams(m_.embedding(), w.io, v.w.rows, E, w.streams, stream_);
            prompt_->start(stream_);
            body(w, v.w.rows, 0, 0, false, -1, 0, 0, {}, bf16_s);
            for (int i = 0; i < v.n; ++i) {
                const int h = v.head[i];
                if (h <= 0) continue;
                Session* s = static_cast<Session*>(v.ss[i]);
                const Seg& sg = segs_[(size_t) i];
                const float* hx = w.hn + (size_t) (sg.row0 + sg.rows - h) * E;
                run_head(m_.batch().w, hx, h, s->logits_, 0);
            }
            if (m_.mtp()) {
                // Save w.hn into disjoint w.routed before mtp_history (w.hn aliases w.proj when share==true)
                // and clear leader's segs_ so s1->sdsa_keys() treats it as solo.
                cudaMemcpyAsync(w.routed, w.hn, (size_t) v.w.rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
                auto saved_segs = std::move(segs_);
                segs_.clear();
                batch_prompt_ = false;
                bool mtp_ok = true;
                for (int i = 0; i < v.n; ++i) {
                    Session* s = static_cast<Session*>(v.ss[i]);
                    const Seg& sg = saved_segs[(size_t) i];
                    if (sg.rows <= 0) continue;
                    const model::DecodeRequest& req = v.reqs[i];
                    if (sg.pos > 0 && s->mtp_next_ == sg.pos - 1) {
                        cudaMemcpyAsync(s->ds_.w.hn, s->h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                        if (!s->mtp_history(s->w_, sg.pos - 1, 1, req.tokens, s->ds_.w.hn, err)) { mtp_ok = false; break; }
                    }
                    if (sg.rows > 1 && !s->mtp_history(w, sg.pos, sg.rows - 1, req.tokens + 1, w.routed + (size_t) sg.row0 * E, err)) {
                        mtp_ok = false;
                        break;
                    }
                    cudaMemcpyAsync(s->h_last_, w.routed + (size_t) (sg.row0 + sg.rows - 1) * E, (size_t) E * 4,
                                    cudaMemcpyDeviceToDevice, stream_);
                    s->mtp_next_ = sg.pos + sg.rows - 1;
                }
                segs_ = std::move(saved_segs);
                batch_prompt_ = true;
                if (!mtp_ok) return false;
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return check(err);
    }
    BatchScratch& b = m_.batch();
    Work& w = b.w;
    if (!m_.tp_active()) {
        try {
            const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
            embed_streams(m_.embedding(), w.io, v.w.rows, g_.n_embd, w.streams, stream_);
            body(w, v.w.rows, any_head_ ? v.w.rows : 0, 0, true, -1, batch_vhead_);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return check(err);
    }
    TpGraphMode gmode = TpGraphMode::Direct;
    uint64_t gid = 0;
    static const bool tp_batch_graph_on = [] {
        if (const char* e = std::getenv("MISTRAL5_BATCH_GRAPH")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    static const size_t max_tp_graphs = [] {
        if (const char* e = std::getenv("MISTRAL5_TP_BATCH_GRAPHS")) {
            const int v = std::atoi(e);
            return v > 0 ? (size_t) v : (size_t) 0;
        }
        return (size_t) 128;
    }();
    std::vector<uint64_t> capture_key;
    if (tp_batch_graph_on && max_tp_graphs > 0 && m_.tp_graph_ok() && batch_capture_ok_ && !adapted_ &&
        m_.experts()->all_on_card()) {
        constexpr size_t kMaxTpSeen = 512;
        std::vector<uint64_t> gkey;
        gkey.reserve(2 + segs_.size() * 4);
        gkey.push_back((uint64_t) v.w.rows);
        gkey.push_back(any_head_ ? (uint64_t) (1 + batch_vhead_) : 0u);
        for (const Seg& sg : segs_) {
            gkey.push_back((uint64_t) sg.s->slot_id());
            gkey.push_back((uint64_t) sg.row0);
            gkey.push_back((uint64_t) sg.rows);
            gkey.push_back((uint64_t) sg.keys);
        }
        if (const auto it = b.tp_graph_ids.find(gkey); it != b.tp_graph_ids.end()) {
            b.tp_graph_lru.splice(b.tp_graph_lru.begin(), b.tp_graph_lru, it->second.second);
            gmode = TpGraphMode::Replay;
            gid = it->second.first;
        } else if (const auto sit = b.tp_seen.find(gkey); sit == b.tp_seen.end()) {
            if (b.tp_seen.size() >= kMaxTpSeen && !b.tp_seen_lru.empty()) {
                b.tp_seen.erase(b.tp_seen_lru.back());
                b.tp_seen_lru.pop_back();
            }
            b.tp_seen_lru.push_front(gkey);
            b.tp_seen.emplace(std::move(gkey), b.tp_seen_lru.begin());
            gmode = TpGraphMode::Direct;
        } else {
            b.tp_seen_lru.splice(b.tp_seen_lru.begin(), b.tp_seen_lru, sit->second);
            gmode = TpGraphMode::CaptureAndLaunch;
            if (b.tp_graph_ids.size() < max_tp_graphs) {
                gid = b.next_tp_graph_id++;
            } else {
                const std::vector<uint64_t> victim = std::move(b.tp_graph_lru.back());
                b.tp_graph_lru.pop_back();
                const auto vit = b.tp_graph_ids.find(victim);
                gid = vit->second.first;
                b.tp_graph_ids.erase(vit);
                if (const auto vs = b.tp_seen.find(victim); vs != b.tp_seen.end()) {
                    b.tp_seen_lru.erase(vs->second);
                    b.tp_seen.erase(vs);
                }
            }
            capture_key = std::move(gkey);
        }
    }
    const uint8_t bflags = (uint8_t) (((uint8_t) gmode & 0x03u) | (any_head_ ? 0x04u : 0u) |
                                      (((uint8_t) batch_vhead_ & 0x03u) << 3));
    if (!send_tp_batch(TpOp::BatchDecode, (int64_t) gid, bflags)) return false;
    try {
        const bk::PdlScope pdl(true, true);
        if (gmode == TpGraphMode::Replay) {
            if (!b.tp_graphs.at(gid).launch(stream_, err)) return false;
        } else if (gmode == TpGraphMode::Direct) {
            embed_streams(m_.embedding(), w.io, v.w.rows, g_.n_embd, w.streams, stream_);
            body(w, v.w.rows, any_head_ ? v.w.rows : 0, 0, true, -1, batch_vhead_);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) {
                b.tp_graphs.erase(gid);
                return false;
            }
            struct CaptureFlagScope {
                bool& f;
                explicit CaptureFlagScope(bool& ref) : f(ref) { f = true; }
                ~CaptureFlagScope() { f = false; }
            } cap_scope{b.tp_capturing};
            embed_streams(m_.embedding(), w.io, v.w.rows, g_.n_embd, w.streams, stream_);
            body(w, v.w.rows, any_head_ ? v.w.rows : 0, 0, true, -1, batch_vhead_);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) {
                b.tp_graphs.erase(gid);
                return false;
            }
            b.tp_graphs.insert_or_assign(gid, std::move(gr));
            b.tp_graph_lru.push_front(capture_key);
            b.tp_graph_ids.emplace(std::move(capture_key), std::make_pair(gid, b.tp_graph_lru.begin()));
        }
    } catch (const std::exception& e) {
        if (gmode == TpGraphMode::CaptureAndLaunch) b.tp_graphs.erase(gid);
        err = e.what();
        return false;
    }
    return check(err);
}

// Session i's rows back: its head rows' logits, its window's record (settled by its next call), its history.
void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const bool bp = static_cast<Session*>(v.ss[0])->batch_prompt_;
    if (bp) {
        hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
        hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
        win_pos_ = r.pos + r.n_tokens;
        win_rows_ = 0;
        win_row0_ = 0;
        win_tok_.clear();
        const int h = v.head[i];
        head_rows_ = h;
        head_exact_ = true;
        batch_logits_ = nullptr;
        if (h > 0 && r.logits) {
            const size_t V = (size_t) g_.n_vocab;
            cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, V * 4, cudaMemcpyDeviceToHost, v.stream);
        }
        return;
    }
    if (i == 0) {   // the leader: the experts' copies behind the window, its choices to the host for the next one
        m_.experts()->issue_copies();
        m_.experts()->end_window(v.w.rows, v.stream);
    }
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    win_pos_ = r.pos;
    win_rows_ = sg.rows;
    win_inplace_ = sg.rows == 1;
    win_conv_inplace_ = sg.rows == 1;
    win_row0_ = sg.row0;
    win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
    const int h = v.head[i];
    head_rows_ = h;
    head_exact_ = (static_cast<Session*>(v.ss[0])->batch_vhead_ == 0);
    batch_logits_ = nullptr;
    if (h == 0) return;
    const size_t V = (size_t) g_.n_vocab;
    batch_logits_ = m_.batch().logits + (size_t) (sg.row0 + sg.rows - h) * V;
    batch_logits_gen_ = m_.batch_round_gen();
    if (r.logits) cudaMemcpyAsync(r.logits, batch_logits_ + (size_t) (h - 1) * V, V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    return draw(v.reqs[i], 0, v.head[i], v.stream, err);
}

// Slot i's sampler settings, for every slot of the window, when all of them can draw in one call: each has a contiguous
// segment whose rows all take the head, a request that samples (no history, no bias or mask of its own, nothing drawn, no xtc),
// a list past the narrow path, and the same settings as slot 0 but for its seed and draw index. Each row's pick is then the
// one its own call makes.
bool Session::batch_draw_rows(const model::BatchView& v) {
    batch_draw_mode_ = 0;
    if (batch_prompt_) return false;
    bk::SamplerParams* own = m_.batch().rows_p;
    const model::BatchWindow::Seg& s0 = v.w.segs[0];
    int total = 0;
    bool all_greedy = true;
    bool all_wide = true;
    for (int i = 0; i < v.n; ++i) {
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        if (sg.rows < 1 || v.head[i] != sg.rows || sg.row0 != s0.row0 + total || total + sg.rows > kBatchCap ||
            (r.history != nullptr && r.history_len > 0))
            return false;
        total += sg.rows;
        bk::SamplerParams sp{};
        if (r.sampling) sp = *r.sampling;
        else {
            sp.greedy = true;
            sp.temperature = 0.0f;
        }
        sp.logit_bias = static_cast<Session*>(v.ss[i])->draws_.bias();
        own[i] = sp;
        const bool is_greedy = sp.greedy || sp.temperature <= 0.0f;
        const bool plain = sp.logit_bias == nullptr && sp.allow_mask == nullptr &&
                           sp.penalty_last_n <= 0 && sp.top_ids == nullptr && sp.n_top == 0 &&
                           sp.n_drawn == 0 && !sp.draw_drafts && sp.row_offsets == nullptr;
        all_greedy = all_greedy && is_greedy && plain;
        all_wide = all_wide && r.sampling != nullptr && bk::sampler_rows_batchable(sp) &&
                   bk::sampler_list_len(sp.top_k, g_.n_vocab) > bk::kSamplerNarrowMax &&
                   (i == 0 || bk::sampler_rows_share(own[0], sp));
    }
    if (all_greedy) {
        batch_draw_mode_ = 2;
        return true;
    }
    if (all_wide) {
        batch_draw_mode_ = 1;
        return true;
    }
    return false;
}

bool Session::batch_draw_together(const model::BatchView& v) { return v.n >= 2 && batch_draw_rows(v); }

// Every slot's picks in one sampler call over the window's contiguous head rows (each slot's logits are still copied to its own too).
bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    BatchScratch& bs = m_.batch();
    const bk::SamplerParams* own = bs.rows_p;   // as batch_draw_together left them
    if (batch_draw_mode_ == 2) {
        int off[kBatchCap] = {};
        int total = 0;
        for (int i = 0; i < v.n; ++i) {
            Session& s = *static_cast<Session*>(v.ss[i]);
            const int h = v.head[i];
            off[i] = total;
            total += h;
            s.history_len_ = 0;
            s.sampling_ = own[i];
        }
        float* const logits = bs.logits + (size_t) v.w.segs[0].row0 * g_.n_vocab;
        bk::SamplerParams greedy{};
        greedy.greedy = true;
        greedy.temperature = 0.0f;
        bk::sample_tokens(logits, total, g_.n_vocab, nullptr, 0, greedy, bs.picks, v.stream);
        if (cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
            err = "the pick failed";
            return false;
        }
        for (int i = 0; i < v.n; ++i) picks[i] = bs.picks_h + off[i];
        return true;
    }
    uint64_t ids[2 * kBatchCap] = {};
    // sampler_wide.cuh handles up to kWideRows (8) rows in one parallel pass across w.side[], so keep
    // batches of at most 8 rows on the baseline sample_wide path with no extra host_sync.
    constexpr int kCompactBatchMinRows = 8;
    int off[kBatchCap] = {};
    uint8_t slot_of[kBatchCap] = {};
    uint8_t local_row[kBatchCap] = {};
    int total = 0;
    for (int i = 0; i < v.n; ++i) {
        Session& s = *static_cast<Session*>(v.ss[i]);
        const int h = v.head[i];
        off[i] = total;
        for (int j = 0; j < h; ++j) {
            const int t = total + j;
            ids[t] = own[i].seed;
            ids[kBatchCap + t] = own[i].counter + (uint64_t) j;
            slot_of[t] = (uint8_t) i;
            local_row[t] = (uint8_t) j;
        }
        total += h;
        s.history_len_ = 0;   // as draw() leaves them
        s.sampling_ = own[i];
    }
    bk::SamplerParams shared = own[0];
    shared.row_seeds = bs.draw_ids;
    shared.row_counters = bs.draw_ids + kBatchCap;
    if (cudaMemcpyAsync(bs.draw_ids, ids, sizeof(ids), cudaMemcpyHostToDevice, v.stream) != cudaSuccess) {
        err = "the pick failed";
        return false;
    }
    float* const logits = bs.logits + (size_t) v.w.segs[0].row0 * g_.n_vocab;
    const size_t cs_bytes = (size_t) bs.w.R * g_.n_embd * sizeof(float);
    const bool compact = total > kCompactBatchMinRows && !(shared.greedy || shared.temperature <= 0.0f) &&
                         bk::try_sample_compact(logits, total, g_.n_vocab, shared, bs.picks, bs.w.xa, cs_bytes, v.stream);
    if (compact) {
        if (cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess ||
            core::window_sync::host_sync(v.stream) != cudaSuccess) {
            err = "the pick failed";
            return false;
        }
        int bad = 0;
        for (int t = 0; t < total; ++t)
            if (bs.picks_h[t] < 0) ++bad;
        if (bad > 0) {
            if (bad == 1) {
                for (int t = 0; t < total; ++t) {
                    if (bs.picks_h[t] >= 0) continue;
                    bk::SamplerParams row_sp = own[slot_of[t]];
                    row_sp.counter += (uint64_t) local_row[t];
                    bk::sample_tokens(logits + (size_t) t * g_.n_vocab, 1, g_.n_vocab, nullptr, 0, row_sp, bs.picks + t,
                                      v.stream);
                    if (cudaMemcpyAsync(bs.picks_h + t, bs.picks + t, sizeof(int32_t), cudaMemcpyDeviceToHost,
                                        v.stream) != cudaSuccess) {
                        err = "the pick failed";
                        return false;
                    }
                }
            } else {
                bk::sample_tokens(logits, total, g_.n_vocab, nullptr, 0, shared, bs.picks, v.stream);
                if (cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total * 4, cudaMemcpyDeviceToHost, v.stream) !=
                    cudaSuccess) {
                    err = "the pick failed";
                    return false;
                }
            }
            if (core::window_sync::host_sync(v.stream) != cudaSuccess) {
                err = "the pick failed";
                return false;
            }
        }
    } else {
        bk::sample_tokens(logits, total, g_.n_vocab, nullptr, 0, shared, bs.picks, v.stream);
        if (cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
            err = "the pick failed";
            return false;
        }
    }
    for (int i = 0; i < v.n; ++i) picks[i] = bs.picks_h + off[i];
    return true;
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    if (synced.has_value() && *synced != cudaSuccess)
        (void) core::note_sticky_cuda_error(*synced, "mistral5 Session::batch_end");
    bool ok = synced.has_value() && *synced == cudaSuccess;
    std::string err;
    if (batch_prompt_ && prompt_) {
        std::string perr;
        if (!prompt_->end(stream_, perr)) ok = false;
        if (m_.tp_leader()) {
            TpHeader h{};
            h.op = (uint8_t) TpOp::PromptEnd;
            h.flags = prompt_->has_cached() ? 0u : 1u;
            h.slot = (uint16_t) slot_id_;
            (void) m_.tp_send(h, nullptr, 0, false);
        }
    }
    if (ok && !batch_prompt_ && m_.experts()->failed(err)) ok = false;
    if (ok)
        for (const Seg& sg : segs_) {
            sg.s->stale_ = false;
            sg.s->cells_valid_ = sg.pos + sg.rows;
        }
    segs_.clear();
    any_head_ = false;
    batch_prompt_ = false;
    batch_capture_ok_ = false;
    batch_vhead_ = 0;
    batch_draw_mode_ = 0;
    return ok;
}

}  // namespace basalt::models::mistral5
