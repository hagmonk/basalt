// src/models/mistral5/session_batch.cpp - a Mistral 5 session's hooks for the batch driver (model/batch_driver.hpp): the
// running slots' windows as one forward on the shared batch scratch. The products, the router, the latent projections and
// the experts run once over every row (each row bitwise what it is in its own window: the window kernels' columns do not
// depend on each other); each segment's DeltaProduct recurrence and sparse attention run on its own session's state and
// caches (session_forward.cpp, segs_). Every session runs on the model's one stream.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/pdl.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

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
    return on && !m_.tp_active() && batch_capture_ok_ && m_.experts()->all_on_card();
}

void Session::batch_reserve_begin() {
    if (!m_.mtp()) return;
    BatchScratch& b = m_.batch();
    b.hist.on = true;
    b.hist.cap = std::min(kHistoryRows, b.w.R);
    b.hist.items.clear(), b.hist.tok.clear(), b.hist.pos.clear();
    b.hist.rows = 0;
    if (m_.tp_leader()) {
        TpHeader hh{};
        hh.op = (uint8_t) TpOp::HistoryBegin;
        hh.aux = (uint32_t) b.hist.cap;
        std::string herr;
        (void) m_.tp_send(hh, nullptr, 0, false, &herr);
    }
}

bool Session::batch_reserve_end(bool ok, std::string& err) {
    if (!m_.mtp()) return ok;
    BatchScratch& b = m_.batch();
    b.hist.on = false;
    if (m_.tp_leader()) {
        TpHeader hf{};
        hf.op = (uint8_t) TpOp::HistoryFlush;
        hf.flags = ok ? 0u : 1u;
        std::string herr;
        if (!m_.tp_send(hf, nullptr, 0, false, &herr)) {
            if (err.empty()) err = "mistral5 tp history_flush: " + herr;
            ok = false;
        }
    }
    if (!ok) {
        b.hist.items.clear(), b.hist.tok.clear(), b.hist.pos.clear();
        b.hist.rows = 0;
        return false;
    }
    return history_flush(err);
}

// The session's last window settled and its prompt's room back, as a window of its own starts.
bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (stale_ && r.pos > 0) {
        err = "a failed read left the conversation's state unknown: start it over";
        return false;
    }
    bool refused = false;
    if (!ensure(r.pos + r.n_tokens, refused, err)) return false;   // a refusal leaves the state as it was
    if (!prompt_end(err)) return false;
    stale_ = true;   // until the window is in (batch_end)
    if (!settle(r.pos, err)) return false;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    return true;
}

int Session::batch_capacity() const {
    if (m_.slots() <= 1 || !m_.experts()->all_on_card()) return m_.batch_rows();
    return std::max(m_.batch_rows(), 2048);
}

int Session::prompt_fold_window() const {
    static const bool on = [] {
        if (const char* e = std::getenv("MISTRAL5_BATCH_PROMPT_FOLD")) return e[0] != '0';
        int d = 0, maj = 0, min = 0;
        return cudaGetDevice(&d) == cudaSuccess &&
               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               maj == 12 && min == 1;
    }();
    return (on && m_.slots() > 1 && m_.experts()->all_on_card()) ? 256 : 1;
}

// On the leader: the experts' tables follow the last window's choices, the segments and their keys' bounds (the graph's
// launches depend on them), every row's token and position to the card.
bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    for (const int32_t t : v.w.tokens)
        if (t < 0 || t >= g_.n_vocab) {
            err = "token " + std::to_string(t) + " is out of the vocabulary";
            return false;
        }
    BatchScratch& b = m_.batch();
    batch_prompt_ = v.w.rows > b.w.R;
    batch_capture_ok_ = false;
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
            const int64_t keys = s->keys_of(sg.pos0 + sg.rows - 1);
            segs_.push_back({s, sg.row0, sg.rows, sg.pos0, keys});
            any_head_ = any_head_ || v.head[i] > 0;
        }
        b.vhead = false;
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
    bool any_head_local = false;
    int max_seg_rows = 0;
    VheadBatchSlot bslots[kBatchCap];
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const int64_t keys = s->keys_of(sg.pos0 + sg.rows - 1);
        segs_.push_back({s, sg.row0, sg.rows, sg.pos0, keys});
        key.push_back((uint64_t) keys);
        any_head_local = any_head_local || v.head[i] > 0;
        max_seg_rows = std::max(max_seg_rows, sg.rows);
        bslots[i] = {v.head[i], v.head[i] > 0 && s->can_use_vhead(v.reqs[i], v.w.rows, v.reqs[i].logits != nullptr)};
    }
    any_head_ = any_head_local;
    // Allow uniform and mixed 1..4-row speculative segments; the first-seen LRU prevents one-off shapes from capturing.
    batch_capture_ok_ = max_seg_rows >= 1 && max_seg_rows <= 4;
    b.vhead = any_head_ &&
              vhead_batch_eligible(m_.head_vproxy() != nullptr, m_.vhead_ws() != nullptr,
                                   bk::mx_vhead_supported((int) g_.n_embd, (int) m_.head().rows, v.w.rows), bslots, v.n);
    key.push_back(any_head_ ? (b.vhead ? 2u : 1u) : 0u);
    key.push_back(m_.experts()->all_on_card() ? 1u : 0u);
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    int32_t* io = b.io_h + (size_t) slot * 2 * b.w.R;
    std::fill(io, io + 2 * b.w.R, 0);
    std::copy(v.w.tokens.begin(), v.w.tokens.end(), io);
    std::copy(v.w.positions.begin(), v.w.positions.end(), io + b.w.R);
    cudaMemcpyAsync(b.w.io, io, (size_t) 2 * b.w.R * 4, cudaMemcpyHostToDevice, stream_);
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
    int total_rows = 0;
    for (const Seg& sg : segs_) total_rows += sg.rows;
    const bool mega_inplace = gdp_decode_mega_on() && g_.gdp.n == 3 && g_.gdp.conv == 4 && !prompt_rows(total_rows);
    for (size_t i = 0; i < segs_.size(); ++i) {
        Session& t = *segs_[i].s;
        if (segs_[i].rows == 1 && mega_inplace) {
            // Update gconv_ circular ring in-place inside gdp_decode_mega_segs; settle() advances gconv_head_ with 0 launches.
            t.gconv_inplace_ = true;
            gs[i] = GdpSeg{t.gconv_, nullptr, nullptr, nullptr, t.gs_, t.gs_win_, segs_[i].row0, 1, t.gconv_head_};
        } else {
            t.normalize_gconv();
            t.gconv_inplace_ = false;
            const bool need_rec = segs_[i].rows > 1 || !mega_inplace;
            gs[i] = GdpSeg{t.gconv_, t.rec_in_, need_rec ? t.rec_conv_ : nullptr, need_rec ? t.rec_ab_ : nullptr,
                           t.gs_, t.gs_win_, segs_[i].row0, segs_[i].rows, 0};
        }
    }
    cudaMemcpyAsync(b.gseg, gs, segs_.size() * sizeof(GdpSeg), cudaMemcpyHostToDevice, stream_);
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
            if (prefill_bf16_streams_enabled())
                embed_streams_bf16(m_.embedding(), w.io, v.w.rows, g_.n_embd, reinterpret_cast<uint16_t*>(w.streams), stream_);
            else
                embed_streams(m_.embedding(), w.io, v.w.rows, g_.n_embd, w.streams, stream_);
            prompt_->start(stream_);
            body(w, v.w.rows, 0, 0, false);
            const int E = g_.n_embd;
            for (int i = 0; i < v.n; ++i) {
                const int h = v.head[i];
                if (h <= 0) continue;
                Session* s = static_cast<Session*>(v.ss[i]);
                const Seg& sg = segs_[(size_t) i];
                const float* hx = w.hn + (size_t) (sg.row0 + sg.rows - h) * E;
                run_head(m_.batch().w, hx, h, s->logits_, false);
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return check(err);
    }
    BatchScratch& b = m_.batch();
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
    if (m_.tp_active() && tp_batch_graph_on && max_tp_graphs > 0 && m_.tp_graph_ok() && batch_capture_ok_ &&
        m_.experts()->all_on_card()) {
        constexpr size_t kMaxTpSeen = 512;
        std::vector<uint64_t> gkey;
        gkey.reserve(2 + segs_.size() * 4);
        gkey.push_back((uint64_t) v.w.rows);
        gkey.push_back(any_head_ ? (b.vhead ? 2u : 1u) : 0u);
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
    const uint8_t bflags = (uint8_t) (((uint8_t) gmode & 0x03u) | (any_head_ ? 0x04u : 0u) | (b.vhead ? 0x08u : 0u));
    if (!send_tp_batch(TpOp::BatchDecode, (int64_t) gid, bflags)) return false;
    Work& w = b.w;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        if (gmode == TpGraphMode::Replay) {
            if (!b.tp_graphs.at(gid).launch(stream_, err)) return false;
        } else if (gmode == TpGraphMode::Direct) {
            embed_streams(m_.embedding(), w.io, v.w.rows, g_.n_embd, w.streams, stream_);
            body(w, v.w.rows, any_head_ ? v.w.rows : 0, 0, true, -1, b.vhead);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) {
                b.tp_graphs.erase(gid);
                return false;
            }
            embed_streams(m_.embedding(), w.io, v.w.rows, g_.n_embd, w.streams, stream_);
            body(w, v.w.rows, any_head_ ? v.w.rows : 0, 0, true, -1, b.vhead);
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
        win_rows_ = 0;   // already committed directly to gs_/gconv_/caches_ by PromptPath
        win_row0_ = 0;
        win_tok_.clear();
        lookups_ += (int64_t) sg.rows * g_.n_used * g_.n_moe;
        const int h = v.head[i];
        head_rows_ = h;
        vhead_.record(false, h);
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
    win_row0_ = sg.row0;
    win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
    lookups_ += (int64_t) sg.rows * g_.n_used * g_.n_moe;
    const int h = v.head[i];
    head_rows_ = h;
    vhead_.record(m_.batch().vhead && h > 0, h);
    if (h == 0) return;
    const size_t V = (size_t) g_.n_vocab;
    // When batch_draw_all samples directly from m_.batch().logits under mx_vhead (and caller didn't request
    // logits), copying approximate logits into per-slot logits_ is dead work: ensure_exact_head() recomputes from tap_.
    const bool skip_copy = m_.batch().vhead && !r.logits && static_cast<Session*>(v.ss[0])->batch_draw_mode_ != 0;
    if (!skip_copy)
        cudaMemcpyAsync(logits_, m_.batch().logits + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4,
                        cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    return draw(v.reqs[i], 0, v.head[i], v.stream, err);
}

// Determine whether all v.n slots (possibly multi-row speculative segments) can be sampled in one kernel launch
// directly from m_.batch().logits: mode 2 = all-greedy, mode 1 = shared wide sampled, mode 3 = narrow sorted.
bool Session::batch_draw_rows(const model::BatchView& v) {
    batch_draw_mode_ = 0;
    bk::SamplerParams* own = m_.batch().rows_p;
    const model::BatchWindow::Seg& s0 = v.w.segs[0];
    bool all_greedy = true;
    bool all_wide = true;
    bool all_narrow = true;
    int total_rows = 0;
    for (int i = 0; i < v.n; ++i) {
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        if (sg.rows < 1 || v.head[i] != sg.rows || sg.row0 != s0.row0 + total_rows ||
            total_rows + sg.rows > kBatchCap || (r.history != nullptr && r.history_len > 0))
            return false;
        bk::SamplerParams sp{};
        if (r.sampling) sp = *r.sampling;
        else {
            sp.greedy = true;
            sp.temperature = 0.0f;
        }
        sp.logit_bias = static_cast<Session*>(v.ss[i])->draws_.bias();
        const bool is_greedy = sp.greedy || sp.temperature <= 0.0f;
        const bool plain = sp.logit_bias == nullptr && sp.allow_mask == nullptr &&
                           sp.penalty_last_n <= 0 && sp.top_ids == nullptr && sp.n_top == 0 &&
                           sp.n_drawn == 0 && !sp.draw_drafts && sp.row_offsets == nullptr;
        all_greedy = all_greedy && is_greedy && plain;
        all_wide = all_wide && bk::sampler_rows_batchable(sp) &&
                   bk::sampler_list_len(sp.top_k, g_.n_vocab) > bk::kSamplerNarrowMax &&
                   (i == 0 || bk::sampler_rows_share(own[0], sp));
        all_narrow = all_narrow && !is_greedy && plain && sp.think_temperature < 0.0f &&
                     sp.xtc_prob <= 0.0f && bk::sampler_list_len(sp.top_k, g_.n_vocab) <= 32;
        for (int j = 0; j < sg.rows; ++j) {
            own[total_rows + j] = sp;
            own[total_rows + j].counter = sp.counter + (uint64_t) j;
        }
        total_rows += sg.rows;
    }
    if (total_rows < 2) return false;
    if (all_greedy) {
        batch_draw_mode_ = 2;
        return true;
    }
    if (all_wide) {
        batch_draw_mode_ = 1;
        return true;
    }
    if (all_narrow && bk::sample_rows_supported(own, total_rows, g_.n_vocab, v.stream)) {
        batch_draw_mode_ = 3;
        return true;
    }
    return false;
}

bool Session::batch_draw_together(const model::BatchView& v) {
    batch_draw_mode_ = 0;
    return !batch_prompt_ && v.n >= 2 && batch_draw_rows(v);
}

// Every slot's picks (1 or more rows per slot) in one batched sampler call over the window's rows.
bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    BatchScratch& bs = m_.batch();
    const bk::SamplerParams* own = bs.rows_p;   // as batch_draw_together left them (1 entry per row)
    const int row0 = v.w.segs[0].row0;
    const float* logits = bs.logits + (size_t) row0 * g_.n_vocab;
    int total_rows = 0;
    for (int i = 0; i < v.n; ++i) {
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        Session& s = *static_cast<Session*>(v.ss[i]);
        s.history_len_ = 0;
        s.sampling_ = own[total_rows];
        picks[i] = bs.picks_h + total_rows;
        total_rows += sg.rows;
    }
    if (batch_draw_mode_ == 2) {
        bk::SamplerParams greedy;
        greedy.greedy = true;
        greedy.temperature = 0.0f;
        bk::sample_tokens(logits, total_rows, g_.n_vocab, nullptr, 0, greedy, bs.picks, v.stream);
    } else if (batch_draw_mode_ == 3) {
        bk::sample_rows_sorted(logits, total_rows, g_.n_vocab, nullptr, 0, own, bs.picks, v.stream);
    } else {
        uint64_t ids[2 * kBatchCap] = {};
        for (int r = 0; r < total_rows; ++r) {
            ids[r] = own[r].seed;
            ids[kBatchCap + r] = own[r].counter;
        }
        bk::SamplerParams shared = own[0];
        shared.row_seeds = bs.draw_ids;
        shared.row_counters = bs.draw_ids + kBatchCap;
        if (cudaMemcpyAsync(bs.draw_ids, ids, sizeof(ids), cudaMemcpyHostToDevice, v.stream) != cudaSuccess) {
            err = "the pick failed";
            return false;
        }
        bk::sample_tokens(logits, total_rows, g_.n_vocab, nullptr, 0, shared, bs.picks, v.stream);
    }
    if (cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) total_rows * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
        err = "the pick failed";
        return false;
    }
    return true;
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    bool ok = synced.has_value() && *synced == cudaSuccess;
    std::string err;
    if (batch_prompt_ && prompt_) {
        std::string perr;
        if (!prompt_->end(stream_, perr)) ok = false;
    }
    if (ok && !batch_prompt_ && m_.experts()->failed(err)) ok = false;
    if (ok)
        for (const Seg& sg : segs_) sg.s->stale_ = false;
    segs_.clear();
    any_head_ = false;
    batch_prompt_ = false;
    m_.batch().vhead = false;
    return ok;
}

}  // namespace basalt::models::mistral5
