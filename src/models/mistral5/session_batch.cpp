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
    VheadBatchSlot bslots[kBatchCap];
    for (int i = 0; i < v.n; ++i) {
        Session* s = static_cast<Session*>(v.ss[i]);
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const int64_t keys = s->keys_of(sg.pos0 + sg.rows - 1);
        segs_.push_back({s, sg.row0, sg.rows, sg.pos0, keys});
        key.push_back((uint64_t) keys);
        any_head_ = any_head_ || v.head[i] > 0;
        bslots[i] = {v.head[i], v.head[i] > 0 && s->can_use_vhead(v.reqs[i], v.w.rows, v.reqs[i].logits != nullptr)};
    }
    b.vhead = any_head_ &&
              vhead_batch_eligible(m_.head_vproxy() != nullptr, m_.vhead_ws() != nullptr,
                                   bk::mx_vhead_supported((int) g_.n_embd, (int) g_.n_vocab, v.w.rows), bslots, v.n);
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
    for (size_t i = 0; i < segs_.size(); ++i) {
        const Session& t = *segs_[i].s;
        gs[i] = GdpSeg{t.gconv_, t.rec_in_, t.rec_conv_, t.rec_ab_, t.gs_, t.gs_win_, segs_[i].row0, segs_[i].rows};
    }
    cudaMemcpyAsync(b.gseg, gs, segs_.size() * sizeof(GdpSeg), cudaMemcpyHostToDevice, stream_);
}

// On the leader: every row through the blocks (launches only), each segment's state its own session's.
bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    const auto send_tp_batch = [&](TpOp op, int64_t pos_meta) -> bool {
        if (!m_.tp_leader()) return true;
        const size_t nseg = segs_.size();
        const size_t seg_b = nseg * sizeof(TpBatchSeg);
        const size_t tok_b = (size_t) v.w.rows * sizeof(int32_t);
        std::vector<uint8_t> payload(seg_b + 2 * tok_b);
        auto* ps = reinterpret_cast<TpBatchSeg*>(payload.data());
        for (size_t i = 0; i < nseg; ++i)
            ps[i] = TpBatchSeg{segs_[i].s->slot_id(), segs_[i].row0, segs_[i].rows, 0, segs_[i].pos, segs_[i].keys};
        std::memcpy(payload.data() + seg_b, v.w.tokens.data(), tok_b);
        std::memcpy(payload.data() + seg_b + tok_b, v.w.positions.data(), tok_b);
        TpHeader h{};
        h.op = (uint8_t) op;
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
                mx8(m_.batch().w, m_.head(), hx, h, s->logits_, true);
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        return check(err);
    }
    if (!send_tp_batch(TpOp::BatchDecode, 0)) return false;
    Work& w = m_.batch().w;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        embed_streams(m_.embedding(), w.io, v.w.rows, g_.n_embd, w.streams, stream_);
        body(w, v.w.rows, any_head_ ? v.w.rows : 0, 0, true, -1, m_.batch().vhead);
    } catch (const std::exception& e) {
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
    cudaMemcpyAsync(logits_, m_.batch().logits + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4,
                    cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    return draw(v.reqs[i], 0, v.head[i], v.stream, err);
}

// Slot i's sampler settings, for every slot of the window, when all of them can draw in one call: each has one row and one
// head row, a request that samples (no history, no bias or mask of its own, nothing drawn, no xtc), a list past the narrow path,
// and the same settings as slot 0 but for its seed and draw index. Each slot's pick is then the one its own call makes.
bool Session::batch_draw_rows(const model::BatchView& v) {
    bk::SamplerParams* own = m_.batch().rows_p;
    const model::BatchWindow::Seg& s0 = v.w.segs[0];
    for (int i = 0; i < v.n; ++i) {
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        if (v.head[i] != 1 || sg.rows != 1 || sg.row0 != s0.row0 + i || r.sampling == nullptr ||
            (r.history != nullptr && r.history_len > 0))
            return false;
        own[i] = *r.sampling;
        own[i].logit_bias = static_cast<Session*>(v.ss[i])->draws_.bias();
        if (!bk::sampler_rows_batchable(own[i]) || bk::sampler_list_len(own[i].top_k, g_.n_vocab) <= bk::kSamplerNarrowMax ||
            (i > 0 && !bk::sampler_rows_share(own[0], own[i])))
            return false;
    }
    return true;
}

bool Session::batch_draw_together(const model::BatchView& v) { return !batch_prompt_ && v.n >= 2 && batch_draw_rows(v); }

// Every slot's pick in one wide sampler call over the window's rows (each slot's logits are still copied to its own too).
bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    BatchScratch& bs = m_.batch();
    const bk::SamplerParams* own = bs.rows_p;   // as batch_draw_together left them
    uint64_t ids[2 * kBatchCap] = {};
    for (int i = 0; i < v.n; ++i) {
        Session& s = *static_cast<Session*>(v.ss[i]);
        ids[i] = own[i].seed;
        ids[kBatchCap + i] = own[i].counter;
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
    bk::sample_tokens(bs.logits + (size_t) v.w.segs[0].row0 * g_.n_vocab, v.n, g_.n_vocab, nullptr, 0, shared, bs.picks, v.stream);
    if (cudaMemcpyAsync(bs.picks_h, bs.picks, (size_t) v.n * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
        err = "the pick failed";
        return false;
    }
    for (int i = 0; i < v.n; ++i) picks[i] = bs.picks_h + i;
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
