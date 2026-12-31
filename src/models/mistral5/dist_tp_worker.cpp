// src/models/mistral5/dist_tp_worker.cpp - headless rank-1 tensor-parallel SPMD worker loop for Mistral 5.
// Rank 0 (HTTP / CLI leader) sends 24-byte TpHeader frames over the TensorComm TCP_NODELAY control socket before
// entering any forward, prefill, draft, batch, or state transition; rank 1 executes the identical block sequence and
// participates in every TensorComm device all-reduce (including CUDA-graph capture and replay).
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_buffer.hpp"
#include "basalt/core/cuda_fatal.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

bool sm121_gdp_mega_on_worker() {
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

class WorkerCheckpointLru {
public:
    static constexpr size_t kMaxEntries = 64;

    void put(uint64_t id, std::vector<uint8_t> data) {
        auto it = map_.find(id);
        if (it != map_.end()) {
            it->second.second = std::move(data);
            order_.splice(order_.begin(), order_, it->second.first);
            return;
        }
        if (map_.size() >= kMaxEntries && !order_.empty()) {
            const uint64_t victim = order_.back();
            order_.pop_back();
            map_.erase(victim);
        }
        order_.push_front(id);
        map_.emplace(id, std::make_pair(order_.begin(), std::move(data)));
    }

    const std::vector<uint8_t>* get(uint64_t id) {
        auto it = map_.find(id);
        if (it == map_.end()) return nullptr;
        order_.splice(order_.begin(), order_, it->second.first);
        return &it->second.second;
    }

private:
    std::list<uint64_t> order_;
    std::unordered_map<uint64_t, std::pair<std::list<uint64_t>::iterator, std::vector<uint8_t>>> map_;
};

class WorkerCellLru {
public:
    static constexpr size_t kMaxEntries = 64;
    struct Entry {
        int64_t positions = 0;
        std::vector<core::ConversationBuffer> bufs;
        size_t bytes = 0;
    };

    WorkerCellLru() {
        size_t mib = 3072;
        if (const char* e = std::getenv("MISTRAL5_TP_CELL_CACHE_MIB")) {
            const long long v = std::atoll(e);
            mib = v > 0 ? (size_t) v : (size_t) 0;
        }
        max_bytes_ = mib << 20;
    }

    size_t max_bytes() const { return max_bytes_; }

    bool put(uint64_t id, int64_t positions, std::vector<core::ConversationBuffer> bufs) {
        size_t b = 0;
        for (const auto& r : bufs) b += r.size();
        if (max_bytes_ == 0 || b > max_bytes_) return false;
        if (auto it = map_.find(id); it != map_.end()) {
            used_bytes_ -= it->second.second.bytes;
            order_.erase(it->second.first);
            map_.erase(it);
        }
        while (!order_.empty() && (used_bytes_ + b > max_bytes_ || map_.size() >= kMaxEntries)) {
            const uint64_t victim = order_.back();
            order_.pop_back();
            if (auto vit = map_.find(victim); vit != map_.end()) {
                used_bytes_ -= vit->second.second.bytes;
                map_.erase(vit);
            }
        }
        order_.push_front(id);
        used_bytes_ += b;
        map_.emplace(id, std::make_pair(order_.begin(), Entry{positions, std::move(bufs), b}));
        return true;
    }

    const Entry* get(uint64_t id) {
        auto it = map_.find(id);
        if (it == map_.end()) return nullptr;
        order_.splice(order_.begin(), order_, it->second.first);
        return &it->second.second;
    }

private:
    size_t max_bytes_ = 0;
    size_t used_bytes_ = 0;
    std::list<uint64_t> order_;
    std::unordered_map<uint64_t, std::pair<std::list<uint64_t>::iterator, Entry>> map_;
};

}  // namespace

uint64_t tp_worker_cache_bytes(uint64_t running_state_bytes) {
    return (uint64_t) WorkerCellLru().max_bytes() + (uint64_t) WorkerCheckpointLru::kMaxEntries * running_state_bytes;
}

bool Session::tp_kv_back(int64_t positions, bool& refused, std::string& err) { return ensure(positions, refused, err); }

void Session::tp_kv_trim(int64_t positions) { kv_trim(positions); }

bool Session::tp_settle(int64_t pos, std::string& err) { return settle(pos, err); }

bool Session::tp_prompt_end(bool release_cached, std::string& err) {
    if (!prompt_end(err)) return false;
    if (release_cached) m_.prompt().release_cached();
    return true;
}

bool Session::tp_history_flush(std::string& err) { return history_flush(err); }

bool Session::tp_forward(const int32_t* tokens, int rows, int64_t pos0, const float* host_embeds, TpGraphMode gmode,
                         uint64_t key, std::string& err) {
    batch_logits_ = nullptr;
    cells_valid_ = std::min(cells_valid_, pos0);
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err) || !ex->launch_peers(rows, err)) return false;
    if (host_embeds &&
        cudaMemcpyAsync(w_.hn, host_embeds, (size_t) rows * g_.n_embd * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "cannot copy picture rows on TP worker";
        return false;
    }
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    const int head = m_.head_sharded() ? (int) ((key >> 8) & 0x7fu) : 0;
    const int vhead = m_.head_sharded() ? (((key >> 15) & 1ull) ? (((key >> 7) & 1ull) ? 2 : 1) : 0) : 0;
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);
        if (host_embeds) {
            replicate_streams(w_.hn, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true, -1, vhead);
        } else if (gmode == TpGraphMode::Replay) {
            const auto it = graphs_.find(key);
            if (it == graphs_.end()) {
                err = "TP worker missing captured graph for key " + std::to_string(key);
                ok = false;
            } else {
                ok = it->second.launch(stream_, err);
            }
        } else if (gmode == TpGraphMode::Direct) {
            embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true, -1, vhead);
        } else {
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
            if (ok) graphs_.emplace(key, std::move(gr));
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (!ok || !check(err) || ex->failed(err)) {
        ex->abort_window(err, stream_);
        (void) cudaStreamSynchronize(side_);
        (void) cudaStreamSynchronize(stream_);
        stale_ = true;
        return false;
    }
    ex->issue_copies();
    ex->end_window(rows, stream_);
    head_exact_ = head == 0 || !vhead;
    win_pos_ = pos0;
    win_rows_ = rows;
    win_inplace_ = !host_embeds && rows == 1;
    win_conv_inplace_ = !host_embeds && rows == 1 && sm121_gdp_mega_on_worker() && g_.gdp.n == 3 && g_.gdp.conv == 4 && !adapted_;
    win_row0_ = 0;
    if (tokens) win_tok_.assign(tokens, tokens + rows);
    else win_tok_.assign((size_t) rows, g_.img_token);
    cells_valid_ = pos0 + rows;
    stale_ = false;
    return check(err) && !ex->failed(err);
}

bool Session::tp_prefill_pass(int64_t pos0, int rows, int R, int S, const int32_t* tokens, const float* embeds,
                              bool score_head, std::string& err) {
    const int E = g_.n_embd;
    cells_valid_ = std::min(cells_valid_, pos0);
    if (!prompt_->begin_exact(stream_, R, S, err)) return false;
    Work& w = prompt_->work();
    const auto n_of = [&](int s) { return std::min(R, rows - s * R); };
    const auto at = [&](int s) { return pos0 + (int64_t) s * R; };
    bool bf16_streams = m_.prefill_lt() && E == 3072 && !m_.adapters();
    for (int s = 0; s < S && bf16_streams; ++s)
        if (n_of(s) < 512) bf16_streams = false;
    try {
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            prompt_->stage(tokens ? tokens + (size_t) s * R : nullptr, n_of(s), at(s), stream_);
            if (embeds) {
                if (cudaMemcpyAsync(w.hn, embeds + (size_t) s * R * E, (size_t) n_of(s) * E * 4,
                                    cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                    throw std::runtime_error("cannot copy picture rows on TP worker");
                if (bf16_streams) replicate_streams_bf16(w.hn, n_of(s), E, reinterpret_cast<uint16_t*>(w.streams), stream_);
                else replicate_streams(w.hn, n_of(s), E, w.streams, stream_);
            } else {
                if (bf16_streams) embed_streams_bf16(m_.embedding(), w.io, n_of(s), E, reinterpret_cast<uint16_t*>(w.streams), stream_);
                else embed_streams(m_.embedding(), w.io, n_of(s), E, w.streams, stream_);
            }
        }
        prompt_->start(stream_);
        prompt_->set_kv_pass(pos0 + rows);
        if (S == 1) {
            prompt_->set_kv_chunk(pos0 + rows);
            body(w, rows, 0, keys_of(pos0 + rows - 1), false, -1, 0, pos0 + rows, {}, bf16_streams);
        }
        for (int bi = 0; S > 1 && bi < (int) m_.blocks().size(); ++bi) {
            for (int s = 0; s < S; ++s) {
                prompt_->use(s);
                prompt_->hold(s + 1 < S);
                prompt_->set_kv_chunk(at(s) + n_of(s));
                body(w, n_of(s), 0, keys_of(at(s) + n_of(s) - 1), false, bi, 0, at(s) + n_of(s), {}, bf16_streams);
            }
        }
        prompt_->hold(false);
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            const int n = n_of(s);
            const int64_t p0 = at(s);
            const int32_t* tk = tokens ? tokens + (size_t) s * R : nullptr;
            if (S > 1) {
                const StreamRead read{m_.readout(), m_.output_norm(), w.hn, nullptr};
                if (bf16_streams)
                    stream_step_bf16(reinterpret_cast<uint16_t*>(w.streams), nullptr, false, nullptr, nullptr, nullptr,
                                     g_.max_forget, &read, 1, g_.rms_eps, n, E, stream_);
                else
                    stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &read, 1, g_.rms_eps, n, E, stream_);
            }
            if (score_head && m_.head_sharded()) {
                const int max_step = std::min(kRows, 8);
                for (int i = 0; i < n; i += max_step) {
                    const int m = std::min(max_step, n - i);
                    run_head(w, w.hn + (size_t) i * E, m, logits_, 0);
                }
            }
            if (!m_.mtp()) continue;
            std::vector<int32_t> next((size_t) n);
            for (int i = 0; i < n; ++i) next[(size_t) i] = tk ? tk[i] : g_.img_token;
            if (p0 > 0 && mtp_next_ == p0 - 1) {
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, p0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            if (n > 1 && !mtp_history(w, p0, n - 1, next.data() + 1, w.hn, err)) return false;
            cudaMemcpyAsync(h_last_, w.hn + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            mtp_next_ = p0 + n - 1;
        }
        prompt_->use(0);
    } catch (const std::exception& e) {
        if (join_pending_) {
            cudaStreamSynchronize(side_);
            join_pending_ = false;
        }
        scan_fork_ = -1;
        prompt_->hold(false);
        err = e.what();
        return false;
    }
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    win_inplace_ = false;
    win_conv_inplace_ = false;
    cells_valid_ = pos0 + rows;
    stale_ = false;
    return check(err);
}

bool Session::tp_draft_begin(int32_t anchor, int64_t pos, int n, TpGraphMode gmode, uint64_t key, std::string& err) {
    ds_.pending = 0;
    ds_.tail_n = 0;
    ds_.pos = pos;
    if (!m_.mtp()) {
        err = "TP worker started without MTP";
        return false;
    }
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    cudaMemcpyAsync(ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(ds_.hin, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) return false;
    const int64_t keys = keys_of(pos + n - 2);
    try {
        const bk::PdlScope pdl(true, true);
        if (gmode == TpGraphMode::Replay) {
            const auto it = ds_.graphs.find(key);
            if (it == ds_.graphs.end()) {
                err = "TP worker missing captured draft graph for key " + std::to_string(key);
                return false;
            }
            if (!it->second.launch(stream_, err)) return false;
        } else if (gmode == TpGraphMode::Direct) {
            draft_chain(n, keys);
        } else {
            bool stale_bucket = false;
            for (const auto& kv : ds_.graphs)
                if (draft_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
            if (stale_bucket) {
                if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                    err = "TP worker draft stream sync failed";
                    return false;
                }
                evict_graphs(keys);
            }
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return false;
            draft_chain(n, keys);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return false;
            ds_.graphs.emplace(key, std::move(gr));
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return check(err) && !m_.experts()->failed(err);
}

bool Session::tp_draft_tail(int j, int64_t keys, TpGraphMode gmode, uint64_t key, std::string& err) {
    if (!m_.mtp()) {
        err = "TP worker started without MTP";
        return false;
    }
    if (ds_.pos + j + 1 > m_.context() || !ensured(ds_.pos + j + 1).ok()) {
        err = "TP worker draft_tail position unbacked";
        return false;
    }
    try {
        const bk::PdlScope pdl(true, true);
        if (gmode == TpGraphMode::Replay) {
            const auto it = ds_.graphs.find(key);
            if (it == ds_.graphs.end()) {
                err = "TP worker missing captured draft_tail graph for key " + std::to_string(key);
                return false;
            }
            if (!it->second.launch(stream_, err)) return false;
        } else if (gmode == TpGraphMode::Direct) {
            draft_step(j, keys);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return false;
            draft_step(j, keys);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return false;
            ds_.graphs.emplace(key, std::move(gr));
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return check(err) && !m_.experts()->failed(err);
}

bool Session::tp_draft_batch(Session* const* all_sessions, int total_slots, int most, int64_t most_keys,
                             const TpDraftBatchItem* items, int count, TpGraphMode gmode, std::string& err) {
    BatchScratch& b = m_.batch();
    const int S = m_.batch_rows();
    if (count < 1 || count > S) {
        err = "TP worker invalid draft_batch count " + std::to_string(count);
        return false;
    }
    static const size_t max_dr_graphs = [] {
        if (const char* e = std::getenv("MISTRAL5_DRAFT_BATCH_GRAPHS")) {
            const int v = std::atoi(e);
            return v > 0 ? (size_t) v : (size_t) 0;
        }
        return (size_t) 64;
    }();
    segs_.clear();
    for (int r = 0; r < count; ++r) {
        const TpDraftBatchItem& it = items[r];
        if (it.slot < 0 || it.slot >= total_slots) {
            segs_.clear();
            err = "TP worker invalid draft_batch slot " + std::to_string(it.slot);
            return false;
        }
        Session* s = all_sessions[it.slot];
        if (it.pos + most > m_.context() || !s->ensured(it.pos + most).ok()) {
            segs_.clear();
            err = "TP worker draft_batch position unbacked";
            return false;
        }
        for (int j = 0; j < kMaxDrafts; ++j) b.dr.io_h[(size_t) j * S + r] = (int32_t) (it.pos - 1 + j);
        b.dr.io_h[(size_t) kMaxDrafts * S + r] = it.anchor;
        cudaMemcpyAsync(b.dr.hin + (size_t) r * g_.n_embd, s->h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        segs_.push_back({s, r, 1, it.pos, it.sg_keys});
    }
    cudaMemcpyAsync(b.dr.io, b.dr.io_h, (size_t) (kMaxDrafts + 1) * S * 4, cudaMemcpyHostToDevice, stream_);
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    stage_row_kv(slot, true);
    cudaEventRecord(b.stage_ev[slot], stream_);
    if (!m_.experts()->begin_window(stream_, err, true)) {
        segs_.clear();
        return false;
    }
    const std::vector<uint64_t> dkey = draft_batch_key(most);
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);
        m_.bump_batch_round_gen();
        if (gmode == TpGraphMode::Replay) {
            const auto it = b.dr.graphs.find(dkey);
            if (it == b.dr.graphs.end()) {
                err = "TP worker missing the captured draft_batch graph of " + std::to_string(count) + " slots";
                ok = false;
            } else {
                b.dr.graph_lru.splice(b.dr.graph_lru.begin(), b.dr.graph_lru, it->second.second);
                ok = it->second.first.launch(stream_, err);
            }
        } else if (gmode == TpGraphMode::Direct) {
            draft_rows(count, most, most_keys);
        } else {
            if (max_dr_graphs > 0 && b.dr.graphs.size() >= max_dr_graphs && !b.dr.graph_lru.empty()) {
                const std::vector<uint64_t> victim = b.dr.graph_lru.back();
                b.dr.graph_lru.pop_back();
                b.dr.graphs.erase(victim);
            }
            core::CapturedGraph gr;
            ok = gr.begin(stream_, err);
            if (ok) {
                draft_rows(count, most, most_keys);
                ok = gr.end(stream_, err) && gr.launch(stream_, err);
            }
            if (ok) {
                b.dr.graph_lru.push_front(dkey);
                b.dr.graphs.emplace(dkey, std::make_pair(std::move(gr), b.dr.graph_lru.begin()));
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    segs_.clear();
    return ok && check(err) && !m_.experts()->failed(err);
}

bool Session::tp_batch_decode(Session* const* all_sessions, int total_slots, int total_rows, const TpBatchSeg* segs,
                              int seg_count, const int32_t* tokens, const int32_t* positions, TpGraphMode gmode,
                              uint64_t gid, bool any_head, int vhead, std::string& err) {
    m_.bump_batch_round_gen();
    BatchScratch& b = m_.batch();
    if (total_rows > b.w.R) {
        err = "TP worker batch rows " + std::to_string(total_rows) + " exceed capacity " + std::to_string(b.w.R);
        return false;
    }
    if (!m_.experts()->begin_window(stream_, err) || !m_.experts()->launch_peers(total_rows, err)) return false;
    segs_.clear();
    for (int i = 0; i < seg_count; ++i) {
        const TpBatchSeg& ts = segs[i];
        if (ts.slot < 0 || ts.slot >= total_slots) {
            segs_.clear();
            err = "TP worker invalid batch slot " + std::to_string(ts.slot);
            return false;
        }
        Session* s = all_sessions[ts.slot];
        s->stale_ = true;
        s->cells_valid_ = std::min(s->cells_valid_, ts.pos0);
        segs_.push_back({s, ts.row0, ts.rows, ts.pos0, ts.keys});
    }
    const int slot = (int) (b.stage_n++ % kStage);
    core::window_sync::host_sync(b.stage_ev[slot]);
    int32_t* io = b.io_h + batch_io_slot_offset(slot, b.w.R);
    std::fill(io, io + 2 * b.w.R, 0);
    std::copy(tokens, tokens + total_rows, io);
    std::copy(positions, positions + total_rows, io + b.w.R);
    adapted_ = adapter_ >= 0;
    for (const Seg& sg : segs_)
        if (adapted_) std::fill_n(io + 2 * b.w.R + sg.row0, sg.rows, sg.s->adapter_);
    cudaMemcpyAsync(b.w.io, io, (size_t) (adapted_ ? 3 : 2) * b.w.R * 4, cudaMemcpyHostToDevice, stream_);
    stage_row_kv(slot, false);
    cudaEventRecord(b.stage_ev[slot], stream_);
    const int head = (m_.head_sharded() && any_head) ? total_rows : 0;
    const int vh = m_.head_sharded() ? vhead : 0;
    bool ok = check(err);
    if (ok) {
        try {
            const bk::PdlScope pdl(true, true);
            if (gmode == TpGraphMode::Replay) {
                const auto it = b.tp_graphs.find(gid);
                if (it == b.tp_graphs.end()) {
                    err = "TP worker missing captured batch graph " + std::to_string(gid);
                    ok = false;
                } else {
                    ok = it->second.launch(stream_, err);
                }
            } else if (gmode == TpGraphMode::Direct) {
                embed_streams(m_.embedding(), b.w.io, total_rows, g_.n_embd, b.w.streams, stream_);
                body(b.w, total_rows, head, 0, true, -1, vh);
            } else {
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    struct CaptureFlagScope {
                        bool& f;
                        explicit CaptureFlagScope(bool& ref) : f(ref) { f = true; }
                        ~CaptureFlagScope() { f = false; }
                    } cap_scope{b.tp_capturing};
                    embed_streams(m_.embedding(), b.w.io, total_rows, g_.n_embd, b.w.streams, stream_);
                    body(b.w, total_rows, head, 0, true, -1, vh);
                    ok = gr.end(stream_, err) && gr.launch(stream_, err);
                }
                if (ok) b.tp_graphs.insert_or_assign(gid, std::move(gr));
                else b.tp_graphs.erase(gid);
            }
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
    }
    m_.experts()->issue_copies();
    m_.experts()->end_window(total_rows, stream_);
    for (const Seg& sg : segs_) {
        sg.s->win_pos_ = sg.pos;
        sg.s->win_rows_ = sg.rows;
        sg.s->win_inplace_ = sg.rows == 1;
        sg.s->win_conv_inplace_ = sg.rows == 1;
        sg.s->win_row0_ = sg.row0;
        sg.s->win_tok_.assign(tokens + sg.row0, tokens + sg.row0 + sg.rows);
        if (ok) {
            sg.s->stale_ = false;
            sg.s->cells_valid_ = sg.pos + sg.rows;
        }
    }
    segs_.clear();
    any_head_ = false;
    batch_vhead_ = 0;
    return ok && check(err) && !m_.experts()->failed(err);
}

bool Session::tp_batch_prompt(Session* const* all_sessions, int total_slots, int total_rows, int chunk_rows,
                              const TpBatchSeg* segs, int seg_count, const int32_t* tokens, const int32_t* positions,
                              std::string& err) {
    if (!prompt_) {
        err = "TP worker batched prompt requires PromptPath";
        return false;
    }
    if (!prompt_->begin_exact(stream_, chunk_rows, 1, err)) return false;
    segs_.clear();
    for (int i = 0; i < seg_count; ++i) {
        const TpBatchSeg& ts = segs[i];
        if (ts.slot < 0 || ts.slot >= total_slots) {
            segs_.clear();
            std::string perr;
            (void) prompt_->end(stream_, perr);
            err = "TP worker invalid batch_prompt slot " + std::to_string(ts.slot);
            return false;
        }
        Session* s = all_sessions[ts.slot];
        s->stale_ = true;
        s->cells_valid_ = std::min(s->cells_valid_, ts.pos0);
        s->hist_.resize((size_t) std::min<int64_t>(ts.pos0, (int64_t) s->hist_.size()));
        segs_.push_back({s, ts.row0, ts.rows, ts.pos0, ts.keys});
    }
    batch_prompt_ = true;
    any_head_ = false;
    batch_vhead_ = 0;
    prompt_->stage_batch(tokens, positions, total_rows, stream_);
    bool ok = check(err);
    if (ok) {
        Work& w = prompt_->work();
        try {
            const int E = g_.n_embd;
            const bool bf16_s = m_.prefill_lt() && E == 3072 && !m_.adapters() && total_rows >= 512;
            if (bf16_s)
                embed_streams_bf16(m_.embedding(), w.io, total_rows, E, reinterpret_cast<uint16_t*>(w.streams), stream_);
            else
                embed_streams(m_.embedding(), w.io, total_rows, E, w.streams, stream_);
            prompt_->start(stream_);
            body(w, total_rows, /*head=*/0, 0, false, -1, 0, 0, {}, bf16_s);
            if (m_.head_sharded()) {
                for (int i = 0; i < seg_count; ++i) {
                    const int h = segs[i].head;
                    if (h <= 0) continue;
                    Session* s = all_sessions[segs[i].slot];
                    const Seg& sg = segs_[(size_t) i];
                    const float* hx = w.hn + (size_t) (sg.row0 + sg.rows - h) * E;
                    run_head(m_.batch().w, hx, h, s->logits_, 0);
                }
            }
            if (m_.mtp()) {
                cudaMemcpyAsync(w.routed, w.hn, (size_t) total_rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
                auto saved_segs = std::move(segs_);
                segs_.clear();
                batch_prompt_ = false;
                for (int i = 0; i < seg_count; ++i) {
                    Session* s = all_sessions[segs[i].slot];
                    const Seg& sg = saved_segs[(size_t) i];
                    if (sg.rows <= 0) continue;
                    const int32_t* seg_tok = tokens + sg.row0;
                    if (sg.pos > 0 && s->mtp_next_ == sg.pos - 1) {
                        cudaMemcpyAsync(s->ds_.w.hn, s->h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                        if (!s->mtp_history(s->w_, sg.pos - 1, 1, seg_tok, s->ds_.w.hn, err)) {
                            ok = false;
                            break;
                        }
                    }
                    if (sg.rows > 1 &&
                        !s->mtp_history(w, sg.pos, sg.rows - 1, seg_tok + 1, w.routed + (size_t) sg.row0 * E, err)) {
                        ok = false;
                        break;
                    }
                    cudaMemcpyAsync(s->h_last_, w.routed + (size_t) (sg.row0 + sg.rows - 1) * E, (size_t) E * 4,
                                    cudaMemcpyDeviceToDevice, stream_);
                    s->mtp_next_ = sg.pos + sg.rows - 1;
                }
                segs_ = std::move(saved_segs);
                batch_prompt_ = true;
            }
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
    }
    if (const cudaError_t ce = cudaStreamSynchronize(stream_); ce != cudaSuccess) {
        (void) core::note_sticky_cuda_error(ce, "mistral5 Session::tp_batch_prompt");
        ok = false;
    }
    std::string perr;
    if (!prompt_->end(stream_, perr)) {
        if (err.empty()) err = perr;
        ok = false;
    }
    for (const Seg& sg : segs_) {
        sg.s->hist_.insert(sg.s->hist_.end(), tokens + sg.row0, tokens + sg.row0 + sg.rows);
        sg.s->win_pos_ = sg.pos + sg.rows;
        sg.s->win_rows_ = 0;
        sg.s->win_inplace_ = false;
        sg.s->win_conv_inplace_ = false;
        sg.s->win_row0_ = 0;
        sg.s->win_tok_.clear();
        if (ok) {
            sg.s->stale_ = false;
            sg.s->cells_valid_ = sg.pos + sg.rows;
        }
    }
    segs_.clear();
    any_head_ = false;
    batch_prompt_ = false;
    batch_vhead_ = 0;
    return ok && check(err);
}

bool Session::tp_exact_head(int row0, int n_rows, bool from_end, std::string& err) {
    if (!m_.head_sharded()) return true;
    const int off = from_end ? (win_rows_ - n_rows) : row0;
    if (!tap_ || off < 0 || off + n_rows > w_.R) {
        err = "TP worker invalid exact_head range";
        return false;
    }
    try {
        run_head(w_, tap_ + (size_t) off * (size_t) g_.n_embd, n_rows, logits_, 0);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return check(err);
}

bool Session::tp_save_running(int64_t pos, std::vector<uint8_t>& out, std::string& err) {
    if (pos < 0 || stale_ || backed_ == 0) {
        err = "TP worker has no valid running state at pos " + std::to_string((long long) pos);
        return false;
    }
    if (!prompt_end(err) || !settle(pos, err)) return false;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "TP worker stream sync failed during save_running";
        return false;
    }
    const size_t gs_b = gs_floats_ * 4;
    const size_t conv_b = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    const size_t mtp_b = m_.mtp() ? (size_t) g_.n_embd * 4 : 0;
    out.resize(gs_b + conv_b + mtp_b);
    if (core::device_copy(out.data(), gs_, gs_b, cudaMemcpyDeviceToHost) != cudaSuccess ||
        core::device_copy(out.data() + gs_b, gconv_, conv_b, cudaMemcpyDeviceToHost) != cudaSuccess ||
        (mtp_b > 0 && core::device_copy(out.data() + gs_b + conv_b, h_last_, mtp_b, cudaMemcpyDeviceToHost) != cudaSuccess)) {
        err = "TP worker device_copy failed during save_running";
        return false;
    }
    return true;
}

bool Session::tp_restore_running(int64_t pos, const std::vector<uint8_t>& in, std::string& err) {
    if (pos < 0) {
        err = "TP worker negative restore position";
        return false;
    }
    if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        err = r.message;
        return false;
    }
    const size_t gs_b = gs_floats_ * 4;
    const size_t conv_b = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    const size_t mtp_b = m_.mtp() ? (size_t) g_.n_embd * 4 : 0;
    if (in.size() != gs_b + conv_b + mtp_b) {
        err = "TP worker checkpoint byte size mismatch";
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        core::device_copy(gs_, in.data(), gs_b, cudaMemcpyHostToDevice) != cudaSuccess ||
        core::device_copy(gconv_, in.data() + gs_b, conv_b, cudaMemcpyHostToDevice) != cudaSuccess ||
        (mtp_b > 0 && core::device_copy(h_last_, in.data() + gs_b + conv_b, mtp_b, cudaMemcpyHostToDevice) != cudaSuccess)) {
        err = "TP worker device_copy failed during restore_running";
        return false;
    }
    win_inplace_ = false;
    win_conv_inplace_ = false;
    model::Result r = running_restored(pos, nullptr);
    if (!r.ok()) {
        err = r.message;
        return false;
    }
    return true;
}

bool Session::tp_restore_cells(int64_t positions, const uint8_t* data, size_t bytes, std::string& err) {
    if (positions < 0 || positions > m_.context() || bytes != cells_bytes(positions)) {
        err = "TP worker invalid restore_cells range";
        return false;
    }
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) {
        err = r.message;
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "TP worker stream sync failed before restore_cells";
        return false;
    }
    cells_valid_ = 0;
    if (bytes > 0) {
        std::vector<std::pair<uint8_t*, int64_t>> ranges;
        if (!kv_layers_.empty()) {
            for (size_t i = 0; i < kv_layers_.size(); ++i) ranges.emplace_back(kv_layers_[i], kv_layer_cs_[i]);
            if (idx_cells_) ranges.emplace_back(idx_cells_, idx_cs_);
            for (uint8_t* idx_p : idx_layers_) ranges.emplace_back(idx_p, kIdxPackedStride);
        } else {
            ranges.emplace_back(cells_, cs_);
            for (uint8_t* idx_p : idx_layers_) ranges.emplace_back(idx_p, kIdxPackedStride);
        }
        size_t off = 0;
        for (const auto& [dev, stride] : ranges) {
            const size_t rb = (size_t) positions * (size_t) stride;
            if (rb > 0 && core::device_copy(dev, data + off, rb, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "TP worker device_copy failed during restore_cells";
                return false;
            }
            off += rb;
        }
    }
    cells_valid_ = positions;
    return true;
}

int Mistral5Model::run_tensor_worker(std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (!tp_.is_worker()) return 1;
    std::vector<Session*> raw_sessions;
    raw_sessions.reserve(sessions.size());
    for (auto& s : sessions) raw_sessions.push_back(static_cast<Session*>(s.get()));
    if (raw_sessions.empty()) {
        basalt::log::error("basalt mistral5", "TP worker started with no sessions");
        return 1;
    }

    WorkerCheckpointLru ckpts;
    WorkerCellLru cell_ckpts;
    std::vector<int32_t> tok_buf;
    std::vector<float> emb_buf;
    std::vector<uint8_t> raw_buf;
    basalt::log::info("basalt mistral5", "TP=2 rank %d worker ready (%zu slot%s, context %lld, CUDA graphs %s)",
                      tp_.tp_rank(), raw_sessions.size(), raw_sessions.size() == 1 ? "" : "s", (long long) ctx_,
                      tp_graph_ok() ? "enabled" : "direct");

    const auto worker_fail = [&](const char* where) -> int {
        core::abort_if_sticky_cuda(where);
        return 1;
    };
    uint64_t kv_refusals = 0;
    std::chrono::steady_clock::time_point kv_refusal_next_line{};
    bool clean_quit = false;
    struct StickyWorkerGuard {
        bool& clean;
        ~StickyWorkerGuard() {
            if (clean) return;
            core::abort_if_sticky_cuda("tp_worker error exit");
            // Rank 0 may be gone or inside a collective, so no teardown here can count on it: the supervisor restarts the
            // pair once this process is gone.
            basalt::log::error("basalt mistral5", "TP worker failed: ending without the CUDA/NCCL teardown");
            core::end_engine(1);
        }
    } sticky_guard{clean_quit};

    for (;;) {
        TpHeader h{};
        std::string err;
        if (!tp_.recv_raw(&h, sizeof(h), err)) {
            basalt::log::error("basalt mistral5", "TP worker control socket closed: %s", err.c_str());
            return worker_fail("tp_worker control socket closed");
        }
        const TpOp op = static_cast<TpOp>(h.op);
        if (op == TpOp::Quit) {
            core::abort_if_sticky_cuda("tp_worker Quit");
            if (stream_[0]) {
                if (const cudaError_t ce = cudaStreamSynchronize(stream_[0]); ce != cudaSuccess) {
                    (void) core::note_sticky_cuda_error(ce, "tp_worker Quit sync");
                    core::abort_if_sticky_cuda("tp_worker Quit sync");
                }
            }
            const uint8_t ack = 1;
            (void) tp_.send_raw(&ack, 1, err);
            basalt::log::info("basalt mistral5", "TP=2 rank %d worker shutting down cleanly", tp_.tp_rank());
            clean_quit = true;
            return 0;
        }
        if (h.slot >= raw_sessions.size()) {
            basalt::log::error("basalt mistral5", "TP worker received out-of-range slot %u (op=%u)",
                               (unsigned) h.slot, (unsigned) h.op);
            return worker_fail("tp_worker out-of-range slot");
        }
        Session& s = *raw_sessions[h.slot];

        switch (op) {
            case TpOp::KvBack: {
                bool refused = false;
                const bool ok = s.tp_kv_back(h.pos, refused, err);
                const uint8_t ack = ok ? kTpAckOk : (refused ? kTpAckRefused : kTpAckFailed);
                const std::string why = err;
                if (!tp_.send_raw(&ack, 1, err)) return worker_fail("tp_worker KvBack send");
                if (ok) break;
                const uint16_t n = (uint16_t) std::min(why.size(), kTpReasonMax);
                if (!tp_.send_raw(&n, sizeof(n), err) || (n > 0 && !tp_.send_raw(why.data(), n, err)))
                    return worker_fail("tp_worker KvBack reason send");
                if (!refused) {
                    basalt::log::error("basalt mistral5", "TP worker kv_back(%lld) failed: %s", (long long) h.pos, why.c_str());
                    return worker_fail("tp_worker KvBack");
                }
                // a swapped slot asks again every round while it waits: one line a second says so
                ++kv_refusals;
                if (const auto now = std::chrono::steady_clock::now(); now >= kv_refusal_next_line) {
                    kv_refusal_next_line = now + std::chrono::seconds(1);
                    basalt::log::warn("basalt mistral5", "TP worker kv_back(%lld) refused (%llu since the start), serving on: %s (%s)",
                                      (long long) h.pos, (unsigned long long) kv_refusals, why.c_str(), s.kv_pool_line().c_str());
                }
                break;
            }
            case TpOp::KvTrim:
                s.tp_kv_trim(h.pos);
                break;
            case TpOp::Settle:
                if (!s.tp_settle(h.pos, err)) {
                    basalt::log::error("basalt mistral5", "TP worker settle(%lld) failed: %s", (long long) h.pos, err.c_str());
                    return 1;
                }
                break;
            case TpOp::HistoryBegin: {
                BatchScratch::History& q = batch_[0]->hist;
                q.on = true;
                q.cap = (int) h.aux;
                q.items.clear(), q.tok.clear(), q.pos.clear();
                q.rows = 0;
                break;
            }
            case TpOp::HistoryFlush: {
                batch_[0]->hist.on = false;
                if (h.flags != 0) {
                    batch_[0]->hist.items.clear();
                    batch_[0]->hist.tok.clear();
                    batch_[0]->hist.pos.clear();
                    batch_[0]->hist.rows = 0;
                    break;
                }
                if (!raw_sessions[0]->tp_history_flush(err)) {
                    basalt::log::error("basalt mistral5", "TP worker history_flush failed: %s", err.c_str());
                    return 1;
                }
                break;
            }
            case TpOp::DraftCtx: {
                tok_buf.resize(h.aux);
                if (h.aux > 0 && !tp_.recv_raw(tok_buf.data(), tok_buf.size() * sizeof(int32_t), err)) {
                    basalt::log::error("basalt mistral5", "TP worker draft_ctx recv failed: %s", err.c_str());
                    return 1;
                }
                tp_apply_draft_ctx(h.pos, tok_buf.data(), (int64_t) h.aux, stream_[0]);
                break;
            }
            case TpOp::PromptEnd:
                if (!s.tp_prompt_end(h.flags != 0, err)) {
                    basalt::log::error("basalt mistral5", "TP worker prompt_end failed: %s", err.c_str());
                    return 1;
                }
                break;
            case TpOp::SetStale:
                s.tp_set_stale(h.flags != 0);
                break;
            case TpOp::Forward: {
                const int rows = (int) h.aux;
                const bool has_embeds = (h.flags & 0x80u) != 0;
                const auto gmode = static_cast<TpGraphMode>(h.flags & 0x7fu);
                if (has_embeds) {
                    emb_buf.resize((size_t) rows * pack_.geo.n_embd);
                    if (!tp_.recv_raw(emb_buf.data(), emb_buf.size() * sizeof(float), err)) {
                        basalt::log::error("basalt mistral5", "TP worker forward embeds recv failed: %s", err.c_str());
                        return 1;
                    }
                    if (!s.tp_forward(nullptr, rows, h.pos, emb_buf.data(), gmode, h.key, err)) {
                        basalt::log::error("basalt mistral5", "TP worker forward embeds failed: %s", err.c_str());
                        return 1;
                    }
                } else {
                    tok_buf.resize((size_t) rows);
                    if (!tp_.recv_raw(tok_buf.data(), tok_buf.size() * sizeof(int32_t), err)) {
                        basalt::log::error("basalt mistral5", "TP worker forward tokens recv failed: %s", err.c_str());
                        return 1;
                    }
                    if (!s.tp_forward(tok_buf.data(), rows, h.pos, nullptr, gmode, h.key, err)) {
                        basalt::log::error("basalt mistral5", "TP worker forward failed: %s", err.c_str());
                        return 1;
                    }
                }
                break;
            }
            case TpOp::PrefillPass: {
                const int rows = (int) h.aux;
                const int R = (int) (h.key >> 32);
                const int S = (int) (uint32_t) h.key;
                const bool has_embeds = (h.flags & 1u) != 0;
                const bool score_head = (h.flags & 2u) != 0;
                if (has_embeds) {
                    emb_buf.resize((size_t) rows * pack_.geo.n_embd);
                    if (!tp_.recv_raw(emb_buf.data(), emb_buf.size() * sizeof(float), err)) {
                        basalt::log::error("basalt mistral5", "TP worker prefill embeds recv failed: %s", err.c_str());
                        return 1;
                    }
                    if (!s.tp_prefill_pass(h.pos, rows, R, S, nullptr, emb_buf.data(), score_head, err)) {
                        basalt::log::error("basalt mistral5", "TP worker prefill embeds failed: %s", err.c_str());
                        return 1;
                    }
                } else {
                    tok_buf.resize((size_t) rows);
                    if (!tp_.recv_raw(tok_buf.data(), tok_buf.size() * sizeof(int32_t), err)) {
                        basalt::log::error("basalt mistral5", "TP worker prefill tokens recv failed: %s", err.c_str());
                        return 1;
                    }
                    if (!s.tp_prefill_pass(h.pos, rows, R, S, tok_buf.data(), nullptr, score_head, err)) {
                        basalt::log::error("basalt mistral5", "TP worker prefill failed: %s", err.c_str());
                        return 1;
                    }
                }
                break;
            }
            case TpOp::DraftBegin: {
                int32_t anchor = 0;
                if (!tp_.recv_raw(&anchor, sizeof(anchor), err)) {
                    basalt::log::error("basalt mistral5", "TP worker draft_begin recv failed: %s", err.c_str());
                    return 1;
                }
                if (!s.tp_draft_begin(anchor, h.pos, (int) h.aux, static_cast<TpGraphMode>(h.flags), h.key, err)) {
                    basalt::log::error("basalt mistral5", "TP worker draft_begin failed: %s", err.c_str());
                    return 1;
                }
                break;
            }
            case TpOp::DraftTail: {
                if (!s.tp_draft_tail((int) h.aux, h.pos, static_cast<TpGraphMode>(h.flags), h.key, err)) {
                    basalt::log::error("basalt mistral5", "TP worker draft_tail failed: %s", err.c_str());
                    return 1;
                }
                break;
            }
            case TpOp::DraftBatch: {
                const int count = (int) h.aux;
                std::vector<TpDraftBatchItem> items((size_t) count);
                if (!tp_.recv_raw(items.data(), items.size() * sizeof(TpDraftBatchItem), err)) {
                    basalt::log::error("basalt mistral5", "TP worker draft_batch recv failed: %s", err.c_str());
                    return 1;
                }
                if (!raw_sessions[0]->tp_draft_batch(raw_sessions.data(), (int) raw_sessions.size(), (int) h.key, h.pos,
                                                     items.data(), count, static_cast<TpGraphMode>(h.flags), err)) {
                    basalt::log::error("basalt mistral5", "TP worker draft_batch failed: %s", err.c_str());
                    return 1;
                }
                break;
            }
            case TpOp::BatchDecode: {
                const int total_rows = (int) h.aux;
                const int nseg = (int) h.key;
                const size_t seg_b = (size_t) nseg * sizeof(TpBatchSeg);
                const size_t tok_b = (size_t) total_rows * sizeof(int32_t);
                raw_buf.resize(seg_b + 2 * tok_b);
                if (!tp_.recv_raw(raw_buf.data(), raw_buf.size(), err)) {
                    basalt::log::error("basalt mistral5", "TP worker batch_decode recv failed: %s", err.c_str());
                    return 1;
                }
                const auto* segs = reinterpret_cast<const TpBatchSeg*>(raw_buf.data());
                const auto* tokens = reinterpret_cast<const int32_t*>(raw_buf.data() + seg_b);
                const auto* positions = reinterpret_cast<const int32_t*>(raw_buf.data() + seg_b + tok_b);
                if (!s.tp_batch_decode(raw_sessions.data(), (int) raw_sessions.size(), total_rows, segs, nseg, tokens,
                                       positions, static_cast<TpGraphMode>(h.flags & 0x03u), (uint64_t) h.pos,
                                       (h.flags & 0x04u) != 0, (int) ((h.flags >> 3) & 0x03u), err)) {
                    basalt::log::error("basalt mistral5", "TP worker batch_decode failed: %s", err.c_str());
                    return 1;
                }
                break;
            }
            case TpOp::BatchPrompt: {
                const int total_rows = (int) h.aux;
                const int chunk_rows = (int) h.pos;
                const int nseg = (int) h.key;
                const size_t seg_b = (size_t) nseg * sizeof(TpBatchSeg);
                const size_t tok_b = (size_t) total_rows * sizeof(int32_t);
                raw_buf.resize(seg_b + 2 * tok_b);
                if (!tp_.recv_raw(raw_buf.data(), raw_buf.size(), err)) {
                    basalt::log::error("basalt mistral5", "TP worker batch_prompt recv failed: %s", err.c_str());
                    return 1;
                }
                const auto* segs = reinterpret_cast<const TpBatchSeg*>(raw_buf.data());
                const auto* tokens = reinterpret_cast<const int32_t*>(raw_buf.data() + seg_b);
                const auto* positions = reinterpret_cast<const int32_t*>(raw_buf.data() + seg_b + tok_b);
                if (!s.tp_batch_prompt(raw_sessions.data(), (int) raw_sessions.size(), total_rows, chunk_rows, segs,
                                       nseg, tokens, positions, err)) {
                    basalt::log::error("basalt mistral5", "TP worker batch_prompt failed: %s", err.c_str());
                    return 1;
                }
                break;
            }
            case TpOp::SaveRunning: {
                std::vector<uint8_t> snap;
                const bool ok = s.tp_save_running(h.pos, snap, err);
                if (ok) ckpts.put(h.key, std::move(snap));
                else basalt::log::warn("basalt mistral5", "TP worker save_running failed: %s", err.c_str());
                const uint8_t ack = ok ? 1 : 0;
                if (!tp_.send_raw(&ack, 1, err)) return 1;
                break;
            }
            case TpOp::RestoreRunning: {
                const std::vector<uint8_t>* snap = ckpts.get(h.key);
                bool ok = snap != nullptr;
                if (!ok) err = "checkpoint id " + std::to_string(h.key) + " evicted on TP worker";
                else ok = s.tp_restore_running(h.pos, *snap, err);
                if (!ok) basalt::log::warn("basalt mistral5", "TP worker restore_running failed: %s", err.c_str());
                const uint8_t ack = ok ? 1 : 0;
                if (!tp_.send_raw(&ack, 1, err)) return 1;
                break;
            }
            case TpOp::SaveCells: {
                const size_t want_b = s.cells_bytes(h.pos);
                uint8_t ack = 0;
                if (cell_ckpts.max_bytes() == 0 || want_b > cell_ckpts.max_bytes()) {
                    ack = 2;   // caching disabled or entry exceeds worker budget
                } else {
                    std::vector<core::ConversationBuffer> cbufs;
                    if (!s.tp_save_cells_local(h.pos, cbufs, err)) {
                        basalt::log::warn("basalt mistral5", "TP worker save_cells failed: %s", err.c_str());
                        ack = 0;
                    } else {
                        ack = cell_ckpts.put(h.key, h.pos, std::move(cbufs)) ? 1 : 2;
                    }
                }
                if (!tp_.send_raw(&ack, 1, err)) return 1;
                break;
            }
            case TpOp::RestoreCells: {
                if (h.flags == 1) {
                    const WorkerCellLru::Entry* e = cell_ckpts.get(h.key);
                    uint8_t ack = 2;   // cache miss -> leader falls back to raw bytes
                    if (e != nullptr && e->positions >= h.pos) {
                        const bool ok = s.tp_restore_cells_local(h.pos, e->bufs, err);
                        if (!ok) basalt::log::warn("basalt mistral5", "TP worker local restore_cells failed: %s", err.c_str());
                        ack = ok ? 1 : 0;
                    }
                    if (!tp_.send_raw(&ack, 1, err)) return 1;
                    break;
                }
                const size_t total_b = (size_t) h.key;
                raw_buf.resize(total_b);
                if (total_b > 0 && !tp_.recv_raw(raw_buf.data(), total_b, err)) {
                    basalt::log::error("basalt mistral5", "TP worker restore_cells recv failed: %s", err.c_str());
                    return 1;
                }
                const bool ok = s.tp_restore_cells(h.pos, raw_buf.data(), total_b, err);
                if (!ok) basalt::log::warn("basalt mistral5", "TP worker restore_cells failed: %s", err.c_str());
                const uint8_t ack = ok ? 1 : 0;
                if (!tp_.send_raw(&ack, 1, err)) return 1;
                break;
            }
            case TpOp::CopyCells: {
                bool ok = false;
                if (h.aux >= raw_sessions.size() || h.aux == h.slot) {
                    err = "invalid source slot for copy_cells";
                } else {
                    ok = s.tp_copy_cells_from(*raw_sessions[h.aux], h.pos, err);
                }
                if (!ok) basalt::log::warn("basalt mistral5", "TP worker copy_cells failed: %s", err.c_str());
                const uint8_t ack = ok ? 1 : 0;
                if (!tp_.send_raw(&ack, 1, err)) return 1;
                break;
            }
            case TpOp::SetLowMemory: {
                int64_t dummy_slots = 0;
                const model::Result r = s.set_low_memory(h.flags != 0, dummy_slots);
                if (!r.ok()) basalt::log::warn("basalt mistral5", "TP worker set_low_memory failed: %s", r.message.c_str());
                const uint8_t ack = r.ok() ? 1 : 0;
                if (!tp_.send_raw(&ack, 1, err)) return 1;
                break;
            }
            case TpOp::ExactHead: {
                if (!s.tp_exact_head((int) h.pos, (int) h.aux, h.flags == 0, err)) {
                    basalt::log::error("basalt mistral5", "TP worker exact_head failed: %s", err.c_str());
                    return worker_fail("tp_worker ExactHead");
                }
                break;
            }
            case TpOp::PromptBegin: {
                bool worker_oom = false;
                const bool ok = prompt_ && prompt_->begin_exact(stream_[0], (int) h.aux, (int) h.pos, err, &worker_oom);
                const uint8_t ack = ok ? kTpAckOk : (worker_oom ? kTpAckRefused : kTpAckFailed);
                if (!ok && !worker_oom)
                    basalt::log::error("basalt mistral5", "TP worker prompt_begin(%u x %lld) failed: %s",
                                       (unsigned) h.aux, (long long) h.pos, err.c_str());
                if (worker_oom)
                    basalt::log::warn("basalt mistral5", "TP worker prompt_begin(%u x %lld) refused, serving on: %s", (unsigned) h.aux,
                                      (long long) h.pos, err.c_str());
                if (!tp_.send_raw(&ack, 1, err)) return worker_fail("tp_worker PromptBegin send");
                if (!ok && !worker_oom) return worker_fail("tp_worker PromptBegin");
                break;
            }
            case TpOp::Quit:
                break;
        }
    }
}

}  // namespace basalt::models::mistral5
