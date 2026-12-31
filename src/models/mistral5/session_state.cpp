// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (every cache's of a position side by side in one range) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/decode_copies_state.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"
#include "models/mistral5/kv_ensure.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/tp_experts.hpp"
#include "models/mistral5/tp_worker.hpp"

#include "basalt/core/cell_copy.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d35;   // a conversation image of this model's cells: the range's bytes as they lie
}

bool Session::ensure(int64_t positions, bool& refused, std::string& err) {
    if (m_.tp2()) return ensure_tp2(positions, refused, err);
    refused = false;
    if (positions <= backed_) return true;
    const int64_t prev_backed = backed_;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    struct IdleGuard {
        Session& s;
        bool armed = false;
        ~IdleGuard() {
            if (armed && s.backed_ == 0 && s.pk_.backed() > 0) s.pk_.trim(0, s.m_.kv_pool());
        }
    } idle_guard{*this, m_.claim_idle_kv(this)};
    core::SharedKvPool& pool = m_.kv_pool();
    const auto pool_short_for = [&] {
        const std::lock_guard<std::mutex> lk(pool.mu);
        return pk_.growth(positions) > pool.pool.free();
    };
    if (pool_short_for()) {
        m_.reclaim_idle_kv(this, pk_.growth(positions), 0, 0, false);
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = pk_.growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    // the card short of room: the tier's grown slots close, then copies-only tiers lend part or all of their copies;
    // when expert homes keep nothing lendable, KV growth eats into the soft prompt reserve down to free_floor() rather
    // than refusing the conversation (what the cells leave, the tier takes back via restore_tier).
    core::ExpertTier* const tier = m_.tier();
    const bool has_homes = tier->main_card_homes() > 0;
    KvEnsureState st;
    for (;;) {
        bool short_pool = false;
        std::string e;
        const uint64_t prompt_room = m_.prompt_room();   // read again each attempt: ending the prompt frees its buffers
        const uint64_t shrinkable_ext = kv_ensure_shrinkable_ext(tier->frozen(), !has_homes && tier->partial_lend(), tier->mapped_ext());
        const uint64_t keep_free =
            kv_ensure_keep_free(tier->free_floor(), prompt_room, st, m_.experts()->copy_bytes(), shrinkable_ext);
        if (pk_.back(positions, pool, stream_, short_pool, e, keep_free)) break;
        bool pool_short = false;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_short = pk_.growth(positions) > pool.pool.free();
        }
        if (pool_short || !pk_.usable()) {   // the pool is short (refused), or a map failed for another reason than room
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = pool_short;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + e;
            return false;
        }
        // Reclaim empty idle-kept slot state first, then return optional decode copies before disturbing the tier.
        if (m_.reclaim_idle_kv(this, 0, pk_.growth(positions), keep_free, true)) continue;
        if (m_.experts()->copy_bytes()) {
            if (!m_.experts()->release_copies(stream_, err)) return false;
            continue;
        }
        // When elastic ext_ holds part of the prompt reserve, try dropping only the leftover soft prompt slack before
        // shrinking and reloading the whole ext_ arena (still shrinking if free_floor itself is short).
        if (has_homes && shrinkable_ext > 0 && st.keep_prompt && prompt_room > shrinkable_ext) {
            st.keep_prompt = false;
            continue;
        }
        const KvEnsureStep step = kv_ensure_next_step(st, tier->frozen(), has_homes, tier->partial_lend(), prompt_room);
        if (step == KvEnsureStep::DropPromptRoom) {
            st.keep_prompt = false;
            continue;
        }
        if (step == KvEnsureStep::Refuse) {
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = true;
            size_t fr = 0, tot = 0;
            if (core::gpu_mem_info(&fr, &tot) != cudaSuccess) (void) cudaGetLastError();
            err = "the caches cannot grow to " + std::to_string(positions) + " positions (" + std::to_string(pk_.growth(positions) >> 20) +
                  " MiB, " + std::to_string(fr >> 20) + " MiB free): " + e +
                  "; a smaller --max-context leaves more for the expert tier";
            return false;
        }
        if (!prompt_end(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        m_.prompt().release_cached();
        if (m_.tp_leader()) {
            TpHeader ph{};
            ph.op = (uint8_t) TpOp::PromptEnd;
            ph.flags = 1u;
            ph.slot = (uint16_t) slot_id_;
            if (!m_.tp_send(ph, nullptr, 0, false, &err)) return false;
        }
        if (step == KvEnsureStep::Shrink) {
            tier->shrink();
            st.shrunk = true;
            st.attempt = 1;
        } else if (step == KvEnsureStep::PartialLend && tier->lend(pk_.growth(positions) + (st.keep_prompt ? prompt_room : 0))) {
            st.lent = true;
            st.attempt = 2;
        } else {
            std::string r;
            if (st.lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
            tier->lend_all();
            st.lent = true;
            st.attempt = 3;
        }
        tier->settle();   // the slots given up are unmapped once their experts' copies landed
        if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }
    backed_ = positions;
    idle_guard.armed = false;
    if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
    if (m_.tp_leader() && !tp_peer_kv_back(positions, refused, err)) {
        if (!refused) return false;
        // Rank 1 backs what it did before: give this rank's new cells back too, so both ranks hold the same positions and
        // the pool counts only what the pair can use.
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            refused = false;
            err = "the session stream failed after rank 1 refused KV growth: " + err;
            return false;
        }
        const uint64_t had = pk_.backing();
        pk_.trim(prev_backed, pool);
        backed_ = prev_backed;
        if (pk_.backing() < had && m_.experts()) m_.experts()->rearm_copies();
        return false;
    }
    return true;
}

bool Session::tp_peer_kv_back(int64_t positions, bool& refused, std::string& err) {
    refused = false;
    TpHeader h{};
    h.op = (uint8_t) TpOp::KvBack;
    h.slot = (uint16_t) slot_id_;
    h.pos = positions;
    core::TensorComm& comm = m_.tp_comm();
    uint8_t ack = kTpAckFailed;
    if (!comm.send_raw(&h, sizeof(h), err) || !comm.recv_raw(&ack, 1, err)) return false;
    if (ack == kTpAckOk) return true;
    uint16_t n = 0;
    if (!comm.recv_raw(&n, sizeof(n), err)) return false;
    if (n > kTpReasonMax) {
        err = "TP rank 1 answered KV growth out of step";
        return false;
    }
    std::string why((size_t) n, '\0');
    if (n > 0 && !comm.recv_raw(why.data(), n, err)) return false;
    refused = ack == kTpAckRefused;
    err = std::string("TP rank 1 ") + (refused ? "refused" : "failed") + " KV growth to " + std::to_string(positions) +
          " positions: " + (why.empty() ? "no reason given" : why);
    return false;
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false;
    std::string err;
    if (ensure(positions, refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
}

model::Result Session::kv_back(int64_t positions) { return ensured(positions); }

uint64_t Session::kv_room_wanted(int64_t positions) {
    if (m_.tp2() ? tp_prompt_->began() : prompt_->began()) return 0;
    if (m_.tp2()) {
        TpExpertStore* const ex = m_.tp_experts();
        if (!ex) return 0;
        const auto net_grow = [](uint64_t g, uint64_t held) { return g > held ? g - held : 0; };
        size_t fr[2] = {}, tot[2] = {};
        bool ok[2] = {};
        m_.tp_worker().run_pair(
            [&] {
                const core::OnDevice on(m_.device(0));
                ok[0] = core::gpu_mem_info(&fr[0], &tot[0]) == cudaSuccess;
                if (!ok[0]) cudaGetLastError();
            },
            [&] {
                ok[1] = core::gpu_mem_info(&fr[1], &tot[1]) == cudaSuccess;
                if (!ok[1]) cudaGetLastError();
            });
        if (!ok[0] || !ok[1]) return 0;
        // Held reservoir floor pages serve growth without allocating new device VRAM.
        const uint64_t grow0 = positions > backed_ ? net_grow(pk_.growth(positions), m_.kv_pool(0).reservoir.free_bytes()) : 0;
        const uint64_t grow1 = positions > backed_ ? net_grow(r1_.pk.growth(positions), m_.kv_pool(1).reservoir.free_bytes()) : 0;
        const uint64_t after0 = fr[0] > grow0 ? fr[0] - grow0 : 0;
        const uint64_t after1 = fr[1] > grow1 ? fr[1] - grow1 : 0;
        if (const uint64_t closed = ex->closed_wanted(after0, after1); closed > 0) return closed;
        if (!ex->frozen()) {
            const uint64_t fl = ex->free_floor();
            uint64_t need = 0;
            if (grow0 > 0 && fr[0] < fl + grow0) need = std::max(need, fl + grow0 - fr[0]);
            if (grow1 > 0 && fr[1] < fl + grow1) need = std::max(need, fl + grow1 - fr[1]);
            if (need > 0) return need;
        }
        return 0;
    }
    core::ExpertTier* const t = m_.tier();
    if (!t) return 0;
    const core::OnDevice on(m_.device());
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint64_t grow = positions > backed_ ? pk_.growth(positions) : 0;
    const uint64_t avail = decode_copies_available_vram(free_b, m_.experts()->copy_bytes(), m_.idle_kept_bytes(this));
    const uint64_t after = avail > grow ? avail - grow : 0;
    if (const uint64_t closed = t->closed_wanted(after); closed > 0) return closed;
    if (!t->frozen() && grow > 0 && avail < t->free_floor() + grow) return t->free_floor() + grow - avail;
    return 0;
}

uint64_t Session::prompt_preempt_wanted(int64_t positions, int64_t prompt_tokens,
                                        const ModelSession* const* idle, int n_idle) {
    if (prompt_tokens <= 0 || m_.tp2() || prompt_->began() || m_.vram_loan()) return 0;
    const uint64_t grow = positions > backed_ ? pk_.growth(positions) : 0;
    uint64_t idle_vram = 0, idle_pool = 0;
    const bool have_idle = idle != nullptr && n_idle > 0;
    if (have_idle) {
        for (int i = 0; i < n_idle; ++i) {
            const auto* other = dynamic_cast<const Session*>(idle[i]);
            if (!other || &other->m_ != &m_ || other == this) continue;
            idle_vram += other->pk_.device_backing();
            idle_pool += other->pk_.pool_held();
        }
        if (idle_vram == 0 && idle_pool == 0) return 0;
    }
    // Park unripe idle slots losslessly before ensure() hits KV pool refusal.
    if (grow > 0) {
        core::SharedKvPool& pool = m_.kv_pool();
        uint64_t pool_free = 0;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_free = pool.pool.free();
        }
        const uint64_t avail_pool = pool_free + m_.idle_kept_bytes(this);
        if (grow > avail_pool && (!have_idle || idle_pool > 0)) return grow - avail_pool;
    }
    // Short prompts run through decode windows rather than PromptPath::begin().
    if (prompt_tokens <= chunk_from()) return 0;
    if (have_idle && idle_vram == 0) return 0;
    core::ExpertTier* const t = m_.tier();
    if (!t) return 0;
    const core::OnDevice on(m_.device());
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint64_t res_free = m_.kv_pool().reservoir.free_bytes();
    const uint64_t net_grow = grow > res_free ? grow - res_free : 0;
    const uint64_t avail = decode_copies_available_vram(free_b, m_.experts()->copy_bytes(), m_.idle_kept_bytes(this));
    const uint64_t shortfall = prompt_->room_shortfall(prompt_tokens, avail, net_grow);
    if (shortfall == 0) return 0;
    // With a held KV floor, parking idle KV frees driver VRAM only above the floor (or offsets net_grow via the floor).
    const core::KvReservoir& r = m_.kv_pool().reservoir;
    if (r.active() && r.floor_bytes() > 0 && r.owned_bytes() <= r.floor_bytes() && net_grow == 0) return 0;
    return shortfall;
}

uint64_t Session::release_idle_kv_locked() {
    if (!idle_kept_) return 0;
    const uint64_t had = pk_.backing();
    pk_.trim(0, m_.kv_pool());
    idle_kept_ = false;
    backed_ = 0;
    const uint64_t freed = had > pk_.backing() ? had - pk_.backing() : 0;
    if (freed > 0 && m_.experts()) m_.experts()->rearm_copies();
    return freed;
}

void Session::kv_trim(int64_t positions) {
    if (m_.tp2()) {
        kv_trim_tp2(positions);
        return;
    }
    positions = std::max<int64_t>(positions, 0);
    cells_valid_ = std::min(cells_valid_, positions);
    if (m_.vram_loan()) {
        if (positions == 0) stale_ = false;
        return;   // keep the backing promised to this slot for the duration of the loan
    }
    if (positions >= backed_) return;
    if (m_.tp_leader()) {
        TpHeader h{};
        h.op = (uint8_t) TpOp::KvTrim;
        h.slot = (uint16_t) slot_id_;
        h.pos = positions;
        (void) m_.tp_send(h, nullptr, 0, false);
    }
    cudaStreamSynchronize(stream_);
    const uint64_t had = pk_.backing();
    if (idle_kv_keep_on_trim(positions, m_.slots(), pk_.usable(), m_.vram_loan())) {
        {
            const std::lock_guard<std::mutex> lk(m_.sessions_mu());
            // Keep fixed state and the first cell granule mapped for immediate slot reuse;
            // excess cell granules return now, and reclaim_idle_kv() releases the rest on pressure.
            pk_.trim(1, m_.kv_pool());
            backed_ = 0;
            idle_kept_ = pk_.backed() > 0;
            stale_ = false;
        }
        if (pk_.backing() < had && m_.experts()) m_.experts()->rearm_copies();
        return;
    }
    if (positions == 0) {
        const std::lock_guard<std::mutex> lk(m_.sessions_mu());
        idle_kept_ = false;
    }
    pk_.trim(positions, m_.kv_pool());
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
    if (pk_.backing() < had && m_.experts()) m_.experts()->rearm_copies();
}

bool Session::evict_graphs(int64_t keep_keys) {
    const core::OnDevice on(m_.device());
    bool removed = false;
    if (keep_keys < 0) {
        removed = !graphs_.empty() || !ds_.graphs.empty();
        graphs_.clear();
        ds_.graphs.clear();
    } else {
        for (auto it = graphs_.begin(); it != graphs_.end();) {
            if (single_window_graph_keys(it->first) != keep_keys) {
                it = graphs_.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        for (auto it = ds_.graphs.begin(); it != ds_.graphs.end();) {
            if (draft_graph_keys(it->first) != keep_keys) {
                it = ds_.graphs.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
    }
    if (keep_keys < 0 || removed) {
        nocapture_.clear();
        ds_nocapture_.clear();
    }
    if (removed) (void) cudaDeviceGraphMemTrim(m_.device());
    return removed;
}

void Session::kv_room_take() {
    if (m_.tp2() ? tp_prompt_->began() : prompt_->began()) return;
    if (m_.tp2()) {
        TpExpertStore* const ex = m_.tp_experts();
        if (!ex || ex->closed_wanted(0, 0) == 0) return;
        size_t fr[2] = {}, tot[2] = {};
        bool ok[2] = {};
        m_.tp_worker().run_pair(
            [&] {
                const core::OnDevice on(m_.device(0));
                ok[0] = core::gpu_mem_info(&fr[0], &tot[0]) == cudaSuccess;
                if (!ok[0]) cudaGetLastError();
            },
            [&] {
                ok[1] = core::gpu_mem_info(&fr[1], &tot[1]) == cudaSuccess;
                if (!ok[1]) cudaGetLastError();
            });
        if (!ok[0] || !ok[1] || (fr[0] <= ex->free_floor() && fr[1] <= ex->free_floor())) return;
        m_.tp_worker().run_pair(
            [&] { const core::OnDevice on(m_.device(0)); cudaDeviceSynchronize(); },
            [&] { cudaDeviceSynchronize(); });
        const uint64_t before = ex->gpu_bytes(-1);
        std::string r, e;
        if (!ex->reclaim(m_.tp_worker(), r, true)) {
            basalt::log::warn("basalt mistral5", "the tensor pair's expert copies stay closed: %s", r.c_str());
        } else if (ex->gpu_bytes(-1) != before) {
            if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), e))
                basalt::log::warn("basalt mistral5", "the tensor pair's expert tables after a reclaim: %s", e.c_str());
            else
                m_.tp_worker().run_pair(
                    [&] { const core::OnDevice on(m_.device(0)); cudaStreamSynchronize(stream_); },
                    [&] { cudaStreamSynchronize(r1_.stream); });
        }
        return;
    }
    core::ExpertTier* const t = m_.tier();
    if (!t || !m_.experts()) return;
    if (t->closed_wanted(0) == 0) {
        m_.experts()->rearm_copies();
        return;
    }
    m_.reclaim_idle_kv(nullptr, UINT64_MAX, 0, 0, false);
    const core::OnDevice on(m_.device());
    cudaDeviceSynchronize();
    std::string e;
    if (!prompt_->restore_tier(stream_, e)) basalt::log::warn("basalt mistral5", "VRAM expert tier stays closed: %s", e.c_str());
}

std::string Session::kv_pool_line() const {
    char line[200];
    if (m_.tp2()) {
        const core::KvPool& p0 = m_.kv_pool(0).pool;
        const core::KvPool& p1 = m_.kv_pool(1).pool;
        std::snprintf(line, sizeof line, "KV pool %.0f/%.0f of %.0f/%.0f MiB free, this slot backs %.0f/%.0f MiB",
                      (double) p0.free() / 1048576.0, (double) p1.free() / 1048576.0,
                      (double) p0.budget() / 1048576.0, (double) p1.budget() / 1048576.0,
                      (double) pk_.backing() / 1048576.0, (double) r1_.pk.backing() / 1048576.0);
        return line;
    }
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) pk_.backing() / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (pk_.empty()) return -1;
    if (positions > m_.context()) return 0;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    int first = pk_.fits_after(positions, m_.kv_pool(), other->pk_);
    if (!m_.tp2()) {
        if (first == 0) {
            const uint64_t reclaimable = m_.idle_kept_bytes(this, other);
            if (reclaimable > 0) {
                const std::lock_guard<std::mutex> lk(m_.kv_pool().mu);
                const uint64_t need = positions > pk_.backed() ? pk_.growth(positions) : 0;
                if (idle_kv_fits_after(m_.kv_pool().pool.free(), other->pk_.pool_held(), reclaimable, need)) first = 1;
            }
        }
        return first;
    }
    if (first == 0) return first;
    if (r1_.pk.empty()) return -1;
    return kv_pair_fits_after(first, r1_.pk.fits_after(positions, m_.kv_pool(1), other->r1_.pk));
}

// The cells and the state are all on the main card (a peer card holds experts only; a tensor pair holds the same cells on
// each card), so the INFO cards= line and basalt_gpu_memory_part_bytes{part="kv"} carry what the slot maps: an idle slot's
// cached conversation too, which basalt_kv_cache_used_tokens leaves out.
std::vector<Session::CardKv> Session::kv_by_card() const {
    if (m_.tp2()) return {{m_.device(0), pk_.backing()}, {m_.device(1), r1_.pk.backing()}};
    return {{m_.device(), pk_.backing()}};
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    if (m_.tp2()) {
        std::vector<CardKv> out;
        if (const uint64_t h0 = m_.kv_pool(0).reservoir.free_bytes(); h0 > 0) out.push_back({m_.device(0), h0});
        if (const uint64_t h1 = m_.kv_pool(1).reservoir.free_bytes(); h1 > 0) out.push_back({m_.device(1), h1});
        return out;
    }
    const uint64_t held = m_.kv_pool().reservoir.free_bytes();
    if (held == 0) return {};
    return {{m_.device(), held}};
}

// The running state: the DeltaProduct layers' kept states and convolution histories, and the MTP block's last final state.
// It is the state at the conversation's settled position: a save first moves the kept state on by the last window's
// kept rows.
size_t Session::running_bytes() const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    const size_t one = gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
    if (m_.tp2()) return 4 + 2 * one;   // a tensor pair: its 4-byte head, then each card's half of the heads
    return (m_.tp_active() ? sizeof(uint64_t) : 0) + one;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative checkpoint position"};
    std::string err;
    if (save) {
        if (stale_ || backed_ == 0) return {model::Status::Error, "mistral5: the conversation has no state to save"};
        if (!prompt_end(err) || !settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    } else if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        return r;
    }
    running_view(st);
    if (m_.tp_active()) {
        st.head.assign(sizeof(uint64_t), 0);
        if (save && m_.tp_leader()) {
            const uint64_t ckpt_id = m_.next_tp_ckpt_id();
            std::memcpy(st.head.data(), &ckpt_id, sizeof(ckpt_id));
            TpHeader h{};
            h.op = (uint8_t) TpOp::SaveRunning;
            h.slot = (uint16_t) slot_id_;
            h.pos = pos;
            h.key = ckpt_id;
            if (!m_.tp_send(h, nullptr, 0, true, &err))
                return {model::Status::Error, "mistral5 tp save_running: " + err};
        }
    }
    return {};
}

// The caller has settled the window or completed a whole prompt pass on this stream.
void Session::running_view(core::RunningState& st) const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    st.regions.push_back({gs_, gs_floats_ * 4});
    st.regions.push_back({gconv_, conv});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    st.stream = stream_;
    if (m_.tp2()) {
        st.head = {'T', 'P', '2', 1};
        st.peer_regions.push_back({r1_.gs, gs_floats_ * 4});
        st.peer_regions.push_back({r1_.gconv, conv});
        if (m_.mtp()) st.peer_regions.push_back({r1_.h_last, (size_t) g_.n_embd * 4});
        st.peer_stream = r1_.stream;
        st.peer_device = m_.device(1);
    }
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
    if (pos > cells_valid_) return {model::Status::Error, "mistral5: restored checkpoint past valid cells"};
    if (m_.tp2() && (!head || head[0] != 'T' || head[1] != 'P' || head[2] != '2' || head[3] != 1))
        return {model::Status::Error, "mistral5: the checkpoint is not a tensor pair's running state"};
    if (m_.tp_leader()) {
        uint64_t ckpt_id = 0;
        if (head) std::memcpy(&ckpt_id, head, sizeof(ckpt_id));
        TpHeader h{};
        h.op = (uint8_t) TpOp::RestoreRunning;
        h.slot = (uint16_t) slot_id_;
        h.pos = pos;
        h.key = ckpt_id;
        std::string err;
        if (!m_.tp_send(h, nullptr, 0, true, &err))
            return {model::Status::Error, "mistral5 tp restore_running: " + err};
    }
    cells_valid_ = pos;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    head_full_ = true;
    stale_ = false;
    return {};
}

// An FP8 row and an int8 row have the same bytes: nothing in a conversation's file tells which its cells hold. A file
// without words is from before there were any, and may be of either format.
bool Session::disk_identity_extra(std::string& out) const {
    out = std::string("kv ") + kv_name(m_.kv_fmt());
    return true;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    return save_park_cells(kv, positions, nullptr);
}

std::vector<size_t> Session::park_prefault_sizes(int64_t positions) const {
    // The prompt may not have backed these positions yet. Match save_park_cells()'s buffer layout.
    std::vector<size_t> sizes;
    if (positions > 0 && positions <= m_.context()) {
        if (!kv_layers_.empty()) {
            for (int64_t stride : kv_layer_cs_)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) stride);
            if (idx_cells_)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) idx_cs_);
            for (size_t i = 0; i < idx_layers_.size(); ++i)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) kIdxPackedStride);
        } else {
            core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) cs_);
            for (size_t i = 0; i < idx_layers_.size(); ++i)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) kIdxPackedStride);
        }
    }
    return sizes;
}

namespace {

bool uma_direct_copy_ok(int device) {
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("MISTRAL5_UMA_KV_COPY");
        if (e && e[0] == '0') {
            cached = 0;
        } else {
            int integrated = 0, pageable = 0;
            cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device);
            cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device);
            cached = (integrated && pageable) ? 1 : 0;
        }
    }
    return cached != 0;
}

}  // namespace

bool Session::tp_save_cells_local(int64_t positions, std::vector<core::ConversationBuffer>& out, std::string& err) {
    std::vector<core::ConversationKv> tmp;
    model::Result r = save_park_cells(tmp, positions, nullptr);
    if (!r.ok()) {
        err = r.message;
        return false;
    }
    out.clear();
    out.reserve(tmp.size());
    for (auto& k : tmp) out.push_back(std::move(k.k));
    return true;
}

bool Session::tp_restore_cells_local(int64_t positions, const std::vector<core::ConversationBuffer>& in, std::string& err) {
    std::vector<std::pair<uint8_t*, int64_t>> ranges;
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i) ranges.emplace_back(kv_layers_[i], kv_layer_cs_[i]);
        if (idx_cells_) ranges.emplace_back(idx_cells_, idx_cs_);
        for (uint8_t* idx_p : idx_layers_) ranges.emplace_back(idx_p, kIdxPackedStride);
    } else {
        ranges.emplace_back(cells_, cs_);
        for (uint8_t* idx_p : idx_layers_) ranges.emplace_back(idx_p, kIdxPackedStride);
    }
    if (positions < 0 || positions > m_.context() || in.size() != ranges.size()) {
        err = "invalid local restore_cells range";
        return false;
    }
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (in[i].size() < (size_t) positions * (size_t) ranges[i].second) {
            err = "invalid local restore_cells range size";
            return false;
        }
    }
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) {
        err = r.message;
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session stream failed";
        return false;
    }
    cells_valid_ = 0;
    const bool use_uma = !m_.tp2() && !m_.kv_host_vmm() && uma_direct_copy_ok(m_.device());
    for (size_t i = 0; i < ranges.size(); ++i) {
        uint8_t* ptr = ranges[i].first;
        const size_t total = (size_t) positions * (size_t) ranges[i].second;
        if (use_uma) {
            if (!in[i].visit(0, total, [&](const uint8_t* p, size_t n, size_t at) {
                    uma_copy_bytes(ptr + at, p, n, stream_);
                    return true;
                })) {
                err = "writing the cells back failed";
                return false;
            }
        } else if (!in[i].visit(0, total, [&](const uint8_t* p, size_t n, size_t at) {
                       return core::device_copy(ptr + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
                   })) {
            err = "writing the cells back failed";
            return false;
        }
    }
    if (use_uma && cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "writing the cells back failed";
        return false;
    }
    cells_valid_ = positions;
    return true;
}

model::Result Session::save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                       core::ConversationSegmentPool* pool) {
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    uint64_t cell_id = 0;
    bool sent_tp = false;
    std::string tp_err;
    if (m_.tp_leader() && positions > 0) {
        cell_id = m_.next_tp_ckpt_id();
        TpHeader h{};
        h.op = (uint8_t) TpOp::SaveCells;
        h.slot = (uint16_t) slot_id_;
        h.pos = positions;
        h.key = cell_id;
        if (!m_.tp_comm().send_raw(&h, sizeof(h), tp_err))
            return {model::Status::Error, "mistral5 tp save_cells header: " + tp_err};
        sent_tp = true;
    }
    const auto finish_tp = [&](model::Result local_res) -> model::Result {
        int64_t saved_id = 0;
        if (sent_tp) {
            uint8_t ack = 0;
            std::string rerr;
            if (!m_.tp_comm().recv_raw(&ack, 1, rerr))
                return {model::Status::Error, "mistral5 tp save_cells ack: " + rerr};
            if (ack == 1) saved_id = (int64_t) cell_id;
            else if (ack == 2) saved_id = 0;
            else return {model::Status::Error, "mistral5 tp save_cells: worker failed"};
        }
        if (!local_res.ok()) return local_res;
        if (!kv.empty() && saved_id > 0) kv[0].idx_dim = saved_id;
        return {};
    };
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return finish_tp({model::Status::Error, "mistral5: the session stream failed"});
    kv.clear();
    const bool use_uma = !m_.tp2() && !m_.kv_host_vmm() && uma_direct_copy_ok(m_.device());
    auto save_one = [&](uint8_t* ptr, int64_t stride, const char* what) -> model::Result {
        core::ConversationKv k;
        k.format = kCellFormat;
        k.page_size = 1;
        k.cells = positions;
        k.head_dim = stride;
        k.k.resize_for_overwrite((size_t) positions * (size_t) stride, pool);
        if (use_uma) {
            if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
                    uma_copy_bytes(p, ptr + at, n, stream_);
                    return true;
                }))
                return {model::Status::Error, std::string("mistral5: reading the ") + what + " failed"};
        } else if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::device_copy(p, ptr + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            }))
            return {model::Status::Error, std::string("mistral5: reading the ") + what + " failed"};
        kv.push_back(std::move(k));
        return {};
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (model::Result r = save_one(kv_layers_[i], kv_layer_cs_[i], "cells"); !r.ok()) return finish_tp(r);
        if (idx_cells_)
            if (model::Result r = save_one(idx_cells_, idx_cs_, "indexer cells"); !r.ok()) return finish_tp(r);
        for (uint8_t* idx_p : idx_layers_)
            if (model::Result r = save_one(idx_p, kIdxPackedStride, "indexer cells"); !r.ok()) return finish_tp(r);
    } else {
        if (model::Result r = save_one(cells_, cs_, "cells"); !r.ok()) return finish_tp(r);
        for (uint8_t* idx_p : idx_layers_)
            if (model::Result r = save_one(idx_p, kIdxPackedStride, "indexer cells"); !r.ok()) return finish_tp(r);
    }
    if (use_uma && cudaStreamSynchronize(stream_) != cudaSuccess)
        return finish_tp({model::Status::Error, "mistral5: reading the cells failed"});
    return finish_tp({});
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    const size_t want_n = !kv_layers_.empty() ? kv_layers_.size() + (idx_cells_ ? 1 : 0) + idx_layers_.size()
                                              : 1 + idx_layers_.size();
    if (kv.size() != want_n) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    auto check_one = [&](size_t idx, int64_t stride) {
        return kv[idx].format == kCellFormat && kv[idx].cells >= positions && kv[idx].head_dim == stride &&
               kv[idx].k.size() >= (size_t) positions * (size_t) stride;
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (!check_one(i, kv_layer_cs_[i])) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
        size_t off = kv_layers_.size();
        if (idx_cells_ && !check_one(off++, idx_cs_))
            return {model::Status::Error, "mistral5: a parked conversation has other indexer cells"};
        for (size_t i = 0; i < idx_layers_.size(); ++i)
            if (!check_one(off + i, kIdxPackedStride))
                return {model::Status::Error, "mistral5: a parked conversation has other indexer cells"};
    } else {
        if (!check_one(0, cs_)) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
        for (size_t i = 0; i < idx_layers_.size(); ++i)
            if (!check_one(1 + i, kIdxPackedStride))
                return {model::Status::Error, "mistral5: a parked conversation has other indexer cells"};
    }
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    const uint64_t cell_id = (m_.tp_leader() && positions > 0 && !kv.empty() && kv[0].idx_dim > 0)
                                 ? (uint64_t) kv[0].idx_dim
                                 : 0;
    bool sent_by_id = false;
    std::string tp_err;
    if (cell_id > 0) {
        TpHeader h{};
        h.op = (uint8_t) TpOp::RestoreCells;
        h.flags = 1u;
        h.slot = (uint16_t) slot_id_;
        h.pos = positions;
        h.key = cell_id;
        if (!m_.tp_comm().send_raw(&h, sizeof(h), tp_err))
            return {model::Status::Error, "mistral5 tp restore_cells id header: " + tp_err};
        sent_by_id = true;
    }
    const auto finish_tp_restore = [&](model::Result local_res) -> model::Result {
        if (sent_by_id) {
            uint8_t ack = 0;
            std::string rerr;
            if (!m_.tp_comm().recv_raw(&ack, 1, rerr))
                return {model::Status::Error, "mistral5 tp restore_cells id ack: " + rerr};
            if (ack == 1) return local_res;
            if (ack == 0) return {model::Status::Error, "mistral5 tp restore_cells: worker failed"};
        }
        if (!local_res.ok()) return local_res;
        if (m_.tp_leader()) {
            const size_t total_b = cells_bytes(positions);
            TpHeader h{};
            h.op = (uint8_t) TpOp::RestoreCells;
            h.flags = 0u;
            h.slot = (uint16_t) slot_id_;
            h.pos = positions;
            h.key = (uint64_t) total_b;
            if (!m_.tp_comm().send_raw(&h, sizeof(h), tp_err))
                return {model::Status::Error, "mistral5 tp restore_cells header: " + tp_err};
            std::vector<int64_t> strides;
            if (!kv_layers_.empty()) {
                for (int64_t s : kv_layer_cs_) strides.push_back(s);
                if (idx_cells_) strides.push_back(idx_cs_);
                for (size_t i = 0; i < idx_layers_.size(); ++i) strides.push_back(kIdxPackedStride);
            } else {
                strides.push_back(cs_);
                for (size_t i = 0; i < idx_layers_.size(); ++i) strides.push_back(kIdxPackedStride);
            }
            bool ok = true;
            for (size_t ri = 0; ok && ri < strides.size(); ++ri) {
                const size_t range_b = (size_t) positions * (size_t) strides[ri];
                ok = kv[ri].k.visit(0, range_b, [&](const uint8_t* p, size_t n, size_t) {
                    return m_.tp_comm().send_raw(p, n, tp_err);
                });
            }
            if (!ok) return {model::Status::Error, "mistral5 tp restore_cells payload: " + tp_err};
            uint8_t ack = 0;
            if (!m_.tp_comm().recv_raw(&ack, 1, tp_err) || ack != 1)
                return {model::Status::Error, "mistral5 tp restore_cells ack: " + (tp_err.empty() ? "worker failed" : tp_err)};
        }
        return {};
    };
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return finish_tp_restore({model::Status::Error, "mistral5: the session stream failed"});
    if (m_.tp2()) {
        bool ok1 = false;
        m_.tp_worker().run([&] { ok1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
        if (!ok1) return finish_tp_restore({model::Status::Error, "mistral5: the second card's stream failed"});
    }
    cells_valid_ = 0;
    const bool use_uma = !m_.tp2() && !m_.kv_host_vmm() && uma_direct_copy_ok(m_.device());
    auto load_one = [&](size_t idx, uint8_t* ptr, int64_t stride, const char* what) -> model::Result {
        if (use_uma) {
            if (!kv[idx].k.visit(0, (size_t) positions * (size_t) stride, [&](const uint8_t* p, size_t n, size_t at) {
                    uma_copy_bytes(ptr + at, p, n, stream_);
                    return true;
                }))
                return {model::Status::Error, std::string("mistral5: writing the ") + what + " back failed"};
            return {};
        }
        if (!kv[idx].k.visit(0, (size_t) positions * (size_t) stride, [&](const uint8_t* p, size_t n, size_t at) {
                if (core::device_copy(ptr + at, p, n, cudaMemcpyHostToDevice) != cudaSuccess) return false;
                if (!m_.tp2() || ptr != cells_) return true;
                bool ok1 = false;
                m_.tp_worker().run([&] { ok1 = core::device_copy(r1_.cells + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess; });
                return ok1;
            }))
            return {model::Status::Error, std::string("mistral5: writing the ") + what + " back failed"};
        return {};
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (model::Result r = load_one(i, kv_layers_[i], kv_layer_cs_[i], "cells"); !r.ok())
                return finish_tp_restore(r);
        size_t off = kv_layers_.size();
        if (idx_cells_)
            if (model::Result r = load_one(off++, idx_cells_, idx_cs_, "indexer cells"); !r.ok())
                return finish_tp_restore(r);
        for (size_t i = 0; i < idx_layers_.size(); ++i)
            if (model::Result r = load_one(off + i, idx_layers_[i], kIdxPackedStride, "indexer cells"); !r.ok())
                return finish_tp_restore(r);
    } else {
        if (model::Result r = load_one(0, cells_, cs_, "cells"); !r.ok()) return finish_tp_restore(r);
        for (size_t i = 0; i < idx_layers_.size(); ++i)
            if (model::Result r = load_one(1 + i, idx_layers_[i], kIdxPackedStride, "indexer cells"); !r.ok())
                return finish_tp_restore(r);
    }
    if (use_uma && cudaStreamSynchronize(stream_) != cudaSuccess)
        return finish_tp_restore({model::Status::Error, "mistral5: writing the cells back failed"});
    cells_valid_ = positions;
    return finish_tp_restore({});
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    if (m_.tp2() || m_.kv_host_vmm()) return false;
    const auto* src = dynamic_cast<const Session*>(&from);
    if (!src || src == this || &src->m_ != &m_ ||
        positions < 0 || positions > m_.context() ||
        src->stale_ || positions > src->cells_valid_ || positions > src->backed_ ||
        kv_layers_.size() != src->kv_layers_.size() || kv_layer_cs_ != src->kv_layer_cs_ ||
        idx_layers_.size() != src->idx_layers_.size() || !pk_.usable() || !src->pk_.usable())
        return false;
    if (kv_layers_.empty() && (cs_ == 0 || cs_ != src->cs_ || !cells_ || !src->cells_)) return false;
    return true;
}

bool Session::tp_copy_cells_from(const Session& src, int64_t positions, std::string& err) {
    if (!can_copy_cells_from(src, positions)) {
        err = "incompatible positional caches";
        return false;
    }
    const core::OnDevice on(m_.device());
    core::CellCopyPlan plan;
    plan.add_stream(m_.device(), stream_);
    plan.add_stream(m_.device(), side_);
    plan.add_stream(m_.device(), src.stream_);
    plan.add_stream(m_.device(), src.side_);
    if (positions > 0) {
        if (!kv_layers_.empty()) {
            for (size_t i = 0; i < kv_layers_.size(); ++i)
                plan.contiguous(kv_layers_[i], src.kv_layers_[i], (size_t) positions * (size_t) kv_layer_cs_[i],
                                m_.device(), stream_, src.stream_);
        } else {
            plan.contiguous(cells_, src.cells_, (size_t) positions * (size_t) cs_, m_.device(), stream_, src.stream_);
        }
        for (size_t i = 0; i < idx_layers_.size(); ++i)
            plan.contiguous(idx_layers_[i], src.idx_layers_[i], (size_t) positions * (size_t) kIdxPackedStride,
                            m_.device(), stream_, src.stream_);
    }
    if (!plan.valid(err) || !plan.drain(err)) {
        cells_valid_ = 0;
        return false;
    }
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) {
        err = r.message;
        return false;
    }
    cells_valid_ = 0;
    if (!plan.copy(err)) {
        stale_ = true;
        return false;
    }
    cells_valid_ = positions;
    ds_.pending = 0;
    return true;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::NotImplemented, "mistral5: incompatible positional caches"};
    const auto& src = static_cast<const Session&>(from);
    std::string err;
    bool sent_tp = false;
    if (m_.tp_leader()) {
        TpHeader h{};
        h.op = (uint8_t) TpOp::CopyCells;
        h.slot = (uint16_t) slot_id_;
        h.aux = (uint32_t) src.slot_id();
        h.pos = positions;
        if (!m_.tp_comm().send_raw(&h, sizeof(h), err))
            return {model::Status::Error, "mistral5 tp copy_cells header: " + err};
        sent_tp = true;
    }
    const bool local_ok = tp_copy_cells_from(src, positions, err);
    if (sent_tp) {
        uint8_t ack = 0;
        std::string rerr;
        if (!m_.tp_comm().recv_raw(&ack, 1, rerr) || ack != 1)
            return {model::Status::Error, "mistral5 tp copy_cells: " + (rerr.empty() ? "worker failed" : rerr)};
    }
    if (!local_ok) return {model::Status::Error, "mistral5: " + err};
    return {};
}

}  // namespace basalt::models::mistral5
