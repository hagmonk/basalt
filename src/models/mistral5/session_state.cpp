// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (every cache's of a position side by side in one range) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d35;   // a conversation image of this model's cells: the range's bytes as they lie

// Page-align the address (glibc malloc prepends a 16-byte header on mmap chunks) so madvise does not fail with EINVAL.
void advise_hugepage(void* p, size_t n) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (n < (2ull << 20)) return;
    const uintptr_t base = reinterpret_cast<uintptr_t>(p);
    const uintptr_t aligned = (base + 4095ull) & ~4095ull;
    if (aligned < base + n) madvise(reinterpret_cast<void*>(aligned), (base + n) - aligned, MADV_HUGEPAGE);
#else
    (void) p;
    (void) n;
#endif
}

// Direct GPU copy over host page tables (ATS/HMM) bypasses the 60 GB/s copy engine cap on GB10 UMA (~107 GB/s).
bool has_uma_host_pt() {
    static const bool enabled = []() {
        if (const char* e = std::getenv("MISTRAL5_UMA_KV_COPY")) return e[0] != '0';
        int dev = 0, integrated = 0, host_pt = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&host_pt, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess)
            return false;
        return integrated != 0 && host_pt != 0;
    }();
    return enabled;
}

struct CellTransferPool {
    static constexpr size_t kChunk = 16ull << 20;
    std::mutex mu;
    uint8_t* buf[2] = {nullptr, nullptr};

    // Persistent worker pool avoids per-chunk thread spawn overhead while parallelizing page faults and memcpy.
    std::mutex work_mu;
    std::condition_variable cv, done_cv;
    std::vector<std::thread> workers;
    uint8_t* dst = nullptr;
    const uint8_t* src = nullptr;
    size_t len = 0;
    uint64_t gen = 0;
    int pending = 0;
    int nthreads = 0;
    bool prefault_mode = false;
    bool stop = false;

    bool init_bounce() {
        if (buf[0]) return true;
        if (cudaHostAlloc(&buf[0], kChunk, cudaHostAllocDefault) != cudaSuccess) {
            buf[0] = nullptr;
            return false;
        }
        if (cudaHostAlloc(&buf[1], kChunk, cudaHostAllocDefault) != cudaSuccess) {
            cudaFreeHost(buf[0]);
            buf[0] = buf[1] = nullptr;
            return false;
        }
        return true;
    }

    void ensure_workers() {
        if (nthreads > 0) return;
        const unsigned hc = std::thread::hardware_concurrency();
        nthreads = (int) std::max(1u, std::min(8u, hc ? hc : 1u));
        if (nthreads <= 1) return;
        workers.reserve((size_t) nthreads);
        for (int i = 0; i < nthreads; ++i) {
            workers.emplace_back([this, i]() {
                uint64_t seen = 0;
                for (;;) {
                    uint8_t* d;
                    const uint8_t* s;
                    size_t l;
                    bool pf;
                    {
                        std::unique_lock<std::mutex> lk(work_mu);
                        cv.wait(lk, [&]() { return stop || gen != seen; });
                        if (stop) return;
                        seen = gen;
                        d = dst;
                        s = src;
                        l = len;
                        pf = prefault_mode;
                    }
                    const size_t per = (l + (size_t) nthreads - 1) / (size_t) nthreads;
                    const size_t s0 = (size_t) i * per;
                    if (s0 < l) {
                        const size_t n = std::min(per, l - s0);
                        if (pf) {
                            // Touch 1 byte per 4 KiB page on CPU before GPU write to prevent 0.6 GB/s HMM fault storms.
                            volatile uint8_t* vp = d + s0;
                            for (size_t off = 0; off < n; off += 4096) vp[off] = 0;
                            vp[n - 1] = 0;
                        } else {
                            std::memcpy(d + s0, s + s0, n);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(work_mu);
                        if (--pending == 0) done_cv.notify_one();
                    }
                }
            });
        }
    }

    void run_parallel(uint8_t* d, const uint8_t* s, size_t l, bool pf) {
        if (l < (2ull << 20)) {
            if (pf) {
                volatile uint8_t* vp = d;
                for (size_t off = 0; off < l; off += 4096) vp[off] = 0;
                if (l > 0) vp[l - 1] = 0;
            } else {
                std::memcpy(d, s, l);
            }
            return;
        }
        ensure_workers();
        if (nthreads <= 1) {
            if (pf) {
                volatile uint8_t* vp = d;
                for (size_t off = 0; off < l; off += 4096) vp[off] = 0;
                vp[l - 1] = 0;
            } else {
                std::memcpy(d, s, l);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(work_mu);
            dst = d;
            src = s;
            len = l;
            prefault_mode = pf;
            pending = nthreads;
            ++gen;
        }
        cv.notify_all();
        std::unique_lock<std::mutex> lk(work_mu);
        done_cv.wait(lk, [&]() { return pending == 0; });
    }

    void copy(uint8_t* d, const uint8_t* s, size_t l) { run_parallel(d, s, l, false); }
    void prefault(uint8_t* d, size_t l) { run_parallel(d, nullptr, l, true); }

    ~CellTransferPool() {
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(work_mu);
                stop = true;
            }
            cv.notify_all();
            for (auto& w : workers) w.join();
        }
        if (buf[0]) cudaFreeHost(buf[0]);
        if (buf[1]) cudaFreeHost(buf[1]);
    }
};

CellTransferPool& cell_transfer_pool() {
    static CellTransferPool pool;
    return pool;
}
}  // namespace

bool Session::ensure(int64_t positions, bool& refused, std::string& err) {
    refused = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    core::SharedKvPool& pool = m_.kv_pool();
    {
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = pk_.growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    // the card short of room: the tier's grown slots close, then it lends part of its copies, then all of them; what the
    // cells leave it takes back (a prompt's lend stays until the prompt ends)
    core::ExpertTier* const tier = m_.tier();
    bool lent = false;
    for (int attempt = 0;; ++attempt) {
        bool short_pool = false;
        std::string e;
        const uint64_t prompt_room = m_.prompt_room();   // read again each attempt: ending the prompt frees its buffers
        if (pk_.back(positions, pool, stream_, short_pool, e, tier->free_floor() + prompt_room)) break;
        bool pool_short = false;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_short = pk_.growth(positions) > pool.pool.free();
        }
        if (pool_short || !pk_.usable()) {   // the pool is short (refused), or a map failed for another reason than room
            refused = pool_short;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + e;
            return false;
        }
        if (tier->frozen() || attempt == 3) {
            if (lent && !take_back(err)) return false;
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
            ph.flags = 1;
            ph.slot = (uint16_t) slot_id_;
            if (!m_.tp_send(ph, nullptr, 0, false, &err)) return false;
        }
        if (attempt == 0) {
            tier->shrink();
        } else if (attempt == 1 && tier->partial_lend() && tier->lend(pk_.growth(positions) + prompt_room)) {
            lent = true;
        } else {
            std::string r;
            if (lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
            tier->lend_all();
            lent = true;
            attempt = 2;
        }
        tier->settle();   // the slots given up are unmapped once their experts' copies landed
        if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }
    backed_ = positions;
    if (lent && !take_back(err)) return false;
    if (m_.tp_leader()) {
        TpHeader h{};
        h.op = (uint8_t) TpOp::KvBack;
        h.slot = (uint16_t) slot_id_;
        h.pos = positions;
        if (!m_.tp_send(h, nullptr, 0, true, &err)) return false;
    }
    return true;
}

// The tier's copies back where the card has room for them (they refill), its tables rebuilt.
bool Session::take_back(std::string& err) {
    core::ExpertTier* const tier = m_.tier();
    std::string r;
    if (!tier->reclaim(r, true))
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", r.c_str());
    return m_.experts()->prompt_begin(stream_, err) && cudaStreamSynchronize(stream_) == cudaSuccess;
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false;
    std::string err;
    if (ensure(positions, refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
}

model::Result Session::kv_back(int64_t positions) { return ensured(positions); }

void Session::kv_trim(int64_t positions) {
    positions = std::max<int64_t>(positions, 0);
    if (positions >= backed_) return;
    if (m_.tp_leader()) {
        TpHeader h{};
        h.op = (uint8_t) TpOp::KvTrim;
        h.slot = (uint16_t) slot_id_;
        h.pos = positions;
        (void) m_.tp_send(h, nullptr, 0, false);
    }
    cudaStreamSynchronize(stream_);
    pk_.trim(positions, m_.kv_pool());
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) pk_.backing() / 1048576.0);
    return line;
}

// The running state: the DeltaProduct layers' kept states and convolution histories, and the MTP block's last final state.
// It is the state at the conversation's settled position: a save first moves the kept state on by the last window's
// kept rows.
size_t Session::running_bytes() const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    const size_t head = m_.tp_active() ? sizeof(uint64_t) : 0;
    return head + gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative checkpoint position"};
    std::string err;
    if (save) {
        if (stale_ || backed_ == 0) return {model::Status::Error, "mistral5: the conversation has no state to save"};
        if (!prompt_end(err) || !settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
        normalize_gconv();
    } else if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        return r;
    }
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
    st.regions.push_back({gs_, gs_floats_ * 4});
    st.regions.push_back({gconv_, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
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
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    gconv_head_ = 0;
    gconv_inplace_ = false;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    vhead_.record(false, 0);
    stale_ = false;
    return {};
}

bool Session::tp_save_cells_local(int64_t positions, core::ConversationBuffer& out, std::string& err) {
    if (positions < 0 || positions > backed_) {
        err = "positions that were never run";
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session stream failed";
        return false;
    }
    out.resize_for_overwrite((size_t) positions * (size_t) cs_);
    CellTransferPool& bounce = cell_transfer_pool();
    if (has_uma_host_pt()) {
        std::lock_guard<std::mutex> lk(bounce.mu);
        out.visit(0, out.size(), [&](uint8_t* p, size_t n, size_t) {
            advise_hugepage(p, n);
            bounce.prefault(p, n);
            return true;
        });
        if (!out.visit(0, out.size(), [&](uint8_t* p, size_t n, size_t at) {
                uma_copy_bytes(p, cells_ + at, n, stream_);
                return true;
            })) {
            err = "reading the cells back failed";
            return false;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "reading the cells back failed";
            return false;
        }
        return true;
    }
    std::lock_guard<std::mutex> lk(bounce.mu);
    const bool use_bounce = bounce.init_bounce();
    if (!out.visit(0, out.size(), [&](uint8_t* p, size_t n, size_t at) {
            advise_hugepage(p, n);
            if (!use_bounce) return core::device_copy(p, cells_ + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            size_t off = 0;
            int cur = 0;
            const size_t first_len = std::min(n, CellTransferPool::kChunk);
            if (cudaMemcpyAsync(bounce.buf[0], cells_ + at, first_len, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                return false;
            while (off < n) {
                const size_t len = std::min(n - off, CellTransferPool::kChunk);
                const size_t next_off = off + len;
                if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
                if (next_off < n) {
                    const size_t nlen = std::min(n - next_off, CellTransferPool::kChunk);
                    if (cudaMemcpyAsync(bounce.buf[1 - cur], cells_ + at + next_off, nlen, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                        return false;
                }
                bounce.copy(p + off, bounce.buf[cur], len);
                off = next_off;
                cur = 1 - cur;
            }
            return true;
        })) {
        err = "reading the cells back failed";
        return false;
    }
    return true;
}

bool Session::tp_restore_cells_local(int64_t positions, const core::ConversationBuffer& in, std::string& err) {
    if (positions < 0 || positions > m_.context() || in.size() < (size_t) positions * (size_t) cs_) {
        err = "invalid local restore_cells range";
        return false;
    }
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) {
        err = r.message;
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session stream failed";
        return false;
    }
    const size_t total_b = (size_t) positions * (size_t) cs_;
    if (has_uma_host_pt()) {
        if (!in.visit(0, total_b, [&](const uint8_t* p, size_t n, size_t at) {
                uma_copy_bytes(cells_ + at, p, n, stream_);
                return true;
            })) {
            err = "writing the cells back failed";
            return false;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "writing the cells back failed";
            return false;
        }
        return true;
    }
    CellTransferPool& bounce = cell_transfer_pool();
    std::lock_guard<std::mutex> lk(bounce.mu);
    const bool use_bounce = bounce.init_bounce();
    if (!in.visit(0, total_b, [&](const uint8_t* p, size_t n, size_t at) {
            if (!use_bounce) return core::device_copy(cells_ + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            size_t off = 0;
            int cur = 0;
            while (off < n) {
                const size_t len = std::min(n - off, CellTransferPool::kChunk);
                bounce.copy(bounce.buf[cur], p + off, len);
                if (off > 0 && cudaStreamSynchronize(stream_) != cudaSuccess) return false;
                if (cudaMemcpyAsync(cells_ + at + off, bounce.buf[cur], len, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                    return false;
                off += len;
                cur = 1 - cur;
            }
            return cudaStreamSynchronize(stream_) == cudaSuccess;
        })) {
        err = "writing the cells back failed";
        return false;
    }
    return true;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    kv.clear();
    core::ConversationKv k;
    k.format = kCellFormat;
    k.page_size = 1;
    k.cells = positions;
    k.head_dim = cs_;
    uint64_t cell_id = 0;
    bool sent_tp = false;
    std::string err;
    if (m_.tp_leader() && positions > 0) {
        cell_id = m_.next_tp_ckpt_id();
        TpHeader h{};
        h.op = (uint8_t) TpOp::SaveCells;
        h.slot = (uint16_t) slot_id_;
        h.pos = positions;
        h.key = cell_id;
        if (!m_.tp_comm().send_raw(&h, sizeof(h), err))
            return {model::Status::Error, "mistral5 tp save_cells header: " + err};
        sent_tp = true;
    }
    const bool local_ok = tp_save_cells_local(positions, k.k, err);
    if (sent_tp) {
        uint8_t ack = 0;
        std::string rerr;
        if (!m_.tp_comm().recv_raw(&ack, 1, rerr))
            return {model::Status::Error, "mistral5 tp save_cells ack: " + rerr};
        if (ack == 1) k.idx_dim = (int64_t) cell_id;
        else if (ack == 2) k.idx_dim = 0;   // worker skipped caching (budget); raw fallback remains valid
        else return {model::Status::Error, "mistral5 tp save_cells: worker failed"};
    }
    if (!local_ok) return {model::Status::Error, "mistral5: " + err};
    kv.push_back(std::move(k));
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (kv.size() != 1 || kv[0].format != kCellFormat || kv[0].cells != positions || kv[0].head_dim != cs_ ||
        kv[0].k.size() < (size_t) positions * (size_t) cs_)
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    const uint64_t cell_id = (m_.tp_leader() && positions > 0 && kv[0].idx_dim > 0) ? (uint64_t) kv[0].idx_dim : 0;
    bool sent_by_id = false;
    std::string err;
    if (cell_id > 0) {
        TpHeader h{};
        h.op = (uint8_t) TpOp::RestoreCells;
        h.flags = 1;   // restore from worker's local cell LRU by cell_id (parallel with rank 0)
        h.slot = (uint16_t) slot_id_;
        h.pos = positions;
        h.key = cell_id;
        if (!m_.tp_comm().send_raw(&h, sizeof(h), err))
            return {model::Status::Error, "mistral5 tp restore_cells id header: " + err};
        sent_by_id = true;
    }
    const bool local_ok = tp_restore_cells_local(positions, kv[0].k, err);
    if (sent_by_id) {
        uint8_t ack = 0;
        std::string rerr;
        if (!m_.tp_comm().recv_raw(&ack, 1, rerr))
            return {model::Status::Error, "mistral5 tp restore_cells id ack: " + rerr};
        if (ack == 1) {
            if (!local_ok) return {model::Status::Error, "mistral5: " + err};
            return {};
        }
        if (ack == 0) return {model::Status::Error, "mistral5 tp restore_cells: worker failed"};
        // ack == 2: worker evicted cell_id; fall through to raw-bytes transfer below.
    }
    if (!local_ok) return {model::Status::Error, "mistral5: " + err};
    if (m_.tp_leader()) {
        const size_t total_b = (size_t) positions * (size_t) cs_;
        TpHeader h{};
        h.op = (uint8_t) TpOp::RestoreCells;
        h.flags = 0;
        h.slot = (uint16_t) slot_id_;
        h.pos = positions;
        h.key = (uint64_t) total_b;
        if (!m_.tp_comm().send_raw(&h, sizeof(h), err))
            return {model::Status::Error, "mistral5 tp restore_cells header: " + err};
        bool ok = kv[0].k.visit(0, total_b, [&](const uint8_t* p, size_t n, size_t) {
            return m_.tp_comm().send_raw(p, n, err);
        });
        uint8_t ack = 0;
        if (!ok || !m_.tp_comm().recv_raw(&ack, 1, err) || ack != 1)
            return {model::Status::Error, "mistral5 tp restore_cells: " + (err.empty() ? "worker failed" : err)};
    }
    return {};
}

}  // namespace basalt::models::mistral5
