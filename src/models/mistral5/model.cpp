// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to core::ExpertTier, which keeps on the card as
// many as the rest of it holds and the others in RAM.
#include "models/mistral5/model.hpp"
#include "models/mistral5/residency.hpp"

#include "models/mistral5/experts.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/cuda_fatal.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/flag_defaults.hpp"
#include "basalt/models/context_room.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/spec/draft_vocab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <iterator>

namespace basalt::models::mistral5 {
namespace {

// What the start takes after the plan beside the KV pool and the shared scratch (the experts' hand-off, the kernel modules
// a first window loads): the pool's first pages map after it, above the VRAM reserve.
constexpr uint64_t kModuleRoom = 256ull << 20;
constexpr uint64_t kTpGraphRoom = 2ull << 30;   // a TP=2 rank's captured decode, draft and batch windows
// The tier's admission constants and kLayerSlotWeights live in pack.hpp so ExpertTier and TpExpertStore share them.

bool automatic_placement(const model::LoadRequest& req) {
    return automatic_vram_placement(req.expert_cache, req.diag_tier_frozen, req.diag_tier_vram, req.diag_tier_ram);
}

bool automatic_copies(const model::LoadRequest& req) {
    return req.gpus.mode == program::GpuMode::One && automatic_placement(req);
}

// The lendable tail is only usable when the KV array can back lazily (VMM); an eagerly backed
// array would have to fit the whole context beside the copies at startup. Any failure (no cards,
// no device, unsupported VMM, device restore) means no grant: the full reserve is the safe sizing.
bool vmm_lazy_ok(const model::LoadRequest& req) {
    if (req.gpus.cards.empty()) return false;
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) return false;
    const int dev = req.gpus.cards[0].device;
    if (dev == cur) return core::vmm::supported();
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    const bool ok = core::vmm::supported();
    return cudaSetDevice(cur) == cudaSuccess && ok;
}

}  // namespace

int verify_window_rows(const model::LoadRequest& req, int drafts) {
    // A single slot drafting kMaxDrafts verifies kSoloRows rows on one card, on a tensor pair and beside a peer alike.
    // Extended SM121 solo streaks (drafts >= kRows) also need kSoloRows even when --max-running > 1.
    if (((req.sessions <= 1 && drafts == kMaxDrafts) || drafts >= kRows) &&
        (req.gpus.mode == program::GpuMode::One || req.gpus.mode == program::GpuMode::Tensor ||
         req.gpus.mode == program::GpuMode::Peer))
        return kSoloRows;
    return kRows;
}

Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>& layers, uint64_t free_b) {
    Sizing z;
    z.slots = std::max(1, req.sessions);
    z.batch_rows = z.slots > 1 ? std::max(kRows, model::batch_window_rows(z.slots, drafts + 1, kBatchCap)) : 0;
    z.verify_rows = verify_window_rows(req, drafts);
    const bool kv_host_vmm = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    const uint64_t full_row = cell_bytes(g, kv, mtp);
    const uint64_t idx_row = (uint64_t) (g.sdsa_layers() + (mtp ? 1 : 0)) * ((kIdxRowBytes + 15ull) & ~15ull);
    const uint64_t vram_row = kv_host_vmm ? idx_row : full_row;
    z.kv_per_token = vram_row;
    z.kv_host_bytes = kv_host_vmm && full_row > idx_row ? (full_row - idx_row) * (uint64_t) context : 0;
    z.cells = vram_row * (uint64_t) context + (uint64_t) z.slots * (40ull << 20);
    // Admission and the pool still count the whole context. Automatic copies can use the unbacked
    // tail past the default context; Session::ensure returns segments as the cells map. A peer
    // primary with roomy RAM homes is copies-only (0 main-card homes; plan_homes homes places on
    // the main card only when RAM falls short, and those placements keep the tier's lend guards),
    // so the same lendable tail applies there; the temporary decode copies gated by
    // automatic_copies stay single-card only. The VMM probe runs last, inside the slot/context
    // guards, so ineligible starts never touch the device.
    const bool peer_auto = req.gpus.mode == program::GpuMode::Peer && automatic_placement(req);
    if (context > kDefaultContext && z.slots == 1 && (automatic_copies(req) || (peer_auto && vmm_lazy_ok(req))))
        z.lendable = vram_row * (uint64_t) (context - kDefaultContext);
    const uint64_t state = slot_bytes(g, mtp, z.verify_rows);
    const uint64_t state_slack = kv_host_vmm ? (uint64_t) z.slots * (4ull << 20) : 0;
    const uint64_t all_states = (uint64_t) z.slots * state + state_slack;
    z.pool = z.cells + all_states;
    const uint64_t need_states = kv_host_vmm ? all_states : core::policy::slot_state_room(state, z.slots, req.diag_tier_frozen);
    z.need = z.cells + need_states + batch_bytes(g, z.batch_rows, z.verify_rows, context) + kModuleRoom;
    uint64_t one_each = 0;
    for (const ExpertLayer& el : layers) {
        const uint64_t aligned = (el.blob_bytes + 255) / 256 * 256;
        z.slot = std::max(z.slot, aligned);
        one_each += aligned;
    }
    // One text session budgets the full KV beside homes. The image encoder can borrow copies, never fixed homes.
    if (req.vision || z.slots > 1 || req.gpus.cards.size() > 1 ||
        core::policy::staging_possible(free_b, one_each, 2 * z.slot, g.n_expert))
        z.prompt_room = PromptPath::reserve_bytes(g, context);
    z.fill_prompt_room = req.gpus.cards.size() <= 1;
    return z;
}

core::ExpertTier::Reserve tier_reserve(const Sizing& sizing) {
    core::ExpertTier::Reserve res;
    res.copies = sizing.need - sizing.lendable;
    // Prompt buffers for at least an 8K-row chunk and staging for a layer's two-ahead copies of off-card experts.
    res.homes = sizing.need + sizing.prompt_room;
    res.per_off = sizing.prompt_room ? 2 * sizing.slot : 0;
    // Elastic ext_ copy slots live inside the idle prompt workspace during decode and are shrunk on demand by
    // PromptPath::begin(), so beside_homes reserves only the session/KV/scratch room (not the 8K prompt chunk). Beside a
    // second card a prompt closes all of them, and loads them again before its first token: the prompt room stays free there.
    const uint64_t room = sizing.fill_prompt_room ? res.copies : res.homes;
    res.beside_homes = room > kModuleRoom ? room - kModuleRoom : 0;
    res.modules = kModuleRoom;
    return res;
}

uint64_t vhead_bytes(const Geometry& g, const std::vector<ExpertLayer>& experts, const Sizing& sizing,
                     int expert_cache, uint64_t free, uint64_t reserve, int64_t head_rows_override) {
    const int64_t head_rows = head_rows_override > 0 ? head_rows_override : g.n_vocab;
    if (experts.empty() || !basalt::kernels::mx_vhead_supported(g.n_embd, head_rows, 1)) return 0;
    const uint64_t slot = sizing.slot, layers = experts.size();
    const uint64_t bytes = basalt::kernels::mx_vproxy_bytes(g.n_embd, head_rows) + basalt::kernels::mx_vhead_scratch_bytes();
    uint64_t room = sizing.need + (uint64_t) g.n_used * layers * slot;   // the fewest slots the tier opens with
    if (expert_cache > 0) {   // a given count, with what the tier keeps free beside homes (the larger of its reserves)
        const uint64_t n = std::min<uint64_t>((uint64_t) expert_cache / layers, (uint64_t) g.n_expert);
        const core::ExpertTier::Reserve res = tier_reserve(sizing);
        room = std::max(room, res.homes + ((uint64_t) g.n_expert - n) * res.per_off + n * layers * slot);
    }
    return free >= room + reserve + bytes ? bytes : 0;
}

uint64_t vhead_bytes(const Geometry& g, const std::vector<ExpertLayer>& experts, const Sizing& sizing,
                     int expert_cache, uint64_t free, uint64_t reserve) {
    return vhead_bytes(g, experts, sizing, expert_cache, free, reserve, 0);
}

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    core::abort_if_sticky_cuda("~Mistral5Model");
    if (tp2_) {   // the second card's work on its own thread, then the first card's, then the pair's sync objects
        tp_abort_all();
        if (stream_[0]) cudaStreamSynchronize(stream_[0]);
        if (tp_worker_ && tp_worker_->active()) {
            tp_worker_->run([this] {
                if (stream_[1]) cudaStreamSynchronize(stream_[1]);
                batch_[1].reset();
                for (cudaEvent_t e : {fork_ev_[1], join_ev_[1]})
                    if (e) cudaEventDestroy(e);
                if (side_[1]) cudaStreamDestroy(side_[1]);
                if (stream_[1]) cudaStreamDestroy(stream_[1]);
            });
        }
        batch_[0].reset();
        tp_prompt_.reset();
        for (cudaEvent_t e : {fork_ev_[0], join_ev_[0]})
            if (e) cudaEventDestroy(e);
        if (side_[0]) cudaStreamDestroy(side_[0]);
        if (stream_[0]) cudaStreamDestroy(stream_[0]);
        tp_experts_.reset();
        for (basalt::kernels::TpSync* p : {tp_pf_, tp_mtp_, tp_lat_, tp_dec_}) basalt::kernels::tp_sync_free(p);
        if (tp_worker_ && tp_worker_->active()) {
            tp_worker_->run([this] {
                for (void* p : dev_[1]) cudaFree(p);
                dev_[1].clear();
            });
            tp_worker_->stop();
        }
        for (void* p : dev_[0]) cudaFree(p);
        if (dctx_row_host_) cudaFreeHost(dctx_row_host_);
        if (dctx_host_) cudaFreeHost(dctx_host_);
        if (embd_host_) cudaFreeHost(embd_host_);
        if (fd_ >= 0) platform::close_fd(fd_);
        return;
    }
    if (stream_[0]) cudaStreamSynchronize(stream_[0]);
    if (tp_.is_leader()) {
        TpHeader q{};
        q.op = (uint8_t) TpOp::Quit;
        tp_.set_recv_timeout(std::chrono::seconds(5));   // a rank 1 that hangs must not hold rank 0's end
        (void) tp_send(q, nullptr, 0, true);
    }
    // Captured windows hold references to the communicators their collectives run on, and ncclCommDestroy waits until the
    // last such graph is gone (commDestroySync: localPersistentRefs): the graphs go first, or the close never returns.
    // The sessions, whose own graphs do the same, are gone already.
    batch_[0].reset();
    prompt_.reset();
    tp_side_.close();
    tp_.close();
    for (cudaEvent_t e : {fork_ev_[0], join_ev_[0]})
        if (e) cudaEventDestroy(e);
    if (side_[0]) cudaStreamDestroy(side_[0]);
    if (stream_[0]) cudaStreamDestroy(stream_[0]);
    experts_.reset();   // its thread first, then the tier it reads
    tier_.reset();
    if (tier_rows_) cudaFreeHost(tier_rows_);
    if (dctx_host_) cudaFreeHost(dctx_host_);
    for (void* p : dev_[0]) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

model::PeerHooks* Mistral5Model::peer() const { return tp2_ ? nullptr : tier_.get(); }

bool Mistral5Model::experts_off() const {
    return tp2_ ? (tp_experts_ && tp_experts_->off_card()) : (experts_ && experts_->off_card());
}

std::string& draft_vocab_file() {
    static std::string path;
    return path;
}

std::string& tensor_link_mode() {
    static std::string mode;
    return mode;
}

// The MTP head's tokens: --draft-vocab, else the shipped list (one for another vocabulary is skipped); `none` or no list
// leaves the whole head. The list's leading multiple of 16 tokens (the most used first) get their rows on the card, gathered
// from the head at attach.
std::string read_draft_ids(int V, std::vector<int32_t>& ids, std::string& path, std::string& note) {
    path = draft_vocab_file();
    ids.clear();
    note.clear();
    const bool given = !path.empty();
    if (path == "none") return "";
    if (!given) path = platform::install_root() + "/data/draft-vocab/mistral5-mtp.txt";
    if (const std::string e = spec::read_draft_vocab(path, given, V, V, 16, ids, note); !e.empty()) return "--draft-vocab " + path + ": " + e;
    ids.resize(ids.size() / 16 * 16);
    return "";
}

uint64_t draft_head_bytes(const Geometry& g, size_t ids) {
    const int64_t rows = ids ? (int64_t) ids + kDraftCtxRows : (int64_t) g.n_vocab;
    uint64_t sum = core::cuda_malloc_bytes(basalt::kernels::mx_screen_bytes((int) g.n_embd, rows));
    if (ids)
        sum += core::cuda_malloc_bytes(mx8_bytes(rows, g.n_embd)) + core::cuda_malloc_bytes((uint64_t) rows * 4) +
               core::cuda_malloc_bytes((uint64_t) kDraftCtxRows * 4);
    return sum;
}

bool Mistral5Model::draft_vocab(std::string& err) {
    const int V = (int) pack_.geo.n_vocab;
    std::vector<int32_t> ids;
    std::string path, note;
    if (const std::string e = read_draft_ids(V, ids, path, note); !e.empty()) {
        err = e;
        return false;
    }
    if (ids.empty()) {
        basalt::log::info("basalt mistral5", "draft head: the whole vocabulary%s%s", note.empty() ? "" : " (the list is ",
                          note.empty() ? "" : (note + ")").c_str());
        return true;
    }
    // spare rows after the list's: a request's tokens the list lacks (draft_ctx). Until given a token they repeat the
    // list's last row and token, which ties lose to the row itself.
    dbase_ = (int64_t) ids.size();
    dctx_.init(V, ids.data(), dbase_, kDraftCtxRows, kDraftCtxPromptRows);
    ids.resize((size_t) (dbase_ + kDraftCtxRows), ids.back());
    const int64_t n = (int64_t) ids.size(), K = head_[0].K;
    auto* w = static_cast<uint8_t*>(device_buf(mx8_bytes(n, K)));
    auto* map = static_cast<int32_t*>(device_buf((uint64_t) n * 4));
    if (!w || !map || cudaMemcpy(map, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    if (!(dctx_ids_[0] = static_cast<int32_t*>(device_buf((uint64_t) kDraftCtxRows * 4))) ||
        cudaMallocHost((void**) &dctx_host_, (size_t) kDraftCtxRows * 4) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    dhead_[0] = {w, n, K};
    dmap_[0] = map;
    dmap_host_ = std::move(ids);
    basalt::log::info("basalt mistral5", "draft head: %lld of %d tokens (%s, %.0f MiB)", (long long) n, V, path.c_str(),
                      (double) mx8_bytes(n, K) / 1048576.0);
    return true;
}

bool Mistral5Model::read_output_rows(const int32_t* ids, int64_t count, uint8_t* dst_dev, cudaStream_t stream,
                                     std::string& err) const {
    if (count <= 0) return true;
    const int64_t rb = (int64_t) mx8_bytes(1, head_[0].K);
    std::vector<uint8_t> tmp((size_t) count * (size_t) rb);
    for (int64_t i = 0; i < count; ++i) {
        const uint64_t off = output_file_off_ + (uint64_t) ids[i] * (uint64_t) rb;
        uint8_t* dst = tmp.data() + (size_t) i * (size_t) rb;
        int64_t got = 0;
        while (got < rb) {
            const int64_t n = platform::pread(fd_, dst + got, (size_t) (rb - got), off + (uint64_t) got);
            if (n <= 0) {
                err = "failed reading output row " + std::to_string(ids[i]) + " from model pack";
                return false;
            }
            got += n;
        }
    }
    const cudaError_t ce = stream ? cudaMemcpyAsync(dst_dev, tmp.data(), tmp.size(), cudaMemcpyHostToDevice, stream)
                                  : cudaMemcpy(dst_dev, tmp.data(), tmp.size(), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        err = std::string("failed copying output rows to device: ") + cudaGetErrorString(ce);
        return false;
    }
    if (stream && cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "stream sync failed copying output rows";
        return false;
    }
    return true;
}

bool Mistral5Model::tp_send(const TpHeader& h, const void* payload, size_t payload_bytes, bool wait_ack,
                            std::string* err_out) {
    if (!tp_.is_leader()) return true;
    std::string err;
    if (!tp_.send_raw(&h, sizeof(h), err)) {
        if (err_out) *err_out = err;
        return false;
    }
    if (payload_bytes > 0 && payload && !tp_.send_raw(payload, payload_bytes, err)) {
        if (err_out) *err_out = err;
        return false;
    }
    if (wait_ack) {
        uint8_t ack = 0;
        if (!tp_.recv_raw(&ack, 1, err) || ack != 1) {
            if (err_out) *err_out = err.empty() ? "TP worker rank 1 reported failure" : err;
            return false;
        }
    }
    return true;
}

void Mistral5Model::tp_apply_draft_ctx(int64_t at, const int32_t* ids, int64_t k, void* stream) {
    if (k <= 0 || !dhead_[0].w || !head_screen_[0] || !dmap_[0] || !dctx_host_ || !dctx_ids_[0]) return;
    const int64_t rb = (int64_t) mx8_bytes(1, head_[0].K);
    const cudaStream_t s = (cudaStream_t) stream;
    std::copy(ids, ids + k, dctx_host_ + (at - dbase_));
    cudaMemcpyAsync(dctx_ids_[0] + (at - dbase_), dctx_host_ + (at - dbase_), (size_t) k * 4, cudaMemcpyHostToDevice, s);
    if (head_sharded_) {
        std::string rerr;
        if (!read_output_rows(ids, k, const_cast<uint8_t*>(dhead_[0].w) + at * rb, s, rerr))
            basalt::log::warn("basalt mistral5", "draft_ctx read_output_rows: %s", rerr.c_str());
    } else {
        kernels::gather_rows(head_[0].w, rb, dctx_ids_[0] + (at - dbase_), k, const_cast<uint8_t*>(dhead_[0].w) + at * rb, s);
    }
    basalt::kernels::mx_screen_pack_rows(dhead_[0].w, (int) head_[0].K, dhead_[0].rows, at, k, head_screen_[0], s);
    cudaMemcpyAsync(dmap_[0] + at, dctx_ids_[0] + (at - dbase_), (size_t) k * 4, cudaMemcpyDeviceToDevice, s);
}

void Mistral5Model::draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream) {
    if (tp2_) {
        draft_ctx_tp2(prompt, n, pick);
        return;
    }
    if (!dctx_.on() || !head_screen_[0]) return;
    const std::lock_guard<std::mutex> lock(dctx_mu_);
    if (prompt) dctx_.prompt(prompt, n);
    if (pick >= 0) dctx_.note(pick);
    const int64_t at = dbase_ + dctx_.rows();
    const std::vector<int32_t> ids = dctx_.take(prompt ? 1 : kDraftCtxMin, 1);
    if (ids.empty()) return;
    if (tp_.is_leader()) {
        TpHeader h{};
        h.op = (uint8_t) TpOp::DraftCtx;
        h.aux = (uint32_t) ids.size();
        h.pos = at;
        (void) tp_send(h, ids.data(), ids.size() * sizeof(int32_t), false);
    }
    tp_apply_draft_ctx(at, ids.data(), (int64_t) ids.size(), stream);
}

void* Mistral5Model::device_buf(uint64_t bytes, int rank) {
    void* p = nullptr;
    if (rank == 0) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        dev_[0].push_back(p);
        return p;
    }
    tp_worker_->run([&] {   // the second card's allocations on its own thread
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            p = nullptr;
        }
    });
    if (p) dev_[1].push_back(p);
    return p;
}

void* Mistral5Model::dense_buf(uint64_t bytes) {
    if (!dense_arena_) return device_buf(bytes);
    const uint64_t aligned = (bytes + 255) & ~uint64_t(255);
    if (aligned > dense_arena_bytes_ - dense_at_) return nullptr;
    void* p = dense_arena_ + dense_at_;
    dense_at_ += aligned;
    return p;
}

float* Mistral5Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    return small_slice(name, floats, 0, floats, reads, file, err);
}

float* Mistral5Model::small_slice(const std::string& name, uint64_t total_floats, uint64_t off_floats, uint64_t floats,
                                  core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != total_floats * 4 || off_floats + floats > total_floats) {
        err = name + (t ? " is not F32 of " + std::to_string(total_floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = dense_buf(floats * 4);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset + off_floats * 4;
    it.bytes = floats * 4;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return static_cast<float*>(p);
}

float* Mistral5Model::small_sections(const std::string& name, const std::vector<int64_t>& full_sec_rows, int64_t cols,
                                     core::LoadPlan& reads, int file, std::string& err) {
    const int tp = tp_cfg_.active() ? tp_cfg_.tp_size : 1;
    const int rk = tp_cfg_.active() ? tp_cfg_.tp_rank : 0;
    int64_t full_rows = 0, local_rows = 0;
    for (int64_t sr : full_sec_rows) {
        if (sr % tp != 0) {
            err = name + ": section rows not divisible by TP size";
            return nullptr;
        }
        full_rows += sr;
        local_rows += sr / tp;
    }
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != (uint64_t) (full_rows * cols * 4)) {
        err = name + (t ? " is not F32 of " + std::to_string(full_rows * cols) + " values" : " is missing");
        return nullptr;
    }
    uint8_t* p = static_cast<uint8_t*>(dense_buf((uint64_t) (local_rows * cols * 4)));
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    uint64_t f_off = t->offset, d_off = 0;
    for (int64_t sr : full_sec_rows) {
        const uint64_t sec_full_b = (uint64_t) (sr * cols * 4);
        const uint64_t sec_part_b = sec_full_b / (uint64_t) tp;
        core::LoadItem it;
        it.file = file;
        it.off = f_off + (uint64_t) rk * sec_part_b;
        it.bytes = sec_part_b;
        it.dev = p + d_off;
        it.device = device_;
        reads.add(it);
        f_off += sec_full_b;
        d_off += sec_part_b;
    }
    return reinterpret_cast<float*>(p);
}

bool Mistral5Model::mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                        std::string& err) {
    return mx8_sections(name, {rows}, {false}, K, reads, file, m, err);
}

bool Mistral5Model::mx8_sections(const std::string& name, const std::vector<int64_t>& full_sec_rows,
                                 const std::vector<bool>& slice_sec, int64_t K, core::LoadPlan& reads, int file,
                                 Mx8& m, std::string& err) {
    const int tp = tp_cfg_.active() ? tp_cfg_.tp_size : 1;
    const int rk = tp_cfg_.active() ? tp_cfg_.tp_rank : 0;
    int64_t full_rows = 0, local_rows = 0;
    for (size_t i = 0; i < full_sec_rows.size(); ++i) {
        const int64_t sr = full_sec_rows[i];
        const bool sl = tp > 1 && i < slice_sec.size() && slice_sec[i];
        if (sl && sr % tp != 0) {
            err = name + ": section rows not divisible by TP size";
            return false;
        }
        full_rows += sr;
        local_rows += sl ? sr / tp : sr;
    }
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || K % 128 || local_rows % 16 || t->bytes != mx8_bytes(full_rows, K)) {
        err = name + (t ? " is not MXFP8 [" + std::to_string(full_rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    const uint64_t local_b = mx8_bytes(local_rows, K);
    uint8_t* p = static_cast<uint8_t*>(dense_buf(local_b));
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    uint64_t f_off = t->offset, d_off = 0;
    for (size_t i = 0; i < full_sec_rows.size(); ++i) {
        const int64_t sr = full_sec_rows[i];
        const bool sl = tp > 1 && i < slice_sec.size() && slice_sec[i];
        const uint64_t sec_full_b = mx8_bytes(sr, K);
        const uint64_t sec_part_b = sl ? sec_full_b / (uint64_t) tp : sec_full_b;
        core::LoadItem it;
        it.file = file;
        it.off = f_off + (sl ? (uint64_t) rk * sec_part_b : 0);
        it.bytes = sec_part_b;
        it.dev = p + d_off;
        it.device = device_;
        reads.add(it);
        f_off += sec_full_b;
        d_off += sec_part_b;
    }
    m = {p, local_rows, K};
    weight_bytes_ += local_b;
    return true;
}

bool Mistral5Model::mx8_kslice(const std::string& name, int64_t rows, int64_t full_K, core::LoadPlan& reads, int file,
                               Mx8& m, std::string& err) {
    const int tp = tp_cfg_.active() ? tp_cfg_.tp_size : 1;
    const int rk = tp_cfg_.active() ? tp_cfg_.tp_rank : 0;
    if (full_K % (128 * tp) != 0) {
        err = name + ": K=" + std::to_string(full_K) + " not divisible by 128 * TP";
        return false;
    }
    const int64_t local_K = full_K / tp;
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || rows % 16 || t->bytes != mx8_bytes(rows, full_K)) {
        err = name + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(full_K) + "]" : " is missing");
        return false;
    }
    const uint64_t local_b = mx8_bytes(rows, local_K);
    uint8_t* p = static_cast<uint8_t*>(dense_buf(local_b));
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    if (tp > 1) {
        const uint32_t full_rb = (uint32_t) mx8_bytes(1, full_K);
        const uint32_t part_rb = full_rb / (uint32_t) tp;
        it.slice_stride = full_rb;
        it.slice_off = (uint32_t) rk * part_rb;
        it.slice_width = part_rb;
    }
    reads.add(it);
    m = {p, rows, local_K};
    weight_bytes_ += local_b;
    return true;
}

bool Mistral5Model::bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m,
                         std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = dense_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint16_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::bf16_sections(const std::string& name, const std::vector<int64_t>& full_sec_rows, int64_t K,
                                  core::LoadPlan& reads, int file, Bf16& m, std::string& err) {
    const int tp = tp_cfg_.active() ? tp_cfg_.tp_size : 1;
    const int rk = tp_cfg_.active() ? tp_cfg_.tp_rank : 0;
    int64_t full_rows = 0, local_rows = 0;
    for (int64_t sr : full_sec_rows) {
        if (sr % tp != 0) {
            err = name + ": section rows not divisible by TP size";
            return false;
        }
        full_rows += sr;
        local_rows += sr / tp;
    }
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) full_rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(full_rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    const uint64_t local_b = (uint64_t) local_rows * K * 2;
    uint8_t* p = static_cast<uint8_t*>(dense_buf(local_b));
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    uint64_t f_off = t->offset, d_off = 0;
    for (int64_t sr : full_sec_rows) {
        const uint64_t sec_full_b = (uint64_t) sr * K * 2;
        const uint64_t sec_part_b = sec_full_b / (uint64_t) tp;
        core::LoadItem it;
        it.file = file;
        it.off = f_off + (uint64_t) rk * sec_part_b;
        it.bytes = sec_part_b;
        it.dev = p + d_off;
        it.device = device_;
        reads.add(it);
        f_off += sec_full_b;
        d_off += sec_part_b;
    }
    m = {reinterpret_cast<const uint16_t*>(p), local_rows, K, {}};
    weight_bytes_ += local_b;
    return true;
}

bool Mistral5Model::ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err) {
    const std::string n = b + port;
    return (p.read = small(n + "_read", kStreams, reads, file, err)) && (p.write = small(n + "_write", kStreams, reads, file, err)) &&
           (p.retain = small(n + "_retain", kStreams, reads, file, err));
}

bool Mistral5Model::sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, full_qd = (int64_t) full_geo_.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return mx8_sections(b + "attn_qkv", {full_qd, g.head_dim, g.head_dim}, {true, false, false}, E, reads, file, w.qkv, err) &&
           mx8_kslice(b + "attn_out", E, full_qd, reads, file, w.out, err) &&
           mx8(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
           bf16(b + "idx_kw", kw_rows, E, reads, file, w.idx_kw, err) &&
           (w.q_norm = small(b + "idx_q_norm", (uint64_t) E, reads, file, err)) &&
           (w.q_norm_b = small(b + "idx_q_norm_b", (uint64_t) E, reads, file, err)) &&
           (w.k_norm = small(b + "idx_k_norm", (uint64_t) g.idx_dim, reads, file, err)) &&
           (w.k_norm_b = small(b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, file, err));
}

bool Mistral5Model::moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const TensorRef* up = pack_.find(b + "shexp_up");
    const int64_t full_sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    return (w.norm = small(b + "moe_norm", (uint64_t) E, reads, file, err)) &&
           (w.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, reads, file, err)) &&
           (w.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, reads, file, err)) &&
           bf16(b + "moe_router", g.n_expert, E, reads, file, w.router, err) &&
           bf16(b + "moe_lat_down", LT, E, reads, file, w.lat_down, err) && bf16(b + "moe_lat_up", E, LT, reads, file, w.lat_up, err) &&
           mx8_sections(b + "shexp_up", {full_sf}, {true}, E, reads, file, w.sh_up, err) &&
           mx8_kslice(b + "shexp_down", E, full_sf, reads, file, w.sh_down, err);
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "mistral5: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};
    tp_cfg_ = core::TensorTpConfig::from_env();
    full_geo_ = pack_.geo;
    if (!req.adapters.empty()) {   // read before any weight moves
        if (req.gpus.mode == program::GpuMode::Tensor || tp_cfg_.active())
            return {model::Status::Error, core::refuse_settings(kNoAdapters)};
        if (!bank_.read(adapter_places(pack_.geo), req.adapters, err)) return {model::Status::Error, core::refuse_settings("--adapter: " + err)};
        pack_.geo.adapter_rank = std::max(1, bank_.max_rank());
    }
    flags_ = req;
    // the MTP block's experts are the pack's last layer: without the drafter nothing reads them, so the tier leaves them out
    // (idea from #3131 by Amekn)
    if (pack_.geo.mtp_layers == 0 || req.spec < 2) pack_.experts.resize((size_t) pack_.geo.n_moe);
    cudaGetDevice(&device_);
    kv_ = req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (tp_cfg_.active()) {
        if (tp_cfg_.tp_size != 2 || (tp_cfg_.tp_rank != 0 && tp_cfg_.tp_rank != 1))
            return fail("BASALT_TP_SIZE only supports 2 ranks (rank 0 or 1)");
        if (req.gpus.cards.size() > 1)
            return fail("BASALT_TP_SIZE=2 cannot be combined with --gpu-mode peer or --gpu-mode tensor");
        if (req.mmap_experts)
            return {model::Status::Error, core::refuse_settings("--mmap-experts is not supported with BASALT_TP_SIZE=2")};
        if (req.kv_host_vmm)
            return {model::Status::Error, core::refuse_settings("--kv-resident host is not supported with BASALT_TP_SIZE=2")};
        if (full_geo_.gdp.heads % 8 != 0 || full_geo_.n_head % 2 != 0 || (full_geo_.n_ff / 2) % 128 != 0 ||
            full_geo_.n_ff_exp % 256 != 0)
            return fail("model geometry is not divisible for TP=2");
        for (const ExpertLayer& el : pack_.experts)
            if (el.blob_bytes != (uint64_t) full_geo_.n_ff_exp * (full_geo_.n_latent / 32) * 17 +
                                     (uint64_t) full_geo_.n_latent * (full_geo_.n_ff_exp / 32) * 17)
                return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");
        pack_.geo.gdp.heads /= 2;
        pack_.geo.n_head /= 2;
        pack_.geo.n_ff /= 2;
        pack_.geo.n_ff_exp /= 2;
        for (ExpertLayer& el : pack_.experts) el.blob_bytes /= 2;
    }
    kv_host_vmm_ = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    if (req.kv_host_vmm && !kv_host_vmm_)
        basalt::log::warn("basalt mistral5", "--kv-resident host requested, but host NUMA VMM is unavailable; using VRAM KV cells");
    const Geometry& g = pack_.geo;
    local_geo_ = g;
    const bool tensor = req.gpus.cards.size() > 1 && req.gpus.mode == program::GpuMode::Tensor;
    if (req.gpus.cards.size() > 1 && req.gpus.mode != program::GpuMode::Peer && !tensor)
        return fail("a second card runs in --gpu-mode peer or --gpu-mode tensor");
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::duplicate_fd(pack_.file.file()->fd());
    if (fd_ < 0) return fail("cannot duplicate the descriptor for " + path);
    const int file = reads.file_fd(fd_);
    if (tensor) return plan_tp2(req, reads, file);
    const int64_t E = g.n_embd, V = g.n_vocab;

    // the token embedding: BF16 rows in mapped host memory, gathered by the card (in VRAM when host pinning fails)
    {
        const TensorRef* t = pack_.find("token_embd");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) return fail("token_embd is not BF16 [n_vocab][n_embd]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt mistral5", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    // Pack all dense weights into one 256-byte-aligned arena to avoid per-tensor 2 MiB CUDA allocation rounding.
    // Under distributed TP=2, dense weights are sharded per rank so each tensor allocates its local slice directly.
    if (!tp_cfg_.active()) {
        const bool want_mtp = g.mtp_layers > 0 && req.spec >= 2;
        std::string missing;
        dense_arena_bytes_ = dense_weight_bytes(pack_, want_mtp, missing);
        if (!missing.empty()) return fail(missing + " is missing");
        dense_arena_ = static_cast<uint8_t*>(device_buf(dense_arena_bytes_));
        if (!dense_arena_) return fail("out of device memory for dense weights");
        dense_at_ = 0;
    }
    const char* shard_head_env = std::getenv("MISTRAL5_TP_SHARD_HEAD");
    head_sharded_ = tp_cfg_.active() && tp_cfg_.tp_size == 2 && (V % 32 == 0) &&
                    (!shard_head_env || shard_head_env[0] != '0');
    if (const TensorRef* ot = pack_.find("output")) output_file_off_ = ot->offset;
    const bool head_ok = head_sharded_ ? mx8_sections("output", {V}, {true}, E, reads, file, head_[0], err)
                                       : mx8("output", V, E, reads, file, head_[0], err);
    if (!head_ok ||
        !(output_norm_[0] = small("output_norm", (uint64_t) E, reads, file, err)) ||
        !(readout_[0] = small("readout", kStreams, reads, file, err)))
        return fail(err);
    if (head_sharded_) {
        basalt::log::info("basalt mistral5", "TP=2 vocab-parallel head: rank %d owns [%lld, %lld) of %lld rows",
                          tp_cfg_.tp_rank, (long long) (tp_cfg_.tp_rank * head_[0].rows),
                          (long long) ((tp_cfg_.tp_rank + 1) * head_[0].rows), (long long) V);
    }

    const GdpShape& gs = g.gdp;
    const GdpShape& fgs = full_geo_.gdp;
    const int rk = tp_cfg_.active() ? tp_cfg_.tp_rank : 0;
    int n_gdp = 0, n_sdsa = 0;
    blocks_[0].assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w = blocks_[0][i];
        w.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (w.b.kind == Kind::Mlp) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !mx8_sections(b + "ffn_up", {full_geo_.n_ff}, {true}, E, reads, file, w.up, err) ||
                !mx8_kslice(b + "ffn_down", E, full_geo_.n_ff, reads, file, w.down, err))
                return fail(err);
            continue;
        }
        if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(b, "attn", reads, file, w.attn, err)) return fail(err);
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            GdpWeights& d = w.gdp;
            if (!mx8_sections(b + "gdp_in", {fgs.q_cols(), fgs.k_cols(), fgs.v_cols(), fgs.out_cols()},
                              {true, true, true, true}, E, reads, file, d.in, err) ||
                !mx8_kslice(b + "gdp_out", E, fgs.out_cols(), reads, file, d.out, err) ||
                !bf16_sections(b + "gdp_ab", {(int64_t) fgs.heads, (int64_t) fgs.heads * fgs.n}, E, reads, file, d.ab, err) ||
                !(d.conv = small_sections(b + "gdp_conv", {fgs.q_cols(), fgs.k_cols(), fgs.v_cols()}, gs.conv, reads, file, err)) ||
                !(d.a_log = small_slice(b + "gdp_a_log", (uint64_t) fgs.heads, (uint64_t) rk * gs.heads,
                                        (uint64_t) gs.heads, reads, file, err)) ||
                !(d.dt_bias = small_slice(b + "gdp_dt_bias", (uint64_t) fgs.heads, (uint64_t) rk * gs.heads,
                                          (uint64_t) gs.heads, reads, file, err)) ||
                !(d.norm = small_slice(b + "gdp_norm", (uint64_t) fgs.out_cols(), (uint64_t) rk * gs.out_cols(),
                                       (uint64_t) gs.out_cols(), reads, file, err)))
                return fail(err);
        } else {
            w.state = n_sdsa++;
            if (!sdsa(b, reads, file, w.sdsa, err)) return fail(err);
        }
        if (w.b.moe >= 0) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, file, w.ffn, err) ||
                !(w.moe.read = S("moe_read", kStreams)) || !moe(b, w.b.moe, reads, file, w.moe, err))
                return fail(err);
        }
    }
    window_cap_ = req.spec >= 2 ? std::min(req.spec, kRows) : 1;
    // the MTP block: drafts with --spec 2 or more
    if (g.mtp_layers > 0 && req.spec >= 2) {
        MtpWeights& m = mtp_w_[0];
        const std::string b = "mtp.";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (!(m.enorm = S("enorm", (uint64_t) E)) || !(m.hnorm = S("hnorm", (uint64_t) E)) || !(m.norm = S("norm", (uint64_t) E)) ||
            !(m.attn_norm = S("attn_norm", (uint64_t) E)) || !(m.ffn_norm = S("ffn_norm", (uint64_t) E)) ||
            !mx8(b + "eh_proj", E, 2 * E, reads, file, m.eh, err) || !sdsa(b, reads, file, m.sdsa, err) ||
            !moe(b, g.n_moe, reads, file, m.moe, err))
            return fail(err);
        mtp_ = true;
        static const int extend_drafts = [] {
            if (const char* e = std::getenv("MISTRAL5_MTP_EXTEND")) return std::atoi(e);
            int d = 0, maj = 0, min = 0;
            const bool sm121 = cudaGetDevice(&d) == cudaSuccess &&
                               cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                               cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
                               maj == 12 && min == 1;
            return sm121 ? 5 : 3;
        }();
        const int cap = (!req.reproducible && req.spec >= 4 && g.mtp_depth >= 3 && extend_drafts > 3)
                            ? std::min(extend_drafts, kMaxDrafts)
                            : std::min({req.spec - 1, g.mtp_depth, 3});
        drafts_ = std::min({req.spec - 1, g.mtp_depth, cap, kMaxDrafts});
        window_cap_ = std::clamp(req.spec, drafts_ + 1, kRows);
        if (!draft_vocab(err)) return fail(err);
        if (head_sharded_ && !dmap_[0]) {
            // --draft-vocab none with vocab-parallel output: keep a local copy for MTP drafting so drafting stays 0-network.
            if (!mx8("output", V, E, reads, file, dhead_[0], err)) return fail(err);
        }
        // the drafts pick from the draft head through a 2-bit copy of its rows: the rows near the copy's best scored exactly
        const int64_t dv = draft_head().rows;
        if (!basalt::kernels::mx_screen_supported((int) E) ||
            !(head_screen_[0] = (uint8_t*) device_buf(basalt::kernels::mx_screen_bytes((int) E, dv))))
            return fail("the draft head's 2-bit copy: " + std::to_string(basalt::kernels::mx_screen_bytes((int) E, dv) >> 20) + " MiB");
        basalt::log::info("basalt mistral5", "draft head: a 2-bit copy of its %lld rows, %.0f MiB", (long long) dv,
                          (double) basalt::kernels::mx_screen_bytes((int) E, dv) / (1 << 20));
    }
    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17)
            return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");

    // [vision] the encoder's weights in page-locked RAM; an encode borrows its buffers from the expert tier's slots
    if (req.vision && !tp_cfg_.is_worker()) {
        if (!g.vision) return fail("--vision: the pack has no image encoder");
        if (!vis_.stage(pack_, fd_, err, platform::ram_reserve())) return fail("vision: " + err);
        basalt::log::info("basalt mistral5", "image encoder: %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of the card "
                          "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) ImageEncoder::region_bytes(g) / (double) kGiB);
    }

    if (adapters() != nullptr && (!bank_.upload(err) || !bank_.holds(0, (int64_t) g.blocks.size(), true, err))) return fail(err);

    // the context: what the weights leave, less the card's spare
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMistral5Reserve.mib, 0);
    program::log_vram_reserve("basalt mistral5", reserve);
    // the reserve is the tier's floor: free beside the tier and the session's bytes for good
    kv_floor_ = req.kv_floor;
    // the KV pool: starts with at least one conversation of the whole context's cells and every slot's own state;
    // attach() expands the pool ceiling up to slots_ * context when ample free VRAM remains after placing weights & tier.
    const Sizing sz = size_start(g, kv_, mtp_, drafts_, want, req, pack_.experts, free_b);
    slots_ = sz.slots;
    batch_rows_ = sz.batch_rows;
    verify_rows_ = sz.verify_rows;
    kv_min_budget_ = sz.pool;
    kv_pool_[0].pool.set_budget(sz.pool);
    const uint64_t need = sz.need, cells = sz.cells;
    reserve_mib_ = reserve.mib;
    basalt::log::info("basalt mistral5", "%d slot%s: KV pool %.0f MiB (cells %.0f%s, a slot's state %.0f), shared scratch %.0f MiB",
                      slots_, slots_ > 1 ? "s" : "", (double) kv_pool_[0].pool.budget() / 1048576.0, (double) cells / 1048576.0,
                      kv_host_vmm_ ? " host-VMM" : "", (double) slot_bytes(g, mtp_, verify_rows_) / 1048576.0,
                      (double) batch_bytes(g, batch_rows_, verify_rows_, want) / 1048576.0);
    const uint64_t reserved = (uint64_t) reserve.mib * kMiB;
    if (need + reserved > free_b)
        return {model::Status::Error, core::refuse_settings(models::context_room_refusal(want, need + reserved, reserved, free_b))};
    ctx_ = want;
    // the verify head's 2-bit copy (mx_vhead), before the tier takes the card
    const int64_t head_rows = head_[0].rows;
    if (vhead_bytes(g, pack_.experts, sz, req.expert_cache, free_b, (uint64_t) reserve.mib * kMiB, head_rows) > 0) {
        const size_t pb = basalt::kernels::mx_vproxy_bytes((int) E, head_rows);
        vproxy_[0] = static_cast<uint8_t*>(device_buf(pb));
        vhead_scr_ = vproxy_[0] ? device_buf(basalt::kernels::mx_vhead_scratch_bytes()) : nullptr;
        if (!vhead_scr_) return fail("the verify head's 2-bit copy: " + std::to_string(pb >> 20) + " MiB");
        basalt::log::info("basalt mistral5", "verify head: a 2-bit copy of its %lld rows, %.0f MiB", (long long) head_rows, (double) pb / (double) kMiB);
    }
    if (head_sharded_) {
        const size_t pack_b = (size_t) window_rows() * (size_t) basalt::kernels::kMxVheadPackFloatsPerCol * sizeof(float);
        const size_t loc_b = (size_t) window_rows() * (size_t) head_rows * sizeof(float);
        vhead_pack_ = static_cast<float*>(device_buf(pack_b));
        head_local_ = static_cast<float*>(device_buf(loc_b));
        if (!vhead_pack_ || !head_local_) return fail("out of device memory for TP=2 sharded head buffers");
    }
    if (!open_tier(req, sz, reads, err)) return fail(err);
    uint64_t on_card = 0;
    for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) on_card += c.bytes;
    const int layers = (int) pack_.experts.size();
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, experts (MXFP4) %.2f GiB on the cards (%lld of %d a layer), "
                      "%.2f GiB in RAM, embedding %.2f GiB in %s; context %lld, %s KV%s",
                      (double) weight_bytes_ / (double) kGiB, (double) on_card / (double) kGiB,
                      (long long) (tier_->gpu_slots() / layers), g.n_expert, (double) tier_->ram_bytes() / (double) kGiB,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                      kv_name(kv_), mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    return {};
}

// The tier: copies of the experts on the card beside what the context needs (every expert in RAM where it holds them),
// which a long prompt and SLEEP give back.
bool Mistral5Model::open_tier(const model::LoadRequest& req, const Sizing& sizing, core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    const uint64_t slot = sizing.slot;
    const int layers = (int) pack_.experts.size();
    stage_slot_ = slot;
    core::ExpertTierSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
    s.lead_quantizer = true;   // the decode experts' activations: bk::native_quantize_q8_1 (session_forward.cpp)
    s.n_layers = layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;
    s.n_ff = g.n_ff_exp;
    s.tp_size = tp_cfg_.active() ? tp_cfg_.tp_size : 1;
    s.tp_rank = tp_cfg_.active() ? tp_cfg_.tp_rank : 0;
    for (const ExpertLayer& el : pack_.experts) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.offset = el.offset;
        lay.blob_bytes = el.blob_bytes;
        lay.file_blob_bytes = tp_cfg_.active() ? el.blob_bytes * (uint64_t) tp_cfg_.tp_size : el.blob_bytes;
        lay.relu2 = g.clamp;
        s.layers.push_back(lay);
    }
    s.path = req.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.gpus = req.gpus;
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    s.keep_homes = req.mmap_experts;
    s.visit_reads = true;   // the doorbell's thread computes a window's misses, the lookups follow a window later (TierExperts)
    if (req.mmap_experts) {
        s.diag_tier_ram = 0;   // keep VRAM homes pinned, back all off-card experts directly from MappedFile (0 pinned RAM)
        basalt::log::info("basalt mistral5", "mmap-experts: VRAM homes pinned, off-card experts backed by mmap (0 pinned RAM)");
    }
    s.vram_reserve_mib = reserve_mib_;   // the floor the tier's copies never grow into
    s.peer_reserve_mib = req.peer_reserve_mib;
    s.peer_reserves_mib = req.peer_reserves_mib;
    s.peer_split = req.gpus.cards.size() > 2;   // with several second cards, each holds a share of every layer
    // Prompt passes stage every off-card expert. Leave room on the peer to map the RAM sources.
    if (req.gpus.cards.size() == 2 && !req.peer_reserve_given && req.peer_reserves_mib.empty() &&
        req.peer_reserve_mib == model::flag_default::peer_reserve_mib && !req.resident_budget && s.diag_tier_ram < 0) {
        const uint64_t unit = slot * layers;
        const uint64_t bytes = unit * (g.n_expert + 1);   // one swap spare per layer
        s.peer_prefill_reserve_bytes = core::host_vmm_peer_reserve(req.gpus.cards[1].device, req.peer_reserve_mib * kMiB, bytes, unit);
        if (s.peer_prefill_reserve_bytes)
            basalt::log::info(s.area.c_str(), "peer headroom for prompt copies: %.1f MiB extra",
                              (double) s.peer_prefill_reserve_bytes / kMiB);
    }
    s.expert_cache = req.expert_cache;
    s.resident_budget = req.resident_budget;
    s.pool_workers = req.pool_workers;
    s.pool_affinity = req.pool_affinity;
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    s.lead_copies = true;
    s.shared_ram_ok = true;  // pool replicas may share one canonical RAM expert region (ExpertTier gates it)
    if (layers == (int) std::size(kLayerSlotWeights) || layers == (int) std::size(kLayerSlotWeights) - 1)   // the drafter's block last
        s.layer_weights.assign(std::begin(kLayerSlotWeights), std::begin(kLayerSlotWeights) + layers);
    if (g.mtp_layers > 0 && layers == g.n_moe) {   // no drafter: the profile still ranks the drafter's layer too, which the tier drops
        s.profile_layers = g.n_moe + 1;
        s.profile_layer_lo = 0;
    }
    s.lend_segment = 128ull << 20;   // a long prompt borrows part of the copies (PromptPath::begin)
    if (sizing.kv_host_bytes > 0) {
        const uint64_t kv_host = sizing.kv_host_bytes;
        s.host.bytes = [kv_host] { return kv_host; };
        reads.planned_ram_bytes += kv_host;
    }
    // On SM121 single-GPU (non-reproducible), zeroskip_down.cu repacks permanent homes in-place into
    // neuron-major MXFP4 (both W_up and W_down), so keep pack row-major layout during tier load.
    const bool sm121_zeroskip = [&] {
        if (req.reproducible || req.gpus.cards.size() > 1 || g.n_latent != 768 ||
            (g.n_ff_exp != 4096 && g.n_ff_exp != 2048))
            return false;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_) != cudaSuccess || prop.major != 12 || prop.minor != 1) return false;
        const char* ze = std::getenv("MISTRAL5_ZEROSKIP_DOWN");
        return !ze || std::string_view(ze) == "mx4";
    }();
    s.sparse_down = !sm121_zeroskip;
    // The final layer is the drafter. Its weights keep the pack layout.
    if (!sm121_zeroskip && slots_ == 1 && mtp_ && req.gpus.cards.size() <= 1 && g.n_moe == 28 && layers == g.n_moe + 1 &&
        g.n_expert == 512 && g.n_used == 10 && (req.expert_cache <= 0 || req.diag_tier_frozen))
        s.mxfp4_sector_layers = g.n_moe;
    if (req.gpus.cards.size() <= 1 && req.expert_cache <= 0 && !req.diag_tier_frozen &&
        req.diag_tier_ram < 0 && req.diag_tier_vram < 0)
        s.weight_home_copies = true;
    if (req.gpus.cards.size() <= 1 && !req.diag_tier_frozen && req.diag_tier_ram < 0 && req.diag_tier_vram < 0)
        s.prefer_copy_on_cold_tie = s.refill_beside_windows = true;
    if (cudaHostAlloc((void**) &tier_rows_, (size_t) window_rows() * g.n_used * g.n_latent * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        tier_rows_ = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    core::PeerExperts::set_capacity(window_rows() * g.n_used);   // a second card takes a whole window's pairs in one launch
    tier_ = std::make_unique<core::ExpertTier>(std::move(s));
    prompt_reserve_bytes_ = sizing.prompt_room;
    const core::ExpertTier::Reserve res = tier_reserve(sizing);
    const uint64_t keep = platform::ram_reserve();
    if (platform::HostMemory hm; platform::host_available_memory(hm)) tier_ram_room_ = core::ram_tier_room(hm, keep, true, core::plan_reserve(keep) - keep);
    kv_host_bytes_ = sizing.kv_host_bytes;
    tier_ram_room_ -= std::min(tier_ram_room_, kv_host_bytes_);   // host KV cells are backed only as a conversation grows
    if (!tier_->open(res, tier_rows_, reads, err)) return false;
    stage_experts_ = g.n_expert;
    return true;
}

bool Mistral5Model::pack_paired_downs(int rank, std::string& err) {
    if (slots_ > 1) return true;   // batch windows can exceed 32 rows; keep paired layout for solo windows
    namespace mx = basalt::prefill::mxfp8;
    auto fits = [](const Mx8& m) {
        if (!m.w || m.q4 || m.q4k || m.rows != 3072 || (m.K != 2048 && m.K != 4096 && m.K != 6144 && m.K != 12288)) return false;
        return mx::dense_paired_shape_fits(m.K, m.rows, m.w);
    };
    size_t max_b = 0;
    auto check_m = [&](const Mx8& m) {
        if (fits(m)) max_b = std::max(max_b, mx8_bytes(m.rows, m.K));
    };
    for (const BlockWeights& b : blocks_[rank]) {
        if (b.b.kind == Kind::Mlp) check_m(b.down);
        if (b.moe.layer >= 0) check_m(b.moe.sh_down);
    }
    if (mtp_) check_m(mtp_w_[rank].moe.sh_down);
    if (max_b == 0) return true;
    void* scr = nullptr;
    const size_t sb = max_b + 64;
    if (cudaMalloc(&scr, sb) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of device memory packing paired MXFP8 down weights";
        return false;
    }
    bool ok = true;
    auto pack_m = [&](Mx8& m) {
        if (!ok || !fits(m)) return;
        bool packed = false;
        if (!kernels::native_mxfp8_pairs(const_cast<uint8_t*>(m.w), (int) m.K, scr, sb, packed)) {
            err = "paired MXFP8 down pack failed";
            ok = false;
            return;
        }
        m.paired = packed;
    };
    for (BlockWeights& b : blocks_[rank]) {
        if (b.b.kind == Kind::Mlp) pack_m(b.down);
        if (b.moe.layer >= 0) pack_m(b.moe.sh_down);
    }
    if (mtp_) pack_m(mtp_w_[rank].moe.sh_down);
    cudaFree(scr);
    return ok;
}

model::Result Mistral5Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (tp2_) return attach_tp2(sessions);
    std::string err;
    const bool decode_copies = automatic_copies(req) && !req.reproducible;
    if (!tier_->attach(err) || !(experts_ = TierExperts::make(*this, *tier_, tier_rows_, decode_copies, err)))
        return {model::Status::Error, "mistral5: " + err};
    prompt_peer_windows_ = !tier_->peers().empty() && !req.reproducible && !req.diag_tier_frozen &&
                           prompt_peer_resident(tier_->gpu_slots(), (int64_t) pack_.geo.n_expert * pack_.geo.n_moe,
                                                tier_->peer_homes(), pack_.geo.n_expert);
    if (tier_->main_card_homes() == 0) prompt_reserve_bytes_ = 0;
    if (prompt_reserve_bytes_ > 0) {
        const int max_off = tier_->most_off_without_ext((int) pack_.experts.size());
        prompt_reserve_bytes_ += 2ull * (uint64_t) max_off * stage_slot_;
        basalt::log::info("basalt mistral5", "prompt reserve: %.0f MiB free above the VRAM reserve (%d expert%s a layer staged)",
                          (double) prompt_reserve_bytes_ / 1048576.0, max_off, max_off == 1 ? "" : "s");
    }
    if (dmap_[0]) {   // the head's rows are on the card now
        if (head_sharded_) {
            if (!read_output_rows(dmap_host_.data(), dhead_[0].rows, const_cast<uint8_t*>(dhead_[0].w), nullptr, err))
                return {model::Status::Error, "mistral5: " + err};
        } else {
            kernels::gather_rows(head_[0].w, (int64_t) mx8_bytes(1, head_[0].K), dmap_[0], dhead_[0].rows,
                                 const_cast<uint8_t*>(dhead_[0].w), nullptr);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's rows did not copy"};
    }
    {
        // SM121 decode trunk Q4_0 / Q4_K (MSE-clipped on-card copies of MXFP8 dense trunk matrices).
        // Toggleable via MISTRAL5_TRUNK_Q4=0|1|all|q4k|q4k_all; defaults to "all" on SM121 single-GPU.
        cudaDeviceProp prop{};
        const bool is_sm121 = cudaGetDeviceProperties(&prop, device_) == cudaSuccess &&
                              prop.major == 12 && prop.minor == 1;
        const char* q4e = std::getenv("MISTRAL5_TRUNK_Q4");
        const bool q4_def = is_sm121 && !req.reproducible && (!q4e || !*q4e);
        const bool use_q4k = q4e && (std::string_view(q4e) == "q4k" || std::string_view(q4e) == "q4k_all");
        const bool q4_on = q4_def || (q4e && q4e[0] != '0');
        const bool q4_all = q4_def || (q4e && (std::string_view(q4e) == "all" || std::string_view(q4e) == "q4k_all"));
        if (q4_on) {
            const char* mse_e = std::getenv("MISTRAL5_TRUNK_Q4_MSE");
            const bool mse_clip = !mse_e || mse_e[0] != '0';
            uint64_t q4_bytes = 0;
            int n_conv = 0;
            auto conv_q4 = [&](Mx8& m) {
                if (!m.w || m.rows <= 0 || m.K <= 0) return;
                if (use_q4k && (m.K % 256) == 0) {
                    const size_t bytes = (size_t) m.rows * (size_t) (m.K / 256) * 144u;
                    void* p = nullptr;
                    if (cudaMalloc(&p, bytes) != cudaSuccess) { (void) cudaGetLastError(); return; }
                    dev_[0].push_back(p);
                    mx8_to_q4_k(m.w, p, m.rows, m.K, mse_clip, nullptr);
                    m.q4k = static_cast<const uint8_t*>(p);
                    q4_bytes += bytes;
                    ++n_conv;
                } else if ((m.K % 32) == 0) {
                    const size_t bytes = (size_t) m.rows * (size_t) (m.K / 32) * 18u;
                    void* p = nullptr;
                    if (cudaMalloc(&p, bytes) != cudaSuccess) { (void) cudaGetLastError(); return; }
                    dev_[0].push_back(p);
                    mx8_to_q4_0(m.w, p, m.rows, m.K, mse_clip, nullptr);
                    m.q4 = static_cast<const uint8_t*>(p);
                    q4_bytes += bytes;
                    ++n_conv;
                }
            };
            for (BlockWeights& bw : blocks_[0]) {
                if (bw.b.kind == Kind::Gdp) { conv_q4(bw.gdp.in); conv_q4(bw.gdp.out); }
                else if (bw.b.kind == Kind::Mlp) { conv_q4(bw.up); conv_q4(bw.down); }
                if (q4_all && bw.moe.layer >= 0) { conv_q4(bw.moe.sh_up); conv_q4(bw.moe.sh_down); }
            }
            if (q4_all && dmap_[0]) conv_q4(dhead_[0]);
            if (q4_all && mtp_) {
                conv_q4(mtp_w_[0].eh);
                conv_q4(mtp_w_[0].moe.sh_up);
                conv_q4(mtp_w_[0].moe.sh_down);
            }
            if (n_conv > 0) {
                (void) cudaDeviceSynchronize();
                basalt::log::info("basalt mistral5", "SM121 decode trunk: converted %d matrices to %s%s (%.2f GiB)",
                                  n_conv, use_q4k ? "Q4_K" : "Q4_0", mse_clip ? " (MSE-clipped)" : "",
                                  (double) q4_bytes / (double) kGiB);
            }
        }
        // SM121 cuBLASLt MXFP8 dense prefill (bit-exact unpack of MXFP8 weights into 128x4 scale layout).
        const char* lte = std::getenv("MISTRAL5_PREFILL_LT");
        prefill_lt_ = is_sm121 && !req.reproducible && (!lte || lte[0] != '0');
        if (prefill_lt_) {
            uint64_t lt_bytes = 0;
            int lt_n = 0;
            auto conv_lt = [&](Mx8& m) {
                if (!m.w || m.K % 128 != 0 || m.rows % 128 != 0) return;
                const uint64_t sc_off = ((uint64_t) m.rows * (uint64_t) m.K + 15) & ~(uint64_t) 15;
                const uint64_t mb = sc_off + (uint64_t) m.rows * (uint64_t) (m.K >> 5);
                void* dst = nullptr;
                if (cudaMalloc(&dst, mb) != cudaSuccess) { (void) cudaGetLastError(); return; }
                dev_[0].push_back(dst);
                mx8_to_lt_mx8(m.w, dst, m.rows, m.K, nullptr);
                m.mx8_lt = static_cast<const uint8_t*>(dst);
                lt_bytes += mb;
                ++lt_n;
            };
            const char* nv4_env = std::getenv("MISTRAL5_PREFILL_NV4_MIN_LAYER");
            const int nv4_min_layer = nv4_env ? std::atoi(nv4_env) : 7;
            const bool fused_up_on = [&] {
                if (const char* e = std::getenv("MISTRAL5_MLP_FUSED_UP")) return e[0] != '0';
                return is_sm121;
            }();
            auto conv_nv4_lt = [&](Mx8& m) {
                if (!m.w || m.K % 128 != 0 || m.rows % 128 != 0) return;
                const uint64_t sc_off = ((uint64_t) m.rows * (uint64_t) (m.K >> 1) + 15u) & ~(uint64_t) 15u;
                const uint64_t mb = sc_off + (uint64_t) m.rows * (uint64_t) (m.K >> 4);
                void* dst = nullptr;
                if (cudaMalloc(&dst, mb) != cudaSuccess) { (void) cudaGetLastError(); return; }
                dev_[0].push_back(dst);
                mx8_to_nvfp4(m.w, dst, m.rows, m.K, /*mse_clip=*/true, nullptr, /*swizzle_128x4=*/true);
                m.nv4 = static_cast<const uint8_t*>(dst);
                lt_bytes += mb;
                ++lt_n;
            };
            int bi_lt = 0;
            for (BlockWeights& bw : blocks_[0]) {
                if (bw.b.kind == Kind::Gdp) {
                    if (bi_lt >= nv4_min_layer) conv_nv4_lt(bw.gdp.in);
                    else conv_lt(bw.gdp.in);
                    conv_lt(bw.gdp.out);
                } else if (bw.b.kind == Kind::Sdsa) {
                    conv_lt(bw.sdsa.qkv); conv_lt(bw.sdsa.out); conv_lt(bw.sdsa.idx_q);
                } else if (bw.b.kind == Kind::Mlp) {
                    if (!fused_up_on || bw.up.K % 512 != 0) conv_lt(bw.up);
                    conv_lt(bw.down);
                }
                if (bw.moe.layer >= 0) {
                    if (!fused_up_on || bw.moe.sh_up.K % 512 != 0) conv_lt(bw.moe.sh_up);
                    conv_lt(bw.moe.sh_down);
                }
                ++bi_lt;
            }
            if (mtp_) conv_lt(mtp_w_[0].eh);
            if (lt_n > 0) {
                (void) cudaDeviceSynchronize();
                basalt::log::info("basalt mistral5", "MISTRAL5_PREFILL_LT=1: unpacked %d MXFP8 matrices for cuBLASLt prefill (%.2f GiB)",
                                  lt_n, (double) lt_bytes / (double) kGiB);
            }
        }
        const char* lat_env = std::getenv("MISTRAL5_LATENT");
        const std::string lat_mode = lat_env ? std::string(lat_env) : "mx8";
        if (lat_mode == "mx8") {
            uint64_t lat_bytes = 0;
            int lat_n = 0;
            auto conv_lat = [&](Bf16& m) {
                if (!m.w || m.K % 128 != 0) return;
                const uint64_t mb = (uint64_t) m.rows * (uint64_t) (m.K / 128) * 132u;
                void* dst = nullptr;
                if (cudaMalloc(&dst, mb) != cudaSuccess) { (void) cudaGetLastError(); return; }
                dev_[0].push_back(dst);
                bf16_to_mx8(m.w, static_cast<uint8_t*>(dst), m.rows, m.K, nullptr);
                m.mx8 = {static_cast<const uint8_t*>(dst), m.rows, m.K};
                lat_bytes += mb;
                ++lat_n;
            };
            for (BlockWeights& bw : blocks_[0]) {
                if (bw.moe.layer >= 0) { conv_lat(bw.moe.lat_down); conv_lat(bw.moe.lat_up); }
            }
            if (mtp_) { conv_lat(mtp_w_[0].moe.lat_down); conv_lat(mtp_w_[0].moe.lat_up); }
            if (lat_n > 0) {
                (void) cudaDeviceSynchronize();
                basalt::log::info("basalt mistral5", "MISTRAL5_LATENT=mx8: converted %d matrices (%.1f MiB) on card",
                                  lat_n, (double) lat_bytes / (1024.0 * 1024.0));
            }
        }
    }
    if (!pack_paired_downs(0, err)) return {model::Status::Error, "mistral5: " + err};
    if (head_screen_[0]) {   // the draft head is on the card now
        basalt::kernels::mx_screen_pack(draft_head().w, (int) pack_.geo.n_embd, draft_head().rows, head_screen_[0], nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's copy failed"};
    }
    if (vproxy_[0]) {
        const bool zeroed = cudaMemset(vhead_scr_, 0, basalt::kernels::mx_vhead_scratch_bytes()) == cudaSuccess;
        basalt::kernels::mx_vproxy_pack(head_[0].w, (int) pack_.geo.n_embd, head_[0].rows, vproxy_[0], nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess || !zeroed) return {model::Status::Error, "mistral5: the verify head's copy failed"};
    }
    if (!shared_init(err)) return {model::Status::Error, "mistral5: " + err};
    for (int i = 0; i < slots_; ++i) {
        auto s = make_session(*this, err, i);
        if (!s) return {model::Status::Error, "mistral5: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& x : sessions)
        if (model::Result r = x->prepare(); !r.ok()) return r;
    if (!tp2() && !kv_host_vmm_) {
        const Geometry& g = pack_.geo;
        size_t free_b = 0, total_b = 0;
        const bool have_mem = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
        if (!have_mem) (void) cudaGetLastError();
        uint64_t target_kv_budget = kv_min_budget_, kept = 0;
        if (have_mem) {
            // Unified memory: what rank 1 mirrors in host memory (parked cells, running states) and what the captured
            // windows take come out of the same free bytes as the KV cells.
            uint64_t tp_cushion = 0;
            if (tp_cfg_.active()) {
                core::RunningState st;
                static_cast<const Session*>(sessions.front().get())->running_view(st);
                tp_cushion = tp_worker_cache_bytes(st.regions_bytes()) + kTpGraphRoom;
            }
            if (const char* e = std::getenv("MISTRAL5_KV_CUSHION_MIB")) {
                const long long v = std::atoll(e);
                tp_cushion = v > 0 ? (uint64_t) v * kMiB : 0ull;
            }
            // Growth stops at the tier's free floor, which unified memory raises above the reserve: a budget that counts
            // on less promises cells the card then refuses.
            const uint64_t floor = std::max<uint64_t>((uint64_t) reserve_mib_ * kMiB, tp_cfg_.active() && tier_ ? tier_->free_floor() : 0ull);
            const uint64_t keep = floor + prompt_reserve_bytes_ + kModuleRoom + tp_cushion;
            const uint64_t room = free_b > keep ? free_b - keep : 0;
            kept = keep;
            const uint64_t per_pos = cell_bytes(g, kv_, mtp_);
            const uint64_t per_slot_state = slot_bytes(g, mtp_, verify_rows_);
            const uint64_t full_cap = (uint64_t) slots_ * (per_pos * (uint64_t) ctx_ + (40ull << 20) + per_slot_state);
            target_kv_budget = std::min(full_cap, std::max(kv_min_budget_, room));
        }
        if (tp_cfg_.active()) {
            if (!tp_.init(tp_cfg_, device_, err)) return {model::Status::Error, "mistral5 tp: " + err};
            const char* sr_env = std::getenv("MISTRAL5_TP_SIDE_REDUCE");
            const bool want_sr = !sr_env || sr_env[0] != '0';
            const bool want_side = want_sr && tp_cfg_.backend != "tcp";
            bool my_side_ok = false;
            if (want_side) {
                std::string side_addr;
                if (const char* sm = std::getenv("BASALT_TP_SIDE_MASTER"); sm && sm[0]) {
                    side_addr = sm;
                } else {
                    const size_t colon = tp_cfg_.master_addr.rfind(':');
                    if (colon != std::string::npos) {
                        const int base_port = std::atoi(tp_cfg_.master_addr.c_str() + colon + 1);
                        if (base_port > 0 && base_port + 10 <= 65535) {
                            side_addr = tp_cfg_.master_addr.substr(0, colon + 1) + std::to_string(base_port + 10);
                        }
                    }
                }
                if (!side_addr.empty()) {
                    core::TensorTpConfig side_cfg = tp_cfg_;
                    side_cfg.master_addr = std::move(side_addr);
                    std::string serr;
                    if (tp_side_.init(side_cfg, device_, serr)) {
                        my_side_ok = true;
                    } else {
                        basalt::log::warn("basalt mistral5", "TP=2 secondary communicator disabled (%s)", serr.c_str());
                    }
                }
            }
            const int32_t side_flags = (my_side_ok ? 1 : 0) | (want_sr ? 2 : 0);
            TpModelVerify mine{slots_, (int32_t) kv_, (int32_t) mtp_, drafts_, ctx_, (int32_t) head_sharded_, side_flags,
                               target_kv_budget},
                peer{};
            if (!tp_.send_raw(&mine, sizeof(mine), err) || !tp_.recv_raw(&peer, sizeof(peer), err))
                return {model::Status::Error, "mistral5 tp verify: " + err};
            if (mine.slots != peer.slots || mine.kv_fmt != peer.kv_fmt || mine.mtp != peer.mtp ||
                mine.drafts != peer.drafts || mine.ctx != peer.ctx || mine.head_sharded != peer.head_sharded) {
                return {model::Status::Error,
                        "mistral5 tp: rank 0 and rank 1 configuration mismatch (--max-running / --max-context / --kv / --spec / MISTRAL5_TP_SHARD_HEAD must match)"};
            }
            target_kv_budget = std::min(mine.kv_pool_budget, peer.kv_pool_budget);
            const bool both_side = ((mine.side_comm & 1) != 0) && ((peer.side_comm & 1) != 0);
            if (!both_side && tp_side_.active()) tp_side_.close();
            tp_side_reduce_ = both_side && ((mine.side_comm & 2) != 0) && ((peer.side_comm & 2) != 0);
            if (both_side) {
                basalt::log::info("basalt mistral5",
                                  "TP=2 dual-stream decode collective overlap ready (backend=%s, side_reduce=%d)",
                                  tp_side_.backend_name(), (int) tp_side_reduce_);
            }
        }
        if (have_mem || tp_cfg_.active()) {
            const uint64_t per_pos = cell_bytes(g, kv_, mtp_);
            const uint64_t per_slot_state = slot_bytes(g, mtp_, verify_rows_);
            const uint64_t full_cap = (uint64_t) slots_ * (per_pos * (uint64_t) ctx_ + (40ull << 20) + per_slot_state);
            const uint64_t budget = std::max(kv_min_budget_, target_kv_budget);
            kv_pool_[0].pool.set_budget(budget);
            const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
            if (kv_floor_ != 0) {
                core::KvFloorShape shape;
                shape.plan.slots = slots_;
                shape.plan.context = ctx_;
                const uint64_t n_sdsa = (uint64_t) g.sdsa_layers();
                const uint64_t kv_row = (uint64_t) kv_row_bytes(kv_);
                const uint64_t mtp_row = mtp_ ? (uint64_t) kv_row_bytes(KvFmt::Bf16) : 0;
                const uint64_t n_idx = n_sdsa + (mtp_ ? 1 : 0);
                shape.plan.conv = [n_sdsa, kv_row, mtp_row, n_idx, per_slot_state, gran](int64_t p) {
                    return n_sdsa * core::kv_pages(kv_row * (uint64_t) p, gran) +
                           (mtp_row ? core::kv_pages(mtp_row * (uint64_t) p, gran) : 0) +
                           n_idx * core::kv_pages((uint64_t) kIdxPackedStride * (uint64_t) p, gran) +
                           core::kv_pages(per_slot_state, gran);
                };
                shape.after = 0;
                std::string ferr;
                if (!core::hold_kv_floor(kv_pool_[0], kv_floor_, shape, budget, ferr, true) ||
                    !core::check_kv_floors({{&kv_pool_[0], 0}}, ferr))
                    return {model::Status::Error, ferr};
            }
            const uint64_t cell_room = budget > (uint64_t) slots_ * per_slot_state ? budget - (uint64_t) slots_ * per_slot_state : 0;
            basalt::log::info("basalt mistral5",
                              "KV pool: %.2f GiB (cap %.2f GiB for %d x %lld ctx, ~%lld total positions at %.1f KiB/pos; %.2f GiB free, %.2f GiB kept)",
                              (double) budget / (double) kGiB, (double) full_cap / (double) kGiB, slots_, (long long) ctx_,
                              (long long) (per_pos ? cell_room / per_pos : 0), (double) per_pos / 1024.0,
                              (double) free_b / (double) kGiB, (double) kept / (double) kGiB);
        }
    }
    if (!prompt_->start_routed(err)) return {model::Status::Error, "mistral5: " + err};
    return {};
}

uint64_t Mistral5Model::prompt_room() const {
    if (!prompt_) return 0;   // tensor mode: the pair's prompt path keeps no reserve of its own
    const uint64_t held = prompt_->held_bytes();
    return prompt_reserve_bytes_ > held ? prompt_reserve_bytes_ - held : 0;
}

void Mistral5Model::register_session(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    sessions_.push_back(s);
}

void Mistral5Model::unregister_session(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    s->clear_idle_kept();
    sessions_.erase(std::remove(sessions_.begin(), sessions_.end(), s), sessions_.end());
}

bool Mistral5Model::claim_idle_kv(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    if (!s->idle_kept()) return false;
    s->clear_idle_kept();
    return true;
}

uint64_t Mistral5Model::idle_kept_bytes(const Session* except, const Session* except2) const {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    uint64_t total = 0;
    for (const Session* s : sessions_) {
        if (s == except || s == except2) continue;
        total += s->idle_kept_pool_bytes();
    }
    return total;
}

bool Mistral5Model::reclaim_idle_kv(Session* except, uint64_t need_pool, uint64_t need_vram, uint64_t keep_free,
                                    bool count_reservoir) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    bool freed_any = false;
    const auto satisfied = [&] {
        if (need_pool == UINT64_MAX) return false;
        if (need_pool > 0) {
            const std::lock_guard<std::mutex> plk(kv_pool_[0].mu);
            if (kv_pool_[0].pool.free() < need_pool) return false;
        }
        if (need_vram > 0 || keep_free > 0) {
            size_t free_b = 0, total_b = 0;
            if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!idle_kv_vram_satisfied(need_vram, keep_free, (uint64_t) free_b, kv_pool_[0].reservoir.free_bytes(),
                                        count_reservoir))
                return false;
        }
        return true;
    };
    for (Session* s : sessions_) {
        if (s == except || !s->idle_kept()) continue;
        if (idle_kv_stop_for_reservoir_floor(count_reservoir, need_pool, need_vram, keep_free,
                                              kv_pool_[0].reservoir.active(), kv_pool_[0].reservoir.owned_pages(),
                                              kv_pool_[0].reservoir.floor_pages()))
            break;
        if (satisfied()) break;
        if (s->release_idle_kv_locked() > 0) freed_any = true;
    }
    return freed_any;
}

}  // namespace basalt::models::mistral5
