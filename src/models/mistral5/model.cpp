// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to core::ExpertTier, which keeps on the card as
// many as the rest of it holds and the others in RAM.
#include "models/mistral5/model.hpp"

#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/vhead_policy.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/flag_defaults.hpp"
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

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
// What the start takes after the plan beside the KV pool and the shared scratch (the experts' hand-off, the kernel modules
// a first window loads): the pool's first pages map after it, above the VRAM reserve.
constexpr uint64_t kModuleRoom = 256ull << 20;
// The tier's admission and eviction policy (core::ExpertTierSpec), the set the other expert-cache models run.
constexpr int kAdmitUses = 2;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;
// The main card's copies by layer (core::ExpertTierSpec::layer_weights): the 28 routed layers, then the MTP block. The early
// layers route more widely and miss far more often (at equal copies layers 0-5 give 43% of the CPU's expert work). Derived
// from plain decode routing traces of coding, tool-call, document and chat prompts (not the bench fixtures): per layer, the
// misses an LRU of each size leaves, the copies given 16 at a time where they save the most, and half of that move kept
// (0.5 + 0.5 x copies over their mean), the way the other 512-expert models' tables were made. The MTP block's drafts run
// every step and skip an expert that is off the card, so it keeps all of its experts there.
constexpr float kLayerSlotWeights[29] = {1.412f, 1.412f, 1.412f, 1.265f, 1.353f, 1.294f, 1.0f,   0.971f, 1.088f, 0.824f,
                                         0.882f, 0.824f, 0.912f, 0.853f, 1.0f,   0.735f, 0.971f, 0.794f, 1.059f, 1.0f,
                                         0.941f, 0.735f, 0.794f, 0.794f, 0.824f, 0.824f, 0.971f, 1.059f, 1.9f};
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp8 = 46;

uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

}  // namespace

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (tp_.is_leader()) {
        TpHeader q{};
        q.op = (uint8_t) TpOp::Quit;
        (void) tp_send(q, nullptr, 0, true);
    }
    tp_side_.close();
    tp_.close();
    batch_.reset();
    prompt_.reset();
    for (cudaEvent_t e : {fork_ev_, join_ev_})
        if (e) cudaEventDestroy(e);
    if (side_) cudaStreamDestroy(side_);
    if (stream_) cudaStreamDestroy(stream_);
    experts_.reset();   // its thread first, then the tier it reads
    tier_.reset();
    if (tier_rows_) cudaFreeHost(tier_rows_);
    if (dctx_host_) cudaFreeHost(dctx_host_);
    for (void* p : dev_) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

model::PeerHooks* Mistral5Model::peer() const { return tier_.get(); }

bool Mistral5Model::experts_off() const { return experts_ && experts_->off_card(); }

std::string& draft_vocab_file() {
    static std::string path;
    return path;
}

// The MTP head's tokens: --draft-vocab, else the shipped list (one for another vocabulary is skipped); `none` or no list
// leaves the whole head. The list's leading multiple of 16 tokens (the most used first) get their rows on the card, gathered
// from the head at attach.
bool Mistral5Model::draft_vocab(std::string& err) {
    std::string path = draft_vocab_file();
    const bool given = !path.empty();
    if (path == "none") return true;
    if (!given) path = platform::install_root() + "/data/draft-vocab/mistral5-mtp.txt";
    const int V = (int) pack_.geo.n_vocab;
    std::vector<int32_t> ids;
    std::string note;
    if (const std::string e = spec::read_draft_vocab(path, given, V, V, 16, ids, note); !e.empty()) {
        err = "--draft-vocab " + path + ": " + e;
        return false;
    }
    if (ids.empty()) {
        basalt::log::info("basalt mistral5", "draft head: the whole vocabulary%s%s", note.empty() ? "" : " (the list is ",
                          note.empty() ? "" : (note + ")").c_str());
        return true;
    }
    ids.resize(ids.size() / 16 * 16);
    // spare rows after the list's: a request's tokens the list lacks (draft_ctx). Until given a token they repeat the
    // list's last row and token, which ties lose to the row itself.
    dbase_ = (int64_t) ids.size();
    dctx_.init(V, ids.data(), dbase_, kDraftCtxRows, kDraftCtxPromptRows);
    ids.resize((size_t) (dbase_ + kDraftCtxRows), ids.back());
    const int64_t n = (int64_t) ids.size(), K = head_.K;
    auto* w = static_cast<uint8_t*>(device_buf(mx8_bytes(n, K)));
    auto* map = static_cast<int32_t*>(device_buf((uint64_t) n * 4));
    if (!w || !map || cudaMemcpy(map, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    if (!(dctx_ids_ = static_cast<int32_t*>(device_buf((uint64_t) kDraftCtxRows * 4))) ||
        cudaMallocHost((void**) &dctx_host_, (size_t) kDraftCtxRows * 4) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    dhead_ = {w, n, K};
    dmap_ = map;
    dmap_host_ = std::move(ids);
    basalt::log::info("basalt mistral5", "draft head: %lld of %d tokens (%s, %.0f MiB)", (long long) n, V, path.c_str(),
                      (double) mx8_bytes(n, K) / 1048576.0);
    return true;
}

bool Mistral5Model::read_output_rows(const int32_t* ids, int64_t count, uint8_t* dst_dev, cudaStream_t stream,
                                     std::string& err) const {
    if (count <= 0) return true;
    const int64_t rb = (int64_t) mx8_bytes(1, head_.K);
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
    if (k <= 0 || !dhead_.w || !head_screen_ || !dmap_ || !dctx_host_ || !dctx_ids_) return;
    const int64_t rb = (int64_t) mx8_bytes(1, head_.K);
    const cudaStream_t s = (cudaStream_t) stream;
    std::copy(ids, ids + k, dctx_host_ + (at - dbase_));
    cudaMemcpyAsync(dctx_ids_ + (at - dbase_), dctx_host_ + (at - dbase_), (size_t) k * 4, cudaMemcpyHostToDevice, s);
    if (head_sharded_) {
        std::string rerr;
        if (!read_output_rows(ids, k, const_cast<uint8_t*>(dhead_.w) + at * rb, s, rerr))
            basalt::log::warn("basalt mistral5", "draft_ctx read_output_rows: %s", rerr.c_str());
    } else {
        kernels::gather_rows(head_.w, rb, dctx_ids_ + (at - dbase_), k, const_cast<uint8_t*>(dhead_.w) + at * rb, s);
    }
    basalt::kernels::mx_screen_pack_rows(dhead_.w, (int) head_.K, dhead_.rows, at, k, head_screen_, s);
    cudaMemcpyAsync(dmap_ + at, dctx_ids_ + (at - dbase_), (size_t) k * 4, cudaMemcpyDeviceToDevice, s);
}

void Mistral5Model::draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream) {
    if (!dctx_.on() || !head_screen_) return;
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

void* Mistral5Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

void Mistral5Model::free_device_buf(const void* p) {
    if (!p) return;
    auto it = std::find(dev_.begin(), dev_.end(), const_cast<void*>(p));
    if (it != dev_.end()) dev_.erase(it);
    cudaFree(const_cast<void*>(p));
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
    void* p = device_buf(floats * 4);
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
    uint8_t* p = static_cast<uint8_t*>(device_buf((uint64_t) (local_rows * cols * 4)));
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
    uint8_t* p = static_cast<uint8_t*>(device_buf(local_b));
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
    uint8_t* p = static_cast<uint8_t*>(device_buf(local_b));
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
    void* p = device_buf(t->bytes);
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
    m = {static_cast<const uint16_t*>(p), rows, K, {}};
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
    uint8_t* p = static_cast<uint8_t*>(device_buf(local_b));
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
    flags_ = req;
    tp_cfg_ = core::TensorTpConfig::from_env();
    full_geo_ = pack_.geo;
    // the MTP block's experts are the pack's last layer: without the drafter nothing reads them, so the tier leaves them out
    // (idea from #3131 by Amekn)
    if (pack_.geo.mtp_layers == 0 || req.spec < 2) pack_.experts.resize((size_t) pack_.geo.n_moe);
    cudaGetDevice(&device_);
    kv_ = req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (req.gpus.cards.size() > 1 && req.gpus.mode != program::GpuMode::Peer)
        return fail("a second card runs in --gpu-mode peer only");
    if (tp_cfg_.active()) {
        if (tp_cfg_.tp_size != 2 || (tp_cfg_.tp_rank != 0 && tp_cfg_.tp_rank != 1))
            return fail("BASALT_TP_SIZE only supports 2 ranks (rank 0 or 1)");
        if (req.gpus.cards.size() > 1)
            return fail("BASALT_TP_SIZE=2 cannot be combined with --gpu-mode peer");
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
    const Geometry& g = pack_.geo;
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
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    const int file = reads.file_fd(fd_);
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
    const char* shard_head_env = std::getenv("MISTRAL5_TP_SHARD_HEAD");
    head_sharded_ = tp_cfg_.active() && tp_cfg_.tp_size == 2 && (V % 32 == 0) &&
                    (!shard_head_env || shard_head_env[0] != '0');
    if (const TensorRef* ot = pack_.find("output")) output_file_off_ = ot->offset;
    const bool head_ok = head_sharded_ ? mx8_sections("output", {V}, {true}, E, reads, file, head_, err)
                                       : mx8("output", V, E, reads, file, head_, err);
    if (!head_ok || !(output_norm_ = small("output_norm", (uint64_t) E, reads, file, err)) ||
        !(readout_ = small("readout", kStreams, reads, file, err)))
        return fail(err);
    if (head_sharded_) {
        basalt::log::info("basalt mistral5", "TP=2 vocab-parallel head: rank %d owns [%lld, %lld) of %lld rows",
                          tp_cfg_.tp_rank, (long long) (tp_cfg_.tp_rank * head_.rows),
                          (long long) ((tp_cfg_.tp_rank + 1) * head_.rows), (long long) V);
    }

    const GdpShape& gs = g.gdp;
    const GdpShape& fgs = full_geo_.gdp;
    const int rk = tp_cfg_.active() ? tp_cfg_.tp_rank : 0;
    int n_gdp = 0, n_sdsa = 0;
    blocks_.assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w = blocks_[i];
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
    // the MTP block: drafts with --spec 2 or more
    if (g.mtp_layers > 0 && req.spec >= 2) {
        MtpWeights& m = mtp_w_;
        const std::string b = "mtp.";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (!(m.enorm = S("enorm", (uint64_t) E)) || !(m.hnorm = S("hnorm", (uint64_t) E)) || !(m.norm = S("norm", (uint64_t) E)) ||
            !(m.attn_norm = S("attn_norm", (uint64_t) E)) || !(m.ffn_norm = S("ffn_norm", (uint64_t) E)) ||
            !mx8(b + "eh_proj", E, 2 * E, reads, file, m.eh, err) || !sdsa(b, reads, file, m.sdsa, err) ||
            !moe(b, g.n_moe, reads, file, m.moe, err))
            return fail(err);
        mtp_ = true;
        drafts_ = std::min({req.spec - 1, g.mtp_depth, kMaxDrafts});
        window_cap_ = std::clamp(req.spec, drafts_ + 1, kRows);
        if (!draft_vocab(err)) return fail(err);
        if (head_sharded_ && !dmap_) {
            // --draft-vocab none with vocab-parallel output: keep a local copy for MTP drafting so drafting stays 0-network.
            if (!mx8("output", V, E, reads, file, dhead_, err)) return fail(err);
        }
        // the drafts pick from the draft head through a 2-bit copy of its rows: the rows near the copy's best scored exactly
        const int64_t dv = draft_head().rows;
        if (!basalt::kernels::mx_screen_supported((int) E) ||
            !(head_screen_ = (uint8_t*) device_buf(basalt::kernels::mx_screen_bytes((int) E, dv))))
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
        if (!vis_.stage(pack_, fd_, err)) return fail("vision: " + err);
        basalt::log::info("basalt mistral5", "image encoder: %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of the card "
                          "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) vis_.region_bytes() / (double) kGiB);
    }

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
    if (req.kv_floor != 0) return fail("--kv-pool N|full: the pool holds one conversation of the context and the slots' state; no floor");
    slots_ = std::max(1, req.sessions);
    batch_rows_ = slots_ > 1 ? std::max(kRows, model::batch_window_rows(slots_, drafts_ + 1, kBatchCap)) : 0;
    // the KV pool: one conversation of the whole context's cells and every slot's own state (a few allocation granules
    // each beside). The start's placement leaves room for one slot's (continuous.md): the others' map as they run, out of
    // the expert tier's slots when the card is short (Session::ensure), unless the tier is frozen and cannot give any up:
    // then every slot's state is left free at the start.
    const uint64_t cells = cell_bytes(g, kv_, mtp_) * (uint64_t) want + (uint64_t) slots_ * (4ull << 20);
    kv_pool_.pool.set_budget(cells + (uint64_t) slots_ * slot_bytes(g, mtp_));
    const uint64_t need = cells + core::policy::slot_state_room(slot_bytes(g, mtp_), slots_, req.diag_tier_frozen) +
                          batch_bytes(g, batch_rows_, want) + kModuleRoom;
    reserve_mib_ = reserve.mib;
    basalt::log::info("basalt mistral5", "%d slot%s: KV pool %.0f MiB (cells %.0f, a slot's state %.0f), shared scratch %.0f MiB",
                      slots_, slots_ > 1 ? "s" : "", (double) kv_pool_.pool.budget() / 1048576.0, (double) cells / 1048576.0,
                      (double) slot_bytes(g, mtp_) / 1048576.0, (double) batch_bytes(g, batch_rows_, want) / 1048576.0);
    if (need + (uint64_t) reserve.mib * kMiB > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                                                            " MiB, " + std::to_string(free_b >> 20) +
                                                            " MiB available; lower --max-context or use --kv int8")};
    ctx_ = want;
    // Two-stage MXFP8 verify-head 2-bit proxy (allocated before open_tier only when at least 512 MiB remain for the
    // expert tier above need + reserve, so --max-context is never refused and tight cards are never starved).
    {
        VheadProxyBudget vb;
        const int64_t head_rows = head_.rows;
        vb.head_supported = basalt::kernels::mx_vhead_supported((int) E, (int) head_rows, 1);
        vb.free_bytes = free_b;
        vb.need_bytes = need;
        vb.reserve_bytes = (uint64_t) reserve.mib * kMiB;
        vb.tier_headroom_bytes = 512ull * kMiB;
        vb.proxy_bytes = vb.head_supported ? basalt::kernels::mx_vproxy_bytes((int) E, head_rows) : 0;
        vb.ws_bytes = vb.head_supported ? basalt::kernels::mx_vhead_scratch_bytes() : 0;
        if (vhead_proxy_fits(vb)) {
            void* vp = device_buf(vb.proxy_bytes);
            void* ws = vp ? device_buf(vb.ws_bytes) : nullptr;
            if (vp && ws) {
                head_vproxy_ = vp;
                vhead_ws_ = ws;
                free_b -= vb.proxy_bytes + vb.ws_bytes;
                basalt::log::info("basalt mistral5", "verify head: a 2-bit copy of its %lld rows, %.0f MiB",
                                  (long long) head_rows, (double) vb.proxy_bytes / (double) kMiB);
            } else {
                cudaGetLastError();
            }
        }
    }
    if (head_sharded_) {
        const size_t pack_b = (size_t) window_rows() * (size_t) basalt::kernels::kMxVheadPackFloatsPerCol * sizeof(float);
        const size_t loc_b = (size_t) window_rows() * (size_t) head_.rows * sizeof(float);
        vhead_pack_ = static_cast<float*>(device_buf(pack_b));
        head_local_ = static_cast<float*>(device_buf(loc_b));
        if (!vhead_pack_ || !head_local_) return fail("out of device memory for TP=2 sharded head buffers");
        free_b = free_b > (pack_b + loc_b) ? (free_b - pack_b - loc_b) : 0;
    }
    if (!open_tier(req, need, free_b, reads, err)) return fail(err);
    uint64_t on_card = 0;
    for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) on_card += c.bytes;
    const int layers = (int) pack_.experts.size();
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, experts (MXFP4) %.2f GiB on the cards (%lld of %d a layer), "
                      "%.2f GiB in RAM, embedding %.2f GiB in %s; context %lld, %s KV%s",
                      (double) weight_bytes_ / (double) kGiB, (double) on_card / (double) kGiB,
                      (long long) (tier_->gpu_slots() / layers), g.n_expert, (double) tier_->ram_bytes() / (double) kGiB,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                      kv_ == KvFmt::Fp8 ? "fp8" : "int8", mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    return {};
}

// The tier: copies of the experts on the card beside what the context needs (every expert in RAM where it holds them),
// which a long prompt and SLEEP give back.
bool Mistral5Model::open_tier(const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads,
                              std::string& err) {
    (void) free_b;
    const Geometry& g = pack_.geo;
    uint64_t slot = 0;
    for (const ExpertLayer& el : pack_.experts) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
    const int layers = (int) pack_.experts.size();
    stage_slot_ = slot;
    core::ExpertTierSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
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
    s.vram_reserve_mib = reserve_mib_;   // the floor the tier's copies never grow into
    s.peer_reserve_mib = req.peer_reserve_mib;
    s.peer_reserves_mib = req.peer_reserves_mib;
    // Prompt passes stage every off-card expert. Leave room on the peer to map the RAM sources.
    if (req.gpus.cards.size() == 2 && !req.peer_reserve_given && req.peer_reserves_mib.empty() &&
        req.peer_reserve_mib == model::flag_default::peer_reserve_mib && !req.resident_budget && req.diag_tier_ram < 0) {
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
    if (layers == (int) std::size(kLayerSlotWeights) || layers == (int) std::size(kLayerSlotWeights) - 1)   // the drafter's block last
        s.layer_weights.assign(std::begin(kLayerSlotWeights), std::begin(kLayerSlotWeights) + layers);
    if (g.mtp_layers > 0 && layers == g.n_moe) {   // no drafter: the profile still ranks the drafter's layer too, which the tier drops
        s.profile_layers = g.n_moe + 1;
        s.profile_layer_lo = 0;
    }
    s.lend_segment = 128ull << 20;   // a long prompt borrows part of the copies (PromptPath::begin)
    if (cudaHostAlloc((void**) &tier_rows_, (size_t) window_rows() * g.n_used * g.n_latent * sizeof(float),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        tier_rows_ = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    core::PeerExperts::set_capacity(window_rows() * g.n_used);   // a second card takes a whole window's pairs in one launch
    tier_ = std::make_unique<core::ExpertTier>(std::move(s));
    core::ExpertTier::Reserve res;
    res.copies = need;
    // Prompt buffers for at least an 8K-row chunk and staging for a layer's two-ahead copies of off-card experts.
    const uint64_t prompt_room = PromptPath::reserve_bytes(g, ctx_);
    res.homes = need + prompt_room;
    res.per_off = 2 * slot;
    // attach() still needs the full sum for plan_ext(). On reclaim the session is already
    // backed, so a copies-only tier needs just the module allowance above its free floor.
    res.beside_homes = res.homes - kModuleRoom;
    res.modules = kModuleRoom;
    if (!tier_->open(res, tier_rows_, reads, err)) return false;
    stage_experts_ = g.n_expert;
    return true;
}

model::Result Mistral5Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    if (!tier_->attach(err) || !(experts_ = TierExperts::make(*this, *tier_, tier_rows_, err)))
        return {model::Status::Error, "mistral5: " + err};
    // With homes on the card nothing can be lent, so the KV growth keeps the prompt's room free beside them. Copies-only,
    // a prompt borrows the copies (PromptPath::begin) and the floor stays the tier's own. The staging counts the experts
    // the card holds no copy of now: copies beside the homes that a shrink drops free far more than their staging takes
    // (every layer against two).
    prompt_reserve_bytes_ = 0;
    if (tier_->main_card_homes() > 0) {
        int max_off = 0;
        const int layers = (int) pack_.experts.size();
        for (int l = 0; l < layers; ++l) {
            int off = 0;
            for (int e = 0; e < pack_.geo.n_expert; ++e)
                off += tier_->locate(l, e).dev == nullptr;
            max_off = std::max(max_off, off);
        }
        prompt_reserve_bytes_ = PromptPath::reserve_bytes(pack_.geo, ctx_) + 2ull * (uint64_t) max_off * stage_slot_;
        basalt::log::info("basalt mistral5", "prompt reserve: %.0f MiB free above the VRAM reserve (%d expert%s a layer staged)",
                          (double) prompt_reserve_bytes_ / 1048576.0, max_off, max_off == 1 ? "" : "s");
    }
    (void) req;
    if (dmap_) {   // the head's rows are on the card now
        if (head_sharded_) {
            if (!read_output_rows(dmap_host_.data(), dhead_.rows, const_cast<uint8_t*>(dhead_.w), nullptr, err))
                return {model::Status::Error, "mistral5: " + err};
        } else {
            kernels::gather_rows(head_.w, (int64_t) mx8_bytes(1, head_.K), dmap_, dhead_.rows, const_cast<uint8_t*>(dhead_.w), nullptr);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's rows did not copy"};
    }
    if (head_screen_) {   // the draft head is on the card now
        basalt::kernels::mx_screen_pack(draft_head().w, (int) pack_.geo.n_embd, draft_head().rows, head_screen_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's copy failed"};
    }
    if (head_vproxy_ && vhead_ws_) {
        if (cudaMemset(vhead_ws_, 0, basalt::kernels::mx_vhead_scratch_bytes()) != cudaSuccess) {
            cudaGetLastError();
            head_vproxy_ = nullptr;
            vhead_ws_ = nullptr;
        } else {
            basalt::kernels::mx_vproxy_pack(head_.w, (int) pack_.geo.n_embd, head_.rows, head_vproxy_, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError();
                head_vproxy_ = nullptr;
                vhead_ws_ = nullptr;
            }
        }
    }
    {
        cudaDeviceProp prop{};
        const bool is_sm121 = cudaGetDeviceProperties(&prop, device_) == cudaSuccess && prop.major == 12 && prop.minor == 1;
        const char* q4_env = std::getenv("MISTRAL5_TRUNK_Q4");
        const std::string q4_mode = q4_env ? std::string(q4_env) : (is_sm121 ? "all" : "off");
        const char* mse_env = std::getenv("MISTRAL5_MSE_CLIP");
        const bool mse_clip = !mse_env || mse_env[0] != '0';
        const bool use_q4k = q4_mode == "q4k";
        const bool use_hybrid = q4_mode == "hybrid";
        const bool use_q40 = q4_mode == "all" || q4_mode == "q40" || use_hybrid;
        if (use_q40 || use_q4k) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t total_bytes = 0;
            int converted = 0;
            auto conv = [&](Mx8& m, bool prefer_q4k = false) -> bool {
                if (!m.w) return true;
                const bool want_q4k = (use_q4k || prefer_q4k) && m.K % 256 == 0;
                if (want_q4k) {
                    const uint64_t qb = (uint64_t) m.rows * (uint64_t) (m.K / 256) * 144;
                    void* dst = device_buf(qb);
                    if (!dst) return false;
                    mx8_to_q4_k(m.w, dst, m.rows, m.K, mse_clip, nullptr);
                    m.q4k = dst;
                    total_bytes += qb;
                    ++converted;
                    return true;
                }
                if (m.K % 128 != 0) return true;
                const uint64_t qb = (uint64_t) m.rows * (uint64_t) (m.K / 32) * 18;
                void* dst = device_buf(qb);
                if (!dst) return false;
                mx8_to_q4_0(m.w, dst, m.rows, m.K, mse_clip, nullptr);
                m.q4 = dst;
                total_bytes += qb;
                ++converted;
                return true;
            };
            for (BlockWeights& b : blocks_) {
                if (b.b.kind == Kind::Gdp && (!conv(b.gdp.in, false) || !conv(b.gdp.out, use_hybrid)))
                    return {model::Status::Error, "mistral5: out of device memory for 4-bit GDP"};
                if (b.b.kind == Kind::Mlp && (!conv(b.up, use_hybrid) || !conv(b.down, use_hybrid)))
                    return {model::Status::Error, "mistral5: out of device memory for 4-bit MLP"};
                if (b.moe.layer >= 0 && (!conv(b.moe.sh_up, use_hybrid) || !conv(b.moe.sh_down, use_hybrid)))
                    return {model::Status::Error, "mistral5: out of device memory for 4-bit shared expert"};
            }
            if (!head_vproxy_ && !conv(head_)) return {model::Status::Error, "mistral5: out of device memory for 4-bit head"};
            if (dmap_ && !conv(dhead_)) return {model::Status::Error, "mistral5: out of device memory for 4-bit draft head"};
            if (mtp_ && (!conv(mtp_w_.eh) || !conv(mtp_w_.moe.sh_up, use_hybrid) || !conv(mtp_w_.moe.sh_down, use_hybrid)))
                return {model::Status::Error, "mistral5: out of device memory for 4-bit MTP"};
            if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess)
                return {model::Status::Error, std::string("mistral5: 4-bit conversion failed: ") + cudaGetErrorString(e)};
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            basalt::log::info("basalt mistral5", "MISTRAL5_TRUNK_Q4=%s (mse_clip=%d): converted %d matrices (%.2f GiB) on card in %.1f ms",
                              q4_mode.c_str(), (int) mse_clip, converted, (double) total_bytes / (double) kGiB, ms);
        }
        // Native SM121 cuBLASLt FP4/MXFP8 prefill (F8_128x4 swizzled scales): bit-exact MXFP8 dense weights (+0 GiB when
        // Q4_0 decode frees packed MXFP8) and NVFP4 gdp.in at ~210-297 TFLOPS vs custom 1-CTA/SM GEMMs.
        const char* lt_env = std::getenv("MISTRAL5_PREFILL_LT");
        prefill_lt_ = lt_env ? (lt_env[0] != '0') : is_sm121;
        // Native SM121 NVFP4 (16-elem UE4M3 block-scaled E2M1) prefill on dense projections: converts MXFP8 -> MSE-clipped
        // NVFP4 and frees superseded MXFP8 whenever decode already uses Q4_0, saving ~0.79 GiB of resident VRAM.
        const char* nv4_env = std::getenv("MISTRAL5_PREFILL_NV4");
        const int nv4_mode = nv4_env ? std::atoi(nv4_env) : (is_sm121 ? 1 : 0);
        if (nv4_mode > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t new_b = 0, freed_b = 0;
            int converted = 0;
            auto conv_nv4 = [&](Mx8& m) -> bool {
                if (!m.w || m.K % 128 != 0 || m.rows % 128 != 0) return true;
                const uint64_t sc_off = ((uint64_t) m.rows * (uint64_t) (m.K >> 1) + 15) & ~(uint64_t) 15;
                const uint64_t mb = sc_off + (uint64_t) m.rows * (uint64_t) (m.K >> 4);
                uint8_t* dst = static_cast<uint8_t*>(device_buf(mb));
                if (!dst) return false;
                mx8_to_nvfp4(m.w, dst, m.rows, m.K, mse_clip, nullptr, prefill_lt_);
                if (cudaDeviceSynchronize() != cudaSuccess) return false;
                m.nv4 = dst;
                new_b += mb;
                ++converted;
                if (m.q4 || m.q4k) {
                    const uint64_t old_b = mx8_bytes(m.rows, m.K);
                    free_device_buf(m.w);
                    m.w = nullptr;
                    freed_b += old_b;
                }
                return true;
            };
            for (BlockWeights& b : blocks_) {
                if (b.b.kind == Kind::Gdp && nv4_mode >= 1 && !conv_nv4(b.gdp.in))
                    return {model::Status::Error, "mistral5: out of device memory for NVFP4 gdp_in"};
                if (b.moe.layer >= 0 && nv4_mode >= 2 && (!conv_nv4(b.moe.sh_up) || !conv_nv4(b.moe.sh_down)))
                    return {model::Status::Error, "mistral5: out of device memory for NVFP4 shared expert"};
                if (b.b.kind == Kind::Gdp && nv4_mode >= 3 && !conv_nv4(b.gdp.out))
                    return {model::Status::Error, "mistral5: out of device memory for NVFP4 gdp_out"};
                if (b.b.kind == Kind::Sdsa && nv4_mode >= 3 && (!conv_nv4(b.sdsa.qkv) || !conv_nv4(b.sdsa.out)))
                    return {model::Status::Error, "mistral5: out of device memory for NVFP4 sdsa"};
                if (b.b.kind == Kind::Mlp && nv4_mode >= 4 && (!conv_nv4(b.up) || !conv_nv4(b.down)))
                    return {model::Status::Error, "mistral5: out of device memory for NVFP4 dense mlp"};
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            basalt::log::info("basalt mistral5",
                              "MISTRAL5_PREFILL_NV4=%d (mse_clip=%d, lt=%d): converted %d matrices (%.2f GiB NVFP4, freed %.2f GiB MXFP8, net %+.2f GiB) in %.1f ms",
                              nv4_mode, (int) mse_clip, (int) prefill_lt_, converted, (double) new_b / (double) kGiB,
                              (double) freed_b / (double) kGiB, ((double) new_b - (double) freed_b) / (double) kGiB, ms);
        }
        if (prefill_lt_) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t new_b = 0, freed_b = 0;
            int converted = 0;
            auto conv_lt = [&](Mx8& m) -> bool {
                if (!m.w || m.nv4 || m.K % 128 != 0 || m.rows % 128 != 0) return true;
                const uint64_t sc_off = ((uint64_t) m.rows * (uint64_t) m.K + 15) & ~(uint64_t) 15;
                const uint64_t mb = sc_off + (uint64_t) m.rows * (uint64_t) (m.K >> 5);
                uint8_t* dst = static_cast<uint8_t*>(device_buf(mb));
                if (!dst) return false;
                mx8_to_lt_mx8(m.w, dst, m.rows, m.K, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) return false;
                m.mx8_lt = dst;
                new_b += mb;
                ++converted;
                if (m.q4 || m.q4k) {
                    const uint64_t old_b = mx8_bytes(m.rows, m.K);
                    free_device_buf(m.w);
                    m.w = nullptr;
                    freed_b += old_b;
                }
                return true;
            };
            for (BlockWeights& b : blocks_) {
                if (b.b.kind == Kind::Gdp && (!conv_lt(b.gdp.in) || !conv_lt(b.gdp.out)))
                    return {model::Status::Error, "mistral5: out of device memory for LT MXFP8 gdp"};
                if (b.b.kind == Kind::Sdsa && (!conv_lt(b.sdsa.qkv) || !conv_lt(b.sdsa.out) || !conv_lt(b.sdsa.idx_q)))
                    return {model::Status::Error, "mistral5: out of device memory for LT MXFP8 sdsa"};
                if (b.b.kind == Kind::Mlp && (!conv_lt(b.up) || !conv_lt(b.down)))
                    return {model::Status::Error, "mistral5: out of device memory for LT MXFP8 mlp"};
                if (b.moe.layer >= 0 && (!conv_lt(b.moe.sh_up) || !conv_lt(b.moe.sh_down)))
                    return {model::Status::Error, "mistral5: out of device memory for LT MXFP8 shared expert"};
            }
            if (mtp_) {
                if (!conv_lt(mtp_w_.eh))
                    return {model::Status::Error, "mistral5: out of device memory for LT MXFP8 mtp eh"};
                const int64_t qd = (int64_t) geo().n_head * geo().head_dim;
                const int64_t kv_rows = mtp_w_.sdsa.qkv.rows - qd;
                if (mtp_w_.sdsa.qkv.w && kv_rows > 0 && kv_rows % 128 == 0 && mtp_w_.sdsa.qkv.K % 128 == 0) {
                    Mx8 kv{};
                    kv.w = mtp_w_.sdsa.qkv.w + mx8_bytes(qd, mtp_w_.sdsa.qkv.K);
                    kv.rows = kv_rows;
                    kv.K = mtp_w_.sdsa.qkv.K;
                    if (!conv_lt(kv))
                        return {model::Status::Error, "mistral5: out of device memory for LT MXFP8 mtp qkv_kv"};
                    mtp_w_.sdsa.qkv_kv = kv;
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            basalt::log::info("basalt mistral5",
                              "MISTRAL5_PREFILL_LT=1: unpacked %d MXFP8 matrices (%.2f GiB, freed %.2f GiB, net %+.2f GiB) in %.1f ms",
                              converted, (double) new_b / (double) kGiB, (double) freed_b / (double) kGiB,
                              ((double) new_b - (double) freed_b) / (double) kGiB, ms);
        }
        const char* lat_env = std::getenv("MISTRAL5_LATENT");
        const std::string lat_mode = lat_env ? std::string(lat_env) : (is_sm121 ? "mx8" : "bf16");
        if (lat_mode == "mx8") {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t total_bytes = 0;
            int converted = 0;
            auto conv_lat = [&](Bf16& m) -> bool {
                if (!m.w || m.K % 128 != 0) return true;
                const uint64_t mb = mx8_bytes(m.rows, m.K);
                uint8_t* dst = static_cast<uint8_t*>(device_buf(mb));
                if (!dst) return false;
                bf16_to_mx8(m.w, dst, m.rows, m.K, nullptr);
                m.mx8 = {dst, m.rows, m.K};
                total_bytes += mb;
                ++converted;
                return true;
            };
            for (BlockWeights& b : blocks_) {
                if (b.moe.layer >= 0 && (!conv_lat(b.moe.lat_down) || !conv_lat(b.moe.lat_up)))
                    return {model::Status::Error, "mistral5: out of device memory for MXFP8 latent"};
            }
            if (mtp_ && (!conv_lat(mtp_w_.moe.lat_down) || !conv_lat(mtp_w_.moe.lat_up)))
                return {model::Status::Error, "mistral5: out of device memory for MXFP8 MTP latent"};
            if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess)
                return {model::Status::Error, std::string("mistral5: MXFP8 latent conversion failed: ") + cudaGetErrorString(e)};
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            basalt::log::info("basalt mistral5", "MISTRAL5_LATENT=mx8: converted %d matrices (%.1f MiB) on card in %.1f ms",
                              converted, (double) total_bytes / (1024.0 * 1024.0), ms);
        }
    }
    if (!shared_init(err)) return {model::Status::Error, "mistral5: " + err};
    for (int i = 0; i < slots_; ++i) {
        auto s = make_session(*this, err, i);
        if (!s) return {model::Status::Error, "mistral5: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& x : sessions)
        if (model::Result r = x->prepare(); !r.ok()) return r;
    uint64_t target_kv_budget = kv_pool_.pool.budget();
    if (slots_ > 1 && experts_ && experts_->all_on_card()) {
        double mult = std::min<double>((double) slots_, 2.5);
        if (const char* e = std::getenv("MISTRAL5_KV_POOL_MULT")) {
            const double v = std::atof(e);
            if (v >= 1.0) mult = std::min<double>((double) slots_, v);
        }
        if (mult > 1.0) {
            size_t free_now = 0, total_now = 0;
            if (basalt::core::gpu_mem_info(&free_now, &total_now) == cudaSuccess) {
                const uint64_t prompt_32k = PromptPath::buffer_bytes(pack_.geo, ctx_, PromptPath::max_chunk()) + (256ull << 20);
                const uint64_t host_cushion = tp_cfg_.active() ? (10ull << 30) : (6ull << 30);
                const uint64_t keep_aside = (uint64_t) reserve_mib_ * kMiB + prompt_32k + host_cushion;
                if (free_now > keep_aside) {
                    const uint64_t extra_room = (uint64_t) free_now - keep_aside;
                    const uint64_t one_conv_cells = cell_bytes(pack_.geo, kv_, mtp_) * (uint64_t) ctx_;
                    const uint64_t desired_extra = (uint64_t) ((mult - 1.0) * (double) one_conv_cells);
                    target_kv_budget += std::min(extra_room, desired_extra);
                }
            } else {
                cudaGetLastError();
            }
        }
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
    if (target_kv_budget > kv_pool_.pool.budget()) {
        kv_pool_.pool.set_budget(target_kv_budget);
        const uint64_t cb = cell_bytes(pack_.geo, kv_, mtp_);
        const uint64_t slots_state = (uint64_t) slots_ * slot_bytes(pack_.geo, mtp_);
        const int64_t approx_toks = (cb > 0 && target_kv_budget > slots_state)
                                        ? (int64_t) ((target_kv_budget - slots_state) / cb)
                                        : ctx_;
        basalt::log::info("basalt mistral5",
                          "elastic KV pool expanded to %.0f MiB (~%lld tokens across %d slots, 100%% experts on card)",
                          (double) target_kv_budget / 1048576.0, (long long) approx_toks, slots_);
    }
    return {};
}

uint64_t Mistral5Model::prompt_room() const {
    const uint64_t held = prompt_->held_bytes();
    return prompt_reserve_bytes_ > held ? prompt_reserve_bytes_ - held : 0;
}

}  // namespace basalt::models::mistral5
