// src/models/mistral5/model.hpp - a loaded Mistral 5 pack: the dense weights on the main card (MXFP8 products as released
// or rounded once from BF16, the router, the latent projections and the small products BF16), the token embedding in
// mapped host memory, the routed experts (MXFP4 as released) where core::ExpertTier places them.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/tensor_comm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/spec/draft_ctx.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/tp_protocol.hpp"
#include "models/mistral5/vision.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int64_t kDefaultContext = 32768;
constexpr int kMaxSecondCards = 5;   // --gpu-mode peer: the experts' blocks of layers on up to five cards beside the main one
/// MTP drafts after an anchor at most (the pack's depth caps it).
constexpr int kMaxDrafts = 3;
// a subset draft head's spare rows (spec::DraftCtx), of which a prompt may take kDraftCtxPromptRows; the target's picks
// are given rows kDraftCtxMin at a time
constexpr int64_t kDraftCtxRows = 512, kDraftCtxPromptRows = 384, kDraftCtxMin = 4;

/// An MXFP8 matrix (type 46) [rows][K] on the card, with optional SM121 4-bit decode (Q4_0/Q4_K) and prefill (MXFP4) copies.
struct Mx8 {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
    const void* q4 = nullptr;
    const void* q4k = nullptr;
    const uint8_t* nv4 = nullptr;
    const uint8_t* mx8_lt = nullptr;
};
/// A BF16 matrix [rows][K] on the card, with an optional MXFP8 decode copy (MISTRAL5_LATENT=mx8).
struct Bf16 {
    const uint16_t* w = nullptr;
    int64_t rows = 0, K = 0;
    Mx8 mx8;
};
/// A block's port on the residual streams: its read logits, its write logits and its retention logits (kStreams each).
struct Ports {
    const float *read = nullptr, *write = nullptr, *retain = nullptr;
};

struct SdsaWeights {
    Mx8 qkv, qkv_kv, out, idx_q;
    Bf16 idx_kw;   ///< the indexer's key projection (kIdxDim rows), its head weights, zero rows to a multiple of 16
    const float *q_norm = nullptr, *q_norm_b = nullptr, *k_norm = nullptr, *k_norm_b = nullptr;
};
struct GdpWeights {
    Mx8 in, out;
    Bf16 ab;       ///< the decay inputs (heads) and the steps' betas (heads x n)
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};
struct MoeWeights {
    int layer = -1;   ///< the experts' layer (the tier's index)
    const float *read = nullptr, *norm = nullptr, *bias = nullptr, *lat_norm = nullptr;
    Bf16 router, lat_down, lat_up;
    Mx8 sh_up, sh_down;
};
struct BlockWeights {
    Block b;
    int state = -1;   ///< the DeltaProduct's state index, or the sparse attention's cache index
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    Ports attn, ffn;
    GdpWeights gdp;
    SdsaWeights sdsa;
    Mx8 up, down;     ///< a dense MLP block's
    MoeWeights moe;   ///< layer -1: none
};
/// The MTP block: its input projection of [rms(embedding) | rms(hidden)], a sparse attention with BF16 caches, the
/// routed and shared experts, and its final norm before the model's head.
struct MtpWeights {
    const float *enorm = nullptr, *hnorm = nullptr, *norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    Mx8 eh;
    SdsaWeights sdsa;
    MoeWeights moe;
};

class TierExperts;
class PromptPath;
struct BatchScratch;

class Mistral5Model final : public model::LoadedModel {
public:
    Mistral5Model();
    ~Mistral5Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    model::PeerHooks* peer() const override;
    bool is_tensor_worker() const override { return tp_.is_worker(); }
    int run_tensor_worker(std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    bool tp_active() const { return tp_.active(); }
    bool tp_leader() const { return tp_.is_leader(); }
    bool tp_worker() const { return tp_.is_worker(); }
    int tp_size() const { return tp_.tp_size(); }
    int tp_rank() const { return tp_.tp_rank(); }
    bool tp_graph_ok() const { return !tp_.active() || tp_.supports_cuda_graph(); }
    core::TensorComm& tp_comm() { return tp_; }
    bool tp_side_reduce_on() const { return tp_.active() && tp_side_.active() && tp_side_reduce_; }
    void tp_all_reduce(float* buf, size_t count, cudaStream_t stream) {
        if (tp_.active()) tp_.all_reduce_sum(buf, count, stream);
    }
    void tp_all_reduce_decode(float* buf, size_t count, cudaStream_t stream) {
        if (tp_.active()) tp_.all_reduce_sum_decode(buf, count, stream);
    }
    void tp_all_reduce_bf16(uint16_t* buf, size_t count, cudaStream_t stream) {
        if (tp_.active()) tp_.all_reduce_sum_bf16(buf, count, stream);
    }
    void tp_all_reduce_i32(int32_t* buf, size_t count, cudaStream_t stream) {
        if (tp_.active()) tp_.all_reduce_sum_i32(buf, count, stream);
    }
    void tp_side_all_reduce_decode(float* buf, size_t count, cudaStream_t stream) {
        if (tp_side_.active()) tp_side_.all_reduce_sum_decode(buf, count, stream);
    }
    uint64_t next_tp_ckpt_id() { return ++tp_ckpt_seq_; }
    bool tp_send(const TpHeader& h, const void* payload = nullptr, size_t payload_bytes = 0, bool wait_ack = false,
                 std::string* err_out = nullptr);
    void tp_apply_draft_ctx(int64_t at, const int32_t* ids, int64_t k, void* stream);

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const std::vector<BlockWeights>& blocks() const { return blocks_; }
    const MtpWeights* mtp() const { return mtp_ ? &mtp_w_ : nullptr; }
    const uint16_t* embedding() const { return embd_dev_; }
    const uint16_t* embedding_host() const { return embd_host_; }   ///< null when the table is in VRAM
    const Mx8& head() const { return head_; }
    bool head_sharded() const { return head_sharded_; }
    float* vhead_pack() const { return vhead_pack_; }
    float* head_local() const { return head_local_; }
    /// The MTP block's head: the rows of the draft vocabulary's tokens (draft_map: a row's token), else the whole head
    /// (draft_map null).
    const Mx8& draft_head() const { return dhead_.w ? dhead_ : head_; }
    const int32_t* draft_map() const { return dmap_; }
    const uint8_t* head_screen() const { return head_screen_; }
    const void* head_vproxy() const { return head_vproxy_; }
    void* vhead_ws() const { return vhead_ws_; }
    /// The draft head's context rows (a subset head): a request's prompt (`prompt`, may be null) and the target's pick
    /// (`pick`, -1 none) noted, the tokens the subset lacks given spare rows (their head rows, their 2-bit copy and their
    /// map entries rewritten on `stream`). Rows only ever hold a token's own row, so a slot's draft read alongside picks
    /// from rows that are some token's.
    void draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream);
    const float* readout() const { return readout_; }
    const float* output_norm() const { return output_norm_; }
    KvFmt kv_fmt() const { return kv_; }
    bool prefill_lt() const { return prefill_lt_; }
    int device() const { return device_; }
    const model::LoadRequest& flags() const { return flags_; }
    int drafts() const { return drafts_; }   ///< the MTP's drafts after an anchor (0: no drafting)
    int window_cap() const { return window_cap_; }  ///< verify window cap (up to 8 for PLD+/tree, 1 when --spec < 2)
    core::ExpertTier* tier() const { return tier_.get(); }
    TierExperts* experts() const { return experts_.get(); }
    /// The experts a prompt stages a layer (0: every expert is on the card) and the bytes of each slot.
    int stage_experts() const { return stage_experts_; }
    uint64_t stage_slot() const { return stage_slot_; }
    bool experts_off() const;
    uint64_t weight_bytes() const { return weight_bytes_; }
    ImageEncoder& encoder() const { return vis_; }
    /// The slots a start runs (--max-running): each a session; with more than one, their windows batch.
    int slots() const { return slots_; }
    /// The rows of a batch window (every running slot's draft window side by side, at least a session window's kRows, at
    /// most kBatchCap); 0 with one slot. The experts' hand-off (TierExperts) and the peer's take this many rows.
    int batch_rows() const { return batch_rows_; }
    /// The rows a window of any kind holds at most: the hand-off's size.
    int window_rows() const { return batch_rows_ > kRows ? batch_rows_ : kRows; }
    /// What every session shares: one stream (so a slot's work never runs beside another's on the shared buffers), the
    /// prompt path, the batch window's scratch and graphs. Made with the first session.
    cudaStream_t stream() const { return stream_; }
    /// A window's routed experts run beside its mixer on side() (forked and joined with these events, one window at a time).
    cudaStream_t side() const { return side_; }
    cudaEvent_t fork_ev() const { return fork_ev_; }
    cudaEvent_t join_ev() const { return join_ev_; }
    PromptPath& prompt() const { return *prompt_; }
    BatchScratch& batch() const { return *batch_; }
    bool shared_init(std::string& err);
    /// The sessions' KV pool: one conversation of the whole context's cells and every slot's state (continuous.md).
    core::SharedKvPool& kv_pool() const { return kv_pool_; }
    int reserve_mib() const { return reserve_mib_; }
    /// Device bytes KV growth leaves free for a prompt chunk: a full-width chunk's buffers and the staging of the experts
    /// off the card, less what the open prompt path already holds; 0 when the card holds only copies, which a prompt
    /// borrows instead.
    uint64_t prompt_room() const;

private:
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    float* small_slice(const std::string& name, uint64_t total_floats, uint64_t off_floats, uint64_t floats,
                       core::LoadPlan& reads, int file, std::string& err);
    float* small_sections(const std::string& name, const std::vector<int64_t>& full_sec_rows, int64_t cols,
                          core::LoadPlan& reads, int file, std::string& err);
    bool mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m, std::string& err);
    bool mx8_sections(const std::string& name, const std::vector<int64_t>& full_sec_rows,
                      const std::vector<bool>& slice_sec, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                      std::string& err);
    bool mx8_kslice(const std::string& name, int64_t rows, int64_t full_K, core::LoadPlan& reads, int file, Mx8& m,
                    std::string& err);
    bool bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Bf16& m, std::string& err);
    bool bf16_sections(const std::string& name, const std::vector<int64_t>& full_sec_rows, int64_t K,
                       core::LoadPlan& reads, int file, Bf16& m, std::string& err);
    bool ports(const std::string& b, const char* port, core::LoadPlan& reads, int file, Ports& p, std::string& err);
    bool sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err);
    bool moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err);
    void* device_buf(uint64_t bytes);
    void free_device_buf(const void* p);
    bool draft_vocab(std::string& err);
    bool read_output_rows(const int32_t* ids, int64_t count, uint8_t* dst_dev, cudaStream_t stream, std::string& err) const;
    bool open_tier(const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads, std::string& err);

    Pack pack_;
    Geometry full_geo_{};
    core::TensorTpConfig tp_cfg_{};
    core::TensorComm tp_;
    core::TensorComm tp_side_;
    bool tp_side_reduce_ = false;
    uint64_t tp_ckpt_seq_ = 0;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<BlockWeights> blocks_;
    MtpWeights mtp_w_;
    bool mtp_ = false;
    int drafts_ = 0;
    int window_cap_ = 1;
    std::vector<void*> dev_;
    uint16_t* embd_host_ = nullptr;
    uint16_t* embd_dev_ = nullptr;
    Mx8 head_;
    bool head_sharded_ = false;
    uint64_t output_file_off_ = 0;
    float* vhead_pack_ = nullptr;      // [window_rows()][256]: TP=2 sharded mx_vhead top-64 all-reduce buffer
    float* head_local_ = nullptr;      // [window_rows()][head_.rows]: TP=2 local vocab-shard logits buffer
    Mx8 dhead_;
    int32_t* dmap_ = nullptr;
    std::vector<int32_t> dmap_host_;
    uint8_t* head_screen_ = nullptr;   // the draft head's 2-bit copy (mx_screen)
    void* head_vproxy_ = nullptr;      // the verify head's 2-bit copy (mx_vhead)
    void* vhead_ws_ = nullptr;         // mx_vhead's scratch (zeroed on attach, self-zeroed per call)
    spec::DraftCtx dctx_;              // the subset head's spare rows: after its dbase_ own
    int64_t dbase_ = 0;
    int32_t* dctx_ids_ = nullptr;      // the spare rows' tokens, staged for their gather
    int32_t* dctx_host_ = nullptr;     // page-locked: their copy's source
    std::mutex dctx_mu_;
    float *readout_ = nullptr, *output_norm_ = nullptr;
    uint64_t weight_bytes_ = 0;
    KvFmt kv_ = KvFmt::Fp8;
    bool prefill_lt_ = false;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    int reserve_mib_ = 0;
    uint64_t prompt_reserve_bytes_ = 0;
    std::unique_ptr<core::ExpertTier> tier_;
    std::unique_ptr<TierExperts> experts_;
    float* tier_rows_ = nullptr;
    int stage_experts_ = 0;
    uint64_t stage_slot_ = 0;
    mutable ImageEncoder vis_;
    int slots_ = 1, batch_rows_ = 0;
    cudaStream_t stream_ = nullptr, side_ = nullptr;
    cudaEvent_t fork_ev_ = nullptr, join_ev_ = nullptr;
    std::unique_ptr<PromptPath> prompt_;
    std::unique_ptr<BatchScratch> batch_;
    mutable core::SharedKvPool kv_pool_;
};

/// --draft-vocab FILE (empty: the shipped list; `none`: the whole head), set while the flags are read.
std::string& draft_vocab_file();
/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err, int slot_id = 0);
/// The device bytes of a position's cells (every cache's, side by side) and of a slot's own state and graphs.
uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp);
uint64_t slot_bytes(const Geometry& g, bool mtp);
/// The device bytes of the batch window's shared scratch for `rows` rows (0: none).
uint64_t batch_bytes(const Geometry& g, int rows, int64_t context);

}  // namespace basalt::models::mistral5
