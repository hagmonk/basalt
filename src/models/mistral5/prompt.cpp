// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>

#include <algorithm>
#include <unordered_map>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

struct LtPlan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayout_t lB = nullptr;
    cublasLtMatrixLayout_t lC = nullptr;
    cublasLtMatmulAlgo_t algo{};
};
using LtPlanMap = std::unordered_map<uint64_t, LtPlan>;

void destroy_lt_plans(void* p) {
    auto* m = static_cast<LtPlanMap*>(p);
    if (!m) return;
    for (auto& kv : *m) {
        if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
        if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
        if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
        if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
    }
    delete m;
}

}  // namespace

static_assert(PromptPath::kMaxChunk >= kGridRows && PromptPath::kMaxChunk % kGridRows == 0,
              "kMaxChunk must be a multiple of kGridRows");

int PromptPath::max_chunk() {
    static const int cap = [] {
        if (const char* e = std::getenv("MISTRAL5_CHUNK_32K")) return e[0] != '0' ? PromptPath::kMaxChunk : kGridRows;
        int d = 0, maj = 0, min = 0;
        if (cudaGetDevice(&d) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
            maj == 12 && min == 1)
            return PromptPath::kMaxChunk;
        return kGridRows;
    }();
    return cap;
}

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    if (aux_) cudaStreamSynchronize(aux_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], fork_ev_, join_ev_})
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : staged_)
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    destroy_lt_plans(lt_cache_);
    lt_cache_ = nullptr;
    if (lt_) cublasLtDestroy((cublasLtHandle_t) lt_);
    if (aux_blas_) cublasDestroy((cublasHandle_t) aux_blas_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (aux_) cudaStreamDestroy(aux_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches, and the other way: its experts are copied card to card in one hop in
    // place of two through the bounce. Peer access is enabled here for each pair that allows it.
    direct_.assign(peers.size(), 0);
    const auto reach = [&](int from, int to) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
            cudaGetLastError();
            return false;
        }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        cudaGetLastError();
        cudaSetDevice(cur);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
    };
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = reach(m_.device(), peers[c]->device()) && reach(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&aux_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &fork_ev_, &join_ev_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt path's events";
            return false;
        }
    for (cudaEvent_t& e : staged_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt path's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) kStageRing * 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr, ah = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS || cublasCreate(&ah) != CUBLAS_STATUS_SUCCESS) {
        if (h) cublasDestroy(h);
        if (ah) cublasDestroy(ah);
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    aux_blas_ = ah;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    cublasSetMathMode(ah, CUBLAS_DEFAULT_MATH);
    cublasLtHandle_t lth = nullptr;
    if (cublasLtCreate(&lth) == CUBLAS_STATUS_SUCCESS) {
        lt_ = lth;
        lt_cache_ = new LtPlanMap();
    }
    return open_bounce(err);
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows) {
    const int64_t R = rows, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, context, nullptr, &sum);
    sum += mx::act_bytes(R, wide) + 128 * (uint64_t) (wide >> 4);
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += mx::act_bytes(R, LT);
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += 2 * (uint64_t) R * g.n_embd * 2 + 2 * kBlasWorkspace;
    sum += ExpertBufs::hidden_bytes(g, rows) + mx::act_bytes(R, g.n_ff_exp) + 128 * (uint64_t) (g.n_ff_exp >> 5);
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows); }

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a(mx::act_bytes(R, wide) + 128 * (size_t) (wide >> 4));
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4), eb_.exp = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = a(ExpertBufs::hidden_bytes(g, rows_));
    sh_xq_h_ = a(mx::act_bytes(R, g.n_ff_exp) + 128 * (size_t) (g.n_ff_exp >> 5));
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    xq_lat_ = a(mx::act_bytes(R, LT));
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    aux_xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_ = a(kBlasWorkspace);
    aux_blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return cudaSuccess;
}

void PromptPath::free_all() {
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    sh_xq_h_ = nullptr;
    aux_xb_ = nullptr;
    aux_blas_ws_ = nullptr;
    pass_streams_.clear();
    pass_io_.clear();
    hold_ = false;
}

int PromptPath::pass_limit() const { return kPassChunks; }

void PromptPath::use(int s) {
    w_->streams = pass_streams_[(size_t) s];
    w_->io = pass_io_[(size_t) s];
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most max_chunk()
    const int cap = max_chunk();
    if (!began_) fit_ = cap;   // a fresh read tries the widest buffers again
    const int want = (rows > kGridRows && m_.experts()->all_on_card())
        ? fit_
        : (rows > 4096 && m_.experts()->all_on_card())
            ? std::min(fit_, kGridRows)
            : std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (cached_small_ && !began_ && want <= rows_ && !staging_ && m_.experts()->all_on_card()) {
        began_ = true;
        return true;
    }
    if (began_ && !end(st, err)) return false;
    if (cached_small_) {
        cached_small_ = false;
        free_all();
    }
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    // the streams of the chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them)
    uint64_t extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (rows + rows_ - 1) / rows_) - 1) * rows_ * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        const uint64_t need = own + extra + 2 * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need);
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        const uint64_t need = tier->free_floor() + own + 2 * (uint64_t) most * slot;
        const uint64_t spare = free_b > need ? free_b - need : 0;
        pass = (int) std::min<uint64_t>({(uint64_t) kMaxPass, 1 + spare / (rows_ * pass_row_bytes(g)),
                                        (uint64_t) ((rows + rows_ - 1) / rows_)});
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    cudaError_t status = alloc_all();
    stage_n_ = most;
    if (status == cudaSuccess && most > 0) {
        const size_t bytes = 2 * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        status = cudaMalloc((void**) &staging_, bytes);
        if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, bytes, copy_);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) core::device_take(bufs_, (size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) core::device_take(bufs_, (size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (pass_cap() > 1)
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_);
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    eb_.neuron_major = m_.experts()->zeroskip_mode() == 3;
    eb_.up_neuron_major = m_.experts()->up_neuron_major();
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                Staged x{k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->peer_card_index(l), x.bk = nb++;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    began_ = true;
    return true;
}

bool PromptPath::begin_exact(cudaStream_t st, int chunk_rows, int passes, std::string& err) {
    if (chunk_rows < 1 || passes < 1) {
        err = "invalid TP prompt geometry";
        return false;
    }
    if (began_ && rows_ == chunk_rows && (int) pass_streams_.size() >= passes) return true;
    if (cached_small_ && !began_ && rows_ == chunk_rows && (int) pass_streams_.size() >= passes && !staging_ &&
        m_.experts()->all_on_card()) {
        began_ = true;
        return true;
    }
    if (began_ && !end(st, err)) return false;
    if (cached_small_) {
        cached_small_ = false;
        free_all();
    }
    rows_ = chunk_rows;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    const uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    const uint64_t extra = passes > 1 ? (uint64_t) (passes - 1) * rows_ * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        const uint64_t need = own + extra + 2 * (uint64_t) most * slot;
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the TP worker prompt path";
            return false;
        }
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        if (round < 8 && tier->partial_lend() && tier->lend(need)) {
            tier->settle();
            most = most_off();
            continue;
        }
        if (round == 8 && !tier->frozen()) {
            tier->lend_all();
            tier->settle();
            most = most_off();
            continue;
        }
        err = "TP worker has insufficient VRAM for rank 0 prompt chunk (" + std::to_string(rows_) + "x" +
              std::to_string(passes) + ")";
        return false;
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    cudaError_t status = alloc_all();
    stage_n_ = most;
    if (status == cudaSuccess && most > 0) {
        const size_t bytes = 2 * (size_t) most * slot + 4096;
        status = cudaMalloc((void**) &staging_, bytes);
        if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, bytes, copy_);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        free_all();
        err = std::string("TP worker cannot prepare prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < passes; ++s) {
        bool ok = true;
        float* sb = (float*) core::device_take(bufs_, (size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) core::device_take(bufs_, (size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {
            cudaGetLastError();
            free_all();
            err = "TP worker cannot allocate prompt pass buffers";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    eb_.neuron_major = m_.experts()->zeroskip_mode() == 3;
    eb_.up_neuron_major = m_.experts()->up_neuron_major();
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                Staged x{k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (!x.host) {
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->peer_card_index(l), x.bk = nb++;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "TP worker cannot write prompt expert tables";
        return false;
    }
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    if (!staging_ && m_.experts()->all_on_card() && rows_ <= max_chunk()) {
        const uint64_t keep_free = rows_ > kGridRows ? (10ull << 30) : (8ull << 30);
        size_t free_b = 0, total_b = 0;
        if (rows_ <= kMinChunk ||
            (core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b >= keep_free)) {
            cached_small_ = true;
            return true;
        }
    }
    cached_small_ = false;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    free_all();
    return restore_tier(st, err);
}

void PromptPath::release_cached() {
    if (!began_ && cached_small_) {
        if (copy_) cudaStreamSynchronize(copy_);
        if (aux_) cudaStreamSynchronize(aux_);
        cached_small_ = false;
        free_all();
    }
}

uint64_t PromptPath::held_bytes() const {
    if (!began_ && !cached_small_) return 0;
    return work_bytes(rows_) + (staging_ ? 2 * (uint64_t) stage_n_ * m_.stage_slot() + 4096 : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    bool no_room = false;
    if (!tier->reclaim(err, true, &no_room)) {
        if (!no_room) return false;
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    const int slot = stage_i_++ & (kStageRing - 1);
    cudaEventSynchronize(staged_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kMaxChunk;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_[slot], st);
}

void PromptPath::stage_batch(const int32_t* tokens, const int32_t* positions, int rows, cudaStream_t st) {
    const int slot = stage_i_++ & (kStageRing - 1);
    cudaEventSynchronize(staged_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kMaxChunk;
    std::copy(tokens, tokens + rows, io);
    std::copy(positions, positions + rows, io + kMaxChunk);
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_[slot], st);
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are all on one card; where it reaches the main card they go card to card (below)
    int card = -1;
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) {
            card = x.card;
            break;
        }
    const bool direct = card >= 0 && !direct_.empty() && direct_[(size_t) card];
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    if (card >= 0 && !direct) {
        cudaSetDevice(m_.tier()->peers()[(size_t) card]->device());
        cudaStreamWaitEvent(bounce_.st[(size_t) card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[(size_t) card]);
        cudaEventRecord(bounce_.out[(size_t) card * 2 + b], bounce_.st[(size_t) card]);
        cudaSetDevice(m_.device());
    }
    // the RAM homes: the page-locked ones in one call, any other (a file's memory) a call each
    for (const Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
        if (x.batch) {
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    if (direct) {   // one hop: the second card's memory into the staging, on the main card's copy stream
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToDevice, copy_);
    } else if (card >= 0) {
        cudaStreamWaitEvent(copy_, bounce_.out[(size_t) card * 2 + b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(bounce_slot(b, x.bk));
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(copied_[b], copy_);
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    if (!staging_) return;
    cudaEventRecord(done_[0], st);   // the chunk before's last reads of the staging come first
    cudaEventRecord(done_[1], st);
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    if (m.nv4) {
        p.base = m.nv4;
        p.nvfp4 = true;
        p.out_scale = 1.0f / 512.0f;   // kWBoost(64) * kABoost(8)
    } else {
        p.base = m.w;
    }
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::lt_gemm(bool nv4, const void* w_codes, const void* w_scales, const void* a_codes, const void* a_scales,
                         int M, int N, int K, float alpha, void* y, bool out_bf16, cudaStream_t st) {
    const auto lt = static_cast<cublasLtHandle_t>(lt_);
    auto* cache = static_cast<LtPlanMap*>(lt_cache_);
    const uint64_t key = ((uint64_t) nv4 << 63) | ((uint64_t) out_bf16 << 62) |
                         ((uint64_t) (M & 0xFFFFFu) << 40) | ((uint64_t) (N & 0xFFFFFu) << 20) | (uint64_t) (K & 0xFFFFFu);
    LtPlan* plan = nullptr;
    if (cache) {
        if (auto it = cache->find(key); it != cache->end()) plan = &it->second;
    }
    LtPlan local{};
    if (!plan) {
        if (cublasLtMatmulDescCreate(&local.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("mistral5 prompt lt_gemm: desc create failed");
        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        const cublasLtMatmulMatrixScale_t sm = nv4 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                                                   : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scales, sizeof(w_scales));
        cublasLtMatmulDescSetAttribute(local.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scales, sizeof(a_scales));

        const cudaDataType_t dt_in = nv4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
        const cudaDataType_t dt_out = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
        cublasLtMatrixLayoutCreate(&local.lA, dt_in, (uint64_t) K, (uint64_t) M, (int64_t) K);
        cublasLtMatrixLayoutCreate(&local.lB, dt_in, (uint64_t) K, (uint64_t) N, (int64_t) K);
        cublasLtMatrixLayoutCreate(&local.lC, dt_out, (uint64_t) M, (uint64_t) N, (int64_t) M);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        const size_t ws_b = kBlasWorkspace;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_b, sizeof(ws_b));
        cublasLtMatmulHeuristicResult_t res{};
        int nres = 0;
        const cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, local.desc, local.lA, local.lB, local.lC, local.lC,
                                                                 pref, 1, &res, &nres);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs != CUBLAS_STATUS_SUCCESS || nres == 0) {
            cublasLtMatrixLayoutDestroy(local.lA);
            cublasLtMatrixLayoutDestroy(local.lB);
            cublasLtMatrixLayoutDestroy(local.lC);
            cublasLtMatmulDescDestroy(local.desc);
            throw std::runtime_error("mistral5 prompt lt_gemm: heuristic failed (" + std::to_string((int) hs) + ")");
        }
        local.algo = res.algo;
        if (cache) plan = &cache->emplace(key, local).first->second;
        else plan = &local;
    } else {
        cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scales, sizeof(w_scales));
        cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scales, sizeof(a_scales));
    }

    const float beta = 0.0f;
    const cublasStatus_t ms = cublasLtMatmul(lt, plan->desc, &alpha, w_codes, plan->lA, a_codes, plan->lB, &beta,
                                             y, plan->lC, y, plan->lC, &plan->algo, blas_ws_, kBlasWorkspace, st);
    if (!cache) {
        cublasLtMatrixLayoutDestroy(local.lA);
        cublasLtMatrixLayoutDestroy(local.lB);
        cublasLtMatrixLayoutDestroy(local.lC);
        cublasLtMatmulDescDestroy(local.desc);
    }
    if (ms != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("mistral5 prompt lt_gemm: matmul failed (" + std::to_string((int) ms) + ")");
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    if (m_.prefill_lt() && lt_ && m.mx8_lt) {
        uint8_t* ac = xq_codes();
        uint8_t* as = xq_scales(rows, (int) m.K);
        quantize_f32_to_mxfp8_lt(x, rows, (int) m.K, ac, as, st);
        const size_t wsc_off = ((size_t) m.rows * (size_t) m.K + 15) & ~(size_t) 15;
        lt_gemm(false, m.mx8_lt, m.mx8_lt + wsc_off, ac, as, (int) m.rows, rows, (int) m.K, 1.0f, y, false, st);
        return;
    }
    plan_rows(rows, st);
    if (m.nv4) mx::quantize_tokens_nvfp4(x, rows, m.K, m.K, xq_, st);
    else mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
    mx::Product p = one(m, xq_, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mx8_bf16(const Mx8& m, const float* x, int rows, uint16_t* y, cudaStream_t st) {
    if (m_.prefill_lt() && lt_ && m.mx8_lt) {
        uint8_t* ac = xq_codes();
        uint8_t* as = xq_scales(rows, (int) m.K);
        quantize_f32_to_mxfp8_lt(x, rows, (int) m.K, ac, as, st);
        const size_t wsc_off = ((size_t) m.rows * (size_t) m.K + 15) & ~(size_t) 15;
        lt_gemm(false, m.mx8_lt, m.mx8_lt + wsc_off, ac, as, (int) m.rows, rows, (int) m.K, 1.0f, y, true, st);
        return;
    }
    plan_rows(rows, st);
    if (m.nv4) mx::quantize_tokens_nvfp4(x, rows, m.K, m.K, xq_, st);
    else mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
    mx::Product p = one(m, xq_, rows);
    p.dst_bf16 = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mx8_preq(const Mx8& m, int rows, float* y, cudaStream_t st) {
    if (m_.prefill_lt() && lt_ && (m.nv4 || m.mx8_lt)) {
        if (m.nv4) {
            const size_t wsc_off = ((size_t) m.rows * (size_t) (m.K >> 1) + 15) & ~(size_t) 15;
            lt_gemm(true, m.nv4, m.nv4 + wsc_off, xq_codes(), xq_scales_w4(rows, (int) m.K),
                    (int) m.rows, rows, (int) m.K, 1.0f / 512.0f, y, false, st);
        } else {
            const size_t wsc_off = ((size_t) m.rows * (size_t) m.K + 15) & ~(size_t) 15;
            lt_gemm(false, m.mx8_lt, m.mx8_lt + wsc_off, xq_codes(), xq_scales(rows, (int) m.K),
                    (int) m.rows, rows, (int) m.K, 1.0f, y, false, st);
        }
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, xq_, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mx8_preq_bf16(const Mx8& m, int rows, uint16_t* y, cudaStream_t st) {
    if (m_.prefill_lt() && lt_ && (m.nv4 || m.mx8_lt)) {
        if (m.nv4) {
            const size_t wsc_off = ((size_t) m.rows * (size_t) (m.K >> 1) + 15) & ~(size_t) 15;
            lt_gemm(true, m.nv4, m.nv4 + wsc_off, xq_codes(), xq_scales_w4(rows, (int) m.K),
                    (int) m.rows, rows, (int) m.K, 1.0f / 512.0f, y, true, st);
        } else {
            const size_t wsc_off = ((size_t) m.rows * (size_t) m.K + 15) & ~(size_t) 15;
            lt_gemm(false, m.mx8_lt, m.mx8_lt + wsc_off, xq_codes(), xq_scales(rows, (int) m.K),
                    (int) m.rows, rows, (int) m.K, 1.0f, y, true, st);
        }
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, xq_, rows);
    p.dst_bf16 = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mx8_lt_from(const Mx8& m, const uint8_t* ac, const uint8_t* as, int rows, float* y, cudaStream_t st) {
    const size_t wsc_off = ((size_t) m.rows * (size_t) m.K + 15) & ~(size_t) 15;
    lt_gemm(false, m.mx8_lt, m.mx8_lt + wsc_off, ac, as, (int) m.rows, rows, (int) m.K, 1.0f, y, false, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    const bool is_shared = up.rows <= m_.geo().n_ff_exp;
    if (m_.prefill_lt() && lt_ && up.mx8_lt && down.mx8_lt) {
        uint8_t* ac = xq_codes();
        uint8_t* as = xq_scales(rows, (int) up.K);
        quantize_f32_to_mxfp8_lt(x, rows, (int) up.K, ac, as, st);
        const size_t u_wsc = ((size_t) up.rows * (size_t) up.K + 15) & ~(size_t) 15;
        // Dense MLP layers have no concurrent MoE, so reuse eb_.xq_h for h_bf16 and w_->proj for MXFP8 H.
        uint16_t* h_bf16 = reinterpret_cast<uint16_t*>(is_shared ? static_cast<void*>(w_->proj) : eb_.xq_h);
        lt_gemm(false, up.mx8_lt, up.mx8_lt + u_wsc, ac, as, (int) up.rows, rows, (int) up.K, 1.0f, h_bf16, true, st);
        uint8_t* hc = static_cast<uint8_t*>(is_shared ? (sh_xq_h_ ? sh_xq_h_ : eb_.xq_h) : static_cast<void*>(w_->proj));
        uint8_t* hs = hc + (((size_t) rows * (size_t) up.rows + 15) & ~(size_t) 15);
        relu2_bf16_to_mxfp8_lt(h_bf16, rows, (int) up.rows, m_.geo().clamp, hc, hs, st);
        const size_t d_wsc = ((size_t) down.rows * (size_t) down.K + 15) & ~(size_t) 15;
        lt_gemm(false, down.mx8_lt, down.mx8_lt + d_wsc, hc, hs, (int) down.rows, rows, (int) down.K, 1.0f, y, false, st);
        return;
    }
    plan_rows(rows, st);
    if (up.nv4) mx::quantize_tokens_nvfp4(x, rows, up.K, up.K, xq_, st);
    else mx::quantize_tokens(x, rows, up.K, up.K, xq_, st);
    mx::Product u = one(up, xq_, rows);
    void* h_act = (is_shared && sh_xq_h_) ? sh_xq_h_ : eb_.xq_h;
    u.relu2_act = h_act;
    u.relu2_nvfp4 = down.nv4 != nullptr;
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, h_act, rows);
    if (down.nv4) d.out_scale = 1.0f / 64.0f;   // post-ReLU^2 NVFP4 activations use kABoost=1 (no clip up to 2688)
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::mlp_preq(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    const bool is_shared = up.rows <= m_.geo().n_ff_exp;
    if (m_.prefill_lt() && lt_ && up.mx8_lt && down.mx8_lt) {
        const size_t u_wsc = ((size_t) up.rows * (size_t) up.K + 15) & ~(size_t) 15;
        uint16_t* h_bf16 = reinterpret_cast<uint16_t*>(is_shared ? static_cast<void*>(w_->proj) : eb_.xq_h);
        lt_gemm(false, up.mx8_lt, up.mx8_lt + u_wsc, xq_codes(), xq_scales(rows, (int) up.K),
                (int) up.rows, rows, (int) up.K, 1.0f, h_bf16, true, st);
        uint8_t* hc = static_cast<uint8_t*>(is_shared ? (sh_xq_h_ ? sh_xq_h_ : eb_.xq_h) : static_cast<void*>(w_->proj));
        uint8_t* hs = hc + (((size_t) rows * (size_t) up.rows + 15) & ~(size_t) 15);
        relu2_bf16_to_mxfp8_lt(h_bf16, rows, (int) up.rows, m_.geo().clamp, hc, hs, st);
        const size_t d_wsc = ((size_t) down.rows * (size_t) down.K + 15) & ~(size_t) 15;
        lt_gemm(false, down.mx8_lt, down.mx8_lt + d_wsc, hc, hs, (int) down.rows, rows, (int) down.K, 1.0f, y, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product u = one(up, xq_, rows);
    void* h_act = (is_shared && sh_xq_h_) ? sh_xq_h_ : eb_.xq_h;
    u.relu2_act = h_act;
    u.relu2_nvfp4 = down.nv4 != nullptr;
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, h_act, rows);
    if (down.nv4) d.out_scale = 1.0f / 64.0f;   // post-ReLU^2 NVFP4 activations use kABoost=1 (no clip up to 2688)
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::mlp_preq_bf16(const Mx8& up, const Mx8& down, int rows, uint16_t* y, cudaStream_t st) {
    const bool is_shared = up.rows <= m_.geo().n_ff_exp;
    if (m_.prefill_lt() && lt_ && up.mx8_lt && down.mx8_lt) {
        const size_t u_wsc = ((size_t) up.rows * (size_t) up.K + 15) & ~(size_t) 15;
        uint16_t* h_bf16 = reinterpret_cast<uint16_t*>(is_shared ? static_cast<void*>(w_->proj) : eb_.xq_h);
        lt_gemm(false, up.mx8_lt, up.mx8_lt + u_wsc, xq_codes(), xq_scales(rows, (int) up.K),
                (int) up.rows, rows, (int) up.K, 1.0f, h_bf16, true, st);
        uint8_t* hc = static_cast<uint8_t*>(is_shared ? (sh_xq_h_ ? sh_xq_h_ : eb_.xq_h) : static_cast<void*>(w_->proj));
        uint8_t* hs = hc + (((size_t) rows * (size_t) up.rows + 15) & ~(size_t) 15);
        relu2_bf16_to_mxfp8_lt(h_bf16, rows, (int) up.rows, m_.geo().clamp, hc, hs, st);
        const size_t d_wsc = ((size_t) down.rows * (size_t) down.K + 15) & ~(size_t) 15;
        lt_gemm(false, down.mx8_lt, down.mx8_lt + d_wsc, hc, hs, (int) down.rows, rows, (int) down.K, 1.0f, y, true, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product u = one(up, xq_, rows);
    void* h_act = (is_shared && sh_xq_h_) ? sh_xq_h_ : eb_.xq_h;
    u.relu2_act = h_act;
    u.relu2_nvfp4 = down.nv4 != nullptr;
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, h_act, rows);
    if (down.nv4) d.out_scale = 1.0f / 64.0f;
    d.dst_bf16 = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, rows, y, ld_y, false, st);
}

void PromptPath::bf16_preq(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    gemm_xb(w, n_out, K, rows, y, ld_y, false, st);
}

void PromptPath::bf16_preq_bf16(const uint16_t* w, int64_t n_out, int64_t K, int rows, uint16_t* y, int64_t ld_y,
                                cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16_bf16: K past the model width");
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF,
                                          (int) K, xb_, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_16BF, (int) ld_y,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("mistral5 prompt bf16_bf16: cuBLAS status " + std::to_string((int) e));
}

// y [rows][ld_y] (+)= xb_ [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate,
                         cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    bk::f32_to_bf16_bulk(x, xb_, n, st);
    gemm_xb(lat_down, g.n_latent, E, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, false, st);
    bf16_lo(x, xb_, n, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

void PromptPath::gemm_aux_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate) {
    const cublasHandle_t h = (cublasHandle_t) aux_blas_;
    cublasSetStream(h, aux_);
    cublasSetWorkspace(h, aux_blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          aux_xb_, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt aux_bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::aux_bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt aux_bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, aux_xb_, (int64_t) rows * K, aux_);
    gemm_aux_xb(w, n_out, K, rows, y, ld_y, false);
}

void PromptPath::aux_bf16_preq(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt aux_bf16: K past the model width");
    gemm_aux_xb(w, n_out, K, rows, y, ld_y, false);
}

void PromptPath::aux_bf16_preq_bf16(const uint16_t* w, int64_t n_out, int64_t K, int rows, uint16_t* y, int64_t ld_y) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt aux_bf16_bf16: K past the model width");
    const cublasHandle_t h = (cublasHandle_t) aux_blas_;
    cublasSetStream(h, aux_);
    cublasSetWorkspace(h, aux_blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          aux_xb_, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_16BF, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("mistral5 prompt aux_bf16_bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::aux_route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                           const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    bk::f32_to_bf16_bulk(x, aux_xb_, n, aux_);
    gemm_aux_xb(lat_down, g.n_latent, E, rows, lat, g.n_latent, false);
    gemm_aux_xb(router, g.n_expert, E, rows, rlog, g.n_expert, false);
    bf16_lo(x, aux_xb_, n, aux_);
    gemm_aux_xb(router, g.n_expert, E, rows, rlog, g.n_expert, true);
    bk::router_select(rlog, bias, rows, ra, ids, rw, aux_);
}

void PromptPath::aux_route_preq(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                                const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    gemm_aux_xb(lat_down, g.n_latent, E, rows, lat, g.n_latent, false);
    gemm_aux_xb(router, g.n_expert, E, rows, rlog, g.n_expert, false);
    bf16_lo(x, aux_xb_, n, aux_);
    gemm_aux_xb(router, g.n_expert, E, rows, rlog, g.n_expert, true);
    bk::router_select(rlog, bias, rows, ra, ids, rw, aux_);
}

void PromptPath::aux_route_preq_lo(const uint16_t* x_lo, int rows, const uint16_t* router, const float* bias,
                                   const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids,
                                   float* rw, float* lat) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd;
    gemm_aux_xb(lat_down, g.n_latent, E, rows, lat, g.n_latent, false);
    gemm_aux_xb(router, g.n_expert, E, rows, rlog, g.n_expert, false);
    if (!x_lo) {
        bk::router_select(rlog, bias, rows, ra, ids, rw, aux_);
        return;
    }
    const cublasHandle_t h = (cublasHandle_t) aux_blas_;
    cublasSetStream(h, aux_);
    cublasSetWorkspace(h, aux_blas_ws_, kBlasWorkspace);
    const float one = 1.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) g.n_expert, rows, (int) E, &one, router,
                                          CUDA_R_16BF, (int) E, x_lo, CUDA_R_16BF, (int) E, &one, rlog, CUDA_R_32F,
                                          (int) g.n_expert, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("mistral5 prompt aux_route_preq_lo: cuBLAS status " + std::to_string((int) e));
    bk::router_select(rlog, bias, rows, ra, ids, rw, aux_);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max({mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff),
                     (size_t) rows * (size_t) g.n_ff * 2});
}

namespace {
int prefill_w4a4_mode() {
    static const int mode = [] {
        if (const char* e = std::getenv("MISTRAL5_PREFILL_W4A4")) return std::atoi(e);
        int d = 0, maj = 0, min = 0;
        if (cudaGetDevice(&d) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
            maj == 12 && min == 1)
            return 3;
        return 0;
    }();
    return mode;
}
}  // namespace

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, uint16_t* out_bf16) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    const int w4a4 = prefill_w4a4_mode();
    const bool up_nv4 = w4a4 >= 3;
    const bool up_w4a4 = w4a4 == 2;
    const bool up_fast = up_nv4 || up_w4a4;
    const bool dn_w4a4 = w4a4 >= 1;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, st);
    if (up_fast) mx::plan_blocks(b.bounds, NE, b.blk, st);
    else mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = up_fast ? mx::max_blocks(max_pairs, NE) : mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.neuron_major = b.up_neuron_major;
    up.a_mxfp4 = up_w4a4;
    up.a_nvfp4_split = up_nv4;
    up.out_scale = up_nv4 ? (1.0f / 512.0f) : 1.0f;
    up.relu2_act = b.xq_h;
    up.relu2_mxfp4 = dn_w4a4;
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    if (dn_w4a4 != up_fast) mx::plan_blocks(b.bounds, NE, b.blk, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.relu2_mxfp4 = false;
    dn.a_nvfp4_split = false;
    dn.out_scale = 1.0f;
    dn.a_mxfp4 = dn_w4a4;
    dn.blocks = dn_w4a4 ? mx::max_blocks(max_pairs, NE) : mx::max_blocks_w4(max_pairs, NE);
    dn.blobs = dn_blobs;
    dn.neuron_major = b.neuron_major;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    dn.dst = out_bf16 ? nullptr : out;
    dn.dst_bf16 = out_bf16;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::latent(const float* lat, int rows, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    const int w4a4 = prefill_w4a4_mode();
    if (w4a4 >= 3) mx::quantize_tokens_nvfp4_split(lat, rows, LT, LT, xq_lat_, st);
    else if (w4a4 == 2) mx::quantize_tokens_mxfp4(lat, rows, LT, LT, xq_lat_, st);
    else mx::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
}

void PromptPath::experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_lat_, rows, ids, rows,
                    (int64_t) rows * g.n_used, out, st, nullptr);
    if (staging_ && !hold_) {   // only the last chunk releases the layer's staging
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

void PromptPath::experts_bf16(int l, const int32_t* ids, int rows, uint16_t* out_bf16, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_lat_, rows, ids, rows,
                    (int64_t) rows * g.n_used, nullptr, st, out_bf16);
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

}  // namespace basalt::models::mistral5
