// src/models/mistral5/dist_tp2_xid31_regression_test.cpp - regression suite for >131K multi-slot TP=2 VMM + NCCL CUDA
// graph capture/replay, PromptBegin peer VRAM negotiation, folded batch_prompt MTP state sync, and sticky-CUDA fail-stop;
// a KvBack and prompt buffers that only rank 1 refuses, a fatal rank 1 and the pair's teardown with captured collectives alive.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/cuda_fatal.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_format.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <signal.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace m5 = basalt::models::mistral5;

namespace {

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "mistral5_dist_tp2_xid31_regression: FAIL: %s\n", msg.c_str());
    std::exit(1);
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

struct PackBuilder {
    std::mt19937 rng{20261229};
    std::vector<uint8_t> gguf;
    std::ostringstream tensors_json;
    bool first_tensor = true;

    uint64_t reserve(uint64_t bytes) {
        const uint64_t off = align_up(gguf.size(), basalt::core::kTensorAlign);
        gguf.resize((size_t) (off + bytes), 0);
        return off;
    }

    void record(const std::string& name, int type_id, const std::vector<int64_t>& shape_gguf, uint64_t off, uint64_t bytes) {
        if (!first_tensor) tensors_json << ",";
        first_tensor = false;
        tensors_json << "\"" << name << "\":{\"type_id\":" << type_id << ",\"shape\":[";
        for (size_t i = 0; i < shape_gguf.size(); ++i) {
            if (i) tensors_json << ",";
            tensors_json << shape_gguf[i];
        }
        tensors_json << "],\"offset\":" << off << ",\"bytes\":" << bytes << "}";
    }

    void add_f32(const std::string& name, int64_t n, float lo, float hi) {
        const uint64_t bytes = (uint64_t) n * 4;
        const uint64_t off = reserve(bytes);
        std::uniform_real_distribution<float> dist(lo, hi);
        auto* dst = reinterpret_cast<float*>(gguf.data() + off);
        for (int64_t i = 0; i < n; ++i) dst[i] = dist(rng);
        record(name, 0, {n}, off, bytes);
    }

    void add_bf16(const std::string& name, int64_t rows, int64_t cols, float scale = 0.04f) {
        const uint64_t bytes = (uint64_t) rows * cols * 2;
        const uint64_t off = reserve(bytes);
        std::uniform_real_distribution<float> dist(-scale, scale);
        auto* dst = reinterpret_cast<uint16_t*>(gguf.data() + off);
        for (int64_t i = 0; i < rows * cols; ++i) dst[i] = f32_to_bf16(dist(rng));
        record(name, 30, {cols, rows}, off, bytes);
    }

    void add_mx8(const std::string& name, int64_t rows, int64_t K, int exp_lo = 112, int exp_hi = 115) {
        const uint64_t bytes = (uint64_t) rows * (uint64_t) (K / 128) * 132;
        const uint64_t off = reserve(bytes);
        std::uniform_int_distribution<int> exp_dist(exp_lo, exp_hi);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        uint8_t* dst = gguf.data() + off;
        for (uint64_t i = 0; i < bytes; i += 132) {
            for (int b = 0; b < 4; ++b) dst[i + b] = (uint8_t) exp_dist(rng);
            for (int b = 4; b < 132; ++b) {
                uint8_t v = (uint8_t) byte_dist(rng);
                if ((v & 0x7f) == 0x7f) v &= 0x7e;
                dst[i + b] = v;
            }
        }
        record(name, 46, {K, rows}, off, bytes);
    }
};

constexpr int kVocab = 4096;

std::string build_draft_vocab_file() {
    char tmpl[] = "/tmp/basalt-dv-xid31-XXXXXX";
    const int fd = ::mkstemp(tmpl);
    if (fd < 0) die("mkstemp draft_vocab failed");
    FILE* fp = ::fdopen(fd, "w");
    if (!fp) die("fdopen draft_vocab failed");
    for (int i = 0; i < 256; ++i) std::fprintf(fp, "%d\n", i * 7);
    std::fclose(fp);
    return std::string(tmpl);
}

std::string build_nano_geometry_pack() {
    constexpr int E = 3072, FF = 12288, V = kVocab;
    constexpr int N_HEAD = 16, HEAD_DIM = 256, IDX_HEADS = 4, IDX_DIM = 128, TOP_K = 2048;
    constexpr int GDP_HEADS = 24, GDP_N = 3, GDP_CONV = 4;
    constexpr int N_EXP = 64, N_USED = 10, N_FF_EXP = 4096, LT = 768;
    constexpr int SHEXP_FF = 4096;
    const int64_t q_cols = (int64_t) GDP_HEADS * m5::kGdpK;
    const int64_t k_cols = (int64_t) GDP_HEADS * GDP_N * m5::kGdpK;
    const int64_t v_cols = (int64_t) GDP_HEADS * GDP_N * m5::kGdpV;
    const int64_t out_cols = (int64_t) GDP_HEADS * m5::kGdpV;
    const int64_t conv_cols = q_cols + k_cols + v_cols;
    const int64_t qd = (int64_t) N_HEAD * HEAD_DIM;
    const int64_t kw_rows = ((IDX_DIM + IDX_HEADS + 15) / 16) * 16;

    PackBuilder pb;
    pb.add_bf16("token_embd", V, E, 0.08f);
    pb.add_mx8("output", V, E, 118, 121);
    pb.add_f32("output_norm", E, 0.85f, 1.15f);
    pb.add_f32("readout", m5::kStreams, -0.2f, 0.2f);

    auto add_ports = [&](const std::string& pfx) {
        pb.add_f32(pfx + "_read", m5::kStreams, -0.2f, 0.2f);
        pb.add_f32(pfx + "_write", m5::kStreams, -0.2f, 0.2f);
        pb.add_f32(pfx + "_retain", m5::kStreams, -0.2f, 0.2f);
    };
    auto add_sdsa = [&](const std::string& b) {
        pb.add_mx8(b + "attn_qkv", qd + 2 * HEAD_DIM, E);
        pb.add_mx8(b + "attn_out", E, qd);
        pb.add_mx8(b + "idx_q", (int64_t) IDX_HEADS * IDX_DIM, E);
        pb.add_bf16(b + "idx_kw", kw_rows, E);
        pb.add_f32(b + "idx_q_norm", E, 0.9f, 1.1f);
        pb.add_f32(b + "idx_q_norm_b", E, -0.05f, 0.05f);
        pb.add_f32(b + "idx_k_norm", IDX_DIM, 0.9f, 1.1f);
        pb.add_f32(b + "idx_k_norm_b", IDX_DIM, -0.05f, 0.05f);
    };
    auto add_moe = [&](const std::string& b) {
        pb.add_f32(b + "moe_norm", E, 0.9f, 1.1f);
        pb.add_f32(b + "moe_router_bias", N_EXP, -0.05f, 0.05f);
        pb.add_f32(b + "moe_lat_norm", LT, 0.9f, 1.1f);
        pb.add_bf16(b + "moe_router", N_EXP, E, 0.08f);
        pb.add_bf16(b + "moe_lat_down", LT, E, 0.25f);
        pb.add_bf16(b + "moe_lat_up", E, LT, 0.25f);
        pb.add_mx8(b + "shexp_up", SHEXP_FF, E);
        pb.add_mx8(b + "shexp_down", E, SHEXP_FF);
    };

    {
        const std::string b = "blk.0.";
        pb.add_f32(b + "attn_norm", E, 0.9f, 1.1f);
        add_ports(b + "attn");
        pb.add_mx8(b + "gdp_in", conv_cols + out_cols, E);
        pb.add_mx8(b + "gdp_out", E, out_cols);
        pb.add_bf16(b + "gdp_ab", GDP_HEADS * (1 + GDP_N), E);
        pb.add_f32(b + "gdp_conv", conv_cols * GDP_CONV, -0.15f, 0.15f);
        pb.add_f32(b + "gdp_a_log", GDP_HEADS, -2.0f, -0.5f);
        pb.add_f32(b + "gdp_dt_bias", GDP_HEADS, -0.1f, 0.1f);
        pb.add_f32(b + "gdp_norm", out_cols, 0.9f, 1.1f);
        pb.add_f32(b + "ffn_norm", E, 0.9f, 1.1f);
        add_ports(b + "ffn");
        pb.add_f32(b + "moe_read", m5::kStreams, -0.2f, 0.2f);
        add_moe(b);
    }
    {
        const std::string b = "blk.2.";
        pb.add_f32(b + "attn_norm", E, 0.9f, 1.1f);
        add_ports(b + "attn");
        add_sdsa(b);
        pb.add_f32(b + "ffn_norm", E, 0.9f, 1.1f);
        add_ports(b + "ffn");
        pb.add_f32(b + "moe_read", m5::kStreams, -0.2f, 0.2f);
        add_moe(b);
    }
    {
        const std::string b = "blk.4.";
        pb.add_f32(b + "ffn_norm", E, 0.9f, 1.1f);
        add_ports(b + "ffn");
        pb.add_mx8(b + "ffn_up", FF, E);
        pb.add_mx8(b + "ffn_down", E, FF);
    }
    {
        const std::string b = "mtp.";
        pb.add_f32(b + "enorm", E, 0.9f, 1.1f);
        pb.add_f32(b + "hnorm", E, 0.9f, 1.1f);
        pb.add_f32(b + "norm", E, 0.9f, 1.1f);
        pb.add_f32(b + "attn_norm", E, 0.9f, 1.1f);
        pb.add_f32(b + "ffn_norm", E, 0.9f, 1.1f);
        pb.add_mx8(b + "eh_proj", E, 2 * E);
        add_sdsa(b);
        add_moe(b);
    }

    const uint64_t up_b = (uint64_t) N_FF_EXP * (LT / 32) * 17;
    const uint64_t dn_b = (uint64_t) LT * (N_FF_EXP / 32) * 17;
    const uint64_t blob_b = up_b + dn_b;
    constexpr int n_moe_layers = 3;
    std::vector<uint8_t> experts((size_t) (n_moe_layers * N_EXP * blob_b));
    {
        std::uniform_int_distribution<int> exp_dist(119, 122);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        for (size_t off = 0; off < experts.size(); off += 17) {
            experts[off] = (uint8_t) exp_dist(pb.rng);
            for (size_t j = 1; j < 17 && off + j < experts.size(); ++j) experts[off + j] = (uint8_t) byte_dist(pb.rng);
        }
    }
    std::ostringstream layout;
    layout << "# experts v3\n";
    for (int l = 0; l < n_moe_layers; ++l)
        layout << l << " 39 39 " << ((uint64_t) l * N_EXP * blob_b) << " " << blob_b << "\n";
    const std::string layout_str = layout.str();

    std::ostringstream meta;
    meta << "{\"arch\":\"mistral5\",\"gguf_kv\":{"
         << "\"mistral5.layer_pattern\":\"ME*E-\","
         << "\"mistral5.embedding_length\":" << E << ","
         << "\"mistral5.feed_forward_length\":" << FF << ","
         << "\"mistral5.vocab_size\":" << V << ","
         << "\"mistral5.context_length\":262144,"
         << "\"mistral5.attention.layer_norm_rms_epsilon\":1e-5,"
         << "\"mistral5.attention.head_count\":" << N_HEAD << ","
         << "\"mistral5.attention.key_length\":" << HEAD_DIM << ","
         << "\"mistral5.attention.indexer.head_count\":" << IDX_HEADS << ","
         << "\"mistral5.attention.indexer.key_length\":" << IDX_DIM << ","
         << "\"mistral5.attention.indexer.top_k\":" << TOP_K << ","
         << "\"mistral5.attention.indexer.layer_norm_epsilon\":1e-6,"
         << "\"mistral5.gdp.head_count\":" << GDP_HEADS << ","
         << "\"mistral5.gdp.householder_count\":" << GDP_N << ","
         << "\"mistral5.gdp.conv_kernel\":" << GDP_CONV << ","
         << "\"mistral5.gdp.key_length\":" << m5::kGdpK << ","
         << "\"mistral5.gdp.value_length\":" << m5::kGdpV << ","
         << "\"mistral5.residual.stream_count\":" << m5::kStreams << ","
         << "\"mistral5.residual.max_forget\":0.1,"
         << "\"mistral5.expert_count\":" << N_EXP << ","
         << "\"mistral5.expert_used_count\":" << N_USED << ","
         << "\"mistral5.expert_feed_forward_length\":" << N_FF_EXP << ","
         << "\"mistral5.expert_latent_length\":" << LT << ","
         << "\"mistral5.expert_weights_scale\":3.16,"
         << "\"mistral5.activation_clamp\":16.0,"
         << "\"mistral5.nextn_predict_layers\":1,"
         << "\"mistral5.nextn_depth\":3"
         << "},\"tensors\":{" << pb.tensors_json.str() << "}}";
    const std::string meta_str = meta.str();

    struct SecData {
        const char* name;
        const uint8_t* ptr;
        uint64_t len;
    };
    const SecData secs[4] = {
        {"meta", reinterpret_cast<const uint8_t*>(meta_str.data()), meta_str.size()},
        {"gguf", pb.gguf.data(), pb.gguf.size()},
        {"experts.layout", reinterpret_cast<const uint8_t*>(layout_str.data()), layout_str.size()},
        {"experts", experts.data(), experts.size()},
    };

    uint64_t cur = basalt::core::kSectionAlign;
    basalt::core::SectionEntry entries[4] = {};
    for (int i = 0; i < 4; ++i) {
        std::snprintf(entries[i].name, sizeof(entries[i].name), "%s", secs[i].name);
        entries[i].offset = cur;
        entries[i].bytes = secs[i].len;
        cur = align_up(cur + secs[i].len, basalt::core::kSectionAlign);
    }
    basalt::core::FileHeader fh{};
    std::memcpy(fh.magic, basalt::core::kModelMagic, 8);
    fh.version = basalt::core::kModelVersion;
    fh.n_sections = 4;
    fh.file_bytes = cur;

    char tmpl[] = "/tmp/basalt-xid31-reg-XXXXXX";
    const int fd = ::mkstemp(tmpl);
    if (fd < 0) die("mkstemp failed");
    ::close(fd);
    const std::string path = std::string(tmpl) + ".basalt";
    ::unlink(tmpl);

    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) die("cannot open " + path);
    std::vector<uint8_t> head((size_t) basalt::core::kHeaderBytes, 0);
    std::memcpy(head.data(), &fh, sizeof(fh));
    std::memcpy(head.data() + sizeof(fh), entries, sizeof(entries));
    if (std::fwrite(head.data(), 1, head.size(), fp) != head.size()) die("header write failed");
    for (int i = 0; i < 4; ++i) {
        if (std::fseek(fp, (long) entries[i].offset, SEEK_SET) != 0) die("fseek failed");
        if (secs[i].len > 0 && std::fwrite(secs[i].ptr, 1, (size_t) secs[i].len, fp) != secs[i].len) die("section write failed");
    }
    if (std::fseek(fp, (long) (cur - 1), SEEK_SET) != 0 || std::fputc(0, fp) == EOF) die("tail pad failed");
    std::fclose(fp);
    return path;
}

uint16_t pick_free_port() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) die("socket failed");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) die("bind failed");
    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) die("getsockname failed");
    const uint16_t port = ntohs(addr.sin_port);
    ::close(fd);
    return port;
}

struct LoadedHarness {
    m5::Mistral5Model model;
    std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions;
};

std::unique_ptr<LoadedHarness> load_harness(const std::string& path, const std::string& dv_path) {
    m5::draft_vocab_file() = dv_path;
    auto h = std::make_unique<LoadedHarness>();
    basalt::model::LoadRequest req{};
    req.paths = {path};
    req.max_context = 262144;
    req.sessions = 16;
    req.spec = 8;
    req.kv = "fp8";
    req.vram_reserve_given = true;
    req.vram_reserve_mib = 512;
    req.pool_workers = 4;

    std::string err;
    basalt::core::Loader loader(4);
    if (!loader.prepare({0}, err)) die("loader.prepare: " + err);
    basalt::core::LoadPlan plan;
    if (auto r = h->model.plan(req, plan, h->sessions); !r.ok()) die("model.plan: " + r.message);
    if (!loader.run(plan, err)) die("loader.run: " + err);
    if (auto r = h->model.attach(req, h->sessions); !r.ok()) die("model.attach: " + r.message);
    return h;
}

void extend_and_restore_cells(basalt::model::ModelSession* s, int64_t saved_pos, int64_t target_pos,
                              const basalt::core::RunningState& st, const char* label) {
    std::vector<basalt::core::ConversationKv> kv;
    if (auto r = s->save_cells(kv, saved_pos); !r.ok())
        die(std::string(label) + " save_cells: " + r.message);
    for (auto& k : kv) {
        const size_t want_b = (size_t) target_pos * (size_t) k.head_dim;
        k.cells = target_pos;
        k.idx_dim = 0;   // force raw cell restore at expanded target_pos
        k.k.resize(want_b);
    }
    if (auto r = s->restore_cells(kv, target_pos); !r.ok())
        die(std::string(label) + " restore_cells: " + r.message);
    if (auto r = s->running_restored(target_pos, st.head.empty() ? nullptr : st.head.data()); !r.ok())
        die(std::string(label) + " running_restored: " + r.message);
}

void fast_jump_slot(basalt::model::ModelSession* s, const std::vector<int32_t>& toks, int64_t target_pos, const char* label) {
    const int64_t base = std::max<int64_t>(1, target_pos - 2);
    int32_t pick0 = 0;
    basalt::model::DecodeRequest dr0{};
    dr0.tokens = &toks[0];
    dr0.n_tokens = 1;
    dr0.pos = 0;
    dr0.next_token = &pick0;
    if (auto r = s->decode_window(dr0); !r.ok()) die(std::string(label) + " pos0 decode: " + r.message);
    basalt::core::RunningState st{};
    if (auto r = s->running_state(1, /*save=*/true, st); !r.ok())
        die(std::string(label) + " save running_state(1): " + r.message);
    extend_and_restore_cells(s, 1, base, st, label);
    for (int64_t p = base; p < target_pos; ++p) {
        int32_t pick = 0;
        basalt::model::DecodeRequest dr{};
        dr.tokens = &toks[(size_t) (p % toks.size())];
        dr.n_tokens = 1;
        dr.pos = p;
        dr.next_token = &pick;
        if (auto r = s->decode_window(dr); !r.ok()) die(std::string(label) + " seed decode: " + r.message);
    }
}

void run_regression(LoadedHarness& h) {
    constexpr int V = kVocab;
    std::vector<int32_t> toks(170000);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = (int32_t) ((i * 31 + 13) % V);

    for (int sid = 0; sid < 12; ++sid) {
        if (auto r = h.sessions[(size_t) sid]->kv_back(120000); !r.ok())
            die("vmm churn kv_back: " + r.message);
    }
    for (int sid = 0; sid < 12; ++sid) h.sessions[(size_t) sid]->kv_trim(0);

    const int active_ids[7] = {3, 4, 5, 7, 8, 9, 11};
    int64_t pos[16] = {};
    const int64_t init_lens[7] = {18500, 94400, 6500, 71400, 12300, 14800, 42100};
    for (int idx = 0; idx < 7; ++idx) {
        const int sid = active_ids[idx];
        fast_jump_slot(h.sessions[(size_t) sid].get(), toks, init_lens[idx], ("s" + std::to_string(sid)).c_str());
        pos[sid] = init_lens[idx];
        h.model.draft_ctx(toks.data() + idx * 64, 64, toks[idx], h.model.stream());
    }

    auto* s4 = h.sessions[4].get();
    auto* s13 = h.sessions[13].get();
    if (auto r = s13->kv_back(180000); !r.ok()) die("s13 kv_back 180k: " + r.message);
    s13->kv_trim(135000);
    fast_jump_slot(s13, toks, 135000, "s13_135k");
    {
        basalt::model::PrefillRequest pr{};
        pr.tokens = toks.data() + 135000;
        pr.n_tokens = 4096;
        pr.pos = 135000;
        if (auto r = s13->prefill_chunk(pr); !r.ok()) die("s13 prefill 135k: " + r.message);
        basalt::core::RunningState st{};
        if (auto r = s13->running_state(139096, true, st); !r.ok()) die("s13 save 139k: " + r.message);
        extend_and_restore_cells(s13, 139096, 151556, st, "s13_151k");
    }
    pos[13] = 151556;
    {
        basalt::model::ModelSession* peers[2] = {s4, s13};
        for (int step = 0; step < 4; ++step) {
            int32_t w0[4], w1[4], p0[4], p1[4];
            for (int j = 0; j < 4; ++j) {
                w0[j] = toks[(size_t) (pos[4] + j)];
                w1[j] = toks[(size_t) (pos[13] + j)];
            }
            basalt::model::DecodeRequest reqs[2]{};
            reqs[0].tokens = w0;
            reqs[0].n_tokens = 4;
            reqs[0].pos = pos[4];
            reqs[0].row_tokens = p0;
            reqs[1].tokens = w1;
            reqs[1].n_tokens = 4;
            reqs[1].pos = pos[13];
            reqs[1].row_tokens = p1;
            if (auto r = peers[0]->decode_batch(peers, reqs, 2); !r.ok())
                die("s4+s13 capture >151K: " + r.message);
            pos[4] += 4;
            pos[13] += 4;
        }
        {
            basalt::model::PrefillRequest pr{};
            pr.tokens = toks.data() + pos[13];
            pr.n_tokens = 2052;
            pr.pos = pos[13];
            if (auto r = s13->prefill_chunk(pr); !r.ok()) die("s13 prefill +2052 -> 153624: " + r.message);
            pos[13] += 2052;
        }
        {
            int32_t w0[1] = {toks[(size_t) pos[4]]}, p0[1] = {};
            int32_t w1[4], p1[4] = {};
            for (int j = 0; j < 4; ++j) w1[j] = toks[(size_t) (pos[13] + j)];
            basalt::model::DecodeRequest reqs[2]{};
            reqs[0].tokens = w0;
            reqs[0].n_tokens = 1;
            reqs[0].pos = pos[4];
            reqs[0].row_tokens = p0;
            reqs[1].tokens = w1;
            reqs[1].n_tokens = 4;
            reqs[1].pos = pos[13];
            reqs[1].row_tokens = p1;
            if (auto r = peers[0]->decode_batch(peers, reqs, 2); !r.ok())
                die("s4+s13 5-row @ 153.6K: " + r.message);
            pos[4] += 1;
            pos[13] += 4;
        }
        for (int step = 0; step < 3; ++step) {
            int32_t anchors[2] = {toks[(size_t) pos[4]], toks[(size_t) pos[13]]};
            int64_t dpos[2] = {pos[4], pos[13]};
            int dn[2] = {3, 3};
            if (auto r = peers[0]->draft_batch(peers, anchors, dpos, dn, 2); !r.ok())
                die("s4+s13 draft_batch @ >153.6K: " + r.message);
            int32_t d0[3] = {}, d1[3] = {};
            float c0[3] = {}, c1[3] = {};
            int g0 = 0, g1 = 0;
            if (auto r = peers[0]->draft_end(d0, c0, 3, g0, {}); !r.ok()) die("s4 draft_end: " + r.message);
            if (auto r = peers[1]->draft_end(d1, c1, 3, g1, {}); !r.ok()) die("s13 draft_end: " + r.message);

            int32_t w0[4], w1[4], p0[4], p1[4];
            for (int j = 0; j < 4; ++j) {
                w0[j] = toks[(size_t) (pos[4] + j)];
                w1[j] = toks[(size_t) (pos[13] + j)];
            }
            basalt::model::DecodeRequest reqs[2]{};
            reqs[0].tokens = w0;
            reqs[0].n_tokens = 4;
            reqs[0].pos = pos[4];
            reqs[0].row_tokens = p0;
            reqs[1].tokens = w1;
            reqs[1].n_tokens = 4;
            reqs[1].pos = pos[13];
            reqs[1].row_tokens = p1;
            if (auto r = peers[0]->decode_batch(peers, reqs, 2); !r.ok())
                die("s4+s13 replay @ >153.6K: " + r.message);
            pos[4] += 4;
            pos[13] += 4;
        }
    }

    auto* s12 = h.sessions[12].get();
    const int eight_ids[8] = {3, 4, 5, 7, 8, 9, 11, 12};
    basalt::model::ModelSession* peers8[8];
    for (int i = 0; i < 8; ++i) peers8[i] = h.sessions[(size_t) eight_ids[i]].get();

    fast_jump_slot(s12, toks, 131100, "s12_131k");
    pos[12] = 131100;
    {
        basalt::model::PrefillRequest pr{};
        pr.tokens = toks.data() + pos[12];
        pr.n_tokens = 8200;
        pr.pos = pos[12];
        if (auto r = s12->prefill_chunk(pr); !r.ok()) die("s12 prefill 8200 @ >131K: " + r.message);
        pos[12] += 8200;
    }

    auto run_8slot_decode = [&](int rows_per_slot, int rounds, const char* tag) {
        for (int round = 0; round < rounds; ++round) {
            int32_t anchors[8];
            int64_t dpos[8];
            int dn[8];
            for (int i = 0; i < 8; ++i) {
                anchors[i] = toks[(size_t) pos[eight_ids[i]]];
                dpos[i] = pos[eight_ids[i]];
                dn[i] = 2;
            }
            if (auto r = peers8[0]->draft_batch(peers8, anchors, dpos, dn, 8); !r.ok())
                die(std::string(tag) + " draft_batch: " + r.message);
            int32_t drafted[8][2] = {};
            float dconf[2] = {};
            for (int i = 0; i < 8; ++i) {
                int got = 0;
                if (auto r = peers8[i]->draft_end(drafted[i], dconf, 2, got, {}); !r.ok())
                    die(std::string(tag) + " draft_end: " + r.message);
                if (got <= 0) die(std::string(tag) + " expected non-empty MTP draft on slot " + std::to_string(eight_ids[i]));
            }
            int32_t win[8][4], picks[8][4];
            basalt::model::DecodeRequest reqs[8]{};
            for (int i = 0; i < 8; ++i) {
                win[i][0] = anchors[i];
                for (int j = 1; j < rows_per_slot; ++j)
                    win[i][j] = (j == 1) ? drafted[i][0] : toks[(size_t) (pos[eight_ids[i]] + j)];
                reqs[i].tokens = win[i];
                reqs[i].n_tokens = rows_per_slot;
                reqs[i].pos = pos[eight_ids[i]];
                reqs[i].row_tokens = picks[i];
            }
            if (auto r = peers8[0]->decode_batch(peers8, reqs, 8); !r.ok())
                die(std::string(tag) + " decode_batch: " + r.message);
            for (int i = 0; i < 8; ++i) pos[eight_ids[i]] += rows_per_slot;
        }
    };

    run_8slot_decode(1, 3, "8slot_1row_capture");
    std::vector<basalt::core::ConversationKv> kv12;
    if (auto r = s12->save_park_cells(kv12, pos[12], nullptr); !r.ok()) die("s12 save_park_cells: " + r.message);
    const int cont_n = (int) (142963 - pos[12]);
    {
        basalt::model::PrefillRequest pr{};
        pr.tokens = toks.data() + pos[12];
        pr.n_tokens = cont_n;
        pr.pos = pos[12];
        if (auto r = s12->prefill_chunk(pr); !r.ok()) die("s12 prefill cont: " + r.message);
        pos[12] += cont_n;
    }
    if (auto r = s12->save_cells(kv12, pos[12]); !r.ok()) die("s12 save_cells cont: " + r.message);
    run_8slot_decode(1, 2, "8slot_1row_replay");

    // Exercise CopyCells across TP=2 slots (s12 -> s14) + folded batch_prompt MTP sync!
    {
        auto* s14 = h.sessions[14].get();
        if (auto r = s14->copy_cells_from(*s12, 16384); !r.ok())
            die("s14 copy_cells_from s12: " + r.message);
    }

    {
        basalt::model::DecodeRequest reqs[8]{};
        int32_t picks[8] = {};
        for (int i = 0; i < 7; ++i) {
            const int sid = eight_ids[i];
            reqs[i].tokens = toks.data() + pos[sid];
            reqs[i].n_tokens = 1;
            reqs[i].pos = pos[sid];
            reqs[i].next_token = &picks[i];
        }
        reqs[7].tokens = toks.data() + pos[12];
        reqs[7].n_tokens = 1691;
        reqs[7].pos = pos[12];
        reqs[7].next_token = &picks[7];
        if (auto r = peers8[0]->decode_batch(peers8, reqs, 8); !r.ok())
            die("folded batch_prompt: " + r.message);
        for (int i = 0; i < 7; ++i) pos[eight_ids[i]] += 1;
        pos[12] += 1691;
        run_8slot_decode(2, 2, "post_folded_batch_prompt");
    }
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/// Rank 1's process and the socket its control thread answers on.
struct Worker {
    pid_t pid = -1;
    int ctl = -1;

    /// 'R': rank 1's free floor rises past the card, so every growth there is refused as in a full card. 'F': the same as if
    /// rank 1 had started so, which prompt buffers need (a floor raised later is a loan to another program). 'H': as 'F', with
    /// room for prompt buffers of half the widest chunk, not of the widest. 'N': back to the floor it started with.
    /// Answered once it holds.
    void ask(char what) const {
        char got = 0;
        if (::write(ctl, &what, 1) != 1 || ::read(ctl, &got, 1) != 1 || got != what) die("rank 1's control thread is gone");
    }

    /// The exit code, or -1 after `limit_s` (the process is killed then) or on a signal.
    int wait(double limit_s) const {
        const auto t0 = std::chrono::steady_clock::now();
        int status = 0;
        for (;;) {
            const pid_t r = ::waitpid(pid, &status, WNOHANG);
            if (r == pid) return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
            if (r < 0) return -1;
            if (seconds_since(t0) > limit_s) {
                ::kill(pid, SIGKILL);
                (void) ::waitpid(pid, &status, 0);
                return -1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
};

Worker spawn_worker(char* self, const std::string& master, const std::string& pack_path, const std::string& dv_path) {
    int sv[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) die("socketpair failed");
    Worker w;
    w.pid = ::fork();
    if (w.pid < 0) die("fork worker failed");
    if (w.pid == 0) {
        ::close(sv[0]);
        const std::string fd = std::to_string(sv[1]);
        char* const child_argv[] = {
            self,
            const_cast<char*>("--worker"),
            const_cast<char*>(master.c_str()),
            const_cast<char*>(pack_path.c_str()),
            const_cast<char*>(dv_path.c_str()),
            const_cast<char*>(fd.c_str()),
            nullptr,
        };
        ::execv(self, child_argv);
        std::_Exit(127);
    }
    ::close(sv[1]);
    w.ctl = sv[0];
    return w;
}

/// The floor that leaves rank 1 room for prompt buffers of half the widest chunk and not for the widest. Both ranks of
/// this test share one card and rank 0 opens its own buffers of the same width first, so the limit sits midway between
/// two pairs of buffers of each width. The free memory is what the engine itself counts, not the driver's figure.
uint64_t half_width_floor(const m5::Geometry& g, int64_t context) {
    const int wide = m5::PromptPath::max_chunk();
    const uint64_t room = m5::PromptPath::buffer_bytes(g, context, wide) + m5::PromptPath::buffer_bytes(g, context, wide / 2) +
                          m5::PromptPath::kMargin;
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) die("half_width_floor: cannot query the free memory");
    if (free_b <= room) die("half_width_floor: the card is too full for this test");
    std::printf("  rank 1: %zu MiB free, %llu MiB of it left for prompt buffers\n", free_b >> 20, (unsigned long long) (room >> 20));
    std::fflush(stdout);
    return free_b - room;
}

/// Two running slots' windows side by side, as the server's batch rounds run them.
void decode_pair(LoadedHarness& h, const std::vector<int32_t>& toks, const int (&ids)[2], int64_t (&pos)[2], int steps,
                 const char* tag) {
    basalt::model::ModelSession* peers[2] = {h.sessions[(size_t) ids[0]].get(), h.sessions[(size_t) ids[1]].get()};
    for (int step = 0; step < steps; ++step) {
        int32_t win[2][4], picks[2][4];
        basalt::model::DecodeRequest reqs[2]{};
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 4; ++j) win[i][j] = toks[(size_t) (pos[i] + j)];
            reqs[i].tokens = win[i];
            reqs[i].n_tokens = 4;
            reqs[i].pos = pos[i];
            reqs[i].row_tokens = picks[i];
        }
        if (auto r = peers[0]->decode_batch(peers, reqs, 2); !r.ok()) die(std::string(tag) + ": " + r.message);
        for (int64_t& p : pos) p += 4;
    }
}

/// Regression: rank 1 refuses a slot's growth while two others decode. Only that request is refused, both ranks
/// keep the backing they had, the reserve is never used, and the same request runs once rank 1 has the room.
void run_kv_refusal(LoadedHarness& h, const Worker& w) {
    constexpr int V = kVocab;
    std::vector<int32_t> toks(100000);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = (int32_t) ((i * 37 + 11) % V);
    const int run[2] = {0, 1};
    int64_t pos[2] = {3000, 5000};
    for (int i = 0; i < 2; ++i) {
        auto* s = h.sessions[(size_t) run[i]].get();
        fast_jump_slot(s, toks, pos[i], "kv_refusal runner");
        if (auto r = s->kv_back(pos[i] + 2048); !r.ok()) die("kv_refusal runner kv_back: " + r.message);
    }
    auto* grown = h.sessions[2].get();   // holds a conversation already
    auto* fresh = h.sessions[6].get();   // backs nothing yet
    int64_t grown_pos = 2048;
    fast_jump_slot(grown, toks, grown_pos, "kv_refusal s2");
    if (auto r = grown->kv_back(grown_pos + 1024); !r.ok()) die("kv_refusal s2 kv_back: " + r.message);
    decode_pair(h, toks, run, pos, 3, "decode before the refusal");

    const auto pool_free = [&] { return h.model.kv_pool().pool.free(); };
    const uint64_t free_before = pool_free();
    w.ask('R');
    const auto refused = [&](basalt::model::ModelSession* s, const char* who) {
        const auto t0 = std::chrono::steady_clock::now();
        const basalt::model::Result r = s->kv_back(90000);
        const double took = seconds_since(t0);
        std::printf("  kv refusal (%s): %.1f ms: %s\n", who, took * 1e3, r.message.c_str());
        if (r.status != basalt::model::Status::Refused) die(std::string(who) + ": rank 1's refusal is not a refusal: " + r.message);
        if (r.message.find("TP rank 1 refused") == std::string::npos || r.message.find("stays free") == std::string::npos)
            die(std::string(who) + ": the refusal lost rank 1's reason: " + r.message);
        if (pool_free() != free_before) die(std::string(who) + ": rank 0 kept cells rank 1 does not back");
        if (took > 5.0) die(std::string(who) + ": the refusal took too long");
    };
    for (int round = 0; round < 3; ++round) {
        refused(grown, "a slot with a conversation");
        refused(fresh, "an empty slot");
        decode_pair(h, toks, run, pos, 4, "decode beside a refused slot");
    }
    // the refused slot itself still holds its conversation
    {
        int32_t pick = 0;
        basalt::model::DecodeRequest dr{};
        dr.tokens = &toks[(size_t) grown_pos];
        dr.n_tokens = 1;
        dr.pos = grown_pos++;
        dr.next_token = &pick;
        if (auto r = grown->decode_window(dr); !r.ok()) die("the refused slot lost its conversation: " + r.message);
    }
    w.ask('N');
    for (basalt::model::ModelSession* s : {grown, fresh})
        if (auto r = s->kv_back(90000); !r.ok()) die("kv_back once rank 1 has room: " + r.message);
    if (pool_free() >= free_before) die("the growth after the refusal took nothing from the pool");
    {
        basalt::model::PrefillRequest pr{};
        pr.tokens = toks.data() + grown_pos;
        pr.n_tokens = 4096;
        pr.pos = grown_pos;
        if (auto r = grown->prefill_chunk(pr); !r.ok()) die("prefill after the refusal: " + r.message);
        grown_pos += 4096;
        const int both[2] = {0, 2};
        int64_t at[2] = {pos[0], grown_pos};
        decode_pair(h, toks, both, at, 4, "decode after the refusal");
    }
}

/// Regression: rank 1 refuses the prompt buffers of a read of several chunks beside other slots. Rank 0 asked for the
/// same width again without end, so the read never moved and the pair was stopped 60 s later. It must ask for less each
/// time: narrower buffers where rank 1 has room for those, decode windows where it has room for none.
void run_prompt_refusal(LoadedHarness& h, const Worker& w) {
    const int wide = m5::PromptPath::max_chunk();
    const int longest = 2 * wide + 1000;
    std::vector<int32_t> toks((size_t) longest + 64);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = (int32_t) ((i * 29 + 5) % kVocab);
    const int run[2] = {0, 1};
    int64_t pos[2] = {3000, 5000};
    for (int i = 0; i < 2; ++i) fast_jump_slot(h.sessions[(size_t) run[i]].get(), toks, pos[i], "prompt_refusal runner");
    // Both ranks give their kept buffers back, as growing the KV does: the next window tells rank 1.
    const auto give_back = [&](const char* who) {
        h.model.prompt().release_cached();
        fast_jump_slot(h.sessions[(size_t) run[0]].get(), toks, pos[0] = 3000, who);
    };
    const auto read = [&](const char* who, char ask, int rows, int want_rows) {
        auto* s = h.sessions[4].get();
        s->kv_trim(0);
        give_back(who);
        // the cells first: the floor below is about the prompt's buffers, not the conversation's growth
        if (auto r = s->kv_back(rows + 64); !r.ok()) die(std::string(who) + ": kv_back: " + r.message);
        if (ask != 'N') w.ask(ask);
        const auto t0 = std::chrono::steady_clock::now();
        ::alarm(90);   // a read that asks for the same buffers again never returns
        basalt::model::PrefillRequest pr{};
        pr.tokens = toks.data();
        pr.n_tokens = rows;
        pr.pos = 0;
        if (auto r = s->prefill_chunk(pr); !r.ok()) die(std::string(who) + ": " + r.message);
        ::alarm(0);
        const int got = h.model.prompt().chunk_rows();
        std::printf("  prompt refusal (%s): %d rows in %.2f s, buffers of %d rows\n", who, rows, seconds_since(t0), got);
        std::fflush(stdout);
        if (want_rows > 0 && got != want_rows)
            die(std::string(who) + ": buffers of " + std::to_string(got) + " rows, " + std::to_string(want_rows) + " expected");
        if (ask != 'N') w.ask('N');
        int32_t pick = -1;
        basalt::model::DecodeRequest dr{};
        dr.tokens = &toks[(size_t) rows];
        dr.n_tokens = 1;
        dr.pos = rows;
        dr.next_token = &pick;
        if (auto r = s->decode_window(dr); !r.ok()) die(std::string(who) + ": decode after the read: " + r.message);
        if (pick < 0 || pick >= kVocab) die(std::string(who) + ": no token after the read");
        decode_pair(h, toks, run, pos, 2, "decode beside the refused read");
    };
    read("room for all", 'N', longest, wide);
    read("room for half", 'H', longest, wide / 2);
    read("room again", 'N', longest, wide);
    read("room for none", 'F', 6000, 0);   // decode windows are slow: a short read of the same way in
    read("room after none", 'N', longest, wide);
    give_back("prompt_refusal end");
}

/// Regression: a captured draft_batch chain writes the MTP caches of the slots it was captured with. Another pair of
/// slots at the same key bounds must not replay it: the first pair's cells are gone by then.
void run_draft_slot_sets(LoadedHarness& h) {
    std::vector<int32_t> toks(20000);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = (int32_t) ((i * 41 + 7) % kVocab);
    const int sets[2][2] = {{0, 1}, {3, 5}};
    for (const auto& ids : sets) {
        int64_t pos[2] = {9000, 12000};
        basalt::model::ModelSession* peers[2] = {h.sessions[(size_t) ids[0]].get(), h.sessions[(size_t) ids[1]].get()};
        for (int i = 0; i < 2; ++i) fast_jump_slot(peers[i], toks, pos[i], "draft slot sets");
        decode_pair(h, toks, ids, pos, 1, "draft slot sets decode");
        for (int round = 0; round < 4; ++round) {
            const int32_t anchors[2] = {toks[(size_t) pos[0]], toks[(size_t) pos[1]]};
            const int n[2] = {3, 3};
            if (auto r = peers[0]->draft_batch(peers, anchors, pos, n, 2); !r.ok()) die("draft slot sets: " + r.message);
            for (basalt::model::ModelSession* p : peers) {
                int32_t got[3] = {};
                float conf[3] = {};
                int k = 0;
                if (auto r = p->draft_end(got, conf, 3, k, {}); !r.ok()) die("draft slot sets end: " + r.message);
                if (k != 3) die("draft slot sets: " + std::to_string(k) + " drafts of 3");
            }
            decode_pair(h, toks, ids, pos, 1, "draft slot sets decode");
        }
        for (basalt::model::ModelSession* p : peers) p->kv_trim(0);
    }
}

void configure_loopback_nccl(const char* hostid) {
    ::setenv("BASALT_TP_BACKEND", "nccl", 1);
    ::setenv("NCCL_HOSTID", hostid, 1);
    ::setenv("NCCL_P2P_DISABLE", "1", 1);
    ::setenv("NCCL_SHM_DISABLE", "1", 1);
    ::setenv("NCCL_IB_DISABLE", "1", 1);
    ::setenv("NCCL_SOCKET_IFNAME", "lo", 1);
}

void set_leader_env(const std::string& master) {
    ::setenv("BASALT_TP_SIZE", "2", 1);
    ::setenv("BASALT_TP_RANK", "0", 1);
    ::setenv("BASALT_TP_MASTER", master.c_str(), 1);
    configure_loopback_nccl("xid31_reg_rank0");
}

/// A KvBack rank 1 fails rather than refuses: it answers so with its reason and is gone at once, its captured collectives
/// alive, and rank 0's next call to it is an error, not a wait.
void run_fatal_peer(char* self, const std::string& pack_path, const std::string& dv_path) {
    const std::string master = "127.0.0.1:" + std::to_string(pick_free_port());
    const Worker w = spawn_worker(self, master, pack_path, dv_path);
    set_leader_env(master);
    auto h = load_harness(pack_path, dv_path);
    std::vector<int32_t> toks(8192);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = (int32_t) ((i * 37 + 11) % kVocab);
    const int run[2] = {0, 1};
    int64_t pos[2] = {600, 700};
    for (int i = 0; i < 2; ++i) fast_jump_slot(h->sessions[(size_t) run[i]].get(), toks, pos[i], "fatal peer");
    decode_pair(*h, toks, run, pos, 3, "fatal peer decode");

    const auto t0 = std::chrono::steady_clock::now();
    m5::TpHeader bad{};
    bad.op = (uint8_t) m5::TpOp::KvBack;
    bad.slot = 2;
    bad.pos = h->model.context() + 1;
    uint8_t ack = m5::kTpAckOk;
    uint16_t n = 0;
    std::string err;
    if (!h->model.tp_comm().send_raw(&bad, sizeof(bad), err) || !h->model.tp_comm().recv_raw(&ack, 1, err) ||
        !h->model.tp_comm().recv_raw(&n, sizeof(n), err) || n > m5::kTpReasonMax)
        die("fatal peer answer: " + err);
    std::string why((size_t) n, '\0');
    if (n == 0 || !h->model.tp_comm().recv_raw(why.data(), n, err)) die("fatal peer reason: " + err);
    if (ack != m5::kTpAckFailed || why.find("past the context") == std::string::npos) die("fatal peer said: " + why);
    const int code = w.wait(10.0);
    const double gone = seconds_since(t0);
    if (code != 1) die("a failed rank 1 did not end at once (exit " + std::to_string(code) + ")");
    const basalt::model::Result r = h->sessions[2]->kv_back(4096);
    const double told = seconds_since(t0);
    if (r.ok() || r.status == basalt::model::Status::Refused) die("rank 0 did not see that rank 1 is gone: " + r.message);
    std::printf("  fatal rank 1: gone after %.2f s, rank 0 told after %.2f s: %s\n", gone, told, r.message.c_str());
    std::fflush(stdout);
    std::_Exit(0);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--test-failstop") {
        (void) basalt::core::note_sticky_cuda_error(cudaErrorIllegalAddress, "tp2_xid31_regression failstop");
        m5::Mistral5Model m;
        return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--fatal-peer") run_fatal_peer(argv[0], argv[2], argv[3]);
    if (argc == 6 && std::string(argv[1]) == "--worker") {
        ::setenv("BASALT_TP_SIZE", "2", 1);
        ::setenv("BASALT_TP_RANK", "1", 1);
        ::setenv("BASALT_TP_MASTER", argv[2], 1);
        configure_loopback_nccl("xid31_reg_rank1");
        auto hw = load_harness(argv[3], argv[4]);
        // Rank 0 asks only between ops, while the loop below waits on its control socket.
        std::thread([tier = hw->model.tier(), geo = hw->model.geo(), context = hw->model.context(), ctl = std::atoi(argv[5])] {
            const uint64_t started = tier->free_floor();
            char what = 0;
            while (::read(ctl, &what, 1) == 1) {
                if (what == 'R') tier->set_free_floor((int64_t) 1 << 30);
                else tier->set_start_floor(what == 'F' ? 1ull << 50 : what == 'H' ? half_width_floor(geo, context) : started);
                if (::write(ctl, &what, 1) != 1) return;
            }
        }).detach();
        const int rc = hw->model.run_tensor_worker(hw->sessions);
        hw.reset();   // the pair's own teardown, its captured collectives alive until then
        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(rc);
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("mistral5_dist_tp2_xid31_regression: SKIP (no CUDA device)\n");
        return 77;
    }
    int maj = 0, min = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, 0);
    if (maj < 9) {
        std::printf("mistral5_dist_tp2_xid31_regression: SKIP (requires SM90+, got SM%d%d)\n", maj, min);
        return 77;
    }
    void* nccl_lib = dlopen("libnccl.so.2", RTLD_NOW | RTLD_LOCAL);
    if (!nccl_lib) {
        std::printf("mistral5_dist_tp2_xid31_regression: SKIP (libnccl.so.2 unavailable)\n");
        return 77;
    }
    dlclose(nccl_lib);

    {
        const pid_t fpid = ::fork();
        if (fpid < 0) die("fork failstop failed");
        if (fpid == 0) {
            char* const cargv[] = {argv[0], const_cast<char*>("--test-failstop"), nullptr};
            ::execv(argv[0], cargv);
            std::_Exit(127);
        }
        int fstatus = 0;
        if (::waitpid(fpid, &fstatus, 0) < 0 || !WIFEXITED(fstatus) || WEXITSTATUS(fstatus) != 1)
            die("sticky-CUDA fail-stop child did not hard_exit(1)");
    }

    const std::string pack_path = build_nano_geometry_pack();
    const std::string dv_path = build_draft_vocab_file();
    {
        const pid_t fpid = ::fork();
        if (fpid < 0) die("fork fatal-peer failed");
        if (fpid == 0) {
            char* const cargv[] = {argv[0], const_cast<char*>("--fatal-peer"), const_cast<char*>(pack_path.c_str()),
                                   const_cast<char*>(dv_path.c_str()), nullptr};
            ::execv(argv[0], cargv);
            std::_Exit(127);
        }
        int fstatus = 0;
        if (::waitpid(fpid, &fstatus, 0) < 0 || !WIFEXITED(fstatus) || WEXITSTATUS(fstatus) != 0)
            die("the fatal rank 1 pass failed");
    }

    const std::string master = "127.0.0.1:" + std::to_string(pick_free_port());
    const Worker w = spawn_worker(argv[0], master, pack_path, dv_path);
    set_leader_env(master);
    auto h0 = load_harness(pack_path, dv_path);
    run_kv_refusal(*h0, w);
    for (auto& s : h0->sessions) s->kv_trim(0);
    run_prompt_refusal(*h0, w);
    for (auto& s : h0->sessions) s->kv_trim(0);
    run_draft_slot_sets(*h0);
    run_regression(*h0);
    // The end of a pair whose windows captured collectives: ncclCommDestroy waits for every graph that uses its communicator,
    // so a teardown that closes the link first never returns (the 300 s commDestroySync wedge).
    const auto t0 = std::chrono::steady_clock::now();
    ::alarm(60);
    h0.reset();
    ::alarm(0);
    const double own = seconds_since(t0);
    if (w.wait(30.0) != 0) die("TP=2 rank 1 worker exited abnormally or hung in its teardown");
    std::printf("  teardown with captured collectives: rank 0 %.2f s, rank 1 %.2f s\n", own, seconds_since(t0));
    ::unlink(pack_path.c_str());
    ::unlink(dv_path.c_str());
    std::printf("mistral5_dist_tp2_xid31_regression: PASSED (fail-stop + rank 1 KV refusal + rank 1 prompt buffer refusal + fatal rank 1 + draft slot sets + teardown + >157K VMM/NCCL-graph/MTP-sync/CopyCells)\n");
    std::fflush(stdout);
    std::_Exit(0);
}
