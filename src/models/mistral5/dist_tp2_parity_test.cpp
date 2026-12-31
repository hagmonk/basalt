// src/models/mistral5/dist_tp2_parity_test.cpp - End-to-end single-host TP=1 vs 2-process distributed TP=2 parity test
// for Mistral 5. Synthesizes a compact self-contained .basalt pack with pattern "ME*E-" + MTP (--spec 4), n_latent=768,
// n_ff_exp=4096 (exercising GDP + Shortcut MoE, SDSA + Shortcut MoE, Dense MLP, MTP drafting, Q4_0/MXFP8 SM121 decode
// copies, and zeroskip_a37_moe<4096> vs zeroskip_a37_moe<2048>), then verifies:
//   1. Solo decode windows + picture-embedding decode windows
//   2. Long chunked PromptPath prefill (> 2 * kRows) + decode continuation
//   3. MTP speculative drafting (draft_begin/draft_end) + 4-row target verify + partial rejection settle
//   4. Continuous batching (decode_batch + draft_batch + graph LRU eviction across 2 slots)
//   5. Multi-turn checkpoints (running_state / running_restored / save_cells / restore_cells + WorkerCellLru + raw TCP fallback)
//   6. Batched short prompts (> batch_rows() -> PromptPath batch_prompt_ + TpOp::BatchPrompt) + follow-up decode
//   7. (SM121) Whole prompts of 700 to 70,000 tokens at the shipped widths and top_k: the 8-bit indexer, several chunks
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_format.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace m5 = basalt::models::mistral5;

namespace {

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "mistral5_dist_tp2_parity: FAIL: %s\n", msg.c_str());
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
    std::mt19937 rng{20261223};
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

    void add_mx8(const std::string& name, int64_t rows, int64_t K, int exp_lo = 117, int exp_hi = 120) {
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

// The widths that decide how the prompt path's scratch buffers share memory, and which kernels a prompt reaches. The
// defaults keep the pack small and let short prompts reach the sparse selection.
struct PackShape {
    int top_k = 128, context = 4096;
    int n_head = 4, gdp_heads = 8, n_ff = 4096, n_used = 4;
};
// Mistral 5 Nano's own. The 8-bit indexer past 32K keys runs at its top_k alone.
constexpr PackShape kShippedShape{2048, 81920, 16, 24, 12288, 10};

std::string build_synthetic_pack(const PackShape& shape = {}) {
    constexpr int E = 3072, V = 256;
    constexpr int HEAD_DIM = 256, IDX_HEADS = 4, IDX_DIM = 128;
    constexpr int GDP_N = 3, GDP_CONV = 4;
    constexpr int N_EXP = 16, N_FF_EXP = 4096, LT = 768;
    const int FF = shape.n_ff, N_HEAD = shape.n_head, GDP_HEADS = shape.gdp_heads, N_USED = shape.n_used;
    constexpr int SHEXP_FF = 512;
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
         << "\"mistral5.context_length\":" << shape.context << ","
         << "\"mistral5.attention.layer_norm_rms_epsilon\":1e-5,"
         << "\"mistral5.attention.head_count\":" << N_HEAD << ","
         << "\"mistral5.attention.key_length\":" << HEAD_DIM << ","
         << "\"mistral5.attention.indexer.head_count\":" << IDX_HEADS << ","
         << "\"mistral5.attention.indexer.key_length\":" << IDX_DIM << ","
         << "\"mistral5.attention.indexer.top_k\":" << shape.top_k << ","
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
         << "\"mistral5.expert_weights_scale\":1.0,"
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

    char tmpl[] = "/tmp/basalt-m5-dist-tp2-parity-XXXXXX";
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

std::unique_ptr<LoadedHarness> load_harness(const std::string& path) {
    const char* dv = std::getenv("DIST_TP2_PARITY_DRAFT_VOCAB");
    m5::draft_vocab_file() = (dv && dv[0]) ? dv : "none";
    auto h = std::make_unique<LoadedHarness>();
    basalt::model::LoadRequest req{};
    req.paths = {path};
    const char* ctx = std::getenv("DIST_TP2_PARITY_CONTEXT");   // the worker process inherits it
    req.max_context = ctx ? std::atoi(ctx) : 2048;
    const char* sess = std::getenv("DIST_TP2_PARITY_SESSIONS");
    req.sessions = sess ? std::max(2, std::atoi(sess)) : 2;
    req.spec = 4;
    req.kv = "fp8";
    req.vram_reserve_given = true;
    req.vram_reserve_mib = 256;
    req.pool_workers = 2;

    std::string err;
    basalt::core::Loader loader(4);
    if (!loader.prepare({0}, err)) die("loader.prepare: " + err);
    basalt::core::LoadPlan plan;
    if (auto r = h->model.plan(req, plan, h->sessions); !r.ok()) die("model.plan: " + r.message);
    if (!loader.run(plan, err)) die("loader.run: " + err);
    if (auto r = h->model.attach(req, h->sessions); !r.ok()) die("model.attach: " + r.message);
    return h;
}

struct SuiteOutputs {
    std::vector<float> decode_logits;
    std::vector<int32_t> exact_draft_ids;
    std::vector<float> embed_logits;
    std::vector<float> prefill_logits;
    std::vector<float> prefill_long_logits;
    std::vector<int32_t> draft_ids;
    std::vector<float> verify_logits;
    std::vector<float> settle_partial_logits;
    std::vector<int32_t> batch_draft0, batch_draft1;
    std::vector<float> batch_logits0, batch_logits1;
    std::vector<float> batch_lru_logits0, batch_lru_logits1;
    std::vector<float> batch_prompt_logits0, batch_prompt_logits1;
    std::vector<float> batch_prompt_follow0, batch_prompt_follow1;
    std::vector<float> ckpt_restored_logits;
    std::vector<float> ckpt_fallback_logits;
};

SuiteOutputs run_suite(LoadedHarness& h) {
    constexpr int V = 256, E = 3072;
    SuiteOutputs out;
    auto* s0 = h.sessions[0].get();
    auto* s1 = h.sessions[1].get();

    const int32_t prompt4[4] = {11, 23, 37, 53};
    int32_t next = 0;
    out.decode_logits.resize(V);
    {
        basalt::model::DecodeRequest r{};
        r.tokens = prompt4;
        r.n_tokens = 4;
        r.pos = 0;
        r.next_token = &next;
        if (auto res = s0->decode_window(r); !res.ok()) die("decode_window 0: " + res.message);
    }
    for (int step = 0; step < 3; ++step) {
        const int32_t tok = (int32_t) ((next + 7 + step) % V);
        basalt::model::DecodeRequest r{};
        r.tokens = &tok;
        r.n_tokens = 1;
        r.pos = 4 + step;
        r.next_token = &next;
        r.logits = step == 2 ? out.decode_logits.data() : nullptr;
        if (auto res = s0->decode_window(r); !res.ok()) die("decode_window step: " + res.message);
    }

    out.exact_draft_ids.resize(3);
    for (int round = 0; round < 3; ++round) {
        if (auto res = s0->draft_begin(next, 7, 3); !res.ok()) die("exact draft_begin: " + res.message);
        int32_t d_ids[3] = {};
        float d_conf[3] = {};
        int got = 0;
        if (auto res = s0->draft_end(d_ids, d_conf, 3, got, {}); !res.ok()) die("exact draft_end: " + res.message);
        if (got != 3) die("expected 3 exact MTP drafts, got " + std::to_string(got));
        if (round == 2) std::copy(d_ids, d_ids + 3, out.exact_draft_ids.begin());
    }

    std::vector<uint8_t> ckpt_run;
    std::vector<basalt::core::ConversationKv> ckpt_kv;
    {
        basalt::core::RunningState st;
        if (auto res = s0->running_state(7, true, st); !res.ok()) die("running_state save: " + res.message);
        cudaStreamSynchronize((cudaStream_t) st.stream);
        size_t total = st.head.size();
        for (const auto& reg : st.regions) total += reg.bytes;
        ckpt_run.resize(total);
        size_t at = 0;
        if (!st.head.empty()) {
            std::memcpy(ckpt_run.data(), st.head.data(), st.head.size());
            at += st.head.size();
        }
        for (const auto& reg : st.regions) {
            if (basalt::core::device_copy(ckpt_run.data() + at, reg.dev, reg.bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                die("ckpt save copy failed");
            at += reg.bytes;
        }
        if (auto res = s0->save_cells(ckpt_kv, 7); !res.ok()) die("save_cells: " + res.message);
    }

    {
        std::mt19937 erng(77);
        std::uniform_real_distribution<float> ed(-0.25f, 0.25f);
        std::vector<float> pic(6 * E);
        for (float& v : pic) v = ed(erng);
        if (auto res = s0->prefill_embeddings(pic.data(), 6, 7, {}, {}); !res.ok())
            die("prefill_embeddings: " + res.message);
        const int32_t tok = 99;
        out.embed_logits.resize(V);
        basalt::model::DecodeRequest r{};
        r.tokens = &tok;
        r.n_tokens = 1;
        r.pos = 13;
        r.next_token = &next;
        r.logits = out.embed_logits.data();
        if (auto res = s0->decode_window(r); !res.ok()) die("decode after embeds: " + res.message);
    }

    auto restore_and_decode = [&](const std::vector<basalt::core::ConversationKv>& kv_in, std::vector<float>& logits_out) {
        s0->kv_trim(0);
        if (auto res = s0->restore_cells(kv_in, 7); !res.ok()) die("restore_cells: " + res.message);
        basalt::core::RunningState st;
        if (auto res = s0->running_state(7, false, st); !res.ok()) die("running_state restore: " + res.message);
        std::vector<uint8_t> head(st.head.size());
        size_t at = 0;
        if (!head.empty()) {
            std::memcpy(head.data(), ckpt_run.data(), head.size());
            at += head.size();
        }
        for (const auto& reg : st.regions) {
            if (basalt::core::device_copy(reg.dev, ckpt_run.data() + at, reg.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                die("ckpt restore copy failed");
            at += reg.bytes;
        }
        if (auto res = s0->running_restored(7, head.empty() ? nullptr : head.data()); !res.ok())
            die("running_restored: " + res.message);

        const int32_t tok = 42;
        logits_out.resize(V);
        basalt::model::DecodeRequest r{};
        r.tokens = &tok;
        r.n_tokens = 1;
        r.pos = 7;
        r.next_token = &next;
        r.logits = logits_out.data();
        if (auto res = s0->decode_window(r); !res.ok()) die("decode after restore: " + res.message);
    };
    restore_and_decode(ckpt_kv, out.ckpt_restored_logits);
    {
        std::vector<basalt::core::ConversationKv> raw_kv = ckpt_kv;
        raw_kv[0].idx_dim = 0;
        restore_and_decode(raw_kv, out.ckpt_fallback_logits);
    }

    // Chunked PromptPath prefill (700 tokens >= 512 so cuBLASLt/WY/E4M3-SDSA/K=2 fast paths run in sm121 pass too!)
    s0->kv_trim(0);
    {
        std::vector<int32_t> long_p(700);
        for (size_t i = 0; i < long_p.size(); ++i) long_p[i] = (int32_t) ((i * 13 + 5) % V);
        basalt::model::PrefillRequest pr{};
        pr.tokens = long_p.data();
        pr.n_tokens = (int) long_p.size();
        pr.pos = 0;
        if (auto res = s0->prefill_chunk(pr); !res.ok()) die("prefill_chunk 700: " + res.message);

        const int32_t last_tok = 17;
        out.prefill_logits.resize(V);
        basalt::model::DecodeRequest dr{};
        dr.tokens = &last_tok;
        dr.n_tokens = 1;
        dr.pos = (int64_t) long_p.size();
        dr.next_token = &next;
        dr.logits = out.prefill_logits.data();
        if (auto res = s0->decode_window(dr); !res.ok()) die("decode after prefill_chunk: " + res.message);
    }

    // Past 1,024 rows the expert products change formats (NVFP4 latents, MXFP4 hidden rows), and the sparse attention
    // block behind the first MoE reads planes written before those products. Another session keeps s0's state for the drafts.
    {
        std::vector<int32_t> long_p(1500);
        for (size_t i = 0; i < long_p.size(); ++i) long_p[i] = (int32_t) ((i * 29 + (i >> 5) + 3) % V);
        basalt::model::PrefillRequest pr{};
        pr.tokens = long_p.data();
        pr.n_tokens = (int) long_p.size();
        pr.pos = 0;
        if (auto res = s1->prefill_chunk(pr); !res.ok()) die("prefill_chunk 1500: " + res.message);

        const int32_t last_tok = 17;
        int32_t pick = 0;
        out.prefill_long_logits.resize(V);
        basalt::model::DecodeRequest dr{};
        dr.tokens = &last_tok;
        dr.n_tokens = 1;
        dr.pos = (int64_t) long_p.size();
        dr.next_token = &pick;
        dr.logits = out.prefill_long_logits.data();
        if (auto res = s1->decode_window(dr); !res.ok()) die("decode after prefill_chunk 1500: " + res.message);
        s1->kv_trim(0);
    }

    out.draft_ids.resize(3);
    {
        int64_t cur_pos = 701;
        int32_t anchor = next;
        for (int round = 0; round < 3; ++round) {
            if (auto res = s0->draft_begin(anchor, cur_pos, 3); !res.ok()) die("draft_begin: " + res.message);
            int32_t d_ids[3] = {};
            float d_conf[3] = {};
            int got = 0;
            if (auto res = s0->draft_end(d_ids, d_conf, 3, got, {}); !res.ok()) die("draft_end: " + res.message);
            if (got != 3) die("expected 3 MTP drafts, got " + std::to_string(got));
            if (round == 2) std::copy(d_ids, d_ids + 3, out.draft_ids.begin());

            const int32_t win[4] = {anchor, 31, 62, 93};
            int32_t picks[4] = {};
            out.verify_logits.resize(V);
            basalt::model::DecodeRequest vr{};
            vr.tokens = win;
            vr.n_tokens = 4;
            vr.pos = cur_pos;
            vr.row_tokens = picks;
            vr.logits = round == 2 ? out.verify_logits.data() : nullptr;
            if (auto res = s0->decode_window(vr); !res.ok()) die("verify decode_window: " + res.message);

            if (round < 2) {
                cur_pos += 4;
                anchor = picks[3];
            } else {
                cur_pos += 2;
                const int32_t follow = 105;
                out.settle_partial_logits.resize(V);
                basalt::model::DecodeRequest pr{};
                pr.tokens = &follow;
                pr.n_tokens = 1;
                pr.pos = cur_pos;
                pr.next_token = &next;
                pr.logits = out.settle_partial_logits.data();
                if (auto res = s0->decode_window(pr); !res.ok()) die("partial settle decode_window: " + res.message);
            }
        }
    }

    {
        const int32_t p1[5] = {9, 18, 27, 36, 45};
        int32_t n1 = 0;
        basalt::model::DecodeRequest r1{};
        r1.tokens = p1;
        r1.n_tokens = 5;
        r1.pos = 0;
        r1.next_token = &n1;
        if (auto res = s1->decode_window(r1); !res.ok()) die("s1 seed decode_window: " + res.message);

        basalt::model::ModelSession* peers[2] = {s0, s1};
        const int32_t anchors[2] = {71, 82};
        const int64_t bpos[2] = {712, 5};
        const int dn[2] = {2, 2};
        if (auto res = s0->draft_batch(peers, anchors, bpos, dn, 2); !res.ok()) die("draft_batch: " + res.message);
        out.batch_draft0.resize(2);
        out.batch_draft1.resize(2);
        float c0[2] = {}, c1[2] = {};
        int g0 = 0, g1 = 0;
        if (auto res = s0->draft_end(out.batch_draft0.data(), c0, 2, g0, {}); !res.ok()) die("batch draft_end 0: " + res.message);
        if (auto res = s1->draft_end(out.batch_draft1.data(), c1, 2, g1, {}); !res.ok()) die("batch draft_end 1: " + res.message);

        const int32_t bt0[2] = {71, 72};
        const int32_t bt1[2] = {82, 83};
        int32_t rt0[2] = {}, rt1[2] = {};
        out.batch_logits0.resize(V);
        out.batch_logits1.resize(V);
        basalt::model::DecodeRequest breqs[2]{};
        breqs[0].tokens = bt0;
        breqs[0].n_tokens = 2;
        breqs[0].pos = 712;
        breqs[0].row_tokens = rt0;
        breqs[0].logits = out.batch_logits0.data();
        breqs[1].tokens = bt1;
        breqs[1].n_tokens = 2;
        breqs[1].pos = 5;
        breqs[1].row_tokens = rt1;
        breqs[1].logits = out.batch_logits1.data();
        if (auto res = s0->decode_batch(peers, breqs, 2); !res.ok()) die("decode_batch: " + res.message);

        int64_t p0 = 714, p1_pos = 7;
        const std::pair<int, int> shapes[] = {{2, 2}, {1, 1}, {2, 1}, {2, 2}};
        out.batch_lru_logits0.resize(V);
        out.batch_lru_logits1.resize(V);
        for (size_t si = 0; si < 4; ++si) {
            const int r0n = shapes[si].first, r1n = shapes[si].second;
            for (int rep = 0; rep < 3; ++rep) {
                int32_t t0[2] = {(int32_t) ((p0 + rep * 3 + 1) % V), (int32_t) ((p0 + rep * 3 + 2) % V)};
                int32_t t1[2] = {(int32_t) ((p1_pos + rep * 5 + 3) % V), (int32_t) ((p1_pos + rep * 5 + 4) % V)};
                int32_t o0[2] = {}, o1[2] = {};
                const bool last = (si == 3 && rep == 2);
                basalt::model::DecodeRequest lreqs[2]{};
                lreqs[0].tokens = t0;
                lreqs[0].n_tokens = r0n;
                lreqs[0].pos = p0;
                lreqs[0].row_tokens = o0;
                lreqs[0].logits = last ? out.batch_lru_logits0.data() : nullptr;
                lreqs[1].tokens = t1;
                lreqs[1].n_tokens = r1n;
                lreqs[1].pos = p1_pos;
                lreqs[1].row_tokens = o1;
                lreqs[1].logits = last ? out.batch_lru_logits1.data() : nullptr;
                if (auto res = s0->decode_batch(peers, lreqs, 2); !res.ok()) die("decode_batch lru: " + res.message);
                p0 += r0n;
                p1_pos += r1n;
            }
        }
    }

    {
        s0->kv_trim(0);
        s1->kv_trim(0);
        std::vector<int32_t> bp0(300), bp1(260);
        for (size_t i = 0; i < bp0.size(); ++i) bp0[i] = (int32_t) ((i * 7 + 19) % V);
        for (size_t i = 0; i < bp1.size(); ++i) bp1[i] = (int32_t) ((i * 11 + 3) % V);
        int32_t pick0 = 0, pick1 = 0;
        out.batch_prompt_logits0.resize(V);
        out.batch_prompt_logits1.resize(V);
        basalt::model::ModelSession* peers[2] = {s0, s1};
        basalt::model::DecodeRequest preqs[2]{};
        preqs[0].tokens = bp0.data();
        preqs[0].n_tokens = (int) bp0.size();
        preqs[0].pos = 0;
        preqs[0].next_token = &pick0;
        preqs[0].logits = out.batch_prompt_logits0.data();
        preqs[1].tokens = bp1.data();
        preqs[1].n_tokens = (int) bp1.size();
        preqs[1].pos = 0;
        preqs[1].next_token = &pick1;
        preqs[1].logits = out.batch_prompt_logits1.data();
        if (auto res = s0->decode_batch(peers, preqs, 2); !res.ok()) die("batch_prompt decode_batch: " + res.message);

        const int32_t f0 = 61, f1 = 123;
        out.batch_prompt_follow0.resize(V);
        out.batch_prompt_follow1.resize(V);
        basalt::model::DecodeRequest freqs[2]{};
        freqs[0].tokens = &f0;
        freqs[0].n_tokens = 1;
        freqs[0].pos = (int64_t) bp0.size();
        freqs[0].next_token = &pick0;
        freqs[0].logits = out.batch_prompt_follow0.data();
        freqs[1].tokens = &f1;
        freqs[1].n_tokens = 1;
        freqs[1].pos = (int64_t) bp1.size();
        freqs[1].next_token = &pick1;
        freqs[1].logits = out.batch_prompt_follow1.data();
        if (auto res = s0->decode_batch(peers, freqs, 2); !res.ok()) die("batch_prompt follow decode_batch: " + res.message);
    }

    return out;
}

// Whole prompts at the shipped selection width: the dense range, one chunk past it, the 8-bit indexer (more than 32,768
// keys) and a read of several chunks. Each is followed by decode windows over the cells it wrote.
constexpr int kLongPrompts[] = {700, 2500, 9000, 40000, 70000};

std::vector<std::vector<float>> run_long_suite(LoadedHarness& h) {
    constexpr int V = 256;
    std::vector<std::vector<float>> out;
    auto* s0 = h.sessions[0].get();
    for (const int n : kLongPrompts) {
        std::vector<int32_t> prompt((size_t) n);
        std::mt19937 rng((uint32_t) n);
        for (int32_t& t : prompt) t = (int32_t) (rng() % V);
        basalt::model::PrefillRequest pr{};
        pr.tokens = prompt.data();
        pr.n_tokens = n;
        pr.pos = 0;
        pr.total_tokens = n;
        if (auto res = s0->prefill_chunk(pr); !res.ok()) die("long prefill " + std::to_string(n) + ": " + res.message);
        for (int step = 0; step < 3; ++step) {   // fixed tokens: both layouts decode the same rows
            const int32_t tok = 17 + 31 * step;
            int32_t next = 0;
            basalt::model::DecodeRequest dr{};
            dr.tokens = &tok;
            dr.n_tokens = 1;
            dr.pos = (int64_t) n + step;
            dr.next_token = &next;
            if (step != 1) {
                out.emplace_back((size_t) V);
                dr.logits = out.back().data();
            }
            if (auto res = s0->decode_window(dr); !res.ok()) die("decode after long prefill: " + res.message);
        }
        s0->kv_trim(0);
    }
    return out;
}

bool compare_logits(const char* label, const std::vector<float>& ref, const std::vector<float>& got, float max_rel_l2 = 1.5e-2f,
                    double min_cos = 0.9998, bool check_top1 = true) {
    if (ref.size() != got.size() || ref.empty()) die(std::string(label) + ": size mismatch");
    float max_abs = 0.0f;
    double dot = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0;
    int argmax_r = 0, argmax_g = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i]))
            die(std::string(label) + ": non-finite logit at " + std::to_string(i));
        const double d = (double) ref[i] - (double) got[i];
        diff2 += d * d;
        max_abs = std::max(max_abs, (float) std::fabs(d));
        dot += (double) ref[i] * (double) got[i];
        nr += (double) ref[i] * (double) ref[i];
        ng += (double) got[i] * (double) got[i];
        if (ref[i] > ref[(size_t) argmax_r]) argmax_r = (int) i;
        if (got[i] > got[(size_t) argmax_g]) argmax_g = (int) i;
    }
    const double cos_sim = (nr > 0.0 && ng > 0.0) ? dot / (std::sqrt(nr) * std::sqrt(ng)) : 1.0;
    const float rel_l2 = nr > 0.0 ? (float) std::sqrt(diff2 / nr) : 0.0f;
    const float rms = (float) std::sqrt(nr / (double) ref.size());
    std::printf("  %-24s rms=%.2f  max_abs=%.6f  rel_l2=%.6f  cos=%.8f  top1=%d/%d\n",
                label, rms, max_abs, rel_l2, cos_sim, argmax_r, argmax_g);
    return rel_l2 <= max_rel_l2 && cos_sim >= min_cos && (!check_top1 || argmax_r == argmax_g);
}

/// Run `suite` in this process at TP=1, then as rank 0 of a two-process TP=2 pair.
template <class Outputs, class Suite>
void run_both(const char* argv0, const std::string& pack_path, Outputs& ref, Outputs& tp2, Suite suite) {
    {
        ::unsetenv("BASALT_TP_SIZE");
        ::unsetenv("BASALT_TP_RANK");
        ::unsetenv("BASALT_TP_MASTER");
        ::unsetenv("BASALT_TP_BACKEND");
        auto h1 = load_harness(pack_path);
        ref = suite(*h1);
    }

    const uint16_t port = pick_free_port();
    const std::string master = "127.0.0.1:" + std::to_string(port);

    const pid_t pid = ::fork();
    if (pid < 0) die("fork failed");
    if (pid == 0) {
        char* const child_argv[] = {
            const_cast<char*>(argv0),
            const_cast<char*>("--worker"),
            const_cast<char*>(master.c_str()),
            const_cast<char*>(pack_path.c_str()),
            nullptr,
        };
        ::execv(argv0, child_argv);
        std::perror("execv");
        std::_Exit(127);
    }

    ::setenv("BASALT_TP_SIZE", "2", 1);
    ::setenv("BASALT_TP_RANK", "0", 1);
    ::setenv("BASALT_TP_MASTER", master.c_str(), 1);
    ::setenv("BASALT_TP_BACKEND", "tcp", 1);
    {
        auto h0 = load_harness(pack_path);
        tp2 = suite(*h0);
    }

    int status = 0;
    if (::waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        die("TP=2 rank 1 worker exited abnormally");
}

int run_long_pass(const char* argv0, const std::string& pack_path) {
    std::vector<std::vector<float>> ref, tp2;
    run_both(argv0, pack_path, ref, tp2, run_long_suite);
    std::printf("mistral5_dist_tp2_parity [sm121_long_context]: comparing TP=1 vs 2-process TP=2:\n");
    bool all_ok = ref.size() == tp2.size();
    for (size_t i = 0; all_ok && i < ref.size(); ++i) {
        const std::string label = "prefill_" + std::to_string(kLongPrompts[i / 2]) + (i % 2 ? "_step2" : "_step0");
        all_ok &= compare_logits(label.c_str(), ref[i], tp2[i], 4.5e-2f, 0.9990, true);
    }
    if (!all_ok) die("sm121_long_context: one or more logit parity checks failed");
    return 0;
}

std::string build_draft_vocab_file(int n_vocab = 256) {
    char tmpl[] = "/tmp/basalt-m5-dist-tp2-dvocab-XXXXXX";
    const int fd = ::mkstemp(tmpl);
    if (fd < 0) die("mkstemp draft vocab failed");
    FILE* fp = ::fdopen(fd, "wb");
    if (!fp) die("fdopen draft vocab failed");
    std::fprintf(fp, "# synthetic subset draft vocab (n_vocab=%d)\n", n_vocab);
    for (int i = 0; i < 64; ++i) std::fprintf(fp, "%d\n", (i * 2) % n_vocab);
    std::fclose(fp);
    return tmpl;
}

struct Batch9Outputs {
    std::vector<std::vector<int32_t>> drafts;
    std::vector<std::vector<float>> logits;
};

Batch9Outputs run_batch9_suite(LoadedHarness& h) {
    constexpr int V = 256, kSlots = 9;
    if ((int) h.sessions.size() < kSlots) die("batch9 requires >= 9 sessions");
    int dev = 0, maj = 0, min = 0;
    const bool sm121 = cudaGetDevice(&dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                       maj == 12 && min == 1;
    if (sm121) {
        auto* s0 = h.sessions[0].get();
        if (h.model.tp_active()) {
            if (s0->round_rows(5) != 10 || s0->round_rows(8) != 16 || s0->round_rows(9) != 18)
                die("TP=2 round_rows(5/8/9) did not scale to 10/16/18");
        } else {
            if (s0->round_rows(8) != 8 || s0->round_rows(9) != 9)
                die("TP=1 round_rows(8/9) changed from 8/9");
        }
    }

    int64_t pos[kSlots] = {};
    int32_t anchors[kSlots] = {};
    for (int i = 0; i < kSlots; ++i) {
        const int n = 4 + (i % 4);
        int32_t seed[8] = {};
        for (int j = 0; j < n; ++j) seed[j] = (int32_t) ((i * 19 + j * 11 + 5) % V);
        basalt::model::DecodeRequest r{};
        r.tokens = seed;
        r.n_tokens = n;
        r.pos = 0;
        r.next_token = &anchors[i];
        if (auto res = h.sessions[(size_t) i]->decode_window(r); !res.ok())
            die("batch9 seed decode " + std::to_string(i) + ": " + res.message);
        pos[i] = n;
    }

    Batch9Outputs out;
    out.drafts.resize(kSlots, std::vector<int32_t>(2, 0));
    out.logits.resize(kSlots, std::vector<float>(V, 0.0f));
    basalt::model::ModelSession* peers[kSlots] = {};
    for (int i = 0; i < kSlots; ++i) peers[i] = h.sessions[(size_t) i].get();

    // 3 rounds exercise Direct -> CaptureAndLaunch -> Replay for 9-row (>8-row slabbed mx_screen) draft_batch
    // and 18-row (>65536-elem decode_bf16) decode_batch.
    for (int round = 0; round < 3; ++round) {
        for (int i = 0; i < kSlots; ++i) anchors[i] = (int32_t) ((i * 23 + round * 17 + 131) % V);
        const int dn[kSlots] = {2, 2, 2, 2, 2, 2, 2, 2, 2};
        if (auto res = peers[0]->draft_batch(peers, anchors, pos, dn, kSlots); !res.ok())
            die("batch9 draft_batch: " + res.message);
        for (int i = 0; i < kSlots; ++i) {
            float conf[2] = {};
            int got = 0;
            if (auto res = peers[i]->draft_end(out.drafts[(size_t) i].data(), conf, 2, got, {}); !res.ok())
                die("batch9 draft_end " + std::to_string(i) + ": " + res.message);
            if (got != 2) die("batch9 expected 2 drafts, got " + std::to_string(got));
        }
        int32_t bt[kSlots][2] = {};
        int32_t rt[kSlots][2] = {};
        basalt::model::DecodeRequest breqs[kSlots]{};
        for (int i = 0; i < kSlots; ++i) {
            bt[i][0] = anchors[i];
            bt[i][1] = (int32_t) ((anchors[i] + 7 + i) % V);
            breqs[i].tokens = bt[i];
            breqs[i].n_tokens = 2;
            breqs[i].pos = pos[i];
            breqs[i].row_tokens = rt[i];
            breqs[i].logits = round == 2 ? out.logits[(size_t) i].data() : nullptr;
        }
        if (auto res = peers[0]->decode_batch(peers, breqs, kSlots); !res.ok())
            die("batch9 decode_batch: " + res.message);
        for (int i = 0; i < kSlots; ++i) pos[i] += 2;
    }
    return out;
}

int run_batch9_pass(const char* argv0, const std::string& pack_path, const char* label, float max_rel_l2, double min_cos,
                    bool check_exact_drafts) {
    Batch9Outputs ref, tp2;
    run_both(argv0, pack_path, ref, tp2, run_batch9_suite);
    std::printf("mistral5_dist_tp2_parity [%s]: comparing 9-slot (>8-row mx_screen + 18-row decode) TP=1 vs TP=2:\n", label);
    bool all_ok = ref.logits.size() == tp2.logits.size();
    for (size_t i = 0; i < ref.logits.size(); ++i) {
        const std::string sl = "batch9_slot" + std::to_string(i);
        all_ok &= compare_logits(sl.c_str(), ref.logits[i], tp2.logits[i], max_rel_l2, min_cos, true);
        for (int32_t id : tp2.drafts[i])
            if (id < 0 || id >= 256) die(std::string(label) + ": invalid batch9 draft id");
        if (check_exact_drafts && ref.drafts[i] != tp2.drafts[i])
            die(std::string(label) + ": batch9 draft_ids mismatch on slot " + std::to_string(i));
    }
    std::printf("  batch9_slot8_drafts (slab 2): ref=[%d,%d] tp2=[%d,%d]\n",
                ref.drafts[8][0], ref.drafts[8][1], tp2.drafts[8][0], tp2.drafts[8][1]);
    if (!all_ok) die(std::string(label) + ": batch9 logit parity failed");
    return 0;
}

int run_parity_pass(const char* argv0, const std::string& pack_path, const char* pass_name, float max_rel_l2,
                    double min_cos, bool check_top1, bool check_exact_drafts = true) {
    SuiteOutputs ref, tp2;
    run_both(argv0, pack_path, ref, tp2, run_suite);

    std::printf("mistral5_dist_tp2_parity [%s]: comparing TP=1 vs 2-process TP=2:\n", pass_name);
    bool all_ok = true;
    all_ok &= compare_logits("solo_decode", ref.decode_logits, tp2.decode_logits, max_rel_l2, min_cos, check_top1);
    all_ok &= compare_logits("picture_embeds", ref.embed_logits, tp2.embed_logits, max_rel_l2, min_cos, check_top1);
    all_ok &= compare_logits("chunked_prefill_700", ref.prefill_logits, tp2.prefill_logits,
                             std::max(max_rel_l2, 2.5e-2f), std::min(min_cos, 0.9995), check_top1);
    all_ok &= compare_logits("chunked_prefill_1500", ref.prefill_long_logits, tp2.prefill_long_logits,
                             std::max(max_rel_l2, 2.5e-2f), std::min(min_cos, 0.9995), check_top1);
    all_ok &= compare_logits("mtp_verify_4row", ref.verify_logits, tp2.verify_logits, max_rel_l2, min_cos, check_top1);
    all_ok &= compare_logits("partial_settle_2of4", ref.settle_partial_logits, tp2.settle_partial_logits, max_rel_l2, min_cos, check_top1);
    all_ok &= compare_logits("batch_decode_slot0", ref.batch_logits0, tp2.batch_logits0, max_rel_l2, min_cos, check_top1);
    all_ok &= compare_logits("batch_decode_slot1", ref.batch_logits1, tp2.batch_logits1, max_rel_l2, min_cos, check_top1);
    all_ok &= compare_logits("batch_lru_slot0", ref.batch_lru_logits0, tp2.batch_lru_logits0, max_rel_l2, min_cos, check_top1);
    all_ok &= compare_logits("batch_lru_slot1", ref.batch_lru_logits1, tp2.batch_lru_logits1, max_rel_l2, min_cos, check_top1);
    all_ok &= compare_logits("batch_prompt_slot0", ref.batch_prompt_logits0, tp2.batch_prompt_logits0,
                             std::max(max_rel_l2, 2.5e-2f), std::min(min_cos, 0.9995), check_top1);
    all_ok &= compare_logits("batch_prompt_slot1", ref.batch_prompt_logits1, tp2.batch_prompt_logits1,
                             std::max(max_rel_l2, 2.5e-2f), std::min(min_cos, 0.9995), check_top1);
    all_ok &= compare_logits("batch_prompt_follow0", ref.batch_prompt_follow0, tp2.batch_prompt_follow0,
                             std::max(max_rel_l2, 2.5e-2f), std::min(min_cos, 0.9995), check_top1);
    all_ok &= compare_logits("batch_prompt_follow1", ref.batch_prompt_follow1, tp2.batch_prompt_follow1,
                             std::max(max_rel_l2, 2.5e-2f), std::min(min_cos, 0.9995), check_top1);
    all_ok &= compare_logits("checkpoint_restore", ref.ckpt_restored_logits, tp2.ckpt_restored_logits, max_rel_l2, min_cos, check_top1);
    all_ok &= compare_logits("checkpoint_fallback", ref.ckpt_fallback_logits, tp2.ckpt_fallback_logits, max_rel_l2, min_cos, check_top1);
    std::printf("  exact_draft_ids: ref=[%d,%d,%d]  tp2=[%d,%d,%d]\n",
                ref.exact_draft_ids[0], ref.exact_draft_ids[1], ref.exact_draft_ids[2],
                tp2.exact_draft_ids[0], tp2.exact_draft_ids[1], tp2.exact_draft_ids[2]);
    std::printf("  solo_draft_ids:  ref=[%d,%d,%d]  tp2=[%d,%d,%d]\n",
                ref.draft_ids[0], ref.draft_ids[1], ref.draft_ids[2],
                tp2.draft_ids[0], tp2.draft_ids[1], tp2.draft_ids[2]);
    std::printf("  batch_draft_ids: ref0=[%d,%d] tp2_0=[%d,%d] | ref1=[%d,%d] tp2_1=[%d,%d]\n",
                ref.batch_draft0[0], ref.batch_draft0[1], tp2.batch_draft0[0], tp2.batch_draft0[1],
                ref.batch_draft1[0], ref.batch_draft1[1], tp2.batch_draft1[0], tp2.batch_draft1[1]);
    if (!all_ok) die(std::string(pass_name) + ": one or more logit parity checks failed");
    if (check_exact_drafts) {
        if (ref.exact_draft_ids != tp2.exact_draft_ids) die(std::string(pass_name) + ": exact solo MTP draft_ids mismatch");
        if (ref.batch_draft1 != tp2.batch_draft1) die(std::string(pass_name) + ": exact batched MTP draft_ids mismatch");
    }
    for (int32_t id : tp2.exact_draft_ids)
        if (id < 0 || id >= 256) die(std::string(pass_name) + ": invalid exact solo MTP draft_id");
    for (int32_t id : tp2.draft_ids)
        if (id < 0 || id >= 256) die(std::string(pass_name) + ": invalid solo MTP draft_id");
    for (int32_t id : tp2.batch_draft0)
        if (id < 0 || id >= 256) die(std::string(pass_name) + ": invalid batch_draft0 id");
    for (int32_t id : tp2.batch_draft1)
        if (id < 0 || id >= 256) die(std::string(pass_name) + ": invalid batch_draft1 id");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::string(argv[1]) == "--worker") {
        ::setenv("BASALT_TP_SIZE", "2", 1);
        ::setenv("BASALT_TP_RANK", "1", 1);
        ::setenv("BASALT_TP_MASTER", argv[2], 1);
        ::setenv("BASALT_TP_BACKEND", "tcp", 1);
        auto hw = load_harness(argv[3]);
        return hw->model.run_tensor_worker(hw->sessions);
    }
    if (argc == 4 && std::string(argv[1]) == "--pass") {
        const std::string mode = argv[2];
        if (mode == "long") return run_long_pass(argv[0], argv[3]);
        if (mode == "batch9_alg")
            return run_batch9_pass(argv[0], argv[3], "batch9_algebraic", 1.5e-2f, 0.9998, true);
        if (mode == "batch9_sm121")
            return run_batch9_pass(argv[0], argv[3], "batch9_sm121", 4.5e-2f, 0.9990, false);
        if (mode == "algebraic")
            return run_parity_pass(argv[0], argv[3], "algebraic_mxfp8", 1.5e-2f, 0.9998, true, true);
        return run_parity_pass(argv[0], argv[3], "sm121_full_fastpaths", 4.5e-2f, 0.9990, true, false);
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("mistral5_dist_tp2_parity: SKIP (no CUDA device)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major < 9) {
        std::printf("mistral5_dist_tp2_parity: SKIP (requires SM90+ for Mistral 5 block-scaled MMA, got SM%d%d)\n",
                    prop.major, prop.minor);
        return 77;
    }

    const std::string pack_path = build_synthetic_pack();
    struct Cleanup {
        std::string p;
        ~Cleanup() {
            if (!p.empty()) ::unlink(p.c_str());
        }
    } cleanup{pack_path};

    const auto spawn_pass = [&](const char* mode, bool algebraic_env, const char* shard_head, const std::string& pack_path,
                                const char* zeroskip = nullptr, const char* dvocab_path = nullptr,
                                int sessions_override = 0) {
        const pid_t pid = ::fork();
        if (pid < 0) die("fork failed");
        if (pid == 0) {
            ::setenv("MISTRAL5_TP_BATCH_GRAPHS", "2", 1);
            if (zeroskip) ::setenv("MISTRAL5_ZEROSKIP_DOWN", zeroskip, 1);
            if (dvocab_path) ::setenv("DIST_TP2_PARITY_DRAFT_VOCAB", dvocab_path, 1);
            if (sessions_override > 0) ::setenv("DIST_TP2_PARITY_SESSIONS", std::to_string(sessions_override).c_str(), 1);
            if (std::string(mode) == "long") ::setenv("DIST_TP2_PARITY_CONTEXT", std::to_string(kShippedShape.context).c_str(), 1);
            if (shard_head) ::setenv("MISTRAL5_TP_SHARD_HEAD", shard_head, 1);
            if (algebraic_env) {
                ::setenv("MISTRAL5_TRUNK_Q4", "0", 1);
                ::setenv("MISTRAL5_LATENT", "bf16", 1);
                ::setenv("MISTRAL5_PREFILL_LT", "0", 1);
                ::setenv("MISTRAL5_PREFILL_W4A4", "0", 1);
                ::setenv("MISTRAL5_EX_ROWS_BF16", "0", 1);
                ::setenv("MISTRAL5_ROUTER_BF16_SINGLE", "0", 1);
                ::setenv("MISTRAL5_BATCH_GDP_MEGA", "0", 1);
                ::setenv("BASALT_TP_DECODE_BF16", "0", 1);
            }
            char* const child_argv[] = {
                argv[0],
                const_cast<char*>("--pass"),
                const_cast<char*>(mode),
                const_cast<char*>(pack_path.c_str()),
                nullptr,
            };
            ::execv(argv[0], child_argv);
            std::perror("execv");
            std::_Exit(127);
        }
        int status = 0;
        if (::waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
            die(std::string("parity pass '") + mode + "' (shard_head=" + (shard_head ? shard_head : "default") + ") failed");
    };

    const std::string dvocab_path = build_draft_vocab_file();
    const Cleanup dvocab_cleanup{dvocab_path};

    spawn_pass("algebraic", true, "0", pack_path);
    spawn_pass("algebraic", true, "1", pack_path);
    spawn_pass("batch9_alg", true, "1", pack_path, nullptr, dvocab_path.c_str(), 9);
    if (prop.major == 12 && prop.minor == 1) {
        spawn_pass("sm121", false, "1", pack_path);
        spawn_pass("sm121", false, "1", pack_path, "0");   // experts in the pack's layout: the generic products, FP32 rows
        spawn_pass("batch9_sm121", false, "1", pack_path, nullptr, dvocab_path.c_str(), 9);
        const std::string long_path = build_synthetic_pack(kShippedShape);
        const Cleanup long_cleanup{long_path};
        spawn_pass("long", false, "1", long_path);
    }

    std::printf("mistral5_dist_tp2_parity: ALL 16/16 parity suites + 2/2 9-slot (>8-row mx_screen) batch suites + MTP draft chains PASSED%s\n",
                prop.major == 12 && prop.minor == 1 ? " + 10/10 shipped-shape checks" : "");
    return 0;
}
