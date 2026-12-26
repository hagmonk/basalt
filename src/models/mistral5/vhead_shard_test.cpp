// src/models/mistral5/vhead_shard_test.cpp - CPU unit tests for TP=2 vocab-parallel mx_vhead top-64 packing,
// float-encoded token ID exactness, disjoint-partition top-64 merge equivalence, and TpProtocol wire invariants.
#include "basalt/kernels/mx_vhead.hpp"
#include "models/mistral5/tp_protocol.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

// CPU reference model of mx_vhead_pack_topk64 + all_reduce_sum + mx_vhead_scatter_merged.
void cpu_sharded_vhead_merge(const std::vector<float>& full_logits, int V, std::vector<float>& out_merged) {
    const int V_local = V / 2;
    const int K = basalt::kernels::kMxVheadShardTopK;
    std::vector<float> pack(basalt::kernels::kMxVheadPackFloatsPerCol, 0.0f);

    for (int rk = 0; rk < 2; ++rk) {
        const int off = rk * V_local;
        std::vector<std::pair<float, int>> items;
        items.reserve((size_t) V_local);
        for (int i = 0; i < V_local; ++i) items.push_back({full_logits[(size_t) (off + i)], off + i});
        std::partial_sort(items.begin(), items.begin() + K, items.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        std::vector<float> rank_buf(basalt::kernels::kMxVheadPackFloatsPerCol, 0.0f);
        for (int k = 0; k < K; ++k) {
            rank_buf[(size_t) (rk * 2 * K + 2 * k + 0)] = items[(size_t) k].first;
            rank_buf[(size_t) (rk * 2 * K + 2 * k + 1)] = (float) items[(size_t) k].second;
        }
        // Emulate FP32 all_reduce_sum across ranks.
        for (size_t i = 0; i < pack.size(); ++i) pack[i] += rank_buf[i];
    }

    out_merged.assign((size_t) V, -1e30f);
    for (int i = 0; i < 2 * K; ++i) {
        const float val = pack[(size_t) (2 * i + 0)];
        const int id = (int) std::lrintf(pack[(size_t) (2 * i + 1)]);
        if (id >= 0 && id < V) out_merged[(size_t) id] = val;
    }
}

std::vector<std::pair<float, int>> top_k_exact(const std::vector<float>& logits, int k) {
    std::vector<std::pair<float, int>> items;
    items.reserve(logits.size());
    for (int i = 0; i < (int) logits.size(); ++i) items.push_back({logits[(size_t) i], i});
    std::partial_sort(items.begin(), items.begin() + k, items.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    items.resize((size_t) k);
    return items;
}

}  // namespace

int main() {
    // 1. Float-encoded global token ID round-trip exactness across full supported vocab range (up to 262,144).
    for (int id = 0; id < 262144; ++id) {
        const float f = (float) id;
        const float summed = f + 0.0f;
        const int decoded = (int) std::lrintf(summed);
        if (decoded != id) {
            check(false, "float-encoded token id failed exact round-trip");
            break;
        }
    }
    check(basalt::kernels::kMxVheadPackFloatsPerCol == 256, "1 KiB/col pack size (256 floats)");

    // 2. Wire protocol static checks.
    using namespace basalt::models::mistral5;
    check(sizeof(TpHeader) == 24, "TpHeader is 24 bytes");
    check(sizeof(TpBatchSeg) == 32, "TpBatchSeg is 32 bytes");
    check(sizeof(TpModelVerify) == 40, "TpModelVerify is 40 bytes");
    {
        const uint8_t flags = (uint8_t) (((uint8_t) TpGraphMode::Replay & 0x03u) | 0x04u | 0x08u);
        check(static_cast<TpGraphMode>(flags & 0x03u) == TpGraphMode::Replay, "gmode bitpack");
        check((flags & 0x04u) != 0, "any_head bitpack");
        check((flags & 0x08u) != 0, "vhead bitpack");
    }

    // 3. Disjoint top-64 merge equivalence across random, skewed, tied, and extreme-spike vocab distributions.
    const int V = 131072;
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 3.5f);

    // 3a. Random Gaussian logits
    {
        std::vector<float> logits((size_t) V);
        for (float& v : logits) v = norm(rng);
        std::vector<float> merged;
        cpu_sharded_vhead_merge(logits, V, merged);
        const auto ref = top_k_exact(logits, 64);
        const auto got = top_k_exact(merged, 64);
        check(ref == got, "random Gaussian top-64 exact match");
    }

    // 3b. All top-64 concentrated in rank 1 ([V/2, V))
    {
        std::vector<float> logits((size_t) V, -20.0f);
        for (int k = 0; k < 80; ++k) logits[(size_t) (V / 2 + k * 7)] = 10.0f + (float) k * 0.1f;
        std::vector<float> merged;
        cpu_sharded_vhead_merge(logits, V, merged);
        const auto ref = top_k_exact(logits, 64);
        const auto got = top_k_exact(merged, 64);
        check(ref == got, "all top-64 in rank 1 exact match");
    }

    // 3c. Heavy ties across both halves
    {
        std::vector<float> logits((size_t) V, -5.0f);
        for (int k = 0; k < 100; ++k) logits[(size_t) (k * 13)] = 3.0f;
        for (int k = 0; k < 100; ++k) logits[(size_t) (V / 2 + k * 11)] = 3.0f;
        logits[99999] = 12.5f;
        std::vector<float> merged;
        cpu_sharded_vhead_merge(logits, V, merged);
        const auto ref = top_k_exact(logits, 64);
        const auto got = top_k_exact(merged, 64);
        check(ref[0] == got[0], "heavy ties argmax exact match");
        check(ref[63].first == got[63].first, "heavy ties 64th value exact match");
    }

    // 3d. Extreme dynamic range spike (+1000 vs -1000)
    {
        std::vector<float> logits((size_t) V, -1000.0f);
        logits[5] = 1000.0f;
        logits[V - 3] = 999.5f;
        for (int k = 0; k < 62; ++k) logits[(size_t) (1000 + k)] = -999.0f + (float) k * 0.01f;
        std::vector<float> merged;
        cpu_sharded_vhead_merge(logits, V, merged);
        const auto ref = top_k_exact(logits, 64);
        const auto got = top_k_exact(merged, 64);
        check(ref == got, "extreme spike top-64 exact match");
    }

    if (g_fail) return 1;
    std::printf("mistral5_vhead_shard_test: all passed\n");
    return 0;
}
