// src/models/mistral5/sdsa_shard_test.cpp - CPU unit tests for TP=2 row-parallel prefill and key-range-parallel
// decode SDSA Lightning Indexer partitioning and top-K merge equivalence.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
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

}  // namespace

int main() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 2.0f);

    // 1. Prefill row-parallel split (r_mid = (n/2) & ~15) + int32 all-reduce sum equivalence.
    for (int n : {64, 128, 256, 300, 1024}) {
        const int top_k = 64;
        const int r_mid = (n / 2) & ~15;
        std::vector<int32_t> ref((size_t) n * top_k);
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < top_k; ++k) ref[(size_t) r * top_k + k] = r * 1000 + k;

        std::vector<int32_t> rank0((size_t) n * top_k, 0), rank1((size_t) n * top_k, 0);
        for (int r = 0; r < r_mid; ++r)
            for (int k = 0; k < top_k; ++k) rank0[(size_t) r * top_k + k] = ref[(size_t) r * top_k + k];
        for (int r = r_mid; r < n; ++r)
            for (int k = 0; k < top_k; ++k) rank1[(size_t) r * top_k + k] = ref[(size_t) r * top_k + k];

        for (size_t i = 0; i < ref.size(); ++i) {
            if (rank0[i] + rank1[i] != ref[i]) {
                check(false, "prefill row-parallel int32 all-reduce mismatch");
                break;
            }
        }
    }

    // 2. Decode key-range-parallel split (kb_mid = ((kb/2)+63)&~63) + float-encoded top-K merge equivalence.
    const int top_k = 2048;
    for (int64_t kb : {16384LL, 32768LL, 65536LL, 131072LL}) {
        const int64_t kb_mid = ((kb / 2) + 63) & ~63LL;
        std::vector<float> scores((size_t) kb);
        for (float& s : scores) s = dist(rng);

        // Reference top-2048 over [0, kb)
        std::vector<std::pair<float, int32_t>> all;
        all.reserve((size_t) kb);
        for (int64_t i = 0; i < kb; ++i) all.push_back({scores[(size_t) i], (int32_t) i});
        std::partial_sort(all.begin(), all.begin() + top_k, all.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::set<int32_t> ref_ids;
        for (int i = 0; i < top_k; ++i) ref_ids.insert(all[(size_t) i].second);

        // Rank 0 [0, kb_mid) and Rank 1 [kb_mid, kb) local top-2048 -> float pack -> sum -> merge
        std::vector<float> pack_sc((size_t) (2 * top_k), 0.0f);
        std::vector<float> pack_id((size_t) (2 * top_k), 0.0f);
        for (int rk = 0; rk < 2; ++rk) {
            const int64_t k0 = rk == 0 ? 0 : kb_mid;
            const int64_t k1 = rk == 0 ? kb_mid : kb;
            std::vector<std::pair<float, int32_t>> loc;
            loc.reserve((size_t) (k1 - k0));
            for (int64_t i = k0; i < k1; ++i) loc.push_back({scores[(size_t) i], (int32_t) i});
            std::partial_sort(loc.begin(), loc.begin() + top_k, loc.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int i = 0; i < top_k; ++i) {
                pack_sc[(size_t) (rk * top_k + i)] += loc[(size_t) i].first;
                pack_id[(size_t) (rk * top_k + i)] += (float) loc[(size_t) i].second;
            }
        }
        std::vector<std::pair<float, int32_t>> merged;
        merged.reserve((size_t) (2 * top_k));
        for (int i = 0; i < 2 * top_k; ++i) merged.push_back({pack_sc[(size_t) i], (int32_t) std::lrintf(pack_id[(size_t) i])});
        std::partial_sort(merged.begin(), merged.begin() + top_k, merged.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::set<int32_t> got_ids;
        for (int i = 0; i < top_k; ++i) got_ids.insert(merged[(size_t) i].second);
        check(ref_ids == got_ids, "decode key-range-parallel top-2048 set exact match");
    }

    if (g_fail) return 1;
    std::printf("mistral5_sdsa_shard_test: all passed\n");
    return 0;
}
