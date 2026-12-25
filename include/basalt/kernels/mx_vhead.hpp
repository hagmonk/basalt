// include/basalt/kernels/mx_vhead.hpp - the two-stage MXFP8 verify head (2-bit int8 tensor-core proxy scoring + exact
// MXFP8 tensor-core rescoring of rows near each column's top) for 1..64 columns at n_in = 2048, 3072, or 4096,
// bitwise equal on rescored rows to native_mxfp8_mmvq (type 46).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Widest column count mx_vhead accepts in a single call.
inline constexpr int kMxVheadMaxCols = 64;

/// The verify head's 2-bit copy of all n rows of an MXFP8 head (n_in in {2048, 3072, 4096}, n a multiple of 16),
/// fitted as head_proxy.cuh fits them and laid out for int8 tensor-core scoring.
size_t mx_vproxy_bytes(int n_in, int64_t n);
void mx_vproxy_pack(const void* mxfp8_rows, int n_in, int64_t n, void* proxy, void* stream);

/// The two-stage verify head for 1..kMxVheadMaxCols columns: y[j * n_out + r] is row r's approximate logit from the
/// copy, except for the rows within a margin of column j's 64th largest approximate logit, which are rescored exactly
/// (the bits of native_mxfp8_mmvq), however many there are, so a column's logits do not depend on the other columns.
/// The sampler's top-k list and the argmax come from the exact rows; the other rows keep their approximate logits, so
/// log-probabilities stay finite.  `scratch`: mx_vhead_scratch_bytes(), zeroed once before first use (each call leaves
/// it zeroed).
size_t mx_vhead_scratch_bytes();
bool mx_vhead_supported(int n_in, int n_out, int ncols);
/// `col_from` (device-readable, may be null: 0): the columns below it have their picks discarded, so they are left
/// approximate (no rescoring); at `ncols` or more nothing is scored and `y` is left as it was.
void mx_vhead(const void* proxy, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
              void* scratch, void* stream, const int* col_from = nullptr);

/// Vocab-parallel TP=2 helpers (CUDA-Graph capturable):
/// Extract each column's exact local top-64 (logit, (float)(global_offset + local_idx)) into
/// `pack_out[col][tp_rank][64][2]` (zeroing the peer slot) for a 1 KiB/col FP32 all-reduce sum.
inline constexpr int kMxVheadShardTopK = 64;
inline constexpr int kMxVheadPackFloatsPerCol = 2 * kMxVheadShardTopK * 2;  // 256 floats = 1 KiB/col
void mx_vhead_pack_topk64(const float* local_logits, int n_local, int ncols, int global_offset, int tp_rank,
                          float* pack_out, void* stream);
/// Fill `full_logits[ncols][n_vocab]` with a finite floor (-1e30f) and scatter all 128 merged (logit, id) pairs per
/// column from `pack_in` so greedy and narrow top-k (k <= 64) samplers match unsharded mx_vhead bit-for-bit.
void mx_vhead_scatter_merged(const float* pack_in, int ncols, int n_vocab, float* full_logits, void* stream);
/// Place `local_logits[ncols][n_local]` into `full_logits[ncols][2 * n_local]` at `tp_rank * n_local` and zero the
/// peer half so a single FP32 all-reduce sum produces exact full-vocab logits.
void mx_head_pack_shard(const float* local_logits, int n_local, int ncols, int tp_rank, float* full_logits,
                        void* stream);

}  // namespace basalt::kernels
