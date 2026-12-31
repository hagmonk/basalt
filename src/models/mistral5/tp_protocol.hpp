// src/models/mistral5/tp_protocol.hpp - deterministic lockstep RPC wire format between Mistral5Model rank 0 (HTTP / CLI
// leader) and rank 1 (headless tensor-parallel worker).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {

enum class TpOp : uint8_t {
    Quit = 0,
    KvBack = 1,
    KvTrim = 2,
    Settle = 3,
    HistoryBegin = 4,
    HistoryFlush = 5,
    DraftCtx = 6,
    PromptEnd = 7,
    SetStale = 8,
    Forward = 9,
    PrefillPass = 10,
    DraftBegin = 11,
    DraftBatch = 12,
    BatchDecode = 13,
    SaveRunning = 14,
    RestoreRunning = 15,
    RestoreCells = 16,
    SetLowMemory = 17,
    BatchPrompt = 18,
    ExactHead = 19,
    SaveCells = 20,
    DraftTail = 21,
    CopyCells = 22,
    PromptBegin = 23,
};

/// Rank 1's one-byte answer to an op that can run out of room (KvBack, PromptBegin). A refusal leaves both ranks serving:
/// only the request that asked for the room is turned away. Anything else than Ok or Refused ends the pair.
enum TpAck : uint8_t {
    kTpAckFailed = 0,
    kTpAckOk = 1,
    kTpAckRefused = 2,
};

/// The longest reason rank 1 sends after a KvBack answer that is not kTpAckOk (a uint16_t length, then the text).
inline constexpr size_t kTpReasonMax = 1024;

enum class TpGraphMode : uint8_t {
    Direct = 0,
    CaptureAndLaunch = 1,
    Replay = 2,
};

struct TpModelVerify {
    int32_t slots = 0;
    int32_t kv_fmt = 0;
    int32_t mtp = 0;
    int32_t drafts = 0;
    int64_t ctx = 0;
    int32_t head_sharded = 0;
    int32_t side_comm = 0;
    uint64_t kv_pool_budget = 0;
};

struct TpHeader {
    uint8_t op = 0;
    uint8_t flags = 0;
    uint16_t slot = 0;
    uint32_t aux = 0;
    int64_t pos = 0;
    uint64_t key = 0;
};
static_assert(sizeof(TpHeader) == 24, "TpHeader wire size must be 24 bytes");

struct TpDraftBatchItem {
    int32_t slot = 0;
    int32_t anchor = 0;
    int64_t pos = 0;
    int64_t sg_keys = 0;
    int32_t pending = 0;
    int32_t pad = 0;
};
static_assert(sizeof(TpDraftBatchItem) == 32, "TpDraftBatchItem wire size must be 32 bytes");

struct TpBatchSeg {
    int32_t slot = 0;
    int32_t row0 = 0;
    int32_t rows = 0;
    int32_t head = 0;
    int64_t pos0 = 0;
    int64_t keys = 0;
};
static_assert(sizeof(TpBatchSeg) == 32, "TpBatchSeg wire size must be 32 bytes");

}  // namespace basalt::models::mistral5
