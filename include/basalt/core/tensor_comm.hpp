// include/basalt/core/tensor_comm.hpp - multi-host / multi-process SPMD tensor-parallel collective and lockstep RPC
// channel (runtime-loaded libnccl.so.2 over RoCEv2 / NVLink / PCIe, with a host-staged TCP all-reduce fallback for
// single-GPU parity testing).
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace basalt::core {

struct TensorTpConfig {
    int tp_size = 1;
    int tp_rank = 0;
    std::string master_addr = "127.0.0.1:29560";
    std::string backend = "nccl";   // "nccl" (default, CUDA-graph capturable) or "tcp" (single-GPU 2-process test mode)
    bool decode_bf16 = true;        // BASALT_TP_DECODE_BF16=1: BF16 wire precision for decode FP32 collectives (<=131072)
    int connect_timeout_s = 180;

    bool active() const { return tp_size > 1; }
    bool is_worker() const { return tp_size > 1 && tp_rank > 0; }
    static TensorTpConfig from_env();
};

class TensorComm {
public:
    TensorComm();
    ~TensorComm();
    TensorComm(const TensorComm&) = delete;
    TensorComm& operator=(const TensorComm&) = delete;

    bool init(const TensorTpConfig& cfg, int cuda_device, std::string& err);
    void close();

    bool active() const { return tp_size_ > 1; }
    int tp_size() const { return tp_size_; }
    int tp_rank() const { return tp_rank_; }
    bool is_leader() const { return tp_size_ > 1 && tp_rank_ == 0; }
    bool is_worker() const { return tp_size_ > 1 && tp_rank_ > 0; }
    bool supports_cuda_graph() const;
    bool decode_bf16() const;
    const char* backend_name() const;

    /// TCP control channel (`TCP_NODELAY`) between Rank 0 and Rank 1 for deterministic lockstep session commands.
    bool send_raw(const void* data, size_t bytes, std::string& err);
    bool recv_raw(void* data, size_t bytes, std::string& err);
    /// Bounds every later recv_raw; zero waits forever (the default).
    void set_recv_timeout(std::chrono::milliseconds t);

    /// In-place elementwise sum across all TP ranks on `stream`. Marks `pdl_state().plain = 1` so any subsequent
    /// `launch_pdl` kernel waits for the collective to complete before reading `buf`. Throws `std::runtime_error` on error.
    void all_reduce_sum(float* buf, size_t count, cudaStream_t stream);
    void all_reduce_sum_decode(float* buf, size_t count, cudaStream_t stream);
    void all_reduce_sum_bf16(uint16_t* buf, size_t count, cudaStream_t stream);
    void all_reduce_sum_i32(int32_t* buf, size_t count, cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int tp_size_ = 1;
    int tp_rank_ = 0;
};

namespace detail {
void tp_cast_f32_to_bf16(const float* src, uint16_t* dst, size_t count, cudaStream_t stream);
void tp_cast_bf16_to_f32(const uint16_t* src, float* dst, size_t count, cudaStream_t stream);
}  // namespace detail

}  // namespace basalt::core
