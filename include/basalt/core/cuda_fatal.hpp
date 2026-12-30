// include/basalt/core/cuda_fatal.hpp - detect unrecoverable sticky CUDA context faults (e.g. Xid 31 / illegal address)
// and mark gpu_left_running() so process exit bypasses CUDA/NCCL destructors that would otherwise deadlock forever.
#pragma once

#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>
#include <string>

namespace basalt::core {

inline bool is_sticky_cuda_error(cudaError_t e) {
    switch (e) {
        case cudaErrorIllegalAddress:
        case cudaErrorLaunchFailure:
        case cudaErrorLaunchTimeout:
        case cudaErrorMisalignedAddress:
        case cudaErrorInvalidAddressSpace:
        case cudaErrorInvalidPc:
        case cudaErrorIllegalInstruction:
        case cudaErrorHardwareStackError:
        case cudaErrorECCUncorrectable:
        case cudaErrorContextIsDestroyed:
        case cudaErrorDevicesUnavailable:
            return true;
        default:
            return false;
    }
}

inline bool note_sticky_cuda_error(cudaError_t e, const char* where = nullptr) {
    if (!is_sticky_cuda_error(e)) return false;
    if (!gpu_left_running().exchange(true, std::memory_order_acq_rel)) {
        basalt::log::error("basalt cuda", "unrecoverable sticky CUDA context fault%s%s: %s (%d)",
                           where ? " in " : "", where ? where : "", cudaGetErrorString(e), (int) e);
    }
    return true;
}

inline void abort_if_sticky_cuda(const char* where = nullptr) {
    (void) note_sticky_cuda_error(cudaPeekAtLastError(), where);
    if (gpu_left_running().load(std::memory_order_acquire)) {
        basalt::log::error("basalt cuda", "ending immediately without CUDA teardown%s%s",
                           where ? " (" : "", where ? (std::string(where) + ")").c_str() : "");
        end_engine(1);
    }
}

}  // namespace basalt::core
