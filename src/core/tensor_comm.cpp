// src/core/tensor_comm.cpp - see tensor_comm.hpp.
#include "basalt/core/tensor_comm.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace basalt::core {

TensorTpConfig TensorTpConfig::from_env() {
    TensorTpConfig c;
    if (const char* s = std::getenv("BASALT_TP_SIZE")) c.tp_size = std::atoi(s);
    if (const char* r = std::getenv("BASALT_TP_RANK")) c.tp_rank = std::atoi(r);
    if (const char* m = std::getenv("BASALT_TP_MASTER"); m && m[0]) c.master_addr = m;
    if (const char* b = std::getenv("BASALT_TP_BACKEND"); b && b[0]) c.backend = b;
    if (const char* bf = std::getenv("BASALT_TP_DECODE_BF16"); bf && bf[0]) c.decode_bf16 = bf[0] != '0';
    if (const char* t = std::getenv("BASALT_TP_CONNECT_TIMEOUT_S"); t && t[0]) c.connect_timeout_s = std::max(5, std::atoi(t));
    return c;
}

namespace {

constexpr uint32_t kHandshakeMagic = 0x42535450u;   // "BSTP"
constexpr uint32_t kHandshakeVersion = 1u;

struct Handshake {
    uint32_t magic = kHandshakeMagic;
    uint32_t version = kHandshakeVersion;
    int32_t tp_size = 0;
    int32_t tp_rank = 0;
};

#if !defined(_WIN32)
// Runtime-loaded NCCL ABI (matches <nccl.h> in NCCL 2.x).
struct NcclUniqueId {
    char internal[128];
};
using ncclComm_t = void*;
enum ncclResult_t : int { ncclSuccess = 0 };
enum ncclDataType_t : int { ncclInt32 = 2, ncclFloat32 = 7, ncclBfloat16 = 9 };
enum ncclRedOp_t : int { ncclSum = 0 };

struct NcclApi {
    void* lib = nullptr;
    ncclResult_t (*get_unique_id)(NcclUniqueId*) = nullptr;
    ncclResult_t (*comm_init_rank)(ncclComm_t*, int, NcclUniqueId, int) = nullptr;
    ncclResult_t (*comm_destroy)(ncclComm_t) = nullptr;
    ncclResult_t (*comm_abort)(ncclComm_t) = nullptr;
    ncclResult_t (*all_reduce)(const void*, void*, size_t, ncclDataType_t, ncclRedOp_t, ncclComm_t, cudaStream_t) = nullptr;
    const char* (*get_error_string)(ncclResult_t) = nullptr;

    bool load(std::string& err) {
        if (lib) return true;
        const char* names[] = {"libnccl.so.2", "libnccl.so"};
        for (const char* n : names) {
            lib = dlopen(n, RTLD_NOW | RTLD_LOCAL);
            if (lib) break;
        }
        if (!lib) {
            const char* dl = dlerror();
            err = std::string("cannot load libnccl.so.2: ") + (dl ? dl : "not found");
            return false;
        }
        auto sym = [&](auto& fn, const char* name) -> bool {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(lib, name));
            if (!fn) err = std::string("libnccl.so.2 missing symbol ") + name;
            return fn != nullptr;
        };
        return sym(get_unique_id, "ncclGetUniqueId") && sym(comm_init_rank, "ncclCommInitRank") &&
               sym(comm_destroy, "ncclCommDestroy") && sym(comm_abort, "ncclCommAbort") &&
               sym(all_reduce, "ncclAllReduce") && sym(get_error_string, "ncclGetErrorString");
    }

    const char* err_str(ncclResult_t r) const {
        return get_error_string ? get_error_string(r) : "nccl error";
    }
};

bool parse_host_port(const std::string& addr, std::string& host, int& port, std::string& err) {
    const size_t colon = addr.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= addr.size()) {
        err = "invalid BASALT_TP_MASTER '" + addr + "' (expected HOST:PORT)";
        return false;
    }
    host = addr.substr(0, colon);
    port = std::atoi(addr.c_str() + colon + 1);
    if (port <= 0 || port > 65535) {
        err = "invalid port in BASALT_TP_MASTER '" + addr + "'";
        return false;
    }
    return true;
}

void tune_socket(int fd) {
    int one = 1;
    (void) setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    (void) setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    int buf = 4 << 20;
    (void) setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
    (void) setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
}

bool write_all_fd(int fd, const void* data, size_t bytes, std::string& err) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t done = 0;
    while (done < bytes) {
#ifdef MSG_NOSIGNAL
        const ssize_t n = ::send(fd, p + done, bytes - done, MSG_NOSIGNAL);
#else
        const ssize_t n = ::write(fd, p + done, bytes - done);
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            err = std::string("TP control send failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            err = "TP control peer closed connection during send";
            return false;
        }
        done += (size_t) n;
    }
    return true;
}

bool read_all_fd(int fd, void* data, size_t bytes, std::string& err) {
    auto* p = static_cast<uint8_t*>(data);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::recv(fd, p + done, bytes - done, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = std::string("TP control recv failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            err = "TP control peer closed connection";
            return false;
        }
        done += (size_t) n;
    }
    return true;
}
#endif

}  // namespace

struct TensorComm::Impl {
    enum class Backend { None, Nccl, Tcp };
    Backend backend = Backend::None;
    int cuda_device = 0;
    int sock_fd = -1;
    bool graph_enabled = true;
    bool decode_bf16_enabled = true;
    std::mutex io_mu;

#if !defined(_WIN32)
    NcclApi nccl;
    ncclComm_t comm = nullptr;
    static constexpr size_t kDecodeBf16ScratchElems = 131072;
    uint16_t* decode_bf16_buf = nullptr;
#endif
    float* tcp_local_h = nullptr;
    float* tcp_peer_h = nullptr;
    size_t tcp_cap_floats = 0;
    bool tcp_pinned = false;

    ~Impl() { shutdown(); }

    void free_tcp_bounce() {
        if (tcp_local_h) {
            if (tcp_pinned) cudaFreeHost(tcp_local_h);
            else std::free(tcp_local_h);
            tcp_local_h = nullptr;
        }
        if (tcp_peer_h) {
            if (tcp_pinned) cudaFreeHost(tcp_peer_h);
            else std::free(tcp_peer_h);
            tcp_peer_h = nullptr;
        }
        tcp_cap_floats = 0;
        tcp_pinned = false;
    }

    void shutdown() {
#if !defined(_WIN32)
        if (comm && nccl.comm_destroy) {
            (void) nccl.comm_destroy(comm);
            comm = nullptr;
        }
        if (decode_bf16_buf) {
            cudaFree(decode_bf16_buf);
            decode_bf16_buf = nullptr;
        }
        if (sock_fd >= 0) {
            ::close(sock_fd);
            sock_fd = -1;
        }
#endif
        free_tcp_bounce();
        backend = Backend::None;
    }

    bool ensure_tcp_bounce(size_t count, std::string& err) {
        if (count <= tcp_cap_floats) return true;
        free_tcp_bounce();
        const size_t alloc_n = std::max<size_t>(count, 1ull << 20);
        const size_t bytes = alloc_n * sizeof(float);
        if (cudaHostAlloc((void**) &tcp_local_h, bytes, cudaHostAllocDefault) == cudaSuccess &&
            cudaHostAlloc((void**) &tcp_peer_h, bytes, cudaHostAllocDefault) == cudaSuccess) {
            tcp_pinned = true;
            tcp_cap_floats = alloc_n;
            return true;
        }
        (void) cudaGetLastError();
        if (tcp_local_h) { cudaFreeHost(tcp_local_h); tcp_local_h = nullptr; }
        if (tcp_peer_h) { cudaFreeHost(tcp_peer_h); tcp_peer_h = nullptr; }
        tcp_local_h = static_cast<float*>(std::malloc(bytes));
        tcp_peer_h = static_cast<float*>(std::malloc(bytes));
        if (!tcp_local_h || !tcp_peer_h) {
            std::free(tcp_local_h);
            std::free(tcp_peer_h);
            tcp_local_h = tcp_peer_h = nullptr;
            err = "cannot allocate host bounce buffers for TCP all-reduce";
            return false;
        }
        tcp_pinned = false;
        tcp_cap_floats = alloc_n;
        return true;
    }
};

TensorComm::TensorComm() : impl_(std::make_unique<Impl>()) {}
TensorComm::~TensorComm() { close(); }

void TensorComm::close() {
    if (impl_) impl_->shutdown();
    tp_size_ = 1;
    tp_rank_ = 0;
}

bool TensorComm::supports_cuda_graph() const {
    return impl_->backend == Impl::Backend::Nccl && impl_->graph_enabled;
}

bool TensorComm::decode_bf16() const { return impl_->decode_bf16_enabled; }

const char* TensorComm::backend_name() const {
    if (impl_->backend == Impl::Backend::Nccl) return "nccl";
    if (impl_->backend == Impl::Backend::Tcp) return "tcp";
    return "none";
}

bool TensorComm::init(const TensorTpConfig& cfg, int cuda_device, std::string& err) {
    close();
    if (!cfg.active()) return true;
#if defined(_WIN32)
    (void) cuda_device;
    err = "multi-process tensor parallelism is only supported on POSIX hosts";
    return false;
#else
    if (cfg.tp_size != 2 || (cfg.tp_rank != 0 && cfg.tp_rank != 1)) {
        err = "BASALT_TP_SIZE currently supports 2 ranks (rank 0 and rank 1), got size=" + std::to_string(cfg.tp_size) +
              " rank=" + std::to_string(cfg.tp_rank);
        return false;
    }
    std::string host;
    int port = 0;
    if (!parse_host_port(cfg.master_addr, host, port, err)) return false;

    impl_->cuda_device = cuda_device;
    const char* ge = std::getenv("MISTRAL5_TP_GRAPH");
    impl_->graph_enabled = !ge || ge[0] != '0';
    impl_->decode_bf16_enabled = cfg.decode_bf16;

    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (cfg.tp_rank == 0) hints.ai_flags = AI_PASSIVE;
    addrinfo* res = nullptr;
    const std::string port_s = std::to_string(port);
    const char* bind_host = (cfg.tp_rank == 0 && (host == "0.0.0.0" || host.empty())) ? nullptr : host.c_str();
    if (int rc = ::getaddrinfo(bind_host, port_s.c_str(), &hints, &res); rc != 0 || !res) {
        err = std::string("getaddrinfo(") + cfg.master_addr + "): " + gai_strerror(rc);
        return false;
    }
    struct AddrFree {
        addrinfo* p;
        ~AddrFree() { if (p) ::freeaddrinfo(p); }
    } af{res};

    if (cfg.tp_rank == 0) {
        const int lfd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
        if (lfd < 0) {
            err = std::string("TP master socket() failed: ") + std::strerror(errno);
            return false;
        }
        int one = 1;
        (void) setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#ifdef SO_REUSEPORT
        (void) setsockopt(lfd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
#endif
        if (::bind(lfd, res->ai_addr, res->ai_addrlen) != 0) {
            err = "TP master bind(" + cfg.master_addr + ") failed: " + std::strerror(errno);
            ::close(lfd);
            return false;
        }
        if (::listen(lfd, 4) != 0) {
            err = "TP master listen(" + cfg.master_addr + ") failed: " + std::strerror(errno);
            ::close(lfd);
            return false;
        }
        basalt::log::info("basalt tp", "rank 0 waiting for rank 1 on %s (timeout %ds)", cfg.master_addr.c_str(),
                          cfg.connect_timeout_s);
        pollfd pfd{lfd, POLLIN, 0};
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(cfg.connect_timeout_s);
        int cfd = -1;
        for (;;) {
            const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
            if (left.count() <= 0) {
                ::close(lfd);
                err = "timed out waiting for TP worker rank 1 on " + cfg.master_addr;
                return false;
            }
            const int pr = ::poll(&pfd, 1, (int) std::min<int64_t>(left.count(), 1000));
            if (pr < 0 && errno == EINTR) continue;
            if (pr < 0) {
                err = std::string("TP master poll() failed: ") + std::strerror(errno);
                ::close(lfd);
                return false;
            }
            if (pr > 0) {
                cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd < 0 && errno == EINTR) continue;
                break;
            }
        }
        ::close(lfd);
        if (cfd < 0) {
            err = std::string("TP master accept() failed: ") + std::strerror(errno);
            return false;
        }
        tune_socket(cfd);
        impl_->sock_fd = cfd;
    } else {
        basalt::log::info("basalt tp", "rank 1 connecting to master %s (timeout %ds)", cfg.master_addr.c_str(),
                          cfg.connect_timeout_s);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(cfg.connect_timeout_s);
        int cfd = -1;
        for (;;) {
            cfd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
            if (cfd < 0) {
                err = std::string("TP worker socket() failed: ") + std::strerror(errno);
                return false;
            }
            if (::connect(cfd, res->ai_addr, res->ai_addrlen) == 0) break;
            const int saved = errno;
            ::close(cfd);
            cfd = -1;
            if (std::chrono::steady_clock::now() >= deadline) {
                err = "TP worker connect(" + cfg.master_addr + ") timed out: " + std::strerror(saved);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        tune_socket(cfd);
        impl_->sock_fd = cfd;
    }

    Handshake mine{kHandshakeMagic, kHandshakeVersion, cfg.tp_size, cfg.tp_rank}, peer{};
    if (!write_all_fd(impl_->sock_fd, &mine, sizeof(mine), err) ||
        !read_all_fd(impl_->sock_fd, &peer, sizeof(peer), err)) {
        close();
        return false;
    }
    if (peer.magic != kHandshakeMagic || peer.version != kHandshakeVersion || peer.tp_size != cfg.tp_size ||
        peer.tp_rank != (1 - cfg.tp_rank)) {
        err = "TP handshake mismatch with peer";
        close();
        return false;
    }

    if (cfg.backend == "tcp") {
        impl_->backend = Impl::Backend::Tcp;
        if (!impl_->ensure_tcp_bounce(1ull << 20, err)) {
            close();
            return false;
        }
        tp_size_ = cfg.tp_size;
        tp_rank_ = cfg.tp_rank;
        basalt::log::info("basalt tp", "initialized TP=%d rank=%d backend=tcp (control=%s)", tp_size_, tp_rank_,
                          cfg.master_addr.c_str());
        return true;
    }

    if (cfg.backend != "nccl") {
        err = "unknown BASALT_TP_BACKEND '" + cfg.backend + "' (expected 'nccl' or 'tcp')";
        close();
        return false;
    }
    if (!impl_->nccl.load(err)) {
        close();
        return false;
    }
    if (cudaSetDevice(cuda_device) != cudaSuccess) {
        err = "cudaSetDevice failed before ncclCommInitRank";
        close();
        return false;
    }
    NcclUniqueId uid{};
    if (cfg.tp_rank == 0) {
        const ncclResult_t r = impl_->nccl.get_unique_id(&uid);
        if (r != ncclSuccess) {
            err = std::string("ncclGetUniqueId: ") + impl_->nccl.err_str(r);
            close();
            return false;
        }
        if (!write_all_fd(impl_->sock_fd, &uid, sizeof(uid), err)) {
            close();
            return false;
        }
    } else {
        if (!read_all_fd(impl_->sock_fd, &uid, sizeof(uid), err)) {
            close();
            return false;
        }
    }
    const ncclResult_t r = impl_->nccl.comm_init_rank(&impl_->comm, cfg.tp_size, uid, cfg.tp_rank);
    if (r != ncclSuccess) {
        err = std::string("ncclCommInitRank: ") + impl_->nccl.err_str(r);
        close();
        return false;
    }
    impl_->backend = Impl::Backend::Nccl;
    if (impl_->decode_bf16_enabled) {
        if (cudaMalloc((void**) &impl_->decode_bf16_buf, Impl::kDecodeBf16ScratchElems * sizeof(uint16_t)) != cudaSuccess) {
            err = "TP decode_bf16 scratch cudaMalloc failed";
            close();
            return false;
        }
    }
    tp_size_ = cfg.tp_size;
    tp_rank_ = cfg.tp_rank;

    // Warm up and verify the RDMA / collective ring right away.
    float* d_probe = nullptr;
    const float h_in[4] = {1.0f, 2.0f, 3.0f, (float) (cfg.tp_rank + 1)};
    float h_out[4] = {};
    if (cudaMalloc((void**) &d_probe, sizeof(h_in)) != cudaSuccess ||
        cudaMemcpy(d_probe, h_in, sizeof(h_in), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (d_probe) cudaFree(d_probe);
        err = "TP warmup cudaMalloc/cudaMemcpy failed";
        close();
        return false;
    }
    try {
        all_reduce_sum(d_probe, 4, nullptr);
    } catch (const std::exception& e) {
        cudaFree(d_probe);
        err = std::string("TP warmup all_reduce failed: ") + e.what();
        close();
        return false;
    }
    const bool ok = cudaDeviceSynchronize() == cudaSuccess &&
                    cudaMemcpy(h_out, d_probe, sizeof(h_out), cudaMemcpyDeviceToHost) == cudaSuccess &&
                    h_out[0] == 2.0f && h_out[1] == 4.0f && h_out[2] == 6.0f && h_out[3] == 3.0f;
    cudaFree(d_probe);
    if (!ok) {
        err = "TP warmup verification failed (unexpected reduced sum)";
        close();
        return false;
    }
    basalt::log::info("basalt tp", "initialized TP=%d rank=%d backend=nccl (control=%s, graph=%d, decode_bf16=%d)",
                      tp_size_, tp_rank_, cfg.master_addr.c_str(), (int) impl_->graph_enabled,
                      (int) impl_->decode_bf16_enabled);
    return true;
#endif
}

bool TensorComm::send_raw(const void* data, size_t bytes, std::string& err) {
#if defined(_WIN32)
    (void) data; (void) bytes;
    err = "unsupported platform";
    return false;
#else
    if (impl_->sock_fd < 0) {
        err = "TP control socket is closed";
        return false;
    }
    return write_all_fd(impl_->sock_fd, data, bytes, err);
#endif
}

bool TensorComm::recv_raw(void* data, size_t bytes, std::string& err) {
#if defined(_WIN32)
    (void) data; (void) bytes;
    err = "unsupported platform";
    return false;
#else
    if (impl_->sock_fd < 0) {
        err = "TP control socket is closed";
        return false;
    }
    return read_all_fd(impl_->sock_fd, data, bytes, err);
#endif
}

void TensorComm::set_recv_timeout(std::chrono::milliseconds t) {
#if defined(_WIN32)
    (void) t;
#else
    if (impl_->sock_fd < 0) return;
    timeval tv{};
    tv.tv_sec = (decltype(tv.tv_sec)) (t.count() / 1000);
    tv.tv_usec = (decltype(tv.tv_usec)) (t.count() % 1000 * 1000);
    (void) setsockopt(impl_->sock_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
}

void TensorComm::all_reduce_sum(float* buf, size_t count, cudaStream_t stream) {
    if (tp_size_ <= 1 || count == 0) return;
#if !defined(_WIN32)
    if (impl_->backend == Impl::Backend::Nccl) {
        const ncclResult_t r = impl_->nccl.all_reduce(buf, buf, count, ncclFloat32, ncclSum, impl_->comm, stream);
        kernels::pdl_state().plain = 1;
        if (r != ncclSuccess)
            throw std::runtime_error(std::string("ncclAllReduce failed: ") + impl_->nccl.err_str(r));
        return;
    }
    if (impl_->backend == Impl::Backend::Tcp) {
        std::string err;
        if (!impl_->ensure_tcp_bounce(count, err)) throw std::runtime_error(err);
        if (const cudaError_t e1 = cudaMemcpyAsync(impl_->tcp_local_h, buf, count * sizeof(float), cudaMemcpyDeviceToHost, stream);
            e1 != cudaSuccess)
            throw std::runtime_error(std::string("TP TCP all-reduce D2H memcpy failed (count=") + std::to_string(count) +
                                     ", pinned=" + std::to_string((int) impl_->tcp_pinned) + "): " + cudaGetErrorString(e1));
        if (const cudaError_t e2 = cudaStreamSynchronize(stream); e2 != cudaSuccess)
            throw std::runtime_error(std::string("TP TCP all-reduce D2H sync failed (count=") + std::to_string(count) +
                                     "): " + cudaGetErrorString(e2));
        const size_t bytes = count * sizeof(float);
        bool io_ok = false;
        if (tp_rank_ == 0) {
            io_ok = write_all_fd(impl_->sock_fd, impl_->tcp_local_h, bytes, err) &&
                    read_all_fd(impl_->sock_fd, impl_->tcp_peer_h, bytes, err);
        } else {
            io_ok = read_all_fd(impl_->sock_fd, impl_->tcp_peer_h, bytes, err) &&
                    write_all_fd(impl_->sock_fd, impl_->tcp_local_h, bytes, err);
        }
        if (!io_ok) throw std::runtime_error("TP TCP all-reduce socket exchange: " + err);
        for (size_t i = 0; i < count; ++i) impl_->tcp_local_h[i] += impl_->tcp_peer_h[i];
        if (cudaMemcpyAsync(buf, impl_->tcp_local_h, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess)
            throw std::runtime_error("TP TCP all-reduce H2D failed");
        kernels::pdl_state().plain = 1;
        return;
    }
#endif
    throw std::runtime_error("TensorComm::all_reduce_sum called on uninitialized communicator");
}

void TensorComm::all_reduce_sum_decode(float* buf, size_t count, cudaStream_t stream) {
    if (tp_size_ <= 1 || count == 0) return;
#if !defined(_WIN32)
    if (impl_->backend == Impl::Backend::Nccl && impl_->decode_bf16_enabled && impl_->decode_bf16_buf &&
        count <= Impl::kDecodeBf16ScratchElems) {
        detail::tp_cast_f32_to_bf16(buf, impl_->decode_bf16_buf, count, stream);
        const ncclResult_t r =
            impl_->nccl.all_reduce(impl_->decode_bf16_buf, impl_->decode_bf16_buf, count, ncclBfloat16, ncclSum, impl_->comm, stream);
        kernels::pdl_state().plain = 1;
        if (r != ncclSuccess)
            throw std::runtime_error(std::string("ncclAllReduce(decode_bf16) failed: ") + impl_->nccl.err_str(r));
        detail::tp_cast_bf16_to_f32(impl_->decode_bf16_buf, buf, count, stream);
        return;
    }
#endif
    all_reduce_sum(buf, count, stream);
}

void TensorComm::all_reduce_sum_bf16(uint16_t* buf, size_t count, cudaStream_t stream) {
    if (tp_size_ <= 1 || count == 0) return;
#if !defined(_WIN32)
    if (impl_->backend == Impl::Backend::Nccl) {
        const ncclResult_t r = impl_->nccl.all_reduce(buf, buf, count, ncclBfloat16, ncclSum, impl_->comm, stream);
        kernels::pdl_state().plain = 1;
        if (r != ncclSuccess)
            throw std::runtime_error(std::string("ncclAllReduce(bf16) failed: ") + impl_->nccl.err_str(r));
        return;
    }
    if (impl_->backend == Impl::Backend::Tcp) {
        std::string err;
        if (!impl_->ensure_tcp_bounce(count, err)) throw std::runtime_error(err);
        auto* local_u16 = reinterpret_cast<uint16_t*>(impl_->tcp_local_h);
        auto* peer_u16 = reinterpret_cast<uint16_t*>(impl_->tcp_peer_h);
        const size_t bytes = count * sizeof(uint16_t);
        if (const cudaError_t e1 = cudaMemcpyAsync(local_u16, buf, bytes, cudaMemcpyDeviceToHost, stream); e1 != cudaSuccess)
            throw std::runtime_error(std::string("TP TCP bf16 all-reduce D2H memcpy failed: ") + cudaGetErrorString(e1));
        if (const cudaError_t e2 = cudaStreamSynchronize(stream); e2 != cudaSuccess)
            throw std::runtime_error(std::string("TP TCP bf16 all-reduce D2H sync failed: ") + cudaGetErrorString(e2));
        bool io_ok = false;
        if (tp_rank_ == 0) {
            io_ok = write_all_fd(impl_->sock_fd, local_u16, bytes, err) &&
                    read_all_fd(impl_->sock_fd, peer_u16, bytes, err);
        } else {
            io_ok = read_all_fd(impl_->sock_fd, peer_u16, bytes, err) &&
                    write_all_fd(impl_->sock_fd, local_u16, bytes, err);
        }
        if (!io_ok) throw std::runtime_error("TP TCP bf16 all-reduce socket exchange: " + err);
        const auto bf16_to_f32 = [](uint16_t b) -> float {
            const uint32_t u = (uint32_t) b << 16;
            float f = 0.0f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };
        const auto f32_to_bf16_rn = [](float f) -> uint16_t {
            uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(bits));
            if (((bits >> 23) & 0xffu) == 0xffu && (bits & 0x7fffffu) != 0u)
                return (uint16_t) ((bits >> 16) | 0x0040u);
            bits += 0x7fffu + ((bits >> 16) & 1u);
            return (uint16_t) (bits >> 16);
        };
        for (size_t i = 0; i < count; ++i)
            local_u16[i] = f32_to_bf16_rn(bf16_to_f32(local_u16[i]) + bf16_to_f32(peer_u16[i]));
        if (cudaMemcpyAsync(buf, local_u16, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess)
            throw std::runtime_error("TP TCP bf16 all-reduce H2D failed");
        kernels::pdl_state().plain = 1;
        return;
    }
#endif
    throw std::runtime_error("TensorComm::all_reduce_sum_bf16 called on uninitialized communicator");
}

void TensorComm::all_reduce_sum_i32(int32_t* buf, size_t count, cudaStream_t stream) {
    if (tp_size_ <= 1 || count == 0) return;
#if !defined(_WIN32)
    if (impl_->backend == Impl::Backend::Nccl) {
        const ncclResult_t r = impl_->nccl.all_reduce(buf, buf, count, ncclInt32, ncclSum, impl_->comm, stream);
        kernels::pdl_state().plain = 1;
        if (r != ncclSuccess)
            throw std::runtime_error(std::string("ncclAllReduce(i32) failed: ") + impl_->nccl.err_str(r));
        return;
    }
    if (impl_->backend == Impl::Backend::Tcp) {
        std::string err;
        if (!impl_->ensure_tcp_bounce(count, err)) throw std::runtime_error(err);
        auto* local_i32 = reinterpret_cast<int32_t*>(impl_->tcp_local_h);
        auto* peer_i32 = reinterpret_cast<int32_t*>(impl_->tcp_peer_h);
        const size_t bytes = count * sizeof(int32_t);
        if (const cudaError_t e1 = cudaMemcpyAsync(local_i32, buf, bytes, cudaMemcpyDeviceToHost, stream); e1 != cudaSuccess)
            throw std::runtime_error(std::string("TP TCP i32 all-reduce D2H memcpy failed: ") + cudaGetErrorString(e1));
        if (const cudaError_t e2 = cudaStreamSynchronize(stream); e2 != cudaSuccess)
            throw std::runtime_error(std::string("TP TCP i32 all-reduce D2H sync failed: ") + cudaGetErrorString(e2));
        bool io_ok = false;
        if (tp_rank_ == 0) {
            io_ok = write_all_fd(impl_->sock_fd, local_i32, bytes, err) &&
                    read_all_fd(impl_->sock_fd, peer_i32, bytes, err);
        } else {
            io_ok = read_all_fd(impl_->sock_fd, peer_i32, bytes, err) &&
                    write_all_fd(impl_->sock_fd, local_i32, bytes, err);
        }
        if (!io_ok) throw std::runtime_error("TP TCP i32 all-reduce socket exchange: " + err);
        for (size_t i = 0; i < count; ++i) local_i32[i] += peer_i32[i];
        if (cudaMemcpyAsync(buf, local_i32, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess)
            throw std::runtime_error("TP TCP i32 all-reduce H2D failed");
        kernels::pdl_state().plain = 1;
        return;
    }
#endif
    throw std::runtime_error("TensorComm::all_reduce_sum_i32 called on uninitialized communicator");
}

}  // namespace basalt::core
