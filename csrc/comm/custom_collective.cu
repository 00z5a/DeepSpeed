// SPDX-License-Identifier: Apache-2.0
// DeepSpeed Team

// Latency-optimized inference all-reduce for small messages on P2P-capable
// GPU groups (2..CAR_MAX_WORLD ranks on one host). Fills the deepspeed.comm.inference_all_reduce
// hook the same way the CPU backend fills it with shm+AVX: the op stays accelerator-owned and every
// backend can walk the same route.
//
// Stream-ordered 5-kernel protocol (graph-capturable, correctness by kernel
// boundaries instead of a grid-wide barrier):
//   k0 seq_d[0]++                       replay-safe sequence number
//   k1 copy input -> my IPC buf[p]      (all copies complete at boundary)
//   k2 system fence; my flag[p] = seq
//   k3 spin until every peer flag[p] >= seq (one thread per peer)
//   k4 out[i] = sum over ranks r of buf_r[p][i] (own term read from in)
// Double buffering (p = seq & 1) lets call N+1 publish while call N reduces.

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <pybind11/pytypes.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <algorithm>
#include <string>
#include <vector>

#define CAR_MAX_BYTES (4 * 1024 * 1024)
#define CAR_MAX_WORLD 8
#define CAR_THREADS 256

namespace {

// Passed to the kernels by value; indexed by group rank.
struct CarPeers {
    char* base[CAR_MAX_WORLD];  // base[rank] is our own buffer
    int world;
    int rank;
};

struct CarState {
    bool ready = false;
    int world = 0;
    int dev = 0;                       // our CUDA device ordinal (recorded at create_buffers)
    int peer_dev[CAR_MAX_WORLD] = {};  // each rank's GPU ordinal in our enumeration (from connect)
    char* my_base = nullptr;           // cudaMalloc'd: [flag0|flag1|pad][buf0][buf1]
    CarPeers peers = {};               // filled by connect
    int* seq_d = nullptr;
    char* own_base = nullptr;  // our cudaMalloc (never freed; process exit)
    int* own_seq = nullptr;
};
CarState g_state;

constexpr size_t kFlagOff0 = 0;
constexpr size_t kFlagOff1 = 4;
constexpr size_t kBufBase = 256;
constexpr size_t kBufStride = CAR_MAX_BYTES;
constexpr size_t kTotalBytes = kBufBase + 2 * kBufStride;

#define CUDA_CHECK(expr) \
    TORCH_CHECK((expr) == cudaSuccess, "CUDA: ", cudaGetErrorString(cudaGetLastError()))

__global__ void seq_bump_kernel(int* seq_d) { *seq_d = *seq_d + 1; }

__global__ void copy_kernel(const char* __restrict__ in,
                            char* __restrict__ my_base,
                            const int* __restrict__ seq_d,
                            size_t nbytes)
{
    const int parity = (*seq_d) & 1;
    char* dst = my_base + kBufBase + (size_t)parity * kBufStride;
    // contiguous does not imply 16B alignment (e.g. a sliced view); the
    // vectorized path is only legal when the source pointer is aligned
    const bool aligned = (reinterpret_cast<uintptr_t>(in) & 15) == 0;
    if (aligned) {
        const size_t vec = nbytes / 16;
        const uint4* in4 = (const uint4*)in;
        uint4* dst4 = (uint4*)dst;
        for (size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x; v < vec;
             v += (size_t)gridDim.x * blockDim.x)
            dst4[v] = in4[v];
        for (size_t b = vec * 16 + (size_t)blockIdx.x * blockDim.x + threadIdx.x; b < nbytes;
             b += (size_t)gridDim.x * blockDim.x)
            dst[b] = in[b];
    } else {
        for (size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x; b < nbytes;
             b += (size_t)gridDim.x * blockDim.x)
            dst[b] = in[b];
    }
}

__global__ void flag_kernel(char* __restrict__ my_base, const int* __restrict__ seq_d)
{
    const int seq = *seq_d;
    const int parity = seq & 1;
    __threadfence_system();
    *(volatile int*)(my_base + (parity ? kFlagOff1 : kFlagOff0)) = seq;
}

__global__ void wait_kernel(CarPeers peers, const int* __restrict__ seq_d)
{
    const int seq = *seq_d;
    const int parity = seq & 1;
    const int r = threadIdx.x;  // blockDim.x == world: one thread polls each rank
    if (r != peers.rank) {
        volatile const int* pflag =
            (volatile const int*)(peers.base[r] + (parity ? kFlagOff1 : kFlagOff0));
        while (*pflag < seq) {}
    }
    __syncthreads();
    __threadfence_system();
}

__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ void store(__nv_bfloat16* out, float v) { *out = __float2bfloat16(v); }
__device__ __forceinline__ void store(__half* out, float v) { *out = __float2half(v); }
__device__ __forceinline__ void store(float* out, float v) { *out = v; }

// Every rank adds in ascending group-rank order and rounds once, so all replicas get the same
// bits (TP ranks sample from them). WORLD is a template argument to keep the inner loop unrolled.
template <typename T, int WORLD>
__global__ void reduce_kernel(const char* __restrict__ in,
                              char* __restrict__ out,
                              CarPeers peers,
                              const int* __restrict__ seq_d,
                              size_t numel)
{
    const size_t buf_off = kBufBase + (size_t)((*seq_d) & 1) * kBufStride;
    const T* src[WORLD];
    for (int r = 0; r < WORLD; r++)
        src[r] = (const T*)(r == peers.rank ? in : peers.base[r] + buf_off);
    T* pout = (T*)out;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel;
         i += (size_t)gridDim.x * blockDim.x) {
        float sum = to_float(src[0][i]);
        for (int r = 1; r < WORLD; r++) sum += to_float(src[r][i]);
        store(pout + i, sum);
    }
}

// Picks the reduce_kernel instantiation matching the connected group size.
template <typename T, int WORLD = 2>
void launch_reduce(char* data, size_t numel, int blocks, cudaStream_t stream)
{
    if (g_state.world == WORLD)
        reduce_kernel<T, WORLD>
            <<<blocks, CAR_THREADS, 0, stream>>>(data, data, g_state.peers, g_state.seq_d, numel);
    else if constexpr (WORLD < CAR_MAX_WORLD)
        launch_reduce<T, WORLD + 1>(data, numel, blocks, stream);
}

}  // namespace

py::bytes car_create_buffers()
{
    // Pure CUDA IPC (vLLM-style): our own cudaMalloc + GetMemHandle, no
    // torch allocator wrappers in the exchange path.
    TORCH_CHECK(!g_state.ready, "custom AR already initialized");
    void* buf = nullptr;
    int* seq = nullptr;
    CUDA_CHECK(cudaMalloc(&buf, kTotalBytes));
    CUDA_CHECK(cudaMalloc((void**)&seq, sizeof(int)));
    CUDA_CHECK(cudaMemset(buf, 0, kTotalBytes));
    CUDA_CHECK(cudaMemset(seq, 0, sizeof(int)));
    cudaIpcMemHandle_t h;
    CUDA_CHECK(cudaIpcGetMemHandle(&h, buf));
    CUDA_CHECK(cudaGetDevice(&g_state.dev));
    g_state.my_base = (char*)buf;
    g_state.own_base = (char*)buf;
    g_state.own_seq = seq;
    g_state.seq_d = seq;
    g_state.ready = true;
    return py::bytes((const char*)&h, sizeof(h));  // raw handle, not utf-8
}

void car_connect(const std::vector<std::string>& handles,
                 const std::vector<int64_t>& devs,
                 int64_t rank)
{
    TORCH_CHECK(g_state.ready, "call car_create_buffers first");
    const int world = (int)handles.size();
    TORCH_CHECK(world >= 2 && world <= CAR_MAX_WORLD && devs.size() == handles.size(),
                "custom AR serves 2..",
                CAR_MAX_WORLD,
                " ranks, got ",
                world);
    CarPeers peers = {};
    peers.world = world;
    peers.rank = (int)rank;
    for (int r = 0; r < world; r++) {
        g_state.peer_dev[r] = (int)devs[r];
        if (r == rank) {
            peers.base[r] = g_state.my_base;
            continue;
        }
        TORCH_CHECK(handles[r].size() >= sizeof(cudaIpcMemHandle_t), "short IPC handle");
        cudaIpcMemHandle_t h;
        memcpy(&h, handles[r].data(), sizeof(h));
        void* mapped = nullptr;
        // Open on THIS device's context so our kernels can dereference the
        // mapping over P2P; the lazy flag enables peer access on first touch.
        cudaError_t err = cudaIpcOpenMemHandle(&mapped, h, cudaIpcMemLazyEnablePeerAccess);
        TORCH_CHECK(err == cudaSuccess, "cudaIpcOpenMemHandle failed: ", cudaGetErrorString(err));
        peers.base[r] = (char*)mapped;
    }
    g_state.peers = peers;
    g_state.world = world;
}

bool car_api_probe()
{
    // Stage 1+2 of the link probe, run before any kernel dereferences the peer
    // mapping: on fabrics where cudaIpcOpenMemHandle produced a mapping that was
    // never populated, the first SM-side access faults with Xid 31 and kills the
    // CUDA context unrecoverably. The copy engine walks the same page tables, so
    // the broken mapping fails here too -- but as a recoverable API error.
    TORCH_CHECK(g_state.ready && g_state.world > 0, "custom AR not connected");
    const CarPeers& peers = g_state.peers;
    const int64_t magic = 0x5A5A5A5A5A5A5A5ALL;
    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto token = torch::full({1}, magic, opts);
    auto verify = torch::zeros({CAR_MAX_WORLD}, opts);
    auto stream = at::cuda::getCurrentCUDAStream();
    // All ranks probe at once, so each one uses its own 8-byte slot in a peer's buffer.
    const size_t slot = kBufBase + (size_t)peers.rank * sizeof(int64_t);
    for (int r = 0; r < peers.world; r++) {
        if (r == peers.rank) continue;
        // Explicit enable: without it cudaMemcpyPeerAsync may silently fall back to a
        // host-staged bounce copy, which would "pass" without proving direct P2P.
        cudaError_t err = cudaDeviceEnablePeerAccess(g_state.peer_dev[r], 0);
        if (err != cudaSuccess) {
            cudaGetLastError();  // "already enabled" must not surface at a later launch check
            if (err != cudaErrorPeerAccessAlreadyEnabled) return false;
        }
        // write direction: our token -> peer's buffer
        err = cudaMemcpyPeerAsync(peers.base[r] + slot,
                                  g_state.peer_dev[r],
                                  token.data_ptr(),
                                  g_state.dev,
                                  sizeof(int64_t),
                                  stream.stream());
        if (err != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        // read direction: peer's buffer -> local verify
        err = cudaMemcpyPeerAsync(verify.data_ptr<int64_t>() + r,
                                  g_state.dev,
                                  peers.base[r] + slot,
                                  g_state.peer_dev[r],
                                  sizeof(int64_t),
                                  stream.stream());
        if (err != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    if (cudaStreamSynchronize(stream.stream()) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    auto got = verify.cpu();
    for (int r = 0; r < peers.world; r++)
        if (r != peers.rank && got[r].item<int64_t>() != magic) return false;
    return true;
}

__global__ void handshake_kernel(CarPeers peers, int* __restrict__ seq_d, int* __restrict__ result)
{
    __shared__ int verdict;
    const int seq = *seq_d + 1;  // handshake rides the next sequence number
    *seq_d = seq;
    const int parity = seq & 1;
    const int magic = 0x5A5A5A5A ^ seq;  // differs from the token api_probe left in the buffers
    const size_t flag_off = parity ? kFlagOff1 : kFlagOff0;
    const size_t buf_off = kBufBase + (size_t)parity * kBufStride;
    if (threadIdx.x == 0) {
        *(int*)(peers.base[peers.rank] + buf_off) = magic;
        __threadfence_system();
        *(volatile int*)(peers.base[peers.rank] + flag_off) = seq;
        verdict = 1;
    }
    __syncthreads();
    const int r = threadIdx.x;  // one thread checks each peer
    if (r < peers.world && r != peers.rank) {
        volatile const int* pflag = (volatile const int*)(peers.base[r] + flag_off);
        long long spins = 0;
        while (*pflag < seq && spins < 20000000LL) spins++;  // bounded; PCIe reads are ~100ns each
        if (*pflag < seq) {
            verdict = -1;  // peer flag never became visible
        } else {
            __threadfence_system();
            if (*(volatile const int*)(peers.base[r] + buf_off) != magic)
                verdict = -2;  // flag ok, data?
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) *result = verdict;
}

bool car_handshake()
{
    TORCH_CHECK(g_state.ready && g_state.world > 0, "custom AR not connected");
    auto result = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt).device(torch::kCUDA));
    auto stream = at::cuda::getCurrentCUDAStream();
    handshake_kernel<<<1, 32, 0, stream.stream()>>>(
        g_state.peers, g_state.seq_d, (int*)result.data_ptr());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // all ranks must publish before any inspects — a plain NCCL-free
    // sync is impossible, so the caller synchronizes the stream first
    cudaStreamSynchronize(stream.stream());
    return result.cpu().item<int>() == 1;
}

bool car_ready(int64_t world)
{
    return g_state.ready && g_state.world >= 2 && g_state.world == world;
}

// Each rank reads world - 1 payloads from its peers: the ceiling shrinks with the group so that
// this traffic never exceeds what the two-rank path moves.
int64_t car_max_bytes() { return CAR_MAX_BYTES / std::max(g_state.world - 1, 1); }

torch::Tensor car_all_reduce(torch::Tensor t)
{
    TORCH_CHECK(g_state.ready && g_state.world > 0, "custom AR not connected");
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "contiguous CUDA tensor required");
    if (t.numel() == 0) return t;  // empty payload: a no-op, not a zero-block launch
    const size_t nbytes = (size_t)t.numel() * t.element_size();
    TORCH_CHECK(nbytes <= CAR_MAX_BYTES, "message exceeds custom AR buffer");
    auto stream = at::cuda::getCurrentCUDAStream();
    const int cblocks = (int)((nbytes / 16 + CAR_THREADS - 1) / CAR_THREADS) + 1;
    const int rblocks = (int)((t.numel() + CAR_THREADS - 1) / CAR_THREADS);
    seq_bump_kernel<<<1, 1, 0, stream.stream()>>>(g_state.seq_d);
    copy_kernel<<<cblocks, CAR_THREADS, 0, stream.stream()>>>(
        (const char*)t.data_ptr(), g_state.my_base, g_state.seq_d, nbytes);
    flag_kernel<<<1, 1, 0, stream.stream()>>>(g_state.my_base, g_state.seq_d);
    wait_kernel<<<1, g_state.world, 0, stream.stream()>>>(g_state.peers, g_state.seq_d);
    char* data = (char*)t.data_ptr();
    const size_t numel = (size_t)t.numel();
    if (t.scalar_type() == at::kBFloat16) {
        launch_reduce<__nv_bfloat16>(data, numel, rblocks, stream.stream());
    } else if (t.scalar_type() == at::kHalf) {
        launch_reduce<__half>(data, numel, rblocks, stream.stream());
    } else if (t.scalar_type() == at::kFloat) {
        launch_reduce<float>(data, numel, rblocks, stream.stream());
    } else {
        TORCH_CHECK(false, "unsupported dtype for custom AR");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return t;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("create_buffers", &car_create_buffers, "allocate IPC buffers, return handle bytes");
    m.def("connect", &car_connect, "map every peer's buffer from the group's CUDA IPC handles");
    m.def("api_probe", &car_api_probe, "copy-engine probe: is the peer mapping usable at all");
    m.def("handshake", &car_handshake, "bounded probe: is the peer flag visible over this fabric");
    m.def("ready", &car_ready, "is the custom path usable");
    m.def("max_bytes", &car_max_bytes, "max message size");
    m.def("all_reduce", &car_all_reduce, "one-shot P2P all-reduce (in place)");
}
