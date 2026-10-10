// dsv41_msar: small-message all-reduce for the four-node Strix Halo TP4 deployment.
//
// Two-shot (reduce-scatter, then all-gather) over MSCCL++ PortChannels. The staging buffers are hipHostMalloc'd
// (UMA) so that plain ibv_reg_mr works on them (hipMalloc memory cannot be registered on this stack). One block of 1024
// threads:
//   1. copy the three peer slices of the input into the registered staging buffer; thread 0 posts one RDMA write + flag
//      per peer through the proxy FIFO (the CPU proxy thread turns those into verbs work requests),
//   2. a wave other than the poster waits for the three peer flags, then every thread reduces its share of the own
//      slice in fixed rank order in fp32 (identical bits on every rank), writing the result both to the output tensor
//      and to the registered staging buffer,
//   3. thread 0 posts the all-gather writes; the same wave waits for the peers' slices; all threads copy them out.
// The kernel only reads/writes device-visible memory and the FIFO, so it can be captured in a HIP graph. The poster
// and the waiters are deliberately in different waves: inside one wave the compiler may run the waiters' spin loop
// before the poster's block and the all-gather then deadlocks (measured on gfx1151).
//
// Plain C ABI for ctypes:
//   void* msar_create(rank, nranks, "ifname:ip:port", device, ib_device_index, gid_index, max_bytes, timeout_s)
//   int   msar_allreduce(handle, hipStream_t, in, out, bytes, dtype /*0 bf16, 1 f32*/)
//   void  msar_destroy(handle)
// bytes must be a multiple of nranks*16 and at most max_bytes. in == out is allowed.
#include <hip/hip_runtime.h>
#include <dirent.h>
#include <unistd.h>

#include <cmath>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mscclpp/core.hpp>
#include <mscclpp/env.hpp>
#include <dlfcn.h>
#include <mscclpp/gpu_utils.hpp>
#include <mscclpp/port_channel.hpp>
#include <mscclpp/port_channel_device.hpp>
#include <set>
#include <string>
#include <vector>

namespace {

constexpr int kMaxPeers = 3;
constexpr int kThreads = 1024;

__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

struct Args {
  mscclpp::PortChannelDeviceHandle* ch;  // one per peer, ascending rank without self
  const char* in;
  char* out;
  char* stageIn;    // registered host memory, source of the reduce-scatter writes
  char* stageOut;   // registered host memory, source and destination of the all-gather writes
  const char* scratch;  // registered host memory, destination of the peers' reduce-scatter writes ([nranks][slice])
  size_t bytes;
  int rank, nranks, npeers, dtypeF32;
  mscclpp::MemoryId localIn, localOut;
  mscclpp::MemoryId remoteScratch[kMaxPeers], remoteOut[kMaxPeers];
  int peerRank[kMaxPeers];
};

__global__ void __launch_bounds__(kThreads) msar_kernel(Args a) {
  const size_t slice = a.bytes / a.nranks;
  const size_t sliceVec = slice / 16;
  const size_t nvec = a.bytes / 16;
  const unsigned tid = threadIdx.x;

  // 1. stage the peers' slices (the own slice is read straight from the input tensor).
  for (size_t v = tid; v < nvec; v += kThreads) {
    if (v / sliceVec != (size_t)a.rank) ((uint4*)a.stageIn)[v] = ((const uint4*)a.in)[v];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
#pragma unroll
    for (int p = 0; p < kMaxPeers; ++p)
      if (p < a.npeers)
        a.ch[p].BasePortChannelDeviceHandle::putWithSignal(a.remoteScratch[p], (uint64_t)a.rank * slice, a.localIn,
                                                          (uint64_t)a.peerRank[p] * slice, slice);
  }
  // 2. wait (wave 1) for the three peer slices, then reduce the own slice.
  if (tid >= 32 && tid < 32u + (unsigned)a.npeers) a.ch[tid - 32].wait(1LL << 40);
  __syncthreads();
  for (size_t v = tid; v < sliceVec; v += kThreads) {
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.f;
    for (int r = 0; r < a.nranks; ++r) {
      const uint4 w = (r == a.rank) ? ((const uint4*)(a.in + (size_t)a.rank * slice))[v]
                                    : ((const uint4*)(a.scratch + (size_t)r * slice))[v];
      if (!a.dtypeF32) {
        const uint32_t* q = (const uint32_t*)&w;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          acc[2 * k] += __uint_as_float(q[k] << 16);
          acc[2 * k + 1] += __uint_as_float(q[k] & 0xFFFF0000u);
        }
      } else {
        const float* q = (const float*)&w;
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[k] += q[k];
      }
    }
    uint4 o;
    if (!a.dtypeF32) {
      uint32_t* q = (uint32_t*)&o;
#pragma unroll
      for (int k = 0; k < 4; ++k) q[k] = (uint32_t)f2bf(acc[2 * k]) | ((uint32_t)f2bf(acc[2 * k + 1]) << 16);
    } else {
      float* q = (float*)&o;
#pragma unroll
      for (int k = 0; k < 4; ++k) q[k] = acc[k];
    }
    ((uint4*)(a.out + (size_t)a.rank * slice))[v] = o;
    ((uint4*)(a.stageOut + (size_t)a.rank * slice))[v] = o;
  }
  __syncthreads();
  // 3. all-gather.
  if (tid == 0) {
    __threadfence_system();
#pragma unroll
    for (int p = 0; p < kMaxPeers; ++p)
      if (p < a.npeers)
        a.ch[p].BasePortChannelDeviceHandle::putWithSignal(a.remoteOut[p], (uint64_t)a.rank * slice, a.localOut,
                                                          (uint64_t)a.rank * slice, slice);
  }
  if (tid >= 32 && tid < 32u + (unsigned)a.npeers) a.ch[tid - 32].wait(1LL << 40);
  __syncthreads();
  for (size_t v = tid; v < nvec; v += kThreads) {
    if (v / sliceVec != (size_t)a.rank) ((uint4*)a.out)[v] = ((const uint4*)a.stageOut)[v];
  }
}


// In-situ timing of whatever all-reduce runs between two stamps (SGLANG_DSV41_MSAR_TRACE): a one-thread kernel appends (tag, device clock) to a ring in
// host memory; the CPU reads the ring and pairs the entries. The same stamps bracket the pynccl path in the control arm, so both are measured alike.
__global__ void stamp_kernel(unsigned long long* ring, unsigned int* counter, unsigned int mask, unsigned int tag) {
  const unsigned int i = atomicAdd(counter, 1u) & mask;
  ring[2 * i] = tag;
  ring[2 * i + 1] = wall_clock64();
}

struct Trace {
  unsigned long long* ring = nullptr;  // host memory, 2 words per entry
  unsigned int* counter = nullptr;     // device memory
  unsigned int* counterHost = nullptr;
  unsigned int mask = 0;
  hipStream_t reader = nullptr;
  int wallKHz = 0;
};

// Thread ids of this process (to identify the proxy thread that startProxy creates).
static std::set<int> task_ids() {
  std::set<int> ids;
  if (DIR* d = opendir("/proc/self/task")) {
    while (dirent* e = readdir(d))
      if (e->d_name[0] >= '0' && e->d_name[0] <= '9') ids.insert(atoi(e->d_name));
    closedir(d);
  }
  return ids;
}

struct Msar {
  int proxyTid = -1;
  int rank = 0, nranks = 0, npeers = 0;
  size_t maxBytes = 0;
  std::shared_ptr<mscclpp::TcpBootstrap> bootstrap;
  std::unique_ptr<mscclpp::Communicator> comm;
  std::unique_ptr<mscclpp::GpuBuffer<char>> stageIn, stageOut, scratch;
  std::unique_ptr<mscclpp::ProxyService> proxy;
  std::shared_ptr<mscclpp::PortChannelDeviceHandle> devHandles;
  // The registrations must outlive create(): dropping one deregisters its ibv_mr and the peers' writes then fail.
  std::vector<mscclpp::RegisteredMemory> registrations;
  Args args{};
};

#define MSAR_CHECK(x)                                                                    \
  do {                                                                                   \
    hipError_t e_ = (x);                                                                 \
    if (e_ != hipSuccess) {                                                              \
      fprintf(stderr, "dsv41_msar: %s failed: %s\n", #x, hipGetErrorString(e_));         \
      return nullptr;                                                                    \
    }                                                                                    \
  } while (0)

}  // namespace

extern "C" {

void* msar_create(int rank, int nranks, const char* ifIpPort, int device, int ibDeviceIndex, int gidIndex, size_t maxBytes,
                  int timeoutSec) {
  try {
#ifdef MSAR_IBV_SO
    setenv("MSCCLPP_IBV_SO", MSAR_IBV_SO, 0);  // libibverbs is dlopen'ed by MSCCL++; the build pins the nix path
#endif
    if (hipSetDevice(device) != hipSuccess) {
      fprintf(stderr, "dsv41_msar: hipSetDevice(%d) failed\n", device);
      return nullptr;
    }
    if (nranks < 2 || nranks > kMaxPeers + 1) {
      fprintf(stderr, "dsv41_msar: nranks %d unsupported\n", nranks);
      return nullptr;
    }
    auto m = std::make_unique<Msar>();
    m->rank = rank;
    m->nranks = nranks;
    m->npeers = nranks - 1;
    m->maxBytes = (maxBytes + 255) / 256 * 256;
    m->bootstrap = std::make_shared<mscclpp::TcpBootstrap>(rank, nranks);
    m->bootstrap->initialize(std::string(ifIpPort), timeoutSec);
    m->comm = std::make_unique<mscclpp::Communicator>(m->bootstrap);

    mscclpp::EndpointConfig::Ib ib;
    ib.deviceIndex = ibDeviceIndex;
    ib.port = mscclpp::EndpointConfig::Ib::DefaultPort;
    ib.gidIndex = gidIndex;
    ib.maxCqSize = mscclpp::EndpointConfig::Ib::DefaultMaxCqSize;
    ib.maxCqPollNum = mscclpp::EndpointConfig::Ib::DefaultMaxCqPollNum;
    ib.maxSendWr = mscclpp::EndpointConfig::Ib::DefaultMaxSendWr;
    ib.maxRecvWr = mscclpp::EndpointConfig::Ib::DefaultMaxRecvWr;
    ib.maxWrPerSend = mscclpp::EndpointConfig::Ib::DefaultMaxWrPerSend;
    ib.mode = mscclpp::EndpointConfig::Ib::Mode::Default;
    const mscclpp::Transport tr = (mscclpp::Transport)((int)mscclpp::Transport::IB0 + ibDeviceIndex);
    mscclpp::EndpointConfig ep(tr, mscclpp::Device{mscclpp::DeviceType::GPU, device}, -1, ib);

    m->stageIn = std::make_unique<mscclpp::GpuBuffer<char>>(m->maxBytes);
    m->stageOut = std::make_unique<mscclpp::GpuBuffer<char>>(m->maxBytes);
    m->scratch = std::make_unique<mscclpp::GpuBuffer<char>>(m->maxBytes);  // [nranks][slice] with slice <= maxBytes/nranks
    auto inReg = m->comm->registerMemory(m->stageIn->data(), m->maxBytes, tr);
    auto outReg = m->comm->registerMemory(m->stageOut->data(), m->maxBytes, tr);
    auto scrReg = m->comm->registerMemory(m->scratch->data(), m->maxBytes, tr);
    m->registrations = {inReg, outReg, scrReg};

    std::vector<int> peers;
    for (int r = 0; r < nranks; ++r)
      if (r != rank) peers.push_back(r);
    std::vector<std::shared_future<mscclpp::Connection>> conns;
    for (int p : peers) conns.push_back(m->comm->connect(ep, p));
    std::vector<std::shared_future<mscclpp::RegisteredMemory>> remScr, remOut;
    for (int p : peers) {
      m->comm->sendMemory(scrReg, p);
      remScr.push_back(m->comm->recvMemory(p));
      m->comm->sendMemory(outReg, p);
      remOut.push_back(m->comm->recvMemory(p));
    }
    m->proxy = std::make_unique<mscclpp::ProxyService>();
    Args& a = m->args;
    a.localIn = m->proxy->addMemory(inReg);
    a.localOut = m->proxy->addMemory(outReg);
    std::vector<mscclpp::PortChannelDeviceHandle> handles;
    for (size_t k = 0; k < peers.size(); ++k) {
      auto conn = conns[k].get();
      auto sema = m->comm->buildSemaphore(conn, peers[k]).get();
      auto sid = m->proxy->addSemaphore(sema);
      a.remoteScratch[k] = m->proxy->addMemory(remScr[k].get());
      a.remoteOut[k] = m->proxy->addMemory(remOut[k].get());
      a.peerRank[k] = peers[k];
      handles.push_back(m->proxy->portChannel(sid, a.remoteScratch[k], a.localIn).deviceHandle());
    }
    m->devHandles = mscclpp::detail::gpuCallocShared<mscclpp::PortChannelDeviceHandle>(handles.size());
    memcpy(m->devHandles.get(), handles.data(), handles.size() * sizeof(handles[0]));
    m->bootstrap->barrier();
    const std::set<int> before = task_ids();
    m->proxy->startProxy(true);
    for (int t : task_ids())
      if (!before.count(t)) m->proxyTid = t;  // startProxy(true) returns once the proxy thread runs; it is the only new thread
    a.ch = m->devHandles.get();
    a.stageIn = m->stageIn->data();
    a.stageOut = m->stageOut->data();
    a.scratch = m->scratch->data();
    a.rank = rank;
    a.nranks = nranks;
    a.npeers = m->npeers;
    m->bootstrap->barrier();
    (void)hipGetLastError();  // library init may leave a sticky (benign) error that torch would otherwise report on its next call
    return m.release();
  } catch (const std::exception& e) {
    fprintf(stderr, "dsv41_msar: create failed: %s\n", e.what());
    return nullptr;
  }
}

int msar_allreduce(void* h, void* stream, const void* in, void* out, size_t bytes, int dtype) {
  Msar* m = (Msar*)h;
  if (!m || bytes == 0 || bytes > m->maxBytes || bytes % ((size_t)m->nranks * 16) != 0) return -1;
  Args a = m->args;
  a.in = (const char*)in;
  a.out = (char*)out;
  a.bytes = bytes;
  a.dtypeF32 = dtype;
  (void)hipGetLastError();  // clear any sticky error from library init
  hipLaunchKernelGGL(msar_kernel, dim3(1), dim3(kThreads), 0, (hipStream_t)stream, a);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) fprintf(stderr, "dsv41_msar: launch failed: %s\n", hipGetErrorString(e));
  return e == hipSuccess ? 0 : -2;
}


void* msar_trace_create(unsigned int log2Entries) {
  auto* t = new Trace();
  const size_t n = (size_t)1 << log2Entries;
  t->mask = (unsigned int)(n - 1);
  if (hipHostMalloc((void**)&t->ring, n * 16, hipHostMallocCoherent) != hipSuccess || hipMalloc((void**)&t->counter, 4) != hipSuccess ||
      hipHostMalloc((void**)&t->counterHost, 4, hipHostMallocDefault) != hipSuccess) {
    (void)hipGetLastError();
    delete t;
    return nullptr;
  }
  memset(t->ring, 0, n * 16);
  (void)hipMemset(t->counter, 0, 4);
  (void)hipStreamCreateWithFlags(&t->reader, hipStreamNonBlocking);
  (void)hipDeviceGetAttribute(&t->wallKHz, hipDeviceAttributeWallClockRate, 0);
  (void)hipGetLastError();
  return t;
}

int msar_trace_stamp(void* h, void* stream, unsigned int tag) {
  Trace* t = (Trace*)h;
  hipLaunchKernelGGL(stamp_kernel, dim3(1), dim3(1), 0, (hipStream_t)stream, t->ring, t->counter, t->mask, tag);
  return hipGetLastError() == hipSuccess ? 0 : -1;
}

unsigned long long msar_trace_count(void* h) {  // called from a helper thread; uses its own non-blocking stream
  Trace* t = (Trace*)h;
  if (hipMemcpyAsync(t->counterHost, t->counter, 4, hipMemcpyDeviceToHost, t->reader) != hipSuccess) return 0;
  (void)hipStreamSynchronize(t->reader);
  return *t->counterHost;
}

const unsigned long long* msar_trace_ring(void* h) { return ((Trace*)h)->ring; }
int msar_trace_clock_khz(void* h) { return ((Trace*)h)->wallKHz; }

int msar_proxy_tid(void* h) { return h ? ((Msar*)h)->proxyTid : -1; }

// Bench-only configuration observation; collective kernels are unchanged.
int msar_ib_traffic_class() { return (int)mscclpp::env()->ibTrafficClass; }
const char* msar_env_library_path() {
  Dl_info info{};
  return dladdr((void*)&mscclpp::env, &info) ? info.dli_fname : nullptr;
}

void msar_destroy(void* h) {
  Msar* m = (Msar*)h;
  if (!m) return;
  try {
    m->proxy->stopProxy();
  } catch (...) {
  }
  delete m;
}

}  // extern "C"

#ifdef MSAR_TEST
// msar_test <rank> <nranks> <ifname:ip:port> <bytes> <iters> <bf16|f32>
// Correctness against a host reference on device (hipMalloc) tensors, then eager-chained and graph-replayed timing.
#include <algorithm>
#include <chrono>
static double now_us() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int main(int argc, char** argv) {
  if (argc < 7) return 1;
  const int rank = atoi(argv[1]), nranks = atoi(argv[2]);
  const size_t bytes = atoll(argv[4]);
  const int iters = atoi(argv[5]);
  const bool bf16 = std::string(argv[6]) == "bf16";
  hipSetDevice(0);
  void* h = msar_create(rank, nranks, argv[3], 0, 1, 3, 1 << 20, 120);
  if (!h) return 2;
  fprintf(stderr, "rank %d: created\n", rank);
  const size_t nel = bytes / (bf16 ? 2 : 4);
  std::vector<char> host(bytes);
  for (size_t i = 0; i < nel; ++i) {
    float v = (float)((rank + 1) * ((i % 13) + 1)) * 0.25f;
    if (bf16) { uint32_t u; memcpy(&u, &v, 4); u += 0x7FFFu + ((u >> 16) & 1u); ((uint16_t*)host.data())[i] = (uint16_t)(u >> 16); }
    else ((float*)host.data())[i] = v;
  }
  void *din, *dout;
  hipMalloc(&din, bytes);
  hipMalloc(&dout, bytes);
  hipMemcpy(din, host.data(), bytes, hipMemcpyHostToDevice);
  hipStream_t s;
  hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
  int bad = 0;
  for (int w = 0; w < 20; ++w) {
    hipMemsetAsync(dout, 0, bytes, s);
    if (msar_allreduce(h, s, din, dout, bytes, bf16 ? 0 : 1)) { fprintf(stderr, "launch failed\n"); return 3; }
    hipStreamSynchronize(s);
    if (w == 19) {
      hipMemcpy(host.data(), dout, bytes, hipMemcpyDeviceToHost);
      for (size_t i = 0; i < nel; ++i) {
        float ref = 0.f;
        for (int r = 0; r < nranks; ++r) ref += (float)((r + 1) * ((i % 13) + 1)) * 0.25f;
        float got;
        if (bf16) { uint32_t u = ((uint32_t)((uint16_t*)host.data())[i]) << 16; memcpy(&got, &u, 4); } else got = ((float*)host.data())[i];
        if (std::fabs(got - ref) > (bf16 ? 0.01f * std::fabs(ref) + 1e-3f : 1e-4f)) { if (bad++ < 3) fprintf(stderr, "rank %d mismatch at %zu: got %f want %f\n", rank, i, got, ref); }
      }
    }
  }
  // eager chained, host-timed in batches of 100 calls
  std::vector<double> eager;
  for (int b = 0; b < iters / 100; ++b) {
    double t0 = now_us();
    for (int i = 0; i < 100; ++i) msar_allreduce(h, s, din, dout, bytes, bf16 ? 0 : 1);
    hipStreamSynchronize(s);
    eager.push_back((now_us() - t0) / 100);
  }
  // eager chained with per-call events (same method as the RCCL baseline)
  std::vector<double> ev;
  {
    std::vector<hipEvent_t> st(iters), en(iters);
    for (int i = 0; i < iters; ++i) { hipEventCreate(&st[i]); hipEventCreate(&en[i]); }
    for (int i = 0; i < iters; ++i) { hipEventRecord(st[i], s); msar_allreduce(h, s, din, dout, bytes, bf16 ? 0 : 1); hipEventRecord(en[i], s); }
    hipStreamSynchronize(s);
    for (int i = 0; i < iters; ++i) { float ms; hipEventElapsedTime(&ms, st[i], en[i]); ev.push_back(ms * 1000.0); }
    std::sort(ev.begin(), ev.end());
  }
  // graph: capture 100 chained calls, replay
  hipGraph_t g;
  hipGraphExec_t ge;
  hipStreamBeginCapture(s, hipStreamCaptureModeGlobal);
  for (int i = 0; i < 100; ++i) msar_allreduce(h, s, din, dout, bytes, bf16 ? 0 : 1);
  hipStreamEndCapture(s, &g);
  if (hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) != hipSuccess) { fprintf(stderr, "graph instantiate failed\n"); return 4; }
  std::vector<double> gr;
  for (int b = 0; b < std::max(20, iters / 100); ++b) {
    double t0 = now_us();
    hipGraphLaunch(ge, s);
    hipStreamSynchronize(s);
    gr.push_back((now_us() - t0) / 100);
  }
  std::sort(eager.begin(), eager.end());
  std::sort(gr.begin(), gr.end());
  printf("MSAR rank %d %s %zu B bad %d | event per-call us min %.1f p50 %.1f p90 %.1f p99 %.1f max %.1f | eager(100 chained) per-call us min %.1f p50 %.1f max %.1f | graph(100 chained) per-call us min %.1f p50 %.1f p90 %.1f max %.1f\n",
         rank, bf16 ? "bf16" : "f32", bytes, bad, ev.front(), ev[ev.size() / 2], ev[ev.size() * 9 / 10], ev[ev.size() * 99 / 100], ev.back(), eager.front(), eager[eager.size() / 2], eager.back(), gr.front(), gr[gr.size() / 2], gr[gr.size() * 9 / 10], gr.back());
  fflush(stdout);
  hipStreamSynchronize(s);
  _exit(bad ? 5 : 0);
}
#endif
