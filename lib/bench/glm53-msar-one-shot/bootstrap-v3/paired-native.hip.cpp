// Source-only component qualification, adapted from the baseline MSAR_TEST.
// Separate baseline/candidate instances and bootstrap ports; one ordered stream
// per instance. Do not run without the parent's exclusive campaign lease.
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

constexpr size_t kMaxBytes = 65536;
constexpr int kWorld = 4;

#define HIP_CHECK(expr) do { \
  hipError_t e = (expr); \
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); \
} while (0)

struct Library {
  void* so;
  void* handle;
  void* (*create)(int, int, const char*, int, int, int, size_t, int);
  int (*allreduce)(void*, void*, const void*, void*, size_t, int);
  void (*destroy)(void*);
  Library(const char* path, int rank, const char* bootstrap) {
    so = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!so) throw std::runtime_error("DLOPEN_FAILED");
    create = (decltype(create))dlsym(so, "msar_create");
    allreduce = (decltype(allreduce))dlsym(so, "msar_allreduce");
    destroy = (decltype(destroy))dlsym(so, "msar_destroy");
    if (!create || !allreduce || !destroy) throw std::runtime_error("C_ABI_MISSING");
    handle = create(rank, kWorld, bootstrap, 0, 1, 3, kMaxBytes, 120);
    if (!handle) throw std::runtime_error("CREATE_FAILED");
  }
  void launch(hipStream_t stream, void* in, void* out, size_t bytes, bool f32) {
    if (allreduce(handle, stream, in, out, bytes, f32 ? 1 : 0))
      throw std::runtime_error("ALLREDUCE_LAUNCH_FAILED");
  }
  ~Library() {
    if (handle) destroy(handle);
    // HIP retains registered fat binaries until process exit; do not dlclose.
  }
};

// Every call gets different raw input bits, including cancellation, signed
// zero, BF16 rounding boundaries, infinities and several NaN payloads. The
// reference is the baseline's exact output bytes, not a host tolerance.
__global__ void fill_kernel(void* input, unsigned long long* sequence,
                            size_t bytes, bool f32, int rank, unsigned salt) {
  __shared__ unsigned long long call;
  if (threadIdx.x == 0) call = atomicAdd(sequence, 1ULL);
  __syncthreads();
  const size_t count = bytes / (f32 ? 4 : 2);
  for (size_t i = threadIdx.x; i < count; i += blockDim.x) {
    const unsigned lane = (unsigned)(i + call * 3ULL + salt) & 63u;
    const unsigned h = (unsigned)i * 1664525u + (unsigned)call * 1013904223u
                       + (unsigned)(rank + 1) * 747796405u + salt;
    if (f32) {
      const uint32_t special[16] = {
        0u, 0x80000000u, 0x3f800000u, 0xbf800000u,
        0x3f800001u, 0x3f7fffffu, 0x47800000u, 0xc7800000u,
        0x7f800000u, 0xff800000u, 0x7fc00001u + (unsigned)rank,
        0x7f800011u + (unsigned)rank, 1u, 0x80000001u,
        0x7f7fffffu, 0xff7fffffu};
      ((uint32_t*)input)[i] = lane < 16 ? special[(lane + rank) & 15]
        : (h & 0x807fffffu) | ((120u + ((h >> 8) % 15u)) << 23);
    } else {
      const uint16_t special[16] = {
        0u, 0x8000u, 0x3f80u, 0xbf80u, 0x3f81u, 0x3f7fu,
        0x4780u, 0xc780u, 0x7f80u, 0xff80u,
        (uint16_t)(0x7fc1u + rank), (uint16_t)(0x7f81u + rank),
        1u, 0x8001u, 0x7f7fu, 0xff7fu};
      ((uint16_t*)input)[i] = lane < 16 ? special[(lane + rank) & 15]
        : (uint16_t)((h & 0x807fu) | ((120u + ((h >> 8) % 15u)) << 7));
    }
  }
}

__global__ void save_kernel(const char* output, char* records,
                            const unsigned long long* sequence, size_t bytes) {
  const size_t row = (size_t)(*sequence - 1ULL);
  for (size_t i = threadIdx.x; i < bytes / 16; i += blockDim.x)
    ((uint4*)(records + row * kMaxBytes))[i] = ((const uint4*)output)[i];
}

struct Case { size_t bytes; bool alias; unsigned salt; };

struct Buffers {
  void* input = nullptr;
  void* output = nullptr;
  char* records = nullptr;
  unsigned long long* sequence = nullptr;
  Buffers() {
    HIP_CHECK(hipMalloc(&input, kMaxBytes));
    HIP_CHECK(hipMalloc(&output, kMaxBytes));
    HIP_CHECK(hipMalloc((void**)&records, 64 * kMaxBytes));
    HIP_CHECK(hipMalloc((void**)&sequence, sizeof(*sequence)));
  }
  ~Buffers() { hipFree(input); hipFree(output); hipFree(records); hipFree(sequence); }
};

static void submit(Library& lib, Buffers& b, hipStream_t stream, int rank,
                   bool f32, const Case& c, bool save) {
  hipLaunchKernelGGL(fill_kernel, dim3(1), dim3(256), 0, stream,
                    b.input, b.sequence, c.bytes, f32, rank, c.salt);
  HIP_CHECK(hipGetLastError());
  void* out = c.alias ? b.input : b.output;
  lib.launch(stream, b.input, out, c.bytes, f32);
  if (save) {
    hipLaunchKernelGGL(save_kernel, dim3(1), dim3(256), 0, stream,
                      (const char*)out, b.records, b.sequence, c.bytes);
    HIP_CHECK(hipGetLastError());
  }
}

static std::vector<char> collect(Library& lib, Buffers& b, hipStream_t stream,
                                 int rank, bool f32, const std::vector<Case>& cases,
                                 int replays) {
  const size_t count = cases.size() * (size_t)std::max(1, replays);
  if (count > 64) throw std::runtime_error("RECORD_CAPACITY");
  HIP_CHECK(hipMemsetAsync(b.sequence, 0, sizeof(*b.sequence), stream));
  HIP_CHECK(hipMemsetAsync(b.records, 0, 64 * kMaxBytes, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  if (replays == 0) {
    for (const Case& c : cases) submit(lib, b, stream, rank, f32, c, true);
  } else {
    hipGraph_t graph;
    hipGraphExec_t exec;
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    for (const Case& c : cases) submit(lib, b, stream, rank, f32, c, true);
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int i = 0; i < replays; ++i) HIP_CHECK(hipGraphLaunch(exec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipGraphExecDestroy(exec));
    HIP_CHECK(hipGraphDestroy(graph));
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  unsigned long long seen = 0;
  HIP_CHECK(hipMemcpy(&seen, b.sequence, sizeof(seen), hipMemcpyDeviceToHost));
  if (seen != count) throw std::runtime_error("PRODUCER_SEQUENCE_COUNT");
  std::vector<char> result(count * kMaxBytes);
  HIP_CHECK(hipMemcpy(result.data(), b.records, result.size(), hipMemcpyDeviceToHost));
  return result;
}

static size_t compare(const std::vector<char>& a, const std::vector<char>& b,
                       const std::vector<Case>& cases, int rank, bool f32,
                       const char* phase) {
  if (a.size() != b.size()) throw std::runtime_error("PAIR_LENGTH");
  size_t bad = 0;
  for (size_t row = 0; row < a.size() / kMaxBytes; ++row) {
    const Case& c = cases[row % cases.size()];
    for (size_t offset = 0; offset < c.bytes; ++offset) {
      if (a[row * kMaxBytes + offset] != b[row * kMaxBytes + offset]) {
        if (bad++ < 3) fprintf(stderr,
          "BIT_MISMATCH rank=%d dtype=%s phase=%s row=%zu byte=%zu baseline=%u candidate=%u\n",
          rank, f32 ? "f32" : "bf16", phase, row, offset,
          (unsigned char)a[row * kMaxBytes + offset], (unsigned char)b[row * kMaxBytes + offset]);
      }
    }
  }
  printf("{\"phase\":\"native_bits\",\"rank\":%d,\"dtype\":\"%s\",\"case\":\"%s\","
         "\"calls\":%zu,\"bad_bytes\":%zu}\n",
         rank, f32 ? "f32" : "bf16", phase, a.size() / kMaxBytes, bad);
  fflush(stdout);
  return bad;
}

static double now_us() {
  return std::chrono::duration<double, std::micro>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Timing follows existing MSAR_TEST: identical immutable input, separate output,
// host batches, per-call HIP events and a captured 100-call graph. Fill/save are
// excluded only here; correctness above includes them on the same stream.
static void timing(Library& lib, Buffers& b, hipStream_t stream, int rank,
                    bool f32, size_t bytes, int iters, const char* name) {
  HIP_CHECK(hipMemsetAsync(b.sequence, 0, sizeof(*b.sequence), stream));
  hipLaunchKernelGGL(fill_kernel, dim3(1), dim3(256), 0, stream,
                    b.input, b.sequence, bytes, f32, rank, 91u);
  HIP_CHECK(hipGetLastError());
  for (int i = 0; i < 20; ++i) lib.launch(stream, b.input, b.output, bytes, f32);
  HIP_CHECK(hipStreamSynchronize(stream));
  std::vector<double> eager, events, graph_times;
  for (int batch = 0; batch < iters / 100; ++batch) {
    const double begin = now_us();
    for (int i = 0; i < 100; ++i) lib.launch(stream, b.input, b.output, bytes, f32);
    HIP_CHECK(hipStreamSynchronize(stream));
    eager.push_back((now_us() - begin) / 100);
  }
  std::vector<hipEvent_t> start(iters), end(iters);
  for (int i = 0; i < iters; ++i) {
    HIP_CHECK(hipEventCreate(&start[i])); HIP_CHECK(hipEventCreate(&end[i]));
  }
  for (int i = 0; i < iters; ++i) {
    HIP_CHECK(hipEventRecord(start[i], stream));
    lib.launch(stream, b.input, b.output, bytes, f32);
    HIP_CHECK(hipEventRecord(end[i], stream));
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  for (int i = 0; i < iters; ++i) {
    float ms;
    HIP_CHECK(hipEventElapsedTime(&ms, start[i], end[i])); events.push_back(ms * 1000.0);
    HIP_CHECK(hipEventDestroy(start[i])); HIP_CHECK(hipEventDestroy(end[i]));
  }
  hipGraph_t graph;
  hipGraphExec_t exec;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
  for (int i = 0; i < 100; ++i) lib.launch(stream, b.input, b.output, bytes, f32);
  HIP_CHECK(hipStreamEndCapture(stream, &graph));
  HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  for (int batch = 0; batch < std::max(20, iters / 100); ++batch) {
    const double begin = now_us();
    HIP_CHECK(hipGraphLaunch(exec, stream)); HIP_CHECK(hipStreamSynchronize(stream));
    graph_times.push_back((now_us() - begin) / 100);
  }
  HIP_CHECK(hipGraphExecDestroy(exec)); HIP_CHECK(hipGraphDestroy(graph));
  for (auto* v : {&eager, &events, &graph_times}) std::sort(v->begin(), v->end());
  printf("{\"phase\":\"timing\",\"rank\":%d,\"algorithm\":\"%s\",\"dtype\":\"%s\","
         "\"bytes\":%zu,\"iters\":%d,\"event_p50_us\":%.3f,\"event_p99_us\":%.3f,"
         "\"eager_p50_us\":%.3f,\"graph_p50_us\":%.3f,\"graph_max_us\":%.3f}\n",
         rank, name, f32 ? "f32" : "bf16", bytes, iters,
         events[events.size() / 2], events[events.size() * 99 / 100],
         eager[eager.size() / 2], graph_times[graph_times.size() / 2], graph_times.back());
  fflush(stdout);
}

int main(int argc, char** argv) {
  if (argc != 7 && argc != 8) {
    fprintf(stderr, "paired-native BASE.so CAND.so rank BASE-if:ip:port CAND-if:ip:port iters [--check-only]\n");
    return 1;
  }
  try {
    const int rank = std::stoi(argv[3]), iters = std::stoi(argv[6]);
    const bool check_only = argc == 8 && std::string(argv[7]) == "--check-only";
    if (rank < 0 || rank >= kWorld || iters < 100 || iters > 10000 || iters % 100
        || (argc == 8 && !check_only) || std::string(argv[4]) == argv[5])
      throw std::runtime_error("ARGUMENT_DOMAIN");
    HIP_CHECK(hipSetDevice(0));
    Library baseline(argv[1], rank, argv[4]);
    Library candidate(argv[2], rank, argv[5]);
    Buffers b;
    hipStream_t stream;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    // The producer is also loaded outside capture.
    HIP_CHECK(hipMemsetAsync(b.sequence, 0, sizeof(*b.sequence), stream));
    hipLaunchKernelGGL(fill_kernel, dim3(1), dim3(256), 0, stream,
                      b.input, b.sequence, kMaxBytes, true, rank, 0u);
    HIP_CHECK(hipGetLastError());
    for (Library* lib : {&baseline, &candidate}) {
      for (int i = 0; i < 20; ++i) lib->launch(stream, b.input, b.output, kMaxBytes, true);
      HIP_CHECK(hipStreamSynchronize(stream));
    }
    const std::vector<Case> period = {
      {65536, true, 1}, {8192, false, 2}, {32768, true, 3}, {64, true, 4},
      {16384, false, 5}, {49152, true, 6}, {12288, false, 7}, {24576, true, 8}};
    std::vector<Case> eager = period;
    eager.insert(eager.end(), period.begin(), period.end());
    std::vector<Case> odd(period.begin(), period.begin() + 7);
    size_t bad = 0;
    for (bool f32 : {false, true}) {
      auto pair = [&](const std::vector<Case>& cases, int replays, const char* name) {
        auto expected = collect(baseline, b, stream, rank, f32, cases, replays);
        auto actual = collect(candidate, b, stream, rank, f32, cases, replays);
        bad += compare(expected, actual, cases, rank, f32, name);
      };
      pair(eager, 0, "eager-variable-alias");
      pair(odd, 3, "graph-7calls-3replays");
      pair(period, 4, "graph-8calls-4replays");
    }
    if (bad) { HIP_CHECK(hipStreamSynchronize(stream)); return 5; }
    if (!check_only) for (bool f32 : {false, true}) {
      for (size_t bytes : {8192ul, 16384ul, 32768ul, 65536ul}) {
        timing(baseline, b, stream, rank, f32, bytes, iters, "two-shot");
        timing(candidate, b, stream, rank, f32, bytes, iters, "one-shot");
      }
    }
    HIP_CHECK(hipStreamSynchronize(stream)); HIP_CHECK(hipStreamDestroy(stream));
    printf("{\"phase\":\"completed\",\"rank\":%d,\"native_bits_pass\":true,\"timing\":%s}\n",
           rank, check_only ? "false" : "true"); fflush(stdout);
    return 0;
  } catch (const std::exception& e) {
    // Only fixed error literals or HIP library errors, never argv/env dumps.
    fprintf(stderr, "BENCH_ERROR %s\n", e.what());
    return 2;
  }
}
