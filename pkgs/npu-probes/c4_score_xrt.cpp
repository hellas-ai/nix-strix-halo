// Real XRT host path for the DeepSeek-V4 C4 score lower-bound probe.
//
// Persistent BOs are allocated once.  Every measured complete iteration does
// a synchronous HIP device-to-host copy directly into the mapped XRT meta BO,
// XRT sync, NPU launch/wait, and output sync.  There is deliberately no host
// memcpy fallback: without a working HIP runtime this probe writes ERROR and
// cannot be interpreted as evidence for offload.

#include <xrt/experimental/xrt_xclbin.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <signal.h>
#include <unistd.h>

namespace {

constexpr std::size_t kMetaBytes = (8192 + 128) * sizeof(std::uint16_t);
constexpr std::size_t kCacheScaleBytes =
    (128 * 8) * (1024 + 16) * sizeof(std::uint16_t);
constexpr std::size_t kScoreBytes = 8192 * sizeof(float);
constexpr std::size_t kTopK = 512;

using Clock = std::chrono::steady_clock;

struct Args {
  std::string xclbin;
  std::string insts;
  std::string meta;
  std::string cache_scale;
  std::string expected_scores;
  std::string expected_top512;
  std::string report;
  std::string hip_lib = "libamdhip64.so";
  std::string gpu_busy_path;
  std::string pressure_marker;
  int device = 0;
  int warmup = 10;
  int iterations = 50;
  int pressure_pid = 0;
  int min_gpu_busy_percent = 20;
  double rtol = 0.03;
  double atol = 0.01;
};

std::string json_escape(const std::string &text) {
  std::ostringstream out;
  for (unsigned char c : text) {
    switch (c) {
    case '\\': out << "\\\\"; break;
    case '"': out << "\\\""; break;
    case '\n': out << "\\n"; break;
    case '\r': out << "\\r"; break;
    case '\t': out << "\\t"; break;
    default:
      if (c < 0x20)
        out << "\\u" << std::hex << std::setw(4) << std::setfill('0')
            << static_cast<unsigned>(c) << std::dec;
      else
        out << c;
    }
  }
  return out.str();
}

void write_text(const std::string &path, const std::string &text) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream)
    throw std::runtime_error("cannot open report for writing: " + path);
  stream << text;
  if (!stream)
    throw std::runtime_error("failed writing report: " + path);
}

template <typename T>
std::vector<T> read_exact(const std::string &path, std::size_t bytes) {
  if (bytes % sizeof(T))
    throw std::runtime_error("internal unaligned read size");
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream)
    throw std::runtime_error("cannot open input: " + path);
  const auto size = static_cast<std::size_t>(stream.tellg());
  if (size != bytes)
    throw std::runtime_error("wrong input size for " + path + ": got " +
                             std::to_string(size) + ", expected " +
                             std::to_string(bytes));
  std::vector<T> values(bytes / sizeof(T));
  stream.seekg(0);
  stream.read(reinterpret_cast<char *>(values.data()), bytes);
  if (!stream)
    throw std::runtime_error("short read: " + path);
  return values;
}

std::vector<std::uint8_t> read_all(const std::string &path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream)
    throw std::runtime_error("cannot open input: " + path);
  const auto end = stream.tellg();
  if (end <= 0)
    throw std::runtime_error("empty input: " + path);
  const auto size = static_cast<std::size_t>(end);
  std::vector<std::uint8_t> values(size);
  stream.seekg(0);
  stream.read(reinterpret_cast<char *>(values.data()), size);
  if (!stream)
    throw std::runtime_error("short read: " + path);
  return values;
}

Args parse_args(int argc, char **argv) {
  Args args;
  std::map<std::string, std::string *> strings = {
      {"--xclbin", &args.xclbin},
      {"--insts", &args.insts},
      {"--meta", &args.meta},
      {"--cache-scale", &args.cache_scale},
      {"--expected-scores", &args.expected_scores},
      {"--expected-top512", &args.expected_top512},
      {"--report", &args.report},
      {"--hip-lib", &args.hip_lib},
      {"--gpu-busy-path", &args.gpu_busy_path},
      {"--pressure-marker", &args.pressure_marker},
  };
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (i + 1 >= argc)
      throw std::runtime_error("missing value for " + key);
    const std::string value = argv[++i];
    if (auto it = strings.find(key); it != strings.end()) {
      *it->second = value;
    } else if (key == "--device") {
      args.device = std::stoi(value);
    } else if (key == "--warmup") {
      args.warmup = std::stoi(value);
    } else if (key == "--iterations") {
      args.iterations = std::stoi(value);
    } else if (key == "--pressure-pid") {
      args.pressure_pid = std::stoi(value);
    } else if (key == "--min-gpu-busy-percent") {
      args.min_gpu_busy_percent = std::stoi(value);
    } else if (key == "--rtol") {
      args.rtol = std::stod(value);
    } else if (key == "--atol") {
      args.atol = std::stod(value);
    } else {
      throw std::runtime_error("unknown argument: " + key);
    }
  }
  for (const auto &[name, value] : strings) {
    if (name == "--hip-lib" || name == "--gpu-busy-path" ||
        name == "--pressure-marker")
      continue;
    if (value->empty())
      throw std::runtime_error("required argument missing: " + name);
  }
  if (args.device < 0 || args.warmup < 1 || args.iterations < 1 ||
      args.pressure_pid < 0 || args.min_gpu_busy_percent < 1 ||
      args.min_gpu_busy_percent > 100 || args.rtol < 0 || args.atol < 0)
    throw std::runtime_error("invalid numeric argument");
  if (args.report.rfind("/tmp/", 0) == 0 || args.report == "/tmp")
    throw std::runtime_error("never write probe artifacts under /tmp");
  return args;
}

double milliseconds(Clock::time_point start, Clock::time_point stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

double median(std::vector<double> values) {
  if (values.empty())
    return std::nan("");
  std::sort(values.begin(), values.end());
  const auto mid = values.size() / 2;
  return values.size() % 2 ? values[mid]
                           : (values[mid - 1] + values[mid]) / 2.0;
}

bool process_alive(int pid) {
  return pid > 0 && (::kill(pid, 0) == 0);
}

std::optional<double> read_gpu_busy(const std::string &path) {
  if (path.empty())
    return std::nullopt;
  std::ifstream stream(path);
  double value = -1.0;
  stream >> value;
  if (!stream || !std::isfinite(value) || value < 0 || value > 100)
    throw std::runtime_error("cannot read GPU busy percent from: " + path);
  return value;
}

std::string read_text(const std::string &path) {
  if (path.empty())
    return {};
  std::ifstream stream(path, std::ios::binary);
  if (!stream)
    return {};
  return std::string(std::istreambuf_iterator<char>(stream),
                     std::istreambuf_iterator<char>());
}

bool pressure_marker_valid(const Args &args) {
  const std::string marker = read_text(args.pressure_marker);
  return !marker.empty() &&
         marker.find("\"schema\": \"c4-gpu-pressure-ready/v1\"") !=
             std::string::npos &&
         marker.find("\"status\": \"READY\"") != std::string::npos &&
         marker.find("\"pid\": " + std::to_string(args.pressure_pid) + ",") !=
             std::string::npos;
}

std::string process_cmdline(int pid) {
  std::string command = read_text("/proc/" + std::to_string(pid) + "/cmdline");
  std::replace(command.begin(), command.end(), '\0', ' ');
  while (!command.empty() && command.back() == ' ')
    command.pop_back();
  return command;
}

std::string process_executable(int pid) {
  const std::string proc = "/proc/" + std::to_string(pid) + "/exe";
  std::vector<char> target(4096);
  const auto length = ::readlink(proc.c_str(), target.data(), target.size() - 1);
  if (length < 0)
    return {};
  target[static_cast<std::size_t>(length)] = '\0';
  return target.data();
}

class HipRuntime {
public:
  explicit HipRuntime(const std::string &path) {
    handle_ = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle_)
      throw std::runtime_error("dlopen HIP failed: " +
                               std::string(::dlerror()));
    malloc_ = load<HipMalloc>("hipMalloc");
    free_ = load<HipFree>("hipFree");
    memcpy_ = load<HipMemcpy>("hipMemcpy");
    error_ = load<HipGetErrorString>("hipGetErrorString");
  }

  ~HipRuntime() {
    if (device_ptr_)
      free_(device_ptr_);
    if (handle_)
      ::dlclose(handle_);
  }

  void stage(const void *host, std::size_t bytes) {
    check(malloc_(&device_ptr_, bytes), "hipMalloc");
    check(memcpy_(device_ptr_, host, bytes, 1), "hipMemcpy H2D setup");
    bytes_ = bytes;
  }

  void copy_to_host(void *host) {
    check(memcpy_(host, device_ptr_, bytes_, 2), "hipMemcpy D2H handoff");
  }

private:
  using HipMalloc = int (*)(void **, std::size_t);
  using HipFree = int (*)(void *);
  using HipMemcpy = int (*)(void *, const void *, std::size_t, int);
  using HipGetErrorString = const char *(*)(int);

  template <typename T> T load(const char *name) {
    void *symbol = ::dlsym(handle_, name);
    if (!symbol)
      throw std::runtime_error(std::string("missing HIP symbol: ") + name);
    return reinterpret_cast<T>(symbol);
  }

  void check(int result, const char *action) {
    if (result != 0) {
      const char *message = error_ ? error_(result) : nullptr;
      throw std::runtime_error(std::string(action) + " failed: " +
                               (message ? message : std::to_string(result)));
    }
  }

  void *handle_ = nullptr;
  void *device_ptr_ = nullptr;
  std::size_t bytes_ = 0;
  HipMalloc malloc_ = nullptr;
  HipFree free_ = nullptr;
  HipMemcpy memcpy_ = nullptr;
  HipGetErrorString error_ = nullptr;
};

struct Timings {
  std::vector<double> handoff;
  std::vector<double> input_sync;
  std::vector<double> kernel;
  std::vector<double> output_sync;
  std::vector<double> complete;
};

std::vector<std::uint32_t> top512(const float *scores) {
  std::vector<std::uint32_t> indexes(8192);
  std::iota(indexes.begin(), indexes.end(), 0);
  auto better = [scores](std::uint32_t lhs, std::uint32_t rhs) {
    if (scores[lhs] != scores[rhs])
      return scores[lhs] > scores[rhs];
    return lhs < rhs;
  };
  std::partial_sort(indexes.begin(), indexes.begin() + kTopK, indexes.end(),
                    better);
  indexes.resize(kTopK);
  return indexes;
}

std::string result_json(const Args &args, const std::string &kernel_name,
                        const Timings &times, const float *scores,
                        const std::vector<float> &expected,
                        const std::vector<std::uint32_t> &expected_top,
                        bool pressure_before, bool pressure_after,
                        const std::vector<double> &gpu_busy,
                        bool marker_valid, const std::string &pressure_command,
                        const std::string &pressure_executable) {
  double max_abs = 0.0;
  std::size_t score_mismatches = 0;
  std::size_t nonfinite_scores = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (!std::isfinite(scores[i])) {
      ++nonfinite_scores;
      ++score_mismatches;
      continue;
    }
    const double diff = std::abs(static_cast<double>(scores[i]) - expected[i]);
    max_abs = std::max(max_abs, diff);
    if (diff > args.atol + args.rtol * std::abs(expected[i]))
      ++score_mismatches;
  }
  const auto got_top = top512(scores);
  std::size_t ordered_mismatches = 0;
  for (std::size_t i = 0; i < kTopK; ++i)
    ordered_mismatches += got_top[i] != expected_top[i];
  auto got_set = got_top;
  auto expected_set = expected_top;
  std::sort(got_set.begin(), got_set.end());
  std::sort(expected_set.begin(), expected_set.end());
  const bool set_matches = got_set == expected_set;
  const double busy_median = median(gpu_busy);
  const bool pressure_measured = args.pressure_pid > 0 && pressure_before &&
                                 pressure_after && marker_valid &&
                                 !gpu_busy.empty() &&
                                 busy_median >= args.min_gpu_busy_percent;

  std::ostringstream out;
  out << std::fixed << std::setprecision(6);
  out << "{\n"
      << "  \"schema\": \"c4-npu-score-probe/v1\",\n"
      << "  \"status\": \"OK\",\n"
      << "  \"real_xrt_hardware\": true,\n"
      << "  \"aie_kernel\": \"bf16_8x8x8_mmul_8_columns\",\n"
      << "  \"xrt_kernel_name\": \"" << json_escape(kernel_name) << "\",\n"
      << "  \"persistent_bos\": true,\n"
      << "  \"hip_d2h_handoff\": true,\n"
      << "  \"host_memcpy_fallback\": false,\n"
      << "  \"precision\": {\"production\": \"float8_e4m3fn\", "
         "\"npu\": \"bfloat16\", \"native_fp8_on_aie2p\": false},\n"
      << "  \"scope\": {\"score_on_npu\": true, \"top512_on_npu\": false, "
         "\"prepack_timed\": false, \"cache_mirror_update_timed\": false},\n"
      << "  \"timing_ms\": {\n"
      << "    \"hip_handoff_median\": " << median(times.handoff) << ",\n"
      << "    \"xrt_input_sync_median\": " << median(times.input_sync) << ",\n"
      << "    \"kernel_launch_wait_median\": " << median(times.kernel) << ",\n"
      << "    \"xrt_output_sync_median\": " << median(times.output_sync) << ",\n"
      << "    \"complete_score_lower_bound_median\": "
      << median(times.complete) << "\n  },\n"
      << "  \"correctness\": {\"score_passed\": "
      << (score_mismatches == 0 ? "true" : "false")
      << ", \"score_mismatches\": " << score_mismatches
      << ", \"nonfinite_scores\": " << nonfinite_scores
      << ", \"max_abs_error\": "
      << (nonfinite_scores == 0 ? std::to_string(max_abs) : "null")
      << ", \"top512_set_matches\": " << (set_matches ? "true" : "false")
      << ", \"top512_ordered_mismatches\": " << ordered_mismatches << "},\n"
      << "  \"concurrent_gpu\": {\"measured\": "
      << (pressure_measured ? "true" : "false")
      << ", \"pressure_pid\": " << args.pressure_pid
      << ", \"alive_before\": " << (pressure_before ? "true" : "false")
      << ", \"alive_after\": " << (pressure_after ? "true" : "false")
      << ", \"ready_marker\": \"" << json_escape(args.pressure_marker)
      << "\", \"ready_marker_valid\": " << (marker_valid ? "true" : "false")
      << ", \"process_executable\": \""
      << json_escape(pressure_executable) << "\""
      << ", \"process_command\": \"" << json_escape(pressure_command)
      << "\""
      << ", \"gpu_busy_path\": \"" << json_escape(args.gpu_busy_path) << "\""
      << ", \"gpu_busy_samples\": " << gpu_busy.size()
      << ", \"gpu_busy_median_percent\": "
      << (gpu_busy.empty() ? 0.0 : busy_median)
      << ", \"min_gpu_busy_percent\": " << args.min_gpu_busy_percent
      << "},\n"
      << "  \"go_eligible\": false,\n"
      << "  \"go_blockers\": [\"score-only lower bound\", "
         "\"top512 is CPU validation only\", \"prepack cost omitted\", "
         "\"persistent BF16 cache-mirror update cost omitted\"]\n"
      << "}\n";
  return out.str();
}

int run(const Args &args) {
  const auto meta = read_exact<std::uint16_t>(args.meta, kMetaBytes);
  const auto cache =
      read_exact<std::uint16_t>(args.cache_scale, kCacheScaleBytes);
  const auto expected =
      read_exact<float>(args.expected_scores, kScoreBytes);
  const auto expected_top = read_exact<std::uint32_t>(
      args.expected_top512, kTopK * sizeof(std::uint32_t));
  const auto insts = read_all(args.insts);

  HipRuntime hip(args.hip_lib);
  hip.stage(meta.data(), kMetaBytes);

  xrt::device device(args.device);
  xrt::xclbin xclbin(args.xclbin);
  device.register_xclbin(xclbin);
  const auto kernels = xclbin.get_kernels();
  if (kernels.empty())
    throw std::runtime_error("xclbin contains no kernels");
  const std::string kernel_name = kernels.front().get_name();
  xrt::hw_context context(device, xclbin.get_uuid());
  xrt::kernel kernel(context, kernel_name);

  xrt::bo bo_insts(device, insts.size(), xrt::bo::flags::cacheable,
                   kernel.group_id(1));
  xrt::bo bo_meta(device, kMetaBytes, xrt::bo::flags::host_only,
                  kernel.group_id(3));
  xrt::bo bo_cache(device, kCacheScaleBytes, xrt::bo::flags::host_only,
                   kernel.group_id(4));
  xrt::bo bo_scores(device, kScoreBytes, xrt::bo::flags::host_only,
                    kernel.group_id(5));
  // The standard MLIR_AIE metadata exposes two trailing control/trace BO
  // slots even when tracing is disabled.  They are inert but must still be
  // supplied to the XRT kernel call.
  xrt::bo bo_control(device, 8, xrt::bo::flags::host_only,
                     kernel.group_id(6));
  xrt::bo bo_trace(device, 1, xrt::bo::flags::host_only,
                   kernel.group_id(7));

  auto *insts_map = bo_insts.map<std::uint8_t *>();
  auto *meta_map = bo_meta.map<std::uint8_t *>();
  auto *cache_map = bo_cache.map<std::uint8_t *>();
  auto *score_map = bo_scores.map<float *>();
  auto *control_map = bo_control.map<std::uint8_t *>();
  auto *trace_map = bo_trace.map<std::uint8_t *>();
  std::memcpy(insts_map, insts.data(), insts.size());
  std::memcpy(cache_map, cache.data(), kCacheScaleBytes);
  std::memset(score_map, 0, kScoreBytes);
  std::memset(control_map, 0, 8);
  std::memset(trace_map, 0, 1);
  bo_insts.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_cache.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_scores.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_control.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_trace.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  Timings times;
  std::vector<double> gpu_busy;
  const int total = args.warmup + args.iterations;
  const bool marker_valid = pressure_marker_valid(args);
  const bool pressure_before = process_alive(args.pressure_pid);
  const std::string pressure_command = process_cmdline(args.pressure_pid);
  const std::string pressure_executable = process_executable(args.pressure_pid);
  for (int iteration = 0; iteration < total; ++iteration) {
    const auto busy_before = read_gpu_busy(args.gpu_busy_path);
    const auto full_start = Clock::now();
    hip.copy_to_host(meta_map);
    const auto handoff_done = Clock::now();
    bo_meta.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const auto input_done = Clock::now();
    auto handle = kernel(3, bo_insts, static_cast<std::uint32_t>(insts.size()),
                         bo_meta, bo_cache, bo_scores, bo_control, bo_trace);
    handle.wait();
    const auto kernel_done = Clock::now();
    bo_scores.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const auto output_done = Clock::now();
    const auto busy_after = read_gpu_busy(args.gpu_busy_path);
    if (iteration >= args.warmup) {
      times.handoff.push_back(milliseconds(full_start, handoff_done));
      times.input_sync.push_back(milliseconds(handoff_done, input_done));
      times.kernel.push_back(milliseconds(input_done, kernel_done));
      times.output_sync.push_back(milliseconds(kernel_done, output_done));
      times.complete.push_back(milliseconds(full_start, output_done));
      if (busy_before)
        gpu_busy.push_back(*busy_before);
      if (busy_after)
        gpu_busy.push_back(*busy_after);
    }
  }
  const bool pressure_after = process_alive(args.pressure_pid);
  const std::string json = result_json(args, kernel_name, times, score_map,
                                       expected, expected_top, pressure_before,
                                       pressure_after, gpu_busy, marker_valid,
                                       pressure_command, pressure_executable);
  write_text(args.report, json);
  std::cout << json;
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  std::string report;
  try {
    const Args args = parse_args(argc, argv);
    report = args.report;
    return run(args);
  } catch (const std::exception &error) {
    const std::string json =
        std::string("{\n  \"schema\": \"c4-npu-score-probe/v1\",\n") +
        "  \"status\": \"ERROR\",\n  \"real_xrt_hardware\": false,\n" +
        "  \"go_eligible\": false,\n  \"error\": \"" +
        json_escape(error.what()) + "\"\n}\n";
    if (!report.empty()) {
      try {
        write_text(report, json);
      } catch (...) {
      }
    }
    std::cerr << json;
    return 2;
  }
}
