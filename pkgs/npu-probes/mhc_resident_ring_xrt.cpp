// Resident XDNA/AIE shared-BO handoff probe.
//
// Exactly one XRT kernel command is submitted before the timed loop.  The
// timed loop performs only CPU stores to the persistently mapped input BO and
// CPU loads from the persistently mapped output BO.  There is no per-item XRT
// launch, wait, ioctl, BO sync, or host memcpy.

#include <xrt/experimental/xrt_xclbin.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr std::size_t kSlots = 256;
constexpr std::size_t kSlotWords = 16;
constexpr std::size_t kRingWords = kSlots * kSlotWords;
constexpr std::size_t kCommitWord = kSlotWords - 1;
constexpr double kHaloMhcP95Ms = 0.038169;
constexpr std::size_t kHcFnBytes = 1572864;
using Clock = std::chrono::steady_clock;

struct Args {
  std::string xclbin;
  std::string insts;
  std::string report;
  int device = 0;
  int warmup = 10;
  int samples = 50;
  int item_timeout_ms = 250;
};

std::string json_escape(const std::string &text) {
  std::ostringstream out;
  for (const unsigned char c : text) {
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
    throw std::runtime_error("cannot create report: " + path);
  stream << text;
  if (!stream)
    throw std::runtime_error("cannot write report: " + path);
}

std::vector<std::uint8_t> read_all(const std::string &path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream)
    throw std::runtime_error("cannot open input: " + path);
  const auto end = stream.tellg();
  if (end <= 0)
    throw std::runtime_error("empty input: " + path);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
  stream.seekg(0);
  stream.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
  if (!stream)
    throw std::runtime_error("short read: " + path);
  return bytes;
}

Args parse_args(int argc, char **argv) {
  Args args;
  std::map<std::string, std::string *> strings = {
      {"--xclbin", &args.xclbin}, {"--insts", &args.insts},
      {"--report", &args.report}};
  for (int index = 1; index < argc; ++index) {
    const std::string key = argv[index];
    if (index + 1 >= argc)
      throw std::runtime_error("missing value for " + key);
    const std::string value = argv[++index];
    if (const auto it = strings.find(key); it != strings.end())
      *it->second = value;
    else if (key == "--device")
      args.device = std::stoi(value);
    else if (key == "--warmup")
      args.warmup = std::stoi(value);
    else if (key == "--samples")
      args.samples = std::stoi(value);
    else if (key == "--item-timeout-ms")
      args.item_timeout_ms = std::stoi(value);
    else
      throw std::runtime_error("unknown argument: " + key);
  }
  for (const auto &[name, value] : strings)
    if (value->empty())
      throw std::runtime_error("required argument missing: " + name);
  if (args.device < 0 || args.warmup < 1 || args.samples < 20 ||
      args.warmup + args.samples >= static_cast<int>(kSlots) ||
      args.item_timeout_ms < 1 || args.item_timeout_ms > 1000)
    throw std::runtime_error("invalid bounded numeric argument");
  if (args.report == "/tmp" || args.report.rfind("/tmp/", 0) == 0)
    throw std::runtime_error("never write probe artifacts under /tmp");
  return args;
}

double pctl(std::vector<double> values, double fraction) {
  if (values.empty()) return std::nan("");
  std::sort(values.begin(), values.end());
  const auto index = static_cast<std::size_t>(
      std::ceil(fraction * static_cast<double>(values.size()))) - 1;
  return values.at(index);
}

double median(std::vector<double> values) {
  if (values.empty()) return std::nan("");
  std::sort(values.begin(), values.end());
  const auto mid = values.size() / 2;
  return values.size() & 1 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
}

std::string array_json(const std::vector<double> &values) {
  std::ostringstream out;
  out << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index) out << ',';
    out << std::fixed << std::setprecision(9) << values[index];
  }
  out << ']';
  return out.str();
}

void publish(volatile std::uint32_t *slot, std::uint32_t seq) {
  const std::uint32_t payload = seq * 0x9e3779b9u + 0x243f6a88u;
  slot[kCommitWord] = 0;
  std::atomic_thread_fence(std::memory_order_release);
  slot[0] = seq;
  slot[1] = ~seq;
  slot[2] = payload;
  slot[3] = ~payload;
  for (std::size_t word = 4; word < kCommitWord; ++word)
    slot[word] = payload + static_cast<std::uint32_t>(word);
  std::atomic_thread_fence(std::memory_order_release);
  slot[kCommitWord] = seq;
}

bool completion_valid(const volatile std::uint32_t *slot,
                      std::uint32_t seq) {
  if (slot[kCommitWord] != seq)
    return false;
  std::atomic_thread_fence(std::memory_order_acquire);
  const std::uint32_t payload = seq * 0x9e3779b9u + 0x243f6a88u;
  return slot[0] == seq && slot[1] == ~seq && slot[2] == payload &&
         slot[3] == ~payload && slot[kCommitWord] == seq;
}

std::string result_json(const Args &args, const std::string &kernel_name,
                        const std::vector<double> &samples, bool preloaded_visible,
                        bool visible_after_sync, bool coherent,
                        const std::string &failure_stage) {
  const double p50 = median(samples);
  const double p95 = pctl(samples, 0.95);
  const double required_hc_fn_gbps =
      static_cast<double>(kHcFnBytes) / (kHaloMhcP95Ms * 1.0e6);
  const bool clears = coherent && p95 < kHaloMhcP95Ms;
  std::ostringstream out;
  out << std::fixed << std::setprecision(9)
      << "{\n  \"schema\": \"mhc-xdna-resident-ring/v1\",\n"
      << "  \"status\": \"" << (coherent ? "PASS" : "FAIL") << "\",\n"
      << "  \"producer\": \"cpu-mapped-xrt-bo\",\n"
      << "  \"kernel\": \"" << json_escape(kernel_name) << "\",\n"
      << "  \"warmup\": " << args.warmup << ",\n"
      << "  \"sample_count\": " << samples.size() << ",\n"
      << "  \"ring\": {\"slots\": " << kSlots
      << ", \"slot_bytes\": " << kSlotWords * sizeof(std::uint32_t)
      << ", \"sequence_owned\": true, \"commit_word_last\": true},\n"
      << "  \"timed_loop\": {\"xrt_kernel_submissions\": 0, "
         "\"xrt_wait_calls\": 0, \"bo_sync_calls\": 0, "
         "\"host_memcpy_calls\": 0, \"host_ioctl_calls\": 0},\n"
      << "  \"whole_process_xrt_kernel_submissions\": 1,\n"
      << "  \"preloaded_round_trip_visible_without_output_sync\": "
      << (preloaded_visible ? "true" : "false") << ",\n"
      << "  \"preloaded_round_trip_visible_after_diagnostic_output_sync\": "
      << (visible_after_sync ? "true" : "false") << ",\n"
      << "  \"diagnostic_post_failure_bo_sync_calls\": "
      << (preloaded_visible ? 0 : 1) << ",\n"
      << "  \"shared_bo_coherent_without_timed_sync\": "
      << (coherent ? "true" : "false") << ",\n"
      << "  \"failure_stage\": \"" << json_escape(failure_stage) << "\",\n"
      << "  \"handoff_ms\": {\"p50\": ";
  if (samples.empty()) out << "null"; else out << p50;
  out << ", \"p95\": ";
  if (samples.empty()) out << "null"; else out << p95;
  out
      << ", \"samples\": " << array_json(samples) << "},\n"
      << "  \"halo_fused_mhc_p95_ms\": " << kHaloMhcP95Ms << ",\n"
      << "  \"handoff_clears_halo_mhc\": " << (clears ? "true" : "false")
      << ",\n"
      << "  \"hc_fn_required_bytes\": " << kHcFnBytes << ",\n"
      << "  \"hc_fn_one_way_bandwidth_required_gbps_at_halo_p95\": "
      << required_hc_fn_gbps << ",\n"
      << "  \"gpu_direct_attempted\": false,\n"
      << "  \"go_eligible\": false,\n"
      << "  \"go_blockers\": [\"CPU producer only\", "
         "\"direct HIP-to-XDNA coherence not proved\", "
         "\"1,572,864-byte hc_fn transfer not measured\", "
         "\"exact mHC not implemented\"]\n}\n";
  return out.str();
}

int run(const Args &args) {
  const auto insts = read_all(args.insts);
  xrt::device device(args.device);
  xrt::xclbin xclbin(args.xclbin);
  device.register_xclbin(xclbin);
  const auto kernels = xclbin.get_kernels();
  if (kernels.empty())
    throw std::runtime_error("xclbin contains no kernels");
  const std::string kernel_name = kernels.front().get_name();
  xrt::hw_context context(device, xclbin.get_uuid());
  xrt::kernel kernel(context, kernel_name);

  xrt::bo instructions(device, insts.size(), xrt::bo::flags::cacheable,
                       kernel.group_id(1));
  const auto ring_bytes = kRingWords * sizeof(std::uint32_t);
  xrt::bo input(device, ring_bytes, xrt::bo::flags::host_only,
                kernel.group_id(3));
  xrt::bo output(device, ring_bytes, xrt::bo::flags::host_only,
                 kernel.group_id(4));
  // The standard MLIR_AIE dispatch ABI exposes five tensor/control slots.
  xrt::bo unused0(device, 4, xrt::bo::flags::host_only, kernel.group_id(5));
  xrt::bo unused1(device, 4, xrt::bo::flags::host_only, kernel.group_id(6));
  xrt::bo unused2(device, 4, xrt::bo::flags::host_only, kernel.group_id(7));

  auto *inst_map = instructions.map<std::uint8_t *>();
  auto *input_map = input.map<std::uint32_t *>();
  auto *output_map = output.map<std::uint32_t *>();
  std::memcpy(inst_map, insts.data(), insts.size());
  std::memset(input_map, 0, ring_bytes);
  std::memset(output_map, 0, ring_bytes);
  constexpr std::uint32_t preload_seq = 0x80000001u;
  publish(input_map, preload_seq);
  std::memset(unused0.map<void *>(), 0, 4);
  std::memset(unused1.map<void *>(), 0, 4);
  std::memset(unused2.map<void *>(), 0, 4);
  instructions.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  input.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  output.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  unused0.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  unused1.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  unused2.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  // Sole submission.  It remains live throughout every measured item.
  auto command = kernel(3, instructions, static_cast<std::uint32_t>(insts.size()),
                        input, output, unused0, unused1, unused2);

  volatile std::uint32_t *input_volatile = input_map;
  volatile std::uint32_t *output_volatile = output_map;
  const auto preload_deadline =
      Clock::now() + std::chrono::milliseconds(args.item_timeout_ms);
  while (!completion_valid(output_volatile, preload_seq)) {
    if (Clock::now() >= preload_deadline) {
      // This is a post-failure discriminator, outside any timed item loop.
      // If the preloaded sentinel appears only after this explicit sync, the
      // AIE graph is correct but persistent CPU polling is not coherent.
      command.wait();
      output.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const bool after_sync = completion_valid(output_volatile, preload_seq);
      const std::string json = result_json(
          args, kernel_name, {}, false, after_sync, false,
          after_sync ? "output-requires-bo-sync" : "preloaded-round-trip");
      write_text(args.report, json);
      std::cout << json;
      return 1;
    }
    std::this_thread::yield();
  }

  std::vector<double> times;
  const int total = args.warmup + args.samples;
  for (int iteration = 0; iteration < total; ++iteration) {
    const std::uint32_t seq = static_cast<std::uint32_t>(iteration + 1);
    volatile std::uint32_t *input_slot =
        input_volatile + static_cast<std::size_t>(seq) * kSlotWords;
    const volatile std::uint32_t *output_slot =
        output_volatile + static_cast<std::size_t>(seq) * kSlotWords;
    const auto start = Clock::now();
    publish(input_slot, seq);
    const auto deadline = start + std::chrono::milliseconds(args.item_timeout_ms);
    while (!completion_valid(output_slot, seq)) {
      if (Clock::now() >= deadline) {
        const std::string json = result_json(
            args, kernel_name, times, true, false, false,
            "dynamic-cpu-publication");
        write_text(args.report, json);
        std::cout << json;
        return 1;
      }
      std::this_thread::yield();
    }
    const auto stop = Clock::now();
    if (iteration >= args.warmup)
      times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
  }

  // Outside the timed loop.  This proves the finite persistent command also
  // completed normally; the outer controller supplies the hard process timeout.
  command.wait();
  const std::string json =
      result_json(args, kernel_name, times, true, false, true, "");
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
        std::string("{\n  \"schema\": \"mhc-xdna-resident-ring/v1\",\n") +
        "  \"status\": \"ERROR\",\n  \"go_eligible\": false,\n" +
        "  \"error\": \"" + json_escape(error.what()) + "\"\n}\n";
    if (!report.empty()) {
      try { write_text(report, json); } catch (...) {}
    }
    std::cerr << json;
    return 2;
  }
}
