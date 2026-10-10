// Prospective diagnostic only. No activity callbacks, PMC, ioctl, or waits.
// The caller keeps every allocation alive until all captured graphs are gone.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>
#include <new>

namespace {
struct Clock {
  uint64_t* device = nullptr;
  uint64_t* host = nullptr;
  uint32_t* control = nullptr;
  uint32_t* constants = nullptr;  // pinned, immutable [0, 1, ..., slots]
  uint32_t markers = 0, slots = 0;
  int khz = 0;
};

// The disabled path still costs a captured kernel launch and a control load.
// One thread, one timestamp, no global append counter or publication race.
__global__ void stamp(Clock c, uint32_t marker) {
  const uint32_t selected = *c.control;
  if (selected && selected <= c.slots)
    c.device[size_t(selected - 1) * c.markers + marker] = wall_clock64();
}

void release(Clock* c) {
  if (!c) return;
  if (c->device) hipFree(c->device);
  if (c->control) hipFree(c->control);
  if (c->host) hipHostFree(c->host);
  if (c->constants) hipHostFree(c->constants);
  delete c;
}
}

extern "C" {
void* glm53_clock_create(uint32_t markers, uint32_t slots) {
  if (!markers || markers > 4096 || !slots || slots > 8) return nullptr;
  auto* c = new (std::nothrow) Clock;
  if (!c) return nullptr;
  c->markers = markers; c->slots = slots;
  const size_t bytes = size_t(markers) * slots * sizeof(uint64_t);
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&c->device), bytes) != hipSuccess ||
      hipMalloc(reinterpret_cast<void**>(&c->control), 4) != hipSuccess ||
      hipHostMalloc(reinterpret_cast<void**>(&c->host), bytes, hipHostMallocDefault) != hipSuccess ||
      hipHostMalloc(reinterpret_cast<void**>(&c->constants), (slots + 1) * 4, hipHostMallocDefault) != hipSuccess ||
      hipMemset(c->control, 0, 4) != hipSuccess ||
      hipDeviceGetAttribute(&c->khz, hipDeviceAttributeWallClockRate, device) != hipSuccess ||
      c->khz <= 0) { release(c); return nullptr; }
  for (uint32_t i = 0; i <= slots; ++i) c->constants[i] = i;
  memset(c->host, 0, bytes);
  return c;
}
int glm53_clock_stamp(void* handle, void* stream, uint32_t marker) {
  auto* c = static_cast<Clock*>(handle);
  if (!c || marker >= c->markers) return -1;
  hipLaunchKernelGGL(stamp, dim3(1), dim3(1), 0,
      static_cast<hipStream_t>(stream), *c, marker);
  return hipGetLastError() == hipSuccess ? 0 : -2;
}
int glm53_clock_select(void* handle, void* stream, uint32_t slot) {
  auto* c = static_cast<Clock*>(handle);
  if (!c || slot >= c->slots) return -1;
  const auto s = static_cast<hipStream_t>(stream);
  // Clear stale endpoints before this replay; both operations are outside it.
  if (hipMemsetAsync(c->device + size_t(slot) * c->markers, 0,
        size_t(c->markers) * 8, s) != hipSuccess) return -2;
  return hipMemcpyAsync(c->control, c->constants + slot + 1, 4,
      hipMemcpyHostToDevice, s) == hipSuccess ? 0 : -3;
}
int glm53_clock_snapshot(void* handle, void* stream, uint32_t slot) {
  auto* c = static_cast<Clock*>(handle);
  if (!c || slot >= c->slots) return -1;
  const auto s = static_cast<hipStream_t>(stream);
  // Must follow the actual graph replay and its existing alternate-stream joins.
  if (hipMemcpyAsync(c->control, c->constants, 4, hipMemcpyHostToDevice, s) != hipSuccess) return -2;
  return hipMemcpyAsync(c->host + size_t(slot) * c->markers,
      c->device + size_t(slot) * c->markers, size_t(c->markers) * 8,
      hipMemcpyDeviceToHost, s) == hipSuccess ? 0 : -3;
}
const uint64_t* glm53_clock_host(void* handle, uint32_t slot) {
  auto* c = static_cast<Clock*>(handle);
  return c && slot < c->slots ? c->host + size_t(slot) * c->markers : nullptr;
}
int glm53_clock_khz(void* handle) { return static_cast<Clock*>(handle)->khz; }
// Explicit lifecycle only: no implicit destructor while graphs retain pointers.
void glm53_clock_destroy(void* handle) { release(static_cast<Clock*>(handle)); }
}
