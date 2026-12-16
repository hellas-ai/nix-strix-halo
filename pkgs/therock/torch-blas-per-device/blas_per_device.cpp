// Per-device BLAS backend for torch on a mixed-ISA ROCm process (gfx1151 iGPU + gfx1030 V620).
//
// torch's at::Context::blasPreferredBackend() falls back GLOBALLY to rocBLAS ("Cublas") when any visible device lacks
// hipBLASLt support, which slows every iGPU GEMM 1.6-3x once a V620 is visible. This LD_PRELOAD shim exports the same
// symbol and answers per call from the CURRENT device: hipBLASLt ("Cublaslt") on devices whose arch is in
// GLM_BLAS_LT_ARCHS (default "gfx1151"), rocBLAS elsewhere. torch's own setter is unaffected; this only replaces the
// query. BlasBackend enum (torch 2.13): Default=0, Cublas=1, Cublaslt=2, Ck=3.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <atomic>

namespace {
struct Props;  // opaque
typedef int (*get_device_fn)(int *);
typedef int (*get_arch_fn)(char *, int, int);
std::atomic<int8_t> cache[64];
std::atomic<bool> inited{false};

int8_t decide(int dev) {
    // hipDeviceGetAttribute has no arch-string attribute; use hipDeviceGetPCIBusId-free route: hipGetDeviceProperties
    // via the R0600 struct is ABI-fragile, so ask the runtime for the gcnArchName through hipDeviceGetName? No:
    // hipDeviceProp_t.gcnArchName offset differs by version. Use the stable C API hipDeviceGetAttribute with
    // hipDeviceAttributeGcnArchName? Not available. Fall back to ROCm's hipGetDeviceProperties and scan the struct
    // for the "gfx" string, which is robust to layout changes.
    static void *hip = dlopen("libamdhip64.so.7", RTLD_NOW | RTLD_NOLOAD);
    if (!hip) hip = dlopen("libamdhip64.so.7", RTLD_NOW);
    typedef int (*props_fn)(void *, int);
    static props_fn props = hip ? (props_fn)dlsym(hip, "hipGetDevicePropertiesR0600") : nullptr;
    if (!props && hip) props = (props_fn)dlsym(hip, "hipGetDeviceProperties");
    static char buf[16384];
    char arch[64] = {0};
    if (props && props(buf, dev) == 0) {
        for (size_t i = 0; i + 8 < sizeof(buf); ++i)
            if (buf[i] == 'g' && buf[i + 1] == 'f' && buf[i + 2] == 'x' && buf[i + 3] >= '0' && buf[i + 3] <= '9') {
                strncpy(arch, buf + i, sizeof(arch) - 1);
                break;
            }
    }
    const char *lt = getenv("GLM_BLAS_LT_ARCHS");
    if (!lt) lt = "gfx1151";
    // match the arch prefix (e.g. "gfx1151" vs "gfx1151:xnack-")
    char list[256];
    strncpy(list, lt, sizeof(list) - 1); list[sizeof(list) - 1] = 0;
    for (char *tok = strtok(list, ","); tok; tok = strtok(nullptr, ","))
        if (arch[0] && strncmp(arch, tok, strlen(tok)) == 0) return 2;  // Cublaslt (hipBLASLt)
    return 1;                                                           // Cublas (rocBLAS)
}
}  // namespace

extern "C" int8_t glm_blas_preferred_backend(void *self) __asm__("_ZN2at7Context20blasPreferredBackendEv");
extern "C" int8_t glm_blas_preferred_backend(void *) {
    static void *hip = dlopen("libamdhip64.so.7", RTLD_NOW);
    static get_device_fn get_device = hip ? (get_device_fn)dlsym(hip, "hipGetDevice") : nullptr;
    int dev = 0;
    if (get_device) get_device(&dev);
    if (dev < 0 || dev >= 64) return decide(dev < 0 ? 0 : dev);
    int8_t v = cache[dev].load(std::memory_order_relaxed);
    if (!v) { v = decide(dev); cache[dev].store(v, std::memory_order_relaxed); }
    return v;
}
