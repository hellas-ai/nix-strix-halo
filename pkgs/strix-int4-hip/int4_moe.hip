#include "int4_moe.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kGroupSize = 128;
constexpr int kPack = 8;
constexpr int kWave = 32;
constexpr int kValuesPerLane = 32;
constexpr int kValuesPerWaveTile = kWave * kValuesPerLane;  // 1024
constexpr int kPhaseW1 = 0;
constexpr int kPhaseW2 = 1;

enum class Target {
    gfx1030,
    gfx1151,
};

thread_local std::string g_last_error;
thread_local std::string g_device_name;
thread_local std::string g_device_arch;

int fail(const char *where, hipError_t error) {
    g_last_error = std::string(where) + ": " + hipGetErrorString(error);
    return -1;
}

int fail_message(const std::string &message) {
    g_last_error = message;
    return -1;
}

#define SI4_HIP_RETURN(call)                    \
    do {                                        \
        const hipError_t error_ = (call);       \
        if (error_ != hipSuccess) {             \
            return fail(#call, error_);         \
        }                                       \
    } while (false)

template <typename T>
int device_alloc(T **ptr, size_t count) {
    const hipError_t error =
        hipMalloc(reinterpret_cast<void **>(ptr), count * sizeof(T));
    return error == hipSuccess ? 0 : fail("hipMalloc", error);
}

template <typename T>
void safe_free(T *ptr) {
    if (ptr != nullptr) {
        (void) hipFree(ptr);
    }
}

std::string base_arch_name(const char *gcn_arch_name) {
    std::string arch = gcn_arch_name == nullptr ? "" : gcn_arch_name;
    const size_t suffix = arch.find(':');
    if (suffix != std::string::npos) {
        arch.resize(suffix);
    }
    return arch;
}

int detect_target(Target *target, hipDeviceProp_t *properties_out = nullptr) {
    int device = 0;
    hipDeviceProp_t properties = {};
    SI4_HIP_RETURN(hipGetDevice(&device));
    SI4_HIP_RETURN(hipGetDeviceProperties(&properties, device));
    const std::string arch = base_arch_name(properties.gcnArchName);
    if (arch == "gfx1030") {
        *target = Target::gfx1030;
    } else if (arch == "gfx1151") {
        *target = Target::gfx1151;
    } else {
        return fail_message(
            "unsupported GPU architecture '" + arch +
            "'; this fat binary contains gfx1030 and gfx1151");
    }
    if (properties.warpSize != kWave) {
        return fail_message(
            "the selected kernels require a physical wavefront size of 32");
    }
    if (properties_out != nullptr) {
        *properties_out = properties;
    }
    return 0;
}

__device__ __forceinline__ float wave_sum(float value) {
#pragma unroll
    for (int delta = kWave / 2; delta > 0; delta >>= 1) {
        value += __shfl_down(value, delta, kWave);
    }
    return value;
}

template <bool BF16>
__device__ __forceinline__ float scalar16_to_float(uint16_t bits) {
    if constexpr (BF16) {
        return __uint_as_float(uint32_t(bits) << 16);
    } else {
        const __half value = *reinterpret_cast<const __half *>(&bits);
        return __half2float(value);
    }
}

template <bool BF16>
__device__ __forceinline__ float2 pair16_to_float(uint32_t bits) {
    if constexpr (BF16) {
        return make_float2(
            __uint_as_float((bits & 0xffffu) << 16),
            __uint_as_float(bits & 0xffff0000u));
    } else {
        const __half2 value = *reinterpret_cast<const __half2 *>(&bits);
        return __half22float2(value);
    }
}

template <bool BF16>
__device__ __forceinline__ uint16_t float_to_scalar16(float value) {
    if constexpr (BF16) {
        const uint32_t bits = __float_as_uint(value);
        const uint32_t round_to_nearest_even =
            0x7fffu + ((bits >> 16) & 1u);
        return uint16_t((bits + round_to_nearest_even) >> 16);
    } else {
        const __half converted = __float2half_rn(value);
        return *reinterpret_cast<const uint16_t *>(&converted);
    }
}

/*
 * One lane consumes four adjacent packed words: 4 * 32 bits = one aligned
 * 128-bit weight load and 32 adjacent logical INT4 values.  Four neighboring
 * lanes therefore cover one complete group-128 unit and share its scale/zero.
 */
template <bool BF16>
__device__ __forceinline__ float dot8(
    uint32_t packed,
    const uint4 &activation,
    int unsigned_zero) {
    const float2 a01 = pair16_to_float<BF16>(activation.x);
    const float2 a23 = pair16_to_float<BF16>(activation.y);
    const float2 a45 = pair16_to_float<BF16>(activation.z);
    const float2 a67 = pair16_to_float<BF16>(activation.w);
    float sum = 0.0f;
    sum = fmaf(float((packed >> 0) & 0xf) - unsigned_zero, a01.x, sum);
    sum = fmaf(float((packed >> 4) & 0xf) - unsigned_zero, a01.y, sum);
    sum = fmaf(float((packed >> 8) & 0xf) - unsigned_zero, a23.x, sum);
    sum = fmaf(float((packed >> 12) & 0xf) - unsigned_zero, a23.y, sum);
    sum = fmaf(float((packed >> 16) & 0xf) - unsigned_zero, a45.x, sum);
    sum = fmaf(float((packed >> 20) & 0xf) - unsigned_zero, a45.y, sum);
    sum = fmaf(float((packed >> 24) & 0xf) - unsigned_zero, a67.x, sum);
    sum = fmaf(float((packed >> 28) & 0xf) - unsigned_zero, a67.y, sum);
    return sum;
}

__device__ __forceinline__ int output_zero(
    const int32_t *__restrict__ packed_zero,
    int row,
    int groups,
    int group,
    int lane) {
    int word = 0;
    if ((lane & 3) == 0) {
        word = packed_zero[(row / kPack) * groups + group];
    }
    word = __shfl(word, lane & ~3, kWave);
    return (uint32_t(word) >> (4 * (row & (kPack - 1)))) & 0xf;
}

template <bool BF16>
__device__ __forceinline__ float output_scale(
    const uint16_t *__restrict__ scales,
    int row,
    int groups,
    int group,
    int lane) {
    float value = 0.0f;
    if ((lane & 3) == 0) {
        value = scalar16_to_float<BF16>(scales[row * groups + group]);
    }
    return __shfl(value, lane & ~3, kWave);
}

/*
 * Contiguous-block dequant GEMV, adapted from the same execution model as
 * llama.cpp MMVQ: one physical wave owns an output row, lanes walk contiguous
 * quant blocks, independent FP32 chains hide load/dequant latency, and the
 * final value is wave-reduced.  ROUTES reuses each streamed row for multiple
 * expert-sorted routing slots.
 */
template <int WAVES, int ROUTES, int ILP, bool BF16, bool PREFETCH = true>
__device__ __forceinline__ void w1_compute(
    const uint16_t *__restrict__ x,
    const int32_t *__restrict__ w1,
    const uint16_t *__restrict__ scales,
    const int32_t *__restrict__ zeros,
    const int32_t *__restrict__ slots,
    const int32_t *__restrict__ experts,
    uint16_t *__restrict__ intermediate,
    int k,
    int intermediate_size,
    int topk,
    int num_blocks,
    int num_slots) {
    const int lane = int(threadIdx.x);
    const int wave = int(threadIdx.y);
    const int schedule_block = int(blockIdx.y);
    const int row = int(blockIdx.x) * WAVES + wave;
    if (schedule_block >= num_blocks || row >= intermediate_size) {
        return;
    }

    const int expert = experts[schedule_block];
    int slot[ROUTES];
    bool valid[ROUTES];
#pragma unroll
    for (int route = 0; route < ROUTES; ++route) {
        slot[route] = slots[schedule_block * ROUTES + route];
        valid[route] = unsigned(slot[route]) < unsigned(num_slots);
    }

    float gate[ROUTES][ILP] = {};
    float up[ROUTES][ILP] = {};
    const int groups = k / kGroupSize;
    const size_t row_stride = k / kPack;
    const size_t expert_stride =
        size_t(2) * intermediate_size * row_stride;
    const int32_t *gate_row =
        w1 + size_t(expert) * expert_stride + size_t(row) * row_stride;
    const int32_t *up_row =
        gate_row + size_t(intermediate_size) * row_stride;
    const uint4 *gate_vec = reinterpret_cast<const uint4 *>(gate_row);
    const uint4 *up_vec = reinterpret_cast<const uint4 *>(up_row);
    const uint16_t *expert_scales =
        scales + size_t(expert) * (2 * intermediate_size) * groups;
    const int32_t *expert_zeros =
        zeros + size_t(expert) * ((2 * intermediate_size) / kPack) * groups;

    uint4 gate_current = {};
    uint4 up_current = {};
    float gate_scale_current = 0.0f;
    float up_scale_current = 0.0f;
    int gate_zero_current = 0;
    int up_zero_current = 0;
    if constexpr (PREFETCH) {
        gate_current = gate_vec[lane];
        up_current = up_vec[lane];
        gate_scale_current =
            output_scale<BF16>(expert_scales, row, groups, lane / 4, lane);
        up_scale_current = output_scale<BF16>(
            expert_scales, intermediate_size + row, groups, lane / 4, lane);
        gate_zero_current =
            output_zero(expert_zeros, row, groups, lane / 4, lane);
        up_zero_current = output_zero(
            expert_zeros, intermediate_size + row, groups, lane / 4, lane);
    }
    const int tiles = k / kValuesPerWaveTile;

#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        uint4 gate_next = {};
        uint4 up_next = {};
        float gate_scale_next = 0.0f;
        float up_scale_next = 0.0f;
        int gate_zero_next = 0;
        int up_zero_next = 0;
        if constexpr (PREFETCH) {
            if (tile + 1 < tiles) {
                const int next_group = (tile + 1) * 8 + lane / 4;
                gate_next = gate_vec[(tile + 1) * kWave + lane];
                up_next = up_vec[(tile + 1) * kWave + lane];
                gate_scale_next = output_scale<BF16>(
                    expert_scales, row, groups, next_group, lane);
                up_scale_next = output_scale<BF16>(
                    expert_scales, intermediate_size + row, groups, next_group,
                    lane);
                gate_zero_next =
                    output_zero(expert_zeros, row, groups, next_group, lane);
                up_zero_next = output_zero(
                    expert_zeros, intermediate_size + row, groups, next_group,
                    lane);
            }
        } else {
            const int group = tile * 8 + lane / 4;
            gate_current = gate_vec[tile * kWave + lane];
            up_current = up_vec[tile * kWave + lane];
            gate_scale_current =
                output_scale<BF16>(expert_scales, row, groups, group, lane);
            up_scale_current = output_scale<BF16>(
                expert_scales, intermediate_size + row, groups, group, lane);
            gate_zero_current =
                output_zero(expert_zeros, row, groups, group, lane);
            up_zero_current = output_zero(
                expert_zeros, intermediate_size + row, groups, group, lane);
        }

#pragma unroll
        for (int route = 0; route < ROUTES; ++route) {
            if (!valid[route]) {
                continue;
            }
            const int input_row = slot[route] / topk;
            const uint16_t *x_lane =
                x + size_t(input_row) * k +
                tile * kValuesPerWaveTile + lane * kValuesPerLane;
            const uint4 *activation =
                reinterpret_cast<const uint4 *>(x_lane);
            const uint4 a0 = activation[0];
            const uint4 a1 = activation[1];
            const uint4 a2 = activation[2];
            const uint4 a3 = activation[3];
            gate[route][0 % ILP] += gate_scale_current *
                dot8<BF16>(gate_current.x, a0, gate_zero_current);
            gate[route][1 % ILP] += gate_scale_current *
                dot8<BF16>(gate_current.y, a1, gate_zero_current);
            gate[route][2 % ILP] += gate_scale_current *
                dot8<BF16>(gate_current.z, a2, gate_zero_current);
            gate[route][3 % ILP] += gate_scale_current *
                dot8<BF16>(gate_current.w, a3, gate_zero_current);
            up[route][0 % ILP] += up_scale_current *
                dot8<BF16>(up_current.x, a0, up_zero_current);
            up[route][1 % ILP] += up_scale_current *
                dot8<BF16>(up_current.y, a1, up_zero_current);
            up[route][2 % ILP] += up_scale_current *
                dot8<BF16>(up_current.z, a2, up_zero_current);
            up[route][3 % ILP] += up_scale_current *
                dot8<BF16>(up_current.w, a3, up_zero_current);
        }

        if constexpr (PREFETCH) {
            gate_current = gate_next;
            up_current = up_next;
            gate_scale_current = gate_scale_next;
            up_scale_current = up_scale_next;
            gate_zero_current = gate_zero_next;
            up_zero_current = up_zero_next;
        }
    }

#pragma unroll
    for (int route = 0; route < ROUTES; ++route) {
        if (!valid[route]) {
            continue;
        }
        float gate_total = 0.0f;
        float up_total = 0.0f;
#pragma unroll
        for (int part = 0; part < ILP; ++part) {
            gate_total += gate[route][part];
            up_total += up[route][part];
        }
        gate_total = wave_sum(gate_total);
        up_total = wave_sum(up_total);
        if (lane == 0) {
            const float silu = gate_total / (1.0f + expf(-gate_total));
            intermediate[size_t(slot[route]) * intermediate_size + row] =
                float_to_scalar16<BF16>(silu * up_total);
        }
    }
}

template <int WAVES, int ROUTES, int ILP, bool BF16, bool PREFETCH = true>
__device__ __forceinline__ void w2_compute(
    const uint16_t *__restrict__ intermediate,
    const int32_t *__restrict__ w2,
    const uint16_t *__restrict__ scales,
    const int32_t *__restrict__ zeros,
    const float *__restrict__ route_weights,
    const int32_t *__restrict__ slots,
    const int32_t *__restrict__ experts,
    float *__restrict__ out,
    int k,
    int intermediate_size,
    int topk,
    int num_blocks,
    int num_slots) {
    const int lane = int(threadIdx.x);
    const int wave = int(threadIdx.y);
    const int schedule_block = int(blockIdx.y);
    const int row = int(blockIdx.x) * WAVES + wave;
    if (schedule_block >= num_blocks || row >= k) {
        return;
    }

    const int expert = experts[schedule_block];
    int slot[ROUTES];
    bool valid[ROUTES];
#pragma unroll
    for (int route = 0; route < ROUTES; ++route) {
        slot[route] = slots[schedule_block * ROUTES + route];
        valid[route] = unsigned(slot[route]) < unsigned(num_slots);
    }

    float accumulator[ROUTES][ILP] = {};
    const int groups = intermediate_size / kGroupSize;
    const size_t row_stride = intermediate_size / kPack;
    const size_t expert_stride = size_t(k) * row_stride;
    const int32_t *weight_row =
        w2 + size_t(expert) * expert_stride + size_t(row) * row_stride;
    const uint4 *weight_vec =
        reinterpret_cast<const uint4 *>(weight_row);
    const uint16_t *expert_scales =
        scales + size_t(expert) * k * groups;
    const int32_t *expert_zeros =
        zeros + size_t(expert) * (k / kPack) * groups;

    uint4 weight_current = {};
    float scale_current = 0.0f;
    int zero_current = 0;
    if constexpr (PREFETCH) {
        weight_current = weight_vec[lane];
        scale_current =
            output_scale<BF16>(expert_scales, row, groups, lane / 4, lane);
        zero_current =
            output_zero(expert_zeros, row, groups, lane / 4, lane);
    }
    const int tiles = intermediate_size / kValuesPerWaveTile;

#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        uint4 weight_next = {};
        float scale_next = 0.0f;
        int zero_next = 0;
        if constexpr (PREFETCH) {
            if (tile + 1 < tiles) {
                const int next_group = (tile + 1) * 8 + lane / 4;
                weight_next = weight_vec[(tile + 1) * kWave + lane];
                scale_next = output_scale<BF16>(
                    expert_scales, row, groups, next_group, lane);
                zero_next =
                    output_zero(expert_zeros, row, groups, next_group, lane);
            }
        } else {
            const int group = tile * 8 + lane / 4;
            weight_current = weight_vec[tile * kWave + lane];
            scale_current =
                output_scale<BF16>(expert_scales, row, groups, group, lane);
            zero_current =
                output_zero(expert_zeros, row, groups, group, lane);
        }

#pragma unroll
        for (int route = 0; route < ROUTES; ++route) {
            if (!valid[route]) {
                continue;
            }
            const uint16_t *activation_lane =
                intermediate + size_t(slot[route]) * intermediate_size +
                tile * kValuesPerWaveTile + lane * kValuesPerLane;
            const uint4 *activation =
                reinterpret_cast<const uint4 *>(activation_lane);
            const uint4 a0 = activation[0];
            const uint4 a1 = activation[1];
            const uint4 a2 = activation[2];
            const uint4 a3 = activation[3];
            accumulator[route][0 % ILP] += scale_current *
                dot8<BF16>(weight_current.x, a0, zero_current);
            accumulator[route][1 % ILP] += scale_current *
                dot8<BF16>(weight_current.y, a1, zero_current);
            accumulator[route][2 % ILP] += scale_current *
                dot8<BF16>(weight_current.z, a2, zero_current);
            accumulator[route][3 % ILP] += scale_current *
                dot8<BF16>(weight_current.w, a3, zero_current);
        }

        if constexpr (PREFETCH) {
            weight_current = weight_next;
            scale_current = scale_next;
            zero_current = zero_next;
        }
    }

#pragma unroll
    for (int route = 0; route < ROUTES; ++route) {
        if (!valid[route]) {
            continue;
        }
        float total = 0.0f;
#pragma unroll
        for (int part = 0; part < ILP; ++part) {
            total += accumulator[route][part];
        }
        total = wave_sum(total);
        if (lane == 0) {
            const int output_token = slot[route] / topk;
            atomicAdd(
                out + size_t(output_token) * k + row,
                total * route_weights[slot[route]]);
        }
    }
}

/*
 * Architecture selection never occurs in device code. The gfx1030 path has a
 * singleton entry plus isolated repeated-route companions; gfx1151 retains
 * its single architecture entry. The projection selector is launch-uniform
 * and chooses W1 or W2.
 *
 * gfx1030 / RDNA2:
 *   - 8 wave32 rows/block (256 threads)
 *   - 1 routing slot per streamed weight row
 *   - 2 independent FP32 dependency chains
 *
 * Decode normally selects each expert once.  Keeping one route per block
 * avoids reserving accumulator arrays for three invalid routes and leaves
 * enough VGPRs for more resident waves to cover GDDR6 latency.
 */
__global__ __launch_bounds__(256, 2) void moe_int4_gemv_gfx1030(
    const uint16_t *__restrict__ activation,
    const int32_t *__restrict__ weight,
    const uint16_t *__restrict__ scales,
    const int32_t *__restrict__ zeros,
    const float *__restrict__ route_weights,
    const int32_t *__restrict__ slots,
    const int32_t *__restrict__ experts,
    uint16_t *__restrict__ intermediate,
    float *__restrict__ out,
    int k,
    int intermediate_size,
    int topk,
    int num_blocks,
    int num_slots,
    int phase,
    int storage_kind) {
    if (phase == kPhaseW1) {
        if (storage_kind == SI4_STORAGE_BF16) {
            w1_compute<8, 1, 2, true, false>(
                activation, weight, scales, zeros, slots, experts,
                intermediate, k, intermediate_size, topk, num_blocks,
                num_slots);
        } else {
            w1_compute<8, 1, 2, false, false>(
                activation, weight, scales, zeros, slots, experts,
                intermediate, k, intermediate_size, topk, num_blocks,
                num_slots);
        }
    } else {
        if (storage_kind == SI4_STORAGE_BF16) {
            w2_compute<8, 1, 2, true, false>(
                activation, weight, scales, zeros, route_weights, slots,
                experts, out, k, intermediate_size, topk, num_blocks,
                num_slots);
        } else {
            w2_compute<8, 1, 2, false, false>(
                activation, weight, scales, zeros, route_weights, slots,
                experts, out, k, intermediate_size, topk, num_blocks,
                num_slots);
        }
    }
}

/*
 * Repeated-expert companion for gfx1030. The host sends only paired routes
 * here, so the singleton fast path above keeps its 113-VGPR footprint. One
 * accumulator chain per route gives two independent chains without restoring
 * the large four-route accumulator arrays.
 */
__global__ __launch_bounds__(256, 2) void moe_int4_gemv_gfx1030_reuse2(
    const uint16_t *__restrict__ activation,
    const int32_t *__restrict__ weight,
    const uint16_t *__restrict__ scales,
    const int32_t *__restrict__ zeros,
    const float *__restrict__ route_weights,
    const int32_t *__restrict__ slots,
    const int32_t *__restrict__ experts,
    uint16_t *__restrict__ intermediate,
    float *__restrict__ out,
    int k,
    int intermediate_size,
    int topk,
    int num_blocks,
    int num_slots,
    int phase,
    int storage_kind) {
    if (phase == kPhaseW1) {
        if (storage_kind == SI4_STORAGE_BF16) {
            w1_compute<8, 2, 1, true, false>(
                activation, weight, scales, zeros, slots, experts,
                intermediate, k, intermediate_size, topk, num_blocks,
                num_slots);
        } else {
            w1_compute<8, 2, 1, false, false>(
                activation, weight, scales, zeros, slots, experts,
                intermediate, k, intermediate_size, topk, num_blocks,
                num_slots);
        }
    } else {
        if (storage_kind == SI4_STORAGE_BF16) {
            w2_compute<8, 2, 1, true, false>(
                activation, weight, scales, zeros, route_weights, slots,
                experts, out, k, intermediate_size, topk, num_blocks,
                num_slots);
        } else {
            w2_compute<8, 2, 1, false, false>(
                activation, weight, scales, zeros, route_weights, slots,
                experts, out, k, intermediate_size, topk, num_blocks,
                num_slots);
        }
    }
}

__global__ __launch_bounds__(256, 2) void moe_int4_gemv_gfx1030_reuse4(
    const uint16_t *__restrict__ activation,
    const int32_t *__restrict__ weight,
    const uint16_t *__restrict__ scales,
    const int32_t *__restrict__ zeros,
    const float *__restrict__ route_weights,
    const int32_t *__restrict__ slots,
    const int32_t *__restrict__ experts,
    uint16_t *__restrict__ intermediate,
    float *__restrict__ out,
    int k,
    int intermediate_size,
    int topk,
    int num_blocks,
    int num_slots,
    int phase,
    int storage_kind) {
    if (phase == kPhaseW1) {
        if (storage_kind == SI4_STORAGE_BF16) {
            w1_compute<8, 4, 1, true, false>(
                activation, weight, scales, zeros, slots, experts,
                intermediate, k, intermediate_size, topk, num_blocks,
                num_slots);
        } else {
            w1_compute<8, 4, 1, false, false>(
                activation, weight, scales, zeros, slots, experts,
                intermediate, k, intermediate_size, topk, num_blocks,
                num_slots);
        }
    } else {
        if (storage_kind == SI4_STORAGE_BF16) {
            w2_compute<8, 4, 1, true, false>(
                activation, weight, scales, zeros, route_weights, slots,
                experts, out, k, intermediate_size, topk, num_blocks,
                num_slots);
        } else {
            w2_compute<8, 4, 1, false, false>(
                activation, weight, scales, zeros, route_weights, slots,
                experts, out, k, intermediate_size, topk, num_blocks,
                num_slots);
        }
    }
}

/*
 * High-multiplicity companion. It is dispatched only for full groups of
 * eight, or for 5-7 route tails once the batch has enough parallel blocks to
 * tolerate its lower occupancy.
 */
__global__ __launch_bounds__(256, 1) void moe_int4_gemv_gfx1030_reuse8(
    const uint16_t *__restrict__ activation,
    const int32_t *__restrict__ weight,
    const uint16_t *__restrict__ scales,
    const int32_t *__restrict__ zeros,
    const float *__restrict__ route_weights,
    const int32_t *__restrict__ slots,
    const int32_t *__restrict__ experts,
    uint16_t *__restrict__ intermediate,
    float *__restrict__ out,
    int k,
    int intermediate_size,
    int topk,
    int num_blocks,
    int num_slots,
    int phase,
    int storage_kind) {
    if (phase == kPhaseW1) {
        if (storage_kind == SI4_STORAGE_BF16) {
            w1_compute<8, 8, 1, true, false>(
                activation, weight, scales, zeros, slots, experts,
                intermediate, k, intermediate_size, topk, num_blocks,
                num_slots);
        } else {
            w1_compute<8, 8, 1, false, false>(
                activation, weight, scales, zeros, slots, experts,
                intermediate, k, intermediate_size, topk, num_blocks,
                num_slots);
        }
    } else {
        if (storage_kind == SI4_STORAGE_BF16) {
            w2_compute<8, 8, 1, true, false>(
                activation, weight, scales, zeros, route_weights, slots,
                experts, out, k, intermediate_size, topk, num_blocks,
                num_slots);
        } else {
            w2_compute<8, 8, 1, false, false>(
                activation, weight, scales, zeros, route_weights, slots,
                experts, out, k, intermediate_size, topk, num_blocks,
                num_slots);
        }
    }
}

/*
 * gfx1151 / RDNA3.5:
 *   - 4 wave32 rows/block (128 threads), with a two-block launch bound
 *   - 2 sorted routing slots per weight stream
 *   - 2 independent FP32 dependency chains
 *
 * The narrower block and live state trade some per-block reuse for materially
 * lower VGPR pressure and more resident blocks on the shared-LPDDR device.
 */
__global__ __launch_bounds__(128, 2) void moe_int4_gemv_gfx1151(
    const uint16_t *__restrict__ activation,
    const int32_t *__restrict__ weight,
    const uint16_t *__restrict__ scales,
    const int32_t *__restrict__ zeros,
    const float *__restrict__ route_weights,
    const int32_t *__restrict__ slots,
    const int32_t *__restrict__ experts,
    uint16_t *__restrict__ intermediate,
    float *__restrict__ out,
    int k,
    int intermediate_size,
    int topk,
    int num_blocks,
    int num_slots,
    int phase,
    int storage_kind) {
    if (phase == kPhaseW1) {
        if (storage_kind == SI4_STORAGE_BF16) {
            w1_compute<4, 2, 2, true>(
                activation, weight, scales, zeros, slots, experts,
                intermediate, k, intermediate_size, topk, num_blocks,
                num_slots);
        } else {
            w1_compute<4, 2, 2, false>(
                activation, weight, scales, zeros, slots, experts,
                intermediate, k, intermediate_size, topk, num_blocks,
                num_slots);
        }
    } else {
        if (storage_kind == SI4_STORAGE_BF16) {
            w2_compute<4, 2, 2, true>(
                activation, weight, scales, zeros, route_weights, slots,
                experts, out, k, intermediate_size, topk, num_blocks,
                num_slots);
        } else {
            w2_compute<4, 2, 2, false>(
                activation, weight, scales, zeros, route_weights, slots,
                experts, out, k, intermediate_size, topk, num_blocks,
                num_slots);
        }
    }
}

struct Route {
    int expert;
    int slot;
};

}  // namespace

struct si4_context {
    int experts = 0;
    int k = 0;
    int intermediate = 0;
    int topk = 0;
    int max_m = 0;
    int storage_kind = SI4_STORAGE_FP16;
    int m = 0;
    int num_slots = 0;
    int num_blocks = 0;
    int num_single_blocks = 0;
    int num_reuse2_blocks = 0;
    int num_reuse4_blocks = 0;
    int num_reuse8_blocks = 0;
    int active_experts = 0;
    int waves_per_block = 0;
    int routes_per_block = 0;
    Target target = Target::gfx1030;

    int32_t *w1 = nullptr;
    uint16_t *w1_scale = nullptr;
    int32_t *w1_zero = nullptr;
    int32_t *w2 = nullptr;
    uint16_t *w2_scale = nullptr;
    int32_t *w2_zero = nullptr;
    uint16_t *x = nullptr;
    float *route_weights = nullptr;
    int32_t *slots = nullptr;
    int32_t *expert_ids = nullptr;
    int32_t *reuse2_slots = nullptr;
    int32_t *reuse2_expert_ids = nullptr;
    int32_t *reuse4_slots = nullptr;
    int32_t *reuse4_expert_ids = nullptr;
    int32_t *reuse8_slots = nullptr;
    int32_t *reuse8_expert_ids = nullptr;
    uint16_t *intermediate_buffer = nullptr;
    float *out = nullptr;
    hipStream_t stream = nullptr;
};

namespace {

int launch_impl(si4_context *ctx) {
    if (ctx == nullptr || ctx->m <= 0 || ctx->num_blocks <= 0) {
        return fail_message("si4_launch called before si4_prepare");
    }
    SI4_HIP_RETURN(hipMemsetAsync(
        ctx->out, 0, size_t(ctx->m) * ctx->k * sizeof(float), ctx->stream));

    const dim3 block(kWave, ctx->waves_per_block);
    const unsigned grid1_x =
        (ctx->intermediate + ctx->waves_per_block - 1) /
        ctx->waves_per_block;
    if (ctx->target == Target::gfx1030) {
        if (ctx->num_single_blocks > 0) {
            const dim3 grid1(grid1_x, ctx->num_single_blocks);
            hipLaunchKernelGGL(
                moe_int4_gemv_gfx1030, grid1, block, 0, ctx->stream,
                ctx->x, ctx->w1, ctx->w1_scale, ctx->w1_zero,
                ctx->route_weights, ctx->slots, ctx->expert_ids,
                ctx->intermediate_buffer, ctx->out, ctx->k, ctx->intermediate,
                ctx->topk, ctx->num_single_blocks, ctx->num_slots, kPhaseW1,
                ctx->storage_kind);
        }
        if (ctx->num_reuse2_blocks > 0) {
            const dim3 grid1(grid1_x, ctx->num_reuse2_blocks);
            hipLaunchKernelGGL(
                moe_int4_gemv_gfx1030_reuse2, grid1, block, 0, ctx->stream,
                ctx->x, ctx->w1, ctx->w1_scale, ctx->w1_zero,
                ctx->route_weights, ctx->reuse2_slots,
                ctx->reuse2_expert_ids, ctx->intermediate_buffer, ctx->out,
                ctx->k, ctx->intermediate, ctx->topk,
                ctx->num_reuse2_blocks, ctx->num_slots, kPhaseW1,
                ctx->storage_kind);
        }
        if (ctx->num_reuse4_blocks > 0) {
            const dim3 grid1(grid1_x, ctx->num_reuse4_blocks);
            hipLaunchKernelGGL(
                moe_int4_gemv_gfx1030_reuse4, grid1, block, 0, ctx->stream,
                ctx->x, ctx->w1, ctx->w1_scale, ctx->w1_zero,
                ctx->route_weights, ctx->reuse4_slots,
                ctx->reuse4_expert_ids, ctx->intermediate_buffer, ctx->out,
                ctx->k, ctx->intermediate, ctx->topk,
                ctx->num_reuse4_blocks, ctx->num_slots, kPhaseW1,
                ctx->storage_kind);
        }
        if (ctx->num_reuse8_blocks > 0) {
            const dim3 grid1(grid1_x, ctx->num_reuse8_blocks);
            hipLaunchKernelGGL(
                moe_int4_gemv_gfx1030_reuse8, grid1, block, 0, ctx->stream,
                ctx->x, ctx->w1, ctx->w1_scale, ctx->w1_zero,
                ctx->route_weights, ctx->reuse8_slots,
                ctx->reuse8_expert_ids, ctx->intermediate_buffer, ctx->out,
                ctx->k, ctx->intermediate, ctx->topk,
                ctx->num_reuse8_blocks, ctx->num_slots, kPhaseW1,
                ctx->storage_kind);
        }
    } else {
        const dim3 grid1(grid1_x, ctx->num_blocks);
        hipLaunchKernelGGL(
            moe_int4_gemv_gfx1151, grid1, block, 0, ctx->stream,
            ctx->x, ctx->w1, ctx->w1_scale, ctx->w1_zero,
            ctx->route_weights, ctx->slots, ctx->expert_ids,
            ctx->intermediate_buffer, ctx->out, ctx->k, ctx->intermediate,
            ctx->topk, ctx->num_blocks, ctx->num_slots, kPhaseW1,
            ctx->storage_kind);
    }
    SI4_HIP_RETURN(hipGetLastError());

    const unsigned grid2_x =
        (ctx->k + ctx->waves_per_block - 1) / ctx->waves_per_block;
    if (ctx->target == Target::gfx1030) {
        if (ctx->num_single_blocks > 0) {
            const dim3 grid2(grid2_x, ctx->num_single_blocks);
            hipLaunchKernelGGL(
                moe_int4_gemv_gfx1030, grid2, block, 0, ctx->stream,
                ctx->intermediate_buffer, ctx->w2, ctx->w2_scale,
                ctx->w2_zero, ctx->route_weights, ctx->slots,
                ctx->expert_ids, ctx->intermediate_buffer, ctx->out, ctx->k,
                ctx->intermediate, ctx->topk, ctx->num_single_blocks,
                ctx->num_slots, kPhaseW2, ctx->storage_kind);
        }
        if (ctx->num_reuse2_blocks > 0) {
            const dim3 grid2(grid2_x, ctx->num_reuse2_blocks);
            hipLaunchKernelGGL(
                moe_int4_gemv_gfx1030_reuse2, grid2, block, 0, ctx->stream,
                ctx->intermediate_buffer, ctx->w2, ctx->w2_scale,
                ctx->w2_zero, ctx->route_weights, ctx->reuse2_slots,
                ctx->reuse2_expert_ids, ctx->intermediate_buffer, ctx->out,
                ctx->k, ctx->intermediate, ctx->topk,
                ctx->num_reuse2_blocks, ctx->num_slots, kPhaseW2,
                ctx->storage_kind);
        }
        if (ctx->num_reuse4_blocks > 0) {
            const dim3 grid2(grid2_x, ctx->num_reuse4_blocks);
            hipLaunchKernelGGL(
                moe_int4_gemv_gfx1030_reuse4, grid2, block, 0, ctx->stream,
                ctx->intermediate_buffer, ctx->w2, ctx->w2_scale,
                ctx->w2_zero, ctx->route_weights, ctx->reuse4_slots,
                ctx->reuse4_expert_ids, ctx->intermediate_buffer, ctx->out,
                ctx->k, ctx->intermediate, ctx->topk,
                ctx->num_reuse4_blocks, ctx->num_slots, kPhaseW2,
                ctx->storage_kind);
        }
        if (ctx->num_reuse8_blocks > 0) {
            const dim3 grid2(grid2_x, ctx->num_reuse8_blocks);
            hipLaunchKernelGGL(
                moe_int4_gemv_gfx1030_reuse8, grid2, block, 0, ctx->stream,
                ctx->intermediate_buffer, ctx->w2, ctx->w2_scale,
                ctx->w2_zero, ctx->route_weights, ctx->reuse8_slots,
                ctx->reuse8_expert_ids, ctx->intermediate_buffer, ctx->out,
                ctx->k, ctx->intermediate, ctx->topk,
                ctx->num_reuse8_blocks, ctx->num_slots, kPhaseW2,
                ctx->storage_kind);
        }
    } else {
        const dim3 grid2(grid2_x, ctx->num_blocks);
        hipLaunchKernelGGL(
            moe_int4_gemv_gfx1151, grid2, block, 0, ctx->stream,
            ctx->intermediate_buffer, ctx->w2, ctx->w2_scale, ctx->w2_zero,
            ctx->route_weights, ctx->slots, ctx->expert_ids,
            ctx->intermediate_buffer, ctx->out, ctx->k, ctx->intermediate,
            ctx->topk, ctx->num_blocks, ctx->num_slots, kPhaseW2,
            ctx->storage_kind);
    }
    SI4_HIP_RETURN(hipGetLastError());
    return 0;
}

}  // namespace

extern "C" SI4_EXPORT si4_context *si4_create(
    int experts,
    int k,
    int intermediate,
    int topk,
    int max_m,
    int storage_kind,
    const int32_t *w1_packed,
    const uint16_t *w1_scale,
    const int32_t *w1_zero,
    const int32_t *w2_packed,
    const uint16_t *w2_scale,
    const int32_t *w2_zero) {
    g_last_error.clear();
    if (experts <= 0 || topk <= 0 || topk > experts || max_m <= 0 ||
        k % kValuesPerWaveTile != 0 ||
        intermediate % kValuesPerWaveTile != 0) {
        fail_message(
            "invalid shape: E/topk/max_m must be positive, topk <= E, and "
            "K/I must be multiples of 1024");
        return nullptr;
    }
    if (storage_kind != SI4_STORAGE_FP16 &&
        storage_kind != SI4_STORAGE_BF16) {
        fail_message("storage kind must be SI4_STORAGE_FP16 or SI4_STORAGE_BF16");
        return nullptr;
    }
    if (w1_packed == nullptr || w1_scale == nullptr || w1_zero == nullptr ||
        w2_packed == nullptr || w2_scale == nullptr || w2_zero == nullptr) {
        fail_message(
            "all six asymmetric packed-weight tensors must be non-null");
        return nullptr;
    }

    Target target = Target::gfx1030;
    if (detect_target(&target) != 0) {
        return nullptr;
    }

    auto *ctx = new (std::nothrow) si4_context;
    if (ctx == nullptr) {
        fail_message("failed to allocate host context");
        return nullptr;
    }
    ctx->experts = experts;
    ctx->k = k;
    ctx->intermediate = intermediate;
    ctx->topk = topk;
    ctx->max_m = max_m;
    ctx->storage_kind = storage_kind;
    ctx->target = target;
    if (target == Target::gfx1030) {
        ctx->waves_per_block = 8;
        ctx->routes_per_block = 1;
    } else {
        ctx->waves_per_block = 4;
        ctx->routes_per_block = 2;
    }

    const size_t w1_words =
        size_t(experts) * 2 * intermediate * (k / kPack);
    const size_t w1_scales =
        size_t(experts) * 2 * intermediate * (k / kGroupSize);
    const size_t w1_zeros =
        size_t(experts) * ((2 * intermediate) / kPack) * (k / kGroupSize);
    const size_t w2_words =
        size_t(experts) * k * (intermediate / kPack);
    const size_t w2_scales =
        size_t(experts) * k * (intermediate / kGroupSize);
    const size_t w2_zeros =
        size_t(experts) * (k / kPack) * (intermediate / kGroupSize);
    const size_t max_slots = size_t(max_m) * topk;
    const size_t max_blocks = max_slots;

    auto allocate_and_upload = [&]() -> int {
        if (device_alloc(&ctx->w1, w1_words) ||
            device_alloc(&ctx->w1_scale, w1_scales) ||
            device_alloc(&ctx->w1_zero, w1_zeros) ||
            device_alloc(&ctx->w2, w2_words) ||
            device_alloc(&ctx->w2_scale, w2_scales) ||
            device_alloc(&ctx->w2_zero, w2_zeros) ||
            device_alloc(&ctx->x, size_t(max_m) * k) ||
            device_alloc(&ctx->route_weights, max_slots) ||
            device_alloc(
                &ctx->slots, max_blocks * ctx->routes_per_block) ||
            device_alloc(&ctx->expert_ids, max_blocks)) {
            return -1;
        }
        if (ctx->target == Target::gfx1030 &&
            (device_alloc(&ctx->reuse2_slots, max_blocks * 2) ||
             device_alloc(&ctx->reuse2_expert_ids, max_blocks) ||
             device_alloc(&ctx->reuse4_slots, max_blocks * 4) ||
             device_alloc(&ctx->reuse4_expert_ids, max_blocks) ||
             device_alloc(&ctx->reuse8_slots, max_blocks * 8) ||
             device_alloc(&ctx->reuse8_expert_ids, max_blocks))) {
            return -1;
        }
        if (
            device_alloc(
                &ctx->intermediate_buffer, max_slots * intermediate) ||
            device_alloc(&ctx->out, size_t(max_m) * k)) {
            return -1;
        }
        SI4_HIP_RETURN(
            hipStreamCreateWithFlags(&ctx->stream, hipStreamNonBlocking));
        SI4_HIP_RETURN(hipMemcpy(
            ctx->w1, w1_packed, w1_words * sizeof(int32_t),
            hipMemcpyHostToDevice));
        SI4_HIP_RETURN(hipMemcpy(
            ctx->w1_scale, w1_scale, w1_scales * sizeof(uint16_t),
            hipMemcpyHostToDevice));
        SI4_HIP_RETURN(hipMemcpy(
            ctx->w1_zero, w1_zero, w1_zeros * sizeof(int32_t),
            hipMemcpyHostToDevice));
        SI4_HIP_RETURN(hipMemcpy(
            ctx->w2, w2_packed, w2_words * sizeof(int32_t),
            hipMemcpyHostToDevice));
        SI4_HIP_RETURN(hipMemcpy(
            ctx->w2_scale, w2_scale, w2_scales * sizeof(uint16_t),
            hipMemcpyHostToDevice));
        SI4_HIP_RETURN(hipMemcpy(
            ctx->w2_zero, w2_zero, w2_zeros * sizeof(int32_t),
            hipMemcpyHostToDevice));
        return 0;
    };

    if (allocate_and_upload() != 0) {
        si4_destroy(ctx);
        return nullptr;
    }
    return ctx;
}

extern "C" SI4_EXPORT void si4_destroy(si4_context *ctx) {
    if (ctx == nullptr) {
        return;
    }
    if (ctx->stream != nullptr) {
        (void) hipStreamDestroy(ctx->stream);
    }
    safe_free(ctx->w1);
    safe_free(ctx->w1_scale);
    safe_free(ctx->w1_zero);
    safe_free(ctx->w2);
    safe_free(ctx->w2_scale);
    safe_free(ctx->w2_zero);
    safe_free(ctx->x);
    safe_free(ctx->route_weights);
    safe_free(ctx->slots);
    safe_free(ctx->expert_ids);
    safe_free(ctx->reuse2_slots);
    safe_free(ctx->reuse2_expert_ids);
    safe_free(ctx->reuse4_slots);
    safe_free(ctx->reuse4_expert_ids);
    safe_free(ctx->reuse8_slots);
    safe_free(ctx->reuse8_expert_ids);
    safe_free(ctx->intermediate_buffer);
    safe_free(ctx->out);
    delete ctx;
}

extern "C" SI4_EXPORT int si4_prepare(
    si4_context *ctx,
    int m,
    const uint16_t *x,
    const int32_t *topk_ids,
    const float *topk_weights) {
    g_last_error.clear();
    if (ctx == nullptr || x == nullptr || topk_ids == nullptr ||
        topk_weights == nullptr || m <= 0 || m > ctx->max_m) {
        return fail_message("invalid si4_prepare argument");
    }
    const int num_slots = m * ctx->topk;
    std::vector<Route> routes;
    routes.reserve(num_slots);
    std::vector<bool> active(ctx->experts, false);
    for (int slot = 0; slot < num_slots; ++slot) {
        const int expert = topk_ids[slot];
        if (expert < 0 || expert >= ctx->experts) {
            return fail_message(
                "topk expert id is outside the resident expert range");
        }
        routes.push_back({expert, slot});
        active[expert] = true;
    }
    std::stable_sort(
        routes.begin(), routes.end(), [](const Route &a, const Route &b) {
            return a.expert < b.expert;
        });

    std::vector<int32_t> sorted_slots;
    std::vector<int32_t> block_experts;
    std::vector<int32_t> reuse2_slots;
    std::vector<int32_t> reuse2_experts;
    std::vector<int32_t> reuse4_slots;
    std::vector<int32_t> reuse4_experts;
    std::vector<int32_t> reuse8_slots;
    std::vector<int32_t> reuse8_experts;
    sorted_slots.reserve(
        size_t(num_slots) * ctx->routes_per_block);
    reuse2_slots.reserve(size_t(num_slots) * 2);
    reuse4_slots.reserve(size_t(num_slots) * 4);
    reuse8_slots.reserve(size_t(num_slots) * 8);
    for (size_t begin = 0; begin < routes.size();) {
        size_t end = begin + 1;
        while (end < routes.size() &&
               routes[end].expert == routes[begin].expert) {
            ++end;
        }
        if (ctx->target == Target::gfx1030) {
            size_t cursor = begin;
            for (; cursor + 7 < end; cursor += 8) {
                reuse8_experts.push_back(routes[begin].expert);
                for (int i = 0; i < 8; ++i) {
                    reuse8_slots.push_back(routes[cursor + i].slot);
                }
            }
            size_t remaining = end - cursor;
            if (remaining >= 5 && num_slots >= 128) {
                reuse8_experts.push_back(routes[begin].expert);
                for (int i = 0; i < 8; ++i) {
                    reuse8_slots.push_back(
                        size_t(i) < remaining
                            ? routes[cursor + i].slot
                            : num_slots);
                }
                cursor += remaining;
                remaining = 0;
            }
            if (remaining >= 4) {
                reuse4_experts.push_back(routes[begin].expert);
                for (int i = 0; i < 4; ++i) {
                    reuse4_slots.push_back(routes[cursor + i].slot);
                }
                cursor += 4;
                remaining -= 4;
            }
            if (remaining == 3) {
                reuse4_experts.push_back(routes[begin].expert);
                for (int i = 0; i < 4; ++i) {
                    reuse4_slots.push_back(
                        size_t(i) < remaining
                            ? routes[cursor + i].slot
                            : num_slots);
                }
            } else if (remaining == 2) {
                reuse2_experts.push_back(routes[begin].expert);
                reuse2_slots.push_back(routes[cursor].slot);
                reuse2_slots.push_back(routes[cursor + 1].slot);
            } else if (remaining == 1) {
                block_experts.push_back(routes[begin].expert);
                sorted_slots.push_back(routes[cursor].slot);
            }
        } else {
            for (size_t cursor = begin; cursor < end;
                 cursor += ctx->routes_per_block) {
                block_experts.push_back(routes[begin].expert);
                for (int i = 0; i < ctx->routes_per_block; ++i) {
                    const size_t index = cursor + i;
                    sorted_slots.push_back(
                        index < end ? routes[index].slot : num_slots);
                }
            }
        }
        begin = end;
    }

    ctx->m = m;
    ctx->num_slots = num_slots;
    ctx->num_single_blocks = ctx->target == Target::gfx1030
        ? int(block_experts.size())
        : 0;
    ctx->num_reuse2_blocks = ctx->target == Target::gfx1030
        ? int(reuse2_experts.size())
        : 0;
    ctx->num_reuse4_blocks = ctx->target == Target::gfx1030
        ? int(reuse4_experts.size())
        : 0;
    ctx->num_reuse8_blocks = ctx->target == Target::gfx1030
        ? int(reuse8_experts.size())
        : 0;
    ctx->num_blocks =
        int(
            block_experts.size() + reuse2_experts.size() +
            reuse4_experts.size() + reuse8_experts.size());
    ctx->active_experts =
        int(std::count(active.begin(), active.end(), true));
    SI4_HIP_RETURN(hipMemcpyAsync(
        ctx->x, x, size_t(m) * ctx->k * sizeof(uint16_t),
        hipMemcpyHostToDevice, ctx->stream));
    SI4_HIP_RETURN(hipMemcpyAsync(
        ctx->route_weights, topk_weights,
        size_t(num_slots) * sizeof(float), hipMemcpyHostToDevice,
        ctx->stream));
    if (!sorted_slots.empty()) {
        SI4_HIP_RETURN(hipMemcpyAsync(
            ctx->slots, sorted_slots.data(),
            sorted_slots.size() * sizeof(int32_t), hipMemcpyHostToDevice,
            ctx->stream));
        SI4_HIP_RETURN(hipMemcpyAsync(
            ctx->expert_ids, block_experts.data(),
            block_experts.size() * sizeof(int32_t), hipMemcpyHostToDevice,
            ctx->stream));
    }
    if (!reuse2_slots.empty()) {
        SI4_HIP_RETURN(hipMemcpyAsync(
            ctx->reuse2_slots, reuse2_slots.data(),
            reuse2_slots.size() * sizeof(int32_t), hipMemcpyHostToDevice,
            ctx->stream));
        SI4_HIP_RETURN(hipMemcpyAsync(
            ctx->reuse2_expert_ids, reuse2_experts.data(),
            reuse2_experts.size() * sizeof(int32_t), hipMemcpyHostToDevice,
            ctx->stream));
    }
    if (!reuse4_slots.empty()) {
        SI4_HIP_RETURN(hipMemcpyAsync(
            ctx->reuse4_slots, reuse4_slots.data(),
            reuse4_slots.size() * sizeof(int32_t), hipMemcpyHostToDevice,
            ctx->stream));
        SI4_HIP_RETURN(hipMemcpyAsync(
            ctx->reuse4_expert_ids, reuse4_experts.data(),
            reuse4_experts.size() * sizeof(int32_t), hipMemcpyHostToDevice,
            ctx->stream));
    }
    if (!reuse8_slots.empty()) {
        SI4_HIP_RETURN(hipMemcpyAsync(
            ctx->reuse8_slots, reuse8_slots.data(),
            reuse8_slots.size() * sizeof(int32_t), hipMemcpyHostToDevice,
            ctx->stream));
        SI4_HIP_RETURN(hipMemcpyAsync(
            ctx->reuse8_expert_ids, reuse8_experts.data(),
            reuse8_experts.size() * sizeof(int32_t), hipMemcpyHostToDevice,
            ctx->stream));
    }
    SI4_HIP_RETURN(hipStreamSynchronize(ctx->stream));
    return 0;
}

extern "C" SI4_EXPORT int si4_launch(si4_context *ctx) {
    g_last_error.clear();
    return launch_impl(ctx);
}

extern "C" SI4_EXPORT int si4_download(si4_context *ctx, float *out) {
    g_last_error.clear();
    if (ctx == nullptr || out == nullptr || ctx->m <= 0) {
        return fail_message("invalid si4_download argument");
    }
    SI4_HIP_RETURN(hipMemcpyAsync(
        out, ctx->out, size_t(ctx->m) * ctx->k * sizeof(float),
        hipMemcpyDeviceToHost, ctx->stream));
    SI4_HIP_RETURN(hipStreamSynchronize(ctx->stream));
    return 0;
}

extern "C" SI4_EXPORT int si4_benchmark(
    si4_context *ctx,
    int warmup,
    int iterations,
    float *microseconds_per_iteration) {
    g_last_error.clear();
    if (ctx == nullptr || warmup < 0 || iterations <= 0 ||
        microseconds_per_iteration == nullptr) {
        return fail_message("invalid si4_benchmark argument");
    }
    for (int i = 0; i < warmup; ++i) {
        if (launch_impl(ctx) != 0) {
            return -1;
        }
    }
    SI4_HIP_RETURN(hipStreamSynchronize(ctx->stream));

    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    SI4_HIP_RETURN(hipEventCreate(&start));
    hipError_t error = hipEventCreate(&stop);
    if (error != hipSuccess) {
        (void) hipEventDestroy(start);
        return fail("hipEventCreate", error);
    }
    error = hipEventRecord(start, ctx->stream);
    if (error == hipSuccess) {
        for (int i = 0; i < iterations; ++i) {
            if (launch_impl(ctx) != 0) {
                (void) hipEventDestroy(start);
                (void) hipEventDestroy(stop);
                return -1;
            }
        }
        error = hipEventRecord(stop, ctx->stream);
    }
    if (error == hipSuccess) {
        error = hipEventSynchronize(stop);
    }
    float elapsed_ms = 0.0f;
    if (error == hipSuccess) {
        error = hipEventElapsedTime(&elapsed_ms, start, stop);
    }
    (void) hipEventDestroy(start);
    (void) hipEventDestroy(stop);
    if (error != hipSuccess) {
        return fail("HIP event timing", error);
    }
    *microseconds_per_iteration =
        elapsed_ms * 1000.0f / float(iterations);
    return 0;
}

extern "C" SI4_EXPORT int si4_active_experts(const si4_context *ctx) {
    return ctx == nullptr ? 0 : ctx->active_experts;
}

extern "C" SI4_EXPORT int si4_expert_blocks(const si4_context *ctx) {
    return ctx == nullptr ? 0 : ctx->num_blocks;
}

extern "C" SI4_EXPORT const char *si4_kernel_name(const si4_context *ctx) {
    if (ctx == nullptr) {
        return "none";
    }
    return ctx->target == Target::gfx1030
        ? "moe_int4_gemv_gfx1030"
        : "moe_int4_gemv_gfx1151";
}

extern "C" SI4_EXPORT const char *si4_device_name(void) {
    int device = 0;
    hipDeviceProp_t properties = {};
    if (hipGetDevice(&device) != hipSuccess ||
        hipGetDeviceProperties(&properties, device) != hipSuccess) {
        g_device_name = "unknown";
    } else {
        g_device_name = properties.name;
    }
    return g_device_name.c_str();
}

extern "C" SI4_EXPORT const char *si4_device_arch(void) {
    int device = 0;
    hipDeviceProp_t properties = {};
    if (hipGetDevice(&device) != hipSuccess ||
        hipGetDeviceProperties(&properties, device) != hipSuccess) {
        g_device_arch = "unknown";
    } else {
        g_device_arch = properties.gcnArchName;
    }
    return g_device_arch.c_str();
}

extern "C" SI4_EXPORT const char *si4_last_error(void) {
    return g_last_error.c_str();
}
