#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define SI4_EXPORT __declspec(dllexport)
#else
#define SI4_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct si4_context si4_context;

enum {
    SI4_STORAGE_FP16 = 0,
    SI4_STORAGE_BF16 = 1,
};

/*
 * Tensor layout (all tensors are contiguous):
 *
 *   w1_packed [E, 2*I, K/8]       int32
 *   w1_scale  [E, 2*I, K/128]     fp16/bf16 bits
 *   w1_zero   [E, (2*I)/8, K/128] int32, eight output-row zero points/word
 *   w2_packed [E, K, I/8]         int32
 *   w2_scale  [E, K, I/128]       fp16/bf16 bits
 *   w2_zero   [E, K/8, I/128]     int32, eight output-row zero points/word
 *
 * Each packed weight/zero nibble stores signed_int4 + 8.  The dequantization
 * is (weight_q - zero_q) * scale.  K and I must be multiples of 1024.
 * storage_kind is SI4_STORAGE_FP16 or SI4_STORAGE_BF16 and applies to x,
 * scales, and the gate/up intermediate.
 */
SI4_EXPORT si4_context *si4_create(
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
    const int32_t *w2_zero);

SI4_EXPORT void si4_destroy(si4_context *ctx);

/*
 * Upload one decode case and construct its expert-sorted schedule.
 *
 *   x              [m, K]       fp16/bf16 bits selected at create
 *   topk_ids       [m, topk]    int32
 *   topk_weights   [m, topk]    float32
 */
SI4_EXPORT int si4_prepare(
    si4_context *ctx,
    int m,
    const uint16_t *x,
    const int32_t *topk_ids,
    const float *topk_weights);

/* Launch one full gate/up -> SiLU -> down -> route-reduce MoE operation. */
SI4_EXPORT int si4_launch(si4_context *ctx);

/* Synchronize and copy the most recent [m, K] fp32 result to host memory. */
SI4_EXPORT int si4_download(si4_context *ctx, float *out);

/*
 * Time warmup + repeated full MoE launches with HIP events.  The output memset
 * is inside the timed region because it is required by the atomic route
 * reduction.  Inputs and the sorted schedule remain resident.
 */
SI4_EXPORT int si4_benchmark(
    si4_context *ctx,
    int warmup,
    int iterations,
    float *microseconds_per_iteration);

SI4_EXPORT int si4_active_experts(const si4_context *ctx);
SI4_EXPORT int si4_expert_blocks(const si4_context *ctx);
SI4_EXPORT const char *si4_kernel_name(const si4_context *ctx);
SI4_EXPORT const char *si4_device_name(void);
SI4_EXPORT const char *si4_device_arch(void);
SI4_EXPORT const char *si4_last_error(void);

#ifdef __cplusplus
}
#endif
