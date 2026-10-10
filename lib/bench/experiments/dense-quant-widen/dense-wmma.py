"""WMMA GEMV for GLM-5.3 block-FP8 projections at 2..32 token rows on gfx1151 (decode batches, MTP/DFlash verify).

    y[m, n] = sum_b xs[m, b] * ws[n // 128, b] * sum_{k in block b} x[m, k] * w[n, k]   (E4M3FN x and w, 128x128 blocks)

The DS4 v41 kernel (dsv41_wmma_gemv.py) with GLM's scale layout: activation scales per 128-wide token group and FP32
weight scales per 128x128 block (weight_scale_inv), instead of DeepSeek V4.1's 32-wide groups. Each KSUB-wide slice of a
row is one fp16 WMMA dot on a 16- or 32-row tile (rows padded with zeros), so the weight is streamed and converted once
whatever the row count, where the generic Triton block-FP8 matmul is tuned for prefill tiles (9-21x slower at 9-32 rows).
E4M3FN -> fp16 is the same exact bit move (value * 2**-8 for every finite code; the 2**16 is folded into the scales).
Split-K partials are summed in a fixed order, and the tiling of a shape (POLICY) does not depend on the row count, so a
row's result does not depend on how many rows share the call (2..32). Not bitwise with the generic kernel.
SGLANG_GLM53_WMMA_GEMV=1 enables it for SHAPES at 2..8 rows (0011); SGLANG_GLM53_WMMA_GEMV_MAX_ROWS (0030, at most 32)
raises the row cap for MTP/DFlash verify batches, SGLANG_GLM53_WMMA_GEMV_MIN_ROWS=1 also gives it single decode rows.
SGLANG_GLM53_WMMA_GEMV_TUNED=1 selects the measured POLICY rather than 0011's original tiling.
With num_stages=1 the FP8->FP16 conversions are pinned to the load layout (_pin), ~4x fewer VALU ops per WMMA.
"""
import functools
import os
import weakref

import torch
import triton
import triton.language as tl

_INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"

# GLM-5.3 TP4 FP8 dense projection shapes (N, K): the batch-one GEMV set of the contiguous-decode patch.
SHAPES = {(6144, 4096), (4096, 3072), (2048, 4096), (4096, 1536), (4096, 4096), (1024, 4096), (4096, 512)}
MIN_ROWS = 2
LIMIT_ROWS = 32
# (N, K) -> (BLOCK_N, K splits, KSUB (K width of one WMMA dot), warps, stages), for every row count: the best mean
# time/floor over 1..32 rows in a cold-cache sweep on gfx1151 (strix-2, 2026-10-09, lib/bench/glm53-wmma-gemv-rows-check.py
# checks them). One stage = conversions pinned to the load layout (see _pin).
POLICY = {
    (1024, 4096): (64, 8, 64, 4, 1),
    (2048, 4096): (64, 4, 64, 4, 1),
    (4096, 512): (64, 1, 64, 4, 1),
    (4096, 1536): (64, 1, 64, 4, 1),
    (4096, 3072): (64, 2, 64, 4, 1),
    (4096, 4096): (64, 2, 64, 4, 1),
    (6144, 4096): (32, 1, 64, 4, 1),
}
DEFAULT_POLICY = (64, None, 32, 4, 2)  # 0011's tiling; splits None = K // 1024


@functools.lru_cache(maxsize=None)
def enabled() -> bool:
    return os.environ.get("SGLANG_GLM53_WMMA_GEMV", "0") == "1"


@functools.lru_cache(maxsize=None)
def max_rows() -> int:
    return max(MIN_ROWS, min(LIMIT_ROWS, int(os.environ.get("SGLANG_GLM53_WMMA_GEMV_MAX_ROWS", "8") or "8")))


@functools.lru_cache(maxsize=None)
def min_rows() -> int:
    return 1 if os.environ.get("SGLANG_GLM53_WMMA_GEMV_MIN_ROWS", "2") == "1" else MIN_ROWS


def serves(n: int, k: int, rows: int) -> bool:
    return (n, k) in SHAPES and min_rows() <= rows <= max_rows()


def policy(n: int, k: int):
    # Keep production's 0011 arithmetic/tiling until the complete candidate is qualified.
    configs = POLICY if os.environ.get("SGLANG_GLM53_WMMA_GEMV_TUNED", "0") == "1" else {}
    block_n, splits, ksub, warps, stages = configs.get((n, k), DEFAULT_POLICY)
    return block_n, splits or max(1, k // 1024), ksub, warps, stages


# 0035: 4 KiB FP8 row strides distribute poorly across this GPU's memory system.
# A copy with 256 unused bytes between rows keeps every logical FP8 value and every scale unchanged.
_PADDED_WEIGHTS = {}


@functools.lru_cache(maxsize=None)
def padded_weights_enabled():
    return os.environ.get("SGLANG_GLM53_WMMA_PAD_WEIGHTS", "0") == "1"


def prepare_padded_weight(weight, force_refresh=False):
    if not padded_weights_enabled() or weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        return weight
    n, k = weight.shape
    if k != 4096 or (n, k) not in SHAPES or not weight.is_contiguous():
        return weight
    key = id(weight)
    geometry = (weight.data_ptr(), tuple(weight.shape), tuple(weight.stride()), weight.dtype, weight.device)
    entry = _PADDED_WEIGHTS.get(key)
    valid = entry is not None and entry[0]() is weight and entry[1] == geometry
    version = weight._version
    if valid and entry[2] == version and not force_refresh:
        return entry[3]
    capturing = weight.is_cuda and torch.cuda.is_current_stream_capturing()
    if capturing:
        # Allocation/copy inside capture would add an entire weight copy to every replay.
        # A new or modified weight must be warmed outside capture; the contiguous fallback remains correct.
        return weight
    if valid:
        padded = entry[3]  # preserve the pointer used by already captured graphs on hot reload
    else:
        storage = torch.empty((n, k + 256), dtype=weight.dtype, device=weight.device)
        padded = storage[:, :k]
    padded.copy_(weight)
    def release(ref, cache_key=key):
        current = _PADDED_WEIGHTS.get(cache_key)
        if current is not None and current[0] is ref:
            del _PADDED_WEIGHTS[cache_key]
    _PADDED_WEIGHTS[key] = (weakref.ref(weight, release), geometry, version, padded)
    return padded


@triton.jit
def _pin(x):
    # Opaque identity (no instruction), the 0016 prefill kernel's trick: Triton cannot sink the FP8->FP16 conversion
    # below it into the WMMA operand layout, where RDNA3 holds every operand twice (both half-waves) in every warp, so
    # each byte is converted once, in the coalesced load layout (~4x fewer VALU ops per WMMA on gfx1151). The software
    # pipeliner cannot predicate inline asm, so pinned kernels run with num_stages=1.
    return tl.inline_asm_elementwise(asm="", constraints="=v,0", args=[x], dtype=x.dtype, is_pure=False, pack=1)


@triton.jit
def _e4m3_to_f16_scaled(code_i8):
    # Exact E4M3FN -> FP16/256, including both NaNs and signed zero. Sign-extend first; the carry flips the
    # duplicated sign bit normally, but leaves bit 14 set for magnitudes 0x7f (FP16 NaN, rather than +/-1.875).
    # Keep this before _pin so each byte is converted once in the coalesced load layout.
    signed = code_i8.to(tl.int16)
    bits = ((signed ^ ((signed + 1) & 0x80)) << 7).to(tl.int16)
    return bits.to(tl.float16, bitcast=True)


@triton.jit
def _widen_kernel(X, Y, NUMEL, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offs < NUMEL
    tl.store(Y + offs, _e4m3_to_f16_scaled(tl.load(X + offs, mask=live, other=0)), mask=live)


def widen(x):
    """E4M3FN -> fp16 holding value * 2**-8 (exact), for the A_F16 path."""
    y = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    n = x.numel()
    _widen_kernel[(triton.cdiv(n, 1024),)](x.view(torch.int8), y, n, 1024, num_warps=4)
    return y


@triton.jit
def _wmma_fp8_gemv_partial(X, XS, W, WS, P, M, W_STRIDE: tl.constexpr, N: tl.constexpr, K: tl.constexpr, K_SPLIT: tl.constexpr,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, KSUB: tl.constexpr, A_F16: tl.constexpr,
                           PIN: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, KSUB)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    k_begin = pid_k * K_SPLIT
    GROUPS: tl.constexpr = 128 // KSUB
    ITERS: tl.constexpr = K_SPLIT // 128
    KB: tl.constexpr = K // 128
    for it in range(ITERS):
        # Rotate the K walk per output block so programs spread over DRAM channels.
        k0 = k_begin + ((it + pid_n) % ITERS) * 128
        part = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for j in tl.static_range(GROUPS):
            kk = k0 + j * KSUB
            x = tl.load(X + offs_m[:, None] * K + kk + offs_k[None, :], mask=m_mask[:, None], other=0)
            if not A_F16:
                x = _e4m3_to_f16_scaled(x)
                if PIN:
                    x = _pin(x)
            w = _e4m3_to_f16_scaled(tl.load(W + offs_n[:, None] * W_STRIDE + kk + offs_k[None, :]))
            if PIN:
                w = _pin(w)
            part += tl.dot(x, tl.trans(w), out_dtype=tl.float32)
        b = k0 // 128
        sx = tl.load(XS + offs_m * KB + b, mask=m_mask, other=0.0)
        sw = tl.load(WS + (offs_n // 128) * KB + b)
        acc += part * (sx[:, None] * 65536.0) * sw[None, :]
    if K_SPLIT == K:
        tl.store(P + offs_m[:, None] * N + offs_n[None, :], acc.to(P.dtype.element_ty), mask=m_mask[:, None])
    else:
        tl.store(P + pid_k * BLOCK_M * N + offs_m[:, None] * N + offs_n[None, :], acc)


@triton.jit
def _sum_partials(P, Y, M, N: tl.constexpr, SPLITS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    live = offs < M * N
    acc = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SPLITS):
        acc += tl.load(P + s * BLOCK_M * N + offs, mask=live, other=0.0)
    tl.store(Y + offs, acc.to(tl.bfloat16), mask=live)


def wmma_gemv(x, xs, w, ws, out=None, config=None):
    """x [m,K] E4M3FN (or its widen() fp16 copy), xs [m,K/128] f32, w [N,K] E4M3FN, ws [N/128,K/128] f32 -> [m,N]
    BF16 (into out if given)."""
    m, k = x.shape
    n = w.shape[0]
    if config is None:
        if not serves(n, k, m):
            raise ValueError("glm53 WMMA GEMV does not serve this shape / row count")
        config = policy(n, k)
    block_n, splits, ksub, warps, stages = config
    w = prepare_padded_weight(w)
    block_m = 16 if m <= 16 else 32
    a_f16 = x.dtype == torch.float16
    xv = x if a_f16 else x.view(torch.int8)
    output = out if out is not None else torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if splits == 1:
        # One K split: the program writes BF16 rows directly (same fp32 sum, one rounding).
        _wmma_fp8_gemv_partial[(n // block_n, 1)](
            xv, xs, w.view(torch.int8), ws, output, m, w.stride(0), n, k, k, block_m, block_n, ksub, a_f16, stages == 1 and not _INTERPRET,
            num_warps=warps, num_stages=stages)
        return output
    partial = torch.empty((splits, block_m, n), dtype=torch.float32, device=x.device)
    _wmma_fp8_gemv_partial[(n // block_n, splits)](
        xv, xs, w.view(torch.int8), ws, partial, m, w.stride(0), n, k, k // splits, block_m, block_n, ksub, a_f16, stages == 1 and not _INTERPRET,
        num_warps=warps, num_stages=stages)
    block = 1024
    _sum_partials[(triton.cdiv(m * n, block),)](partial, output, m, n, splits, block_m, block, num_warps=4)
    return output
