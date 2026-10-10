import triton
import triton.language as tl

@triton.jit
def widen_e4m3fn_to_fp32(x):
    # Exact finite FN/256 is encoded as FP16, then widened before the power-of-two rescale.
    # Both FN NaNs explicitly retain the original FP32 decoder's signed canonical payload.
    signed = x.to(tl.int8, bitcast=True).to(tl.int16)
    half_bits = ((signed ^ ((signed + 1) & 0x80)) << 7).to(tl.int16)
    wide = half_bits.to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    bits = x.to(tl.uint8, bitcast=True).to(tl.uint32)
    canonical_nan = 0x7FC00000 | ((bits & 0x80) << 24)
    value = tl.where((bits & 0x7F) == 0x7F, canonical_nan, wide.to(tl.uint32, bitcast=True))
    return value.to(tl.float32, bitcast=True)

@triton.jit
def _gfx1151_fp8_moe_gemv(
    A,
    B,
    C,
    As,
    Bs,
    Ids,
    Route,
    N: tl.constexpr,
    K: tl.constexpr,
    AS_M: tl.constexpr,
    AS_K: tl.constexpr,
    TOP_K: tl.constexpr,
    MUL_ROUTE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KG: tl.constexpr,
    SKIP_ZERO_ROUTE: tl.constexpr = False,
):
    route = tl.program_id(1)
    expert = tl.load(Ids + route)
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    skip = expert < 0
    if SKIP_ZERO_ROUTE:
        # HIP uses valid expert zero with route weight zero for graph padding. The gate-up
        # intermediate is unused, so neither projection needs to stream that expert.
        skip = skip | (tl.load(Route + route) == 0.0)
    if skip:
        tl.store(C + route * N + rows, 0.0)
        return
    offsets = tl.arange(0, KG * 128)
    groups = tl.arange(0, KG)
    a_row = route // TOP_K
    acc = tl.zeros((BLOCK_N,), tl.float32)
    for start in range(0, K // 128, KG):
        k = start * 128 + offsets
        a = widen_e4m3fn_to_fp32(tl.load(A + a_row * K + k)).reshape(KG, 128)
        b = widen_e4m3fn_to_fp32(
            tl.load(B + expert * N * K + rows[:, None] * K + k[None, :])
        ).reshape(BLOCK_N, KG, 128)
        dots = tl.sum(a[None, :, :] * b, axis=2)
        scales_a = tl.load(As + a_row * AS_M + (start + groups) * AS_K)
        scales_b = tl.load(
            Bs
            + expert * (N // 128) * (K // 128)
            + (rows // 128)[:, None] * (K // 128)
            + start
            + groups[None, :]
        )
        for g in tl.static_range(KG):
            dot = tl.gather(dots, tl.full((BLOCK_N, 1), g, tl.int32), axis=1).reshape(
                BLOCK_N
            )
            scale_a = tl.sum(tl.where(groups == g, scales_a, 0), axis=0)
            scale_b = tl.gather(
                scales_b, tl.full((BLOCK_N, 1), g, tl.int32), axis=1
            ).reshape(BLOCK_N)
            acc += dot * (scale_a * scale_b)
    if MUL_ROUTE:
        acc *= tl.load(Route + route)
    tl.store(C + route * N + rows, acc.to(C.dtype.element_ty))

@triton.jit
def scale_probe(S, C, KG: tl.constexpr, GATHER: tl.constexpr, WRONG_INDEX: tl.constexpr = False):
    groups = tl.arange(0, KG)
    scales_a = tl.load(S + groups)
    for g in tl.static_range(KG):
        if GATHER:
            index = (g + 1) % KG if WRONG_INDEX else g
            scale_a = tl.sum(tl.gather(scales_a, tl.full((1,), index, tl.int32), axis=0), axis=0)
            if KG > 1:
                scale_a = scale_a + 0.0
        else:
            scale_a = tl.sum(tl.where(groups == g, scales_a, 0), axis=0)
        tl.store(C + g, scale_a)
