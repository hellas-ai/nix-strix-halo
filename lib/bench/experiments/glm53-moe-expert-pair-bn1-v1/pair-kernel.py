import triton
import triton.language as tl


@triton.jit
def pair_original_routes32(Ids, Route, Pairs):
    """One GPU program: stable consecutive occurrences of each active expert."""
    routes = tl.arange(0, 32)
    ids = tl.load(Ids + routes)
    weights = tl.load(Route + routes)
    active = (ids >= 0) & (weights != 0.0)
    same = (ids[:, None] == ids[None, :]) & active[:, None] & active[None, :]
    prior = tl.sum((same & (routes[None, :] < routes[:, None])).to(tl.int32), axis=1)
    anchor = active & ((prior & 1) == 0)
    following = tl.min(tl.where(same & (routes[None, :] > routes[:, None]), routes[None, :], 32), axis=1)
    # Inactive slots own one zero-output group. A nonanchor active slot is
    # written by its earlier same-expert anchor and owns no separate group.
    first = tl.where(anchor | ~active, routes, -1)
    second = tl.where(anchor & (following < 32), following, -1)
    tl.store(Pairs + routes * 2, first)
    tl.store(Pairs + routes * 2 + 1, second)


@triton.jit
def widen_e4m3fn_to_fp32(x):
    bits = x.to(tl.uint8, bitcast=True).to(tl.uint32)
    magnitude = bits & 0x7F
    normal = (magnitude << 20) + 0x3C000000
    subnormal = ((magnitude & 7).to(tl.float32) * 0.001953125).to(
        tl.uint32, bitcast=True
    )
    value = tl.where(magnitude < 8, subnormal, normal)
    value = tl.where(magnitude == 0x7F, 0x7FC00000, value).to(tl.uint32)
    value = value | ((bits & 0x80) << 24)
    return value.to(tl.float32, bitcast=True)

@triton.jit
def _gfx1151_fp8_moe_gemv_pair2(
    A, B, C, As, Bs, Ids, Route, Pairs,
    N: tl.constexpr, K: tl.constexpr, AS_M: tl.constexpr, AS_K: tl.constexpr,
    TOP_K: tl.constexpr, MUL_ROUTE: tl.constexpr, BLOCK_N: tl.constexpr,
    KG: tl.constexpr, SKIP_ZERO_ROUTE: tl.constexpr = False,
):
    tl.static_assert(N == 1024 and K == 4096 and TOP_K == 8 and BLOCK_N == 1 and KG == 16 and SKIP_ZERO_ROUTE, "PAIR_FIXED_GATE_UP_CONTRACT")
    group = tl.program_id(1)
    route0 = tl.load(Pairs + group * 2)
    route1 = tl.load(Pairs + group * 2 + 1)
    if route0 < 0:
        return
    expert = tl.load(Ids + route0)
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    skip = expert < 0
    if SKIP_ZERO_ROUTE:
        skip = skip | (tl.load(Route + route0) == 0.0)
    if skip:
        tl.store(C + route0 * N + rows, 0.0)
        return
    offsets = tl.arange(0, KG * 128)
    groups = tl.arange(0, KG)
    a_row0 = route0 // TOP_K
    a_row1 = route1 // TOP_K
    acc0 = tl.zeros((BLOCK_N,), tl.float32)
    acc1 = tl.zeros((BLOCK_N,), tl.float32)
    for start in range(0, K // 128, KG):
        k = start * 128 + offsets
        a0 = widen_e4m3fn_to_fp32(tl.load(A + a_row0 * K + k)).reshape(KG, 128)
        b = widen_e4m3fn_to_fp32(tl.load(B + expert * N * K + rows[:, None] * K + k[None, :])).reshape(BLOCK_N, KG, 128)
        dots0 = tl.sum(a0[None, :, :] * b, axis=2)
        scales_a0 = tl.load(As + a_row0 * AS_M + (start + groups) * AS_K)
        scales_b = tl.load(Bs + expert * (N // 128) * (K // 128) + (rows // 128)[:, None] * (K // 128) + start + groups[None, :])
        for g in tl.static_range(KG):
            dot0 = tl.gather(dots0, tl.full((BLOCK_N, 1), g, tl.int32), axis=1).reshape(BLOCK_N)
            scale_a0 = tl.sum(tl.where(groups == g, scales_a0, 0), axis=0)
            scale_b = tl.gather(scales_b, tl.full((BLOCK_N, 1), g, tl.int32), axis=1).reshape(BLOCK_N)
            acc0 += dot0 * (scale_a0 * scale_b)
        if route1 >= 0:
            a1 = widen_e4m3fn_to_fp32(tl.load(A + a_row1 * K + k)).reshape(KG, 128)
            dots1 = tl.sum(a1[None, :, :] * b, axis=2)
            scales_a1 = tl.load(As + a_row1 * AS_M + (start + groups) * AS_K)
            for g in tl.static_range(KG):
                dot1 = tl.gather(dots1, tl.full((BLOCK_N, 1), g, tl.int32), axis=1).reshape(BLOCK_N)
                scale_a1 = tl.sum(tl.where(groups == g, scales_a1, 0), axis=0)
                scale_b = tl.gather(scales_b, tl.full((BLOCK_N, 1), g, tl.int32), axis=1).reshape(BLOCK_N)
                acc1 += dot1 * (scale_a1 * scale_b)

    if MUL_ROUTE:
        acc0 *= tl.load(Route + route0)
    tl.store(C + route0 * N + rows, acc0.to(C.dtype.element_ty))
    if route1 >= 0:
        if MUL_ROUTE:
            acc1 *= tl.load(Route + route1)
        tl.store(C + route1 * N + rows, acc1.to(C.dtype.element_ty))
