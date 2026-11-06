#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fused-dequant W4A16 GEMV MoE decode kernel for gfx1151 and gfx1030.

This is the low-M kernel, not a prefill kernel.  It targets M=1..16 (the sweep
also includes M=32 as the crossover probe), where expert weights dominate the
working set and a rows-GEMV/thin-tile launch can win by streaming half-byte
weights.  Routing slots are sorted by expert, a program owns one thin token
block and one or two adjacent output rows, and W2 uses the proven FP32 atomic-add
reduction into the final token output.

Memory-access strategy
----------------------
This is a wave32 row-stream kernel, modelled on the access structure of
llama.cpp's ``mul_mat_vec_q``/MMVQ path.  A program owns only one or two output
rows.  Adjacent lanes consume adjacent packed words along K, and the headline
GLM configuration loads 1024 values = 128 INT32 words = 512 aligned bytes per
row and iteration.  With one wave that gives the backend four consecutive words
per lane, the natural source shape for 128-bit VMEM.

The wide source span is not widely dequantized.  It remains packed while an
unrolled group-128 is unpacked, multiplied, and retired.  Four independent FP32
accumulator chains break the reduction dependency; W1 issues independent gate
and up streams, and W2 can issue two independent output-row streams.

The packed-load loop is an explicit ``tl.range(..., num_stages=1|2)`` software
pipeline.  Packed weights, scales, zero-points, and activations are issued before
the first unpack in each iteration.  One zero-point word per group is loaded and
broadcast to the program's adjacent rows; every scale is loaded once and
broadcast over its 128 values and all routed slots in the token block.

LDS budget
----------
There is no explicit shared-memory/LDS allocation and no ``tl.dot`` operand
staging.  The tuning space contains ``num_stages=1`` and ``2`` only.  The script
reports logical source/live bytes but does not label compiler temporaries as
literal LDS.  Inspect Triton's compiled ``metadata.shared`` on target.

gfx1030 / V620 target
---------------------
The proven same-runtime comparator is llama.cpp Q4_K at 334 GB/s on the V620.
The old broad-output Triton tile reached roughly 155 GB/s and did not respond to
84 tile configurations.  This version replaces that execution shape with the
MMVQ-like row stream and keeps only a small A/B search over stream width,
one/two rows, one/two waves, route reuse, and explicit pipeline depth.  No
configuration requests fp8, WMMA, wave64, or more than two stages.

Weight layout
-------------
Packing is exactly the compressed-tensors layout used by
``strix-int4-grouped-moe.py``:

* logical ``[N, K]`` -> packed ``[N, K/8]`` INT32,
* signed values ``[-8, 7]`` are stored as ``q + 8`` at shifts 0,4,...,28,
* group size is 128 along the reduction dimension,
* asymmetric zero-points are packed across N as ``[ceil(N/8), K/128]``.

GLM-5.2 is E=64/rank, K=6144, I=2048, top-8.  Asymmetric Canada/GPTQ layout is
the default; pass ``--symmetric`` for a no-zero-point checkpoint.  GPTQ
act-order tensors with non-sequential ``weight_g_idx`` must be restored to
sequential K order before use.

The verifier dequantizes the exact packed representation to BF16 and runs a
torch grouped-FFN reference.  On gfx1151 the sweep benchmarks this fused
kernel, the working FP8 grouped kernel, and the known-surviving naive INT4
``bm16_n1=64_n2=64`` config on identical inputs and shapes.  No gfx1151 result
is claimed here: the kernels were compiled offline and interpreter-checked in a
sandbox without a ROCm GPU, and must be measured on the target machine.  gfx1030
has no native fp8 path, so the same three-way table and JSON schema report FP8
as ``n/a`` there rather than attempting an unsupported fp8 kernel.

Usage
-----
::

    HIP_VISIBLE_DEVICES=1 nix run .#therock-python -- \
      lib/bench/strix-int4-fused-gemv-moe.py --verify-only

    HIP_VISIBLE_DEVICES=1 nix run .#therock-python -- \
      lib/bench/strix-int4-fused-gemv-moe.py \
      --tune-only --shape glm52 --m 1,4,8 --iters 30 --warmup 8 \
      --out strix_int4_fused_gemv_moe_results.json

    HIP_VISIBLE_DEVICES=0 nix run \
      .#legacyPackages.x86_64-linux.gfx1030.therock-python -- \
      lib/bench/strix-int4-fused-gemv-moe.py \
      --tune-only --shape glm52 --m 1,4,8
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

try:
    import torch
except (ImportError, OSError) as exc:  # Static/CPU-only environments.
    torch = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

try:
    import triton
    import triton.language as tl
except (ImportError, OSError) as exc:  # --help and AST checks remain usable.
    triton = None
    tl = None
    _TRITON_IMPORT_ERROR = exc
else:
    _TRITON_IMPORT_ERROR = None


GROUP_SIZE = 128
PACK_FACTOR = 8
PACKED_GROUP_WORDS = GROUP_SIZE // PACK_FACTOR
INT4_OFFSET = 8
VERIFY_TOL = 1.5e-2
GFX1151_PEAK_GBPS = 256.0
GFX1030_PEAK_GBPS = 512.0

SHAPES = {
    "glm52": {"e": 64, "i": 2048, "k": 6144, "topk": 8},
    "hy3": {"e": 192, "i": 384, "k": 4096, "topk": 8},
    "deepseek": {"e": 64, "i": 2048, "k": 7168, "topk": 8},
}


@dataclass(frozen=True)
class TargetProfile:
    gcn_arch: str
    config_set: str
    peak_gbps: float
    native_fp8: bool


def _require_runtime() -> None:
    missing = []
    if torch is None:
        missing.append(f"torch ({_TORCH_IMPORT_ERROR})")
    if triton is None:
        missing.append(f"triton ({_TRITON_IMPORT_ERROR})")
    if missing:
        raise RuntimeError("missing GPU benchmark dependencies: " + ", ".join(missing))


def detect_target_profile(device_index: int = 0) -> TargetProfile:
    """Select tuning and reporting from PyTorch's ROCm architecture string."""
    properties = torch.cuda.get_device_properties(device_index)
    raw_arch = str(getattr(properties, "gcnArchName", "") or "")
    # ROCm can append feature flags, for example ``gfx1030:sramecc-:xnack-``.
    gcn_arch = raw_arch.lower().split(":", 1)[0]
    if gcn_arch == "gfx1030":
        return TargetProfile(
            gcn_arch=gcn_arch,
            config_set="gfx1030",
            peak_gbps=GFX1030_PEAK_GBPS,
            native_fp8=False,
        )
    if gcn_arch == "gfx1151":
        return TargetProfile(
            gcn_arch=gcn_arch,
            config_set="gfx1151",
            peak_gbps=GFX1151_PEAK_GBPS,
            native_fp8=True,
        )

    # Preserve the pre-existing gfx1151 behavior when a PyTorch build does not
    # expose gcnArchName.  The selection is printed and recorded in JSON so an
    # unexpected target cannot silently masquerade as a measured gfx1030 run.
    return TargetProfile(
        gcn_arch=gcn_arch or "unknown",
        config_set="gfx1151",
        peak_gbps=GFX1151_PEAK_GBPS,
        native_fp8=True,
    )


# --------------------------------------------------------------------------- #
# Proven sorted-token/grouped-expert dispatch.
# --------------------------------------------------------------------------- #
def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_m: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Sort routing slots by expert and pad each expert run to ``block_m``."""
    device = topk_ids.device
    m, topk = topk_ids.shape
    numel = m * topk
    flat_e = topk_ids.reshape(-1).to(torch.int64)
    valid = flat_e >= 0

    counts = torch.bincount(flat_e[valid], minlength=num_experts)[:num_experts]
    num_blocks_per_e = (counts + block_m - 1) // block_m
    total_blocks = int(num_blocks_per_e.sum().item())
    if total_blocks == 0:
        empty = torch.empty(0, dtype=torch.int32, device=device)
        return empty, empty, numel

    slot_idx = torch.arange(numel, device=device)
    valid_slots = slot_idx[valid]
    valid_experts = flat_e[valid]
    order = torch.argsort(valid_experts)
    sorted_slots_compact = valid_slots[order]
    sorted_experts = valid_experts[order]

    src_start = torch.zeros(num_experts, dtype=torch.int64, device=device)
    src_start[1:] = torch.cumsum(counts, 0)[:-1]
    pad_start = torch.zeros(num_experts, dtype=torch.int64, device=device)
    pad_start[1:] = torch.cumsum(num_blocks_per_e, 0)[:-1] * block_m

    sorted_slot_ids = torch.full(
        (total_blocks * block_m,), numel, dtype=torch.int32, device=device
    )
    within = torch.arange(valid_slots.numel(), device=device)
    within = within - src_start[sorted_experts]
    dest = pad_start[sorted_experts] + within
    sorted_slot_ids[dest] = sorted_slots_compact.to(torch.int32)
    expert_ids = torch.repeat_interleave(
        torch.arange(num_experts, device=device, dtype=torch.int32),
        num_blocks_per_e,
    )
    return sorted_slot_ids, expert_ids, numel


# --------------------------------------------------------------------------- #
# Fused-dequant GEMV kernels.
#
# A program owns one or a few adjacent output rows.  Its innermost tensor is a
# 512/1024-element K stream (64/128 adjacent INT32 words), so one wave sees
# naturally aligned, contiguous VMEM rather than a wide output-row tile.  Only
# one group-128 is unpacked at a time.  There is no BF16 `w` tensor or `tl.dot`.
# --------------------------------------------------------------------------- #
if triton is not None:

    @triton.jit
    def _unpack_int4_stream_group(
        words,
        ROWS_PER_PROGRAM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        PACK_FACTOR: tl.constexpr,
        INT4_OFFSET: tl.constexpr,
    ):
        """Unpack one group while keeping the other prefetched groups packed."""
        shifts = tl.arange(0, PACK_FACTOR) * 4
        unpacked = (
            (words[:, :, None] >> shifts[None, None, :]) & 0xF
        ) - INT4_OFFSET
        return tl.reshape(unpacked, (ROWS_PER_PROGRAM, GROUP_SIZE))


    @triton.jit
    def _unpack_stream_zero_points(
        words,
        output_row0,
        ROWS_PER_PROGRAM: tl.constexpr,
        GROUPS_PER_LOAD: tl.constexpr,
        PACK_FACTOR: tl.constexpr,
        INT4_OFFSET: tl.constexpr,
    ):
        """Broadcast one packed metadata row to its adjacent output rows."""
        row_in_word = (
            output_row0 + tl.arange(0, ROWS_PER_PROGRAM)
        ) % PACK_FACTOR
        shifts = row_in_word * 4
        return (
            (words[None, :] >> shifts[:, None]) & 0xF
        ) - INT4_OFFSET


    @triton.jit
    def _stream_group_dot(
        activation,
        words,
        scale,
        zero_point,
        HAS_ZP: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        PACK_FACTOR: tl.constexpr,
        INT4_OFFSET: tl.constexpr,
    ):
        """Dequantize one group and return its small register-blocked partial."""
        q = _unpack_int4_stream_group(
            words,
            ROWS_PER_PROGRAM,
            GROUP_SIZE,
            PACK_FACTOR,
            INT4_OFFSET,
        )
        if HAS_ZP:
            q = q - zero_point[:, None]
        return (
            tl.sum(
                activation[:, None, :].to(tl.float32)
                * q[None, :, :].to(tl.float32),
                axis=2,
            )
            * scale[None, :].to(tl.float32)
        )


    @triton.jit
    def _stream_two_group_partials(
        activation,
        words,
        scale,
        zero_point,
        HAS_ZP: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        PACK_FACTOR: tl.constexpr,
        INT4_OFFSET: tl.constexpr,
    ):
        """Split a group-last two-group source without materializing both q's."""
        act0, act1 = tl.split(activation)
        words0, words1 = tl.split(words)
        scale0, scale1 = tl.split(scale)
        zp0, zp1 = tl.split(zero_point)
        partial0 = _stream_group_dot(
            act0,
            words0,
            scale0,
            zp0,
            HAS_ZP,
            ROWS_PER_PROGRAM,
            GROUP_SIZE,
            PACK_FACTOR,
            INT4_OFFSET,
        )
        partial1 = _stream_group_dot(
            act1,
            words1,
            scale1,
            zp1,
            HAS_ZP,
            ROWS_PER_PROGRAM,
            GROUP_SIZE,
            PACK_FACTOR,
            INT4_OFFSET,
        )
        return partial0, partial1


    @triton.jit
    def _stream_four_group_partials(
        activation,
        words,
        scale,
        zero_point,
        HAS_ZP: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        PACK_FACTOR: tl.constexpr,
        INT4_OFFSET: tl.constexpr,
    ):
        """Split four prefetched groups into four independent dot partials."""
        activation = tl.reshape(
            activation, (BLOCK_M, GROUP_SIZE, 2, 2)
        )
        words = tl.reshape(
            words,
            (
                ROWS_PER_PROGRAM,
                GROUP_SIZE // PACK_FACTOR,
                2,
                2,
            ),
        )
        scale = tl.reshape(scale, (ROWS_PER_PROGRAM, 2, 2))
        zero_point = tl.reshape(
            zero_point, (ROWS_PER_PROGRAM, 2, 2)
        )

        act_even, act_odd = tl.split(activation)
        words_even, words_odd = tl.split(words)
        scale_even, scale_odd = tl.split(scale)
        zp_even, zp_odd = tl.split(zero_point)

        # Reshape order is [group // 2, group % 2].  The first split selects
        # even/odd groups; the second yields (0,2) and (1,3).
        p0, p2 = _stream_two_group_partials(
            act_even,
            words_even,
            scale_even,
            zp_even,
            HAS_ZP,
            ROWS_PER_PROGRAM,
            GROUP_SIZE,
            PACK_FACTOR,
            INT4_OFFSET,
        )
        p1, p3 = _stream_two_group_partials(
            act_odd,
            words_odd,
            scale_odd,
            zp_odd,
            HAS_ZP,
            ROWS_PER_PROGRAM,
            GROUP_SIZE,
            PACK_FACTOR,
            INT4_OFFSET,
        )
        return p0, p1, p2, p3


    @triton.jit
    def _fused_w1_silu_int4_gemv_kernel(
        X,                      # [M, K] BF16/FP16
        W1_PACKED,              # [E, 2I, K/8] INT32
        W1_SCALE,               # [E, 2I, K/128] BF16/FP16
        W1_ZERO_POINT,          # [E, ceil(2I/8), K/128] packed INT32
        TOPK_WEIGHTS,
        SORTED_SLOTS,
        EXPERT_IDS,
        N_TOKENS_POST,
        INTERMEDIATE,           # [M*topk, I] BF16
        num_valid,
        TOPK: tl.constexpr,
        I: tl.constexpr,
        K: tl.constexpr,
        APPLY_ROUTER_WEIGHT_ON_INPUT: tl.constexpr,
        HAS_ZP: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        PACK_FACTOR: tl.constexpr,
        INT4_OFFSET: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PIPELINE_STAGES: tl.constexpr,
    ):
        tl.static_assert(BLOCK_K % GROUP_SIZE == 0)
        tl.static_assert(K % BLOCK_K == 0)
        tl.static_assert(I % ROWS_PER_PROGRAM == 0)
        tl.static_assert(PACK_FACTOR % ROWS_PER_PROGRAM == 0)
        tl.static_assert(PIPELINE_STAGES <= 2)
        GROUPS_PER_LOAD: tl.constexpr = BLOCK_K // GROUP_SIZE
        WORDS_PER_GROUP: tl.constexpr = GROUP_SIZE // PACK_FACTOR
        WORDS_PER_LOAD: tl.constexpr = BLOCK_K // PACK_FACTOR
        GROUPS_K: tl.constexpr = K // GROUP_SIZE
        WORDS_K: tl.constexpr = K // PACK_FACTOR

        pid_m = tl.program_id(0)
        if pid_m * BLOCK_M >= tl.load(N_TOKENS_POST):
            return
        pid_n = tl.program_id(1)
        expert = tl.load(EXPERT_IDS + pid_m)

        block_slots = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        slot = tl.load(SORTED_SLOTS + block_slots)
        slot_mask = slot < num_valid
        input_row = tl.where(slot_mask, slot // TOPK, 0)

        output_row0 = pid_n * ROWS_PER_PROGRAM
        output_rows = output_row0 + tl.arange(0, ROWS_PER_PROGRAM)
        router_weight = tl.load(
            TOPK_WEIGHTS + slot, mask=slot_mask, other=0.0
        ).to(tl.float32)
        router_weight_in = tl.where(
            APPLY_ROUTER_WEIGHT_ON_INPUT, router_weight, 1.0
        )

        # Four recurrence chains let independent group reductions and the two
        # gate/up streams overlap instead of serializing behind one FP32 acc.
        gate0 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)
        gate1 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)
        gate2 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)
        gate3 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)
        up0 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)
        up1 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)
        up2 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)
        up3 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)

        expert_words = W1_PACKED + expert * (2 * I * WORDS_K)
        expert_scales = W1_SCALE + expert * (2 * I * GROUPS_K)
        expert_zp = (
            W1_ZERO_POINT
            + expert * ((2 * I // PACK_FACTOR) * GROUPS_K)
        )
        word_lane = tl.max_contiguous(
            tl.arange(0, WORDS_PER_LOAD), WORDS_PER_LOAD
        )
        group_lane = tl.max_contiguous(
            tl.arange(0, GROUPS_PER_LOAD), GROUPS_PER_LOAD
        )

        # tl.range attaches the two-stage software pipeline to this exact
        # packed-load loop.  In each stage all gate/up/scale/zp/input loads are
        # issued before any unpack, exposing several independent VMEM streams.
        for k0 in tl.range(
            0, K, BLOCK_K, num_stages=PIPELINE_STAGES
        ):
            word0 = k0 // PACK_FACTOR
            group0 = k0 // GROUP_SIZE
            word_offsets = word0 + word_lane
            group_offsets = group0 + group_lane

            gate_words = tl.load(
                expert_words
                + output_rows[:, None] * WORDS_K
                + word_offsets[None, :]
            )
            up_words = tl.load(
                expert_words
                + (I + output_rows)[:, None] * WORDS_K
                + word_offsets[None, :]
            )
            gate_words = tl.reshape(
                gate_words,
                (
                    ROWS_PER_PROGRAM,
                    GROUPS_PER_LOAD,
                    WORDS_PER_GROUP,
                ),
            )
            up_words = tl.reshape(
                up_words,
                (
                    ROWS_PER_PROGRAM,
                    GROUPS_PER_LOAD,
                    WORDS_PER_GROUP,
                ),
            )
            gate_scale = tl.load(
                expert_scales
                + output_rows[:, None] * GROUPS_K
                + group_offsets[None, :]
            )
            up_scale = tl.load(
                expert_scales
                + (I + output_rows)[:, None] * GROUPS_K
                + group_offsets[None, :]
            )

            if HAS_ZP:
                # ROWS_PER_PROGRAM divides eight, so the program's adjacent
                # rows share exactly one packed zero-point word per group.
                gate_zp_words = tl.load(
                    expert_zp
                    + (output_row0 // PACK_FACTOR) * GROUPS_K
                    + group_offsets
                )
                up_zp_words = tl.load(
                    expert_zp
                    + ((I + output_row0) // PACK_FACTOR) * GROUPS_K
                    + group_offsets
                )
                gate_zp = _unpack_stream_zero_points(
                    gate_zp_words,
                    output_row0,
                    ROWS_PER_PROGRAM,
                    GROUPS_PER_LOAD,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                up_zp = _unpack_stream_zero_points(
                    up_zp_words,
                    I + output_row0,
                    ROWS_PER_PROGRAM,
                    GROUPS_PER_LOAD,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
            else:
                gate_zp = tl.zeros(
                    (ROWS_PER_PROGRAM, GROUPS_PER_LOAD), tl.int32
                )
                up_zp = tl.zeros(
                    (ROWS_PER_PROGRAM, GROUPS_PER_LOAD), tl.int32
                )

            input_offsets = k0 + tl.arange(0, BLOCK_K)
            activation = tl.load(
                X + input_row[:, None] * K + input_offsets[None, :],
                mask=slot_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            activation = (
                activation * router_weight_in[:, None]
            ).to(tl.bfloat16)
            activation = tl.reshape(
                activation, (BLOCK_M, GROUPS_PER_LOAD, GROUP_SIZE)
            )

            # Move the group axis last so tl.split can extract compile-time
            # groups without an indexed slice.  This retains the one wide VMEM
            # load while only one group's q expansion is consumed at a time.
            activation = tl.trans(activation, (0, 2, 1))
            gate_words = tl.trans(gate_words, (0, 2, 1))
            up_words = tl.trans(up_words, (0, 2, 1))
            if GROUPS_PER_LOAD == 1:
                activation_g = tl.reshape(
                    activation, (BLOCK_M, GROUP_SIZE)
                )
                gate_words_g = tl.reshape(
                    gate_words,
                    (ROWS_PER_PROGRAM, WORDS_PER_GROUP),
                )
                up_words_g = tl.reshape(
                    up_words,
                    (ROWS_PER_PROGRAM, WORDS_PER_GROUP),
                )
                gate_scale_g = tl.reshape(
                    gate_scale, (ROWS_PER_PROGRAM,)
                )
                up_scale_g = tl.reshape(
                    up_scale, (ROWS_PER_PROGRAM,)
                )
                gate_zp_g = tl.reshape(
                    gate_zp, (ROWS_PER_PROGRAM,)
                )
                up_zp_g = tl.reshape(up_zp, (ROWS_PER_PROGRAM,))
                gate0 += _stream_group_dot(
                    activation_g,
                    gate_words_g,
                    gate_scale_g,
                    gate_zp_g,
                    HAS_ZP,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                up0 += _stream_group_dot(
                    activation_g,
                    up_words_g,
                    up_scale_g,
                    up_zp_g,
                    HAS_ZP,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
            elif GROUPS_PER_LOAD == 2:
                gp0, gp1 = _stream_two_group_partials(
                    activation,
                    gate_words,
                    gate_scale,
                    gate_zp,
                    HAS_ZP,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                up0p, up1p = _stream_two_group_partials(
                    activation,
                    up_words,
                    up_scale,
                    up_zp,
                    HAS_ZP,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                gate0 += gp0
                gate1 += gp1
                up0 += up0p
                up1 += up1p
            elif GROUPS_PER_LOAD == 4:
                gp0, gp1, gp2, gp3 = _stream_four_group_partials(
                    activation,
                    gate_words,
                    gate_scale,
                    gate_zp,
                    HAS_ZP,
                    BLOCK_M,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                up0p, up1p, up2p, up3p = (
                    _stream_four_group_partials(
                        activation,
                        up_words,
                        up_scale,
                        up_zp,
                        HAS_ZP,
                        BLOCK_M,
                        ROWS_PER_PROGRAM,
                        GROUP_SIZE,
                        PACK_FACTOR,
                        INT4_OFFSET,
                    )
                )
                gate0 += gp0
                gate1 += gp1
                gate2 += gp2
                gate3 += gp3
                up0 += up0p
                up1 += up1p
                up2 += up2p
                up3 += up3p
            else:
                # Eight group-last values split into the ordered even stream
                # (0,2,4,6) and odd stream (1,3,5,7).
                activation8 = tl.reshape(
                    activation, (BLOCK_M, GROUP_SIZE, 4, 2)
                )
                gate_words8 = tl.reshape(
                    gate_words,
                    (ROWS_PER_PROGRAM, WORDS_PER_GROUP, 4, 2),
                )
                up_words8 = tl.reshape(
                    up_words,
                    (ROWS_PER_PROGRAM, WORDS_PER_GROUP, 4, 2),
                )
                gate_scale8 = tl.reshape(
                    gate_scale, (ROWS_PER_PROGRAM, 4, 2)
                )
                up_scale8 = tl.reshape(
                    up_scale, (ROWS_PER_PROGRAM, 4, 2)
                )
                gate_zp8 = tl.reshape(
                    gate_zp, (ROWS_PER_PROGRAM, 4, 2)
                )
                up_zp8 = tl.reshape(
                    up_zp, (ROWS_PER_PROGRAM, 4, 2)
                )
                act_even, act_odd = tl.split(activation8)
                gw_even, gw_odd = tl.split(gate_words8)
                uw_even, uw_odd = tl.split(up_words8)
                gs_even, gs_odd = tl.split(gate_scale8)
                us_even, us_odd = tl.split(up_scale8)
                gz_even, gz_odd = tl.split(gate_zp8)
                uz_even, uz_odd = tl.split(up_zp8)

                ge0, ge1, ge2, ge3 = _stream_four_group_partials(
                    act_even,
                    gw_even,
                    gs_even,
                    gz_even,
                    HAS_ZP,
                    BLOCK_M,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                go0, go1, go2, go3 = _stream_four_group_partials(
                    act_odd,
                    gw_odd,
                    gs_odd,
                    gz_odd,
                    HAS_ZP,
                    BLOCK_M,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                ue0, ue1, ue2, ue3 = _stream_four_group_partials(
                    act_even,
                    uw_even,
                    us_even,
                    uz_even,
                    HAS_ZP,
                    BLOCK_M,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                uo0, uo1, uo2, uo3 = _stream_four_group_partials(
                    act_odd,
                    uw_odd,
                    us_odd,
                    uz_odd,
                    HAS_ZP,
                    BLOCK_M,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                gate0 += ge0 + ge2
                gate1 += go0 + go2
                gate2 += ge1 + ge3
                gate3 += go1 + go3
                up0 += ue0 + ue2
                up1 += uo0 + uo2
                up2 += ue1 + ue3
                up3 += uo1 + uo3

        gate = (gate0 + gate2) + (gate1 + gate3)
        up = (up0 + up2) + (up1 + up3)
        act = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)
        tl.store(
            INTERMEDIATE
            + slot[:, None] * I + output_rows[None, :],
            act,
            mask=slot_mask[:, None],
        )


    @triton.jit
    def _fused_w2_reduce_int4_gemv_kernel(
        INTERMEDIATE,           # [M*topk, I] BF16
        W2_PACKED,              # [E, K, I/8] INT32
        W2_SCALE,               # [E, K, I/128] BF16/FP16
        W2_ZERO_POINT,          # [E, ceil(K/8), I/128] packed INT32
        TOPK_WEIGHTS,
        SORTED_SLOTS,
        EXPERT_IDS,
        N_TOKENS_POST,
        OUT,                    # [M, K] FP32 atomic-add target
        num_valid,
        stride_om, stride_ok,
        TOPK: tl.constexpr,
        I: tl.constexpr,
        K: tl.constexpr,
        APPLY_ROUTER_WEIGHT_ON_INPUT: tl.constexpr,
        HAS_ZP: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        PACK_FACTOR: tl.constexpr,
        INT4_OFFSET: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PIPELINE_STAGES: tl.constexpr,
    ):
        tl.static_assert(BLOCK_K % GROUP_SIZE == 0)
        tl.static_assert(I % BLOCK_K == 0)
        tl.static_assert(K % ROWS_PER_PROGRAM == 0)
        tl.static_assert(PACK_FACTOR % ROWS_PER_PROGRAM == 0)
        tl.static_assert(PIPELINE_STAGES <= 2)
        GROUPS_PER_LOAD: tl.constexpr = BLOCK_K // GROUP_SIZE
        WORDS_PER_GROUP: tl.constexpr = GROUP_SIZE // PACK_FACTOR
        WORDS_PER_LOAD: tl.constexpr = BLOCK_K // PACK_FACTOR
        GROUPS_I: tl.constexpr = I // GROUP_SIZE
        WORDS_I: tl.constexpr = I // PACK_FACTOR

        pid_m = tl.program_id(0)
        if pid_m * BLOCK_M >= tl.load(N_TOKENS_POST):
            return
        pid_n = tl.program_id(1)
        expert = tl.load(EXPERT_IDS + pid_m)

        block_slots = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        slot = tl.load(SORTED_SLOTS + block_slots)
        slot_mask = slot < num_valid
        input_row = tl.where(slot_mask, slot // TOPK, 0)
        output_row0 = pid_n * ROWS_PER_PROGRAM
        output_rows = output_row0 + tl.arange(0, ROWS_PER_PROGRAM)

        acc0 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)
        acc1 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)
        acc2 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)
        acc3 = tl.zeros((BLOCK_M, ROWS_PER_PROGRAM), tl.float32)

        expert_words = W2_PACKED + expert * (K * WORDS_I)
        expert_scales = W2_SCALE + expert * (K * GROUPS_I)
        expert_zp = (
            W2_ZERO_POINT
            + expert * ((K // PACK_FACTOR) * GROUPS_I)
        )
        word_lane = tl.max_contiguous(
            tl.arange(0, WORDS_PER_LOAD), WORDS_PER_LOAD
        )
        group_lane = tl.max_contiguous(
            tl.arange(0, GROUPS_PER_LOAD), GROUPS_PER_LOAD
        )

        for i0 in tl.range(
            0, I, BLOCK_K, num_stages=PIPELINE_STAGES
        ):
            word0 = i0 // PACK_FACTOR
            group0 = i0 // GROUP_SIZE
            word_offsets = word0 + word_lane
            group_offsets = group0 + group_lane

            words = tl.load(
                expert_words
                + output_rows[:, None] * WORDS_I
                + word_offsets[None, :]
            )
            words = tl.reshape(
                words,
                (
                    ROWS_PER_PROGRAM,
                    GROUPS_PER_LOAD,
                    WORDS_PER_GROUP,
                ),
            )
            scale = tl.load(
                expert_scales
                + output_rows[:, None] * GROUPS_I
                + group_offsets[None, :]
            )
            if HAS_ZP:
                zp_words = tl.load(
                    expert_zp
                    + (output_row0 // PACK_FACTOR) * GROUPS_I
                    + group_offsets
                )
                zp = _unpack_stream_zero_points(
                    zp_words,
                    output_row0,
                    ROWS_PER_PROGRAM,
                    GROUPS_PER_LOAD,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
            else:
                zp = tl.zeros(
                    (ROWS_PER_PROGRAM, GROUPS_PER_LOAD), tl.int32
                )

            input_offsets = i0 + tl.arange(0, BLOCK_K)
            activation = tl.load(
                INTERMEDIATE
                + slot[:, None] * I
                + input_offsets[None, :],
                mask=slot_mask[:, None],
                other=0.0,
            )
            activation = tl.reshape(
                activation, (BLOCK_M, GROUPS_PER_LOAD, GROUP_SIZE)
            )
            activation = tl.trans(activation, (0, 2, 1))
            words = tl.trans(words, (0, 2, 1))
            if GROUPS_PER_LOAD == 1:
                partial = _stream_group_dot(
                    tl.reshape(activation, (BLOCK_M, GROUP_SIZE)),
                    tl.reshape(
                        words, (ROWS_PER_PROGRAM, WORDS_PER_GROUP)
                    ),
                    tl.reshape(scale, (ROWS_PER_PROGRAM,)),
                    tl.reshape(zp, (ROWS_PER_PROGRAM,)),
                    HAS_ZP,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                acc0 += partial
            elif GROUPS_PER_LOAD == 2:
                p0, p1 = _stream_two_group_partials(
                    activation,
                    words,
                    scale,
                    zp,
                    HAS_ZP,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                acc0 += p0
                acc1 += p1
            elif GROUPS_PER_LOAD == 4:
                p0, p1, p2, p3 = _stream_four_group_partials(
                    activation,
                    words,
                    scale,
                    zp,
                    HAS_ZP,
                    BLOCK_M,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                acc0 += p0
                acc1 += p1
                acc2 += p2
                acc3 += p3
            else:
                activation8 = tl.reshape(
                    activation, (BLOCK_M, GROUP_SIZE, 4, 2)
                )
                words8 = tl.reshape(
                    words,
                    (ROWS_PER_PROGRAM, WORDS_PER_GROUP, 4, 2),
                )
                scale8 = tl.reshape(
                    scale, (ROWS_PER_PROGRAM, 4, 2)
                )
                zp8 = tl.reshape(zp, (ROWS_PER_PROGRAM, 4, 2))
                act_even, act_odd = tl.split(activation8)
                words_even, words_odd = tl.split(words8)
                scale_even, scale_odd = tl.split(scale8)
                zp_even, zp_odd = tl.split(zp8)
                pe0, pe1, pe2, pe3 = _stream_four_group_partials(
                    act_even,
                    words_even,
                    scale_even,
                    zp_even,
                    HAS_ZP,
                    BLOCK_M,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                po0, po1, po2, po3 = _stream_four_group_partials(
                    act_odd,
                    words_odd,
                    scale_odd,
                    zp_odd,
                    HAS_ZP,
                    BLOCK_M,
                    ROWS_PER_PROGRAM,
                    GROUP_SIZE,
                    PACK_FACTOR,
                    INT4_OFFSET,
                )
                acc0 += pe0 + pe2
                acc1 += po0 + po2
                acc2 += pe1 + pe3
                acc3 += po1 + po3

        acc = (acc0 + acc2) + (acc1 + acc3)
        router_weight = tl.load(
            TOPK_WEIGHTS + slot, mask=slot_mask, other=0.0
        ).to(tl.float32)
        router_weight_out = tl.where(
            APPLY_ROUTER_WEIGHT_ON_INPUT, 1.0, router_weight
        )
        acc *= router_weight_out[:, None]
        tl.atomic_add(
            OUT
            + input_row[:, None] * stride_om
            + output_rows[None, :] * stride_ok,
            acc,
            mask=slot_mask[:, None],
        )

else:
    _fused_w1_silu_int4_gemv_kernel = None
    _fused_w2_reduce_int4_gemv_kernel = None


# --------------------------------------------------------------------------- #
# Python wrapper and launch configurations.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    block_m: int = 1
    # These retain their historical JSON names, but now mean adjacent output
    # rows per streaming program rather than a wide output-column tile.
    block_n1: int = 1
    block_n2: int = 2
    block_k: int = 8 * GROUP_SIZE
    num_warps: int = 1
    num_stages: int = 1
    # None preserves the original one-value-for-both-kernels behavior.  The
    # gfx1030 families can tune W2 independently because W1 keeps gate and up
    # reductions live while W2 has only one projection.
    block_k2: int | None = None
    num_warps2: int | None = None
    tuning_family: str = "manual"

    def effective_block_k2(self) -> int:
        return self.block_k if self.block_k2 is None else self.block_k2

    def effective_num_warps2(self) -> int:
        return self.num_warps if self.num_warps2 is None else self.num_warps2

    def key(self) -> str:
        block_k2 = self.effective_block_k2()
        num_warps2 = self.effective_num_warps2()
        k_tag = (
            f"k{self.block_k}"
            if block_k2 == self.block_k
            else f"k1{self.block_k}_k2{block_k2}"
        )
        warps_tag = (
            f"w{self.num_warps}"
            if num_warps2 == self.num_warps
            else f"w1{self.num_warps}_w2{num_warps2}"
        )
        return (
            f"bm{self.block_m}_n1{self.block_n1}_n2{self.block_n2}"
            f"_{k_tag}_{warps_tag}_s{self.num_stages}"
        )

    def result_dict(self) -> dict:
        """JSON form with effective W1/W2 launch choices made explicit."""
        return {
            "block_m": self.block_m,
            "block_n1": self.block_n1,
            "block_n2": self.block_n2,
            "rows_per_program_w1": self.block_n1,
            "rows_per_program_w2": self.block_n2,
            "block_k1": self.block_k,
            "block_k2": self.effective_block_k2(),
            "num_warps1": self.num_warps,
            "num_warps2": self.effective_num_warps2(),
            "num_stages": self.num_stages,
            "tuning_family": self.tuning_family,
        }

    def logical_source_tile_bytes(self) -> int:
        """W1 source/metadata tile bytes; compiler placement is target-dependent."""
        groups = self.block_k // GROUP_SIZE
        packed_pair = 2 * self.block_n1 * (self.block_k // PACK_FACTOR) * 4
        activation = self.block_m * self.block_k * 2
        scale_pair = 2 * self.block_n1 * groups * 2
        # Each <=8-row program reads one packed metadata word per group.
        zp_pair = 2 * groups * 4
        return packed_pair + activation + scale_pair + zp_pair

    def logical_working_set_bytes(self) -> int:
        """Pessimistic logical W1 values, explicitly not an LDS prediction."""
        groups = self.block_k // GROUP_SIZE
        packed_pair = 2 * self.block_n1 * (self.block_k // PACK_FACTOR) * 4
        accumulator_pair = 8 * self.block_m * self.block_n1 * 4
        activation = self.block_m * self.block_k * 2
        # Only one group per projection is unpacked at a time.
        unpack = 2 * self.block_n1 * GROUP_SIZE * 4
        group_partial = (
            2 * self.block_m * self.block_n1 * 4
        )
        metadata = 2 * self.block_n1 * groups * 2 + 2 * groups * 4
        return (
            packed_pair
            + accumulator_pair
            + activation
            + unpack
            + group_partial
            + metadata
        )


def _check_quant_tensors(packed, scales, zero_points, e, n, reduction, name):
    assert packed.dtype == torch.int32, f"{name}_packed must be int32"
    assert packed.shape == (e, n, reduction // PACK_FACTOR), (
        f"bad {name}_packed shape {tuple(packed.shape)}"
    )
    assert scales.shape == (e, n, reduction // GROUP_SIZE), (
        f"bad {name}_scale shape {tuple(scales.shape)}"
    )
    assert scales.dtype in (torch.bfloat16, torch.float16), (
        f"{name}_scale must be bf16/fp16"
    )
    if zero_points is not None:
        assert zero_points.dtype == torch.int32, f"{name}_zero_point must be int32"
        expected = (
            e,
            (n + PACK_FACTOR - 1) // PACK_FACTOR,
            reduction // GROUP_SIZE,
        )
        assert zero_points.shape == expected, (
            f"bad {name}_zero_point shape {tuple(zero_points.shape)}"
        )


def strix_int4_moe_fused_gemv(
    hidden_states: torch.Tensor,
    w1_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    cfg: Config,
    w1_zero_point: torch.Tensor | None = None,
    w2_zero_point: torch.Tensor | None = None,
    apply_router_weight_on_input: bool = False,
    out: torch.Tensor | None = None,
    out_dtype=None,
) -> torch.Tensor:
    """Run sorted-expert W4A16 MoE with inline-dequant thin GEMV kernels."""
    _require_runtime()
    m, k = hidden_states.shape
    e, two_i, packed_k = w1_packed.shape
    e2, k_w2, packed_i = w2_packed.shape
    i = packed_i * PACK_FACTOR
    topk = topk_ids.shape[1]
    assert m <= 32, "this kernel is intentionally limited to decode/crossover M<=32"
    assert k == packed_k * PACK_FACTOR == k_w2, "shape mismatch"
    assert two_i == 2 * i and e == e2, "shape mismatch"
    assert k % GROUP_SIZE == 0 and i % GROUP_SIZE == 0, (
        "reduction dimensions must be divisible by group size 128"
    )
    assert cfg.block_m in (1, 2, 4), "thin GEMV BLOCK_M must be 1, 2, or 4"
    assert cfg.block_n1 in (1, 2, 4, 8), (
        "W1 rows-per-program must be 1, 2, 4, or 8"
    )
    assert cfg.block_n2 in (1, 2, 4, 8), (
        "W2 rows-per-program must be 1, 2, 4, or 8"
    )
    block_k2 = cfg.effective_block_k2()
    num_warps2 = cfg.effective_num_warps2()
    assert cfg.block_k in (
        GROUP_SIZE,
        2 * GROUP_SIZE,
        4 * GROUP_SIZE,
        8 * GROUP_SIZE,
    ), (
        "W1 BLOCK_K must contain 1, 2, 4, or 8 group-128 units"
    )
    assert block_k2 in (
        GROUP_SIZE,
        2 * GROUP_SIZE,
        4 * GROUP_SIZE,
        8 * GROUP_SIZE,
    ), (
        "W2 BLOCK_K must contain 1, 2, 4, or 8 group-128 units"
    )
    assert k % cfg.block_k == 0 and i % block_k2 == 0, (
        "W1/W2 reductions must be divisible by their BLOCK_K"
    )
    assert i % cfg.block_n1 == 0 and k % cfg.block_n2 == 0, (
        "output dimensions must be divisible by rows-per-program"
    )
    assert cfg.num_warps in (1, 2, 4), (
        "W1 streaming program uses one, two, or four wave32 workers"
    )
    assert num_warps2 in (1, 2, 4), (
        "W2 streaming program uses one, two, or four wave32 workers"
    )
    assert cfg.num_stages in (1, 2), "compile-time guard caps stages at 2"
    assert (w1_zero_point is None) == (w2_zero_point is None), (
        "both projections must use the same symmetric/asymmetric mode"
    )
    has_zp = w1_zero_point is not None
    _check_quant_tensors(w1_packed, w1_scale, w1_zero_point, e, 2 * i, k, "w1")
    _check_quant_tensors(w2_packed, w2_scale, w2_zero_point, e, k, i, "w2")

    hidden_states = hidden_states.contiguous()
    w1_packed = w1_packed.contiguous()
    w2_packed = w2_packed.contiguous()
    w1_scale = w1_scale.contiguous()
    w2_scale = w2_scale.contiguous()
    routing_weights = topk_weights.to(torch.float32).contiguous().reshape(-1)
    if has_zp:
        w1_zero_point = w1_zero_point.contiguous()
        w2_zero_point = w2_zero_point.contiguous()
    else:
        # Dead pointers after HAS_ZP constexpr specialization.
        w1_zero_point = w1_packed
        w2_zero_point = w2_packed

    if out_dtype is None:
        out_dtype = hidden_states.dtype
    if out is None:
        out = torch.empty((m, k), device=hidden_states.device, dtype=out_dtype)

    sorted_slots, expert_ids, num_valid = moe_align_block_size(
        topk_ids, cfg.block_m, e
    )
    num_blocks = expert_ids.numel()
    if num_blocks == 0:
        out.zero_()
        return out
    n_tokens_post = torch.tensor(
        [num_blocks * cfg.block_m],
        dtype=torch.int32,
        device=hidden_states.device,
    )
    intermediate = torch.empty(
        (m * topk, i), device=hidden_states.device, dtype=torch.bfloat16
    )
    if out.dtype == torch.float32:
        out_acc = out
        out_acc.zero_()
    else:
        out_acc = torch.zeros(
            (m, k), device=hidden_states.device, dtype=torch.float32
        )

    grid1 = (num_blocks, triton.cdiv(i, cfg.block_n1))
    _fused_w1_silu_int4_gemv_kernel[grid1](
        hidden_states,
        w1_packed,
        w1_scale,
        w1_zero_point,
        routing_weights,
        sorted_slots,
        expert_ids,
        n_tokens_post,
        intermediate,
        num_valid,
        TOPK=topk,
        I=i,
        K=k,
        APPLY_ROUTER_WEIGHT_ON_INPUT=apply_router_weight_on_input,
        HAS_ZP=has_zp,
        GROUP_SIZE=GROUP_SIZE,
        PACK_FACTOR=PACK_FACTOR,
        INT4_OFFSET=INT4_OFFSET,
        BLOCK_M=cfg.block_m,
        ROWS_PER_PROGRAM=cfg.block_n1,
        BLOCK_K=cfg.block_k,
        PIPELINE_STAGES=cfg.num_stages,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )

    grid2 = (num_blocks, triton.cdiv(k, cfg.block_n2))
    _fused_w2_reduce_int4_gemv_kernel[grid2](
        intermediate,
        w2_packed,
        w2_scale,
        w2_zero_point,
        routing_weights,
        sorted_slots,
        expert_ids,
        n_tokens_post,
        out_acc,
        num_valid,
        out_acc.stride(0),
        out_acc.stride(1),
        TOPK=topk,
        I=i,
        K=k,
        APPLY_ROUTER_WEIGHT_ON_INPUT=apply_router_weight_on_input,
        HAS_ZP=has_zp,
        GROUP_SIZE=GROUP_SIZE,
        PACK_FACTOR=PACK_FACTOR,
        INT4_OFFSET=INT4_OFFSET,
        BLOCK_M=cfg.block_m,
        ROWS_PER_PROGRAM=cfg.block_n2,
        BLOCK_K=block_k2,
        PIPELINE_STAGES=cfg.num_stages,
        num_warps=num_warps2,
        num_stages=cfg.num_stages,
    )
    if out_acc is not out:
        out.copy_(out_acc)
    return out


# --------------------------------------------------------------------------- #
# Exact compressed-tensors packing, quantization, and torch reference.
# These functions intentionally match strix-int4-grouped-moe.py.
# --------------------------------------------------------------------------- #
def pack_int4(values: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 values along the last dim exactly as compressed-tensors."""
    if values.dtype != torch.int8:
        raise TypeError("pack_int4 expects torch.int8")
    logical_k = values.shape[-1]
    pad = (-logical_k) % PACK_FACTOR
    if pad:
        values = torch.nn.functional.pad(values, (0, pad), value=-INT4_OFFSET)
    unsigned = (values.to(torch.int32) + INT4_OFFSET).reshape(
        *values.shape[:-1], -1, PACK_FACTOR
    )
    shifts = torch.arange(
        PACK_FACTOR, dtype=torch.int32, device=values.device
    ) * 4
    return (unsigned << shifts).sum(dim=-1, dtype=torch.int32).contiguous()


def unpack_int4(packed: torch.Tensor, logical_k: int) -> torch.Tensor:
    """Inverse of :func:`pack_int4`, returning signed values in INT8."""
    if packed.dtype != torch.int32:
        raise TypeError("unpack_int4 expects torch.int32")
    shifts = torch.arange(
        PACK_FACTOR, dtype=torch.int32, device=packed.device
    ) * 4
    values = ((packed.unsqueeze(-1) >> shifts) & 0xF).reshape(
        *packed.shape[:-1], -1
    )
    return (values[..., :logical_k] - INT4_OFFSET).to(torch.int8)


def pack_zero_points(zero_points: torch.Tensor) -> torch.Tensor:
    """Pack ``[E, N, G]`` zero-points across N like compressed-tensors."""
    return pack_int4(zero_points.movedim(1, -1)).movedim(-1, 1).contiguous()


def unpack_zero_points(packed: torch.Tensor, logical_n: int) -> torch.Tensor:
    """Unpack compressed-tensors zero-points to ``[E, N, G]``."""
    return unpack_int4(packed.movedim(1, -1), logical_n).movedim(-1, 1)


def quantize_int4_groupwise(weight, *, scale_dtype, symmetric):
    """Reference group-128 quantizer yielding packed weights/scales/zero-points."""
    if weight.shape[-1] % GROUP_SIZE:
        raise ValueError("reduction dimension must be divisible by 128")
    grouped = weight.to(torch.float32).unflatten(
        -1, (weight.shape[-1] // GROUP_SIZE, GROUP_SIZE)
    )
    min_val = grouped.amin(dim=-1)
    max_val = grouped.amax(dim=-1)
    min_val = torch.minimum(min_val, torch.zeros_like(min_val))
    max_val = torch.maximum(max_val, torch.zeros_like(max_val))

    if symmetric:
        scale_fp = torch.maximum(min_val.abs(), max_val.abs()) / 7.5
        zero_point = None
    else:
        scale_fp = (max_val - min_val) / 15.0
        scale_fp = scale_fp.clamp_min(torch.finfo(torch.float32).eps)
        zero_point = torch.round(-8.0 - min_val / scale_fp).clamp(-8, 7)
        zero_point = zero_point.to(torch.int8)

    scale = scale_fp.clamp_min(torch.finfo(torch.float32).eps).to(scale_dtype)
    normalized = grouped / scale.to(torch.float32).unsqueeze(-1)
    if zero_point is not None:
        normalized = normalized + zero_point.to(torch.float32).unsqueeze(-1)
    quant = torch.round(normalized).clamp(-8, 7).to(torch.int8).flatten(-2)
    packed = pack_int4(quant)
    packed_zp = None if zero_point is None else pack_zero_points(zero_point)
    return packed, scale.contiguous(), packed_zp


def dequantize_int4_groupwise(
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor | None,
    logical_k: int,
    *,
    dtype,
) -> torch.Tensor:
    """Torch dequantizer for the exact layout consumed by the kernels."""
    q = unpack_int4(packed, logical_k).to(torch.float32)
    scale_full = scale.to(torch.float32).repeat_interleave(GROUP_SIZE, dim=-1)
    if zero_point is not None:
        zp = unpack_zero_points(zero_point, packed.shape[1]).to(torch.float32)
        zp = zp.repeat_interleave(GROUP_SIZE, dim=-1)
        q = q - zp
    return (q * scale_full[..., :logical_k]).to(dtype)


def make_reference_moe(e, i, k, m, topk, device, dtype, *, symmetric, seed=0):
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(
        m, k, device=device, dtype=dtype, generator=generator
    ) * 0.1
    w1_bf = torch.randn(
        e, 2 * i, k, device=device, dtype=dtype, generator=generator
    ) * 0.05
    w2_bf = torch.randn(
        e, k, i, device=device, dtype=dtype, generator=generator
    ) * 0.05
    w1, s1, z1 = quantize_int4_groupwise(
        w1_bf, scale_dtype=dtype, symmetric=symmetric
    )
    w2, s2, z2 = quantize_int4_groupwise(
        w2_bf, scale_dtype=dtype, symmetric=symmetric
    )
    del w1_bf, w2_bf

    logits = torch.randn(
        m, e, device=device, dtype=torch.float32, generator=generator
    )
    tw, tid = torch.topk(torch.softmax(logits, dim=-1), topk, dim=-1)
    tw = (tw / tw.sum(-1, keepdim=True)).to(torch.float32)
    return x, w1, w2, s1, s2, z1, z2, tw, tid.to(torch.int32)


def reference_moe(
    x,
    w1,
    w2,
    s1,
    s2,
    z1,
    z2,
    tw,
    tid,
    *,
    apply_router_weight_on_input=False,
):
    """Dequant-to-BF16 grouped FFN reference with FP32 route reduction."""
    e, two_i, packed_k = w1.shape
    k = packed_k * PACK_FACTOR
    i = w2.shape[-1] * PACK_FACTOR
    assert two_i == 2 * i
    w1d = dequantize_int4_groupwise(w1, s1, z1, k, dtype=torch.bfloat16)
    w2d = dequantize_int4_groupwise(w2, s2, z2, i, dtype=torch.bfloat16)
    x_float = x.to(torch.bfloat16).to(torch.float32)
    out = torch.zeros(x.shape[0], k, device=x.device, dtype=torch.float32)
    for token in range(x.shape[0]):
        for route in range(tid.shape[1]):
            expert = int(tid[token, route])
            router_weight = tw[token, route].to(torch.float32)
            expert_x = x_float[token]
            if apply_router_weight_on_input:
                expert_x = (expert_x * router_weight).to(torch.bfloat16).float()
            gate = expert_x @ w1d[expert, :i].to(torch.float32).T
            up = expert_x @ w1d[expert, i:].to(torch.float32).T
            act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
            proj = act.to(torch.float32) @ w2d[expert].to(torch.float32).T
            if not apply_router_weight_on_input:
                proj = proj * router_weight
            out[token] += proj
    return out


def reference_moe_streaming_active_experts(
    x,
    w1,
    w2,
    s1,
    s2,
    z1,
    z2,
    tw,
    tid,
):
    """GLM-sized BF16 reference without dequantizing all 64 experts at once."""
    _, two_i, packed_k = w1.shape
    k = packed_k * PACK_FACTOR
    i = w2.shape[-1] * PACK_FACTOR
    assert two_i == 2 * i
    x_float = x.to(torch.bfloat16).to(torch.float32)
    out = torch.zeros(x.shape[0], k, device=x.device, dtype=torch.float32)
    for token in range(x.shape[0]):
        for route in range(tid.shape[1]):
            expert = int(tid[token, route])
            expert_slice = slice(expert, expert + 1)
            z1_expert = None if z1 is None else z1[expert_slice]
            w1d = dequantize_int4_groupwise(
                w1[expert_slice],
                s1[expert_slice],
                z1_expert,
                k,
                dtype=torch.bfloat16,
            )[0]
            gate = x_float[token] @ w1d[:i].to(torch.float32).T
            up = x_float[token] @ w1d[i:].to(torch.float32).T
            act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
            del w1d, gate, up

            z2_expert = None if z2 is None else z2[expert_slice]
            w2d = dequantize_int4_groupwise(
                w2[expert_slice],
                s2[expert_slice],
                z2_expert,
                i,
                dtype=torch.bfloat16,
            )[0]
            proj = act.to(torch.float32) @ w2d.to(torch.float32).T
            out[token] += proj * tw[token, route].to(torch.float32)
            del w2d, act, proj
    return out


def verify(device, dtype):
    print(
        f"== fused GEMV correctness (mean_rel_err < {VERIFY_TOL:.1e}) ==",
        flush=True,
    )
    cases = [
        # Both compressed-tensors modes and non-multiple thin blocks.
        (8, 128, 256, 3, 2, True),
        (8, 256, 384, 5, 2, False),
        (16, 384, 512, 7, 4, False),
    ]
    for e, i, k, m, topk, symmetric in cases:
        data = make_reference_moe(
            e, i, k, m, topk, device, dtype, symmetric=symmetric
        )
        x, w1, w2, s1, s2, z1, z2, tw, tid = data
        ref = reference_moe(x, w1, w2, s1, s2, z1, z2, tw, tid)
        cfg = Config(
            block_m=2,
            block_n1=1,
            block_n2=2,
            block_k=GROUP_SIZE,
            block_k2=GROUP_SIZE,
            num_warps=1,
            num_warps2=1,
            num_stages=2,
        )
        got = strix_int4_moe_fused_gemv(
            x,
            w1,
            w2,
            s1,
            s2,
            tw,
            tid,
            cfg=cfg,
            w1_zero_point=z1,
            w2_zero_point=z2,
            out_dtype=torch.float32,
        )
        denom = ref.abs().mean().clamp_min(1.0e-6)
        rel = float(((got - ref).abs().mean() / denom).item())
        mode = "sym" if symmetric else "asym"
        tag = "OK " if rel < VERIFY_TOL else "BAD"
        print(
            f"  [{tag}] {mode:4s} E={e:3d} I={i:4d} K={k:4d} "
            f"M={m:2d} topk={topk} mean_rel_err={rel:.2e}",
            flush=True,
        )
        assert rel < VERIFY_TOL, (
            f"{mode} W4A16 mean_rel_err {rel:.3e} exceeds {VERIFY_TOL:.3e}"
        )
        del data, x, w1, w2, s1, s2, z1, z2, tw, tid, ref, got

    # Compile and validate the actual GLM-5.2 geometry.  Packed weights for all
    # 64 experts are realistic, while the reference dequantizes just the eight
    # routed experts one at a time to bound temporary BF16/FP32 memory.
    e, i, k, m, topk = 64, 2048, 6144, 1, 8
    print(
        "  building real GLM-5.2 verify case "
        "E=64 I=2048 K=6144 M=1 topk=8 asym ...",
        flush=True,
    )
    w1, w2, s1, s2, z1, z2 = make_packed_benchmark_weights(
        e, i, k, device, dtype, symmetric=False
    )
    x, tw, tid = make_inputs(e, k, m, topk, device, dtype, seed=2026)
    ref = reference_moe_streaming_active_experts(
        x, w1, w2, s1, s2, z1, z2, tw, tid
    )
    # Exercise the 512-byte row stream, four-way ILP, packed-zp broadcast, and
    # explicit two-stage pipeline on the exact GLM-5.2 geometry.
    cfg = Config(
        block_m=1,
        block_n1=1,
        block_n2=2,
        block_k=8 * GROUP_SIZE,
        block_k2=8 * GROUP_SIZE,
        num_warps=1,
        num_warps2=1,
        num_stages=2,
    )
    got = strix_int4_moe_fused_gemv(
        x,
        w1,
        w2,
        s1,
        s2,
        tw,
        tid,
        cfg=cfg,
        w1_zero_point=z1,
        w2_zero_point=z2,
        out_dtype=torch.float32,
    )
    denom = ref.abs().mean().clamp_min(1.0e-6)
    rel = float(((got - ref).abs().mean() / denom).item())
    tag = "OK " if rel < VERIFY_TOL else "BAD"
    print(
        f"  [{tag}] asym E={e:3d} I={i:4d} K={k:4d} "
        f"M={m:2d} topk={topk} mean_rel_err={rel:.2e}",
        flush=True,
    )
    assert rel < VERIFY_TOL, (
        f"GLM-5.2 W4A16 mean_rel_err {rel:.3e} exceeds {VERIFY_TOL:.3e}"
    )
    print(
        "  -> PASS (including real GLM-5.2 E=64 K=6144 I=2048 geometry)",
        flush=True,
    )
    return True


# --------------------------------------------------------------------------- #
# Matched fused INT4 / grouped FP8 / naive INT4 sweep.
# --------------------------------------------------------------------------- #
def make_inputs(e, k, m, topk, device, dtype, seed=1000):
    generator = torch.Generator(device=device).manual_seed(seed + m)
    x = torch.randn(
        m, k, device=device, dtype=dtype, generator=generator
    ) * 0.1
    logits = torch.randn(
        m, e, device=device, dtype=torch.float32, generator=generator
    )
    tw, tid = torch.topk(torch.softmax(logits, dim=-1), topk, dim=-1)
    tw = (tw / tw.sum(-1, keepdim=True)).to(torch.float32)
    return x, tw, tid.to(torch.int32)


def make_packed_benchmark_weights(e, i, k, device, scale_dtype, *, symmetric):
    """Allocate packed weights directly so setup never needs full BF16 weights."""
    generator = torch.Generator(device=device).manual_seed(1234)
    low, high = -(2**31), 2**31 - 1
    w1 = torch.randint(
        low,
        high,
        (e, 2 * i, k // PACK_FACTOR),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    w2 = torch.randint(
        low,
        high,
        (e, k, i // PACK_FACTOR),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )
    s1 = torch.full(
        (e, 2 * i, k // GROUP_SIZE),
        0.01,
        device=device,
        dtype=scale_dtype,
    )
    s2 = torch.full(
        (e, k, i // GROUP_SIZE),
        0.01,
        device=device,
        dtype=scale_dtype,
    )
    if symmetric:
        return w1, w2, s1, s2, None, None
    zp1 = torch.randint(
        -2,
        3,
        (e, 2 * i, k // GROUP_SIZE),
        device=device,
        dtype=torch.int8,
        generator=generator,
    )
    zp2 = torch.randint(
        -2,
        3,
        (e, k, i // GROUP_SIZE),
        device=device,
        dtype=torch.int8,
        generator=generator,
    )
    return w1, w2, s1, s2, pack_zero_points(zp1), pack_zero_points(zp2)


def make_fp8_benchmark_weights(e, i, k, device, dtype):
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is None:
        raise RuntimeError("this torch build has no float8_e4m3fn dtype")
    generator = torch.Generator(device=device).manual_seed(5678)
    w1 = torch.empty((e, 2 * i, k), device=device, dtype=fp8_dtype)
    w2 = torch.empty((e, k, i), device=device, dtype=fp8_dtype)
    # Bound peak setup memory by quantizing one expert at a time.
    for expert in range(e):
        src1 = torch.randn(
            (2 * i, k), device=device, dtype=dtype, generator=generator
        ) * 0.05
        w1[expert].copy_(src1.to(fp8_dtype))
        del src1
        src2 = torch.randn(
            (k, i), device=device, dtype=dtype, generator=generator
        ) * 0.05
        w2[expert].copy_(src2.to(fp8_dtype))
        del src2
    s1 = torch.ones(e, device=device, dtype=torch.float32)
    s2 = torch.ones(e, device=device, dtype=torch.float32)
    return w1, w2, s1, s2


def bench(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / iters


def _largest_stream_block(reduction):
    """Choose the widest power-of-two group stream supported by a reduction."""
    for groups in (8, 4, 2, 1):
        block_k = groups * GROUP_SIZE
        if reduction % block_k == 0:
            return block_k
    raise ValueError(f"reduction={reduction} is not group-128 aligned")


def _stream_tuning_configs(i, k, prefix):
    """Small access-structure search: row streams, ILP streams, and pipelining."""
    wide_k1 = _largest_stream_block(k)
    wide_k2 = _largest_stream_block(i)
    lean_k1 = min(wide_k1, 4 * GROUP_SIZE)
    lean_k2 = min(wide_k2, 4 * GROUP_SIZE)
    # family, BLOCK_M, W1 rows, W2 rows, K1, K2, W1 waves, W2 waves.
    # The headline path is one wave per row with a 1024-value / 512-byte packed
    # span: four adjacent INT32 words per lane on wave32, suitable for dwordx4
    # lowering.  W1 already has gate/up ILP; W2's two-row cases add a second
    # independent packed stream while reusing its activation tile.
    templates = (
        ("stream_dwordx4", 1, 1, 1, wide_k1, wide_k2, 1, 1),
        ("stream_dwordx4_ilp2", 1, 1, 2, wide_k1, wide_k2, 1, 1),
        ("stream_lean_prefetch", 1, 1, 2, lean_k1, lean_k2, 1, 1),
        ("stream_lean_prefetch", 2, 1, 2, lean_k1, lean_k2, 1, 1),
        (
            "stream_split_projection",
            1,
            1,
            2,
            lean_k1,
            wide_k2,
            1,
            1,
        ),
        ("stream_wave2", 1, 1, 2, wide_k1, wide_k2, 2, 2),
    )
    seen = set()
    for (
        family,
        block_m,
        n1,
        n2,
        block_k1,
        block_k2,
        num_warps1,
        num_warps2,
    ) in templates:
        if (
            n1 > i
            or n2 > k
            or i % n1
            or k % n2
            or k % block_k1
            or i % block_k2
        ):
            continue
        # Stage 2 is now an explicit tl.range software pipeline on the packed
        # VMEM loop; stage 1 remains the direct A/B measurement.
        for stages in (1, 2):
            cfg = Config(
                block_m=block_m,
                block_n1=n1,
                block_n2=n2,
                block_k=block_k1,
                num_warps=num_warps1,
                num_stages=stages,
                block_k2=block_k2,
                num_warps2=num_warps2,
                tuning_family=f"{prefix}_{family}",
            )
            if cfg.key() in seen:
                continue
            seen.add(cfg.key())
            yield cfg


def _gfx1151_tuning_configs(i, k):
    """Wave32 streaming configurations for the Strix Halo iGPU."""
    yield from _stream_tuning_configs(i, k, "gfx1151")


def _gfx1030_tuning_configs(i, k):
    """Wave32 row-stream configurations mirroring llama.cpp MMVQ on RDNA2."""
    yield from _stream_tuning_configs(i, k, "rdna2")


def tuning_configs(i, k, config_set="gfx1151"):
    """Select one target's curated search; kernel specializations are cached."""
    if config_set == "gfx1030":
        yield from _gfx1030_tuning_configs(i, k)
        return
    if config_set == "gfx1151":
        yield from _gfx1151_tuning_configs(i, k)
        return
    raise ValueError(f"unknown tuning config set: {config_set}")


def _load_reference(filename, module_name):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load reference module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def per_expert_bytes(i, k, *, asymmetric):
    logical_values = 3 * i * k
    int4_weight = logical_values // 2
    scale = (2 * i * (k // GROUP_SIZE) + k * (i // GROUP_SIZE)) * 2
    zero_point = 0
    if asymmetric:
        zero_point = (
            2 * i * (k // GROUP_SIZE) + k * (i // GROUP_SIZE)
        ) // 2
    return {
        "int4_weight": int4_weight,
        "int4_stream": int4_weight + scale + zero_point,
        "fp8_weight": logical_values,
    }


def _expert_stats(tid, e, block_m):
    counts = torch.bincount(tid.reshape(-1).to(torch.int64), minlength=e)[:e]
    active = int((counts > 0).sum().item())
    blocks = int(((counts + block_m - 1) // block_m).sum().item())
    return active, blocks


def _time_or_none(label, fn, iters, warmup):
    try:
        return bench(fn, iters, warmup)
    except Exception as exc:
        print(f"    skip {label}: {type(exc).__name__}: {exc}", flush=True)
        torch.cuda.empty_cache()
        return None


def _metric(seconds, weight_bytes, m, peak_gbps):
    if seconds is None:
        return None
    gbps = weight_bytes / seconds / 1e9
    return {
        "us": seconds * 1e6,
        "weight_GBps": gbps,
        "peak_percent": gbps / peak_gbps * 100.0,
        "tok_per_s": m / seconds,
    }


def _fmt(metric):
    if metric is None:
        return "     n/a       n/a     n/a        n/a"
    return (
        f"{metric['us']:8.1f} {metric['weight_GBps']:9.1f} "
        f"{metric['peak_percent']:6.1f}% {metric['tok_per_s']:10.1f}"
    )


def _ratio(numerator_time, denominator_time):
    if numerator_time is None or denominator_time is None:
        return None
    return numerator_time / denominator_time


def sweep(
    device,
    dtype,
    e,
    i,
    k,
    topk,
    m_list,
    out_path,
    iters,
    warmup,
    *,
    symmetric,
    target,
):
    mode = "symmetric" if symmetric else "asymmetric"
    print(
        f"== decode sweep E={e} I={i} K={k} topk={topk} {mode} "
        f"arch={target.gcn_arch} configs={target.config_set} "
        f"peak={target.peak_gbps:.0f} GB/s ==",
        flush=True,
    )
    selected_configs = tuple(tuning_configs(i, k, target.config_set))
    if not selected_configs:
        raise RuntimeError(
            f"no {target.config_set} tuning configs support I={i}, K={k}"
        )
    family_counts = {}
    for cfg in selected_configs:
        family_counts[cfg.tuning_family] = (
            family_counts.get(cfg.tuning_family, 0) + 1
        )
    family_summary = ", ".join(
        f"{family}={count}" for family, count in family_counts.items()
    )
    print(
        f"  tuning {len(selected_configs)} configs ({family_summary})",
        flush=True,
    )
    print("  building packed INT4 weights once for fused + naive ...", flush=True)
    w1, w2, s1, s2, z1, z2 = make_packed_benchmark_weights(
        e, i, k, device, dtype, symmetric=symmetric
    )
    cases = {}
    fused_results = {}

    for m in m_list:
        x, tw, tid = make_inputs(e, k, m, topk, device, dtype)
        best_time = None
        best_cfg = None
        tried = 0
        for cfg in selected_configs:
            out = torch.empty((m, k), device=device, dtype=dtype)
            fn = partial(
                strix_int4_moe_fused_gemv,
                x,
                w1,
                w2,
                s1,
                s2,
                tw,
                tid,
                cfg=cfg,
                w1_zero_point=z1,
                w2_zero_point=z2,
                out=out,
            )
            elapsed = _time_or_none(cfg.key(), fn, iters, warmup)
            if elapsed is None:
                continue
            tried += 1
            if best_time is None or elapsed < best_time:
                best_time, best_cfg = elapsed, cfg
        if best_cfg is None:
            raise RuntimeError(f"no fused GEMV config compiled and ran for M={m}")
        active, blocks = _expert_stats(tid, e, best_cfg.block_m)
        cases[m] = (x, tw, tid, active)
        fused_results[m] = {
            "seconds": best_time,
            "config": best_cfg,
            "expert_blocks": blocks,
            "tried": tried,
        }
        print(
            f"  FUSED M={m:2d} active_E={active:2d} blocks={blocks:3d} "
            f"family={best_cfg.tuning_family} best={best_cfg.key()} "
            f"{best_time * 1e6:8.1f} us "
            f"explicit-LDS=0 KiB "
            f"source-tile={best_cfg.logical_source_tile_bytes() / 1024:.2f} "
            f"KiB logical-live={best_cfg.logical_working_set_bytes() / 1024:.2f} "
            "KiB",
            flush=True,
        )

    # Same packed tensors and routes, known-surviving tile from the measured
    # naive failure.  This is a live baseline, not a hard-coded 10 GB/s claim.
    naive = _load_reference("strix-int4-grouped-moe.py", "strix_int4_naive")
    naive_cfg = naive.Config(
        block_m=16,
        block_n1=64,
        block_k1=GROUP_SIZE,
        block_n2=64,
        block_k2=GROUP_SIZE,
        num_warps=4,
        num_stages=2,
    )
    naive_times = {}
    print(f"  timing naive INT4 baseline {naive_cfg.key()} ...", flush=True)
    for m in m_list:
        x, tw, tid, _ = cases[m]
        out = torch.empty((m, k), device=device, dtype=dtype)
        fn = partial(
            naive.strix_int4_moe_grouped,
            x,
            w1,
            w2,
            s1,
            s2,
            tw,
            tid,
            cfg=naive_cfg,
            w1_zero_point=z1,
            w2_zero_point=z2,
            out=out,
        )
        naive_times[m] = _time_or_none(
            f"naive M={m}", fn, iters, warmup
        )

    del w1, w2, s1, s2, z1, z2
    torch.cuda.empty_cache()

    fp8_results = {
        m: {"seconds": None, "config": None} for m in m_list
    }
    if target.native_fp8:
        try:
            fp8 = _load_reference(
                "strix-fp8-grouped-moe.py", "strix_fp8_grouped"
            )
            print(
                "  building matched FP8 weights after releasing INT4 weights ...",
                flush=True,
            )
            fw1, fw2, fs1, fs2 = make_fp8_benchmark_weights(
                e, i, k, device, dtype
            )
        except Exception as exc:
            print(
                f"  skip grouped FP8 setup: {type(exc).__name__}: {exc}",
                flush=True,
            )
            torch.cuda.empty_cache()
        else:
            fp8_configs = [
                fp8.Config(16, 64, 128, 256, 128, 4, 2),
                fp8.Config(16, 128, 128, 256, 128, 4, 2),
                fp8.Config(16, 128, 128, 128, 128, 4, 2),
            ]
            for m in m_list:
                x, tw, tid, _ = cases[m]
                best_time = None
                best_cfg = None
                for cfg in fp8_configs:
                    out = torch.empty((m, k), device=device, dtype=dtype)
                    fn = partial(
                        fp8.strix_fp8_moe_grouped,
                        x,
                        fw1,
                        fw2,
                        fs1,
                        fs2,
                        tw,
                        tid,
                        cfg=cfg,
                        out=out,
                    )
                    elapsed = _time_or_none(
                        f"FP8 {cfg.key()} M={m}", fn, iters, warmup
                    )
                    if elapsed is not None and (
                        best_time is None or elapsed < best_time
                    ):
                        best_time, best_cfg = elapsed, cfg
                fp8_results[m] = {
                    "seconds": best_time,
                    "config": best_cfg,
                }
            del fw1, fw2, fs1, fs2
            torch.cuda.empty_cache()
    else:
        print(
            f"  grouped FP8: n/a ({target.gcn_arch} has no native fp8); "
            "keeping the three-way output column",
            flush=True,
        )

    byte_counts = per_expert_bytes(i, k, asymmetric=not symmetric)
    results = {}
    print(
        "\n  GB/s is effective unique-expert stored-weight traffic; metadata is "
        "excluded for direct FP8 comparison.",
        flush=True,
    )
    print(
        "  M actE | FUSED INT4:       us      GB/s  %peak      tok/s | "
        "GROUPED FP8:       us      GB/s  %peak      tok/s | "
        "NAIVE INT4:       us      GB/s  %peak      tok/s | vsFP8 vsNaive",
        flush=True,
    )
    print("  " + "-" * 174, flush=True)
    for m in m_list:
        _, _, _, active = cases[m]
        fused_time = fused_results[m]["seconds"]
        fp8_time = fp8_results[m]["seconds"]
        naive_time = naive_times[m]
        fused_metric = _metric(
            fused_time,
            active * byte_counts["int4_weight"],
            m,
            target.peak_gbps,
        )
        fp8_metric = _metric(
            fp8_time,
            active * byte_counts["fp8_weight"],
            m,
            target.peak_gbps,
        )
        naive_metric = _metric(
            naive_time,
            active * byte_counts["int4_weight"],
            m,
            target.peak_gbps,
        )
        versus_fp8 = _ratio(fp8_time, fused_time)
        versus_naive = _ratio(naive_time, fused_time)
        versus_fp8_text = "  n/a" if versus_fp8 is None else f"{versus_fp8:5.2f}x"
        versus_naive_text = (
            "    n/a" if versus_naive is None else f"{versus_naive:7.2f}x"
        )
        print(
            f"{m:3d} {active:4d} | {_fmt(fused_metric)} | "
            f"{_fmt(fp8_metric)} | {_fmt(naive_metric)} | "
            f"{versus_fp8_text} {versus_naive_text}",
            flush=True,
        )

        cfg = fused_results[m]["config"]
        scheduled_weight_gbps = (
            fused_results[m]["expert_blocks"]
            * byte_counts["int4_weight"]
            / fused_time
            / 1e9
        )
        stream_gbps = (
            active * byte_counts["int4_stream"] / fused_time / 1e9
        )
        results[str(m)] = {
            "active_experts": active,
            "fused": {
                **fused_metric,
                "config": cfg.result_dict(),
                "expert_blocks": fused_results[m]["expert_blocks"],
                "traffic_amplification": (
                    fused_results[m]["expert_blocks"] / active
                ),
                "scheduled_weight_GBps": scheduled_weight_gbps,
                "metadata_inclusive_effective_GBps": stream_gbps,
                "explicit_LDS_bytes": 0,
                "logical_source_tile_bytes": cfg.logical_source_tile_bytes(),
                "logical_working_set_bytes": (
                    cfg.logical_working_set_bytes()
                ),
                "compiler_shared_bytes": None,
                "compiler_shared_bytes_note": (
                    f"inspect compiled metadata.shared on {target.gcn_arch}"
                ),
                "configs_tried": fused_results[m]["tried"],
            },
            "fp8": None
            if fp8_metric is None
            else {
                **fp8_metric,
                "config": fp8_results[m]["config"].__dict__,
            },
            "naive_int4": None
            if naive_metric is None
            else {
                **naive_metric,
                "config": naive_cfg.__dict__,
            },
            "fused_speedup_vs_fp8": versus_fp8,
            "fused_speedup_vs_naive": versus_naive,
        }

    if target.native_fp8:
        print(
            "\n  Read the low-M headline left-to-right: FUSED INT4 should "
            "approach the FP8 path's physical GB/s while moving half the "
            "stored bytes,",
            flush=True,
        )
        print(
            "  which appears as roughly 2x FP8 tok/s; it should also rise far "
            "above the measured naive ~10 GB/s / 3-4% peak.",
            flush=True,
        )
    else:
        print(
            "\n  V620 headline: FUSED INT4 GB/s toward the proven llama.cpp "
            "Q4_K result of 334 GB/s (65% of 512); GROUPED FP8 is n/a.",
            flush=True,
        )
    if out_path:
        payload = {
            "shape": {"E": e, "I": i, "K": k, "topk": topk},
            "dtype": str(dtype),
            "gcn_arch": target.gcn_arch,
            "tuning_config_set": target.config_set,
            "group_size": GROUP_SIZE,
            "quantization": mode,
            "peak_GBps": target.peak_gbps,
            "weight_GBps_definition": (
                "active unique experts * stored weight bytes / elapsed time"
            ),
            "results": results,
        }
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"  wrote {out_path}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument(
        "--tune-only",
        action="store_true",
        help="skip verification and run the three-way low-M sweep",
    )
    parser.add_argument("--shape", choices=sorted(SHAPES), default="glm52")
    parser.add_argument("--e", type=int, default=None)
    parser.add_argument("--i", type=int, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--m", default="1,4,8,16,32")
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--symmetric",
        action="store_true",
        help="use the no-zero-point path (Canada GLM-5.2 is asymmetric)",
    )
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument(
        "--out", default="strix_int4_fused_gemv_moe_results.json"
    )
    args = parser.parse_args()

    try:
        _require_runtime()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("ERROR: no ROCm/CUDA device visible to torch", file=sys.stderr)
        return 2

    target = detect_target_profile(0)
    if target.gcn_arch not in ("gfx1030", "gfx1151"):
        print(
            f"WARNING: unrecognized gcnArchName={target.gcn_arch!r}; "
            "falling back to the preserved gfx1151 config set and 256 GB/s "
            "reporting denominator",
            file=sys.stderr,
            flush=True,
        )

    profile = SHAPES[args.shape]
    e = profile["e"] if args.e is None else args.e
    i = profile["i"] if args.i is None else args.i
    k = profile["k"] if args.k is None else args.k
    topk = profile["topk"] if args.topk is None else args.topk
    if k % GROUP_SIZE or i % GROUP_SIZE:
        parser.error("I and K must be divisible by group size 128")
    if (2 * i) % PACK_FACTOR or k % PACK_FACTOR:
        parser.error("packed output/reduction dimensions must be divisible by 8")

    m_list = [int(value) for value in args.m.split(",") if value]
    if any(m < 1 or m > 32 for m in m_list):
        parser.error("fused GEMV is intentionally scoped to 1 <= M <= 32")

    device = "cuda"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    print(
        f"device={torch.cuda.get_device_name(0)} torch={torch.__version__} "
        f"triton={triton.__version__} gcn_arch={target.gcn_arch} "
        f"configs={target.config_set} peak={target.peak_gbps:.0f}GB/s "
        f"profile={args.shape} wave32/contiguous-K-row-stream",
        flush=True,
    )

    if not args.tune_only:
        verify(device, dtype)
    if not args.verify_only:
        sweep(
            device,
            dtype,
            e,
            i,
            k,
            topk,
            m_list,
            args.out,
            args.iters,
            args.warmup,
            symmetric=args.symmetric,
            target=target,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
