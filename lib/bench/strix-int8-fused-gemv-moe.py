#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
r"""Clean-access fused W8A16 GEMV MoE diagnostic for gfx1151 and gfx1030.

This is the control experiment for ``strix-int4-fused-gemv-moe.py``.  It keeps
the same low-M decode structure:

* routing slots are sorted by expert and padded to a thin ``BLOCK_M``;
* W1 fuses gate/up GEMV, SiLU, and multiplication;
* reductions use ``tl.sum`` and never ``tl.dot``;
* W2 reduces routes with FP32 atomic adds into the final token output;
* AMD launches use wave32 workers and ``num_stages`` is capped at two.

The variable under test is weight access.  W1 is contiguous
``[E, 2I, K]`` INT8 and W2 is contiguous ``[E, K, I]`` INT8: exactly one byte
per logical weight, with no nibble unpack, no bit shifts or masks, no packed
zero-points, and no metadata load inside the reduction loop.  Quantization is
symmetric per output channel.  Its BF16/FP16 scale layouts are ``[E, 2I]`` and
``[E, K]``; a program loads each output scale once and applies it after the
integer-weight reduction.  This deliberately uses per-channel rather than
group-128 scaling because it is the cleanest possible access diagnostic.

The sweep tunes this kernel and the fused INT4 base on identical MoE shapes,
inputs, routes, timing settings, and architecture ceiling.  The headline GB/s
is effective unique-expert stored-weight traffic:

    active unique experts * bytes per expert / elapsed time

That matches the INT4 benchmark's existing definition.  Metadata is excluded
from the headline but recorded separately.  INT8 has two times INT4's stored
weight bytes, so higher physical GB/s or percent-of-ceiling does not imply
higher decode token throughput.  The primary result is diagnostic:

* a materially higher INT8 percent-of-ceiling supports packed INT4 access,
  unpack, and loop metadata as the dominant limiter;
* INT8 remaining near INT4 at roughly 30--40% points to occupancy/latency or
  another limitation shared by both kernels.

The script prints an explicit thresholded verdict and records the inputs to
that verdict in JSON.  It does not claim measurements made in this CPU-only
sandbox; compile and performance validation must run on the target GPU.

Usage
-----
::

    # gfx1151 / Strix Halo
    HIP_VISIBLE_DEVICES=1 nix run .#therock-python -- \
      lib/bench/strix-int8-fused-gemv-moe.py --verify-only

    HIP_VISIBLE_DEVICES=1 nix run .#therock-python -- \
      lib/bench/strix-int8-fused-gemv-moe.py \
      --tune-only --shape glm52 --m 1,4,8 --iters 30 --warmup 8 \
      --out strix_int8_fused_gemv_moe_results.json

    # gfx1030 / Radeon Pro V620
    nix shell \
      .#legacyPackages.x86_64-linux.gfx1030.therock-python \
      -c env HIP_VISIBLE_DEVICES=0 therock-python \
      lib/bench/strix-int8-fused-gemv-moe.py \
      --tune-only --shape glm52 --m 1,4,8 --iters 30 --warmup 8 \
      --out strix_int8_fused_gemv_moe_gfx1030_results.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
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


VERIFY_TOL = 1.0e-3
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


def _require_runtime() -> None:
    missing = []
    if torch is None:
        missing.append(f"torch ({_TORCH_IMPORT_ERROR})")
    if triton is None:
        missing.append(f"triton ({_TRITON_IMPORT_ERROR})")
    if missing:
        raise RuntimeError("missing GPU benchmark dependencies: " + ", ".join(missing))


def detect_target_profile(device_index: int = 0) -> TargetProfile:
    """Select tuning and the physical-bandwidth denominator from the GPU."""
    properties = torch.cuda.get_device_properties(device_index)
    raw_arch = str(getattr(properties, "gcnArchName", "") or "")
    gcn_arch = raw_arch.lower().split(":", 1)[0]
    if gcn_arch == "gfx1030":
        return TargetProfile(gcn_arch, "gfx1030", GFX1030_PEAK_GBPS)
    if gcn_arch == "gfx1151":
        return TargetProfile(gcn_arch, "gfx1151", GFX1151_PEAK_GBPS)
    return TargetProfile(
        gcn_arch or "unknown",
        "gfx1151",
        GFX1151_PEAK_GBPS,
    )


# --------------------------------------------------------------------------- #
# Sorted-token/grouped-expert dispatch, matching the INT4 base.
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
# Clean INT8 GEMV kernels.
#
# Every weight block pointer has byte-contiguous K/I as its inner dimension.
# There is no unpack helper because there is nothing to unpack.
# --------------------------------------------------------------------------- #
if triton is not None:

    @triton.jit
    def _fused_w1_silu_int8_gemv_kernel(
        X,                      # [M, K] BF16/FP16
        W1,                     # [E, 2I, K] INT8
        W1_SCALE,               # [E, 2I] BF16/FP16, per output channel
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
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        tl.static_assert(K % BLOCK_K == 0)
        tl.static_assert(I % BLOCK_N == 0)

        pid_m = tl.program_id(0)
        if pid_m * BLOCK_M >= tl.load(N_TOKENS_POST):
            return
        pid_n = tl.program_id(1)
        expert = tl.load(EXPERT_IDS + pid_m)

        block_slots = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        slot = tl.load(SORTED_SLOTS + block_slots)
        slot_mask = slot < num_valid
        row = tl.where(slot_mask, slot // TOPK, 0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        router_weight = tl.load(
            TOPK_WEIGHTS + slot, mask=slot_mask, other=0.0
        ).to(tl.float32)
        router_weight_in = tl.where(
            APPLY_ROUTER_WEIGHT_ON_INPUT, router_weight, 1.0
        )

        gate_scale = tl.load(
            W1_SCALE + expert * (2 * I) + offs_n
        ).to(tl.float32)
        up_scale = tl.load(
            W1_SCALE + expert * (2 * I) + I + offs_n
        ).to(tl.float32)
        gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        gate_ptr = tl.make_block_ptr(
            base=W1 + expert * (2 * I * K),
            shape=(2 * I, K),
            strides=(K, 1),
            offsets=(pid_n * BLOCK_N, 0),
            block_shape=(BLOCK_N, BLOCK_K),
            order=(1, 0),
        )
        up_ptr = tl.make_block_ptr(
            base=W1 + expert * (2 * I * K),
            shape=(2 * I, K),
            strides=(K, 1),
            offsets=(I + pid_n * BLOCK_N, 0),
            block_shape=(BLOCK_N, BLOCK_K),
            order=(1, 0),
        )

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            activation = tl.load(
                X + row[:, None] * K + offs_k[None, :],
                mask=slot_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            activation = (
                activation * router_weight_in[:, None]
            ).to(tl.bfloat16).to(tl.float32)

            # One byte per weight, adjacent along the reduction dimension.
            # The int8-to-fp32 conversion is the only weight transformation.
            gate_q = tl.load(gate_ptr).to(tl.float32)
            gate += tl.sum(
                activation[:, None, :] * gate_q[None, :, :],
                axis=2,
            )
            up_q = tl.load(up_ptr).to(tl.float32)
            up += tl.sum(
                activation[:, None, :] * up_q[None, :, :],
                axis=2,
            )

            gate_ptr = tl.advance(gate_ptr, (0, BLOCK_K))
            up_ptr = tl.advance(up_ptr, (0, BLOCK_K))

        gate *= gate_scale[None, :]
        up *= up_scale[None, :]
        act = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)
        tl.store(
            INTERMEDIATE + slot[:, None] * I + offs_n[None, :],
            act,
            mask=slot_mask[:, None],
        )


    @triton.jit
    def _fused_w2_reduce_int8_gemv_kernel(
        INTERMEDIATE,           # [M*topk, I] BF16
        W2,                     # [E, K, I] INT8
        W2_SCALE,               # [E, K] BF16/FP16, per output channel
        TOPK_WEIGHTS,
        SORTED_SLOTS,
        EXPERT_IDS,
        N_TOKENS_POST,
        OUT,                    # [M, K] FP32 atomic-add target
        num_valid,
        stride_om,
        stride_ok,
        TOPK: tl.constexpr,
        I: tl.constexpr,
        K: tl.constexpr,
        APPLY_ROUTER_WEIGHT_ON_INPUT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        tl.static_assert(I % BLOCK_K == 0)
        tl.static_assert(K % BLOCK_N == 0)

        pid_m = tl.program_id(0)
        if pid_m * BLOCK_M >= tl.load(N_TOKENS_POST):
            return
        pid_n = tl.program_id(1)
        expert = tl.load(EXPERT_IDS + pid_m)

        block_slots = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        slot = tl.load(SORTED_SLOTS + block_slots)
        slot_mask = slot < num_valid
        row = tl.where(slot_mask, slot // TOPK, 0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        scale = tl.load(
            W2_SCALE + expert * K + offs_n
        ).to(tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        weight_ptr = tl.make_block_ptr(
            base=W2 + expert * (K * I),
            shape=(K, I),
            strides=(I, 1),
            offsets=(pid_n * BLOCK_N, 0),
            block_shape=(BLOCK_N, BLOCK_K),
            order=(1, 0),
        )

        for i0 in range(0, I, BLOCK_K):
            offs_i = i0 + tl.arange(0, BLOCK_K)
            activation = tl.load(
                INTERMEDIATE + slot[:, None] * I + offs_i[None, :],
                mask=slot_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            q = tl.load(weight_ptr).to(tl.float32)
            acc += tl.sum(
                activation[:, None, :] * q[None, :, :],
                axis=2,
            )
            weight_ptr = tl.advance(weight_ptr, (0, BLOCK_K))

        acc *= scale[None, :]
        router_weight = tl.load(
            TOPK_WEIGHTS + slot, mask=slot_mask, other=0.0
        ).to(tl.float32)
        router_weight_out = tl.where(
            APPLY_ROUTER_WEIGHT_ON_INPUT, 1.0, router_weight
        )
        acc *= router_weight_out[:, None]
        tl.atomic_add(
            OUT + row[:, None] * stride_om + offs_n[None, :] * stride_ok,
            acc,
            mask=slot_mask[:, None],
        )

else:
    _fused_w1_silu_int8_gemv_kernel = None
    _fused_w2_reduce_int8_gemv_kernel = None


# --------------------------------------------------------------------------- #
# Wrapper and architecture-selected wave32 configurations.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    block_m: int = 1
    block_n1: int = 32
    block_n2: int = 32
    block_k1: int = 128
    block_k2: int = 128
    num_warps1: int = 4
    num_warps2: int = 4
    num_stages: int = 1
    tuning_family: str = "manual"

    def key(self) -> str:
        k_tag = (
            f"k{self.block_k1}"
            if self.block_k1 == self.block_k2
            else f"k1{self.block_k1}_k2{self.block_k2}"
        )
        warps_tag = (
            f"w{self.num_warps1}"
            if self.num_warps1 == self.num_warps2
            else f"w1{self.num_warps1}_w2{self.num_warps2}"
        )
        return (
            f"bm{self.block_m}_n1{self.block_n1}_n2{self.block_n2}"
            f"_{k_tag}_{warps_tag}_s{self.num_stages}"
        )

    def result_dict(self) -> dict:
        return {
            "block_m": self.block_m,
            "block_n1": self.block_n1,
            "block_n2": self.block_n2,
            "block_k1": self.block_k1,
            "block_k2": self.block_k2,
            "num_warps1": self.num_warps1,
            "num_warps2": self.num_warps2,
            "num_stages": self.num_stages,
            "tuning_family": self.tuning_family,
        }

    def logical_source_tile_bytes(self) -> int:
        """Logical W1 input bytes; this is not a claim about compiler LDS."""
        weights = 2 * self.block_n1 * self.block_k1
        activation = self.block_m * self.block_k1 * 2
        scales = 2 * self.block_n1 * 2
        return weights + activation + scales

    def logical_working_set_bytes(self) -> int:
        """Pessimistic W1 live values; compiler placement is target-dependent."""
        source = self.logical_source_tile_bytes()
        weight_fp32 = self.block_n1 * self.block_k1 * 4
        activation_fp32 = self.block_m * self.block_k1 * 4
        accumulators = 2 * self.block_m * self.block_n1 * 4
        return source + weight_fp32 + activation_fp32 + accumulators


def _check_quant_tensors(weight, scale, e, n, reduction, name):
    assert weight.dtype == torch.int8, f"{name} must be int8"
    assert weight.shape == (e, n, reduction), (
        f"bad {name} shape {tuple(weight.shape)}"
    )
    assert scale.shape == (e, n), f"bad {name}_scale shape {tuple(scale.shape)}"
    assert scale.dtype in (torch.bfloat16, torch.float16), (
        f"{name}_scale must be bf16/fp16"
    )


def strix_int8_moe_fused_gemv(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    cfg: Config,
    apply_router_weight_on_input: bool = False,
    out: torch.Tensor | None = None,
    out_dtype=None,
) -> torch.Tensor:
    """Run sorted-expert W8A16 MoE with clean contiguous INT8 GEMV loads."""
    _require_runtime()
    m, k = hidden_states.shape
    e, two_i, k_w1 = w1.shape
    e2, k_w2, i = w2.shape
    topk = topk_ids.shape[1]
    assert m <= 32, "this kernel is intentionally limited to decode M<=32"
    assert k == k_w1 == k_w2, "shape mismatch"
    assert two_i == 2 * i and e == e2, "shape mismatch"
    assert cfg.block_m in (1, 2, 4), "BLOCK_M must be 1, 2, or 4"
    assert cfg.block_n1 in (16, 32, 64, 128)
    assert cfg.block_n2 in (16, 32, 64, 128)
    assert cfg.block_k1 in (64, 128, 256)
    assert cfg.block_k2 in (64, 128, 256)
    assert i % cfg.block_n1 == 0 and k % cfg.block_n2 == 0, (
        "output dimensions must divide BLOCK_N"
    )
    assert k % cfg.block_k1 == 0 and i % cfg.block_k2 == 0, (
        "reduction dimensions must divide BLOCK_K"
    )
    assert cfg.num_warps1 in (4, 8) and cfg.num_warps2 in (4, 8), (
        "wave32 tuning uses four or eight workers"
    )
    assert cfg.num_stages in (1, 2), "compile-time guard caps stages at 2"
    _check_quant_tensors(w1, w1_scale, e, 2 * i, k, "w1")
    _check_quant_tensors(w2, w2_scale, e, k, i, "w2")

    hidden_states = hidden_states.contiguous()
    w1 = w1.contiguous()
    w2 = w2.contiguous()
    w1_scale = w1_scale.contiguous()
    w2_scale = w2_scale.contiguous()
    routing_weights = topk_weights.to(torch.float32).contiguous().reshape(-1)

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
    _fused_w1_silu_int8_gemv_kernel[grid1](
        hidden_states,
        w1,
        w1_scale,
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
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.block_n1,
        BLOCK_K=cfg.block_k1,
        num_warps=cfg.num_warps1,
        num_stages=cfg.num_stages,
    )

    grid2 = (num_blocks, triton.cdiv(k, cfg.block_n2))
    _fused_w2_reduce_int8_gemv_kernel[grid2](
        intermediate,
        w2,
        w2_scale,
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
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.block_n2,
        BLOCK_K=cfg.block_k2,
        num_warps=cfg.num_warps2,
        num_stages=cfg.num_stages,
    )
    if out_acc is not out:
        out.copy_(out_acc)
    return out


def _gfx1151_tuning_configs(i, k):
    """Clean-access Strix Halo candidates: low pressure, wide N, and 256B."""
    templates = (
        # family, BM, N1, N2, K1, K2, W1 waves, W2 waves
        ("strix_clean_128b", 1, 16, 32, 128, 128, 4, 4),
        ("strix_clean_128b", 1, 32, 32, 128, 128, 4, 4),
        ("strix_clean_128b", 1, 32, 64, 128, 128, 4, 4),
        ("strix_clean_128b", 1, 64, 64, 128, 128, 4, 4),
        ("strix_clean_128b", 2, 16, 32, 128, 128, 4, 4),
        ("strix_clean_128b", 2, 32, 32, 128, 128, 4, 4),
        ("strix_clean_128b", 2, 32, 64, 128, 128, 4, 4),
        ("strix_clean_128b", 4, 32, 32, 128, 128, 4, 4),
        ("strix_wave8", 1, 32, 64, 128, 128, 8, 8),
        ("strix_wave8", 1, 64, 128, 128, 128, 8, 8),
        ("strix_wave8", 2, 64, 64, 128, 128, 8, 8),
        ("strix_wave8", 4, 64, 64, 128, 128, 8, 8),
        ("strix_split_waves", 1, 32, 64, 128, 128, 8, 4),
        ("strix_split_waves", 2, 32, 64, 128, 128, 8, 4),
        ("strix_clean_256b", 1, 16, 32, 256, 256, 4, 4),
        ("strix_clean_256b", 1, 32, 64, 256, 256, 4, 4),
        ("strix_clean_256b", 2, 32, 32, 256, 256, 4, 4),
        ("strix_split_k", 1, 32, 64, 128, 256, 8, 4),
    )
    yield from _valid_tuning_templates(templates, i, k)


def _gfx1030_tuning_configs(i, k):
    """RDNA2 candidates emphasizing 128-byte bursts and low live state."""
    templates = (
        # 64B is the occupancy control; 128B is the primary clean-access path.
        ("rdna2_low_vgpr_64b", 1, 16, 16, 64, 64, 4, 4),
        ("rdna2_low_vgpr_64b", 1, 16, 32, 64, 64, 4, 4),
        ("rdna2_low_vgpr_64b", 2, 16, 32, 64, 64, 4, 4),
        ("rdna2_low_vgpr_64b", 4, 32, 32, 64, 64, 4, 4),
        ("rdna2_gddr_128b", 1, 16, 32, 128, 128, 4, 4),
        ("rdna2_gddr_128b", 1, 32, 32, 128, 128, 4, 4),
        ("rdna2_gddr_128b", 1, 32, 64, 128, 128, 4, 4),
        ("rdna2_gddr_128b", 2, 16, 32, 128, 128, 4, 4),
        ("rdna2_gddr_128b", 2, 32, 32, 128, 128, 4, 4),
        ("rdna2_gddr_128b", 4, 32, 32, 128, 128, 4, 4),
        ("rdna2_wave8", 1, 32, 64, 128, 128, 8, 8),
        ("rdna2_wave8", 2, 32, 64, 128, 128, 8, 8),
        ("rdna2_wave8", 4, 64, 32, 128, 128, 8, 8),
        ("rdna2_split_waves", 1, 32, 64, 128, 128, 8, 4),
        ("rdna2_split_waves", 2, 32, 64, 128, 128, 8, 4),
        ("rdna2_gddr_256b", 1, 16, 32, 256, 256, 4, 4),
        ("rdna2_gddr_256b", 1, 32, 64, 256, 256, 4, 4),
        ("rdna2_split_k", 1, 32, 64, 128, 256, 8, 4),
    )
    yield from _valid_tuning_templates(templates, i, k)


def _valid_tuning_templates(templates, i, k):
    """Expand every valid architecture template over one and two stages."""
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
        for stages in (1, 2):
            yield Config(
                block_m=block_m,
                block_n1=n1,
                block_n2=n2,
                block_k1=block_k1,
                block_k2=block_k2,
                num_warps1=num_warps1,
                num_warps2=num_warps2,
                num_stages=stages,
                tuning_family=family,
            )


def tuning_configs(i, k, config_set="gfx1151"):
    if config_set == "gfx1030":
        yield from _gfx1030_tuning_configs(i, k)
        return
    if config_set == "gfx1151":
        yield from _gfx1151_tuning_configs(i, k)
        return
    raise ValueError(f"unknown tuning config set: {config_set}")


# --------------------------------------------------------------------------- #
# Per-channel INT8 quantization and torch reference.
# --------------------------------------------------------------------------- #
def quantize_int8_per_channel(weight, *, scale_dtype):
    """Symmetric per-output-channel INT8 quantization on the last dimension."""
    weight_fp = weight.to(torch.float32)
    scale_fp = weight_fp.abs().amax(dim=-1) / 127.0
    scale_fp = scale_fp.clamp_min(torch.finfo(torch.float32).eps)
    quant = torch.round(weight_fp / scale_fp.unsqueeze(-1))
    quant = quant.clamp(-127, 127).to(torch.int8).contiguous()
    return quant, scale_fp.to(scale_dtype).contiguous()


def make_reference_moe(e, i, k, m, topk, device, dtype, *, seed=0):
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(
        m, k, device=device, dtype=dtype, generator=generator
    ) * 0.1
    w1_src = torch.randn(
        e, 2 * i, k, device=device, dtype=dtype, generator=generator
    ) * 0.05
    w2_src = torch.randn(
        e, k, i, device=device, dtype=dtype, generator=generator
    ) * 0.05
    w1, s1 = quantize_int8_per_channel(w1_src, scale_dtype=dtype)
    w2, s2 = quantize_int8_per_channel(w2_src, scale_dtype=dtype)
    del w1_src, w2_src

    logits = torch.randn(
        m, e, device=device, dtype=torch.float32, generator=generator
    )
    tw, tid = torch.topk(torch.softmax(logits, dim=-1), topk, dim=-1)
    tw = (tw / tw.sum(-1, keepdim=True)).to(torch.float32)
    return x, w1, w2, s1, s2, tw, tid.to(torch.int32)


def reference_moe(
    x,
    w1,
    w2,
    s1,
    s2,
    tw,
    tid,
    *,
    apply_router_weight_on_input=False,
):
    """Torch W8A16 reference matching scale placement and BF16 intermediate."""
    _, two_i, k = w1.shape
    i = w2.shape[-1]
    assert two_i == 2 * i
    x_float = x.to(torch.float32)
    out = torch.zeros(x.shape[0], k, device=x.device, dtype=torch.float32)
    for token in range(x.shape[0]):
        for route in range(tid.shape[1]):
            expert = int(tid[token, route])
            router_weight = tw[token, route].to(torch.float32)
            expert_x = x_float[token]
            router_weight_in = (
                router_weight if apply_router_weight_on_input else 1.0
            )
            # W1 intentionally follows the INT4 base: its loaded activation,
            # including an optional input-side router weight, is rounded to
            # BF16 before the FP32 reduction even when --dtype=fp16.
            expert_x = (
                expert_x * router_weight_in
            ).to(torch.bfloat16).float()
            gate = expert_x @ w1[expert, :i].to(torch.float32).T
            up = expert_x @ w1[expert, i:].to(torch.float32).T
            gate *= s1[expert, :i].to(torch.float32)
            up *= s1[expert, i:].to(torch.float32)
            act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
            proj = act.to(torch.float32) @ w2[expert].to(torch.float32).T
            proj *= s2[expert].to(torch.float32)
            if not apply_router_weight_on_input:
                proj *= router_weight
            out[token] += proj
    return out


def reference_moe_streaming_active_experts(x, w1, w2, s1, s2, tw, tid):
    """GLM-sized reference that materializes one routed expert at a time."""
    return reference_moe(x, w1, w2, s1, s2, tw, tid)


def _error_stats(got, ref):
    diff = (got - ref).abs()
    denom = ref.abs().mean().clamp_min(1.0e-6)
    return (
        float((diff.mean() / denom).item()),
        float(diff.max().item()),
    )


def verify(device, dtype):
    print(
        f"== clean INT8 GEMV correctness (mean_rel_err < {VERIFY_TOL:.1e}) ==",
        flush=True,
    )
    cases = [
        (8, 128, 256, 3, 2),
        (8, 256, 384, 5, 2),
        (16, 384, 512, 7, 4),
    ]
    for e, i, k, m, topk in cases:
        data = make_reference_moe(e, i, k, m, topk, device, dtype)
        x, w1, w2, s1, s2, tw, tid = data
        ref = reference_moe(x, w1, w2, s1, s2, tw, tid)
        cfg = Config(
            block_m=2,
            block_n1=32,
            block_n2=32,
            block_k1=128,
            block_k2=128,
            num_stages=2,
        )
        got = strix_int8_moe_fused_gemv(
            x,
            w1,
            w2,
            s1,
            s2,
            tw,
            tid,
            cfg=cfg,
            out_dtype=torch.float32,
        )
        rel, max_abs = _error_stats(got, ref)
        tag = "OK " if rel < VERIFY_TOL else "BAD"
        print(
            f"  [{tag}] E={e:3d} I={i:4d} K={k:4d} M={m:2d} "
            f"topk={topk} mean_rel_err={rel:.2e} max_abs={max_abs:.2e}",
            flush=True,
        )
        assert rel < VERIFY_TOL, (
            f"W8A16 mean_rel_err {rel:.3e} exceeds {VERIFY_TOL:.3e}"
        )
        del data, x, w1, w2, s1, s2, tw, tid, ref, got

    e, i, k, m, topk = 64, 2048, 6144, 1, 8
    print(
        "  building real GLM-5.2 verify case "
        "E=64 I=2048 K=6144 M=1 topk=8 per-channel ...",
        flush=True,
    )
    w1, w2, s1, s2 = make_int8_benchmark_weights(e, i, k, device, dtype)
    x, tw, tid = make_inputs(e, k, m, topk, device, dtype, seed=2026)
    ref = reference_moe_streaming_active_experts(
        x, w1, w2, s1, s2, tw, tid
    )
    cfg = Config(
        block_m=1,
        block_n1=32,
        block_n2=32,
        block_k1=256,
        block_k2=256,
        num_stages=2,
    )
    got = strix_int8_moe_fused_gemv(
        x,
        w1,
        w2,
        s1,
        s2,
        tw,
        tid,
        cfg=cfg,
        out_dtype=torch.float32,
    )
    rel, max_abs = _error_stats(got, ref)
    tag = "OK " if rel < VERIFY_TOL else "BAD"
    print(
        f"  [{tag}] E={e:3d} I={i:4d} K={k:4d} M={m:2d} "
        f"topk={topk} mean_rel_err={rel:.2e} max_abs={max_abs:.2e}",
        flush=True,
    )
    assert rel < VERIFY_TOL, (
        f"GLM-5.2 W8A16 mean_rel_err {rel:.3e} exceeds {VERIFY_TOL:.3e}"
    )
    print("  -> PASS (including real GLM-5.2 geometry)", flush=True)
    return True


# --------------------------------------------------------------------------- #
# Matched INT8 / fused INT4 sweep.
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


def make_int8_benchmark_weights(e, i, k, device, scale_dtype):
    """Allocate the real contiguous layout without a temporary BF16 copy."""
    generator = torch.Generator(device=device).manual_seed(1234)
    w1 = torch.randint(
        -127,
        128,
        (e, 2 * i, k),
        device=device,
        dtype=torch.int8,
        generator=generator,
    )
    w2 = torch.randint(
        -127,
        128,
        (e, k, i),
        device=device,
        dtype=torch.int8,
        generator=generator,
    )
    s1 = torch.full(
        (e, 2 * i), 5.0e-4, device=device, dtype=scale_dtype
    )
    s2 = torch.full(
        (e, k), 5.0e-4, device=device, dtype=scale_dtype
    )
    return w1, w2, s1, s2


def _load_int4_base():
    path = Path(__file__).with_name("strix-int4-fused-gemv-moe.py")
    module_name = "strix_int4_fused_gemv_baseline"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load fused INT4 baseline from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bench(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / iters


def _time_or_none(label, fn, iters, warmup):
    try:
        return bench(fn, iters, warmup)
    except Exception as exc:
        print(f"    skip {label}: {type(exc).__name__}: {exc}", flush=True)
        torch.cuda.empty_cache()
        return None


def _expert_stats(tid, e, block_m):
    counts = torch.bincount(tid.reshape(-1).to(torch.int64), minlength=e)[:e]
    active = int((counts > 0).sum().item())
    blocks = int(((counts + block_m - 1) // block_m).sum().item())
    return active, blocks


def per_expert_bytes(i, k, *, int4_asymmetric):
    logical_values = 3 * i * k
    int8_scale = (2 * i + k) * 2
    int4_weight = logical_values // 2
    int4_scale = (
        2 * i * (k // 128) + k * (i // 128)
    ) * 2
    int4_zero = 0
    if int4_asymmetric:
        int4_zero = (
            2 * i * (k // 128) + k * (i // 128)
        ) // 2
    return {
        "int8_weight": logical_values,
        "int8_stream": logical_values + int8_scale,
        "int4_weight": int4_weight,
        "int4_stream": int4_weight + int4_scale + int4_zero,
    }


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


def _diagnostic_verdict(rows):
    """Classify access evidence from matched percent-of-ceiling measurements."""
    ratios = [
        row["int8"]["peak_percent"] / row["int4"]["peak_percent"]
        for row in rows
        if row["int4"]["peak_percent"] > 0.0
    ]
    deltas = [
        row["int8"]["peak_percent"] - row["int4"]["peak_percent"]
        for row in rows
    ]
    int8_pcts = [row["int8"]["peak_percent"] for row in rows]
    median_ratio = statistics.median(ratios)
    median_delta = statistics.median(deltas)
    median_int8 = statistics.median(int8_pcts)

    if median_ratio >= 1.50 and median_delta >= 15.0:
        code = "packed_access_dominant"
        text = (
            "INT8 reaches a materially higher share of the same bandwidth "
            "ceiling. This supports packed-nibble access/unpack/metadata as "
            "the dominant INT4 limiter."
        )
    elif median_int8 <= 40.0 and median_ratio <= 1.25:
        code = "shared_occupancy_or_latency"
        text = (
            "INT8 is also confined near the 30--40% regime and does not "
            "separate materially from INT4. Occupancy/latency or another "
            "shared bottleneck is the leading explanation."
        )
    else:
        code = "mixed_or_inconclusive"
        text = (
            "INT8 and INT4 separate, but not enough for the predeclared "
            "packed-access verdict. Inspect per-M configs, compiler resource "
            "usage, and scheduled-traffic amplification."
        )
    return {
        "code": code,
        "text": text,
        "median_peak_percent_ratio": median_ratio,
        "median_peak_percent_delta": median_delta,
        "median_int8_peak_percent": median_int8,
        "thresholds": {
            "packed_access_ratio_at_least": 1.50,
            "packed_access_delta_points_at_least": 15.0,
            "shared_bottleneck_int8_percent_at_most": 40.0,
            "shared_bottleneck_ratio_at_most": 1.25,
        },
    }


def _family_summary(configs):
    counts = {}
    for cfg in configs:
        counts[cfg.tuning_family] = counts.get(cfg.tuning_family, 0) + 1
    return ", ".join(f"{family}={count}" for family, count in counts.items())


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
    int4_symmetric,
    target,
):
    print(
        f"== clean-access decode diagnostic E={e} I={i} K={k} topk={topk} "
        f"arch={target.gcn_arch} configs={target.config_set} "
        f"peak={target.peak_gbps:.0f} GB/s ==",
        flush=True,
    )
    int8_configs = tuple(tuning_configs(i, k, target.config_set))
    if not int8_configs:
        raise RuntimeError(
            f"no {target.config_set} INT8 configs support I={i}, K={k}"
        )
    print(
        f"  tuning {len(int8_configs)} INT8 configs "
        f"({_family_summary(int8_configs)})",
        flush=True,
    )

    cases = {
        m: make_inputs(e, k, m, topk, device, dtype) for m in m_list
    }
    int8_results = {}
    print("  building contiguous INT8 weights ...", flush=True)
    w1, w2, s1, s2 = make_int8_benchmark_weights(
        e, i, k, device, dtype
    )
    for m in m_list:
        x, tw, tid = cases[m]
        best_time = None
        best_cfg = None
        tried = 0
        for cfg in int8_configs:
            out = torch.empty((m, k), device=device, dtype=dtype)
            fn = partial(
                strix_int8_moe_fused_gemv,
                x,
                w1,
                w2,
                s1,
                s2,
                tw,
                tid,
                cfg=cfg,
                out=out,
            )
            elapsed = _time_or_none(
                f"INT8 {cfg.key()} M={m}", fn, iters, warmup
            )
            if elapsed is None:
                continue
            tried += 1
            if best_time is None or elapsed < best_time:
                best_time, best_cfg = elapsed, cfg
        if best_cfg is None:
            raise RuntimeError(f"no INT8 config compiled and ran for M={m}")
        active, blocks = _expert_stats(tid, e, best_cfg.block_m)
        int8_results[m] = {
            "seconds": best_time,
            "config": best_cfg,
            "active_experts": active,
            "expert_blocks": blocks,
            "tried": tried,
        }
        print(
            f"  INT8 M={m:2d} active_E={active:2d} blocks={blocks:3d} "
            f"family={best_cfg.tuning_family} best={best_cfg.key()} "
            f"{best_time * 1e6:8.1f} us explicit-LDS=0 KiB "
            f"source-tile={best_cfg.logical_source_tile_bytes() / 1024:.2f} "
            f"KiB logical-live={best_cfg.logical_working_set_bytes() / 1024:.2f} "
            "KiB",
            flush=True,
        )

    # Release the 2x-larger INT8 tensors before constructing the INT4 baseline.
    del w1, w2, s1, s2
    torch.cuda.empty_cache()

    int4 = _load_int4_base()
    int4_configs = tuple(int4.tuning_configs(i, k, target.config_set))
    if not int4_configs:
        raise RuntimeError(
            f"no {target.config_set} INT4 configs support I={i}, K={k}"
        )
    print(
        f"  tuning {len(int4_configs)} fused INT4 configs from the base "
        f"({_family_summary(int4_configs)})",
        flush=True,
    )
    print(
        "  building packed INT4 weights "
        f"({'symmetric' if int4_symmetric else 'asymmetric'}) ...",
        flush=True,
    )
    iw1, iw2, is1, is2, iz1, iz2 = int4.make_packed_benchmark_weights(
        e, i, k, device, dtype, symmetric=int4_symmetric
    )
    int4_results = {}
    for m in m_list:
        x, tw, tid = cases[m]
        best_time = None
        best_cfg = None
        tried = 0
        for cfg in int4_configs:
            out = torch.empty((m, k), device=device, dtype=dtype)
            fn = partial(
                int4.strix_int4_moe_fused_gemv,
                x,
                iw1,
                iw2,
                is1,
                is2,
                tw,
                tid,
                cfg=cfg,
                w1_zero_point=iz1,
                w2_zero_point=iz2,
                out=out,
            )
            elapsed = _time_or_none(
                f"INT4 {cfg.key()} M={m}", fn, iters, warmup
            )
            if elapsed is None:
                continue
            tried += 1
            if best_time is None or elapsed < best_time:
                best_time, best_cfg = elapsed, cfg
        if best_cfg is None:
            raise RuntimeError(f"no fused INT4 config compiled and ran for M={m}")
        active, blocks = _expert_stats(tid, e, best_cfg.block_m)
        int4_results[m] = {
            "seconds": best_time,
            "config": best_cfg,
            "active_experts": active,
            "expert_blocks": blocks,
            "tried": tried,
        }
        print(
            f"  INT4 M={m:2d} active_E={active:2d} blocks={blocks:3d} "
            f"family={best_cfg.tuning_family} best={best_cfg.key()} "
            f"{best_time * 1e6:8.1f} us",
            flush=True,
        )

    del iw1, iw2, is1, is2, iz1, iz2
    torch.cuda.empty_cache()

    byte_counts = per_expert_bytes(
        i, k, int4_asymmetric=not int4_symmetric
    )
    rows = []
    results = {}
    print(
        "\n  GB/s = active unique experts * stored weight bytes / time; "
        "both columns use the same routes and physical ceiling.",
        flush=True,
    )
    print(
        "  M actE | INT8 CLEAN:       us      GB/s  %peak      tok/s | "
        "FUSED INT4:       us      GB/s  %peak      tok/s | "
        "INT8/INT4 %peak  tok/s",
        flush=True,
    )
    print("  " + "-" * 126, flush=True)
    for m in m_list:
        int8_result = int8_results[m]
        int4_result = int4_results[m]
        active = int8_result["active_experts"]
        assert active == int4_result["active_experts"]
        int8_metric = _metric(
            int8_result["seconds"],
            active * byte_counts["int8_weight"],
            m,
            target.peak_gbps,
        )
        int4_metric = _metric(
            int4_result["seconds"],
            active * byte_counts["int4_weight"],
            m,
            target.peak_gbps,
        )
        peak_ratio = (
            int8_metric["peak_percent"] / int4_metric["peak_percent"]
        )
        tok_ratio = int8_metric["tok_per_s"] / int4_metric["tok_per_s"]
        print(
            f"{m:3d} {active:4d} | {_fmt(int8_metric)} | "
            f"{_fmt(int4_metric)} | {peak_ratio:8.2f}x {tok_ratio:6.2f}x",
            flush=True,
        )

        int8_cfg = int8_result["config"]
        int4_cfg = int4_result["config"]
        int8_scheduled_gbps = (
            int8_result["expert_blocks"]
            * byte_counts["int8_weight"]
            / int8_result["seconds"]
            / 1e9
        )
        int4_scheduled_gbps = (
            int4_result["expert_blocks"]
            * byte_counts["int4_weight"]
            / int4_result["seconds"]
            / 1e9
        )
        row = {
            "m": m,
            "active_experts": active,
            "int8": int8_metric,
            "int4": int4_metric,
        }
        rows.append(row)
        results[str(m)] = {
            "active_experts": active,
            "int8": {
                **int8_metric,
                "config": int8_cfg.result_dict(),
                "expert_blocks": int8_result["expert_blocks"],
                "traffic_amplification": (
                    int8_result["expert_blocks"] / active
                ),
                "scheduled_weight_GBps": int8_scheduled_gbps,
                "metadata_inclusive_effective_GBps": (
                    active
                    * byte_counts["int8_stream"]
                    / int8_result["seconds"]
                    / 1e9
                ),
                "explicit_LDS_bytes": 0,
                "logical_source_tile_bytes": (
                    int8_cfg.logical_source_tile_bytes()
                ),
                "logical_working_set_bytes": (
                    int8_cfg.logical_working_set_bytes()
                ),
                "compiler_shared_bytes": None,
                "compiler_shared_bytes_note": (
                    f"inspect compiled metadata.shared on {target.gcn_arch}"
                ),
                "configs_tried": int8_result["tried"],
            },
            "int4": {
                **int4_metric,
                "config": int4_cfg.result_dict(),
                "expert_blocks": int4_result["expert_blocks"],
                "traffic_amplification": (
                    int4_result["expert_blocks"] / active
                ),
                "scheduled_weight_GBps": int4_scheduled_gbps,
                "metadata_inclusive_effective_GBps": (
                    active
                    * byte_counts["int4_stream"]
                    / int4_result["seconds"]
                    / 1e9
                ),
                "configs_tried": int4_result["tried"],
            },
            "int8_to_int4_peak_percent_ratio": peak_ratio,
            "int8_to_int4_tok_per_s_ratio": tok_ratio,
        }

    verdict = _diagnostic_verdict(rows)
    print(
        "\n  DIAGNOSTIC: "
        f"median INT8/INT4 %peak={verdict['median_peak_percent_ratio']:.2f}x, "
        f"delta={verdict['median_peak_percent_delta']:+.1f} points, "
        f"INT8 median={verdict['median_int8_peak_percent']:.1f}%."
    )
    print(f"  VERDICT [{verdict['code']}]: {verdict['text']}", flush=True)
    print(
        "  Honest decode note: INT8 reads 2x the stored weight bytes. Higher "
        "%ceiling is the access diagnostic; it may still lose tok/s to INT4.",
        flush=True,
    )

    if out_path:
        payload = {
            "shape": {"E": e, "I": i, "K": k, "topk": topk},
            "dtype": str(dtype),
            "gcn_arch": target.gcn_arch,
            "tuning_config_set": target.config_set,
            "peak_GBps": target.peak_gbps,
            "int8_quantization": "symmetric_per_output_channel",
            "int8_weight_layout": {
                "w1": "[E, 2I, K] int8 contiguous",
                "w2": "[E, K, I] int8 contiguous",
                "scale_w1": "[E, 2I] bf16/fp16",
                "scale_w2": "[E, K] bf16/fp16",
            },
            "int4_quantization": (
                "symmetric_group128"
                if int4_symmetric
                else "asymmetric_group128"
            ),
            "weight_GBps_definition": (
                "active unique experts * stored weight bytes / elapsed time"
            ),
            "stored_weight_bytes_per_expert": {
                "int8": byte_counts["int8_weight"],
                "int4": byte_counts["int4_weight"],
                "ratio": 2.0,
            },
            "results": results,
            "diagnostic_verdict": verdict,
            "note": (
                "INT8 reads 2x INT4 weight bytes; percent-of-ceiling is the "
                "primary access diagnostic and tok/s can still favor INT4."
            ),
        }
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"  wrote {out_path}", flush=True)
    return results, verdict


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
        help="skip correctness and run the matched INT8/INT4 low-M sweep",
    )
    parser.add_argument("--shape", choices=sorted(SHAPES), default="glm52")
    parser.add_argument("--e", type=int, default=None)
    parser.add_argument("--i", type=int, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument(
        "--m",
        default="1,4,8",
        help="comma-separated decode M values (diagnostic default: 1,4,8)",
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument(
        "--int4-symmetric",
        action="store_true",
        help="compare against INT4 without packed zero-points (default: asym)",
    )
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument(
        "--out", default="strix_int8_fused_gemv_moe_results.json"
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
            "falling back to gfx1151 configs and a 256 GB/s denominator",
            file=sys.stderr,
            flush=True,
        )

    profile = SHAPES[args.shape]
    e = profile["e"] if args.e is None else args.e
    i = profile["i"] if args.i is None else args.i
    k = profile["k"] if args.k is None else args.k
    topk = profile["topk"] if args.topk is None else args.topk
    if i % 128 or k % 128:
        parser.error(
            "I and K must be divisible by 128 so the matched INT4 base is valid"
        )

    m_list = [int(value) for value in args.m.split(",") if value]
    if not m_list:
        parser.error("--m must contain at least one value")
    if any(m < 1 or m > 32 for m in m_list):
        parser.error("fused GEMV is intentionally scoped to 1 <= M <= 32")

    device = "cuda"
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    print(
        f"device={torch.cuda.get_device_name(0)} torch={torch.__version__} "
        f"triton={triton.__version__} gcn_arch={target.gcn_arch} "
        f"configs={target.config_set} peak={target.peak_gbps:.0f}GB/s "
        f"profile={args.shape} wave32/no-lane-assumptions num_stages<=2 "
        "int8=symmetric-per-channel",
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
            int4_symmetric=args.int4_symmetric,
            target=target,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
