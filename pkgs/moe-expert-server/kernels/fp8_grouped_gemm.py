"""Triton grouped expert FFN for E4M3 weights on gfx1151.

The public low-level function consumes already grouped (and optionally padded)
activations.  :class:`FP8GroupedExpertKernel` adapts it to ``compute.py``'s flat
assignment interface.  Importing this module does not initialize a GPU; device
validation and Triton launches happen only when either entry point is called.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from compute import ExpertLayerWeights


# BLOCK_M/BLOCK_N and num_warps are deliberately varied: on gfx1151 a Triton
# "warp" is a 32-lane wavefront, and the best wave count depends strongly on
# the (usually small) number of tokens assigned to each expert.  Nothing below
# assumes a 64-lane wave.  Keep num_stages conservative for the RDNA3.5 backend.
_GATE_UP_CONFIGS = [
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32},
        num_warps=2,
        num_stages=1,
    ),
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 32},
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 64},
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32},
        num_warps=8,
        num_stages=2,
    ),
]

_DOWN_CONFIGS = [
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32},
        num_warps=2,
        num_stages=1,
    ),
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 32},
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32},
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64},
        num_warps=8,
        num_stages=1,
    ),
]


@triton.autotune(
    configs=_GATE_UP_CONFIGS,
    key=["TOKENS_PER_EXPERT", "HIDDEN", "INTERMEDIATE"],
)
@triton.jit
def _grouped_gate_up_silu_kernel(
    x_ptr,
    gate_up_ptr,
    gate_up_scale_ptr,
    active_expert_ids_ptr,
    token_counts_ptr,
    intermediate_ptr,
    TOKENS_PER_EXPERT: tl.constexpr,
    HIDDEN: tl.constexpr,
    INTERMEDIATE: tl.constexpr,
    stride_xe: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_we: tl.constexpr,
    stride_wk: tl.constexpr,
    stride_wn: tl.constexpr,
    stride_se: tl.constexpr,
    stride_sc: tl.constexpr,
    stride_oe: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    HAS_GATE_UP_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compute matching gate/up tiles, then fuse SiLU and multiplication."""

    tile_id = tl.program_id(axis=0)
    group_id = tl.program_id(axis=1)
    num_tiles_n = tl.cdiv(INTERMEDIATE, BLOCK_N)
    tile_m = tile_id // num_tiles_n
    tile_n = tile_id - tile_m * num_tiles_n

    offs_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    token_count = tl.load(token_counts_ptr + group_id)
    expert_id = tl.load(active_expert_ids_ptr + group_id)

    x_ptrs = (
        x_ptr
        + group_id * stride_xe
        + offs_m[:, None] * stride_xm
        + offs_k[None, :] * stride_xk
    )
    gate_ptrs = (
        gate_up_ptr
        + expert_id * stride_we
        + offs_k[:, None] * stride_wk
        + offs_n[None, :] * stride_wn
    )
    up_ptrs = gate_ptrs + INTERMEDIATE * stride_wn

    if HAS_GATE_UP_SCALE:
        gate_scale = tl.load(
            gate_up_scale_ptr + expert_id * stride_se
        ).to(tl.float32)
        up_scale = tl.load(
            gate_up_scale_ptr + expert_id * stride_se + stride_sc
        ).to(tl.float32)
    else:
        gate_scale = 1.0
        up_scale = 1.0

    gate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, HIDDEN, BLOCK_K):
        x = tl.load(
            x_ptrs,
            mask=(offs_m[:, None] < token_count)
            & (k_start + offs_k[None, :] < HIDDEN),
            other=0.0,
        ).to(tl.bfloat16)
        weight_mask = (k_start + offs_k[:, None] < HIDDEN) & (
            offs_n[None, :] < INTERMEDIATE
        )
        # Safe gfx1151 path: decode E4M3 at load, apply its static scale in
        # fp32, and round to bf16 before the matrix instruction.
        gate_weight = tl.load(gate_ptrs, mask=weight_mask, other=0.0)
        up_weight = tl.load(up_ptrs, mask=weight_mask, other=0.0)
        gate_weight = (gate_weight.to(tl.float32) * gate_scale).to(tl.bfloat16)
        up_weight = (up_weight.to(tl.float32) * up_scale).to(tl.bfloat16)
        gate_acc = tl.dot(x, gate_weight, gate_acc)
        up_acc = tl.dot(x, up_weight, up_acc)
        x_ptrs += BLOCK_K * stride_xk
        gate_ptrs += BLOCK_K * stride_wk
        up_ptrs += BLOCK_K * stride_wk

    # Match the reference's bf16 GEMM outputs and bf16 activation boundary.
    gate = gate_acc.to(tl.bfloat16)
    up = up_acc.to(tl.bfloat16)
    gate_f32 = gate.to(tl.float32)
    silu = gate_f32 * tl.sigmoid(gate_f32)
    activated = (silu.to(tl.bfloat16) * up).to(tl.bfloat16)
    output_ptrs = (
        intermediate_ptr
        + group_id * stride_oe
        + offs_m[:, None] * stride_om
        + offs_n[None, :] * stride_on
    )
    tl.store(
        output_ptrs,
        activated,
        mask=(offs_m[:, None] < token_count)
        & (offs_n[None, :] < INTERMEDIATE),
    )


@triton.autotune(
    configs=_DOWN_CONFIGS,
    key=["TOKENS_PER_EXPERT", "HIDDEN", "INTERMEDIATE"],
)
@triton.jit
def _grouped_down_kernel(
    intermediate_ptr,
    down_ptr,
    down_scale_ptr,
    active_expert_ids_ptr,
    token_counts_ptr,
    output_ptr,
    TOKENS_PER_EXPERT: tl.constexpr,
    HIDDEN: tl.constexpr,
    INTERMEDIATE: tl.constexpr,
    stride_xe: tl.constexpr,
    stride_xm: tl.constexpr,
    stride_xk: tl.constexpr,
    stride_we: tl.constexpr,
    stride_wk: tl.constexpr,
    stride_wn: tl.constexpr,
    stride_se: tl.constexpr,
    stride_oe: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    HAS_DOWN_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Grouped intermediate @ down GEMM with one program per expert tile."""

    tile_id = tl.program_id(axis=0)
    group_id = tl.program_id(axis=1)
    num_tiles_n = tl.cdiv(HIDDEN, BLOCK_N)
    tile_m = tile_id // num_tiles_n
    tile_n = tile_id - tile_m * num_tiles_n

    offs_m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    token_count = tl.load(token_counts_ptr + group_id)
    expert_id = tl.load(active_expert_ids_ptr + group_id)

    x_ptrs = (
        intermediate_ptr
        + group_id * stride_xe
        + offs_m[:, None] * stride_xm
        + offs_k[None, :] * stride_xk
    )
    weight_ptrs = (
        down_ptr
        + expert_id * stride_we
        + offs_k[:, None] * stride_wk
        + offs_n[None, :] * stride_wn
    )
    if HAS_DOWN_SCALE:
        down_scale = tl.load(down_scale_ptr + expert_id * stride_se).to(tl.float32)
    else:
        down_scale = 1.0

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, INTERMEDIATE, BLOCK_K):
        x = tl.load(
            x_ptrs,
            mask=(offs_m[:, None] < token_count)
            & (k_start + offs_k[None, :] < INTERMEDIATE),
            other=0.0,
        ).to(tl.bfloat16)
        weight = tl.load(
            weight_ptrs,
            mask=(k_start + offs_k[:, None] < INTERMEDIATE)
            & (offs_n[None, :] < HIDDEN),
            other=0.0,
        )
        weight = (weight.to(tl.float32) * down_scale).to(tl.bfloat16)
        accumulator = tl.dot(x, weight, accumulator)
        x_ptrs += BLOCK_K * stride_xk
        weight_ptrs += BLOCK_K * stride_wk

    output_ptrs = (
        output_ptr
        + group_id * stride_oe
        + offs_m[:, None] * stride_om
        + offs_n[None, :] * stride_on
    )
    tl.store(
        output_ptrs,
        accumulator.to(tl.bfloat16),
        mask=(offs_m[:, None] < token_count) & (offs_n[None, :] < HIDDEN),
    )


# TODO(gfx1151-fp8-mma): when therock's gfx1151 backend exposes a verified
# E4M3-FNUZ MFMA lowering, add a tuned path that feeds FP8 operands directly to
# tl.dot.  Keep this explicit dequant-to-bf16 path as the portable fallback.


def _check_rocm_tensor(name: str, tensor: torch.Tensor) -> None:
    if tensor.device.type != "cuda":
        raise ValueError(f"{name} must be a ROCm CUDA tensor")
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype")


def _validate_grouped_inputs(
    grouped_x: torch.Tensor,
    active_expert_ids: torch.Tensor,
    token_counts: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_scale: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    _check_rocm_tensor("grouped_x", grouped_x)
    _check_rocm_tensor("gate_up", gate_up)
    _check_rocm_tensor("down", down)
    if grouped_x.dtype != torch.bfloat16 and grouped_x.element_size() != 1:
        raise TypeError("grouped_x must be bfloat16 or an fp8 dtype")
    if (gate_up.dtype != torch.bfloat16 and gate_up.element_size() != 1) or (
        down.dtype != torch.bfloat16 and down.element_size() != 1
    ):
        raise TypeError("gate_up and down must contain fp8 or bf16 values")
    if grouped_x.ndim != 3:
        raise ValueError("grouped_x must have shape [active_experts, tokens, hidden]")
    if gate_up.ndim != 3 or down.ndim != 3:
        raise ValueError("gate_up and down must be rank-3 tensors")

    groups, tokens_per_expert, hidden = grouped_x.shape
    experts, weight_hidden, twice_intermediate = gate_up.shape
    if twice_intermediate % 2:
        raise ValueError("gate_up's last dimension must be even")
    intermediate = twice_intermediate // 2
    if weight_hidden != hidden or down.shape != (experts, intermediate, hidden):
        raise ValueError("grouped activations and expert-weight dimensions disagree")
    if active_expert_ids.shape != (groups,) or token_counts.shape != (groups,):
        raise ValueError("active_expert_ids and token_counts must have shape [groups]")
    if active_expert_ids.device != grouped_x.device or token_counts.device != grouped_x.device:
        raise ValueError("group metadata must be on the same device as grouped_x")
    if active_expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("active_expert_ids must be int32 or int64")
    if token_counts.dtype not in (torch.int32, torch.int64):
        raise TypeError("token_counts must be int32 or int64")
    if groups and (
        bool(torch.any(active_expert_ids < 0))
        or bool(torch.any(active_expert_ids >= experts))
    ):
        raise IndexError("active expert ID is outside the resident shard")
    if groups and (
        bool(torch.any(token_counts < 0))
        or bool(torch.any(token_counts > tokens_per_expert))
    ):
        raise ValueError("token_counts values must be between zero and grouped M")
    for name, tensor in (("gate_up", gate_up), ("down", down)):
        if tensor.device != grouped_x.device:
            raise ValueError(f"{name} must be on the same device as grouped_x")
    if gate_up_scale is not None:
        if gate_up_scale.shape != (experts, 2):
            raise ValueError("gate_up_scale must have shape [experts, 2]")
        if gate_up_scale.device != grouped_x.device:
            raise ValueError("gate_up_scale must be on the same device as grouped_x")
        if not gate_up_scale.is_floating_point():
            raise TypeError("gate_up_scale must have a floating-point dtype")
    if down_scale is not None:
        if down_scale.shape != (experts,):
            raise ValueError("down_scale must have shape [experts]")
        if down_scale.device != grouped_x.device:
            raise ValueError("down_scale must be on the same device as grouped_x")
        if not down_scale.is_floating_point():
            raise TypeError("down_scale must have a floating-point dtype")
    return groups, tokens_per_expert, hidden, intermediate


@torch.inference_mode()
def fp8_grouped_ffn(
    grouped_x: torch.Tensor,
    active_expert_ids: torch.Tensor,
    token_counts: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    gate_up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a padded grouped expert FFN and return bf16 grouped output.

    ``grouped_x`` is ``[G, M, H]``.  ``active_expert_ids[g]`` selects the
    resident weight tensor for group ``g`` and ``token_counts[g]`` masks its
    padded rows.  FP8 activations are interpreted at their represented value;
    activation scaling, if used, must be applied before this entry point.
    """

    groups, tokens_per_expert, hidden, intermediate = _validate_grouped_inputs(
        grouped_x,
        active_expert_ids,
        token_counts,
        gate_up,
        down,
        gate_up_scale,
        down_scale,
    )
    if groups == 0 or tokens_per_expert == 0:
        return torch.empty(
            (groups, tokens_per_expert, hidden),
            dtype=torch.bfloat16,
            device=grouped_x.device,
        )

    # Only pointer values are used when the corresponding constexpr is true.
    gate_scale_arg = gate_up if gate_up_scale is None else gate_up_scale
    down_scale_arg = down if down_scale is None else down_scale
    intermediate_values = torch.empty(
        (groups, tokens_per_expert, intermediate),
        dtype=torch.bfloat16,
        device=grouped_x.device,
    )
    first_grid = lambda meta: (
        triton.cdiv(tokens_per_expert, meta["BLOCK_M"])
        * triton.cdiv(intermediate, meta["BLOCK_N"]),
        groups,
    )
    _grouped_gate_up_silu_kernel[first_grid](
        grouped_x,
        gate_up,
        gate_scale_arg,
        active_expert_ids,
        token_counts,
        intermediate_values,
        TOKENS_PER_EXPERT=tokens_per_expert,
        HIDDEN=hidden,
        INTERMEDIATE=intermediate,
        stride_xe=grouped_x.stride(0),
        stride_xm=grouped_x.stride(1),
        stride_xk=grouped_x.stride(2),
        stride_we=gate_up.stride(0),
        stride_wk=gate_up.stride(1),
        stride_wn=gate_up.stride(2),
        stride_se=0 if gate_up_scale is None else gate_up_scale.stride(0),
        stride_sc=0 if gate_up_scale is None else gate_up_scale.stride(1),
        stride_oe=intermediate_values.stride(0),
        stride_om=intermediate_values.stride(1),
        stride_on=intermediate_values.stride(2),
        HAS_GATE_UP_SCALE=gate_up_scale is not None,
    )

    # Padded rows are not written by Triton; initialize them to zero so the
    # low-level grouped API has deterministic padding semantics.
    output = torch.zeros(
        (groups, tokens_per_expert, hidden),
        dtype=torch.bfloat16,
        device=grouped_x.device,
    )
    second_grid = lambda meta: (
        triton.cdiv(tokens_per_expert, meta["BLOCK_M"])
        * triton.cdiv(hidden, meta["BLOCK_N"]),
        groups,
    )
    _grouped_down_kernel[second_grid](
        intermediate_values,
        down,
        down_scale_arg,
        active_expert_ids,
        token_counts,
        output,
        TOKENS_PER_EXPERT=tokens_per_expert,
        HIDDEN=hidden,
        INTERMEDIATE=intermediate,
        stride_xe=intermediate_values.stride(0),
        stride_xm=intermediate_values.stride(1),
        stride_xk=intermediate_values.stride(2),
        stride_we=down.stride(0),
        stride_wk=down.stride(1),
        stride_wn=down.stride(2),
        stride_se=0 if down_scale is None else down_scale.stride(0),
        stride_oe=output.stride(0),
        stride_om=output.stride(1),
        stride_on=output.stride(2),
        HAS_DOWN_SCALE=down_scale is not None,
    )
    return output


@torch.inference_mode()
def bf16_grouped_reference(
    grouped_x: torch.Tensor,
    active_expert_ids: torch.Tensor,
    token_counts: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    gate_up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Numerically checkable dequantize-then-``torch.bmm`` reference."""

    groups, tokens_per_expert, hidden, _ = _validate_grouped_inputs(
        grouped_x,
        active_expert_ids,
        token_counts,
        gate_up,
        down,
        gate_up_scale,
        down_scale,
    )
    if groups == 0 or tokens_per_expert == 0:
        return torch.empty(
            (groups, tokens_per_expert, hidden),
            dtype=torch.bfloat16,
            device=grouped_x.device,
        )
    selected_gate_up = gate_up.index_select(0, active_expert_ids).to(torch.bfloat16)
    gate, up = selected_gate_up.chunk(2, dim=-1)
    if gate_up_scale is not None:
        scales = gate_up_scale.index_select(0, active_expert_ids).to(torch.bfloat16)
        gate = gate * scales[:, 0, None, None]
        up = up * scales[:, 1, None, None]
    projected_gate = torch.bmm(grouped_x.to(torch.bfloat16), gate)
    projected_up = torch.bmm(grouped_x.to(torch.bfloat16), up)
    intermediate_values = torch.nn.functional.silu(projected_gate) * projected_up
    selected_down = down.index_select(0, active_expert_ids).to(torch.bfloat16)
    if down_scale is not None:
        scales = down_scale.index_select(0, active_expert_ids).to(torch.bfloat16)
        selected_down = selected_down * scales[:, None, None]
    output = torch.bmm(intermediate_values, selected_down)
    rows = torch.arange(tokens_per_expert, device=grouped_x.device)
    valid = rows[None, :] < token_counts[:, None]
    return torch.where(valid[:, :, None], output, torch.zeros_like(output))


class FP8GroupedExpertKernel:
    """Adapter implementing ``compute.GroupedExpertKernel`` with Triton."""

    @torch.inference_mode()
    def __call__(
        self,
        x: torch.Tensor,
        local_expert_ids: torch.Tensor,
        layer_weights: ExpertLayerWeights,
    ) -> torch.Tensor:
        if x.ndim != 2 or local_expert_ids.ndim != 1:
            raise ValueError("kernel inputs must be x[A, H] and local_expert_ids[A]")
        if x.shape[0] != local_expert_ids.shape[0]:
            raise ValueError("x and local_expert_ids assignment counts differ")
        if x.shape[0] == 0:
            return torch.empty(
                x.shape, dtype=torch.bfloat16, device=x.device
            )
        if local_expert_ids.device != x.device:
            raise ValueError("local_expert_ids and x must be on the same device")

        order = torch.argsort(local_expert_ids)
        sorted_ids = local_expert_ids.index_select(0, order)
        active_ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
        if bool(torch.any(active_ids < 0)) or bool(
            torch.any(active_ids >= layer_weights.num_experts)
        ):
            raise IndexError("local expert ID is outside the resident shard")

        groups = active_ids.numel()
        max_tokens = int(counts.max().item())
        group_index = torch.repeat_interleave(
            torch.arange(groups, device=x.device, dtype=torch.long), counts
        )
        offsets = torch.cumsum(counts, dim=0) - counts
        positions = torch.arange(x.shape[0], device=x.device) - torch.repeat_interleave(
            offsets, counts
        )
        grouped_x = torch.zeros(
            (groups, max_tokens, x.shape[1]), dtype=x.dtype, device=x.device
        )
        grouped_x[group_index, positions] = x.index_select(0, order)

        grouped_output = fp8_grouped_ffn(
            grouped_x,
            active_ids,
            counts,
            layer_weights.gate_up,
            layer_weights.down,
            layer_weights.gate_up_scale,
            layer_weights.down_scale,
        )
        sorted_output = grouped_output[group_index, positions]
        output = torch.empty(
            x.shape, dtype=torch.bfloat16, device=x.device
        )
        output[order] = sorted_output
        return output


# Convenient object for ``--compute-kernel kernels.fp8_grouped_gemm:kernel``.
kernel = FP8GroupedExpertKernel()
