"""Expert FFN compute primitives shared by the server and correctness tests.

The production fp8 grouped-GEMM is deliberately a dependency-injection point.
Base PyTorch/ROCm does not implement the required fp8 batched GEMM path, so the
default kernel dequantizes selected resident weights and uses bf16 ``torch.bmm``.
It is a correctness fallback, not the expected serving kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ExpertLayerWeights:
    """One node's normalized expert weights for one transformer layer.

    ``gate_up`` is ``[E_local, hidden, 2 * intermediate]`` and ``down`` is
    ``[E_local, intermediate, hidden]``.  For statically quantized fp8,
    ``gate_up_scale`` has shape ``[E_local, 2]`` (gate and up independently)
    and ``down_scale`` has shape ``[E_local]``.  A missing scale means one.
    """

    expert_start: int
    gate_up: torch.Tensor
    down: torch.Tensor
    gate_up_scale: torch.Tensor | None = None
    down_scale: torch.Tensor | None = None

    @property
    def num_experts(self) -> int:
        return self.gate_up.shape[0]

    @property
    def expert_stop(self) -> int:
        return self.expert_start + self.num_experts

    def validate(self) -> None:
        if self.gate_up.ndim != 3 or self.down.ndim != 3:
            raise ValueError("gate_up and down must both be rank-3 tensors")
        experts, hidden, twice_intermediate = self.gate_up.shape
        if twice_intermediate % 2:
            raise ValueError("gate_up's last dimension must be even")
        intermediate = twice_intermediate // 2
        if self.down.shape != (experts, intermediate, hidden):
            raise ValueError(
                "down must have shape [local_experts, intermediate, hidden]; "
                f"got {tuple(self.down.shape)}"
            )
        if self.gate_up_scale is not None and self.gate_up_scale.shape != (experts, 2):
            raise ValueError("gate_up_scale must have shape [local_experts, 2]")
        if self.down_scale is not None and self.down_scale.shape != (experts,):
            raise ValueError("down_scale must have shape [local_experts]")


class GroupedExpertKernel(Protocol):
    """Pluggable unweighted expert kernel.

    Implementations consume assignment rows ``x[A, H]`` and zero-based local
    expert IDs ``local_expert_ids[A]``.  They must return one unweighted
    ``[A, H]`` result in the original assignment order.  The implementation is
    responsible for applying static scales stored in ``layer_weights``.

    The Triton implementation in ``kernels.fp8_grouped_gemm`` consumes fp8
    weights directly.  Routing weights and the final token reduction remain in
    :func:`grouped_expert_ffn` so transport and kernels cannot disagree about
    combine semantics.
    """

    def __call__(
        self,
        x: torch.Tensor,
        local_expert_ids: torch.Tensor,
        layer_weights: ExpertLayerWeights,
    ) -> torch.Tensor: ...


def _scaled_gate_up(
    selected: torch.Tensor,
    scales: torch.Tensor | None,
) -> torch.Tensor:
    gate, up = selected.chunk(2, dim=-1)
    gate = gate.to(torch.bfloat16)
    up = up.to(torch.bfloat16)
    if scales is not None:
        scales = scales.to(device=selected.device, dtype=torch.bfloat16)
        gate = gate * scales[:, 0, None, None]
        up = up * scales[:, 1, None, None]
    return torch.cat((gate, up), dim=-1)


def _scaled_down(
    selected: torch.Tensor,
    scales: torch.Tensor | None,
) -> torch.Tensor:
    selected = selected.to(torch.bfloat16)
    if scales is not None:
        selected = selected * scales.to(
            device=selected.device, dtype=torch.bfloat16
        )[:, None, None]
    return selected


@torch.inference_mode()
def bf16_grouped_bmm(
    x: torch.Tensor,
    local_expert_ids: torch.Tensor,
    layer_weights: ExpertLayerWeights,
) -> torch.Tensor:
    """Correctness kernel using padded expert groups and two bf16 bmm calls.

    This intentionally never calls fp8 ``bmm``/``baddbmm``.  If weights are
    resident in fp8, only active experts are explicitly dequantized to bf16.
    Group padding and conversion make this too slow for production serving.
    """

    if x.ndim != 2 or local_expert_ids.ndim != 1:
        raise ValueError("kernel inputs must be x[A, H] and local_expert_ids[A]")
    if x.shape[0] != local_expert_ids.shape[0]:
        raise ValueError("x and local_expert_ids assignment counts differ")
    if x.shape[0] == 0:
        return torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)

    order = torch.argsort(local_expert_ids)
    sorted_ids = local_expert_ids.index_select(0, order)
    active_ids, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    if int(active_ids[0]) < 0 or int(active_ids[-1]) >= layer_weights.num_experts:
        raise IndexError("local expert ID is outside the resident shard")

    group_count = active_ids.numel()
    max_tokens = int(counts.max().item())
    group_index = torch.repeat_interleave(
        torch.arange(group_count, device=x.device, dtype=torch.long), counts
    )
    offsets = torch.cumsum(counts, dim=0) - counts
    position = torch.arange(x.shape[0], device=x.device) - torch.repeat_interleave(
        offsets, counts
    )

    grouped_x = torch.zeros(
        (group_count, max_tokens, x.shape[1]),
        dtype=torch.bfloat16,
        device=x.device,
    )
    grouped_x[group_index, position] = x.index_select(0, order).to(torch.bfloat16)

    selected_gate_up = layer_weights.gate_up.index_select(0, active_ids)
    gate_up_scales = (
        None
        if layer_weights.gate_up_scale is None
        else layer_weights.gate_up_scale.index_select(0, active_ids)
    )
    gate_up = torch.bmm(grouped_x, _scaled_gate_up(selected_gate_up, gate_up_scales))
    gate, up = gate_up.chunk(2, dim=-1)
    intermediate = F.silu(gate) * up

    selected_down = layer_weights.down.index_select(0, active_ids)
    down_scales = (
        None
        if layer_weights.down_scale is None
        else layer_weights.down_scale.index_select(0, active_ids)
    )
    grouped_output = torch.bmm(intermediate, _scaled_down(selected_down, down_scales))
    sorted_output = grouped_output[group_index, position]
    output = torch.empty_like(sorted_output)
    output[order] = sorted_output
    return output.to(torch.bfloat16)


@torch.inference_mode()
def triton_fp8_grouped(
    x: torch.Tensor,
    local_expert_ids: torch.Tensor,
    layer_weights: ExpertLayerWeights,
) -> torch.Tensor:
    """Lazy, CLI-friendly entry point for the Triton grouped expert kernel.

    Triton is imported only when this implementation is selected, leaving the
    default bf16 reference usable in environments without Triton or a GPU.
    """

    from kernels.fp8_grouped_gemm import kernel

    return kernel(x, local_expert_ids, layer_weights)


@torch.inference_mode()
def grouped_expert_ffn(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    layer_weights: ExpertLayerWeights,
    *,
    kernel: GroupedExpertKernel | None = None,
) -> torch.Tensor:
    """Run this node's grouped gate/up -> SiLU -> down expert contribution.

    Args:
        x: Hidden states with shape ``[T, hidden]``.
        expert_ids: Global routed expert IDs with shape ``[T, k]``.
        weights: Router weights with shape ``[T, k]``.
        layer_weights: This node's contiguous resident expert shard.
        kernel: Optional fp8 grouped-GEMM implementation.  It receives only
            assignments for local experts and returns unweighted assignment
            outputs.  The default is the bf16 ``torch.bmm`` reference above.

    Returns:
        The combined local partial output ``[T, hidden]``.  Routes owned by
        another node contribute zero; summing all four node results therefore
        reconstructs the sparse expert output.
    """

    layer_weights.validate()
    if x.ndim != 2:
        raise ValueError("x must have shape [tokens, hidden]")
    if expert_ids.ndim != 2 or expert_ids.shape != weights.shape:
        raise ValueError("expert_ids and weights must have the same [tokens, k] shape")
    if expert_ids.shape[0] != x.shape[0]:
        raise ValueError("routing and hidden-state token counts differ")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert_ids must be int32 or int64")
    if layer_weights.gate_up.shape[1] != x.shape[1]:
        raise ValueError("hidden size does not match resident weights")

    local_mask = (expert_ids >= layer_weights.expert_start) & (
        expert_ids < layer_weights.expert_stop
    )
    token_indices, route_slots = torch.nonzero(local_mask, as_tuple=True)
    partial = torch.zeros_like(x)
    if token_indices.numel() == 0:
        return partial

    assignment_x = x.index_select(0, token_indices)
    local_ids = (
        expert_ids[token_indices, route_slots] - layer_weights.expert_start
    ).to(torch.long)
    implementation = bf16_grouped_bmm if kernel is None else kernel
    assignment_output = implementation(assignment_x, local_ids, layer_weights)
    if assignment_output.shape != assignment_x.shape:
        raise ValueError(
            "grouped expert kernel returned "
            f"{tuple(assignment_output.shape)}, expected {tuple(assignment_x.shape)}"
        )
    assignment_output = assignment_output.to(dtype=x.dtype)
    route_weights = weights[token_indices, route_slots].to(assignment_output.dtype)
    partial.index_add_(0, token_indices, assignment_output * route_weights[:, None])
    return partial
