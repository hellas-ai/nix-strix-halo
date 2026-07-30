"""Expert-compute kernels behind a replaceable grouped-GEMM seam."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LayerExpertWeights:
    """Device-resident weights for one contiguous local expert shard."""

    experts_start: int
    gate_up: torch.Tensor
    down: torch.Tensor
    storage_dtype: str
    gate_up_scale: torch.Tensor | None = None
    down_scale: torch.Tensor | None = None

    @property
    def experts_count(self) -> int:
        """Return the number of experts represented by the leading axis."""

        return self.gate_up.shape[0]


class GroupedExpertKernel(ABC):
    """Kernel contract for gate/up + SiLU + down expert execution."""

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        weights: LayerExpertWeights,
    ) -> torch.Tensor:
        """Return the router-weighted partial output for locally owned routes."""


class TorchGroupedGemmFallback(GroupedExpertKernel):
    """Correctness-oriented bf16 implementation grouped by expert.

    The routing entries are grouped logically by expert, then ordinary PyTorch
    GEMMs compute each non-empty group. This is not a fused grouped-GEMM kernel.
    It exists to define and exercise the kernel contract with bf16 weights.

    TODO: replace this class with a gfx1151-tuned Triton or hipBLASLt fp8
    grouped-GEMM. PyTorch ``bmm`` lacks the required fp8 path on this stack.
    """

    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        weights: LayerExpertWeights,
    ) -> torch.Tensor:
        if weights.storage_dtype == "fp8":
            raise NotImplementedError(
                "fp8 expert execution requires the TODO Triton/hipBLASLt "
                "grouped-GEMM kernel; torch bmm is not supported here"
            )

        output = torch.zeros_like(x)
        experts_end = weights.experts_start + weights.experts_count
        for global_expert_id in range(weights.experts_start, experts_end):
            route_indices = (topk_ids == global_expert_id).nonzero(as_tuple=False)
            if route_indices.numel() == 0:
                continue

            token_indices = route_indices[:, 0]
            topk_slots = route_indices[:, 1]
            local_expert_id = global_expert_id - weights.experts_start
            expert_input = x.index_select(0, token_indices)

            gate_up = F.linear(expert_input, weights.gate_up[local_expert_id])
            gate, up = gate_up.chunk(2, dim=-1)
            activated = F.silu(gate) * up
            expert_output = F.linear(activated, weights.down[local_expert_id])
            route_weights = topk_weights[token_indices, topk_slots].unsqueeze(-1)
            output.index_add_(0, token_indices, expert_output * route_weights)
        return output

