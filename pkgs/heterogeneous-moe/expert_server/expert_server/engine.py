"""Device-resident expert shard and forward execution engine."""

from __future__ import annotations

import torch

from .kernels import GroupedExpertKernel, LayerExpertWeights
from .protocol import ForwardRequest, LoadWeightsRequest


class ExpertShardEngine:
    """Own and execute a contiguous expert range across all model layers."""

    def __init__(
        self,
        *,
        experts_start: int,
        experts_count: int,
        hidden: int,
        intermediate: int,
        layers: int,
        storage_dtype: str,
        device: torch.device,
        kernel: GroupedExpertKernel,
    ) -> None:
        self.experts_start = experts_start
        self.experts_count = experts_count
        self.hidden = hidden
        self.intermediate = intermediate
        self.layers = layers
        self.storage_dtype = storage_dtype
        self.device = device
        self.kernel = kernel
        self._weights: dict[int, LayerExpertWeights] = {}

    def load_weights(self, request: LoadWeightsRequest) -> None:
        """Validate, stage, and install one layer's weight shard."""

        if request.dtype != self.storage_dtype:
            raise ValueError(
                f"weight dtype {request.dtype!r} does not match server dtype "
                f"{self.storage_dtype!r}"
            )
        if request.experts_start != self.experts_start:
            raise ValueError(
                f"shard begins at expert {request.experts_start}; server owns "
                f"expert {self.experts_start}"
            )
        self._validate_layer(request.layer_idx)
        expected_gate_up = (
            self.experts_count,
            2 * self.intermediate,
            self.hidden,
        )
        expected_down = (
            self.experts_count,
            self.hidden,
            self.intermediate,
        )
        if tuple(request.gate_up.shape) != expected_gate_up:
            raise ValueError(
                f"gate_up shape {tuple(request.gate_up.shape)} != {expected_gate_up}"
            )
        if tuple(request.down.shape) != expected_down:
            raise ValueError(
                f"down shape {tuple(request.down.shape)} != {expected_down}"
            )

        target_dtype = _storage_torch_dtype(self.storage_dtype)
        self._weights[request.layer_idx] = LayerExpertWeights(
            experts_start=self.experts_start,
            gate_up=_copy_to_device(request.gate_up, self.device, target_dtype),
            down=_copy_to_device(request.down, self.device, target_dtype),
            storage_dtype=self.storage_dtype,
            gate_up_scale=_copy_optional_to_device(
                request.gate_up_scale, self.device
            ),
            down_scale=_copy_optional_to_device(request.down_scale, self.device),
        )
        torch.cuda.current_stream(self.device).synchronize()

    def forward(self, request: ForwardRequest) -> torch.Tensor:
        """Compute the local experts' combined partial output."""

        self._validate_layer(request.layer_idx)
        weights = self._weights.get(request.layer_idx)
        if weights is None:
            raise RuntimeError(f"layer {request.layer_idx} has no loaded weights")
        self._validate_forward_shapes(request)

        x = _copy_to_device(request.x, self.device)
        topk_ids = _copy_to_device(request.topk_ids, self.device, torch.long)
        topk_weights = _copy_to_device(
            request.topk_weights, self.device, x.dtype
        )
        with torch.inference_mode():
            output = self.kernel.forward(x, topk_ids, topk_weights, weights)
        return _copy_to_pinned_host(output)

    def _validate_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.layers:
            raise ValueError(
                f"layer {layer_idx} is outside configured range [0, {self.layers})"
            )

    def _validate_forward_shapes(self, request: ForwardRequest) -> None:
        if request.x.ndim != 2 or request.x.shape[1] != self.hidden:
            raise ValueError(
                f"x must have shape [tokens, {self.hidden}], got "
                f"{tuple(request.x.shape)}"
            )
        if request.topk_ids.shape != request.topk_weights.shape:
            raise ValueError("topk_ids and topk_weights must have identical shapes")
        if request.topk_ids.ndim != 2:
            raise ValueError("topk tensors must have shape [tokens, top_k]")
        if request.topk_ids.shape[0] != request.x.shape[0]:
            raise ValueError("x and topk tensors must have the same token count")


def _storage_torch_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp8":
        dtype = getattr(torch, "float8_e4m3fnuz", None)
        if dtype is None:
            raise RuntimeError("this PyTorch build does not expose float8_e4m3fnuz")
        return dtype
    raise ValueError(f"unsupported storage dtype: {name!r}")


def _copy_optional_to_device(
    tensor: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    if tensor is None:
        return None
    return _copy_to_device(tensor, device)


def _copy_to_device(
    tensor: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Stage a CPU tensor through pinned unified host memory to the iGPU."""

    source = tensor.detach().contiguous()
    if source.device.type == "cpu" and not source.is_pinned():
        source = source.pin_memory()
    return source.to(device=device, dtype=dtype, non_blocking=True)


def _copy_to_pinned_host(tensor: torch.Tensor) -> torch.Tensor:
    host = torch.empty_like(tensor, device="cpu", pin_memory=True)
    host.copy_(tensor, non_blocking=True)
    torch.cuda.current_stream(tensor.device).synchronize()
    return host

