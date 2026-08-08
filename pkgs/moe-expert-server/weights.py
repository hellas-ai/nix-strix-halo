"""Resident expert-shard loading and static fp8 conversion."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from compute import ExpertLayerWeights


def fp8_dtype() -> tuple[torch.dtype | None, str]:
    """Prefer ROCm's FNUZ E4M3 encoding, then the OCP E4M3 encoding."""

    for attribute in ("float8_e4m3fnuz", "float8_e4m3fn"):
        candidate = getattr(torch, attribute, None)
        if candidate is not None:
            return candidate, attribute
    return None, "unavailable"


def resolve_storage_dtype(requested: str) -> tuple[torch.dtype, str, bool]:
    """Mirror the microbenchmark's fp8 preference and bf16 fallback."""

    if requested == "bf16":
        return torch.bfloat16, "bfloat16", False
    dtype, name = fp8_dtype()
    if dtype is None:
        if requested == "fp8_e4m3":
            print(
                "WARNING: this PyTorch build exposes no E4M3 fp8 dtype; "
                "falling back to bfloat16 resident weights.",
                file=sys.stderr,
            )
        return torch.bfloat16, "bfloat16 (fp8 dtype fallback)", True
    return dtype, name, False


def expected_resident_bytes(
    *, layers: int, local_experts: int, hidden: int, intermediate: int, dtype: torch.dtype
) -> int:
    return layers * local_experts * 3 * hidden * intermediate * dtype.itemsize


def check_device_budget(required: int, device: torch.device) -> None:
    if device.type != "cuda":
        return
    free, _ = torch.cuda.mem_get_info(device)
    budget = int(free * 0.90)
    if required > budget:
        raise RuntimeError(
            f"resident shard needs about {required / 2**30:.1f} GiB, exceeding "
            f"the 90% budget ({budget / 2**30:.1f} GiB from "
            f"{free / 2**30:.1f} GiB free). The bf16 fallback cannot silently "
            "drop experts in a serving process; use a working fp8 runtime or a "
            "smaller explicit test configuration."
        )


def _unit_scales(experts: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.ones((experts, 2), dtype=torch.float32, device=device),
        torch.ones(experts, dtype=torch.float32, device=device),
    )


def _quantize_gate_up(
    value: torch.Tensor, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    value = value.to(device=device, dtype=torch.float32)
    gate, up = value.chunk(2, dim=-1)
    maximum = torch.finfo(dtype).max
    gate_scale = gate.abs().amax(dim=(1, 2)).clamp_min(1.0e-12) / maximum
    up_scale = up.abs().amax(dim=(1, 2)).clamp_min(1.0e-12) / maximum
    gate_q = (gate / gate_scale[:, None, None]).clamp(-maximum, maximum).to(dtype)
    up_q = (up / up_scale[:, None, None]).clamp(-maximum, maximum).to(dtype)
    return torch.cat((gate_q, up_q), dim=-1), torch.stack((gate_scale, up_scale), dim=1)


def _quantize_down(
    value: torch.Tensor, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    value = value.to(device=device, dtype=torch.float32)
    maximum = torch.finfo(dtype).max
    scale = value.abs().amax(dim=(1, 2)).clamp_min(1.0e-12) / maximum
    quantized = (value / scale[:, None, None]).clamp(-maximum, maximum).to(dtype)
    return quantized, scale


def _dequantize_gate_up(value: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    gate, up = value.chunk(2, dim=-1)
    gate = gate.to(torch.bfloat16)
    up = up.to(torch.bfloat16)
    if scale is not None:
        scale = scale.to(device=value.device, dtype=torch.bfloat16)
        gate = gate * scale[:, 0, None, None]
        up = up * scale[:, 1, None, None]
    return torch.cat((gate, up), dim=-1)


def _dequantize_down(value: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    value = value.to(torch.bfloat16)
    if scale is not None:
        value = value * scale.to(device=value.device, dtype=torch.bfloat16)[:, None, None]
    return value


def _slice_shard(
    value: torch.Tensor,
    *,
    expert_start: int,
    local_experts: int,
    total_experts: int,
    name: str,
) -> torch.Tensor:
    if value.shape[0] == local_experts:
        return value
    if value.shape[0] == total_experts:
        return value.narrow(0, expert_start, local_experts)
    raise ValueError(
        f"{name} has {value.shape[0]} experts; expected either local "
        f"{local_experts} or global {total_experts}"
    )


def load_layer_file(
    path: Path,
    *,
    expert_start: int,
    local_experts: int,
    total_experts: int,
    storage_dtype: torch.dtype,
    device: torch.device,
) -> ExpertLayerWeights:
    """Load one normalized ``layer_NNN.pt`` file, slicing a global file if needed."""

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "gate_up" not in payload or "down" not in payload:
        raise ValueError(f"{path} must contain a dict with gate_up and down tensors")
    gate_up = _slice_shard(
        payload["gate_up"],
        expert_start=expert_start,
        local_experts=local_experts,
        total_experts=total_experts,
        name="gate_up",
    )
    down = _slice_shard(
        payload["down"],
        expert_start=expert_start,
        local_experts=local_experts,
        total_experts=total_experts,
        name="down",
    )
    gate_up_scale = payload.get("gate_up_scale")
    down_scale = payload.get("down_scale")
    if gate_up_scale is not None:
        gate_up_scale = _slice_shard(
            gate_up_scale,
            expert_start=expert_start,
            local_experts=local_experts,
            total_experts=total_experts,
            name="gate_up_scale",
        )
    if down_scale is not None:
        down_scale = _slice_shard(
            down_scale,
            expert_start=expert_start,
            local_experts=local_experts,
            total_experts=total_experts,
            name="down_scale",
        )

    is_fp8_source = gate_up.dtype.itemsize == 1 and gate_up.dtype.is_floating_point
    is_fp8_target = storage_dtype.itemsize == 1 and storage_dtype.is_floating_point
    if is_fp8_target:
        if is_fp8_source:
            gate_up = gate_up.to(device=device, dtype=storage_dtype)
            down = down.to(device=device, dtype=storage_dtype)
            if gate_up_scale is None or down_scale is None:
                gate_up_scale, down_scale = _unit_scales(local_experts, device)
            else:
                gate_up_scale = gate_up_scale.to(device=device, dtype=torch.float32)
                down_scale = down_scale.to(device=device, dtype=torch.float32)
        else:
            gate_up, gate_up_scale = _quantize_gate_up(gate_up, storage_dtype, device)
            down, down_scale = _quantize_down(down, storage_dtype, device)
    else:
        gate_up = _dequantize_gate_up(gate_up.to(device), gate_up_scale).to(storage_dtype)
        down = _dequantize_down(down.to(device), down_scale).to(storage_dtype)
        gate_up_scale = None
        down_scale = None

    result = ExpertLayerWeights(
        expert_start=expert_start,
        gate_up=gate_up,
        down=down,
        gate_up_scale=gate_up_scale,
        down_scale=down_scale,
    )
    result.validate()
    return result


def make_synthetic_layer(
    *,
    expert_start: int,
    local_experts: int,
    hidden: int,
    intermediate: int,
    storage_dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> ExpertLayerWeights:
    """Deterministic small/test weights; never use this as a model checkpoint."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    gate_up = torch.randn(
        (local_experts, hidden, 2 * intermediate),
        dtype=torch.float32,
        generator=generator,
    ) / hidden**0.5
    down = torch.randn(
        (local_experts, intermediate, hidden),
        dtype=torch.float32,
        generator=generator,
    ) / intermediate**0.5
    if storage_dtype.itemsize == 1 and storage_dtype.is_floating_point:
        gate_up, gate_up_scale = _quantize_gate_up(gate_up, storage_dtype, device)
        down, down_scale = _quantize_down(down, storage_dtype, device)
    else:
        gate_up = gate_up.to(device=device, dtype=storage_dtype)
        down = down.to(device=device, dtype=storage_dtype)
        gate_up_scale = None
        down_scale = None
    return ExpertLayerWeights(
        expert_start=expert_start,
        gate_up=gate_up,
        down=down,
        gate_up_scale=gate_up_scale,
        down_scale=down_scale,
    )
