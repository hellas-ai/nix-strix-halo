#!/usr/bin/env python3
"""Numerical smoke test for the gfx1151 Triton grouped expert kernel."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch


SERVER_DIR = Path(__file__).resolve().parent.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from compute import ExpertLayerWeights, bf16_grouped_bmm  # noqa: E402
from kernels.fp8_grouped_gemm import FP8GroupedExpertKernel  # noqa: E402


def _quantize_gate_up(
    value: torch.Tensor, fp8_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    gate, up = value.float().chunk(2, dim=-1)
    maximum = torch.finfo(fp8_dtype).max
    gate_scale = gate.abs().amax(dim=(1, 2)).clamp_min(1.0e-12) / maximum
    up_scale = up.abs().amax(dim=(1, 2)).clamp_min(1.0e-12) / maximum
    gate_q = (gate / gate_scale[:, None, None]).clamp(-maximum, maximum)
    up_q = (up / up_scale[:, None, None]).clamp(-maximum, maximum)
    return (
        torch.cat((gate_q.to(fp8_dtype), up_q.to(fp8_dtype)), dim=-1),
        torch.stack((gate_scale, up_scale), dim=1),
    )


def _quantize_down(
    value: torch.Tensor, fp8_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    value = value.float()
    maximum = torch.finfo(fp8_dtype).max
    scale = value.abs().amax(dim=(1, 2)).clamp_min(1.0e-12) / maximum
    quantized = (value / scale[:, None, None]).clamp(-maximum, maximum)
    return quantized.to(fp8_dtype), scale


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    difference = torch.linalg.vector_norm(actual.float() - expected.float())
    denominator = torch.linalg.vector_norm(expected.float()).clamp_min(1.0e-12)
    return float((difference / denominator).item())


def _run_case(
    name: str,
    x: torch.Tensor,
    local_ids: torch.Tensor,
    layer: ExpertLayerWeights,
    tolerance: float,
) -> None:
    expected = bf16_grouped_bmm(x, local_ids, layer)
    actual = FP8GroupedExpertKernel()(x, local_ids, layer)
    torch.cuda.synchronize(x.device)
    if actual.dtype != torch.bfloat16 or actual.shape != expected.shape:
        raise AssertionError(
            f"{name} returned {actual.dtype} {tuple(actual.shape)}, expected "
            f"bfloat16 {tuple(expected.shape)}"
        )
    relative_error = _relative_l2(actual, expected)
    max_absolute_error = float((actual.float() - expected.float()).abs().max().item())
    print(
        f"{name}: relative_l2={relative_error:.6f} "
        f"max_abs={max_absolute_error:.6f}"
    )
    if not math.isfinite(relative_error) or relative_error > tolerance:
        raise AssertionError(
            f"{name} relative L2 error {relative_error:.6f} exceeds {tolerance:.6f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--relative-tolerance",
        type=float,
        default=0.08,
        help="relative L2 tolerance appropriate for an fp8 weight path",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.relative_tolerance <= 0.0:
        raise ValueError("--relative-tolerance must be positive")
    if not torch.cuda.is_available() or torch.version.hip is None:
        print("SKIP: this test requires a visible ROCm GPU")
        return 0

    fp8_dtype = getattr(torch, "float8_e4m3fnuz", None)
    if fp8_dtype is None:
        raise RuntimeError("ROCm test requires torch.float8_e4m3fnuz")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    properties = torch.cuda.get_device_properties(device)
    architecture = getattr(properties, "gcnArchName", "unknown")
    print(f"device={properties.name} architecture={architecture} dtype={fp8_dtype}")

    generator = torch.Generator(device=device)
    generator.manual_seed(20260722)
    experts, hidden, intermediate = 5, 80, 48
    gate_up_source = torch.randn(
        (experts, hidden, 2 * intermediate),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ) * 0.08
    down_source = torch.randn(
        (experts, intermediate, hidden),
        generator=generator,
        device=device,
        dtype=torch.float32,
    ) * 0.08
    gate_up, gate_up_scale = _quantize_gate_up(gate_up_source, fp8_dtype)
    down, down_scale = _quantize_down(down_source, fp8_dtype)
    layer = ExpertLayerWeights(
        expert_start=0,
        gate_up=gate_up,
        down=down,
        gate_up_scale=gate_up_scale,
        down_scale=down_scale,
    )

    # Unsorted, uneven groups exercise packing, padding, active-expert lookup,
    # both tail masks (H=80, I=48), and restoration of assignment order.
    local_ids = torch.tensor(
        [4, 1, 3, 4, 3, 4, 1, 4, 3, 4, 3],
        dtype=torch.long,
        device=device,
    )
    x_bf16 = (
        torch.randn(
            (local_ids.numel(), hidden),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        * 0.25
    ).to(torch.bfloat16)
    _run_case("bf16 activations", x_bf16, local_ids, layer, args.relative_tolerance)

    # FP8 activations carry no separate dynamic scale in the server interface;
    # both implementations consume the values represented by the tensor.
    x_fp8 = x_bf16.to(fp8_dtype)
    _run_case("fp8 activations", x_fp8, local_ids, layer, args.relative_tolerance)
    print("PASS: Triton grouped expert output matches the bf16 torch.bmm reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
