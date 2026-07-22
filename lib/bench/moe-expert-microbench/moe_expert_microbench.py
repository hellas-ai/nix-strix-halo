#!/usr/bin/env python3
"""Measure the per-node MoE expert-weight-read ceiling on a ROCm GPU.

This is deliberately not a full model.  It allocates a distinct local expert
shard for every layer, executes the gate/up/SiLU/down FFN path, and times the
resulting logical expert-weight traffic.  Attention, routing, collectives, KV
cache traffic, residuals, and normalization are excluded so the result is an
optimistic memory-bandwidth roofline for expert execution.

The intended target is the gfx1151 Radeon 8060S iGPU in a Strix Halo node.
PyTorch calls the ROCm device API ``cuda``, so ``cuda:0`` is normal here.
"""

from __future__ import annotations

import argparse
import gc
import math
import statistics
import sys
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F


TOTAL_MODEL_EXPERTS = 192
TOP_K = 8
REFERENCE_LPDDR5X_GB_S = 190.0


@dataclass
class LayerWeights:
    """The three logical FFN projections for one layer.

    Gate and up are stored next to one another so one batched GEMM reads both;
    down remains separate.  Their logical byte count is still 3 * H * I per
    expert.  Every layer receives unique storage to defeat cross-layer cache
    reuse and model the real 80-layer resident working set.
    """

    gate_up: torch.Tensor  # [local_experts, hidden, 2 * intermediate]
    down: torch.Tensor  # [local_experts, intermediate, hidden]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, default=48, help="experts in this node's shard")
    active = parser.add_mutually_exclusive_group()
    active.add_argument("--active", type=int, help="fixed active local experts per layer")
    active.add_argument(
        "--auto-active",
        action="store_true",
        help="derive active experts from occupancy (the default)",
    )
    parser.add_argument("--layers", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=1536)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64],
        metavar="B",
    )
    parser.add_argument(
        "--dtype",
        choices=("fp8_e4m3", "int8", "bf16"),
        default="fp8_e4m3",
        help="resident weight dtype",
    )
    parser.add_argument("--iters", type=int, default=7, help="timed iterations per batch size")
    parser.add_argument("--device", default="cuda:0", help="ROCm device, normally cuda:0")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    positive = {
        "experts": args.experts,
        "layers": args.layers,
        "hidden": args.hidden,
        "intermediate": args.intermediate,
        "iters": args.iters,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.experts > TOTAL_MODEL_EXPERTS:
        raise ValueError(f"--experts cannot exceed the model's {TOTAL_MODEL_EXPERTS} experts")
    if args.active is not None and not 1 <= args.active <= args.experts:
        raise ValueError("--active must be between 1 and --experts")
    if not args.batch_sizes or any(batch <= 0 for batch in args.batch_sizes):
        raise ValueError("--batch-sizes must contain positive integers")


def fp8_dtype() -> tuple[torch.dtype | None, str]:
    # ROCm commonly uses the FNUZ E4M3 encoding.  Prefer it when this PyTorch
    # build exposes it, then try the OCP E4M3 encoding.
    for attribute in ("float8_e4m3fnuz", "float8_e4m3fn"):
        candidate = getattr(torch, attribute, None)
        if candidate is not None:
            return candidate, attribute
    return None, "unavailable"


def resolve_storage_dtype(requested: str) -> tuple[torch.dtype, str, bool]:
    """Return dtype, display name, and whether fp8 already fell back."""

    if requested == "bf16":
        return torch.bfloat16, "bfloat16", False
    if requested == "int8":
        return torch.int8, "int8", False

    dtype, name = fp8_dtype()
    if dtype is None:
        print(
            "WARNING: this PyTorch build exposes no E4M3 fp8 dtype; "
            "falling back to bfloat16 weights.",
            file=sys.stderr,
        )
        return torch.bfloat16, "bfloat16 (fp8 dtype fallback)", True
    return dtype, name, False


@torch.inference_mode()
def probe_batched_gemm(dtype: torch.dtype, device: torch.device) -> tuple[bool, str | None]:
    """Probe the exact batched GEMM/activation path before allocating the model."""

    try:
        # Multiples chosen to exercise the same GEMM family without a large allocation.
        x = torch.ones((2, 2, 64), dtype=dtype, device=device)
        gate_up = torch.zeros((2, 64, 64), dtype=dtype, device=device)
        down = torch.zeros((2, 32, 64), dtype=dtype, device=device)
        projected = torch.bmm(x, gate_up)
        gate, up = projected.to(torch.bfloat16).chunk(2, dim=-1)
        intermediate = (F.silu(gate) * up).to(dtype)
        torch.bmm(intermediate, down)
        torch.cuda.synchronize(device)
        return True, None
    except (RuntimeError, TypeError, NotImplementedError) as error:
        torch.cuda.synchronize(device)
        return False, str(error).splitlines()[0]


def bytes_per_expert_all_layers(args: argparse.Namespace, element_size: int) -> int:
    return args.layers * 3 * args.hidden * args.intermediate * element_size


def fit_fallback_experts(
    args: argparse.Namespace,
    dtype: torch.dtype,
    device: torch.device,
    fp8_fell_back: bool,
) -> int:
    """Keep an automatic fp8->bf16 fallback from blindly OOMing a 128 GiB APU."""

    required_per_expert = bytes_per_expert_all_layers(args, dtype.itemsize)
    free_bytes, _ = torch.cuda.mem_get_info(device)
    # Leave room for activations, the HIP context, and allocator fragmentation.
    budget = int(free_bytes * 0.85)
    required = args.experts * required_per_expert
    if required <= budget:
        return args.experts

    maximum = budget // required_per_expert
    if fp8_fell_back and maximum >= 1:
        print(
            "WARNING: bfloat16 fallback would require "
            f"{required / 2**30:.1f} GiB for {args.experts} experts, but only "
            f"{free_bytes / 2**30:.1f} GiB is currently free. Reducing the "
            f"fallback shard to {maximum} experts; rerun with a gfx1151 fp8-capable "
            "PyTorch build for the intended 48-expert measurement.",
            file=sys.stderr,
        )
        return int(maximum)

    raise RuntimeError(
        f"resident weights require {required / 2**30:.1f} GiB, exceeding the safe "
        f"85% budget of {budget / 2**30:.1f} GiB from {free_bytes / 2**30:.1f} GiB "
        "free; reduce --experts/--layers or use fp8/int8"
    )


def allocate_weights(
    *,
    layers: int,
    experts: int,
    hidden: int,
    intermediate: int,
    dtype: torch.dtype,
    device: torch.device,
) -> list[LayerWeights]:
    """Allocate and touch the complete layer-by-layer shard in device memory."""

    weights: list[LayerWeights] = []
    try:
        for _ in range(layers):
            # Zero is intentional: values and static quantization scale do not
            # alter GEMM traffic, while touching every page commits the APU's
            # unified LPDDR5X allocation before timing begins.  For fp8/int8,
            # zero with implicit scale 1 is a valid per-tensor static encoding.
            weights.append(
                LayerWeights(
                    gate_up=torch.zeros(
                        (experts, hidden, 2 * intermediate), dtype=dtype, device=device
                    ),
                    down=torch.zeros(
                        (experts, intermediate, hidden), dtype=dtype, device=device
                    ),
                )
            )
        torch.cuda.synchronize(device)
        return weights
    except torch.OutOfMemoryError as error:
        weights.clear()
        gc.collect()
        torch.cuda.empty_cache()
        raise RuntimeError(
            "device allocation failed while materializing the resident expert shard; "
            "reduce --experts/--layers or free unified memory"
        ) from error


def statistically_active_local_experts(batch: int, local_experts: int) -> int:
    # With B tokens, top-8 routing makes B*8 independent draws from E=192
    # experts.  One expert is touched with probability
    #
    #     1 - (1 - 1/E) ** (B*8)
    #
    # so a local N-expert shard has expected active count N times that
    # probability.  Round to a runnable integer and keep at least one.
    occupancy = 1.0 - (1.0 - 1.0 / TOTAL_MODEL_EXPERTS) ** (batch * TOP_K)
    return min(local_experts, max(1, round(local_experts * occupancy)))


def local_assignment_shape(batch: int, active_experts: int, local_experts: int) -> tuple[int, int]:
    """Return expected local assignments and padded tokens per expert group."""

    expected = batch * TOP_K * local_experts / TOTAL_MODEL_EXPERTS
    assignments = max(active_experts, round(expected))
    tokens_per_expert = math.ceil(assignments / active_experts)
    return assignments, tokens_per_expert


@torch.inference_mode()
def expert_forward(
    weights: list[LayerWeights],
    x: torch.Tensor,
    active_experts: int,
    storage_dtype: torch.dtype,
    native_quantized_bmm: bool,
) -> torch.Tensor:
    """Execute one full-model expert path using batched grouped GEMMs.

    The leading expert dimension is the GEMM group.  Slicing ``[:active]`` is
    a view, not advanced indexing, so selected weights are not copied before
    the GEMM.  Each gate/up and down tensor is therefore logically read once.
    """

    for layer in weights:
        gate_up_weight = layer.gate_up[:active_experts]
        down_weight = layer.down[:active_experts]

        if storage_dtype == torch.int8 and not native_quantized_bmm:
            # Base PyTorch/ROCm does not always expose an int8 batched GEMM.
            # This explicit weight-only fallback remains runnable and retains
            # int8 resident storage, but its conversion traffic means the
            # reported logical int8 GB/s is not a pure hardware roofline.
            gate_up_weight = gate_up_weight.to(torch.bfloat16)
            down_weight = down_weight.to(torch.bfloat16)

        gate_up = torch.bmm(x, gate_up_weight)
        gate, up = gate_up.to(torch.bfloat16).chunk(2, dim=-1)
        intermediate = F.silu(gate) * up

        if native_quantized_bmm and storage_dtype != torch.bfloat16:
            intermediate = intermediate.to(storage_dtype)
        x = torch.bmm(intermediate, down_weight)

    return x


def print_table(rows: list[list[str]]) -> None:
    headers = [
        "B",
        "active",
        "assign",
        "padded",
        "weight GB",
        "step ms",
        "GB/s",
        "agg tok/s",
        "user tok/s",
        "190GB/s ms",
    ]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))]
    print("  ".join(header.rjust(widths[i]) for i, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.rjust(widths[i]) for i, value in enumerate(row)))


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("error: PyTorch reports no ROCm/CUDA device", file=sys.stderr)
        return 2
    if torch.version.hip is None:
        print("error: this benchmark requires a PyTorch ROCm build (torch.version.hip is unset)", file=sys.stderr)
        return 2

    device = torch.device(args.device)
    if device.type != "cuda":
        print("error: --device must name a ROCm CUDA device, for example cuda:0", file=sys.stderr)
        return 2
    torch.cuda.set_device(device)

    storage_dtype, dtype_name, fp8_fell_back = resolve_storage_dtype(args.dtype)
    native_bmm, probe_error = probe_batched_gemm(storage_dtype, device)
    if not native_bmm and args.dtype == "fp8_e4m3" and storage_dtype != torch.bfloat16:
        print(
            f"WARNING: E4M3 exists but its ROCm batched GEMM is unsupported ({probe_error}); "
            "falling back to bfloat16 weights.",
            file=sys.stderr,
        )
        storage_dtype = torch.bfloat16
        dtype_name = "bfloat16 (fp8 GEMM fallback)"
        fp8_fell_back = True
        native_bmm, probe_error = probe_batched_gemm(storage_dtype, device)

    if not native_bmm and storage_dtype == torch.bfloat16:
        print(f"error: bfloat16 batched GEMM probe failed: {probe_error}", file=sys.stderr)
        return 2

    if storage_dtype == torch.int8 and not native_bmm:
        print(
            f"WARNING: native int8 batched GEMM is unavailable ({probe_error}); using "
            "int8 resident weights with measured on-the-fly bfloat16 conversion.",
            file=sys.stderr,
        )

    try:
        allocated_experts = fit_fallback_experts(args, storage_dtype, device, fp8_fell_back)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.active is not None and args.active > allocated_experts:
        print(
            f"error: --active={args.active} exceeds the {allocated_experts} experts that fit",
            file=sys.stderr,
        )
        return 2

    element_size = storage_dtype.itemsize
    resident_bytes = allocated_experts * bytes_per_expert_all_layers(args, element_size)
    print("MoE expert-weight-read microbenchmark (not a full model)")
    print(f"torch={torch.__version__} hip={torch.version.hip} device={torch.cuda.get_device_name(device)}")
    print(
        f"layers={args.layers} shard_experts={allocated_experts} hidden={args.hidden} "
        f"intermediate={args.intermediate} dtype={dtype_name}"
    )
    print(
        f"resident expert weights={resident_bytes / 2**30:.2f} GiB; "
        "logical traffic counts gate+up+down once per active expert/layer"
    )
    if storage_dtype == torch.int8 and not native_bmm:
        print("execution=int8 storage + bf16 dequantization (GB/s includes uncounted conversion traffic)")
    else:
        print("execution=native batched grouped GEMM")

    try:
        weights = allocate_weights(
            layers=args.layers,
            experts=allocated_experts,
            hidden=args.hidden,
            intermediate=args.intermediate,
            dtype=storage_dtype,
            device=device,
        )
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    warmups = 2
    rows: list[list[str]] = []
    for batch in args.batch_sizes:
        active_experts = (
            args.active
            if args.active is not None
            else statistically_active_local_experts(batch, allocated_experts)
        )
        assignments, tokens_per_expert = local_assignment_shape(
            batch, active_experts, allocated_experts
        )
        padded_assignments = active_experts * tokens_per_expert
        activation_dtype = (
            storage_dtype if native_bmm else torch.bfloat16
        )
        seed = torch.ones(
            (active_experts, tokens_per_expert, args.hidden),
            dtype=activation_dtype,
            device=device,
        )

        for _ in range(warmups):
            expert_forward(weights, seed, active_experts, storage_dtype, native_bmm)
        torch.cuda.synchronize(device)

        samples: list[float] = []
        for _ in range(args.iters):
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            result = expert_forward(weights, seed, active_experts, storage_dtype, native_bmm)
            torch.cuda.synchronize(device)
            samples.append(time.perf_counter() - started)
        del result, seed

        seconds = statistics.median(samples)
        logical_bytes = (
            args.layers * active_experts * 3 * args.hidden * args.intermediate * element_size
        )
        logical_gb = logical_bytes / 1e9
        rows.append(
            [
                str(batch),
                str(active_experts),
                str(assignments),
                str(padded_assignments),
                f"{logical_gb:.3f}",
                f"{seconds * 1e3:.3f}",
                f"{logical_gb / seconds:.1f}",
                f"{batch / seconds:.2f}",
                f"{1.0 / seconds:.2f}",
                f"{logical_gb / REFERENCE_LPDDR5X_GB_S * 1e3:.3f}",
            ]
        )

    print()
    print_table(rows)
    print(
        "\nGB/s is logical resident-weight bytes divided by median wall time; "
        "user tok/s is the optimistic per-user ceiling (1 / full 80-layer step)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
