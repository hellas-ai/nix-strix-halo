#!/usr/bin/env python3
"""Run one resident sparse-expert shard server on a cluster node."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from typing import Callable

import torch
import torch.distributed as dist

from compute import ExpertLayerWeights, GroupedExpertKernel, grouped_expert_ffn
from transport import (
    ExpertTransport,
    RCCLRDMAAllToAllTransport,
    TorchDistributedTransport,
)
from weights import (
    check_device_budget,
    expected_resident_bytes,
    load_layer_file,
    make_synthetic_layer,
    resolve_storage_dtype,
)


class ExpertServer:
    """Transport/compute loop for a single node's expert shard."""

    def __init__(
        self,
        *,
        layers: dict[int, ExpertLayerWeights],
        transport: ExpertTransport,
        device: torch.device,
        kernel: GroupedExpertKernel | None = None,
    ) -> None:
        if not layers:
            raise ValueError("at least one expert layer must be resident")
        self.layers = layers
        self.transport = transport
        self.device = device
        self.kernel = kernel

    @torch.inference_mode()
    def serve(self) -> None:
        while True:
            request = self.transport.recv_request()
            if request is None:
                return
            try:
                try:
                    layer_weights = self.layers[request.layer_id]
                except KeyError as error:
                    raise KeyError(
                        f"request names layer {request.layer_id}, but resident layers are "
                        f"{min(self.layers)}..{max(self.layers)}"
                    ) from error
                x = request.hidden_states.to(
                    device=self.device, dtype=torch.bfloat16, non_blocking=True
                )
                expert_ids = request.topk_ids.to(device=self.device, non_blocking=True)
                router_weights = request.topk_weights.to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                )
                output = grouped_expert_ffn(
                    x,
                    expert_ids,
                    router_weights,
                    layer_weights,
                    kernel=self.kernel,
                )
            except BaseException as error:
                # Never leave peers to enter the reverse collective alone:
                # transports with an error path complete the combine with
                # zero rows and fail every rank through the consensus flag.
                # BaseException is deliberate: AssertionError, KeyboardInterrupt
                # and friends must still drive the consensus before propagating.
                fail_response = getattr(self.transport, "fail_response", None)
                if fail_response is not None:
                    fail_response(request, error)
                raise
            self.transport.send_response(request, output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expert-rank",
        type=int,
        default=int(os.environ.get("EXPERT_RANK", "0")),
        help="expert-shard index, normally 0..3",
    )
    parser.add_argument("--expert-world-size", type=int, default=4)
    parser.add_argument("--num-experts", type=int, default=192)
    parser.add_argument("--experts-per-node", type=int, default=48)
    parser.add_argument("--first-layer", type=int, default=0)
    parser.add_argument("--layers", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=1536)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--storage-dtype",
        choices=("auto", "fp8_e4m3", "bf16"),
        default="auto",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--weights-dir",
        type=Path,
        help="directory containing normalized layer_NNN.pt files",
    )
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="allocate deterministic fake weights (small plumbing tests only)",
    )
    parser.add_argument(
        "--compute-kernel",
        metavar="MODULE:OBJECT",
        help="fp8 GroupedExpertKernel factory/object; default is bf16 torch.bmm",
    )
    parser.add_argument(
        "--transport",
        choices=("torch-distributed", "rccl-rdma"),
        default="torch-distributed",
    )
    parser.add_argument(
        "--dist-backend",
        default="gloo",
        help="torch.distributed backend for the correctness transport",
    )
    parser.add_argument(
        "--server-rank",
        type=int,
        help="global torch.distributed rank; defaults to this process's rank",
    )
    parser.add_argument(
        "--rdma-server-ranks",
        default=os.environ.get("REMOTE_EP_SERVER_RANKS"),
        metavar="R0,R1,...",
        help=(
            "global RCCL ranks for expert nodes in placement order; defaults to "
            "the upper half of a paired dense/server world"
        ),
    )
    parser.add_argument(
        "--rdma-timeout-ms",
        type=int,
        default=30_000,
        help="RCCL collective/process-group timeout",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    positive = {
        "expert-world-size": args.expert_world_size,
        "num-experts": args.num_experts,
        "experts-per-node": args.experts_per_node,
        "layers": args.layers,
        "hidden": args.hidden,
        "intermediate": args.intermediate,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"--{name} must be positive")
    if not 0 <= args.expert_rank < args.expert_world_size:
        raise ValueError("--expert-rank must be in [0, --expert-world-size)")
    if args.expert_world_size * args.experts_per_node != args.num_experts:
        raise ValueError(
            "--expert-world-size * --experts-per-node must equal --num-experts"
        )
    if args.first_layer < 0:
        raise ValueError("--first-layer cannot be negative")
    if args.rdma_timeout_ms <= 0:
        raise ValueError("--rdma-timeout-ms must be positive")


def load_kernel(specification: str | None) -> GroupedExpertKernel | None:
    if specification is None:
        return None
    try:
        module_name, object_name = specification.split(":", maxsplit=1)
    except ValueError as error:
        raise ValueError("--compute-kernel must be MODULE:OBJECT") from error
    implementation = getattr(importlib.import_module(module_name), object_name)
    if isinstance(implementation, type):
        implementation = implementation()
    if not isinstance(implementation, Callable):
        raise TypeError(f"{specification} is not callable")
    return implementation


def load_layers(
    args: argparse.Namespace,
    *,
    device: torch.device,
    storage_dtype: torch.dtype,
) -> dict[int, ExpertLayerWeights]:
    expert_start = args.expert_rank * args.experts_per_node
    resident: dict[int, ExpertLayerWeights] = {}
    for layer_id in range(args.first_layer, args.first_layer + args.layers):
        if args.synthetic:
            weights = make_synthetic_layer(
                expert_start=expert_start,
                local_experts=args.experts_per_node,
                hidden=args.hidden,
                intermediate=args.intermediate,
                storage_dtype=storage_dtype,
                device=device,
                seed=layer_id,
            )
        else:
            path = args.weights_dir / f"layer_{layer_id:03d}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"missing expert checkpoint {path}")
            weights = load_layer_file(
                path,
                expert_start=expert_start,
                local_experts=args.experts_per_node,
                total_experts=args.num_experts,
                storage_dtype=storage_dtype,
                device=device,
            )
        if weights.gate_up.shape[1:] != (
            args.hidden,
            2 * args.intermediate,
        ):
            raise ValueError(
                f"layer {layer_id} gate_up shape {tuple(weights.gate_up.shape)} "
                "does not match configured dimensions"
            )
        resident[layer_id] = weights
    return resident


def _rdma_server_ranks(args: argparse.Namespace) -> tuple[int, ...]:
    if args.rdma_server_ranks:
        try:
            ranks = tuple(
                int(value.strip()) for value in args.rdma_server_ranks.split(",")
            )
        except ValueError as error:
            raise ValueError("--rdma-server-ranks must be comma-separated integers") from error
        if len(ranks) != args.expert_world_size:
            raise ValueError(
                f"--rdma-server-ranks contains {len(ranks)} ranks, expected "
                f"{args.expert_world_size}"
            )
        return ranks

    world_size = int(os.environ.get("WORLD_SIZE", str(args.expert_world_size)))
    if world_size == args.expert_world_size:
        return tuple(range(args.expert_world_size))
    if world_size == 2 * args.expert_world_size:
        return tuple(range(args.expert_world_size, world_size))
    raise ValueError(
        f"cannot infer {args.expert_world_size} expert ranks from WORLD_SIZE={world_size}; "
        "pass --rdma-server-ranks"
    )


def make_transport(args: argparse.Namespace, *, device: torch.device) -> ExpertTransport:
    if args.transport == "rccl-rdma":
        server_ranks = _rdma_server_ranks(args)
        placement = tuple(
            expert_id // args.experts_per_node
            for expert_id in range(args.num_experts)
        )
        transport = RCCLRDMAAllToAllTransport(
            placement=placement,
            server_ranks=server_ranks,
            num_experts=args.num_experts,
            device=device,
            timeout_ms=args.rdma_timeout_ms,
        )
        expected_rank = server_ranks[args.expert_rank]
        if transport.rank != expected_rank:
            raise ValueError(
                f"expert shard {args.expert_rank} must run at distributed rank "
                f"{expected_rank}, got rank {transport.rank}"
            )
        return transport
    if not dist.is_initialized():
        dist.init_process_group(backend=args.dist_backend)
    server_rank = dist.get_rank() if args.server_rank is None else args.server_rank
    if server_rank != dist.get_rank():
        raise ValueError(
            f"this server is distributed rank {dist.get_rank()}, not --server-rank={server_rank}"
        )
    return TorchDistributedTransport(server_rank=server_rank)


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        device = torch.device(args.device)
        if device.type == "cuda":
            if not torch.cuda.is_available() or torch.version.hip is None:
                raise RuntimeError("--device cuda requires a PyTorch ROCm runtime and visible GPU")
            torch.cuda.set_device(device)
        requested_dtype = "fp8_e4m3" if args.storage_dtype == "auto" else args.storage_dtype
        storage_dtype, dtype_name, fell_back = resolve_storage_dtype(requested_dtype)
        required = expected_resident_bytes(
            layers=args.layers,
            local_experts=args.experts_per_node,
            hidden=args.hidden,
            intermediate=args.intermediate,
            dtype=storage_dtype,
        )
        check_device_budget(required, device)
        kernel = load_kernel(args.compute_kernel)
        if kernel is None and storage_dtype.itemsize == 1:
            print(
                "WARNING: fp8 weights will use the bf16 torch.bmm reference kernel; "
                "supply --compute-kernel MODULE:OBJECT for production.",
                file=sys.stderr,
            )
        if fell_back:
            print(
                "WARNING: bf16 fallback is a correctness path and doubles the resident bytes.",
                file=sys.stderr,
            )
        transport = make_transport(args, device=device)
        layers = load_layers(args, device=device, storage_dtype=storage_dtype)
        expert_start = args.expert_rank * args.experts_per_node
        print(
            f"expert server ready: node_shard={args.expert_rank}/{args.expert_world_size} "
            f"experts=[{expert_start},{expert_start + args.experts_per_node}) "
            f"layers=[{args.first_layer},{args.first_layer + args.layers}) "
            f"device={device} storage={dtype_name} transport={args.transport} "
            f"resident~={required / 2**30:.2f}GiB",
            flush=True,
        )
        ExpertServer(
            layers=layers,
            transport=transport,
            device=device,
            kernel=kernel,
        ).serve()
        transport.close()
        return 0
    except (FileNotFoundError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
