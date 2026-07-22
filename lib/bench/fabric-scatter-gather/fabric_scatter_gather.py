#!/usr/bin/env python3
"""Measure four-node RCCL scatter/gather cost for expert-parallel decoding.

Each of four ranks represents one data-parallel attention worker and one local
expert shard.  A rank partitions ``[B, hidden]`` bf16 activations across all
four expert holders with ``all_to_all_single`` and then returns the results with
the inverse all-to-all.  That dispatch/combine pair is repeated for every model
layer, so the default timed step contains 80 * 2 = 160 collectives.

Run one rank per node; PyTorch's ``backend="nccl"`` selects RCCL on ROCm::

    # On strix-1..4, set NODE_RANK to 0..3 respectively.
    NCCL_SOCKET_IFNAME=eno1 NCCL_IB_HCA=mlx5 NCCL_IB_DISABLE=0 \
      torchrun --nnodes=4 --nproc-per-node=1 --node-rank="$NODE_RANK" \
        --rdzv-backend=c10d --rdzv-endpoint=strix-1:29500 \
        fabric_scatter_gather.py

This is a fabric microbenchmark, not a model.  It excludes expert GEMMs,
attention, routing decisions, KV cache, scheduler work, and sampling.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist


EXPECTED_WORLD_SIZE = 4
DEFAULT_BUDGET_MS_PER_TOKEN = 3.0


@dataclass
class Buffers:
    current: torch.Tensor
    dispatched: torch.Tensor
    combined: torch.Tensor


@dataclass
class Splits:
    send: list[int]
    receive: list[int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 4, 16, 64],
        metavar="B",
        help="tokens originating at each rank",
    )
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--layers", type=int, default=80)
    parser.add_argument("--iters", type=int, default=7, help="timed full-step iterations")
    parser.add_argument("--dtype", choices=("bf16",), default="bf16")
    # torchrun versions differ on whether local rank is only in the environment
    # or is also appended to argv.  Accept both spellings without advertising a
    # device-placement option: the required topology is one rank per node.
    parser.add_argument("--local-rank", "--local_rank", type=int, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.batch_sizes or any(batch <= 0 for batch in args.batch_sizes):
        raise ValueError("--batch-sizes must contain positive integers")
    if args.hidden <= 0:
        raise ValueError("--hidden must be positive")
    if args.layers <= 0:
        raise ValueError("--layers must be positive")
    if args.iters <= 0:
        raise ValueError("--iters must be positive")


def rotated_split_counts(batch: int, world_size: int, source_rank: int) -> list[int]:
    """Split tokens evenly, rotating the remainder away from the source first.

    B=1 would otherwise be a local self-copy on every rank and would not test
    the network.  Rotation sends that token to the next rank.  For B divisible
    by four, every destination receives the same number of rows.
    """

    quotient, remainder = divmod(batch, world_size)
    counts = [quotient] * world_size
    for offset in range(remainder):
        destination = (source_rank + 1 + offset) % world_size
        counts[destination] += 1
    return counts


def splits_for_rank(batch: int, world_size: int, rank: int) -> Splits:
    send = rotated_split_counts(batch, world_size, rank)
    receive = [rotated_split_counts(batch, world_size, source)[rank] for source in range(world_size)]
    if sum(send) != batch or sum(receive) != batch:
        raise AssertionError("rotated all-to-all split construction is not balanced")
    return Splits(send=send, receive=receive)


def allocate_buffers(batch: int, hidden: int, dtype: torch.dtype, device: torch.device, rank: int) -> Buffers:
    # NCCL/RCCL collectives require device tensors.  On the Strix Halo APU the
    # allocation is physically backed by unified LPDDR5X, and a ConnectX NIC
    # without GPU PeerDirect reaches it through RCCL's host-bounce path.  When
    # direct registration is not available, set NCCL_NET_GDR_LEVEL=0 and let
    # RCCL manage its internal pinned buffers.  Copying these tensors to CPU in
    # Python would make backend="nccl" invalid and would benchmark a different
    # transport, so this script intentionally does not do that.
    current = torch.full((batch, hidden), float(rank + 1), dtype=dtype, device=device)
    return Buffers(
        current=current,
        dispatched=torch.empty_like(current),
        combined=torch.empty_like(current),
    )


@torch.inference_mode()
def run_full_step(buffers: Buffers, splits: Splits, layers: int) -> torch.Tensor:
    """Run ``layers`` dispatch/combine pairs with allocation-free ping-pong buffers."""

    current = buffers.current
    combined = buffers.combined
    for _ in range(layers):
        dist.all_to_all_single(
            buffers.dispatched,
            current,
            output_split_sizes=splits.receive,
            input_split_sizes=splits.send,
        )
        # The dispatch output is grouped by source rank.  Sending those groups
        # back with the inverse split vectors models the combine phase.
        dist.all_to_all_single(
            combined,
            buffers.dispatched,
            output_split_sizes=splits.send,
            input_split_sizes=splits.receive,
        )
        current, combined = combined, current
    return current


def synchronized_max_seconds(seconds: float, device: torch.device) -> float:
    sample = torch.tensor(seconds, dtype=torch.float64, device=device)
    dist.all_reduce(sample, op=dist.ReduceOp.MAX)
    return float(sample.item())


def nccl_version() -> str:
    try:
        version = torch.cuda.nccl.version()
    except (AttributeError, RuntimeError):
        return "unknown"
    if isinstance(version, tuple):
        return ".".join(str(component) for component in version)
    return str(version)


def print_transport_environment() -> None:
    names = (
        "NCCL_SOCKET_IFNAME",
        "NCCL_IB_HCA",
        "NCCL_IB_DISABLE",
        "NCCL_IB_GID_INDEX",
        "NCCL_NET_GDR_LEVEL",
        "NCCL_DEBUG",
    )
    print("transport env: " + " ".join(f"{name}={os.environ.get(name, '<unset>')}" for name in names))
    if os.environ.get("NCCL_IB_DISABLE") == "1":
        print("WARNING: NCCL_IB_DISABLE=1 selects the TCP/socket control path, not RoCE RDMA")
    if not os.environ.get("NCCL_IB_HCA"):
        print("WARNING: NCCL_IB_HCA is unset; set it to the intended mlx5 HCA for a controlled run")


def print_table(rows: list[list[str]]) -> None:
    headers = [
        "B/rank",
        "payload KiB",
        "a2a us",
        "80L path ms",
        "fabric ms/tok",
        "rank GB/s",
        "4-rank GB/s",
        "3ms budget",
    ]
    widths = [max(len(headers[index]), *(len(row[index]) for row in rows)) for index in range(len(headers))]
    print("  ".join(header.rjust(widths[index]) for index, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.rjust(widths[index]) for index, value in enumerate(row)))


def benchmark(args: argparse.Namespace) -> int:
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("a PyTorch ROCm build with a visible GPU is required")

    local_rank = args.local_rank
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    if local_world_size != 1:
        raise RuntimeError(
            f"expected one rank per node, but LOCAL_WORLD_SIZE={local_world_size}; "
            "launch with --nproc-per-node=1"
        )
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} ROCm device(s) are visible"
        )

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl")  # PyTorch maps NCCL to RCCL on ROCm.
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size != EXPECTED_WORLD_SIZE:
        raise RuntimeError(
            f"expected exactly {EXPECTED_WORLD_SIZE} ranks, got {world_size}; "
            "use --nnodes=4 --nproc-per-node=1"
        )

    dtype = torch.bfloat16
    if rank == 0:
        print("RCCL four-node scatter/gather microbenchmark (not a full model)")
        print(
            f"torch={torch.__version__} hip={torch.version.hip} rccl/nccl={nccl_version()} "
            f"world={world_size} layers={args.layers} hidden={args.hidden} dtype={args.dtype}"
        )
        print_transport_environment()
        print(
            f"timed step={args.layers} dispatch + {args.layers} combine collectives; "
            f"budget={DEFAULT_BUDGET_MS_PER_TOKEN:.1f} ms per batch-amortized token"
        )

    rows: list[list[str]] = []
    warmup_iters = min(2, args.iters)
    for batch in args.batch_sizes:
        splits = splits_for_rank(batch, world_size, rank)
        buffers = allocate_buffers(batch, args.hidden, dtype, device, rank)

        for _ in range(warmup_iters):
            run_full_step(buffers, splits, args.layers)
        torch.cuda.synchronize(device)
        dist.barrier(device_ids=[local_rank])

        samples: list[float] = []
        for _ in range(args.iters):
            dist.barrier(device_ids=[local_rank])
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            result = run_full_step(buffers, splits, args.layers)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            samples.append(synchronized_max_seconds(elapsed, device))
        del result

        full_step_seconds = statistics.median(samples)
        collective_seconds = full_step_seconds / (args.layers * 2)
        element_size = torch.empty((), dtype=dtype).element_size()
        activation_bytes = batch * args.hidden * element_size
        # Exclude the local destination: only bytes injected into RoCE count as
        # fabric traffic.  This is one-way payload bandwidth, not send+receive
        # double-counting.  All requested B values give the same remote byte
        # count on every rank under the rotated split.
        remote_rows = batch - splits.send[rank]
        remote_bytes_per_collective = remote_rows * args.hidden * element_size
        rank_gb_s = remote_bytes_per_collective / collective_seconds / 1e9
        aggregate_gb_s = rank_gb_s * world_size
        fabric_ms_per_token = full_step_seconds * 1e3 / batch
        status = "PASS" if fabric_ms_per_token <= DEFAULT_BUDGET_MS_PER_TOKEN else "FAIL"

        if rank == 0:
            rows.append(
                [
                    str(batch),
                    f"{activation_bytes / 1024:.1f}",
                    f"{collective_seconds * 1e6:.2f}",
                    f"{full_step_seconds * 1e3:.3f}",
                    f"{fabric_ms_per_token:.3f}",
                    f"{rank_gb_s:.3f}",
                    f"{aggregate_gb_s:.3f}",
                    status,
                ]
            )

        dist.barrier(device_ids=[local_rank])

    if rank == 0:
        print()
        print_table(rows)
        print(
            "\n80L path ms is latency paid by every user token in the decode batch; "
            "fabric ms/tok divides that path by B for the throughput-amortized 3 ms budget."
        )
        print(
            "Bandwidth counts only remote bf16 payload injected per rank; use NCCL_DEBUG=INFO "
            "and confirm NET/IB in RCCL logs before accepting an RDMA result."
        )
    return 0


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        return benchmark(args)
    except (ValueError, RuntimeError) as error:
        rank = os.environ.get("RANK", "?")
        print(f"rank {rank}: error: {error}", file=sys.stderr, flush=True)
        return 2
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
