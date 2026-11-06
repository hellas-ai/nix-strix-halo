#!/usr/bin/env python3
"""Measure raw RCCL all-to-all and the v2 expert transport on Strix Halo.

The expected launch has two ranks per physical node, but one process per
torchrun agent: dense ranks ``0..N-1`` and server ranks ``N..2N-1`` share the
same node-local gfx1151 iGPU.  The launcher must expose exactly that iGPU and
force the OFI verbs provider before this program starts.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from transport import RCCLRDMAAllToAllTransport


BF16_BYTES = 2
ASSIGNMENT_METADATA_BYTES = 8 + 4 + 4  # expert id, weight, pair index
UNDEDUP_METADATA_BYTES = 8 + 4  # expert id, weight


@dataclass(frozen=True)
class RawResult:
    per_peer_bytes: int
    median_ms: float
    rank_gb_s: float
    aggregate_gb_s: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert-nodes", type=int, required=True, choices=(2, 4))
    parser.add_argument(
        "--mode", choices=("all", "raw", "protocol"), default="all"
    )
    parser.add_argument(
        "--payload-kib",
        type=int,
        nargs="+",
        default=[64, 256, 1024, 4096, 16384, 65536],
        help="raw all-to-all payload per destination peer",
    )
    parser.add_argument("--raw-warmup", type=int, default=2)
    parser.add_argument("--raw-iters", type=int, default=5)
    parser.add_argument("--pairwise-payload-mib", type=int, default=64)
    parser.add_argument("--pairwise-iters", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--num-experts", type=int, default=192)
    parser.add_argument("--protocol-warmup", type=int, default=2)
    parser.add_argument("--protocol-iters", type=int, default=7)
    parser.add_argument("--timeout-ms", type=int, default=180_000)
    parser.add_argument("--json-output", type=Path)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    positive = (
        args.raw_warmup,
        args.raw_iters,
        args.pairwise_payload_mib,
        args.pairwise_iters,
        args.tokens,
        args.hidden,
        args.top_k,
        args.num_experts,
        args.protocol_warmup,
        args.protocol_iters,
        args.timeout_ms,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("all iteration, shape, payload, and timeout values must be positive")
    if not args.payload_kib or any(value <= 0 for value in args.payload_kib):
        raise ValueError("--payload-kib must contain positive values")
    if args.num_experts % args.expert_nodes:
        raise ValueError("--num-experts must be divisible by --expert-nodes")
    if args.top_k < args.expert_nodes:
        raise ValueError("--top-k must cover every expert server for the dedup benchmark")


def device_preflight(rank: int) -> torch.device:
    visible = torch.cuda.device_count()
    if visible != 1:
        raise RuntimeError(f"expected exactly one visible ROCm device, got {visible}")
    torch.cuda.set_device(0)
    properties = torch.cuda.get_device_properties(0)
    if (
        properties.name != "AMD Radeon 8060S Graphics"
        or not properties.gcnArchName.startswith("gfx1151")
    ):
        raise RuntimeError(
            "expected the gfx1151 iGPU; "
            f"name={properties.name!r} arch={properties.gcnArchName!r}"
        )
    print(
        f"rank {rank}: DEVICE count=1 cuda=0 name={properties.name!r} "
        f"arch={properties.gcnArchName!r} "
        f"ROCR_VISIBLE_DEVICES={os.environ.get('ROCR_VISIBLE_DEVICES')!r} "
        f"HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES')!r} "
        f"HSA_OVERRIDE_GFX_VERSION="
        f"{os.environ.get('HSA_OVERRIDE_GFX_VERSION')!r}",
        flush=True,
    )
    return torch.device("cuda", 0)


def barrier(device: torch.device) -> None:
    dist.barrier(device_ids=[device.index])


def maximum(value: float, device: torch.device) -> float:
    sample = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(sample, op=dist.ReduceOp.MAX)
    return float(sample.item())


def median(values: list[float]) -> float:
    return float(statistics.median(values))


@torch.inference_mode()
def raw_all_to_all(
    args: argparse.Namespace,
    device: torch.device,
    rank: int,
    world_size: int,
) -> list[RawResult]:
    """Sweep equal per-peer payloads and count only inter-node wire bytes."""

    results: list[RawResult] = []
    ranks_per_node = 2
    remote_peers = world_size - ranks_per_node
    for payload_kib in args.payload_kib:
        per_peer_bytes = payload_kib * 1024
        if per_peer_bytes % torch.bfloat16.itemsize:
            raise ValueError("raw BF16 payload sizes must be two-byte aligned")
        per_peer_elements = per_peer_bytes // torch.bfloat16.itemsize
        send = torch.full(
            (per_peer_elements * world_size,),
            rank % 251,
            dtype=torch.bfloat16,
            device=device,
        )
        receive = torch.empty_like(send)
        for _ in range(args.raw_warmup):
            dist.all_to_all_single(receive, send)
        torch.cuda.synchronize(device)

        samples: list[float] = []
        for _ in range(args.raw_iters):
            barrier(device)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            dist.all_to_all_single(receive, send)
            torch.cuda.synchronize(device)
            samples.append(maximum(time.perf_counter() - started, device))

        expected = (
            torch.arange(world_size, dtype=torch.int64, device=device) % 251
        ).to(torch.bfloat16)
        observed = receive.view(world_size, per_peer_elements)[:, 0]
        if not torch.equal(observed, expected):
            raise AssertionError(
                f"raw all-to-all payload mismatch: {observed.cpu().tolist()}"
            )

        seconds = median(samples)
        rank_bytes = remote_peers * per_peer_bytes
        result = RawResult(
            per_peer_bytes=per_peer_bytes,
            median_ms=seconds * 1e3,
            rank_gb_s=rank_bytes / seconds / 1e9,
            aggregate_gb_s=rank_bytes * world_size / seconds / 1e9,
        )
        results.append(result)
        if rank == 0:
            print(
                "RAW "
                f"per_peer_kib={payload_kib} median_ms={result.median_ms:.3f} "
                f"rank_GBps={result.rank_gb_s:.3f} "
                f"aggregate_GBps={result.aggregate_gb_s:.3f}",
                flush=True,
            )
        del send, receive, expected, observed
        torch.cuda.empty_cache()
    return results


@torch.inference_mode()
def pairwise_links(
    args: argparse.Namespace,
    device: torch.device,
    rank: int,
    world_size: int,
) -> list[dict[str, float | int]]:
    """Measure every directed node pair with a sparse all-to-all collective."""

    payload_bytes = args.pairwise_payload_mib * 1024 * 1024
    results: list[dict[str, float | int]] = []
    for source in range(args.expert_nodes):
        for destination in range(args.expert_nodes):
            if source == destination:
                continue
            send_splits = [0] * world_size
            receive_splits = [0] * world_size
            if rank == source:
                send_splits[destination] = payload_bytes
            if rank == destination:
                receive_splits[source] = payload_bytes
            send = torch.full(
                (sum(send_splits),),
                source + 1,
                dtype=torch.uint8,
                device=device,
            )
            receive = torch.empty(
                sum(receive_splits), dtype=torch.uint8, device=device
            )
            dist.all_to_all_single(
                receive,
                send,
                output_split_sizes=receive_splits,
                input_split_sizes=send_splits,
            )
            torch.cuda.synchronize(device)

            samples: list[float] = []
            for _ in range(args.pairwise_iters):
                barrier(device)
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                dist.all_to_all_single(
                    receive,
                    send,
                    output_split_sizes=receive_splits,
                    input_split_sizes=send_splits,
                )
                torch.cuda.synchronize(device)
                samples.append(maximum(time.perf_counter() - started, device))
            if rank == destination and (
                receive.numel() != payload_bytes
                or int(receive[0].item()) != source + 1
                or int(receive[-1].item()) != source + 1
            ):
                raise AssertionError(
                    f"pairwise payload mismatch for node {source} -> {destination}"
                )
            seconds = median(samples)
            result: dict[str, float | int] = {
                "source_node": source,
                "destination_node": destination,
                "payload_bytes": payload_bytes,
                "median_ms": seconds * 1e3,
                "GBps": payload_bytes / seconds / 1e9,
            }
            results.append(result)
            if rank == 0:
                print(
                    "LINK "
                    f"node={source}->{destination} "
                    f"median_ms={result['median_ms']:.3f} "
                    f"GBps={result['GBps']:.3f}",
                    flush=True,
                )
            del send, receive
    return results


def routing_tensors(
    args: argparse.Namespace, rank: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    experts_per_server = args.num_experts // args.expert_nodes
    token = torch.arange(args.tokens, dtype=torch.int64)[:, None]
    route = torch.arange(args.top_k, dtype=torch.int64)[None, :]
    owner = route % args.expert_nodes
    local_expert = (token * args.top_k + route + rank) % experts_per_server
    ids = (owner * experts_per_server + local_expert).to(device=device)
    weights = torch.full(
        (args.tokens, args.top_k),
        1.0 / args.top_k,
        dtype=torch.float32,
        device=device,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(8000 + rank)
    hidden = torch.randn(
        (args.tokens, args.hidden), dtype=torch.float32, generator=generator
    ).to(dtype=torch.bfloat16, device=device)
    return hidden, ids, weights


def protocol_wire_bytes(args: argparse.Namespace) -> tuple[int, int, int, int]:
    assignments = 0
    unique_pairs = 0
    owners = [route % args.expert_nodes for route in range(args.top_k)]
    for origin_node in range(args.expert_nodes):
        remote = [owner for owner in owners if owner != origin_node]
        assignments += args.tokens * len(remote)
        unique_pairs += args.tokens * len(set(remote))
    dedup_bytes = (
        2 * unique_pairs * args.hidden * BF16_BYTES
        + assignments * ASSIGNMENT_METADATA_BYTES
    )
    undedup_bytes = (
        2 * assignments * args.hidden * BF16_BYTES
        + assignments * UNDEDUP_METADATA_BYTES
    )
    return assignments, unique_pairs, dedup_bytes, undedup_bytes


@torch.inference_mode()
def protocol_benchmark(
    args: argparse.Namespace,
    device: torch.device,
    rank: int,
    world_size: int,
    raw_peak_gb_s: float | None,
) -> dict[str, Any]:
    server_ranks = tuple(range(args.expert_nodes, world_size))
    placement = tuple(
        expert_id // (args.num_experts // args.expert_nodes)
        for expert_id in range(args.num_experts)
    )
    transport = RCCLRDMAAllToAllTransport(
        placement=placement,
        server_ranks=server_ranks,
        num_experts=args.num_experts,
        device=device,
        timeout_ms=args.timeout_ms,
        timing=True,
    )
    dense = rank < args.expert_nodes
    request_tensors = routing_tensors(args, rank, device) if dense else None

    phase_samples: dict[str, list[float]] = {
        "dispatch_ms": [],
        "dispatch_route_ms": [],
        "dispatch_control_ms": [],
        "dispatch_exchange_ms": [],
        "dispatch_unpack_ms": [],
        "compute_ms": [],
        "combine_ms": [],
        "combine_a2a_ms": [],
        "combine_merge_ms": [],
        "error_flag_all_reduce_ms": [],
        "error_flag_consensus_ms": [],
        "forward_ms": [],
    }
    total_iterations = args.protocol_warmup + args.protocol_iters
    for iteration in range(total_iterations):
        barrier(device)
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        compute_ms = 0.0
        if dense:
            assert request_tensors is not None
            hidden, ids, weights = request_tensors
            transport.submit_request(
                layer_id=17,
                hidden_states=hidden,
                topk_ids=ids,
                topk_weights=weights,
            )
            output = transport.sync_response()
            torch.cuda.synchronize(device)
            if not torch.equal(output, hidden):
                difference = (output.float() - hidden.float()).abs().max().item()
                raise AssertionError(
                    f"protocol identity check failed on rank {rank}: max_abs={difference}"
                )
        else:
            request = transport.recv_request()
            if request is None:
                raise RuntimeError("benchmark server received an early stop")
            torch.cuda.synchronize(device)
            compute_started = time.perf_counter()
            output = request.hidden_states * request.topk_weights.to(
                dtype=torch.bfloat16
            )
            torch.cuda.synchronize(device)
            compute_ms = (time.perf_counter() - compute_started) * 1e3
            transport.send_response(request, output)
            torch.cuda.synchronize(device)
        forward_ms = (time.perf_counter() - started) * 1e3
        timing = transport.last_timing
        local = torch.tensor(
            [
                timing.get("dispatch_ms", 0.0),
                timing.get("dispatch_route_ms", 0.0),
                timing.get("dispatch_control_ms", 0.0),
                timing.get("dispatch_exchange_ms", 0.0),
                timing.get("dispatch_unpack_ms", 0.0),
                compute_ms,
                timing.get("combine_ms", 0.0),
                timing.get("combine_a2a_ms", 0.0),
                timing.get("combine_merge_ms", 0.0),
                timing.get("error_flag_all_reduce_ms", 0.0),
                timing.get("error_flag_consensus_ms", 0.0),
                forward_ms,
            ],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(local, op=dist.ReduceOp.MAX)
        if iteration >= args.protocol_warmup and rank == 0:
            for name, value in zip(phase_samples, local.cpu().tolist(), strict=True):
                phase_samples[name].append(float(value))

    if dense:
        transport.shutdown_servers()
    else:
        if transport.recv_request() is not None:
            raise RuntimeError("benchmark shutdown was interpreted as a request")
    transport.close()

    if rank != 0:
        return {}
    phases = {name: median(values) for name, values in phase_samples.items()}
    assignments, unique_pairs, dedup_bytes, undedup_bytes = protocol_wire_bytes(args)
    transport_ms = phases["dispatch_ms"] + phases["combine_ms"]
    achieved_gb_s = dedup_bytes / (transport_ms / 1e3) / 1e9
    flag_percent = (
        phases["error_flag_all_reduce_ms"] / phases["forward_ms"] * 100.0
    )
    consensus_percent = (
        phases["error_flag_consensus_ms"] / phases["forward_ms"] * 100.0
    )
    result: dict[str, Any] = {
        "tokens_per_dense_rank": args.tokens,
        "hidden": args.hidden,
        "top_k": args.top_k,
        "num_experts": args.num_experts,
        "assignments_on_wire": assignments,
        "unique_pairs_on_wire": unique_pairs,
        "dedup_wire_bytes": dedup_bytes,
        "equivalent_undedup_wire_bytes": undedup_bytes,
        **phases,
        "transport_ms": transport_ms,
        "effective_wire_GBps": achieved_gb_s,
        "error_flag_percent": flag_percent,
        "error_flag_consensus_percent": consensus_percent,
        "error_flag_under_5_percent": flag_percent < 5.0,
    }
    if raw_peak_gb_s is not None:
        undedup_peak_ms = undedup_bytes / (raw_peak_gb_s * 1e9) * 1e3
        result["raw_peak_aggregate_GBps"] = raw_peak_gb_s
        result["equivalent_undedup_at_raw_peak_ms"] = undedup_peak_ms
        result["dedup_net_win"] = transport_ms < undedup_peak_ms
    print(
        "PROTOCOL "
        f"dispatch_ms={phases['dispatch_ms']:.3f} "
        f"route_ms={phases['dispatch_route_ms']:.3f} "
        f"control_ms={phases['dispatch_control_ms']:.3f} "
        f"dispatch_exchange_ms={phases['dispatch_exchange_ms']:.3f} "
        f"unpack_ms={phases['dispatch_unpack_ms']:.3f} "
        f"compute_ms={phases['compute_ms']:.3f} "
        f"combine_ms={phases['combine_ms']:.3f} "
        f"combine_exchange_ms={phases['combine_a2a_ms']:.3f} "
        f"merge_ms={phases['combine_merge_ms']:.3f} "
        f"flag_ms={phases['error_flag_all_reduce_ms']:.3f} "
        f"consensus_ms={phases['error_flag_consensus_ms']:.3f} "
        f"forward_ms={phases['forward_ms']:.3f} "
        f"wire_GBps={achieved_gb_s:.3f} "
        f"flag_percent={flag_percent:.2f}",
        flush=True,
    )
    if raw_peak_gb_s is not None:
        print(
            "ACCEPTANCE "
            f"dedup_net_win={'PASS' if result['dedup_net_win'] else 'FAIL'} "
            f"transport_ms={transport_ms:.3f} "
            f"undedup_peak_ms={result['equivalent_undedup_at_raw_peak_ms']:.3f} "
            f"flag_under_5_percent="
            f"{'PASS' if result['error_flag_under_5_percent'] else 'FAIL'}",
            flush=True,
        )
    return result


def benchmark(args: argparse.Namespace) -> int:
    world_size = int(os.environ.get("WORLD_SIZE", "0"))
    rank = int(os.environ.get("RANK", "-1"))
    if world_size != 2 * args.expert_nodes or not 0 <= rank < world_size:
        raise RuntimeError(
            f"expected WORLD_SIZE={2 * args.expert_nodes}, got "
            f"RANK={rank} WORLD_SIZE={world_size}"
        )
    device = device_preflight(rank)
    dist.init_process_group(
        backend="nccl", timeout=timedelta(milliseconds=args.timeout_ms)
    )
    results: dict[str, Any] = {
        "expert_nodes": args.expert_nodes,
        "world_size": world_size,
        "environment": {
            name: os.environ.get(name)
            for name in (
                "NCCL_BUFFSIZE",
                "NCCL_NTHREADS",
                "NCCL_MIN_NCHANNELS",
                "NCCL_MAX_NCHANNELS",
                "NCCL_PROTO",
                "NCCL_NET_GDR_LEVEL",
                "NCCL_NET_GDR_READ",
                "NCCL_DMABUF_ENABLE",
                "OFI_NCCL_CQ_SIZE",
                "FI_OFI_RXM_BUFFER_SIZE",
                "FI_OFI_RXM_SAR_LIMIT",
                "FI_OFI_RXM_MSG_TX_SIZE",
                "FI_OFI_RXM_MSG_RX_SIZE",
                "HSA_ENABLE_SDMA",
            )
        },
    }
    acceptance_ok = True
    raw_results: list[RawResult] = []
    if args.mode in ("all", "raw"):
        raw_results = raw_all_to_all(args, device, rank, world_size)
        links = pairwise_links(args, device, rank, world_size)
        if rank == 0:
            results["raw"] = [result.__dict__ for result in raw_results]
            results["links"] = links
    raw_peak_gb_s = (
        max(result.aggregate_gb_s for result in raw_results)
        if raw_results
        else None
    )
    if args.mode in ("all", "protocol"):
        protocol = protocol_benchmark(
            args, device, rank, world_size, raw_peak_gb_s
        )
        if rank == 0:
            results["protocol"] = protocol
            acceptance_ok = bool(protocol["error_flag_under_5_percent"])
            if raw_peak_gb_s is not None:
                acceptance_ok = acceptance_ok and bool(protocol["dedup_net_win"])
    barrier(device)
    if rank == 0:
        encoded = json.dumps(results, sort_keys=True)
        print(f"RESULT {encoded}", flush=True)
        if args.json_output is not None:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(encoded + "\n", encoding="utf-8")
    acceptance = torch.tensor(
        int(acceptance_ok if rank == 0 else True),
        dtype=torch.int64,
        device=device,
    )
    dist.broadcast(acceptance, src=0)
    return 0 if int(acceptance.item()) else 3


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        return benchmark(args)
    except (AssertionError, RuntimeError, ValueError) as error:
        print(
            f"rank {os.environ.get('RANK', '?')}: error: {error}",
            file=sys.stderr,
            flush=True,
        )
        return 2
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
