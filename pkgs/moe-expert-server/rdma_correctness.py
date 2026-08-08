#!/usr/bin/env python3
"""Eight-rank hardware correctness test for RCCL/RDMA expert dispatch/combine.

Ranks 0--3 act as dense origins and ranks 4--7 act as one expert server per
node.  The expert function is deliberately tiny and deterministic:
``y = x * (expert_id + 1) * route_weight``.  Dense ranks compare the inverse
all-to-all reduction with an independent CPU implementation over several
routing scenarios: uneven routes with duplicates and padding, heavy same-node
duplication (top-k hitting one node 4+ times), identical local token indices
from every origin, an origin with no remote routes, the U==A (no dedup)
extreme, and a large-magnitude cancellation case for the fp32 pre-reduction.
This isolates transport correctness from model weights and grouped-GEMM
availability.

Run it on the four-node Strix cluster with two one-process torchrun agents
per physical node, both sharing that node's gfx1151 iGPU.  Set the OFI/RoCE
environment from RDMA_TRANSPORT.md first, then on every node with
NODE_RANK=0..3:

    export NODE_RANK=0                    # 0..3 on strix-1..strix-4
    export MASTER_ADDR=strix-1
    export MASTER_PORT=29720
    export REPO=/path/to/nix-strix-halo

    (
      export ROCR_VISIBLE_DEVICES=0       # HARDWARE-TUNABLE: gfx1151 ordinal
      export HIP_VISIBLE_DEVICES=0
      export HSA_OVERRIDE_GFX_VERSION=11.5.1
      torchrun \
        --nnodes=8 --nproc-per-node=1 --node-rank="$NODE_RANK" \
        --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
        "$REPO/pkgs/moe-expert-server/rdma_correctness.py"
    ) &
    dense_pid=$!

    (
      export ROCR_VISIBLE_DEVICES=0       # same gfx1151 ordinal as dense
      export HIP_VISIBLE_DEVICES=0
      export HSA_OVERRIDE_GFX_VERSION=11.5.1
      torchrun \
        --nnodes=8 --nproc-per-node=1 --node-rank="$((4 + NODE_RANK))" \
        --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
        "$REPO/pkgs/moe-expert-server/rdma_correctness.py"
    ) &
    server_pid=$!

    wait "$dense_pid" "$server_pid"
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.distributed as dist

from transport import RCCLRDMAAllToAllTransport


EXPERT_NODES = int(os.environ.get("EXPERT_NODES", "4"))
DENSE_RANKS = tuple(range(EXPERT_NODES))
SERVER_RANKS = tuple(range(EXPERT_NODES, 2 * EXPERT_NODES))
EXPERTS_PER_NODE = 2
NUM_EXPERTS = EXPERT_NODES * EXPERTS_PER_NODE
LAYER_ID = 7


def routing_for_rank(rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Uneven routes with duplicates and one negative padding entry."""

    ids = torch.tensor(
        [
            [0, 0, -1],
            [1, 2, 4],
            [7, 3, 3],
            [5, 6, 1],
        ],
        dtype=torch.int64,
    )
    positive = ids >= 0
    ids[positive] = (ids[positive] + rank) % NUM_EXPERTS
    weights = torch.tensor(
        [
            [0.20, 0.30, 0.00],
            [0.10, 0.35, 0.55],
            [0.60, 0.15, 0.25],
            [0.45, 0.40, 0.15],
        ],
        dtype=torch.float32,
    )
    return ids, weights


def cpu_reference(
    x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Reference the route-weighted merge without distributed operations.

    Rows are rounded to bf16 exactly like ``expert_assignment_function``;
    accumulation is fp32, matching the v2 fp32 pre-reduction policy.
    """

    result = torch.zeros(x.shape, dtype=torch.float32)
    x = x.cpu()
    ids = ids.cpu()
    weights = weights.cpu()
    for token in range(x.shape[0]):
        for route in range(ids.shape[1]):
            expert_id = int(ids[token, route])
            if expert_id < 0:
                continue
            value = x[token] * torch.tensor(expert_id + 1, dtype=torch.bfloat16)
            value = value * weights[token, route].to(torch.bfloat16)
            result[token] += value.to(torch.float32)
    return result.to(torch.bfloat16)


def cpu_reference_bf16_chain(
    x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """The pre-v2 policy: bf16 accumulation, one rounding per assignment."""

    result = torch.zeros(x.shape, dtype=torch.bfloat16)
    x = x.cpu()
    ids = ids.cpu()
    weights = weights.cpu()
    for token in range(x.shape[0]):
        for route in range(ids.shape[1]):
            expert_id = int(ids[token, route])
            if expert_id < 0:
                continue
            value = x[token] * torch.tensor(expert_id + 1, dtype=torch.bfloat16)
            value = value * weights[token, route].to(torch.bfloat16)
            result[token] += value
    return result


def scenarios_for_rank(
    rank: int, hidden: int
) -> list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, float, float]]:
    """Per-rank (name, x, ids, weights, rtol, atol) cases, one forward each."""

    generator = torch.Generator(device="cpu")

    def x_for(seed: int, tokens: int, scale: float = 1.0) -> torch.Tensor:
        generator.manual_seed(seed)
        return (
            torch.randn((tokens, hidden), dtype=torch.float32, generator=generator)
            * scale
        ).to(torch.bfloat16)

    uneven_ids, uneven_weights = routing_for_rank(rank)
    dup_node = (rank + 1) % EXPERT_NODES
    # With two expert nodes, other_node is the rank-local expert node.  It is
    # still a remote route because dense ranks do not own any experts.
    other_node = (rank + 2) % EXPERT_NODES
    dup_base = dup_node * EXPERTS_PER_NODE
    other_base = other_node * EXPERTS_PER_NODE
    local_base = (rank % EXPERT_NODES) * EXPERTS_PER_NODE
    cancellation_base = min(2, EXPERT_NODES - 1) * EXPERTS_PER_NODE
    no_remote_ids, no_remote_weights = routing_for_rank(rank)
    if rank == DENSE_RANKS[-1]:
        # One origin keeps its tokens but routes nothing remotely.
        no_remote_ids = torch.full_like(no_remote_ids, -1)
        no_remote_weights = torch.zeros_like(no_remote_weights)
    return [
        (
            "uneven",
            x_for(1000 + rank, 4),
            uneven_ids,
            uneven_weights,
            2.0e-2,
            2.0e-2,
        ),
        (
            "heavy_same_node_duplication",
            x_for(2000 + rank, 2),
            torch.tensor(
                [
                    [dup_base, dup_base + 1] * 4,
                    [dup_base] * 4 + [other_base] * 4,
                ],
                dtype=torch.int64,
            ),
            torch.tensor(
                [
                    [0.20, 0.30, 0.10, 0.40, 0.15, 0.25, 0.35, 0.05],
                    [0.50, 0.10, 0.20, 0.30, 0.40, 0.20, 0.10, 0.60],
                ],
                dtype=torch.float32,
            ),
            2.0e-2,
            2.0e-2,
        ),
        (
            "multi_origin_identical_token_indices",
            x_for(3000 + rank, 2),
            torch.tensor([[2, 3, 2], [3, 2, 3]], dtype=torch.int64),
            torch.tensor(
                [[0.30, 0.50, 0.20], [0.60, 0.10, 0.40]], dtype=torch.float32
            ),
            2.0e-2,
            2.0e-2,
        ),
        (
            "origin_without_remote_routes",
            x_for(4000 + rank, 4),
            no_remote_ids,
            no_remote_weights,
            2.0e-2,
            2.0e-2,
        ),
        (
            "u_equals_a_no_dedup",
            x_for(5000 + rank, 2),
            torch.tensor(
                [
                    list(range(0, NUM_EXPERTS, EXPERTS_PER_NODE)),
                    list(range(1, NUM_EXPERTS, EXPERTS_PER_NODE)),
                ],
                dtype=torch.int64,
            ),
            torch.tensor(
                [
                    [
                        [0.25, 0.35, 0.15, 0.25][index % 4]
                        for index in range(EXPERT_NODES)
                    ],
                    [
                        [0.10, 0.20, 0.30, 0.40][index % 4]
                        for index in range(EXPERT_NODES)
                    ],
                ],
                dtype=torch.float32,
            ),
            2.0e-2,
            2.0e-2,
        ),
        (
            "cancellation",
            x_for(6000 + rank, 2, scale=64.0),
            torch.tensor(
                [
                    [local_base] * 3,
                    [cancellation_base, cancellation_base + 1, -1],
                ],
                dtype=torch.int64,
            ),
            torch.tensor(
                [[3.0, -1.1, -1.9], [0.70, 0.30, 0.00]], dtype=torch.float32
            ),
            # fp32-informed: three non-power-of-two rows of ~1e3 nearly
            # cancel, so intermediate sums stay large; a bf16 accumulation
            # chain would round them (~one bf16 ulp of the rows, i.e. >=4),
            # while the fp32 pre-reduction must land far below that.
            1.0e-2,
            0.25,
        ),
    ]


def expert_assignment_function(
    request_x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Return one already route-weighted row per received assignment."""

    scales = (ids[:, 0] + 1).to(dtype=torch.bfloat16)[:, None]
    route_weights = weights[:, 0].to(dtype=torch.bfloat16)[:, None]
    return request_x * scales * route_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--timeout-ms", type=int, default=60_000)
    return parser.parse_args()


def run(args: argparse.Namespace) -> int:
    if args.hidden <= 0 or args.timeout_ms <= 0:
        raise ValueError("--hidden and --timeout-ms must be positive")
    if EXPERT_NODES < 2:
        raise ValueError("EXPERT_NODES must be at least 2")
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError("the RDMA correctness test requires PyTorch ROCm")

    world_size = int(os.environ.get("WORLD_SIZE", "0"))
    rank = int(os.environ.get("RANK", "-1"))
    if world_size != 2 * EXPERT_NODES or not 0 <= rank < world_size:
        raise RuntimeError(
            f"expected ranks 0..{2 * EXPERT_NODES - 1} with WORLD_SIZE="
            f"{2 * EXPERT_NODES}; got RANK={rank} WORLD_SIZE={world_size}"
        )
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    visible_devices = torch.cuda.device_count()
    if local_rank >= visible_devices:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank}, but only {visible_devices} GPU(s) are visible"
        )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    properties = torch.cuda.get_device_properties(local_rank)
    if (
        visible_devices != 1
        or properties.name != "AMD Radeon 8060S Graphics"
        or not properties.gcnArchName.startswith("gfx1151")
    ):
        raise RuntimeError(
            "expected exactly one visible gfx1151 iGPU; "
            f"count={visible_devices} properties={properties}"
        )
    print(
        f"rank {rank}: DEVICE count={visible_devices} cuda={local_rank} "
        f"name={properties.name!r} arch={properties.gcnArchName!r} "
        f"ROCR_VISIBLE_DEVICES={os.environ.get('ROCR_VISIBLE_DEVICES')!r} "
        f"HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES')!r} "
        f"HSA_OVERRIDE_GFX_VERSION="
        f"{os.environ.get('HSA_OVERRIDE_GFX_VERSION')!r}",
        flush=True,
    )
    placement = tuple(
        expert_id // EXPERTS_PER_NODE for expert_id in range(NUM_EXPERTS)
    )
    transport = RCCLRDMAAllToAllTransport(
        placement=placement,
        server_ranks=SERVER_RANKS,
        num_experts=NUM_EXPERTS,
        device=device,
        timeout_ms=args.timeout_ms,
    )

    if rank in SERVER_RANKS:
        while True:
            request = transport.recv_request()
            if request is None:
                break
            if request.layer_id != LAYER_ID:
                raise AssertionError(
                    f"server rank {rank} received layer {request.layer_id}, expected {LAYER_ID}"
                )
            owner = SERVER_RANKS.index(rank)
            expert_start = owner * EXPERTS_PER_NODE
            if request.topk_ids.numel() and not bool(
                (
                    (request.topk_ids >= expert_start)
                    & (request.topk_ids < expert_start + EXPERTS_PER_NODE)
                ).all().item()
            ):
                raise AssertionError(
                    f"server rank {rank} received an expert outside "
                    f"[{expert_start}, {expert_start + EXPERTS_PER_NODE})"
                )
            output = expert_assignment_function(
                request.hidden_states, request.topk_ids, request.topk_weights
            )
            transport.send_response(request, output)
    else:
        stream = torch.cuda.current_stream(device).cuda_stream
        for name, x_cpu, ids_cpu, weights_cpu, rtol, atol in scenarios_for_rank(
            rank, args.hidden
        ):
            transport.submit_request(
                layer_id=LAYER_ID,
                hidden_states=x_cpu.to(device),
                topk_ids=ids_cpu.to(device),
                topk_weights=weights_cpu.to(device),
                stream=stream,
            )
            actual = transport.sync_response().cpu()
            expected = cpu_reference(x_cpu, ids_cpu, weights_cpu)
            if name == "cancellation":
                # Self-proving regression: the old bf16 accumulation chain
                # must deviate from the fp32 reference beyond tolerance on
                # this scenario, or the scenario guards nothing.
                legacy = cpu_reference_bf16_chain(x_cpu, ids_cpu, weights_cpu)
                deviation = float((legacy.float() - expected.float()).abs().max())
                if deviation <= atol:
                    raise AssertionError(
                        f"cancellation scenario does not discriminate: bf16 chain "
                        f"deviates only {deviation} from the fp32 reference"
                    )
            try:
                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
            except AssertionError as error:
                raise AssertionError(f"scenario {name!r} failed: {error}") from error
            print(f"rank {rank}: PASS scenario {name}", flush=True)
        transport.shutdown_servers()
        print(
            f"rank {rank}: PASS all RCCL/RDMA packed dispatch and inverse "
            "route-weighted merge scenarios match the CPU reference",
            flush=True,
        )

    transport.close()
    dist.barrier(device_ids=[local_rank])
    return 0


def main() -> int:
    args = parse_args()
    try:
        return run(args)
    except (AssertionError, IndexError, RuntimeError, TypeError, ValueError) as error:
        print(f"rank {os.environ.get('RANK', '?')}: error: {error}", file=sys.stderr)
        return 2
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
