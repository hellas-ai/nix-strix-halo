#!/usr/bin/env python3
"""CPU test for routing, grouped bf16 compute, and TCP/Gloo request framing."""

from __future__ import annotations

import argparse
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from expert_server import ExpertServer
from transport import TorchDistributedTransport
from weights import make_synthetic_layer


def find_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def naive_partial(
    x: torch.Tensor,
    ids: torch.Tensor,
    routing_weights: torch.Tensor,
    layer: object,
) -> torch.Tensor:
    output = torch.zeros_like(x)
    for token in range(x.shape[0]):
        for route in range(ids.shape[1]):
            global_id = int(ids[token, route])
            if not layer.expert_start <= global_id < layer.expert_stop:
                continue
            local_id = global_id - layer.expert_start
            gate_up = torch.matmul(x[token].to(torch.bfloat16), layer.gate_up[local_id])
            gate, up = gate_up.chunk(2, dim=-1)
            value = torch.matmul(F.silu(gate) * up, layer.down[local_id])
            output[token] += value.float() * routing_weights[token, route]
    return output


def worker(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    layer = make_synthetic_layer(
        expert_start=2,
        local_experts=2,
        hidden=8,
        intermediate=4,
        storage_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        seed=17,
    )
    transport = TorchDistributedTransport(server_rank=1)
    if rank == 1:
        ExpertServer(
            layers={7: layer}, transport=transport, device=torch.device("cpu")
        ).serve()
    else:
        x = torch.tensor(
            [
                [0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, 0.8],
                [-0.2, 0.1, 0.3, -0.4, 0.6, 0.7, -0.8, 0.5],
                [0.9, -0.1, 0.2, 0.3, -0.5, 0.4, 0.6, -0.7],
            ],
            dtype=torch.float32,
        )
        ids = torch.tensor([[0, 2], [3, 2], [1, 3]], dtype=torch.int64)
        routing_weights = torch.tensor(
            [[0.25, 0.75], [0.6, 0.4], [0.1, 0.9]], dtype=torch.float32
        )
        actual = transport.request(
            layer_id=7,
            hidden_states=x,
            topk_ids=ids,
            topk_weights=routing_weights,
        )
        expected = naive_partial(x, ids, routing_weights, layer)
        torch.testing.assert_close(actual, expected, rtol=2.0e-2, atol=2.0e-2)
        transport.shutdown_server()
        print("PASS: TCP/Gloo transport and grouped expert partial match the naive reference")
    dist.barrier()
    dist.destroy_process_group()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="loopback rendezvous port")
    args = parser.parse_args()
    mp.spawn(worker, args=(args.port or find_loopback_port(),), nprocs=2, join=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
