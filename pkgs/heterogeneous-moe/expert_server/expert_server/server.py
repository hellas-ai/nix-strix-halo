"""Command-line expert server for a contiguous heterogeneous-MoE shard."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

import torch

from .engine import ExpertShardEngine
from .kernels import TorchGroupedGemmFallback
from .protocol import (
    AckResponse,
    ErrorResponse,
    ForwardRequest,
    ForwardResponse,
    LoadWeightsRequest,
)
from .transport import SocketServerTransport, Transport


LOG = logging.getLogger("heterogeneous_moe.expert_server")


class ExpertServer:
    """Dispatch transport requests to a device-resident expert engine."""

    def __init__(self, transport: Transport, engine: ExpertShardEngine) -> None:
        self.transport = transport
        self.engine = engine

    def serve_forever(self) -> None:
        """Receive, compute, and respond until interrupted.

        TODO: the socket fallback is serial. A production transport should feed
        a bounded scheduler that batches compatible layer/expert work while
        preserving request IDs and applying backpressure.
        """

        while True:
            request, channel = self.transport.receive()
            try:
                if isinstance(request, LoadWeightsRequest):
                    self.engine.load_weights(request)
                    response = AckResponse(
                        request_id=request.request_id,
                        detail=f"loaded layer {request.layer_idx}",
                    )
                elif isinstance(request, ForwardRequest):
                    output = self.engine.forward(request)
                    response = ForwardResponse(
                        request_id=request.request_id,
                        output=output,
                    )
                else:
                    raise TypeError(f"unsupported request: {type(request)!r}")
            except Exception as error:  # Keep the scaffold service alive.
                LOG.exception("request %s failed", request.request_id)
                response = ErrorResponse(
                    request_id=request.request_id,
                    error=f"{type(error).__name__}: {error}",
                )
            self.transport.respond(channel, response)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for one node-local expert shard."""

    parser = argparse.ArgumentParser(
        description="Serve a contiguous shard of heterogeneous MoE experts."
    )
    parser.add_argument("--experts-start", type=int, required=True)
    parser.add_argument("--experts-count", type=int, required=True)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=1536)
    parser.add_argument("--layers", type=int, default=80)
    parser.add_argument("--dtype", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=29550)
    parser.add_argument(
        "--rank",
        type=int,
        required=True,
        help="Expert-node rank used for logs and future collective transports.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="PyTorch ROCm device (ROCm intentionally uses the cuda: API).",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run one expert server instance."""

    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.experts_start < 0 or args.experts_count <= 0:
        raise SystemExit("expert range must have a non-negative start and count > 0")
    if args.hidden <= 0 or args.intermediate <= 0 or args.layers <= 0:
        raise SystemExit("hidden, intermediate, and layers must be positive")

    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit("expert execution requires a ROCm cuda: device")
    torch.cuda.set_device(device)

    # TODO: select the future fp8 grouped-GEMM implementation from an argument.
    kernel = TorchGroupedGemmFallback()
    engine = ExpertShardEngine(
        experts_start=args.experts_start,
        experts_count=args.experts_count,
        hidden=args.hidden,
        intermediate=args.intermediate,
        layers=args.layers,
        storage_dtype=args.dtype,
        device=device,
        kernel=kernel,
    )
    transport = SocketServerTransport(args.host, args.port)
    server = ExpertServer(transport, engine)
    LOG.info(
        "rank %d listening on %s:%d for experts [%d, %d) on %s",
        args.rank,
        args.host,
        args.port,
        args.experts_start,
        args.experts_start + args.experts_count,
        device,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOG.info("rank %d stopping", args.rank)
    finally:
        transport.close()


if __name__ == "__main__":
    main()
