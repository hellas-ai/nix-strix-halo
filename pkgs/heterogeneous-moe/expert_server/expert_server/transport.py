"""Swappable transports for remote expert requests.

``SocketServerTransport`` is a deliberately simple fallback: each request uses
one length-prefixed TCP connection and receives one response. The matching
client moves work into a thread pool so submission is non-blocking from the
dense executor's point of view.

TODO: implement a persistent RoCE/RCCL, libfabric, or verbs transport with
registered pinned-host buffers, batching, backpressure, and request deadlines.
The Strix Halo iGPU has no PeerDirect path to the NIC, so even the production
transport must explicitly stage activations through unified host memory.
"""

from __future__ import annotations

import io
import socket
import struct
import uuid
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import BinaryIO

import torch

from .protocol import (
    AckResponse,
    ErrorResponse,
    ForwardRequest,
    ForwardResponse,
    LoadWeightsRequest,
    Message,
    Request,
    Response,
    message_to_payload,
    payload_to_message,
)


_FRAME_HEADER = struct.Struct("!Q")


@dataclass
class ResponseChannel:
    """Opaque server-side handle used to answer one received request."""

    stream: BinaryIO
    connection: socket.socket

    def close(self) -> None:
        """Close the stream and its underlying connection."""

        try:
            self.stream.close()
        finally:
            self.connection.close()


class Transport(ABC):
    """Server-side transport contract consumed by ``ExpertServer``."""

    @abstractmethod
    def receive(self) -> tuple[Request, ResponseChannel]:
        """Block until the next request and return its response channel."""

    @abstractmethod
    def respond(self, channel: ResponseChannel, response: Response) -> None:
        """Send a terminal response and release the response channel."""

    @abstractmethod
    def close(self) -> None:
        """Stop accepting requests and release transport resources."""


class TransportClient(ABC):
    """Dense-side client contract used by ``RemoteEPWrapperMethod``."""

    @abstractmethod
    def submit_forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        layer_idx: int,
        stream: object | None = None,
    ) -> Future[ForwardResponse]:
        """Submit one partial-expert computation without blocking the caller."""

    @abstractmethod
    def load_weights(self, request: LoadWeightsRequest) -> AckResponse:
        """Synchronously install one layer shard before serving forwards."""

    @abstractmethod
    def close(self) -> None:
        """Release client resources."""


class SocketServerTransport(Transport):
    """Single-request-per-connection TCP fallback transport.

    This server intentionally processes requests serially. It demonstrates the
    transport boundary and host staging, not the final concurrency model.
    """

    def __init__(self, host: str, port: int, backlog: int = 128) -> None:
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind((host, port))
        self._listener.listen(backlog)

    def receive(self) -> tuple[Request, ResponseChannel]:
        connection, _peer = self._listener.accept()
        stream = connection.makefile("rwb", buffering=0)
        channel = ResponseChannel(stream=stream, connection=connection)
        try:
            message = _read_message(stream)
            if not isinstance(message, (ForwardRequest, LoadWeightsRequest)):
                raise TypeError(f"expected request, received {type(message)!r}")
            return message, channel
        except Exception:
            channel.close()
            raise

    def respond(self, channel: ResponseChannel, response: Response) -> None:
        try:
            _write_message(channel.stream, response)
        finally:
            channel.close()

    def close(self) -> None:
        self._listener.close()


class SocketTransportClient(TransportClient):
    """Threaded TCP client with explicit pinned-host staging.

    The worker retains references to submitted CUDA tensors until their copy is
    complete. ``stream`` should be a ``torch.cuda.Stream`` when available. Raw
    HIP/CUDA stream handles are accepted by the API for compatibility with the
    foreign-executor shape, but this fallback cannot safely adopt a raw handle
    and falls back to the current PyTorch stream.
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        timeout: float = 60.0,
        max_in_flight: int = 4,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._executor = ThreadPoolExecutor(
            max_workers=max_in_flight,
            thread_name_prefix=f"remote-ep-{host}-{port}",
        )

    def submit_forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        layer_idx: int,
        stream: object | None = None,
    ) -> Future[ForwardResponse]:
        request_id = uuid.uuid4().hex
        return self._executor.submit(
            self._forward_round_trip,
            request_id,
            layer_idx,
            x,
            topk_ids,
            topk_weights,
            stream,
        )

    def load_weights(self, request: LoadWeightsRequest) -> AckResponse:
        staged = LoadWeightsRequest(
            request_id=request.request_id,
            layer_idx=request.layer_idx,
            experts_start=request.experts_start,
            gate_up=_stage_to_host(request.gate_up),
            down=_stage_to_host(request.down),
            dtype=request.dtype,
            gate_up_scale=_stage_optional_to_host(request.gate_up_scale),
            down_scale=_stage_optional_to_host(request.down_scale),
        )
        response = self._round_trip(staged)
        if isinstance(response, ErrorResponse):
            raise RuntimeError(response.error)
        if not isinstance(response, AckResponse):
            raise TypeError(f"expected AckResponse, received {type(response)!r}")
        return response

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)

    def _forward_round_trip(
        self,
        request_id: str,
        layer_idx: int,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        stream: object | None,
    ) -> ForwardResponse:
        request = ForwardRequest(
            request_id=request_id,
            layer_idx=layer_idx,
            x=_stage_to_host(x, stream),
            topk_ids=_stage_to_host(topk_ids, stream),
            topk_weights=_stage_to_host(topk_weights, stream),
        )
        response = self._round_trip(request)
        if isinstance(response, ErrorResponse):
            raise RuntimeError(response.error)
        if not isinstance(response, ForwardResponse):
            raise TypeError(
                f"expected ForwardResponse, received {type(response)!r}"
            )
        # A pinned response enables an asynchronous host-to-device merge copy.
        output = response.output
        if output.device.type == "cpu" and not output.is_pinned():
            output = output.pin_memory()
        return ForwardResponse(request_id=response.request_id, output=output)

    def _round_trip(self, request: Request) -> Response:
        with socket.create_connection(
            (self.host, self.port), timeout=self.timeout
        ) as connection:
            connection.settimeout(self.timeout)
            with connection.makefile("rwb", buffering=0) as stream:
                _write_message(stream, request)
                message = _read_message(stream)
        if not isinstance(
            message, (ForwardResponse, AckResponse, ErrorResponse)
        ):
            raise TypeError(f"expected response, received {type(message)!r}")
        if message.request_id != request.request_id:
            raise RuntimeError(
                f"response ID {message.request_id} does not match "
                f"request ID {request.request_id}"
            )
        return message


def _stage_optional_to_host(
    tensor: torch.Tensor | None, stream: object | None = None
) -> torch.Tensor | None:
    if tensor is None:
        return None
    return _stage_to_host(tensor, stream)


def _stage_to_host(
    tensor: torch.Tensor, stream: object | None = None
) -> torch.Tensor:
    """Copy a tensor to contiguous pinned host memory.

    TODO: replace per-request allocation and synchronization with a registered
    buffer pool and events owned by the production transport.
    """

    source = tensor.detach().contiguous()
    if source.device.type == "cpu":
        return source if source.is_pinned() else source.pin_memory()

    host = torch.empty_like(source, device="cpu", pin_memory=True)
    if isinstance(stream, torch.cuda.Stream):
        with torch.cuda.stream(stream):
            host.copy_(source, non_blocking=True)
        stream.synchronize()
    else:
        # A raw stream handle cannot be safely reconstructed by this fallback.
        host.copy_(source, non_blocking=True)
        torch.cuda.current_stream(source.device).synchronize()
    return host


def _write_message(stream: BinaryIO, message: Message) -> None:
    buffer = io.BytesIO()
    torch.save(message_to_payload(message), buffer)
    body = buffer.getvalue()
    stream.write(_FRAME_HEADER.pack(len(body)))
    stream.write(body)
    stream.flush()


def _read_message(stream: BinaryIO) -> Message:
    length = _FRAME_HEADER.unpack(_read_exact(stream, _FRAME_HEADER.size))[0]
    # TODO: make the maximum frame size configurable from model dimensions.
    if length > 32 * 1024**3:
        raise ValueError(f"refusing oversized {length}-byte transport frame")
    body = _read_exact(stream, length)
    payload = torch.load(io.BytesIO(body), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("wire payload must be a dictionary")
    return payload_to_message(payload)


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError(f"connection closed with {remaining} bytes remaining")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)
