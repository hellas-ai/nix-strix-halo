"""Typed messages for the expert-server transport boundary.

The dataclasses are converted to primitive dictionaries before serialization.
That keeps the wire representation independent from Python import paths and
makes it easier to replace ``torch.save`` with a production protocol later.
Only trusted cluster peers should use the scaffold protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, TypeAlias

import torch


PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class ForwardRequest:
    """Execute the locally owned routes for one MoE layer.

    ``x`` has shape ``[tokens, hidden]``. ``topk_ids`` and ``topk_weights``
    have shape ``[tokens, top_k]``. A dense-side client may mask routes for
    other nodes with expert ID ``-1``.
    """

    request_id: str
    layer_idx: int
    x: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor


@dataclass(frozen=True)
class ForwardResponse:
    """A router-weighted partial output with shape ``[tokens, hidden]``."""

    request_id: str
    output: torch.Tensor


@dataclass(frozen=True)
class LoadWeightsRequest:
    """Install one layer's contiguous expert shard on the server.

    ``gate_up`` is ``[experts, 2 * intermediate, hidden]`` and ``down`` is
    ``[experts, hidden, intermediate]``. Scale tensors are deliberately
    opaque until the fp8 kernel and checkpoint format are selected.
    """

    request_id: str
    layer_idx: int
    experts_start: int
    gate_up: torch.Tensor
    down: torch.Tensor
    dtype: str
    gate_up_scale: torch.Tensor | None = None
    down_scale: torch.Tensor | None = None


@dataclass(frozen=True)
class AckResponse:
    """A successful control-plane response."""

    request_id: str
    detail: str


@dataclass(frozen=True)
class ErrorResponse:
    """An error returned to the requesting client."""

    request_id: str
    error: str


Request: TypeAlias = ForwardRequest | LoadWeightsRequest
Response: TypeAlias = ForwardResponse | AckResponse | ErrorResponse
Message: TypeAlias = Request | Response


def message_to_payload(message: Message) -> dict[str, Any]:
    """Convert a typed message to a primitive, versioned payload."""

    common: dict[str, Any] = {
        "version": PROTOCOL_VERSION,
        "request_id": message.request_id,
    }
    if isinstance(message, ForwardRequest):
        return common | {
            "kind": "forward",
            "layer_idx": message.layer_idx,
            "x": message.x,
            "topk_ids": message.topk_ids,
            "topk_weights": message.topk_weights,
        }
    if isinstance(message, LoadWeightsRequest):
        return common | {
            "kind": "load_weights",
            "layer_idx": message.layer_idx,
            "experts_start": message.experts_start,
            "gate_up": message.gate_up,
            "down": message.down,
            "dtype": message.dtype,
            "gate_up_scale": message.gate_up_scale,
            "down_scale": message.down_scale,
        }
    if isinstance(message, ForwardResponse):
        return common | {"kind": "forward_result", "output": message.output}
    if isinstance(message, AckResponse):
        return common | {"kind": "ack", "detail": message.detail}
    if isinstance(message, ErrorResponse):
        return common | {"kind": "error", "error": message.error}
    raise TypeError(f"unsupported message type: {type(message)!r}")


def payload_to_message(payload: Mapping[str, Any]) -> Message:
    """Validate the protocol envelope and construct its typed message."""

    version = int(payload.get("version", -1))
    if version != PROTOCOL_VERSION:
        raise ValueError(
            f"protocol version {version} is unsupported; expected {PROTOCOL_VERSION}"
        )

    kind = str(payload["kind"])
    request_id = str(payload["request_id"])
    if kind == "forward":
        return ForwardRequest(
            request_id=request_id,
            layer_idx=int(payload["layer_idx"]),
            x=_require_tensor(payload, "x"),
            topk_ids=_require_tensor(payload, "topk_ids"),
            topk_weights=_require_tensor(payload, "topk_weights"),
        )
    if kind == "load_weights":
        return LoadWeightsRequest(
            request_id=request_id,
            layer_idx=int(payload["layer_idx"]),
            experts_start=int(payload["experts_start"]),
            gate_up=_require_tensor(payload, "gate_up"),
            down=_require_tensor(payload, "down"),
            dtype=str(payload["dtype"]),
            gate_up_scale=_optional_tensor(payload, "gate_up_scale"),
            down_scale=_optional_tensor(payload, "down_scale"),
        )
    if kind == "forward_result":
        return ForwardResponse(
            request_id=request_id,
            output=_require_tensor(payload, "output"),
        )
    if kind == "ack":
        return AckResponse(request_id=request_id, detail=str(payload["detail"]))
    if kind == "error":
        return ErrorResponse(request_id=request_id, error=str(payload["error"]))
    raise ValueError(f"unknown message kind: {kind!r}")


def _require_tensor(payload: Mapping[str, Any], key: str) -> torch.Tensor:
    value = payload[key]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"payload field {key!r} must be a tensor")
    return value


def _optional_tensor(
    payload: Mapping[str, Any], key: str
) -> torch.Tensor | None:
    value = payload.get(key)
    if value is not None and not isinstance(value, torch.Tensor):
        raise TypeError(f"payload field {key!r} must be a tensor or None")
    return value

