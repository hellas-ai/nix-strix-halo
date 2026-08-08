"""Remote expert execution service for heterogeneous MoE inference.

This package is an integration scaffold. Its public protocol and transport
interfaces are intentionally small so the TCP fallback can later be replaced
by a RoCE/RCCL-aware implementation.
"""

from .protocol import ForwardRequest, ForwardResponse, LoadWeightsRequest
from .transport import SocketTransportClient, Transport, TransportClient

__all__ = [
    "ForwardRequest",
    "ForwardResponse",
    "LoadWeightsRequest",
    "SocketTransportClient",
    "Transport",
    "TransportClient",
]

