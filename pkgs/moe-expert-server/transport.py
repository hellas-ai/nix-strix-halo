"""Transport boundary for expert requests.

The Gloo implementation is deliberately simple and serialized.  It is useful
for CPU correctness checks and protocol bring-up.  The production RCCL/RDMA
collective belongs behind the same interface; raw verbs are intentionally out
of scope here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from threading import Lock
import time
from typing import Mapping, Sequence

import torch
import torch.distributed as dist


REQUEST = 1
STOP = 2
HEADER_TAG = 4100
X_TAG = 4101
IDS_TAG = 4102
WEIGHTS_TAG = 4103
RESPONSE_HEADER_TAG = 4104
RESPONSE_TAG = 4105

IDLE = 0
# Every RCCL control row carries a v2-family opcode so that ANY v1 row seen by
# v2 code -- and vice versa, since v1 code rejects unknown opcodes -- raises
# on every rank immediately after the control gather, before any
# variable-split collective.  ERROR_V2 lets a rank whose client-side request
# validation failed abort the whole dispatch with consensus.
IDLE_V2 = 10
REQUEST_V2 = 11
STOP_V2 = 12
ERROR_V2 = 13
CONTROL_FIELDS = 6
# HARDWARE-TUNABLE: two slots are sufficient for the wrapper's one-in-flight
# contract.  Increase only together with request-handle/multi-flight support.
DEFAULT_BUFFER_SLOTS = 2


@dataclass(frozen=True)
class ExpertRequest:
    """Transport envelope around the required three-tensor payload."""

    request_id: int
    layer_id: int
    client_rank: int
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor


class ExpertTransport(ABC):
    """Server-side transport contract, independent of TCP, RCCL, or RDMA."""

    @abstractmethod
    def recv_request(self) -> ExpertRequest | None:
        """Receive the next request, or return ``None`` after a stop message."""

    @abstractmethod
    def send_response(self, request: ExpertRequest, output: torch.Tensor) -> None:
        """Return the combined local ``[T, hidden]`` partial to its client."""

    def close(self) -> None:
        """Release transport resources."""


class TorchDistributedTransport(ExpertTransport):
    """Serialized TCP/Gloo reference transport using torch.distributed p2p.

    Payloads are staged as CPU float32 so this path works without ROCm and can
    be checked on a laptop.  One client may have only one in-flight request to
    a given server.  This is a reference protocol, not a performance design.
    """

    def __init__(self, *, server_rank: int) -> None:
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized first")
        self.server_rank = server_rank
        self._next_request_id = 1

    def recv_request(self) -> ExpertRequest | None:
        header = torch.empty(6, dtype=torch.int64)
        client_rank = dist.recv(header, src=None, tag=HEADER_TAG)
        opcode, request_id, layer_id, tokens, hidden, top_k = map(int, header.tolist())
        if opcode == STOP:
            return None
        if opcode != REQUEST:
            raise RuntimeError(f"unknown expert protocol opcode {opcode}")
        if tokens < 0 or hidden <= 0 or top_k <= 0:
            raise RuntimeError(f"invalid request dimensions {(tokens, hidden, top_k)}")

        x = torch.empty((tokens, hidden), dtype=torch.float32)
        topk_ids = torch.empty((tokens, top_k), dtype=torch.int64)
        topk_weights = torch.empty((tokens, top_k), dtype=torch.float32)
        dist.recv(x, src=client_rank, tag=X_TAG)
        dist.recv(topk_ids, src=client_rank, tag=IDS_TAG)
        dist.recv(topk_weights, src=client_rank, tag=WEIGHTS_TAG)
        return ExpertRequest(
            request_id=request_id,
            layer_id=layer_id,
            client_rank=client_rank,
            hidden_states=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )

    def send_response(self, request: ExpertRequest, output: torch.Tensor) -> None:
        if output.ndim != 2:
            raise ValueError("expert response must have shape [tokens, hidden]")
        header = torch.tensor(
            [request.request_id, output.shape[0], output.shape[1]], dtype=torch.int64
        )
        dist.send(header, dst=request.client_rank, tag=RESPONSE_HEADER_TAG)
        dist.send(
            output.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            dst=request.client_rank,
            tag=RESPONSE_TAG,
        )

    def request(
        self,
        *,
        layer_id: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Synchronous client helper used only by the reference correctness test."""

        if hidden_states.ndim != 2 or topk_ids.ndim != 2:
            raise ValueError("expected hidden_states[T,H] and topk_ids[T,k]")
        if topk_ids.shape != topk_weights.shape or topk_ids.shape[0] != hidden_states.shape[0]:
            raise ValueError("routing shapes do not match hidden states")
        request_id = self._next_request_id
        self._next_request_id += 1
        header = torch.tensor(
            [
                REQUEST,
                request_id,
                layer_id,
                hidden_states.shape[0],
                hidden_states.shape[1],
                topk_ids.shape[1],
            ],
            dtype=torch.int64,
        )
        dist.send(header, dst=self.server_rank, tag=HEADER_TAG)
        dist.send(
            hidden_states.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            dst=self.server_rank,
            tag=X_TAG,
        )
        dist.send(
            topk_ids.detach().to(device="cpu", dtype=torch.int64).contiguous(),
            dst=self.server_rank,
            tag=IDS_TAG,
        )
        dist.send(
            topk_weights.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            dst=self.server_rank,
            tag=WEIGHTS_TAG,
        )
        response_header = torch.empty(3, dtype=torch.int64)
        dist.recv(response_header, src=self.server_rank, tag=RESPONSE_HEADER_TAG)
        response_id, tokens, hidden = map(int, response_header.tolist())
        if response_id != request_id:
            raise RuntimeError(
                f"response ID {response_id} does not match request ID {request_id}"
            )
        output = torch.empty((tokens, hidden), dtype=torch.float32)
        dist.recv(output, src=self.server_rank, tag=RESPONSE_TAG)
        return output.to(device=hidden_states.device, dtype=hidden_states.dtype)

    def shutdown_server(self) -> None:
        header = torch.tensor([STOP, 0, 0, 0, 0, 0], dtype=torch.int64)
        dist.send(header, dst=self.server_rank, tag=HEADER_TAG)


def sorted_remote_assignments(
    topk_ids: torch.Tensor, owner_rank_lookup: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Filter routes to remote experts and sort them by destination rank.

    Negative expert IDs are padding and experts without a placement entry
    (owner ``-1``) stay hot on the client; neither produces an assignment row.
    Returns the token indices, route slots, and destination ranks of the
    surviving assignments after a stable destination sort, so equal
    (destination, token) pairs are consecutive for ``build_unique_pairs``.
    """

    ids = topk_ids.to(torch.long)
    positive = ids >= 0
    if bool((positive & (ids >= owner_rank_lookup.numel())).any().item()):
        bad = int(ids[positive & (ids >= owner_rank_lookup.numel())][0].item())
        raise IndexError(f"routed expert ID {bad} is outside the placement map")
    safe_ids = torch.where(positive, ids, torch.zeros_like(ids))
    owners = owner_rank_lookup.index_select(0, safe_ids.reshape(-1)).view_as(ids)
    remote = positive & (owners >= 0)
    token_indices, route_slots = torch.nonzero(remote, as_tuple=True)
    destinations = owners[token_indices, route_slots]
    order = torch.argsort(destinations, stable=True)
    return (
        token_indices.index_select(0, order),
        route_slots.index_select(0, order),
        destinations.index_select(0, order),
    )


def build_unique_pairs(
    destinations: torch.Tensor,
    token_indices: torch.Tensor,
    world_size: int,
    *,
    validate: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deduplicate destination-sorted (destination, token) assignment pairs.

    ``destinations`` must come from a stable sort so duplicate pairs are
    consecutive; boundary detection then keeps ``unique_consecutive``
    first-occurrence order, which preserves per-destination contiguity.
    Returns the per-destination unique-pair counts ``[world_size]``, the
    destination-local pair index of every assignment ``[A]`` (the int32 wire
    format), and one retained token index per unique pair ``[U]`` for the
    origin-side combine reduction.
    """

    if destinations.ndim != 1 or destinations.shape != token_indices.shape:
        raise ValueError("destinations and token_indices must be 1-D of equal length")
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if validate and destinations.numel():
        if int(destinations.min().item()) < 0 or int(destinations.max().item()) >= world_size:
            raise ValueError(f"destinations must be within [0, {world_size})")
    boundary = torch.ones_like(destinations, dtype=torch.bool)
    if destinations.numel():
        boundary[1:] = (destinations[1:] != destinations[:-1]) | (
            token_indices[1:] != token_indices[:-1]
        )
    first = torch.nonzero(boundary, as_tuple=True)[0]
    unique_counts = torch.bincount(
        destinations.index_select(0, first), minlength=world_size
    )
    offsets = torch.cumsum(unique_counts, dim=0) - unique_counts
    pair_of_assignment = torch.cumsum(boundary.to(torch.int64), dim=0) - 1
    pair_of_assignment = pair_of_assignment - offsets.index_select(0, destinations)
    token_of_pair = token_indices.index_select(0, first)
    return unique_counts, pair_of_assignment, token_of_pair


def pack_assignment_tensors(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    owner_rank_lookup: torch.Tensor,
    world_size: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Pure packing core of the v2 dispatch: no buffers and no collectives.

    Returns per-destination assignment counts ``[world_size]`` and unique-pair
    counts ``[world_size]``, the deduped hidden rows ``[U, H]``, the
    per-assignment expert ids ``[A]``, fp32 route weights ``[A]``, int32
    destination-local pair indices ``[A]``, and one retained token index per
    unique pair ``[U]``.
    """

    token_indices, route_slots, destinations = sorted_remote_assignments(
        topk_ids, owner_rank_lookup
    )
    unique_counts, pair_of_assignment, token_of_pair = build_unique_pairs(
        destinations,
        token_indices,
        world_size,
        # ``sorted_remote_assignments`` derives destinations from the
        # validated owner-rank lookup.  Re-reading min/max here would add two
        # device synchronizations to every forward.
        validate=False,
    )
    assignment_counts = torch.bincount(destinations, minlength=world_size)
    send_x = hidden_states.index_select(0, token_of_pair)
    send_ids = topk_ids[token_indices, route_slots].to(torch.int64)
    send_weights = topk_weights[token_indices, route_slots].to(torch.float32)
    send_pairs = pair_of_assignment.to(torch.int32)
    return (
        assignment_counts,
        unique_counts,
        send_x,
        send_ids,
        send_weights,
        send_pairs,
        token_of_pair,
    )


def pack_count_vector(
    assignment_counts: Sequence[int], unique_counts: Sequence[int]
) -> torch.Tensor:
    """Pack per-destination assignment/unique counts destination-major.

    The flattened ``[world_size, 2]`` layout ``[a0, u0, a1, u1, ...]`` is the
    single counts-exchange payload; receivers read it source-major.
    """

    if len(assignment_counts) != len(unique_counts):
        raise ValueError("assignment and unique count vectors must have equal length")
    return torch.stack(
        (
            torch.tensor(assignment_counts, dtype=torch.int64),
            torch.tensor(unique_counts, dtype=torch.int64),
        ),
        dim=1,
    ).reshape(-1)


def unpack_count_vector(
    packed: torch.Tensor, world_size: int
) -> tuple[list[int], list[int]]:
    """Split a received counts payload into assignment and unique splits."""

    if packed.numel() != 2 * world_size:
        raise ValueError(
            f"counts payload has {packed.numel()} fields, expected {2 * world_size}"
        )
    rows = packed.view(world_size, 2).cpu().tolist()
    return [int(row[0]) for row in rows], [int(row[1]) for row in rows]


def check_control_opcodes(controls: Sequence[Sequence[int]]) -> None:
    """Validate gathered control rows before any payload collective.

    Every rank advertises a v2-family opcode (idle, request, stop, or error),
    so any other row means a mismatched deployment and fails every rank before
    the variable-split collectives; v1 code likewise rejects these opcodes as
    unknown, so a mixed deployment fails loudly in both directions.  An
    advertised ``ERROR_V2`` row means a peer failed client-side request
    validation; all ranks then abort the dispatch together.
    """

    unknown = [
        int(row[0])
        for row in controls
        if int(row[0]) not in (IDLE_V2, REQUEST_V2, STOP_V2, ERROR_V2)
    ]
    if unknown:
        raise RuntimeError(
            f"unknown or mismatched RCCL expert protocol opcode(s) {unknown}; "
            "all ranks must run the same protocol version"
        )
    if any(int(row[0]) == ERROR_V2 for row in controls):
        raise RuntimeError(
            "a rank reported an invalid client request; aborting the "
            "collective dispatch on all ranks"
        )


def check_combine_consensus(
    error_flags: int, local_error: BaseException | None
) -> None:
    """Enforce the post-reverse error consensus on every rank.

    ``error_flags`` is the world-wide OR (an ``all_reduce`` MAX) of the
    per-rank combine error flags.  If any rank flagged a failure, no rank may
    return a result from this forward: the locally failing rank re-raises its
    own error, and every other rank raises a peer-failure error.
    """

    if not error_flags:
        return
    if local_error is not None:
        raise local_error
    raise RuntimeError(
        "another rank failed during the combine; discarding the partial result"
    )


def rebase_pair_indices(
    pair_indices: torch.Tensor,
    assignment_splits: Sequence[int],
    unique_splits: Sequence[int],
) -> torch.Tensor:
    """Rebase received pair indices into the concatenated ``[U, H]`` rows.

    Pair indices travel per-assignment, local to their (origin, destination)
    slice.  Received unique-hidden slices are concatenated source-major, so
    each origin's indices shift by the exclusive prefix sum of the received
    unique counts.  Indices are bounds-checked against both their origin's
    unique count and the total received unique rows; a corrupt index must
    raise here, before it can silently gather another origin's activations.
    """

    if len(assignment_splits) != len(unique_splits):
        raise ValueError("assignment and unique split vectors must have equal length")
    if pair_indices.numel() != sum(int(count) for count in assignment_splits):
        raise ValueError("pair index count does not match the assignment splits")
    device = pair_indices.device
    world_size = len(assignment_splits)
    assignments = torch.tensor(assignment_splits, dtype=torch.int64, device=device)
    uniques = torch.tensor(unique_splits, dtype=torch.int64, device=device)
    offsets = torch.cumsum(uniques, dim=0) - uniques
    sources = torch.repeat_interleave(
        torch.arange(world_size, dtype=torch.int64, device=device), assignments
    )
    local = pair_indices.to(torch.int64)
    limits = uniques.index_select(0, sources)
    invalid = (local < 0) | (local >= limits)
    rebased = local + offsets.index_select(0, sources)
    total_unique = sum(int(count) for count in unique_splits)
    invalid |= (rebased < 0) | (rebased >= total_unique)
    if bool(invalid.any().item()):
        raise IndexError("rebased pair index is outside the received unique rows")
    return rebased


class RCCLRDMAAllToAllTransport(ExpertTransport):
    """Packed RCCL all-to-all transport over the configured NCCL net plugin.

    Every process in ``group`` calls the same dispatch and combine collectives.
    A dense/client rank contributes a local request, while an expert-server rank
    contributes an empty split vector.  Dispatch dedups remote top-k assignments
    into one hidden row per unique (destination, token) pair, groups rows by
    owner rank, and exchanges hidden states, per-assignment global expert IDs,
    route weights, and destination-local pair indices.  The server gathers the
    unique rows back to one row per assignment for the expert kernel and
    pre-reduces the route-weighted assignment outputs to unique-pair rows in
    fp32 before the inverse exchange.  The origin retains one token index per
    unique pair and uses ``index_add`` to merge the returned rows into
    ``[T, H]``.

    ``server_ranks[node_id]`` separates logical placement IDs from distributed
    ranks.  It supports the production paired layout (dense ranks plus one M1
    server rank per node) and the four-rank co-resident correctness layout used
    by the fabric benchmark.  NCCL/RCCL tensors always remain on the GPU; host
    bounce, verbs, HCA, and GID selection belong to RCCL and aws-ofi-nccl.

    Failure contract: the uniform collective sequence ends with one reverse
    byte exchange whose per-peer segments include an error byte.  This gives
    every rank the world-wide OR without a separate flag collective.  A
    client-side packing error discovered inside the dispatch
    worker (an out-of-range expert ID) is advertised as an ``ERROR_V2``
    control row so every rank aborts together before the payload collectives.
    A post-payload error (pair-index rebase corruption, an invalid expert
    response, or a server compute failure reported via ``fail_response``)
    still runs the reverse exchange with zero rows of the correct shape; if
    any rank then flags an error, every rank poisons and raises before any
    origin merges or returns rows, so no rank returns a silent partial
    result.  Pre-entry validation (zero tokens, bad shapes/dtypes/devices)
    raises synchronously before the control gather on the offending rank
    only, poisons that instance, and leaves peers to fail by timeout; client
    code must stay symmetric so this cannot happen on one rank alone.  Any
    collective timeout or worker failure poisons the instance: it keeps its
    in-flight state and every later ``submit_request``/``recv_request``/
    ``send_response``/``sync_response`` raises immediately; recovery requires
    a process restart.
    """

    @dataclass
    class _BufferSlot:
        tensors: dict[str, torch.Tensor]

    @dataclass
    class _Exchange:
        slot: "RCCLRDMAAllToAllTransport._BufferSlot"
        request_id: int
        layer_id: int
        tokens: int
        hidden: int
        send_counts: list[int]
        receive_counts: list[int]
        send_unique_counts: list[int]
        receive_unique_counts: list[int]
        send_token_indices: torch.Tensor
        received_x: torch.Tensor
        received_ids: torch.Tensor
        received_weights: torch.Tensor
        received_pair_indices: torch.Tensor
        stream: torch.cuda.Stream | None
        stopped: bool = False
        response_rows: torch.Tensor | None = None
        dispatch_error: BaseException | None = None

    def __init__(
        self,
        *,
        placement: Mapping[int, int] | Sequence[int | None] | None = None,
        server_ranks: Sequence[int] | None = None,
        num_experts: int | None = None,
        device: torch.device | str | None = None,
        group: dist.ProcessGroup | None = None,
        timeout_ms: int = 30_000,
        buffer_slots: int = DEFAULT_BUFFER_SLOTS,
        timing: bool = False,
    ) -> None:
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        if buffer_slots <= 0:
            raise ValueError("buffer_slots must be positive")
        if not torch.cuda.is_available() or torch.version.hip is None:
            raise RuntimeError(
                "RCCL/RDMA transport requires a PyTorch ROCm build and a visible GPU"
            )

        if device is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("RCCL/NCCL transport tensors must use a CUDA/HIP device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(self.device)

        self._owns_default_group = False
        if not dist.is_initialized():
            if group is not None:
                raise RuntimeError("an explicit process group requires initialized distributed")
            # PyTorch names the backend "nccl"; ROCm resolves it to RCCL.
            dist.init_process_group(
                backend="nccl", timeout=timedelta(milliseconds=timeout_ms)
            )
            self._owns_default_group = True
        self.group = dist.group.WORLD if group is None else group
        if str(dist.get_backend(self.group)).lower() != "nccl":
            raise RuntimeError(
                f"RCCL/RDMA transport requires backend='nccl', got "
                f"{dist.get_backend(self.group)!s}"
            )
        self.rank = dist.get_rank(self.group)
        self.world_size = dist.get_world_size(self.group)
        # Counts and opcodes are only a few hundred host bytes.  Sending them
        # through RCCL serializes a GPU kernel and OFI launch with the data
        # plane, which dominates small MoE forwards on a shared iGPU.  A
        # dedicated Gloo control group leaves activation payloads on RCCL/OFI
        # verbs while exchanging these host-resident fields directly.
        self._control_group = dist.new_group(
            ranks=dist.get_process_group_ranks(self.group),
            backend="gloo",
            timeout=timedelta(milliseconds=timeout_ms),
            use_local_synchronization=True,
        )
        self.timeout_ms = timeout_ms
        self._timing_enabled = timing
        self._last_timing: dict[str, float] = {}

        if server_ranks is None:
            server_ranks = tuple(range(self.world_size))
        self.server_ranks = tuple(int(rank) for rank in server_ranks)
        if not self.server_ranks:
            raise ValueError("server_ranks cannot be empty")
        if len(set(self.server_ranks)) != len(self.server_ranks):
            raise ValueError("server_ranks must be unique")
        if min(self.server_ranks) < 0 or max(self.server_ranks) >= self.world_size:
            raise ValueError(
                f"server_ranks {self.server_ranks} are outside world size {self.world_size}"
            )

        self._owner_rank_lookup = self._make_owner_lookup(placement, num_experts)
        self._slots = [self._BufferSlot({}) for _ in range(buffer_slots)]
        self._next_slot = 0
        self._next_request_id = 1
        self._pending: RCCLRDMAAllToAllTransport._Exchange | None = None
        self._dispatch_future: Future[RCCLRDMAAllToAllTransport._Exchange] | None = None
        self._active = False
        self._failure: BaseException | None = None
        self._state_lock = Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"rccl-dispatch-rank-{self.rank}"
        )

    def _make_owner_lookup(
        self,
        placement: Mapping[int, int] | Sequence[int | None] | None,
        num_experts: int | None,
    ) -> torch.Tensor:
        if placement is None:
            if num_experts not in (None, 0):
                raise ValueError("num_experts requires a placement map")
            return torch.empty(0, dtype=torch.long, device=self.device)
        if isinstance(placement, Mapping):
            maximum = max((int(expert_id) for expert_id in placement), default=-1)
            size = maximum + 1 if num_experts is None else num_experts
            items = placement.items()
        else:
            size = len(placement)
            if num_experts is not None and num_experts != size:
                raise ValueError(
                    f"placement has {size} entries, but num_experts={num_experts}"
                )
            items = enumerate(placement)
        if size < 0:
            raise ValueError("num_experts cannot be negative")
        lookup = torch.full((size,), -1, dtype=torch.long, device=self.device)
        for expert_id, owner in items:
            expert_id = int(expert_id)
            if not 0 <= expert_id < size:
                raise ValueError(f"expert ID {expert_id} is outside [0, {size})")
            if owner is None:
                continue
            owner = int(owner)
            if not 0 <= owner < len(self.server_ranks):
                raise ValueError(
                    f"expert {expert_id} owner {owner} has no server rank mapping"
                )
            lookup[expert_id] = self.server_ranks[owner]
        return lookup

    @staticmethod
    def _capacity(rows: int) -> int:
        # HARDWARE-TUNABLE: geometric growth avoids allocator churn under
        # changing decode batches.  Exact-size buffers save memory but cost more
        # HIP allocations; benchmark both policies on the target workload.
        return max(1, 1 << max(0, rows - 1).bit_length())

    def _buffer(
        self,
        slot: _BufferSlot,
        name: str,
        rows: int,
        trailing_shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        existing = slot.tensors.get(name)
        required_shape = (self._capacity(rows), *trailing_shape)
        if (
            existing is None
            or existing.dtype != dtype
            or existing.device != self.device
            or existing.shape[1:] != trailing_shape
            or existing.shape[0] < rows
        ):
            existing = torch.empty(required_shape, dtype=dtype, device=self.device)
            slot.tensors[name] = existing
        return existing.narrow(0, 0, rows)

    def _take_slot(self) -> _BufferSlot:
        slot = self._slots[self._next_slot]
        self._next_slot = (self._next_slot + 1) % len(self._slots)
        return slot

    def _wait(self, work: dist.Work) -> None:
        completed = work.wait(timeout=timedelta(milliseconds=self.timeout_ms))
        if completed is False:
            raise RuntimeError(
                f"RCCL collective timed out after {self.timeout_ms} ms on rank {self.rank}"
            )

    def _stream_from_handle(self, stream: int | None) -> torch.cuda.Stream | None:
        if stream is None:
            return None
        return torch.cuda.ExternalStream(stream, device=self.device)

    def _control(
        self,
        slot: _BufferSlot,
        *,
        opcode: int,
        request_id: int,
        layer_id: int,
        hidden_states: torch.Tensor | None,
        topk_ids: torch.Tensor | None,
        send_counts: list[int],
        send_unique_counts: list[int],
    ) -> tuple[torch.Tensor, list[list[int]], list[int], list[int]]:
        fields = CONTROL_FIELDS + 2 * self.world_size
        tokens = 0 if hidden_states is None else hidden_states.shape[0]
        hidden = 0 if hidden_states is None else hidden_states.shape[1]
        top_k = 0 if topk_ids is None else topk_ids.shape[1]
        local = torch.tensor(
            [
                opcode,
                request_id,
                layer_id,
                tokens,
                hidden,
                top_k,
                *send_counts,
                *send_unique_counts,
            ],
            dtype=torch.int64,
        )
        gathered = torch.empty(
            self.world_size * fields,
            dtype=torch.int64,
        )
        work = dist.all_gather_into_tensor(
            gathered, local, group=self._control_group, async_op=True
        )
        self._wait(work)
        rows = gathered.view(self.world_size, fields)
        # One host conversion supplies opcodes and both count columns.
        host_rows = rows.tolist()
        receive_counts = [
            int(row[CONTROL_FIELDS + self.rank]) for row in host_rows
        ]
        receive_unique_counts = [
            int(row[CONTROL_FIELDS + self.world_size + self.rank])
            for row in host_rows
        ]
        return (
            local,
            [row[:CONTROL_FIELDS] for row in host_rows],
            receive_counts,
            receive_unique_counts,
        )

    def _validate_local_request(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> None:
        if hidden_states.ndim != 2 or topk_ids.ndim != 2:
            raise ValueError("expected hidden_states[T,H] and topk_ids[T,k]")
        if topk_ids.shape != topk_weights.shape:
            raise ValueError("topk_ids and topk_weights must have the same shape")
        if topk_ids.shape[0] != hidden_states.shape[0]:
            raise ValueError("routing token count does not match hidden states")
        if hidden_states.device != self.device:
            raise ValueError(
                f"hidden states are on {hidden_states.device}, expected {self.device}"
            )
        if topk_ids.device != self.device or topk_weights.device != self.device:
            raise ValueError("all RCCL request tensors must be on the transport device")
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError("RCCL expert activations must be bfloat16")
        if topk_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("topk_ids must be int32 or int64")
        if not topk_weights.dtype.is_floating_point:
            raise TypeError("topk_weights must be floating point")
        if self._owner_rank_lookup.numel() == 0:
            raise RuntimeError("a dense/client request requires a placement map")

    def _pack_assignments(
        self,
        slot: _BufferSlot,
        hidden_states: torch.Tensor | None,
        topk_ids: torch.Tensor | None,
        topk_weights: torch.Tensor | None,
        hidden: int,
    ) -> tuple[
        list[int],
        list[int],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if hidden_states is None or topk_ids is None or topk_weights is None:
            empty_x = self._buffer(slot, "dispatch_send_x", 0, (hidden,), torch.bfloat16)
            empty_ids = self._buffer(slot, "dispatch_send_ids", 0, (), torch.int64)
            empty_weights = self._buffer(
                slot, "dispatch_send_weights", 0, (), torch.float32
            )
            empty_pairs = self._buffer(
                slot, "dispatch_send_pair_indices", 0, (), torch.int32
            )
            empty_tokens = self._buffer(slot, "send_token_indices", 0, (), torch.int64)
            return (
                [0] * self.world_size,
                [0] * self.world_size,
                empty_x,
                empty_ids,
                empty_weights,
                empty_pairs,
                empty_tokens,
            )

        (
            counts_tensor,
            unique_counts_tensor,
            packed_x,
            packed_ids,
            packed_weights,
            packed_pairs,
            token_of_pair,
        ) = pack_assignment_tensors(
            hidden_states,
            topk_ids,
            topk_weights,
            self._owner_rank_lookup,
            self.world_size,
        )
        host_counts = torch.stack(
            (counts_tensor, unique_counts_tensor), dim=1
        ).cpu().tolist()
        send_counts = [int(row[0]) for row in host_counts]
        send_unique_counts = [int(row[1]) for row in host_counts]
        assignments = packed_ids.numel()
        uniques = token_of_pair.numel()
        saved_tokens = self._buffer(
            slot, "send_token_indices", uniques, (), torch.int64
        )
        if uniques:
            saved_tokens.copy_(token_of_pair)
        return (
            send_counts,
            send_unique_counts,
            packed_x,
            packed_ids,
            packed_weights,
            packed_pairs,
            saved_tokens,
        )

    def _exchange_counts(
        self,
        slot: _BufferSlot,
        send_counts: list[int],
        send_unique_counts: list[int],
    ) -> tuple[list[int], list[int]]:
        send = self._buffer(slot, "send_counts", 2 * self.world_size, (), torch.int64)
        receive = self._buffer(
            slot, "receive_counts", 2 * self.world_size, (), torch.int64
        )
        send.copy_(pack_count_vector(send_counts, send_unique_counts).to(self.device))
        work = dist.all_to_all_single(receive, send, group=self.group, async_op=True)
        self._wait(work)
        return unpack_count_vector(receive, self.world_size)

    def _dispatch(
        self,
        *,
        opcode: int,
        request_id: int,
        layer_id: int,
        hidden_states: torch.Tensor | None,
        topk_ids: torch.Tensor | None,
        topk_weights: torch.Tensor | None,
        stream_handle: int | None,
    ) -> _Exchange:
        timing_enabled = getattr(self, "_timing_enabled", False)
        dispatch_started = time.perf_counter() if timing_enabled else 0.0
        route_finished = control_finished = exchange_finished = 0.0
        torch.cuda.set_device(self.device)
        slot = self._take_slot()
        stream = self._stream_from_handle(stream_handle)
        context = torch.cuda.stream(stream) if stream is not None else torch.cuda.device(self.device)
        with context:
            # Predictable client-side validation failures (for example an
            # out-of-range expert ID) must not skip the control gather: the
            # rank advertises ERROR_V2 instead so every rank aborts together
            # before the payload collectives.
            local_error: BaseException | None = None
            packed: tuple[
                list[int],
                list[int],
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ] | None = None
            send_counts = [0] * self.world_size
            send_unique_counts = [0] * self.world_size
            if hidden_states is not None:
                try:
                    packed = self._pack_assignments(
                        slot,
                        hidden_states,
                        topk_ids,
                        topk_weights,
                        hidden_states.shape[1],
                    )
                    send_counts, send_unique_counts = packed[:2]
                except (IndexError, ValueError) as error:
                    local_error = error
                    opcode = ERROR_V2
            if timing_enabled:
                route_finished = time.perf_counter()
            _, controls, receive_counts, receive_unique_counts = self._control(
                slot,
                opcode=opcode,
                request_id=request_id,
                layer_id=layer_id,
                hidden_states=hidden_states,
                topk_ids=topk_ids,
                send_counts=send_counts,
                send_unique_counts=send_unique_counts,
            )
            if timing_enabled:
                control_finished = time.perf_counter()
            try:
                check_control_opcodes(controls)
            except RuntimeError:
                if local_error is not None:
                    raise local_error
                raise
            requests = [row for row in controls if row[0] == REQUEST_V2]
            stops = [row for row in controls if row[0] == STOP_V2]
            if stops:
                if requests:
                    raise RuntimeError("cannot mix stop and request controls in one collective")
                empty = self._buffer(slot, "stopped_empty", 0, (), torch.int64)
                return self._Exchange(
                    slot=slot,
                    request_id=0,
                    layer_id=0,
                    tokens=0,
                    hidden=0,
                    send_counts=[0] * self.world_size,
                    receive_counts=[0] * self.world_size,
                    send_unique_counts=[0] * self.world_size,
                    receive_unique_counts=[0] * self.world_size,
                    send_token_indices=empty,
                    received_x=self._buffer(
                        slot, "stopped_x", 0, (0,), torch.bfloat16
                    ),
                    received_ids=empty,
                    received_weights=self._buffer(
                        slot, "stopped_weights", 0, (), torch.float32
                    ),
                    received_pair_indices=empty,
                    stream=stream,
                    stopped=True,
                )
            if not requests:
                raise RuntimeError("collective dispatch contained no client request")
            layers = {int(row[2]) for row in requests}
            hidden_sizes = {int(row[4]) for row in requests}
            if len(layers) != 1 or len(hidden_sizes) != 1:
                raise RuntimeError(
                    f"all active ranks must dispatch the same layer/hidden size; "
                    f"got layers={sorted(layers)} hidden={sorted(hidden_sizes)}"
                )
            common_layer = layers.pop()
            common_hidden = hidden_sizes.pop()
            if common_hidden <= 0:
                raise RuntimeError("dispatch hidden size must be positive")

            if packed is None:
                packed = self._pack_assignments(
                    slot, None, None, None, common_hidden
                )
            (
                send_counts,
                send_unique_counts,
                send_x,
                send_ids,
                send_weights,
                send_pairs,
                send_tokens,
            ) = packed
            receive_rows = sum(receive_counts)
            receive_uniques = sum(receive_unique_counts)
            receive_x = self._buffer(
                slot,
                "dispatch_receive_x",
                receive_uniques,
                (common_hidden,),
                torch.bfloat16,
            )
            receive_ids = self._buffer(
                slot, "dispatch_receive_ids", receive_rows, (), torch.int64
            )
            receive_weights = self._buffer(
                slot, "dispatch_receive_weights", receive_rows, (), torch.float32
            )
            receive_pairs = self._buffer(
                slot, "dispatch_receive_pair_indices", receive_rows, (), torch.int32
            )
            activation_bytes = common_hidden * torch.bfloat16.itemsize
            metadata_bytes = (
                torch.int64.itemsize
                + torch.float32.itemsize
                + torch.int32.itemsize
            )
            send_byte_counts = [
                uniques * activation_bytes + assignments * metadata_bytes
                for assignments, uniques in zip(
                    send_counts, send_unique_counts, strict=True
                )
            ]
            receive_byte_counts = [
                uniques * activation_bytes + assignments * metadata_bytes
                for assignments, uniques in zip(
                    receive_counts, receive_unique_counts, strict=True
                )
            ]
            # Carry the byte-exact fused record through RCCL as BF16 words.
            # Every segment is even-sized (BF16 activations plus 16-byte
            # metadata), and RCCL's BF16 path is substantially better tuned
            # than its byte path on the gfx1151/OFI stack.  The byte views
            # below preserve every metadata bit; this is not a conversion.
            send_wire = self._buffer(
                slot,
                "dispatch_send_wire",
                sum(send_byte_counts) // torch.bfloat16.itemsize,
                (),
                torch.bfloat16,
            )
            receive_wire = self._buffer(
                slot,
                "dispatch_receive_wire",
                sum(receive_byte_counts) // torch.bfloat16.itemsize,
                (),
                torch.bfloat16,
            )
            send_bytes = send_wire.view(torch.uint8)
            receive_bytes = receive_wire.view(torch.uint8)
            send_wire_counts = [
                count // torch.bfloat16.itemsize for count in send_byte_counts
            ]
            receive_wire_counts = [
                count // torch.bfloat16.itemsize for count in receive_byte_counts
            ]

            byte_offset = unique_offset = assignment_offset = 0
            for assignments, uniques, segment_bytes in zip(
                send_counts,
                send_unique_counts,
                send_byte_counts,
                strict=True,
            ):
                segment = send_bytes.narrow(0, byte_offset, segment_bytes)
                cursor = 0
                x_bytes = uniques * activation_bytes
                if x_bytes:
                    segment.narrow(0, cursor, x_bytes).copy_(
                        send_x.narrow(0, unique_offset, uniques)
                        .view(torch.uint8)
                        .reshape(-1)
                    )
                cursor += x_bytes
                for tensor, itemsize in (
                    (send_ids, torch.int64.itemsize),
                    (send_weights, torch.float32.itemsize),
                    (send_pairs, torch.int32.itemsize),
                ):
                    count = assignments * itemsize
                    if count:
                        segment.narrow(0, cursor, count).copy_(
                            tensor.narrow(0, assignment_offset, assignments)
                            .view(torch.uint8)
                            .reshape(-1)
                        )
                    cursor += count
                byte_offset += segment_bytes
                unique_offset += uniques
                assignment_offset += assignments

            self._wait(
                dist.all_to_all_single(
                    receive_wire,
                    send_wire,
                    output_split_sizes=receive_wire_counts,
                    input_split_sizes=send_wire_counts,
                    group=self.group,
                    async_op=True,
                )
            )
            if timing_enabled:
                exchange_finished = time.perf_counter()

            byte_offset = unique_offset = assignment_offset = 0
            for assignments, uniques, segment_bytes in zip(
                receive_counts,
                receive_unique_counts,
                receive_byte_counts,
                strict=True,
            ):
                segment = receive_bytes.narrow(0, byte_offset, segment_bytes)
                cursor = 0
                x_bytes = uniques * activation_bytes
                if x_bytes:
                    receive_x.narrow(0, unique_offset, uniques).view(
                        torch.uint8
                    ).reshape(-1).copy_(segment.narrow(0, cursor, x_bytes))
                cursor += x_bytes
                for tensor, itemsize in (
                    (receive_ids, torch.int64.itemsize),
                    (receive_weights, torch.float32.itemsize),
                    (receive_pairs, torch.int32.itemsize),
                ):
                    count = assignments * itemsize
                    if count:
                        tensor.narrow(0, assignment_offset, assignments).view(
                            torch.uint8
                        ).reshape(-1).copy_(segment.narrow(0, cursor, count))
                    cursor += count
                byte_offset += segment_bytes
                unique_offset += uniques
                assignment_offset += assignments
            # Pair-index corruption is only detectable after the payload
            # collectives.  Clamp the indices so the follow-up gather is safe
            # and defer the error to the combine, which still runs the
            # unconditional reverse exchange (with zeros) before raising.
            dispatch_error: BaseException | None = None
            try:
                rebased_pairs = rebase_pair_indices(
                    receive_pairs, receive_counts, receive_unique_counts
                )
            except (IndexError, ValueError) as error:
                dispatch_error = error
                rebased_pairs = torch.zeros(
                    receive_rows, dtype=torch.int64, device=self.device
                )
            local_tokens = 0 if hidden_states is None else hidden_states.shape[0]
            collective_request_id = min(int(row[1]) for row in requests)
            exchange = self._Exchange(
                slot=slot,
                request_id=collective_request_id,
                layer_id=common_layer,
                tokens=local_tokens,
                hidden=common_hidden,
                send_counts=send_counts,
                receive_counts=receive_counts,
                send_unique_counts=send_unique_counts,
                receive_unique_counts=receive_unique_counts,
                send_token_indices=send_tokens,
                received_x=receive_x,
                received_ids=receive_ids,
                received_weights=receive_weights,
                received_pair_indices=rebased_pairs,
                stream=stream,
                dispatch_error=dispatch_error,
            )
            if timing_enabled:
                torch.cuda.synchronize(self.device)
                self._last_timing = {
                    "dispatch_route_ms": (route_finished - dispatch_started) * 1e3,
                    "dispatch_control_ms": (control_finished - route_finished) * 1e3,
                    "dispatch_exchange_ms": (
                        exchange_finished - control_finished
                    )
                    * 1e3,
                    "dispatch_unpack_ms": (
                        time.perf_counter() - exchange_finished
                    )
                    * 1e3,
                    "dispatch_ms": (time.perf_counter() - dispatch_started) * 1e3,
                }
            return exchange

    def _begin(self) -> None:
        with self._state_lock:
            if self._active:
                raise RuntimeError("RCCL transport already has an in-flight request")
            self._active = True

    def _poison(self, error: BaseException) -> None:
        # A failed or timed-out worker may still be inside collectives, so the
        # instance must never accept another request: keep the in-flight state
        # and the future reference, and reject every later entry point.
        with self._state_lock:
            if self._failure is None:
                self._failure = error

    def _check_healthy(self) -> None:
        failure = self._failure
        if failure is not None:
            raise RuntimeError(
                "RCCL transport is poisoned by a prior failure and cannot be "
                "reused; restart the process"
            ) from failure

    def submit_request(
        self,
        *,
        layer_id: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        stream: int | None = None,
    ) -> int:
        """Start dispatch in a worker thread and return without waiting for RCCL.

        The small count exchange must complete before variable receive buffers
        can be selected.  Running that continuation in the transport worker is
        what keeps SGLang's submit phase non-blocking on the caller thread.
        """

        self._check_healthy()
        try:
            if hidden_states.shape[0] == 0:
                raise ValueError("remote EP forward requires at least one token")
            self._validate_local_request(hidden_states, topk_ids, topk_weights)
        except (RuntimeError, TypeError, ValueError) as error:
            # Pre-entry validation raises before this rank can join the
            # control gather, so peers fail by timeout; poison locally so the
            # instance cannot be half-reused in the meantime.
            self._poison(error)
            raise
        self._begin()
        request_id = self._next_request_id
        self._next_request_id += 1
        self._dispatch_future = self._executor.submit(
            self._dispatch,
            opcode=REQUEST_V2,
            request_id=request_id,
            layer_id=layer_id,
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            stream_handle=stream,
        )
        return request_id

    def _resolve_dispatch(self) -> _Exchange:
        if self._pending is not None:
            return self._pending
        future = self._dispatch_future
        if future is None:
            raise RuntimeError("no RCCL dispatch is pending")
        try:
            exchange = future.result(timeout=self.timeout_ms / 1000.0)
        except BaseException as error:
            self._poison(error)
            raise
        self._dispatch_future = None
        self._pending = exchange
        return exchange

    def recv_request(self) -> ExpertRequest | None:
        """Participate as an expert rank and return all locally owned assignments."""

        timing_enabled = getattr(self, "_timing_enabled", False)
        receive_started = time.perf_counter() if timing_enabled else 0.0
        self._check_healthy()
        self._begin()
        try:
            exchange = self._dispatch(
                opcode=IDLE_V2,
                request_id=0,
                layer_id=0,
                hidden_states=None,
                topk_ids=None,
                topk_weights=None,
                stream_handle=None,
            )
        except BaseException as error:
            self._poison(error)
            raise
        if exchange.stopped:
            with self._state_lock:
                self._active = False
            return None
        self._pending = exchange
        request = ExpertRequest(
            request_id=exchange.request_id,
            layer_id=exchange.layer_id,
            client_rank=-1,
            hidden_states=exchange.received_x.index_select(
                0, exchange.received_pair_indices
            ),
            topk_ids=exchange.received_ids[:, None],
            topk_weights=exchange.received_weights[:, None],
        )
        if timing_enabled:
            torch.cuda.synchronize(self.device)
            self._last_timing["dispatch_ms"] = (
                time.perf_counter() - receive_started
            ) * 1e3
        return request

    def _combine(self, output: torch.Tensor | None) -> torch.Tensor | None:
        timing_enabled = getattr(self, "_timing_enabled", False)
        combine_started = time.perf_counter() if timing_enabled else 0.0
        exchange = self._resolve_dispatch()
        if exchange.stopped:
            raise RuntimeError("a stop control has no response")
        receive_rows = sum(exchange.receive_counts)
        receive_uniques = sum(exchange.receive_unique_counts)
        send_uniques = sum(exchange.send_unique_counts)
        # Predictable local failures (pair-index corruption carried from the
        # dispatch, an invalid expert response, or a missing send_response)
        # must not strand peers: this rank still runs the reverse exchange
        # with zero rows of the correct shape, then raises and poisons.
        combine_error = exchange.dispatch_error
        if output is None:
            if receive_rows and combine_error is None:
                combine_error = RuntimeError(
                    "this rank received expert assignments; call send_response() "
                    "with their outputs before waiting for the client result"
                )
        elif combine_error is None:
            if output.shape != (receive_rows, exchange.hidden):
                combine_error = ValueError(
                    f"expert response has shape {tuple(output.shape)}, expected "
                    f"{(receive_rows, exchange.hidden)}"
                )
            elif output.device != self.device:
                combine_error = ValueError("expert response must remain on the RCCL device")
        reduced: torch.Tensor | None = None
        if combine_error is None and output is not None:
            # Pre-reduce the [A, H] route-weighted assignment rows to one row
            # per unique pair in fp32, then cast once to bf16.  This replaces
            # the old bf16 accumulation chain (one rounding per assignment)
            # with single-rounding per pair.
            reduced = self._buffer(
                exchange.slot,
                "combine_reduce",
                receive_uniques,
                (exchange.hidden,),
                torch.float32,
            )
            reduced.zero_()
            if receive_rows:
                reduced.index_add_(
                    0, exchange.received_pair_indices, output.to(torch.float32)
                )
        activation_bytes = exchange.hidden * torch.bfloat16.itemsize
        send_byte_counts = [
            uniques * activation_bytes + torch.bfloat16.itemsize
            for uniques in exchange.receive_unique_counts
        ]
        receive_byte_counts = [
            uniques * activation_bytes + torch.bfloat16.itemsize
            for uniques in exchange.send_unique_counts
        ]
        # The two-byte error marker makes every reverse segment BF16-aligned,
        # so retain the exact payload bits while using RCCL's BF16 carrier.
        send_wire = self._buffer(
            exchange.slot,
            "combine_send_wire",
            sum(send_byte_counts) // torch.bfloat16.itemsize,
            (),
            torch.bfloat16,
        )
        receive_wire = self._buffer(
            exchange.slot,
            "combine_receive_wire",
            sum(receive_byte_counts) // torch.bfloat16.itemsize,
            (),
            torch.bfloat16,
        )
        send_bytes = send_wire.view(torch.uint8)
        receive_bytes = receive_wire.view(torch.uint8)
        send_wire_counts = [
            count // torch.bfloat16.itemsize for count in send_byte_counts
        ]
        receive_wire_counts = [
            count // torch.bfloat16.itemsize for count in receive_byte_counts
        ]
        local_flag = 1 if combine_error is not None else 0
        byte_offset = unique_offset = 0
        for uniques, segment_bytes in zip(
            exchange.receive_unique_counts, send_byte_counts, strict=True
        ):
            payload_bytes = uniques * activation_bytes
            segment = send_bytes.narrow(0, byte_offset, segment_bytes)
            if payload_bytes:
                payload = segment.narrow(0, 0, payload_bytes)
                if reduced is None:
                    payload.zero_()
                else:
                    payload.copy_(
                        reduced.narrow(0, unique_offset, uniques)
                        .to(torch.bfloat16)
                        .view(torch.uint8)
                        .reshape(-1)
                    )
            segment[-torch.bfloat16.itemsize :].fill_(local_flag)
            byte_offset += segment_bytes
            unique_offset += uniques

        context = (
            torch.cuda.stream(exchange.stream)
            if exchange.stream is not None
            else torch.cuda.device(self.device)
        )
        with context:
            payload_started = time.perf_counter() if timing_enabled else 0.0
            try:
                work = dist.all_to_all_single(
                    receive_wire,
                    send_wire,
                    output_split_sizes=receive_wire_counts,
                    input_split_sizes=send_wire_counts,
                    group=self.group,
                    async_op=True,
                )
                self._wait(work)
            except BaseException as error:
                self._poison(error)
                raise
            payload_ms = (
                (time.perf_counter() - payload_started) * 1e3
                if timing_enabled
                else 0.0
            )
            # Each reverse segment ends in one error byte, so this same
            # all-to-all gives every rank the global consensus without another
            # fixed-cost collective.
            flag_started = time.perf_counter() if timing_enabled else 0.0
            error_flags = self._buffer(
                exchange.slot,
                "combine_error_flags",
                self.world_size,
                (),
                torch.uint8,
            )
            byte_offset = unique_offset = 0
            for source, (uniques, segment_bytes) in enumerate(
                zip(
                    exchange.send_unique_counts,
                    receive_byte_counts,
                    strict=True,
                )
            ):
                payload_bytes = uniques * activation_bytes
                segment = receive_bytes.narrow(0, byte_offset, segment_bytes)
                error_flags[source].copy_(segment[-1])
                byte_offset += segment_bytes
                unique_offset += uniques
            # Queue the reduction now, but do not force a second HIP stream
            # synchronization before the origin merge.  Reading it after the
            # merge still prevents a partial result from escaping.
            consensus_tensor = error_flags.max()
            consensus_ms = (
                (time.perf_counter() - flag_started) * 1e3
                if timing_enabled
                else 0.0
            )

            try:
                result: torch.Tensor | None = None
                if exchange.tokens:
                    if send_uniques != exchange.send_token_indices.shape[0]:
                        raise RuntimeError("inverse all-to-all row count changed during combine")
                    result = self._buffer(
                        exchange.slot,
                        "merged_output",
                        exchange.tokens,
                        (exchange.hidden,),
                        torch.bfloat16,
                    )
                    result.zero_()
                    byte_offset = token_offset = 0
                    for uniques, segment_bytes in zip(
                        exchange.send_unique_counts,
                        receive_byte_counts,
                        strict=True,
                    ):
                        payload_bytes = uniques * activation_bytes
                        if payload_bytes:
                            payload = (
                                receive_bytes.narrow(
                                    0, byte_offset, payload_bytes
                                )
                                .view(torch.bfloat16)
                                .view(uniques, exchange.hidden)
                            )
                            result.index_add_(
                                0,
                                exchange.send_token_indices.narrow(
                                    0, token_offset, uniques
                                ),
                                payload,
                            )
                        byte_offset += segment_bytes
                        token_offset += uniques
            except BaseException as error:
                self._poison(error)
                raise
            consensus = int(consensus_tensor.item())
            try:
                check_combine_consensus(consensus, combine_error)
            except BaseException as error:
                self._poison(error)
                raise
            exchange.response_rows = result
        if timing_enabled:
            torch.cuda.synchronize(self.device)
            combine_finished = time.perf_counter()
            self._last_timing.update(
                {
                    "combine_a2a_ms": payload_ms,
                    "combine_merge_ms": (
                        combine_finished
                        - combine_started
                        - payload_ms / 1e3
                        - consensus_ms / 1e3
                    )
                    * 1e3,
                    "error_flag_all_reduce_ms": 0.0,
                    "error_flag_consensus_ms": consensus_ms,
                    "combine_ms": (combine_finished - combine_started) * 1e3,
                }
            )
        return result

    @property
    def last_timing(self) -> dict[str, float]:
        """Return opt-in wall timings for the most recently completed forward."""

        return dict(getattr(self, "_last_timing", {}))

    def send_response(self, request: ExpertRequest, output: torch.Tensor) -> None:
        """Inverse-all-to-all local assignment outputs to their source ranks."""

        self._check_healthy()
        exchange = self._pending
        if exchange is None:
            raise RuntimeError("send_response called without recv_request")
        if request.request_id != exchange.request_id:
            # Do not skip the reverse collective: complete it with zero rows
            # and let the post-reverse consensus fail every rank.
            if exchange.dispatch_error is None:
                exchange.dispatch_error = RuntimeError(
                    f"response ID {request.request_id} does not match "
                    f"{exchange.request_id}"
                )
            self._combine(None)
            return
        self._combine(output)
        # Pure server ranks have no locally originated tokens and can release
        # their ping-pong slot as soon as the inverse collective completes.
        if exchange.tokens == 0:
            self._pending = None
            with self._state_lock:
                self._active = False

    def fail_response(self, request: ExpertRequest, error: BaseException) -> None:
        """Complete the reverse exchange with zero rows after a server failure.

        Expert servers call this when layer lookup or expert compute fails
        after ``recv_request``: the reverse collective and the error-flag
        consensus still run, so no peer is stranded and no origin returns a
        partial result.  The error then propagates and poisons every rank.
        """

        self._check_healthy()
        exchange = self._pending
        if exchange is None:
            raise RuntimeError("fail_response called without recv_request") from error
        if exchange.dispatch_error is None:
            exchange.dispatch_error = error
        self._combine(None)

    def sync_response(self) -> torch.Tensor:
        """Wait for dispatch, participate in combine, and reduce returned rows."""

        self._check_healthy()
        exchange = self._resolve_dispatch()
        result = exchange.response_rows
        if result is None:
            result = self._combine(None)
        if result is None:
            error = RuntimeError("client request did not produce an origin output")
            self._poison(error)
            raise error
        self._pending = None
        with self._state_lock:
            self._active = False
        return result

    def request(
        self,
        *,
        layer_id: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        stream: int | None = None,
    ) -> torch.Tensor:
        """Synchronous convenience method matching the Gloo reference client."""

        self.submit_request(
            layer_id=layer_id,
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            stream=stream,
        )
        return self.sync_response()

    def shutdown_servers(self) -> None:
        """Collectively tell expert ranks to leave ``recv_request``."""

        self._begin()
        self._dispatch_future = self._executor.submit(
            self._dispatch,
            opcode=STOP_V2,
            request_id=0,
            layer_id=0,
            hidden_states=None,
            topk_ids=None,
            topk_weights=None,
            stream_handle=None,
        )
        exchange = self._resolve_dispatch()
        if not exchange.stopped:
            raise RuntimeError("shutdown collective was interpreted as a request")
        self._pending = None
        with self._state_lock:
            self._active = False

    def close(self) -> None:
        """Release the dispatch worker; process-group lifetime stays with the app."""

        if self._active:
            raise RuntimeError("cannot close RCCL transport with an in-flight request")
        self._executor.shutdown(wait=True, cancel_futures=True)
