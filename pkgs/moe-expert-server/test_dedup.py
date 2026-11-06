#!/usr/bin/env python3
"""CPU unit tests for the v2 remote-EP dispatch dedup and combine pre-reduction.

These tests emulate the RCCL wire format (source-major concatenation across
origins, destination-major pair packing) without torch.distributed or a GPU:
pack -> unique pairs -> simulated all-to-all slices -> rebase -> gather ->
fp32 pre-reduce -> reverse -> client index_add_, compared against a naive
per-assignment reference.  Run with plain ``pytest``.
"""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
from threading import Lock
from types import SimpleNamespace

import pytest
import torch

from expert_server import ExpertServer
from transport import (
    ERROR_V2,
    IDLE,
    IDLE_V2,
    RCCLRDMAAllToAllTransport,
    REQUEST,
    REQUEST_V2,
    STOP,
    STOP_V2,
    ExpertRequest,
    ExpertTransport,
    build_unique_pairs,
    check_combine_consensus,
    check_control_opcodes,
    pack_assignment_tensors,
    pack_count_vector,
    rebase_pair_indices,
    sorted_remote_assignments,
    unpack_count_vector,
)
from weights import make_synthetic_layer

WORLD = 4
EXPERTS_PER_NODE = 2
NUM_EXPERTS = WORLD * EXPERTS_PER_NODE
HIDDEN = 8
# Placement ranks one node per expert pair; -1 mirrors a None (hot) placement.
DEFAULT_LOOKUP = torch.tensor(
    [expert // EXPERTS_PER_NODE for expert in range(NUM_EXPERTS)],
    dtype=torch.int64,
)


@dataclass
class _Packed:
    assignment_counts: torch.Tensor
    unique_counts: torch.Tensor
    send_x: torch.Tensor
    send_ids: torch.Tensor
    send_weights: torch.Tensor
    send_pairs: torch.Tensor
    token_of_pair: torch.Tensor


def expert_assignment_rows(
    x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Mirror the deterministic expert function of rdma_correctness.py."""

    scales = (ids + 1).to(dtype=torch.bfloat16)[:, None]
    route_weights = weights.to(dtype=torch.bfloat16)[:, None]
    return x * scales * route_weights


def pack_origin(
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    owner_lookup: torch.Tensor,
    world: int,
) -> _Packed:
    """Pack one origin with the production ``pack_assignment_tensors`` helper."""

    (
        assignment_counts,
        unique_counts,
        send_x,
        send_ids,
        send_weights,
        send_pairs,
        token_of_pair,
    ) = pack_assignment_tensors(hidden, ids, weights, owner_lookup, world)
    return _Packed(
        assignment_counts=assignment_counts,
        unique_counts=unique_counts,
        send_x=send_x,
        send_ids=send_ids,
        send_weights=send_weights,
        send_pairs=send_pairs,
        token_of_pair=token_of_pair,
    )


def simulate_exchange(
    origins: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    owner_lookup: torch.Tensor,
    world: int = WORLD,
) -> list[torch.Tensor]:
    """Emulate the v2 wire: every rank is both an origin and a destination.

    The ``torch.distributed`` collectives themselves cannot run without a
    process group and a GPU; the concatenation below emulates the
    ``all_to_all_single`` source-major receive layout, while all tensor
    packing, the counts payload layout, and the split derivation are the
    production helpers (``pack_assignment_tensors``, ``pack_count_vector``,
    ``unpack_count_vector``, ``rebase_pair_indices``).
    """

    packed = [pack_origin(h, i, w, owner_lookup, world) for h, i, w in origins]
    count_payloads = [
        pack_count_vector(
            [int(value) for value in pack.assignment_counts.tolist()],
            [int(value) for value in pack.unique_counts.tolist()],
        )
        for pack in packed
    ]
    responses: dict[tuple[int, int], torch.Tensor] = {}
    for dest in range(world):
        # The counts all_to_all delivers row ``dest`` of every origin's
        # destination-major [world, 2] payload, concatenated source-major.
        received_counts = torch.cat(
            [payload.view(world, 2)[dest] for payload in count_payloads]
        )
        assignment_splits, unique_splits = unpack_count_vector(received_counts, world)
        received_x = []
        received_ids = []
        received_weights = []
        received_pairs = []
        for pack in packed:
            a0 = int(pack.assignment_counts[:dest].sum())
            a1 = a0 + int(pack.assignment_counts[dest])
            u0 = int(pack.unique_counts[:dest].sum())
            u1 = u0 + int(pack.unique_counts[dest])
            received_x.append(pack.send_x[u0:u1])
            received_ids.append(pack.send_ids[a0:a1])
            received_weights.append(pack.send_weights[a0:a1])
            received_pairs.append(pack.send_pairs[a0:a1])
        received_x = torch.cat(received_x)
        received_ids = torch.cat(received_ids)
        received_weights = torch.cat(received_weights)
        received_pairs = torch.cat(received_pairs)
        rebased = rebase_pair_indices(received_pairs, assignment_splits, unique_splits)
        gathered = received_x.index_select(0, rebased)
        rows = expert_assignment_rows(gathered, received_ids, received_weights)
        reduced = torch.zeros(
            (sum(unique_splits), received_x.shape[1]), dtype=torch.float32
        )
        reduced.index_add_(0, rebased, rows.to(torch.float32))
        response = reduced.to(torch.bfloat16)
        offset = 0
        for src, count in enumerate(unique_splits):
            responses[(src, dest)] = response[offset : offset + count]
            offset += count
    results = []
    for src, (hidden, _, _) in enumerate(origins):
        combine = torch.cat([responses[(src, dest)] for dest in range(world)])
        result = torch.zeros_like(hidden)
        result.index_add_(0, packed[src].token_of_pair, combine)
        results.append(result)
    return results


def naive_reference(
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    owner_lookup: torch.Tensor,
) -> torch.Tensor:
    """Per-assignment reference: bf16-rounded rows, fp64 accumulation."""

    result = torch.zeros(hidden.shape, dtype=torch.float64)
    for token in range(hidden.shape[0]):
        for route in range(ids.shape[1]):
            expert_id = int(ids[token, route])
            if expert_id < 0 or int(owner_lookup[expert_id]) < 0:
                continue
            value = hidden[token] * torch.tensor(expert_id + 1, dtype=torch.bfloat16)
            value = value * weights[token, route].to(torch.bfloat16)
            result[token] += value.to(torch.float64)
    return result


def run_case(
    origins: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    owner_lookup: torch.Tensor = DEFAULT_LOOKUP,
    rtol: float = 2.0e-2,
    atol: float = 2.0e-2,
) -> None:
    results = simulate_exchange(origins, owner_lookup)
    for (hidden, ids, weights), actual in zip(origins, results):
        expected = naive_reference(hidden, ids, weights, owner_lookup)
        torch.testing.assert_close(actual.to(torch.float64), expected, rtol=rtol, atol=atol)


def make_hidden(tokens: int, seed: int, scale: float = 1.0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn((tokens, HIDDEN), generator=generator, dtype=torch.float32) * scale
    ).to(torch.bfloat16)


def make_weights(shape: tuple[int, int], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(shape, generator=generator, dtype=torch.float32) + 0.05


def idle_origin(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        make_hidden(2, seed),
        torch.full((2, 3), -1, dtype=torch.int64),
        torch.zeros((2, 3), dtype=torch.float32),
    )


def blank_transport() -> RCCLRDMAAllToAllTransport:
    """An uninitialized instance for CPU-only entry-point/state tests."""

    transport = RCCLRDMAAllToAllTransport.__new__(RCCLRDMAAllToAllTransport)
    transport._failure = None
    transport._state_lock = Lock()
    return transport


def test_build_unique_pairs_exact() -> None:
    destinations = torch.tensor([0, 0, 1, 1, 1, 3], dtype=torch.int64)
    token_indices = torch.tensor([5, 5, 2, 2, 7, 2], dtype=torch.int64)
    unique_counts, pair_of_assignment, token_of_pair = build_unique_pairs(
        destinations, token_indices, WORLD
    )
    assert unique_counts.tolist() == [1, 2, 0, 1]
    assert pair_of_assignment.tolist() == [0, 0, 0, 0, 1, 0]
    assert token_of_pair.tolist() == [5, 2, 7, 2]


def test_build_unique_pairs_empty() -> None:
    empty = torch.empty(0, dtype=torch.int64)
    unique_counts, pair_of_assignment, token_of_pair = build_unique_pairs(
        empty, empty, WORLD
    )
    assert unique_counts.tolist() == [0, 0, 0, 0]
    assert pair_of_assignment.numel() == 0
    assert token_of_pair.numel() == 0


def test_pack_count_vector_round_trip() -> None:
    packed = pack_count_vector([4, 0, 2, 1], [2, 0, 2, 1])
    # Destination-major [a0, u0, a1, u1, ...] layout.
    assert packed.tolist() == [4, 2, 0, 0, 2, 2, 1, 1]
    assert unpack_count_vector(packed, WORLD) == ([4, 0, 2, 1], [2, 0, 2, 1])


def test_check_control_opcodes_accepts_v2_family() -> None:
    check_control_opcodes(
        [[REQUEST_V2, 1, 7, 4, 8, 3]] + [[IDLE_V2, 0, 0, 0, 0, 0]] * 7
    )
    check_control_opcodes([[STOP_V2, 0, 0, 0, 0, 0]] * 8)


def test_check_control_opcodes_rejects_v1_and_unknown_rows() -> None:
    v2_rows = [[REQUEST_V2, 1, 7, 4, 8, 3]] + [[IDLE_V2, 0, 0, 0, 0, 0]] * 6
    for stale in (IDLE, REQUEST, STOP, 99):
        with pytest.raises(RuntimeError, match="protocol version"):
            check_control_opcodes(v2_rows + [[stale, 0, 0, 0, 0, 0]])


def test_check_control_opcodes_error_row_aborts_every_rank() -> None:
    controls = [[ERROR_V2, 1, 7, 4, 8, 3]] + [[IDLE_V2, 0, 0, 0, 0, 0]] * 7
    with pytest.raises(RuntimeError, match="invalid client request"):
        check_control_opcodes(controls)


def test_rebase_pair_indices_exact() -> None:
    pair_indices = torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32)
    rebased = rebase_pair_indices(pair_indices, [2, 3], [1, 2])
    assert rebased.tolist() == [0, 0, 1, 2, 2]


def test_rebase_pair_indices_out_of_range_raises() -> None:
    with pytest.raises(IndexError):
        rebase_pair_indices(torch.tensor([0, 1], dtype=torch.int32), [2], [1])
    with pytest.raises(IndexError):
        rebase_pair_indices(torch.tensor([0, -1], dtype=torch.int32), [2], [1])
    with pytest.raises(IndexError):
        rebase_pair_indices(torch.tensor([0, 2], dtype=torch.int32), [1, 1], [1, 1])


def test_multi_origin_identical_token_indices() -> None:
    ids = torch.tensor([[2, 3, 2]], dtype=torch.int64)
    origins = [
        (make_hidden(1, 11), ids, make_weights((1, 3), 12)),
        (make_hidden(1, 13), ids, make_weights((1, 3), 14)),
        idle_origin(15),
        idle_origin(16),
    ]
    run_case(origins)


def test_duplicate_and_distinct_same_node_experts() -> None:
    ids = torch.tensor([[2, 2, 3, 3], [2, 3, -1, -1]], dtype=torch.int64)
    hidden = make_hidden(2, 21)
    weights = make_weights((2, 4), 22)
    pack = pack_origin(hidden, ids, weights, DEFAULT_LOOKUP, WORLD)
    assert pack.assignment_counts.tolist() == [0, 6, 0, 0]
    assert pack.unique_counts.tolist() == [0, 2, 0, 0]
    run_case([(hidden, ids, weights), idle_origin(23), idle_origin(24), idle_origin(25)])


def test_token_spanning_destinations() -> None:
    ids = torch.tensor([[0, 2, 4, 6]], dtype=torch.int64)
    origins = [
        (make_hidden(1, 31), ids, make_weights((1, 4), 32)),
        idle_origin(33),
        idle_origin(34),
        idle_origin(35),
    ]
    run_case(origins)


def test_mixed_remote_and_hot_routes() -> None:
    lookup = torch.tensor([0, -1, 1, 1, 2, 2, 3, 3], dtype=torch.int64)
    ids = torch.tensor([[1, 2], [1, -1]], dtype=torch.int64)
    hidden = make_hidden(2, 41)
    weights = make_weights((2, 2), 42)
    pack = pack_origin(hidden, ids, weights, lookup, WORLD)
    assert pack.assignment_counts.tolist() == [0, 1, 0, 0]
    assert pack.token_of_pair.tolist() == [0]
    run_case([(hidden, ids, weights), idle_origin(43), idle_origin(44), idle_origin(45)], lookup)


def test_token_with_only_hot_and_padding_routes() -> None:
    lookup = torch.tensor([0, -1, 1, 1, 2, 2, 3, 3], dtype=torch.int64)
    ids = torch.tensor([[1, -1], [4, 6]], dtype=torch.int64)
    hidden = make_hidden(2, 51)
    weights = make_weights((2, 2), 52)
    results = simulate_exchange(
        [(hidden, ids, weights), idle_origin(53), idle_origin(54), idle_origin(55)],
        lookup,
    )
    assert torch.all(results[0][0] == 0)
    run_case([(hidden, ids, weights), idle_origin(53), idle_origin(54), idle_origin(55)], lookup)


def test_origin_without_remote_routes() -> None:
    ids = torch.tensor([[0, 4, 6]], dtype=torch.int64)
    origins = [
        (make_hidden(1, 61), ids, make_weights((1, 3), 62)),
        (make_hidden(3, 63), torch.full((3, 2), -1, dtype=torch.int64), make_weights((3, 2), 64)),
        idle_origin(65),
        idle_origin(66),
    ]
    results = simulate_exchange(origins, DEFAULT_LOOKUP)
    assert torch.all(results[1] == 0)
    run_case(origins)


def test_zero_destination_splits() -> None:
    ids = torch.tensor([[4, 5, 4]], dtype=torch.int64)
    hidden = make_hidden(1, 71)
    weights = make_weights((1, 3), 72)
    pack = pack_origin(hidden, ids, weights, DEFAULT_LOOKUP, WORLD)
    assert pack.assignment_counts.tolist() == [0, 0, 3, 0]
    assert pack.unique_counts.tolist() == [0, 0, 1, 0]
    run_case([(hidden, ids, weights), idle_origin(73), idle_origin(74), idle_origin(75)])


def test_u_equals_a_no_dedup() -> None:
    ids = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]], dtype=torch.int64)
    hidden = make_hidden(2, 81)
    weights = make_weights((2, 4), 82)
    pack = pack_origin(hidden, ids, weights, DEFAULT_LOOKUP, WORLD)
    assert pack.assignment_counts.tolist() == pack.unique_counts.tolist() == [2, 2, 2, 2]
    run_case([(hidden, ids, weights), idle_origin(83), idle_origin(84), idle_origin(85)])


def test_u_much_less_than_a_heavy_duplication() -> None:
    ids = torch.tensor([[0, 1, 0, 1, 0, 1, 0, 0]], dtype=torch.int64)
    hidden = make_hidden(1, 91)
    weights = make_weights((1, 8), 92)
    pack = pack_origin(hidden, ids, weights, DEFAULT_LOOKUP, WORLD)
    assert pack.assignment_counts.tolist() == [8, 0, 0, 0]
    assert pack.unique_counts.tolist() == [1, 0, 0, 0]
    run_case([(hidden, ids, weights), idle_origin(93), idle_origin(94), idle_origin(95)])


def test_out_of_range_expert_id_raises() -> None:
    ids = torch.tensor([[0, NUM_EXPERTS]], dtype=torch.int64)
    with pytest.raises(IndexError):
        pack_origin(make_hidden(1, 101), ids, make_weights((1, 2), 102), DEFAULT_LOOKUP, WORLD)


def test_submit_request_rejects_zero_tokens() -> None:
    transport = blank_transport()
    with pytest.raises(ValueError, match="at least one token"):
        transport.submit_request(
            layer_id=0,
            hidden_states=torch.empty((0, HIDDEN), dtype=torch.bfloat16),
            topk_ids=torch.empty((0, 2), dtype=torch.int64),
            topk_weights=torch.empty((0, 2), dtype=torch.float32),
        )
    # Pre-entry validation failures poison the instance before raising.
    assert transport._failure is not None


def test_submit_validation_failure_poisons_transport() -> None:
    transport = blank_transport()
    transport.device = torch.device("cpu")
    transport._owner_rank_lookup = DEFAULT_LOOKUP
    bad_request = dict(
        layer_id=0,
        hidden_states=torch.zeros((1, HIDDEN), dtype=torch.float32),
        topk_ids=torch.zeros((1, 2), dtype=torch.int64),
        topk_weights=torch.zeros((1, 2), dtype=torch.float32),
    )
    with pytest.raises(TypeError, match="bfloat16"):
        transport.submit_request(**bad_request)
    assert transport._failure is not None
    with pytest.raises(RuntimeError, match="poisoned by a prior failure"):
        transport.submit_request(**bad_request)


def test_check_combine_consensus() -> None:
    check_combine_consensus(0, None)
    local = ValueError("bad response")
    with pytest.raises(ValueError, match="bad response"):
        check_combine_consensus(3, local)
    with pytest.raises(RuntimeError, match="another rank failed"):
        check_combine_consensus(1, None)


def test_send_response_id_mismatch_uses_error_reverse_path() -> None:
    transport = blank_transport()
    exchange = SimpleNamespace(request_id=5, dispatch_error=None)
    transport._pending = exchange
    calls: list[torch.Tensor | None] = []
    transport._combine = lambda output: calls.append(output)
    transport.send_response(
        SimpleNamespace(request_id=9), torch.zeros((1, HIDDEN))
    )
    # The reverse exchange is still entered (with zeros) instead of raising
    # before it; the mismatch is carried into the consensus.
    assert calls == [None]
    assert isinstance(exchange.dispatch_error, RuntimeError)


def test_fail_response_routes_through_error_reverse_path() -> None:
    transport = blank_transport()
    exchange = SimpleNamespace(request_id=5, dispatch_error=None)
    transport._pending = exchange
    calls: list[torch.Tensor | None] = []
    transport._combine = lambda output: calls.append(output)
    error = KeyError("layer 99")
    transport.fail_response(SimpleNamespace(request_id=5), error)
    assert exchange.dispatch_error is error
    assert calls == [None]


class _ErrorPathTransport(ExpertTransport):
    """Fake transport recording send/fail calls for server-loop tests."""

    def __init__(self, request: ExpertRequest, *, with_fail: bool) -> None:
        self._request = request
        self.sent: list[tuple[ExpertRequest, torch.Tensor]] = []
        self.failed: list[tuple[ExpertRequest, BaseException]] = []
        if with_fail:
            self.fail_response = self._fail_response

    def recv_request(self) -> ExpertRequest | None:
        return self._request

    def send_response(self, request: ExpertRequest, output: torch.Tensor) -> None:
        self.sent.append((request, output))

    def _fail_response(self, request: ExpertRequest, error: BaseException) -> None:
        self.failed.append((request, error))
        raise error


def _layer_request(layer_id: int) -> ExpertRequest:
    return ExpertRequest(
        request_id=1,
        layer_id=layer_id,
        client_rank=0,
        hidden_states=torch.zeros((1, HIDDEN), dtype=torch.bfloat16),
        topk_ids=torch.zeros((1, 1), dtype=torch.int64),
        topk_weights=torch.ones((1, 1), dtype=torch.float32),
    )


def _cpu_server(transport: ExpertTransport) -> ExpertServer:
    layer = make_synthetic_layer(
        expert_start=0,
        local_experts=2,
        hidden=HIDDEN,
        intermediate=4,
        storage_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        seed=3,
    )
    return ExpertServer(layers={7: layer}, transport=transport, device=torch.device("cpu"))


def test_server_loop_compute_failure_invokes_error_path() -> None:
    request = _layer_request(layer_id=99)
    transport = _ErrorPathTransport(request, with_fail=True)
    with pytest.raises(KeyError, match="layer 99"):
        _cpu_server(transport).serve()
    # The reverse collective is completed through the error path instead of
    # being skipped; no response is sent.
    assert len(transport.failed) == 1
    assert transport.failed[0][0] is request
    assert transport.sent == []


def test_server_loop_base_exception_invokes_error_path(monkeypatch) -> None:
    """AssertionError/KeyboardInterrupt-class failures must still drive the
    error-reverse path; only the narrow lookup/compute region is wrapped, so
    monkeypatching grouped_expert_ffn exercises the BaseException catch."""
    import expert_server

    def explode(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(expert_server, "grouped_expert_ffn", explode)
    request = _layer_request(layer_id=7)
    transport = _ErrorPathTransport(request, with_fail=True)
    with pytest.raises(KeyboardInterrupt):
        _cpu_server(transport).serve()
    assert len(transport.failed) == 1
    assert transport.failed[0][0] is request
    assert isinstance(transport.failed[0][1], KeyboardInterrupt)
    assert transport.sent == []


def test_server_loop_failure_without_error_path_reraises() -> None:
    transport = _ErrorPathTransport(_layer_request(layer_id=99), with_fail=False)
    with pytest.raises(KeyError, match="layer 99"):
        _cpu_server(transport).serve()
    assert transport.sent == []


def test_dispatch_failure_poisons_transport() -> None:
    transport = blank_transport()
    transport._pending = None
    transport._active = True
    transport._state_lock = Lock()
    transport.timeout_ms = 10
    future: Future = Future()
    future.set_exception(RuntimeError("collective blew up"))
    transport._dispatch_future = future
    with pytest.raises(RuntimeError, match="collective blew up"):
        transport._resolve_dispatch()
    # The failed worker may still be inside collectives: state is retained.
    assert transport._active is True
    assert transport._dispatch_future is future
    assert transport._failure is not None
    for call in (
        lambda: transport.submit_request(
            layer_id=0,
            hidden_states=torch.zeros((1, HIDDEN), dtype=torch.bfloat16),
            topk_ids=torch.zeros((1, 2), dtype=torch.int64),
            topk_weights=torch.zeros((1, 2), dtype=torch.float32),
        ),
        transport.sync_response,
        transport.recv_request,
        lambda: transport.send_response(None, None),
    ):
        with pytest.raises(RuntimeError, match="poisoned by a prior failure"):
            call()


def test_dispatch_timeout_poisons_transport() -> None:
    transport = blank_transport()
    transport._pending = None
    transport._active = True
    transport._state_lock = Lock()
    transport.timeout_ms = 1
    transport._dispatch_future = Future()  # never completes
    with pytest.raises(TimeoutError):
        transport._resolve_dispatch()
    assert transport._active is True
    assert transport._dispatch_future is not None
    assert transport._failure is not None
    with pytest.raises(RuntimeError, match="poisoned by a prior failure"):
        transport.sync_response()


def test_fp32_pre_reduction_cancellation() -> None:
    hidden = make_hidden(1, 111, scale=1000.0)
    ids = torch.tensor([[0, 0, 0, 0]], dtype=torch.int64)
    # Non-power-of-two terms ordered so intermediate sums stay large while the
    # pair total nearly cancels: this is where a bf16 accumulation chain
    # rounds intermediates but the fp32 pre-reduction does not.
    weights = torch.tensor([[1.0, -0.3, -0.3, -0.399]], dtype=torch.float32)
    expected = naive_reference(hidden, ids, weights, DEFAULT_LOOKUP)
    (actual,) = simulate_exchange([(hidden, ids, weights)], DEFAULT_LOOKUP, world=1)
    # Explicit old-style bf16 chain: one rounding at every assignment.
    base = hidden[0] * torch.tensor(1, dtype=torch.bfloat16)
    rows = [base * weight.to(torch.bfloat16) for weight in weights[0]]
    chain = rows[0].clone()
    for row in rows[1:]:
        chain = chain + row
    chain_error = float((chain.to(torch.float64) - expected[0]).abs().max())
    new_error = float((actual[0].to(torch.float64) - expected[0]).abs().max())
    torch.testing.assert_close(
        actual.to(torch.float64), expected, rtol=1.0e-2, atol=0.25
    )
    assert chain_error > 0.5
    assert new_error < chain_error


def test_wire_bytes_old_vs_new() -> None:
    world, hidden, tokens, top_k = 4, 4096, 32, 8
    # Routes spread 3/3/1/1 across the four nodes: A=8, U=4 per token.
    assignments = tokens * top_k
    uniques = tokens * 4
    old_bytes = (
        assignments * hidden * 2  # dispatch hidden rows
        + assignments * (8 + 4)  # expert ids + route weights
        + assignments * hidden * 2  # response rows
    )
    new_bytes = (
        world * 2 * 8  # packed [world, 2] counts
        + uniques * hidden * 2  # dispatch unique hidden rows
        + assignments * (8 + 4 + 4)  # ids + weights + int32 pair indices
        + uniques * hidden * 2  # pre-reduced response rows
    )
    assert old_bytes == 4_197_376
    assert new_bytes == 2_101_312
    assert new_bytes < old_bytes


def test_random_round_trip() -> None:
    for seed in range(5):
        generator = torch.Generator().manual_seed(200 + seed)
        origins = [
            (
                make_hidden(5, 300 + 10 * seed + rank),
                torch.randint(-1, NUM_EXPERTS, (5, 4), generator=generator),
                make_weights((5, 4), 400 + 10 * seed + rank),
            )
            for rank in range(WORLD)
        ]
        run_case(origins)
