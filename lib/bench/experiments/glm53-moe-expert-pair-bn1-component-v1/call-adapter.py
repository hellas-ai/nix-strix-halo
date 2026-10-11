"""One logical candidate call; diagnostic readback occurs after timed completion."""
import hashlib
import math
import struct


def expected_pairs(ids, weights):
    assert len(ids) == len(weights) == 32, "PAIR_ROUTE_COUNT"
    assert all(type(e) is int and -1 <= e < 288 for e in ids), "PAIR_EXPERT_DOMAIN"
    assert all(type(w) in (int, float) and math.isfinite(w) and w >= 0 for w in weights), "PAIR_WEIGHT_DOMAIN"
    # Both signed zeros are inactive, exactly as original SKIP_ZERO_ROUTE.
    active = [e >= 0 and w != 0 for e, w in zip(ids, weights, strict=True)]
    result = [[i, -1] if not active[i] else [-1, -1] for i in range(32)]
    for expert in sorted({e for e, a in zip(ids, active, strict=True) if a}):
        routes = [i for i, (e, a) in enumerate(zip(ids, active, strict=True)) if a and e == expert]
        for j in range(0, len(routes), 2):
            result[routes[j]] = [routes[j], routes[j + 1] if j + 1 < len(routes) else -1]
    return result


def validate_metadata(raw, packet):
    """Validate actual copied GPU pair bytes; no projection floating-point oracle."""
    ids_raw = packet['fields']['topk_ids']['raw']
    weights_raw = packet['fields']['topk_weights']['raw']
    assert packet['M'] == 4 and len(ids_raw) == len(weights_raw) == 128
    assert isinstance(raw, bytes) and len(raw) == 256, 'PAIR_METADATA_BYTES'
    ids = [v[0] for v in struct.iter_unpack('<i', ids_raw)]
    weights = [v[0] for v in struct.iter_unpack('<f', weights_raw)]
    values = [v[0] for v in struct.iter_unpack('<i', raw)]
    pairs = [values[i:i + 2] for i in range(0, 64, 2)]
    assert pairs == expected_pairs(ids, weights), 'GPU_PAIR_MAP_CHANGED'
    owned = []; active_groups = 0; paired_groups = 0; inactive = 0
    for first, second in pairs:
        if first < 0:
            assert second == -1
            continue
        owned.append(first)
        if ids[first] < 0 or weights[first] == 0:
            assert second == -1; inactive += 1
        else:
            active_groups += 1
            if second >= 0:
                assert second > first and ids[second] == ids[first] and weights[second] != 0
                owned.append(second); paired_groups += 1
    assert sorted(owned) == list(range(32)), 'GPU_ROUTE_OWNERSHIP_NOT_BIJECTIVE'
    return dict(schema='GLM53_MOE_GPU_PAIR_OWNERSHIP_V1', mode='GPU_PAIR_MAP_FINAL_OUTPUT',
        ids_sha256=hashlib.sha256(ids_raw).hexdigest(), weights_sha256=hashlib.sha256(weights_raw).hexdigest(),
        pairs_sha256=hashlib.sha256(raw).hexdigest(), workspace_bytes=256,
        original_route_slots=32, active_groups=active_groups, paired_groups=paired_groups,
        inactive_zero_groups=inactive, stable_pair_order=True, original_slot_bijection=True)


def expected_evidence(packet):
    if packet['M'] == 1:
        return dict(schema='GLM53_MOE_GPU_PAIR_OWNERSHIP_V1', mode='C1_BASELINE_NO_METADATA', workspace_bytes=0)
    assert packet['M'] == 4
    ids = [v[0] for v in struct.iter_unpack('<i', packet['fields']['topk_ids']['raw'])]
    weights = [v[0] for v in struct.iter_unpack('<f', packet['fields']['topk_weights']['raw'])]
    raw = struct.pack('<64i', *(v for pair in expected_pairs(ids, weights) for v in pair))
    return validate_metadata(raw, packet)


class CandidateCall:
    def __init__(self, launch, baseline, metadata, paired):
        self.launch = launch; self.baseline = baseline; self.metadata = metadata; self.paired = paired

    def __call__(self, packet, tensors, B, Bs):
        A, As, ids, route, pairs, C = tensors
        assert packet['M'] == A.shape[0], 'PAIR_PACKET_M'
        self.launch(self.baseline, self.metadata, self.paired, A, B, C, As, Bs, ids, route, pairs)

    @staticmethod
    def kernel_nodes_per_call(packet):
        assert type(packet['M']) is int and packet['M'] in (1, 4), 'PAIR_M_SCOPE'
        return 1 if packet['M'] == 1 else 2

    @staticmethod
    def readback(packet, tensors, torch):
        # Caller has consumed/completed its event span. This diagnostic D2H
        # is outside timing and never discovers routes for the hot launch.
        pairs = tensors[-2]
        if packet['M'] == 1:
            assert pairs is None, 'C1_METADATA_FORBIDDEN'
            return expected_evidence(packet)
        assert pairs is not None, 'MISSING_GPU_PAIR_WORKSPACE'
        raw = pairs.detach().cpu().view(torch.uint8).numpy().tobytes()
        return validate_metadata(raw, packet)


def candidate_sample(sample):
    """/16 means a logical call, including metadata on C4, never one kernel."""
    assert set(sample) == {'graph_microseconds', 'repeat_count', 'kernel_average_microseconds'}
    assert type(sample['repeat_count']) is int and sample['repeat_count'] == 16
    whole = sample['graph_microseconds']
    assert type(whole) in (int, float) and math.isfinite(whole) and whole > 0
    assert sample['kernel_average_microseconds'] == whole / 16
    return dict(graph_microseconds=whole, repeat_count=16, logical_call_average_microseconds=whole / 16)
