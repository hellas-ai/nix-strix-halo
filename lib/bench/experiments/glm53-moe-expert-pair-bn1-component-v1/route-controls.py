"""Bounded cloned-route controls; original baseline, never captured C, is reference."""
import copy
import hashlib
import struct

CASES = ('invalid_zero_signed_zero', 'odd3_even4', 'all_same_expert', 'interleaved_experts')


def make(packet):
    assert packet['M'] == 4 and len(packet['expert_ids']) >= 2, 'CONTROL_RESIDENT_EXPERTS'
    first, second = packet['expert_ids'][:2]
    original_ids = packet['ids']
    original_weights = [v[0] for v in struct.iter_unpack('<f', packet['fields']['topk_weights']['raw'])]
    mixed = ([-1, first, second]+original_ids[3:], [1., 0., -0.]+original_weights[3:])
    odd_even = ([first]*3+[second]*4+[-1]*25, [1.]*32)
    shared = ([first]*32, [1.]*32)
    interleaved = ([first, second]*16, [1.]*32)
    rows = []
    for name, (ids, weights) in zip(CASES, (mixed, odd_even, shared, interleaved), strict=True):
        assert set(e for e, w in zip(ids, weights, strict=True) if e >= 0 and w != 0) <= set(packet['expert_ids'])
        row = copy.deepcopy(packet)
        row['ids'] = ids
        row['fields']['topk_ids']['raw'] = struct.pack('<32i', *ids)
        row['fields']['topk_weights']['raw'] = struct.pack('<32f', *weights)
        row['control_case'] = name
        rows.append(row)
    return rows


def zero_slots(raw, packet):
    assert isinstance(raw, bytes) and len(raw) == 32*1024*2, 'CONTROL_OUTPUT_BYTES'
    weights = [v[0] for v in struct.iter_unpack('<f', packet['fields']['topk_weights']['raw'])]
    inactive = [i for i, (e, w) in enumerate(zip(packet['ids'], weights, strict=True)) if e < 0 or w == 0]
    assert all(raw[i*2048:(i+1)*2048] == bytes(2048) for i in inactive), 'CONTROL_INACTIVE_SLOT_NOT_POSITIVE_ZERO'
    return len(inactive)*1024


def input_hash(packet):
    return hashlib.sha256(packet['fields']['topk_ids']['raw']+packet['fields']['topk_weights']['raw']).hexdigest()
