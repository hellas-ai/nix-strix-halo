"""Prospective strict serial geometry gate on finalized all-rank trace records.

Uses the separate complete-trace validator before comparing passes. This
module imports no runtime, launches no process, and reads no device tensors.
"""
from copy import deepcopy
import hashlib
import json
import struct

PHASES = (('scores', 'NORMAL'), ('full', 'NORMAL'), ('scores', 'A'),
          ('scores', 'B'), ('full', 'A'), ('full', 'B'))


def check(value, code):
    if not value:
        raise ValueError(code)


def digest_ids(ids):
    check(all(type(t) is int and 0 <= t < 2 ** 31 for t in ids), 'GEOMETRY_TOKEN_TYPE')
    # Actual0063 token encoding; historical proposal JSON hashes are different.
    return hashlib.sha256(b''.join(struct.pack('<I', t) for t in ids)).hexdigest()


def request_map(plan, ordinary_ids=None):
    values = {}
    for kind, phase in PHASES:
        for prefix, indices in (('warm', range(4)), ('measure', range(1, 4))):
            for i in indices:
                rid = f'glm53-serial-prefix-control-v1-{kind}-{phase}-{prefix}-{i}'
                role = f'{prefix}-{i}'
                output = [] if ordinary_ids is None else ordinary_ids[kind][role]
                check(type(output) is list and all(type(t) is int and 0 <= t < 2 ** 31 for t in output),
                      'GEOMETRY_SEALED_CONTEXT_IDS')
                values[hashlib.sha256(rid.encode()).hexdigest()] = (kind, phase, role,
                    plan['inputs'][i], plan['inputs'][i] + output)
    check(len(values) == 42, 'GEOMETRY_RID_COUNT')
    return values


def split_epochs(records, roles):
    epochs, current = [], []
    for record in records:
        if record['kind'] == 'reset_completed':
            epochs.append(current); current = []
        else:
            current.append(record)
    check(not current and len(epochs) == 7 and epochs[0] == [], 'GEOMETRY_RESET_EPOCHS')
    result = {}
    for (kind, phase), epoch in zip(PHASES, epochs[1:], strict=True):
        marked = {r['request_sha256'] for r in epoch if r['kind'] == 'request_finished'}
        expected = {sha for sha, (k, p, _, _, _) in roles.items() if (k, p) == (kind, phase)}
        check(marked == expected and len(marked) == 7, 'GEOMETRY_PHASE_RIDS')
        result[(kind, phase)] = epoch
    return result


def canonical_epoch(records, roles):
    """Preserve chronology and reuse/equality with per-pass label bijections.

    Req-row, logical/physical Mamba, forward-event and lifecycle labels each
    use separate maps. Slot -1 is a sentinel, not a mapped slot. All label
    equality, reuse and donation/match/COW source references are preserved.
    """
    maps = {name: {} for name in ('req', 'slot', 'event', 'life')}
    def label(name, value):
        if value is None or value == -1:
            return value
        values = maps[name]
        if value not in values:
            values[value] = len(values)
        return values[value]
    result, extent, initial_depth = [], {}, {}
    for raw in records:
        row = {k: deepcopy(v) for k, v in raw.items()
               if k not in ('version', 'serial', 'epoch', 'rank', 'previous_sha256')}
        kind = row['kind']
        if kind in ('submitted', 'completed'):
            row['event_id'] = label('event', row['event_id'])
        if kind == 'submitted':
            check(row['peers'] == 1, 'GEOMETRY_FOREIGN_OR_EXTRA_PEER')
        elif kind == 'completed':
            check(len(row['peers']) == 1 and row['peers'][0]['marked'] is True, 'GEOMETRY_FOREIGN_OR_EXTRA_PEER')
            p = row['peers'][0]
            corpus, phase, role, ids, context = roles[p['request_sha256']]
            check(p['origin_len'] == len(ids) and p['origin_sha256'] == digest_ids(ids), 'GEOMETRY_ORIGIN_HASH')
            p['request_sha256'] = role
            p['req_slot'] = label('req', p['req_slot'])
            p['slots_logical'] = [label('slot', x) for x in p['slots_logical']]
            p['slots_physical'] = [label('slot', x) for x in p['slots_physical']]
            p['cow_match_event'] = label('life', p['cow_match_event'])
            for key in row['deferred_ops']:
                row['deferred_ops'][key] = [label('slot', x) for x in row['deferred_ops'][key]]
            if row['mode'] == 'EXTEND':
                prefix, end = p['prefix_len'], p['seq_len']
                check(0 <= prefix < end <= len(ids) and p['extend_len'] == end - prefix,
                      'GEOMETRY_CHUNK_RANGE')
                check(p['chunk_sha256'] == digest_ids(ids[prefix:end]), 'GEOMETRY_CHUNK_HASH')
                check(row['live_M'] == end - prefix, 'GEOMETRY_LIVE_M')
                if role in extent:
                    check(extent[role] == prefix, 'GEOMETRY_CHUNK_DISCONTINUITY')
                else:
                    check(role in initial_depth and prefix == initial_depth[role], 'GEOMETRY_INITIAL_MATCH_DEPTH')
                extent[role] = end
        elif kind in ('match', 'donation', 'request_finished'):
            corpus, phase, role, ids, context = roles[row['request_sha256']]
            if kind in ('match', 'donation'):
                check(0 <= row['depth'] <= len(context), 'GEOMETRY_DEPTH_OUTSIDE_SEALED_TOKEN_CONTEXT')
                check(row['prefix_sha256'] == digest_ids(context[:row['depth']]), 'GEOMETRY_LIFECYCLE_PREFIX_HASH')
            if kind == 'match' and role not in initial_depth:
                initial_depth[role] = row['depth']
            row['request_sha256'] = role
            for key, namespace in (('lifecycle_id', 'life'), ('donation_id', 'life'),
                                   ('source_event', 'event'), ('slot_logical', 'slot'), ('slot_physical', 'slot')):
                if key in row:
                    row[key] = label(namespace, row[key])
        else:
            check(False, 'GEOMETRY_RECORD_KIND')
        result.append(row)
    expected = {f'warm-{i}': len(ids) for _, _, r, ids, _ in roles.values()
                for i in range(4) if r == f'warm-{i}'}
    expected.update({f'measure-{i}': len(ids) for _, _, r, ids, _ in roles.values()
                     for i in range(1, 4) if r == f'measure-{i}'})
    check(extent == expected, 'GEOMETRY_PREFILL_COVERAGE')
    return result


def compare(records_by_rank, plan, validate_complete, ordinary_ids=None):
    """Require finalized strict validator plus full pass/rank canonical equality.

    DECODE/lifecycle chronology is retained too. A mismatch invalidates this
    particular strict control; it is not diagnosed as state corruption.
    """
    check(set(records_by_rank) == {0, 1, 2, 3}, 'GEOMETRY_RANK_COVERAGE')
    roles = request_map(plan, ordinary_ids)
    expected = [f'glm53-serial-prefix-control-v1-{kind}-{phase}-{role}'
                for kind, phase, role, _, _ in roles.values()]
    receipts, canonical, hashes = {}, {}, {}
    for rank, records in records_by_rank.items():
        receipts[rank] = validate_complete(records, expected, rank)
        check(receipts[rank]['status'] == 'PASS_COMPLETE_GEOMETRY_INVENTORY', 'GEOMETRY_BASE_VALIDATOR')
        epochs = split_epochs(records, roles)
        canonical[rank] = {key: canonical_epoch(value, roles) for key, value in epochs.items()}
        hashes[str(rank)] = {kind + '-' + phase: hashlib.sha256(json.dumps(value, sort_keys=True,
                           separators=(',', ':'), allow_nan=False).encode()).hexdigest()
                           for (kind, phase), value in canonical[rank].items()}
    for kind in ('scores', 'full'):
        baseline = canonical[0][(kind, 'NORMAL')]
        check(all(canonical[rank][(kind, phase)] == baseline for rank in range(4)
                  for phase in ('NORMAL', 'A', 'B')), 'GEOMETRY_PASS_OR_RANK_DIFFERENCE')
    return {'status': 'PASS_STRICT_SERIAL_GEOMETRY_COHORT', 'requests_per_rank': 42,
        'complete_trace_receipts': receipts, 'canonical_phase_sha256': hashes,
        'slot_labels_compared_by_bijection': True, 'chronology_and_reuse_edges_preserved': True,
        'one_peer_per_completed_forward': True, 'state_contents_attested': False,
        'physical_remapping_attested': False, 'free_operations_independently_attested': False,
        'executed_M_scope': 'ForwardBatch input_ids.numel after eager padding; not every projection local M',
        'per_layer_dispatch_attested': False, 'model_cause': 'UNASSESSED',
        'C4_qualified': False, 'sampling_law_pass': False}
