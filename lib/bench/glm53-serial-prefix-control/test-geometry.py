#!/usr/bin/env python3
"""CPU schema/canonicalization controls; synthetic records, no live tracing."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


geometry = load(HERE / 'geometry.py', 'serial_geometry_cpu')
CHECKER = Path('/mnt/Home/src/nix-strix-halo-glm53-mtp/lib/bench/glm53-prefill-geometry-trace-check.py')
checker = load(CHECKER, 'actual_prospective_trace_checker')
PLAN = {'inputs': [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]]}


def rechain(records, rank):
    previous = '0' * 64; epoch = 0
    for i, record in enumerate(records):
        record.update(version=1, serial=i, epoch=epoch, rank=rank, previous_sha256=previous)
        previous = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        if record['kind'] == 'reset_completed': epoch += 1
    return records


def fixture(rank, offset=0):
    records = [{'kind': 'reset_completed', 'submitted_total': 0, 'completed_total': 0,
                'requests': 0, 'finished': 0, 'pending': 0}]
    event, life = 0, 0
    for kind, phase in geometry.PHASES:
        cache = {}
        for row, role in enumerate([*(f'warm-{i}' for i in range(4)), *(f'measure-{i}' for i in range(1, 4))]):
            index = int(role.split('-')[1]); ids = PLAN['inputs'][index]
            request = f'glm53-serial-prefix-control-v1-{kind}-{phase}-{role}'
            rid = hashlib.sha256(request.encode()).hexdigest()
            active, ping0, ping1 = offset + 10 + row * 4, offset + 11 + row * 4, offset + 12 + row * 4
            prefix = 0 if role.startswith('warm-') else 2
            match = {'kind': 'match', 'lifecycle_id': life, 'request_sha256': rid,
                'prefix_sha256': geometry.digest_ids(ids[:prefix]), 'depth': prefix,
                'cow': prefix > 0, 'donation_id': None if prefix == 0 else cache[index]['life']}
            if prefix:
                match.update(source_event=cache[index]['event'], slot_logical=cache[index]['slot'], slot_physical=cache[index]['slot'])
            records.append(match); match_id = life; life += 1
            cow = -1 if prefix == 0 else cache[index]['slot']
            slots = [active, ping0, ping1, cow, ping0, active]
            peer = {'request_sha256': rid, 'marked': True, 'origin_sha256': geometry.digest_ids(ids),
                'origin_len': len(ids), 'chunk_sha256': geometry.digest_ids(ids[prefix:]),
                'seq_len': len(ids), 'prefix_len': prefix, 'extend_len': len(ids) - prefix,
                'req_slot': offset + 1, 'checkpoint_depth': 2, 'keep_index': 0,
                'track_depth_encoded': 3, 'track_mask': True, 'needs_clear': prefix == 0,
                'slots_logical': slots, 'slots_physical': list(slots), 'cow_match_event': match_id if prefix else None}
            deferred = {'mamba_clear_indices': [active]} if prefix == 0 else {
                'mamba_cow_src_indices': [cow], 'mamba_cow_dst_indices': [active]}
            records.append({'kind': 'submitted', 'event_id': event, 'mode': 'EXTEND', 'peers': 1, 'live_M': len(ids) - prefix})
            records.append({'kind': 'completed', 'event_id': event, 'mode': 'EXTEND', 'live_M': len(ids) - prefix,
                'executed_M': len(ids) - prefix, 'executed_bs': 1, 'dispatch': 'eager',
                'deferred_ops': deferred, 'peers': [peer]})
            records.append({'kind': 'donation', 'lifecycle_id': life, 'request_sha256': rid,
                'prefix_sha256': geometry.digest_ids(ids[:2]), 'depth': 2, 'keep_index': 0,
                'inserted': prefix == 0, 'finished': True, 'source_event': event,
                'slot_logical': ping0, 'slot_physical': ping0})
            if prefix == 0: cache[index] = {'life': life, 'event': event, 'slot': ping0}
            life += 1; event += 1
            records.append({'kind': 'request_finished', 'request_sha256': rid})
        records.append({'kind': 'reset_completed', 'submitted_total': event, 'completed_total': event,
                        'requests': 7, 'finished': 7, 'pending': 0})
    return rechain(records, rank)


class GeometryTests(unittest.TestCase):
    def full(self): return {r: fixture(r, r * 100) for r in range(4)}

    def test_actual_schema_and_cross_rank_label_bijection(self):
        result = geometry.compare(self.full(), PLAN, checker.validate)
        self.assertEqual(result['status'], 'PASS_STRICT_SERIAL_GEOMETRY_COHORT')
        self.assertEqual(result['requests_per_rank'], 42)
        self.assertFalse(result['state_contents_attested'])
        self.assertFalse(result['physical_remapping_attested'])
        self.assertFalse(result['per_layer_dispatch_attested'])

    def test_16byte_token_encoding_differs_from_historical_JSON(self):
        expected = hashlib.sha256(b'\x00\x00\x00\x00\x01\x00\x00\x00\x02\x00\x00\x00\x03\x00\x00\x00').hexdigest()
        self.assertEqual(geometry.digest_ids([0, 1, 2, 3]), expected)
        self.assertNotEqual(expected, hashlib.sha256(json.dumps([0, 1, 2, 3]).encode()).hexdigest())

    def test_changed_actual_executed_M_invalidates_geometry(self):
        rows = self.full()
        next(r for r in rows[1] if r['kind'] == 'completed' and r['epoch'] == 3)['executed_M'] += 1
        rechain(rows[1], 1)
        with self.assertRaisesRegex(ValueError, '^GEOMETRY_PASS_OR_RANK_DIFFERENCE$'):
            geometry.compare(rows, PLAN, checker.validate)

    def test_unmarked_peer_is_refused_instead_of_omitted(self):
        rows = self.full(); records = rows[0]
        submitted = next(r for r in records if r['kind'] == 'submitted')
        completed = next(r for r in records if r['kind'] == 'completed')
        extra = deepcopy(completed['peers'][0]); extra.update(marked=False, request_sha256='f' * 64)
        submitted.update(peers=2, live_M=8); completed.update(live_M=8, executed_M=8, executed_bs=2)
        completed['peers'].append(extra); rechain(records, 0)
        with self.assertRaisesRegex(ValueError, '^GEOMETRY_FOREIGN_OR_EXTRA_PEER$'):
            geometry.compare(rows, PLAN, checker.validate)

    def test_chunk_bytes_and_missing_chunk_refused(self):
        rows = self.full()
        next(r for r in rows[0] if r['kind'] == 'completed')['peers'][0]['chunk_sha256'] = 'a' * 64
        rechain(rows[0], 0)
        with self.assertRaisesRegex(ValueError, '^GEOMETRY_CHUNK_HASH$'):
            geometry.compare(rows, PLAN, checker.validate)
        rows = self.full(); rows[0].pop(-1)
        with self.assertRaises(AssertionError): geometry.compare(rows, PLAN, checker.validate)

    def test_initial_match_hash_is_bound_to_known_tokens(self):
        rows = self.full()
        next(r for r in rows[0] if r['kind'] == 'match')['prefix_sha256'] = 'a' * 64
        rechain(rows[0], 0)
        with self.assertRaisesRegex(ValueError, '^GEOMETRY_LIFECYCLE_PREFIX_HASH$'):
            geometry.compare(rows, PLAN, checker.validate)

    def test_arbitrary_first_extend_prefix_is_invalid(self):
        rows = self.full(); records = rows[0]
        start = next(r for r in records if r['kind'] == 'submitted')
        end = next(r for r in records if r['kind'] == 'completed')
        start['live_M'] = 3; end.update(live_M=3, executed_M=3)
        end['peers'][0].update(prefix_len=1, extend_len=3, chunk_sha256=geometry.digest_ids(PLAN['inputs'][0][1:]))
        rechain(records, 0)
        with self.assertRaisesRegex(ValueError, '^GEOMETRY_INITIAL_MATCH_DEPTH$'):
            geometry.compare(rows, PLAN, checker.validate)

    def test_donation_beyond_known_context_is_unsupported(self):
        rows = self.full()
        next(r for r in rows[0] if r['kind'] == 'completed')['peers'][0]['checkpoint_depth'] = 5
        donation = next(r for r in rows[0] if r['kind'] == 'donation')
        donation.update(depth=5, prefix_sha256=geometry.digest_ids(PLAN['inputs'][0] + [7]))
        rechain(rows[0], 0)
        with self.assertRaisesRegex(ValueError, '^GEOMETRY_DEPTH_OUTSIDE_SEALED_TOKEN_CONTEXT$'):
            geometry.compare(rows, PLAN, checker.validate)

    def test_sealed_generated_context_used_for_hashes_not_invented(self):
        seal = {kind: {role: [7] for role in [*(f'warm-{i}' for i in range(4)), *(f'measure-{i}' for i in range(1, 4))]}
                for kind in ('scores', 'full')}
        roles = geometry.request_map(PLAN, seal)
        value = next(v for v in roles.values() if v[2] == 'warm-0')
        self.assertEqual(value[4], PLAN['inputs'][0] + [7])
        self.assertNotEqual(geometry.digest_ids(value[4]), geometry.digest_ids(value[3]))
        with self.assertRaisesRegex(ValueError, '^GEOMETRY_SEALED_CONTEXT_IDS$'):
            seal['scores']['warm-0'] = [True]
            geometry.request_map(PLAN, seal)

    def test_slot_reuse_relations_are_preserved(self):
        rows = self.full()
        row = next(r for r in rows[2] if r['kind'] == 'completed' and r['epoch'] == 3)
        row['peers'][0]['req_slot'] += 1
        rechain(rows[2], 2)
        with self.assertRaisesRegex(ValueError, '^GEOMETRY_PASS_OR_RANK_DIFFERENCE$'):
            geometry.compare(rows, PLAN, checker.validate)

    def test_wrong_COW_source_fails_base_lifecycle_validator(self):
        rows = self.full()
        row = next(r for r in rows[0] if r['kind'] == 'completed' and r['peers'][0]['cow_match_event'] is not None)
        row['peers'][0]['slots_logical'][3] += 1
        row['peers'][0]['slots_physical'][3] += 1
        rechain(rows[0], 0)
        with self.assertRaises(AssertionError): geometry.compare(rows, PLAN, checker.validate)

    def test_missing_or_unknown_schema_is_invalid(self):
        rows = self.full()
        next(r for r in rows[0] if r['kind'] == 'completed')['unknown_message'] = 'not permitted'
        rechain(rows[0], 0)
        with self.assertRaises(AssertionError): geometry.compare(rows, PLAN, checker.validate)
        with self.assertRaisesRegex(ValueError, '^GEOMETRY_RANK_COVERAGE$'):
            geometry.compare({0: rows[0]}, PLAN, checker.validate)


if __name__ == '__main__': unittest.main()
