#!/usr/bin/env python3
"""Independent local-only audit of a saved corrected static cache run."""
import collections
import hashlib
import json
import math
from pathlib import Path

RUN = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-corrected-static-cache-v1')
OUT = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/corrected-static-cache-v1-independent-review.json')
RANKS = {'strix-3': 0, 'strix-4': 1, 'strix-2': 2, 'strix-1': 3}
LABELS = ('partial-fresh-a', 'partial-fresh-b', 'partial-filler', 'partial-seed',
          'partial-cached-branch', 'long-fresh-a', 'long-fresh-b', 'long-seed',
          'long-cached-branch', 'append-fresh', 'append-cached')


def read(name):
    return json.loads((RUN / name).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def token_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def finite_pair(pair):
    assert len(pair) == 3 and type(pair[0]) in (int, float) and math.isfinite(pair[0])
    assert type(pair[1]) is int and 0 <= pair[1] < 154880 and pair[2] is None


def main():
    plan = read('cache-plan.json')
    original = read('bundle/cache-plan-original.json')
    responses = read('cache-responses.json')
    depth_report = read('cache-depth.json')
    numerical_report = read('cache-invariant.json')
    assert tuple(r['label'] for r in plan['requests']) == LABELS
    assert len(original['requests']) == 11 and responses['completed_requests'] == 11
    assert set(responses['requests']) == set(responses['responses']) == set(LABELS)
    assert plan['configuration']['SGLANG_GLM53_ADAPTIVE_PREFILL'] == '0'
    assert plan['configuration']['cold_budget'] == plan['configuration']['peer_budget'] == 1024
    assert plan['configuration']['radix_checkpoint_grid'] == 1024
    requests = {r['label']: r for r in plan['requests']}
    originals = {r['label']: r for r in original['requests']}
    identities = {hashlib.sha256(r['payload']['rid'].encode()).hexdigest(): r['label']
                  for r in plan['requests']}
    assert len(identities) == 11 and identities == depth_report['rid_sha256_to_label']
    per_request = {}
    forced = {}
    for label, req in requests.items():
        payload = req['payload']
        assert payload == originals[label]['payload']
        receipt = responses['requests'][label]
        assert receipt['rid'] == payload['rid']
        assert receipt['input_ids'] == payload['input_ids']
        assert receipt['cache_salt'] == payload['cache_salt']
        assert len(payload['input_ids']) == req['prompt_len'] == receipt['prompt_len']
        assert token_sha(payload['input_ids']) == req['sha256'] == receipt['prompt_sha256']
        response = responses['responses'][label]
        meta = response['meta_info']
        assert meta['id'] == payload['rid'] and meta['prompt_tokens'] == req['prompt_len']
        assert meta['cached_tokens'] == req['expected_cached_tokens']
        assert len(response['output_ids']) == meta['completion_tokens'] == 1
        assert type(response['output_ids'][0]) is int and 0 <= response['output_ids'][0] < 154880
        assert len(meta['output_token_logprobs']) == 1
        finite_pair(meta['output_token_logprobs'][0])
        assert meta['output_token_logprobs'][0][1] == response['output_ids'][0]
        assert len(meta['output_token_ids_logprobs']) == 1
        vec = meta['output_token_ids_logprobs'][0]
        assert [p[1] for p in vec] == payload['token_ids_logprob']
        assert len(vec) == len(set(payload['token_ids_logprob'])) == 16
        for pair in vec:
            finite_pair(pair)
        forced[label] = {p[1]: p[0] for p in vec}
        assert len(meta['output_top_logprobs']) == 1 and len(meta['output_top_logprobs'][0]) == 32
        for pair in meta['output_top_logprobs'][0]:
            finite_pair(pair)
        assert meta['output_top_logprobs'][0][0][1] == response['output_ids'][0]
        per_request[label] = {
            'prompt_len': req['prompt_len'], 'prompt_sha256': req['sha256'],
            'rid_sha256': hashlib.sha256(payload['rid'].encode()).hexdigest(),
            'cached_tokens': meta['cached_tokens'], 'output_ids': response['output_ids'],
            'preserved_original_payload': True, 'finite_aligned_forced_logprobs': 16,
        }
    for label, reference in [('partial-fresh-b', 'partial-fresh-a'),
                             ('partial-cached-branch', 'partial-fresh-a'),
                             ('long-fresh-b', 'long-fresh-a'),
                             ('long-cached-branch', 'long-fresh-a'),
                             ('append-cached', 'append-fresh')]:
        assert requests[label]['payload']['input_ids'] == requests[reference]['payload']['input_ids']
        delta = max(abs(forced[label][i] - forced[reference][i]) for i in forced[label])
        assert numerical_report['comparisons'][label]['max_abs_forced_logprob_delta'] == delta
        per_request[label]['reference'] = reference
        per_request[label]['max_abs_forced_logprob_delta'] = delta
        per_request[label]['same_greedy_next_token'] = (
            responses['responses'][label]['output_ids'] == responses['responses'][reference]['output_ids'])

    # Predicted extension ranges are independently derived from actual static1024
    # scheduling and request lengths, except the deliberately packed448+576 pair.
    expected_ranges = {}
    for label, req in requests.items():
        if label == 'partial-seed':
            ranges = [(0, 576), (576, 1600)]
        else:
            start = req['expected_cached_tokens']
            ranges = []
            while start < req['prompt_len']:
                end = min(start + 1024, req['prompt_len'])
                ranges.append((start, end))
                start = end
        expected_ranges[label] = ranges
    ranks = {}
    rank_signatures = {}
    prefill = []
    for host, expected_rank in RANKS.items():
        records = [json.loads(s) for s in (RUN / (host + '-journal.jsonl')).read_text().splitlines()]
        assert all(r['kind'] in ('depth', 'prefill') for r in records)
        raw_rows = [r for r in records if r['kind'] == 'depth']
        assert all(type(r['tp_rank']) is int and r['tp_rank'] == expected_rank for r in raw_rows)
        assert all(a['row']['host_monotonic_ns'] < b['row']['host_monotonic_ns']
                   for a, b in zip(raw_rows, raw_rows[1:]))
        mapped = [dict(label=identities[r['row']['rid_sha256']], **r['row']) for r in raw_rows
                  if r['row']['rid_sha256'] in identities]
        assert len(mapped) == 84 and len(raw_rows) - len(mapped) == 8
        rank_signatures[host] = [{k: v for k, v in row.items() if k != 'host_monotonic_ns'} for row in mapped]
        rows_by_label = collections.defaultdict(list)
        for row in mapped:
            rows_by_label[row['label']].append(row)
            assert row['page_size'] == 1024 and row['is_bigram'] is False
            assert row['branching_depth'] is None and row['prefix_tokens'] == row['extend_start']
        assert set(rows_by_label) == set(LABELS)
        terminal = {}
        for label in LABELS:
            rows = rows_by_label[label]
            assert len(rows) == 2 * len(expected_ranges[label])
            terminal[label] = []
            for (a, b), (start, end) in zip(zip(rows[::2], rows[1::2]), expected_ranges[label]):
                assert a['stage'] == 'before_mamba_prepare'
                assert b['stage'] in ('before_insert', 'skip_insert')
                assert a['key_floor_basis'] == 'mamba_effective_bound'
                assert b['key_floor_basis'] == 'actual_aligned_key'
                assert all(a[k] == b[k] for k in ('finished', 'extend_start', 'extend_end',
                                                 'raw_tracked_depth', 'effective_cache_depth', 'key_floor'))
                assert (b['extend_start'], b['extend_end']) == (start, end)
                assert b['finished'] == (end == requests[label]['prompt_len'])
                # A new checkpoint exists iff this forward crosses an absolute1K
                # boundary. Older retained checkpoints are not a new donation.
                crossed = end // 1024 > start // 1024
                donated = end // 1024 * 1024 if crossed else None
                assert b['raw_tracked_depth'] == donated
                assert b['effective_cache_depth'] == b['key_floor'] == (donated or 0)
                assert b['raw_key_token_count'] // 1024 * 1024 == b['key_floor']
                if donated:
                    assert b['stage'] == 'before_insert' and b['raw_key_token_count'] == donated
                terminal[label].append({k: b[k] for k in ('stage', 'finished', 'extend_start', 'extend_end',
                                                        'raw_tracked_depth', 'effective_cache_depth', 'key_floor')})
        ranks[host] = {'tp_rank': expected_rank, 'mapped_depth_events': len(mapped),
                       'unmapped_startup_events': len(raw_rows) - len(mapped),
                       'ordered_terminal_rows': terminal}
        if host == 'strix-3':
            prefill = [r for r in records if r['kind'] == 'prefill']
    assert all(s == rank_signatures['strix-3'] for s in rank_signatures.values())
    # Two warmup request rows precede all11 fixed cases. Source-whitelisted rank0
    # aggregate logs additionally attest the partial packed pair and static tails.
    expected_prefill = [{'kind': 'prefill', 'new_sequences': 1, 'new_tokens': 34, 'cached_tokens': 0},
                        {'kind': 'prefill', 'new_sequences': 1, 'new_tokens': 25, 'cached_tokens': 0}]
    for label in LABELS:
        if label == 'partial-filler':
            expected_prefill.extend([{'kind': 'prefill', 'new_sequences': 2, 'new_tokens': 1024, 'cached_tokens': 0},
                                     {'kind': 'prefill', 'new_sequences': 1, 'new_tokens': 1024, 'cached_tokens': 0}])
        elif label != 'partial-seed':
            expected_prefill.extend({'kind': 'prefill', 'new_sequences': 1, 'new_tokens': end - start,
                                     'cached_tokens': requests[label]['expected_cached_tokens']}
                                    for start, end in expected_ranges[label])
    assert prefill == expected_prefill and len(prefill) == 43
    assert depth_report['status'] == 'FAIL'
    assert sorted(depth_report['failures']) == sorted(
        host + ':long-seed: required source geometry not observed at7580' for host in RANKS)
    assert numerical_report['structural_cache_status'] == 'PASS'
    assert numerical_report['numerical_equivalence_status'] == 'UNASSESSED'
    report = {
        'schema': 1, 'audit_mode': 'CPU local saved artifacts only; no live actions',
        'run': str(RUN), 'original_frozen_depth_status': depth_report['status'],
        'original_frozen_depth_failures': depth_report['failures'],
        'independent_geometry_conclusion': 'All11 preserved cases match observed static chronology and donation/key fields on all4 ranks',
        'rank_ordered_metadata_equal_without_host_timestamps': True,
        'rank0_prefill_aggregate_rows': prefill,
        'requests': per_request, 'ranks': ranks,
        'prospective_correction': {
            'static_final_long_seed': {'prefix': 7168, 'extend': 412, 'tracked_depth': None,
                                       'effective_new_donation_depth': 0, 'actual_new_key_depth': 0,
                                       'previously_donated_reusable_depth': 7168},
            'reason': 'The frozen plan conflates retained reusable depth7168 with a new donation at end7580; static final412 crosses no new1K boundary.',
            'analyzer_requirement': 'Validate every expected extension including null tracked depth (raw=null/effective=key=0); require preceding actual aligned7168 donation and subsequent cached7168 responses. Keep adaptive final4096+3484 donation7168 positive.',
            'negative_controls': ['missing earlier7168 donation', 'incorrect new7168 donation on final412',
                                  'missing final412 observation', 'wrong TP rank', 'raw1600/effective1024/key1024'],
            'frozen_files_modified': False, 'original_run_reclassified_PASS': False,
        },
        'scope_limits': [
            'Host diagnostic raw_tracked_depth is the logical checkpoint depth, not the GPU convolution marker. Marker1025/chunk7/conv445..447 are source-derived, not read by these journals.',
            'No GPU state/history tensors, snapshot values, layer indices, cache-slot identities or stream ordering are observed here.',
            'Matching numerical long/append vectors and partial greedy IDs do not qualify model-wide numerical equivalence; partial forced-vector discrepancy remains1.2578954696655273.',
            'The sixteen finite forced logprobs plus top32 entries are not the full vocabulary distribution.',
            'Root owns restoration; this audit did not review restoration/process lifecycle files.',
        ],
        'numerical_equivalence': 'UNASSESSED; partial cached-vs-fresh discrepancy remains',
        'performance_claim': False,
        'evidence_sha256': {name: sha(RUN / name) for name in (
            'cache-plan.json', 'cache-responses.json', 'cache-depth.json', 'cache-invariant.json',
            'bundle/cache-plan-original.json', 'bundle/src/glm53-cache-depth-check.py',
            'strix-1-journal.jsonl', 'strix-2-journal.jsonl', 'strix-3-journal.jsonl', 'strix-4-journal.jsonl')},
        'review_script_sha256': sha(Path(__file__)),
    }
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'receipt': str(OUT), 'sha256': sha(OUT),
                      'geometry': report['independent_geometry_conclusion'],
                      'frozen_status': report['original_frozen_depth_status'],
                      'numerical_equivalence': report['numerical_equivalence']}))


if __name__ == '__main__':
    main()
