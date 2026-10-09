#!/usr/bin/env python3
"""Read-only first-divergence/geometry audit of the sealed failed normal bridge."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

INNER_SHA = '25b8054f645680cb4a86e9183229a4c9ccedac1c0e724a222b0f19600be70ef6'
OUTER_SHA = '92bdea2f49bf54e0fca636b2524e6887af8e5f80d4a18cba3270a4c5b67b072f'
BUNDLE_SHA = '27a96f41aa1ebb6164424efaf82535850c86ea7bf132641ece27c8ab7e9a44b8'
HOSTS = ('strix-3', 'strix-2', 'strix-4', 'strix-1')
SOURCE_FILES = ('srt/layers/quantization/fp8_utils.py', 'srt/managers/schedule_policy.py',
    'srt/managers/schedule_batch.py', 'srt/managers/scheduler.py',
    'srt/mem_cache/mamba_radix_cache.py', 'srt/model_executor/model_runner.py',
    'srt/layers/sampler.py', 'srt/sampling/glm53_forced_decode_reference.py')


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_ids(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def read(path): return json.loads(path.read_bytes())


def load(path):
    spec = importlib.util.spec_from_file_location('sealed_bridge_vector_metrics', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def rows(trace): return [row for group in trace['groups'] for row in group]


def finite(value):
    assert type(value) in (int, float) and math.isfinite(value) and value <= .001
    return value


def validate_row(row, case, forced, vocab):
    body = case['body'] if forced else case
    assert row['label'] == case['label'] and row['input_ids'] == body['input_ids']
    ids = row['output_ids']
    assert ids and all(type(token) is int and 0 <= token < vocab for token in ids)
    if forced:
        assert ids == case['expected_output_ids'] == body['sampling_params']['custom_params']['glm53_forced_decode_ids']
        # Frozen parse_generation records normalized sampling fields and omits
        # the custom key. Its exact prescribed IDs remain bound by the fixture.
        assert row['sampling_params'] == {k: v for k, v in body['sampling_params'].items() if k != 'custom_params'}
        assert row['request_sha256'] == case['expected_request_sha256'] == hashlib.sha256(body['rid'].encode()).hexdigest()
        assert row['forced_reference'] is True
    assert len(ids) == len(row['output_logprobs']) == len(row['output_top_logprobs'])
    for value in row['output_logprobs']: finite(value)
    for top in row['output_top_logprobs']:
        assert len(top) == 3 and len({token for _, token in top}) == 3
        assert all(type(token) is int and 0 <= token < vocab for _, token in top)
        for value, _ in top: finite(value)
        assert all(a[0] >= b[0] for a, b in zip(top, top[1:]))
    assert type(row['cached_tokens']) is int and 0 <= row['cached_tokens'] <= len(row['input_ids'])
    if 'output_vocab_logprobs' in row:
        assert len(row['output_vocab_logprobs']) == len(ids)
        for token, chosen, top, vector in zip(ids, row['output_logprobs'], row['output_top_logprobs'], row['output_vocab_logprobs'], strict=True):
            assert len(vector) == vocab
            for value in vector: finite(value)
            assert abs(math.fsum(math.exp(value) for value in vector) - 1) < .001
            assert abs(vector[token] - chosen) < 2e-5
            assert all(abs(vector[token_id] - lp) < 2e-5 for lp, token_id in top)


def aligned(a, b):
    assert a['label'] == b['label'] and a['input_ids'] == b['input_ids'] and a['output_ids'] == b['output_ids']
    assert a['sampling_params'] == b['sampling_params'] or {
        k: v for k, v in a['sampling_params'].items() if k != 'custom_params'} == {
        k: v for k, v in b['sampling_params'].items() if k != 'custom_params'}


def compare(a, b, maximum, vector_metrics):
    aligned(a, b)
    delta = [finite(x) - finite(y) for x, y in zip(a['output_logprobs'], b['output_logprobs'], strict=True)]
    first = next((j for j, value in enumerate(delta) if value != 0), None)
    positive = delta[1:]
    result = {'first_nonzero_chosen_id_position': first,
        'first_positive_position_exceeding_unchanged_max_limit': next((j for j, value in enumerate(delta) if j > 0 and abs(value) > maximum), None),
        'first_prefix_sha256': None if first is None else digest_ids(a['input_ids'] + a['output_ids'][:first]),
        'position_deltas': delta, 'max_abs_delta': max(map(abs, delta)),
        'positive_max_abs_delta': max(map(abs, positive)),
        'positive_mean_nll_delta': -math.fsum(positive) / len(positive)}
    if 'output_vocab_logprobs' in a:
        vector_rows = []
        for j, (va, vb) in enumerate(zip(a['output_vocab_logprobs'], b['output_vocab_logprobs'], strict=True)):
            vector_rows.append({'position': j, 'raw_vectors_bitexact': va == vb, **vector_metrics(va, vb)})
        result['all_position_full_vector_diagnostics'] = vector_rows
        result['first_nonzero_full_vector_position'] = next((row['position'] for row in vector_rows if not row['raw_vectors_bitexact']), None)
    return result


def journal_index(records, cases, rank):
    result = {}
    for ordinal, row in enumerate(records):
        key = row['request_sha256'], row['position']
        assert key not in result, 'Duplicate request/position'
        case = cases[row['request_sha256']]
        j = row['position']; prompt_len = len(case['body']['input_ids'])
        assert type(j) is int and 0 <= j < len(case['expected_output_ids'])
        assert row['seq_len'] == prompt_len + j and row['token_id'] == case['expected_output_ids'][j]
        assert row['forward_mode'] == ('EXTEND' if j == 0 else 'DECODE')
        assert row['rank'] == rank and row['raw_logprobs_before_forcing'] is True
        assert type(row['raw_batch_size']) is int and 1 <= row['raw_batch_size'] <= 4
        assert type(row['row']) is int and 0 <= row['row'] < row['raw_batch_size']
        assert row['unknown_fields_count'] == 0
        result[key] = {name: row[name] for name in ('position', 'seq_len', 'token_id', 'forward_mode', 'raw_batch_size', 'row')}
        result[key]['journal_record_ordinal'] = ordinal
    expected = {(key, j) for key, case in cases.items() for j in range(len(case['expected_output_ids']))}
    assert set(result) == expected
    return result


def verify_archive(run, checks, bundle):
    inner_path = run / 'normal-forced-bridge-receipt.json'
    outer_path = checks / 'result.json'
    assert sha(inner_path) == INNER_SHA and sha(outer_path) == OUTER_SHA
    assert sha(bundle / 'bundle.json') == BUNDLE_SHA
    manifest = read(bundle / 'bundle.json')
    assert {str(p.relative_to(bundle)) for p in bundle.rglob('*') if p.is_file() and p != bundle / 'bundle.json'} == set(manifest['files'])
    for name, expected in manifest['files'].items(): assert sha(bundle / name) == expected
    receipt = read(inner_path); outer = read(outer_path)
    assert receipt['status'] == 'FAIL_NORMAL_FORCED_BRIDGE' and receipt['restored'] is True
    assert receipt['bundle_sha256'] == BUNDLE_SHA and len(receipt['files']) == 89
    assert outer['outer_qualified'] is True and outer['qualified_control_status'] == receipt['status']
    assert outer['failures'] == [] and outer['inner_driver_exit'] == outer['wrapper_exit'] == 1
    for name in ('same_four_boots_and_benign_dropins', 'strict_idle', 'extra_owned_cleanup_zero', 'final_active_99_absent'): assert outer[name] is True
    assert {str(p.relative_to(run)) for p in run.rglob('*') if p.is_file() and p != inner_path} == set(receipt['files'])
    for name, expected in receipt['files'].items():
        path = run / name
        assert not path.is_symlink() and path.resolve().is_relative_to(run.resolve())
        assert sha(path) == expected
    assert read(run / 'plain-arm/configuration.json')['nodes'] == read(run / 'plain-arm/configuration-after.json')['nodes']
    return receipt


def fresh_output(args):
    assert not args.out.exists() and not args.out.is_symlink(), 'Output name already reserved'
    assert all(not args.out.resolve().is_relative_to(path.resolve()) for path in
               (args.run, args.checks, args.bundle, args.source)), 'Do not write inside an input archive/source tree'


def audit(args):
    receipt = verify_archive(args.run, args.checks, args.bundle)
    quality = load(args.bundle / 'src/lib/bench/glm53-generated-prefix-check.py')
    traces = {(p, k): read(args.run / 'plain' / p / (k + '.json')) for p in ('NORMAL', 'A', 'B') for k in ('scores', 'full')}
    cases = {}; fixtures = {}
    for p in ('A', 'B'):
        for k in ('scores', 'full'):
            fixture = read(args.run / 'derived' / p / (k + '-requests.json')); fixtures[p, k] = fixture
            assert fixture['source_trace_sha256'] == sha(args.run / 'plain/NORMAL' / (k + '.json'))
            for case in rows(fixture):
                key = case['expected_request_sha256']; assert key not in cases
                assert case['body']['rid'] == 'glm53-normal-forced-bridge-v1-' + p + '-' + k + '-' + case['label']
                cases[key] = case
            for row, case in zip(rows(traces[p, k]), rows(fixture), strict=True): validate_row(row, case, True, 154880)
    for k in ('scores', 'full'):
        fixture = read(args.bundle / 'normal' / (k + '-ids.json'))
        for row, case in zip(rows(traces['NORMAL', k]), rows(fixture), strict=True):
            validate_row(row, case, False, 154880)
            assert row['sampling_params'] == quality.sampling(case) and 'custom_params' not in row['sampling_params']
    journals = {}
    nodes = read(args.run / 'plain-arm/configuration.json')['nodes']
    assert set(nodes) == set(HOSTS) and {row['rank'] for row in nodes.values()} == {0, 1, 2, 3}
    for host in HOSTS:
        data = read(args.run / 'plain-arm' / (host + '-forced-journal.json'))
        assert data['error_lines'] == data['warning_lines'] == 0 and data['invalid_hook_sha256'] == []
        journals[host] = journal_index(data['records'], cases, nodes[host]['rank'])
    primary = journals[HOSTS[0]]
    assert all({key: {k: v for k, v in value.items() if k != 'journal_record_ordinal'} for key, value in j.items()} ==
               {key: {k: v for k, v in value.items() if k != 'journal_record_ordinal'} for key, value in primary.items()} for j in journals.values())
    assessment = read(args.run / 'normal-forced-bridge.json')
    results = {}; chronology = {}; warm = {}
    for kind, expected_positive in (('scores', 310), ('full', 18)):
        limits = assessment['numerical_bridge'][kind]['unchanged_calibrated_limits']; output = []; positive = []
        for gi, (normal, a, b) in enumerate(zip(traces['NORMAL', kind]['groups'], traces['A', kind]['groups'], traces['B', kind]['groups'], strict=True)):
            for ordinary, ra, rb in zip(normal, a, b, strict=True):
                row = {'group': gi, 'label': ra['label'], 'prompt_length': len(ra['input_ids']),
                    'input_ids_sha256': digest_ids(ra['input_ids']), 'output_ids_sha256': digest_ids(ra['output_ids']),
                    'cached_tokens': {p: r['cached_tokens'] for p, r in (('NORMAL', ordinary), ('A', ra), ('B', rb))},
                    'A_minus_B': compare(ra, rb, limits['max_abs_logprob'], quality.vector_metrics),
                    'NORMAL_minus_A': compare(ordinary, ra, limits['max_abs_logprob'], quality.vector_metrics),
                    'NORMAL_minus_B': compare(ordinary, rb, limits['max_abs_logprob'], quality.vector_metrics)}
                row['forced_position0'] = {p: {host: journals[host][r['request_sha256'], 0] for host in HOSTS} for p, r in (('A', ra), ('B', rb))}
                positive.extend(row['A_minus_B']['position_deltas'][1:]); output.append(row)
        assert len(positive) == expected_positive
        saved = assessment['numerical_bridge'][kind]['new_A_minus_B_diagnostic']
        assert max(map(abs, positive)) == saved['max_abs_delta'] and -math.fsum(positive) / len(positive) == saved['mean_nll_delta']
        results[kind] = {'unchanged_calibrated_limits': limits, 'positive_positions': len(positive), 'rows': output}
        for p in ('A', 'B'):
            warm[p + '-' + kind] = traces[p, kind]['warmups']
            groups = []
            for gi, group in enumerate(traces[p, kind]['groups']):
                selected = [(primary[r['request_sha256'], 0]['journal_record_ordinal'], r) for r in group]
                selected.sort(key=lambda x: x[0])
                groups.append({'group': gi, 'position0_journal_order': [r['label'] for _, r in selected],
                    'position0_rows': [{**primary[r['request_sha256'], 0], 'label': r['label']} for _, r in selected]})
            chronology[p + '-' + kind] = groups
    source_hashes = {name: sha(args.source / name) for name in SOURCE_FILES}
    return {'status': 'SEALED_FAILED_BRIDGE_FIRST_DIVERGENCE_DIAGNOSTIC',
        'script_sha256': sha(Path(__file__)), 'inner_receipt_sha256': INNER_SHA, 'outer_result_sha256': OUTER_SHA,
        'bundle_sha256': BUNDLE_SHA, 'sealed_run_files_verified': len(receipt['files']),
        'input_sha256': {name: receipt['files'][name] for name in receipt['files'] if name.startswith(('plain/', 'derived/', 'plain-arm/strix-'))},
        'source_sha256': source_hashes, 'comparisons': results, 'forced_position0_chronology': chronology,
        'forced_warm_receipts': warm, 'all_four_rank_position_id_mode_row_mapping_agrees': True,
        'cause': 'UNASSIGNED', 'sampled_law_pass': False, 'model_numerical_pass': False,
        'thresholds_widened': False, 'exclusive_fleet_assessed': False, 'live_calls': False,
        'limits': ['Journal ordinal is record order, not a forward-boundary/timestamp or exact intermediate chunk length.',
            'raw_batch_size counts requests; it does not record projection token M, peer chunks, prefix offsets or cache-state contents.',
            'Forced warm receipts prove order and completion1 only; cached-token counts and geometry of those warms were not recorded.',
            'Equal per-request cached_tokens proves equal lengths, not equal cache-state tensor bytes.',
            'Raw/top-p full-vector comparisons at all positions are diagnostics; original numerical positions/caps remain unchanged.',
            'Configuration and restoration passed; the numerical bridge remains failed.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'checks', 'bundle', 'source', 'out'): parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args(); fresh_output(args); value = audit(args)
    with args.out.open('x') as stream: json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': value['status'], 'receipt_sha256': sha(args.out), 'cause': 'UNASSIGNED'}))


if __name__ == '__main__': main()
