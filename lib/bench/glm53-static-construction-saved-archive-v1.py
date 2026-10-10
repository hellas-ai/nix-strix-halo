#!/usr/bin/env python3
"""Recompute the completed static construction control from saved data only."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct

G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
R = G / 'runs/codex-static-partial-construction-v1'
O = G / 'runs/codex-static-partial-construction-v1-supervisor'
B = G / 'codex/corrected-cache-tail-frozen-v5'
TARGETS = ('partial-fresh-a', 'partial-cached-branch', 'partial-aligned-cached')
COUNTS = {'scores': 32, 'full': 4}
SPEC = importlib.util.spec_from_file_location('saved_byte_utilities',
    Path(__file__).with_name('glm53-kda-recompute-saved-archive-v1.py'))
U = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(U)  # stdlib utilities only; its audit/run entrypoint is not called.


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def chosen(left, right):
    assert left['input_ids'] == right['input_ids'] and left['output_ids'] == right['output_ids']
    delta = [u-v for u, v in zip(left['output_logprobs'], right['output_logprobs'], strict=True)]
    assert len(delta) >= 2 and all(math.isfinite(v) for v in delta)
    return {'positive_positions': len(delta)-1, 'max_abs_delta': max(map(abs, delta[1:])),
            'mean_nll_delta': -math.fsum(delta[1:]) / (len(delta)-1),
            'rms_delta': math.sqrt(math.fsum(v*v for v in delta[1:]) / (len(delta)-1)),
            'prefill_max_abs_delta': abs(delta[0]), 'per_position_left_minus_right': delta}


def vectors(left, right):
    result = []
    for position, (a, b) in enumerate(zip(left['output_vocab_logprobs'], right['output_vocab_logprobs'], strict=True)):
        assert len(a) == len(b) == 154880
        assert all(type(v) in (float, int) and math.isfinite(v) for v in a+b)
        delta = [u-v for u, v in zip(a, b, strict=True)]
        result.append({'position': position, 'elements': len(delta),
            'differing_float_values': sum(u != v for u, v in zip(a, b, strict=True)),
            'max_abs_delta': max(map(abs, delta)),
            'rms_delta': math.sqrt(math.fsum(v*v for v in delta) / len(delta)),
            'left_f64le_sha256': hashlib.sha256(struct.pack('<' + 'd'*len(a), *a)).hexdigest(),
            'right_f64le_sha256': hashlib.sha256(struct.pack('<' + 'd'*len(b), *b)).hexdigest()})
    return result


def run():
    read, sha = U.read, U.sha
    session, assessment, plan = (read(R / n) for n in ('session-long.json', 'numeric/assessment.json', 'numeric/plan.json'))
    seal = read(R / 'numeric/sealed-ids.json')
    assert sha(R / 'numeric/sealed-ids.json') == session['sealed_ids_sha256'] == plan['sealed_ids_sha256']
    assert session['sealed_ids_sha256'] == '3604f9da8192d140aeb88dc16e7bf1717a1191d486e51bbcd1bd3009b9a16b0b'
    assert session['errors'] == [] and session['summary'] == {'failed': 0, 'protocol_errors': 0}
    assert session['numerical_status'] == assessment['status'] == 'FAIL_BOUNDED_CHOSEN_ID_CHECK'
    traces, rows, projected, expected = {}, {}, {}, {}
    requests = {r['label']: r for r in plan['requests']}
    assert len(requests) == 6 and plan['adaptive'] == '0' and plan['phases'] == ['A', 'B']
    target_input = requests[TARGETS[0]]['payload']['input_ids']
    assert len(target_input) == 1277 and all(requests[n]['payload']['input_ids'] == target_input for n in TARGETS)
    for phase in ('A', 'B'):
        for kind, count in COUNTS.items():
            name = phase + '-' + kind + '.json'
            assert sha(R / 'numeric' / name) == session['collected_sha256'][name]
            traces[(phase, kind)] = read(R / 'numeric' / name)
            trace = traces[(phase, kind)]
            rows[(phase, kind)] = {r['label']: r for r in trace['rows']}
            assert [r['label'] for r in trace['rows']] == list(requests) and len(trace['rows']) == 6
            for side in ('before', 'after'):
                samples = trace['cache_reset'][side]
                assert samples and all(all(type(row[k]) is int and row[k] == 0 for k in U.IDLE) for row in samples[-1])
            assert trace['cache_reset']['response_sha256'] == '8cdea2a5c5b674710a54ffe32275c8d96a2f1bfeb88fdc7f0431b279f12f10b7'
            selected = []
            for row in trace['rows']:
                request = requests[row['label']]
                assert row['input_ids'] == request['payload']['input_ids']
                assert row['prompt_tokens'] == request['prompt_len'] == len(row['input_ids'])
                assert row['prompt_sha256'] == request['sha256'] == digest(row['input_ids'])
                assert row['cached_tokens'] == request['expected_cached_tokens']
                alias = plan['aliases'].get(row['label'], row['label'])
                assert row['output_ids'] == seal['ids'][kind][alias]
                wanted = count if row['label'] in TARGETS else 1
                assert len(row['output_ids']) == len(row['output_logprobs']) == wanted
                assert row['finish_reason'] == {'length': wanted, 'type': 'length'}
                assert all(math.isfinite(v) for v in row['output_logprobs'])
                assert all(v is None for v in row['spec'].values())
                assert row['rid'] == f'static-partial-construction-v1-{phase}-{kind}-' + row['label']
                rid_hash = hashlib.sha256(row['rid'].encode()).hexdigest()
                for position, token in enumerate(row['output_ids']):
                    key = rid_hash + ':' + str(position)
                    assert key not in expected
                    expected[key] = {'token_id': token, 'seq_len': len(row['input_ids'])+position,
                                     'forward_mode': 'EXTEND' if position == 0 else 'DECODE'}
                selected.append({'label': row['label'], 'rid_sha256': rid_hash,
                    'input_ids_sha256': digest(row['input_ids']), 'prompt_tokens': row['prompt_tokens'],
                    'cached_tokens': row['cached_tokens'], 'output_ids_sha256': digest(row['output_ids']),
                    'output_count': wanted, 'finish_reason': row['finish_reason'],
                    'chosen_logprobs': row['output_logprobs']})
            projected[name] = {'rows': selected, 'cache_reset': trace['cache_reset']}
    assert expected == read(R / 'numeric/expected-hook.json') and len(expected) == 228
    recomputed, full = {}, {}
    for kind in COUNTS:
        controls = [chosen(rows[('A', kind)][label], rows[('B', kind)][label]) for label in TARGETS]
        assert all(v['max_abs_delta'] == v['prefill_max_abs_delta'] == 0 for v in controls)
        assert assessment['controls'][kind]['max_abs_limit'] == .002
        assert assessment['controls'][kind]['abs_mean_nll_limit'] == .0005
        recomputed[kind] = {'A_minus_B': dict(zip(TARGETS, controls, strict=True)), 'construction': {}}
        for phase in ('A', 'B'):
            lane = rows[(phase, kind)]
            for left, right in ((TARGETS[0], TARGETS[1]), (TARGETS[0], TARGETS[2]), (TARGETS[1], TARGETS[2])):
                name = phase + '-' + left + '-minus-' + right
                metric = chosen(lane[left], lane[right])
                recorded = assessment['comparisons'][kind][name]
                assert all(metric[k] == recorded[k] for k in ('positive_positions', 'max_abs_delta', 'mean_nll_delta', 'rms_delta', 'prefill_max_abs_delta'))
                metric['within_original_chosen_ID_limits'] = metric['max_abs_delta'] <= .002 and abs(metric['mean_nll_delta']) <= .0005
                assert metric['within_original_chosen_ID_limits'] is recorded['chosen_ID_within_static_limits']
                recomputed[kind]['construction'][name] = metric
                if kind == 'full':
                    full[name] = vectors(lane[left], lane[right])
            if kind == 'full':
                for label in TARGETS:
                    full['A-' + label + '-minus-B-' + label] = vectors(rows[('A', kind)][label], rows[('B', kind)][label])
    assert all(all(v['differing_float_values'] == 0 for v in values) for key, values in full.items()
               if 'partial-fresh-a-minus-partial-aligned-cached' in key or '-minus-B-' in key)
    assert assessment['full_vector_pass'] is assessment['sampled_law_pass'] is False
    coverage = read(R / 'forced-coverage.json')
    for host, rank in (('strix-3', 0), ('strix-4', 1), ('strix-2', 2), ('strix-1', 3)):
        journal = read(R / ('forced-' + host + '.json'))
        assert journal['invalid_hook_sha256'] == [] and journal['error_lines'] == 0
        seen, pids = {}, set()
        for row in journal['records']:
            key = row['request_sha256'] + ':' + str(row['position'])
            assert key in expected and key not in seen and row['rank'] == rank
            assert row['unknown_fields_count'] == 0 and row['raw_logprobs_before_forcing'] is True
            assert all(row[k] == value for k, value in expected[key].items())
            seen[key] = row; pids.add(row['pid'])
        assert set(seen) == set(expected) and len(pids) == 1
        assert coverage['ranks'][host] == {'records': 228, 'scheduler_journal_pid': next(iter(pids)), 'positive_DECODE': 204}
    parent, outer = read(R / 'parent-result.json'), read(O / 'result.json')
    assert parent['exit'] == 0 and parent['failures'] == [] and all(parent['checks'].values())
    assert parent['numerical_equivalence'] == 'UNASSESSED' and parent['fleet_exclusive'] is False
    assert outer['status'] == 'COMPLETE_STATIC_PARTIAL_CONSTRUCTION' and outer['failures'] == []
    assert outer['fd_closed_after_cleanup_attempts'] is True and outer['explicit_unlock_performed'] is False
    U.zero(outer['cleanup']['aggregate'])
    assert outer['cleanup']['aggregate']['anchor_reservation_claim'] == 'NOT_ASSERTED'
    local = U.pairs(R, '.owner.json', '.cleanup.json', 15)
    outer_pairs = U.pairs(O / 'owned', '-owner.json', '-cleanup.json', 1)
    lane = outer['completed_lanes'][0]
    assert lane['exit'] == 0 and lane['session_sha256'] == sha(R / 'session-long.json')
    assert lane['parent_result_sha256'] == sha(R / 'parent-result.json')
    assert lane['owner_sha256'] == sha(O / 'owned/off-parent-owner.json')
    assert lane['cleanup_sha256'] == sha(O / 'owned/off-parent-cleanup.json')
    before, after = read(R / 'before.json'), read(R / 'after.json')
    assert set(before) == set(after) == {f'strix-{i}' for i in range(1, 5)}
    assert all(before[h]['boot'] == after[h]['boot'] and before[h]['dropins'] == after[h]['dropins'] == [] for h in before)
    chat = read(R / 'production-chat.json')['choices'][0]
    assert chat['message']['content'] == '42' and chat['finish_reason'] == 'stop'
    lease, acquired = read(R / 'caller-lock.json'), read(O / 'lease-acquired.json')
    retained = outer['cleanup']['retained_lease']
    assert all((v['device'], v['inode'], v['inherited_fd']) == (41, 114051952, 4) for v in (lease, acquired, retained))
    assert lease['same_open_description_exclusive'] is lease['separate_shared_open_blocked'] is lease['separate_open_blocked'] is True
    assert retained['same_open_description_EX'] is retained['separate_shared_and_exclusive_opens_blocked'] is True
    assert outer['cleanup']['lease_id'] == acquired['lease_id']
    source_pins = read(R / 'source-sha256.json')
    for name, pin in source_pins.items():
        assert sha(R / name) == pin
    assert sha(B / 'manifest.json') == '8d9dd7b8b43237288d3e2362e613ab0838120d18bae2772057e9b50fa50e6e95'
    manifest = read(B / 'manifest.json')
    for name, pin in manifest['files'].items():
        assert sha(B / name) == pin
    source_names = ('static-partial-construction-arm-v1.py', 'static-partial-construction-check-v1.py',
        'static-partial-construction-supervisor-v1.py', 'adaptive-numeric-arm-v1.py',
        'adaptive-numeric-check-v1.py', 'adaptive-session-supervisor-v1.py', 'serial-prefix-control-v4-supervisor-root-v2.py')
    sources = {name: sha(G / 'codex' / name) for name in source_names}
    assert sources['static-partial-construction-arm-v1.py'] == source_pins['parent-arm.py']
    assert sources['static-partial-construction-check-v1.py'] == source_pins['src/numeric-check.py']
    outer_source = read(O / 'source-plan.json')
    assert outer_source['source_sha256'] == sources['static-partial-construction-supervisor-v1.py']
    assert outer_source['parent_sha256'] == source_pins['parent-arm.py']
    assert outer_source['support_sha256'] == sources['serial-prefix-control-v4-supervisor-root-v2.py']
    owned_bundle = G / 'codex/serial-prefix-control-arm-v4'
    assert sha(owned_bundle / 'manifest.json') == '14409b4f95a1c864363da0081182119012c1f7ee422034e3fd616a9a5483ef70'
    for name, pin in outer_source['reused_ownership_pins'].items():
        assert sha(owned_bundle / name) == pin
    env = read(R / 'expected-env.json')
    assert env['SGLANG_GLM53_ADAPTIVE_PREFILL'] == '0' and env['SGLANG_GLM53_FORCE_DECODE_REFERENCE'] == '1'
    assert env['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'] == env['SGLANG_GLM53_PREFILL_GEOMETRY_TRACE'] == '0'
    return {'schema': 'glm53-static-partial-construction-saved-independent-v1',
        'status': 'FAIL_BOUNDED_CHOSEN_ID_CHECK_WITH_COMPLETED_RESTORATION',
        'auditor_sha256': sha(__file__), 'saved_utilities_sha256': sha(Path(SPEC.origin)),
        'inventories': {'arm': U.inventory(R), 'supervisor': U.inventory(O)},
        'source_pins': source_pins, 'source_dependencies_sha256': sources,
        'outer_ownership_bundle_manifest_sha256': sha(owned_bundle / 'manifest.json'),
        'outer_reused_ownership_pins_verified': outer_source['reused_ownership_pins'],
        'reused_bundle_manifest_sha256': sha(B / 'manifest.json'), 'reused_bundle_manifest': manifest,
        'manifest_scope': 'Historical 96558 control/ownership source bundle; actual candidate request settings below select ixij/jf8.',
        'sealed_ids': seal, 'sealed_ids_sha256': sha(R / 'numeric/sealed-ids.json'),
        'plan_sha256': sha(R / 'numeric/plan.json'), 'plan_summary': {k:v for k,v in plan.items() if k != 'requests'},
        'request_source_projections': [{k:v for k,v in r.items() if k != 'payload'} for r in plan['requests']],
        'requested_environment': env, 'saved_server_configuration': read(R / 'numeric/server.json'),
        'row_numeric_projections': projected, 'chosen_ID_comparisons_recomputed': recomputed,
        'full_vector_all_positions_recomputed': full,
        'original_assessment': assessment, 'session': session, 'forced_coverage_recomputed': coverage,
        'supervision': {'parent': parent, 'outer': outer, 'local_pairs': local, 'outer_pairs': outer_pairs,
            'controller_identity': U.identity(read(O / 'controller-owner.json')),
            'caller_lease': lease, 'acquired_lease': acquired, 'retained_lease': retained},
        'restoration': {'before': before, 'after': after, 'untrimmed_chat42': True, 'finish_reason_stop': True,
            'final_idle': {n: U.idle(R / n) for n in ('idle-before.json', 'idle-candidate.json',
                'idle-after-session.json', 'idle-after-restored-chat.json')}},
        'limits': ['Overall chosen-ID check FAIL; exact A/B and cold/aligned are bounded observations, not model-law qualification.',
            'No cache state tensors or per-layer arithmetic were inspected; no cause assigned.',
            'Full arrays remain in the original saved files; archive retains file hashes and recomputed scalar/vector summaries only.',
            'Vector hashes describe little-endian FP64 encoding of JSON-decoded values, not original GPU storage bits.',
            'Full-vector and position-zero results are diagnostic; original positive chosen-ID policy excludes position zero.',
            'Forced DECODE coverage attests recorded ID/mode/sequence lengths per rank, not all computation geometry.',
            'Requested PM4=1 does not attest retained backend, GPU busy time or physical roofline.',
            'Candidate startup and restoration intentionally change production PIDs/births; boots and drop-ins remain fixed.',
            'Campaign EX receipt is not a claim of physical fleet exclusivity.'],
        'GPU_or_network_operations_by_auditor': False, 'model_quality_PASS': False, 'sampled_law_PASS': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    output = parser.parse_args().out.absolute()
    assert not output.exists() and not any(p.is_symlink() for p in (output, *output.parents))
    assert not any(output.is_relative_to(p.resolve()) for p in (R, O, B))
    report = run()
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': report['status'], 'sha256': U.sha(output), 'bytes': output.stat().st_size}))
