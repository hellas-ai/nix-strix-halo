#!/usr/bin/env python3
"""Recompute the completed packed1024 construction control from saved data only."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import struct
import re
import sys

sys.dont_write_bytecode = True

G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
R = G / 'runs/codex-packed1024-construction-v1'
O = G / 'runs/codex-packed1024-construction-v1-supervisor'
B = G / 'codex/corrected-cache-tail-frozen-v5'
TARGETS = ('partial-fresh-a', 'partial-cached-branch', 'partial-aligned-cached', 'partial-packed1024-cached')
COUNTS = {'scores': 32, 'full': 4}
SOURCE_PINS = {
    'packed1024-construction-check-v1.py': 'a307f65afda19ef26942a81de59422fd4e32e0f9044bd5892137fafcfcc0d46a',
    'packed1024-construction-arm-v1.py': '22b5eb409bdad337da73ab3ca65922f16b2835df8782a15b962c8c26414dc9d8',
    'packed1024-construction-supervisor-v1.py': '40890c46cf524dad2158678972b055ffee768ca6dfd7e7acda0236b46f489f35',
}
PACKAGE = Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
CACHE_SOURCE = PACKAGE / 'srt/mem_cache/unified_radix_cache.py'
CACHE_SHA = '4f2ea48f6db04b835b3e0994f5f7aebd05d49841cca744a74798d7ea2876fe76'
HEX = re.compile(r'[0-9a-f]{64}')
IDLE = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens',
        'num_used_tokens', 'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')


def sha(path):
    path = Path(path)
    assert path.is_file() and not path.is_symlink(), str(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def inventory(path):
    assert not any(p.is_symlink() for p in (path, *path.parents))
    files = {}
    for p in sorted(path.rglob('*')):
        assert not p.is_symlink(), str(p)
        if p.is_file():
            files[str(p.relative_to(path))] = {'bytes': p.stat().st_size, 'sha256': sha(p)}
    return {'path': str(path), 'count': len(files), 'files': files}


def identity(value):
    out = {k: value[k] for k in ('pid', 'pgid', 'session', 'birth')}
    assert all(type(v) is int and v > 0 for v in out.values())
    assert out['pid'] == out['pgid'] == out['session']
    for key in ('ppid', 'boot', 'state'):
        if key in value:
            out[key] = value[key]
    return out


def zero(value):
    assert value['status'] == 'PASS' and value['remaining_owned_descendants'] == []
    return value


def pairs(path, owner_suffix, cleanup_suffix, expected):
    owners = {p.name[:-len(owner_suffix)]: p for p in path.glob('*' + owner_suffix)}
    cleanups = {p.name[:-len(cleanup_suffix)]: p for p in path.glob('*' + cleanup_suffix)}
    assert set(owners) == set(cleanups) and len(owners) == expected
    result = {}
    for label in sorted(owners):
        owner, cleanup = read(owners[label]), zero(read(cleanups[label]))
        assert HEX.fullmatch(owner['argv_sha256'])
        assert owner['exec_gate'] in ('Owned command blocked until this receipt was fsynced',
                                     'Command cannot execute before fsynced ownership receipt')
        assert cleanup['leader_reserved_until_cleanup'] is True
        result[label] = {'owner_sha256': sha(owners[label]), 'cleanup_sha256': sha(cleanups[label]),
                         'identity': identity(owner), 'argv_sha256': owner['argv_sha256'],
                         'exec_gate': owner['exec_gate'], 'cleanup': cleanup}
    return result


def idle(path, require_zero=True):
    rows = read(path)['loads']
    assert len(rows) == 1
    out = {k: rows[0][k] for k in IDLE}
    assert all(type(v) is int and v >= 0 for v in out.values())
    assert not require_zero or all(v == 0 for v in out.values())
    return out


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_zero_depth_control():
    """Execute selected actual diagnostic guards/calls, without cache/GPU imports."""
    assert sha(CACHE_SOURCE) == CACHE_SHA
    tree = ast.parse(CACHE_SOURCE.read_text())
    methods = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    result = {}
    for finished, name, stage in ((True, 'cache_finished_req', 'before_insert'),
                                  (False, 'cache_unfinished_req', 'skip_insert')):
        method = methods[name]
        calls = [n for n in ast.walk(method) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                 and n.func.value.id == 'glm53_cache_depth_diagnostic'
                 and any(k.arg == 'stage' and isinstance(k.value, ast.Constant) and k.value.value == stage for k in n.keywords)]
        assert len(calls) == 1
        call = calls[0]
        assert next(k.value.value for k in call.keywords if k.arg == 'finished') is finished
        emit_if = next(n for n in ast.walk(method) if isinstance(n, ast.If)
                       and any(isinstance(stmt, ast.Expr) and stmt.value is call for stmt in n.body))
        selected = copy.deepcopy(emit_if)
        if not finished:
            zero_if = next(n for n in ast.walk(method) if isinstance(n, ast.If)
                           and ast.unparse(n.test) == 'effective_cache_len <= 0')
            assert emit_if in zero_if.body
            selected = ast.If(test=copy.deepcopy(zero_if.test), body=[selected], orelse=[])
        else:
            insertion = next(n for n in ast.walk(method) if isinstance(n, ast.If)
                             and ast.unparse(n.test) == 'is_insert')
            assert emit_if in insertion.body
            # The actual finished is_insert branch has no effective-depth skip.
            assert not any(isinstance(n, ast.If) and ast.unparse(n.test) == 'effective_cache_len <= 0'
                           for n in ast.walk(insertion))
            selected = ast.If(test=copy.deepcopy(insertion.test), body=[selected], orelse=[])
        captured = []
        class Diagnostic:
            ENABLED = True
            @staticmethod
            def emit(cache, req, **value): captured.append(value)
        namespace = dict(glm53_cache_depth_diagnostic=Diagnostic,
            self=type('HostOnlyCache', (), {'is_mamba_enabled': True})(), req=object(),
            is_insert=True, effective_cache_len=0, token_ids=[], radix_key=[])
        module = ast.fix_missing_locations(ast.Module(body=[selected], type_ignores=[]))
        exec(compile(module, str(CACHE_SOURCE), 'exec'), namespace)
        assert captured == [dict(stage=stage, finished=finished, available_raw_token_count=0,
            effective_cache_depth=0, raw_key_token_count=0, key_floor=0)]
        result[name] = dict(method_line=method.lineno, emit_line=call.lineno,
            selected_source_ast_sha256=digest(ast.dump(selected, include_attributes=False)),
            actual_zero_depth_call=captured[0])
    return dict(source_sha256=CACHE_SHA, cases=result,
        scope='CPU execution of selected actual diagnostic predicates/calls with host stubs; not full cache insertion or model execution.')


def required_terminal(row, tracked):
    if tracked is None:
        finished = row['label'] in ('partial-filler', 'partial-packed1024-filler')
        assert row['finished'] is finished
        return ('before_insert' if finished else 'skip_insert', None, 0, 0)
    assert row['finished'] is True
    return ('before_insert', tracked, tracked, tracked)


def corrected_geometry(helper, paths):
    """Separate post-hoc analyzer; original reviewed helper remains immutable."""
    text = Path(helper.__file__).read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == 'geometry')
    original = ast.get_source_segment(text, node)
    old = "required=('skip_insert',None,0,0) if tracked is None else ('before_insert',tracked,tracked,tracked)"
    assert original.count(old) == 1
    changed = original.replace(old, 'required=required_terminal(row,tracked)')
    namespace = dict(helper.__dict__, required_terminal=required_terminal)
    exec(compile(changed, '<posthoc-finished-zero-depth-stage-correction>', 'exec'), namespace)
    report = namespace['geometry'](paths)
    assert report['status'] == 'PASS' and report['failures'] == []
    return report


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
        assert all(type(v) in (float, int) and math.isfinite(v) for values in (a, b) for v in values)
        delta = [u-v for u, v in zip(a, b, strict=True)]
        p, q = [], []
        for values, dest in ((a, p), (b, q)):
            offset = max(values)
            dest.extend(math.exp(v-offset) for v in values)
            mass = math.fsum(dest)
            dest[:] = [v/mass for v in dest]
        result.append({'position': position, 'elements': len(delta),
            'differing_float_values': sum(u != v for u, v in zip(a, b, strict=True)),
            'max_abs_delta': max(map(abs, delta)),
            'rms_delta': math.sqrt(math.fsum(v*v for v in delta) / len(delta)),
            'normalized_raw_tv': .5 * math.fsum(abs(u-v) for u, v in zip(p, q, strict=True)),
            'left_top1': max(range(len(a)), key=a.__getitem__),
            'right_top1': max(range(len(b)), key=b.__getitem__),
            'left_f64le_sha256': hashlib.sha256(struct.pack('<' + 'd'*len(a), *a)).hexdigest(),
            'right_f64le_sha256': hashlib.sha256(struct.pack('<' + 'd'*len(b), *b)).hexdigest()})
    return result


def run(observed_outer_exit):
    assert observed_outer_exit == 1, 'Caller must supply the actually completed outer tool exit'
    for name, pin in SOURCE_PINS.items():
        assert sha(G / 'codex' / name) == pin
    session, assessment, plan = (read(R / n) for n in ('session-long.json', 'numeric/assessment.json', 'numeric/plan.json'))
    seal = read(R / 'numeric/sealed-ids.json')
    assert sha(R / 'numeric/sealed-ids.json') == session['sealed_ids_sha256'] == plan['sealed_ids_sha256']
    assert session['sealed_ids_sha256'] == '3604f9da8192d140aeb88dc16e7bf1717a1191d486e51bbcd1bd3009b9a16b0b'
    assert session['errors'] == [] and session['summary'] == {'failed': 0, 'protocol_errors': 0}
    assert session['numerical_status'] == assessment['status']
    assert assessment['status'] in ('FAIL_BOUNDED_CHOSEN_ID_CHECK', 'PASS_BOUNDED_CHOSEN_ID_CHECK', 'INCONCLUSIVE_STATIC_CONTROL')
    traces, rows, projected, expected = {}, {}, {}, {}
    requests = {r['label']: r for r in plan['requests']}
    assert len(requests) == 9 and plan['adaptive'] == '0' and plan['phases'] == ['A', 'B']
    target_input = requests[TARGETS[0]]['payload']['input_ids']
    assert len(target_input) == 1277 and all(requests[n]['payload']['input_ids'] == target_input for n in TARGETS)
    for phase in ('A', 'B'):
        for kind, count in COUNTS.items():
            name = phase + '-' + kind + '.json'
            assert sha(R / 'numeric' / name) == session['collected_sha256'][name]
            traces[(phase, kind)] = read(R / 'numeric' / name)
            trace = traces[(phase, kind)]
            rows[(phase, kind)] = {r['label']: r for r in trace['rows']}
            assert [r['label'] for r in trace['rows']] == list(requests) and len(trace['rows']) == 9
            for side in ('before', 'after'):
                samples = trace['cache_reset'][side]
                assert samples and all(all(type(row[k]) is int and row[k] == 0 for k in IDLE) for row in samples[-1])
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
                assert row['rid'] == f'packed1024-construction-v1-{phase}-{kind}-' + row['label']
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
    assert expected == read(R / 'numeric/expected-hook.json') and len(expected) == 308
    recomputed, full = {}, {}
    for kind in COUNTS:
        controls = [chosen(rows[('A', kind)][label], rows[('B', kind)][label]) for label in TARGETS]
        positive = [v for control in controls for v in control['per_position_left_minus_right'][1:]]
        maximum = max(.002, 2*max(map(abs, positive))+1e-5)
        mean = max(.0005, 2*abs(math.fsum(positive)/len(positive))+1e-5)
        assert assessment['controls'][kind]['max_abs_limit'] == maximum
        assert assessment['controls'][kind]['abs_mean_nll_limit'] == mean
        assert assessment['controls'][kind]['caps'] == {'max_abs': .02, 'abs_mean_nll': .005}
        recomputed[kind] = {'A_minus_B': dict(zip(TARGETS, controls, strict=True)), 'construction': {}}
        for phase in ('A', 'B'):
            lane = rows[(phase, kind)]
            for left, right in itertools.combinations(TARGETS, 2):
                name = phase + '-' + left + '-minus-' + right
                metric = chosen(lane[left], lane[right])
                recorded = assessment['comparisons'][kind][name]
                assert all(metric[k] == recorded[k] for k in ('positive_positions', 'max_abs_delta', 'mean_nll_delta', 'rms_delta', 'prefill_max_abs_delta'))
                metric['within_original_chosen_ID_limits'] = metric['max_abs_delta'] <= maximum and abs(metric['mean_nll_delta']) <= mean
                assert metric['within_original_chosen_ID_limits'] is recorded['chosen_ID_within_static_limits']
                recomputed[kind]['construction'][name] = metric
                if kind == 'full':
                    full[name] = vectors(lane[left], lane[right])
            if kind == 'full':
                for label in TARGETS:
                    full['A-' + label + '-minus-B-' + label] = vectors(rows[('A', kind)][label], rows[('B', kind)][label])
        matches = all(recomputed[kind]['construction'][phase+'-'+TARGETS[0]+'-minus-'+TARGETS[3]]['within_original_chosen_ID_limits'] for phase in ('A', 'B'))
        assert matches is assessment['truncated_packed_chosen_ID_matches_cold'][kind]
        assert (maximum <= .02 and mean <= .005) is assessment['truncated_packed_calibration_valid'][kind]
    assert assessment['full_vector_pass'] is assessment['sampled_law_pass'] is False
    coverage = {'status': 'PASS_EXACT_PER_RANK_FORCED_MODE_ID_COVERAGE', 'ranks': {},
        'scope': 'Independent reconstruction from saved native unit journal records; original parent did not save forced-coverage.json after geometry assertion.'}
    assert not (R / 'forced-coverage.json').exists()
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
        coverage['ranks'][host] = {'records': 308, 'scheduler_journal_pid': next(iter(pids)), 'positive_DECODE': 272}
    helper_path = R / 'src/numeric-check.py'
    assert sha(helper_path) == SOURCE_PINS['packed1024-construction-check-v1.py']
    spec = importlib.util.spec_from_file_location('saved_packed1024_geometry', helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    assert json.loads(json.dumps(helper.plan())) == plan
    paths = {host: R / ('depth-records-'+host+'.jsonl') for host in sorted(coverage['ranks'])}
    original_geometry = helper.geometry(paths)
    original_geometry.update(source_filter_sha256=helper.DEPTH_SHA,
        journal_scheduler_pids={h: coverage['ranks'][h]['scheduler_journal_pid'] for h in coverage['ranks']})
    assert json.loads(json.dumps(original_geometry)) == read(R / 'host-geometry.json')
    assert original_geometry['status'] == 'FAIL' and len(original_geometry['failures']) == 32
    expected_failures = [host+': incorrect donation '+label+' 0:448'
        for host in coverage['ranks'] for label in ('partial-filler', 'partial-packed1024-filler') for _ in range(4)]
    assert sorted(original_geometry['failures']) == sorted(expected_failures)
    source_control = source_zero_depth_control()
    geometry = corrected_geometry(helper, paths)
    chronology = {}
    for host, observation in geometry['observed'].items():
        chronology[host] = []
        for rid, identity_ in geometry['rid_sha256_to_identity'].items():
            if identity_['label'] not in geometry['expected_seed_geometry']:
                continue
            rows_ = [r for r in observation['rows'] if r['rid_sha256'] == rid and r['stage'] in ('before_insert', 'skip_insert')]
            wanted = geometry['expected_seed_geometry'][identity_['label']]
            assert [(r['extend_start'], r['extend_end'], r['raw_tracked_depth']) for r in rows_] == wanted
            assert [r['host_monotonic_ns'] for r in rows_] == sorted(r['host_monotonic_ns'] for r in rows_)
            chronology[host].append(dict(**identity_, rid_sha256=rid, stages=[
                {k: r[k] for k in ('stage', 'host_monotonic_ns', 'extend_start', 'extend_end', 'raw_tracked_depth', 'effective_cache_depth', 'key_floor')}
                for r in rows_]))
    parent, outer = read(R / 'parent-result.json'), read(O / 'result.json')
    assert parent['exit'] == 1 and parent['failures'] == [{'phase': 'candidate', 'error_type': 'AssertionError'}]
    assert parent['checks'] == dict(session_completed=False, same_four_boots_and_dropins=True,
        restored_exact42_stop=True, restored_strict_idle=True, owned_cleanup_zero=True)
    assert parent['numerical_equivalence'] == 'UNASSESSED' and parent['fleet_exclusive'] is False
    assert outer['status'] == 'FAILED_PACKED1024_CONSTRUCTION' and outer['failures'] and outer['completed_lanes'] == []
    assert outer['fd_closed_after_cleanup_attempts'] is True and outer['explicit_unlock_performed'] is False
    zero(outer['cleanup']['aggregate'])
    assert outer['cleanup']['aggregate']['anchor_reservation_claim'] == 'NOT_ASSERTED'
    local = pairs(R, '.owner.json', '.cleanup.json', 19)
    outer_pairs = pairs(O / 'owned', '-owner.json', '-cleanup.json', 1)
    controller = read(O / 'controller-owner.json')
    child = outer_pairs['off-parent']['identity']
    assert child['ppid'] == controller['pid'] and child['boot'] == controller['boot']
    assert controller['source_sha256'] == SOURCE_PINS['packed1024-construction-supervisor-v1.py']
    assert outer['cleanup']['individual_children'] == ['off-parent']
    assert not (O / 'off-parent-completion.json').exists()
    before, after = read(R / 'before.json'), read(R / 'after.json')
    assert set(before) == set(after) == {f'strix-{i}' for i in range(1, 5)}
    assert all(before[h]['boot'] == after[h]['boot'] and before[h]['dropins'] == after[h]['dropins'] == [] for h in before)
    assert all(type(row[k]) is int and row[k] > 0 for snapshot in (before, after) for row in snapshot.values() for k in ('pid', 'birth'))
    chat = read(R / 'production-chat.json')['choices'][0]
    assert chat['message']['content'] == '42' and chat['finish_reason'] == 'stop'
    lease, acquired = read(R / 'caller-lock.json'), read(O / 'lease-acquired.json')
    handed = read(O / 'off-parent-lease.json')
    retained = outer['cleanup']['retained_lease']
    assert all((v['device'], v['inode'], v['inherited_fd']) == (lease['device'], lease['inode'], lease['inherited_fd']) for v in (lease, acquired, handed, retained))
    assert lease['same_open_description_exclusive'] is lease['separate_shared_open_blocked'] is lease['separate_open_blocked'] is True
    assert retained['same_open_description_EX'] is retained['separate_shared_and_exclusive_opens_blocked'] is True
    assert acquired['same_open_description_EX'] is handed['same_open_description_EX'] is True
    assert acquired['separate_shared_and_exclusive_opens_blocked'] is handed['separate_shared_and_exclusive_opens_blocked'] is True
    assert outer['cleanup']['lease_id'] == acquired['lease_id'] == handed['lease_id'] == controller['lease_id']
    source_pins = read(R / 'source-sha256.json')
    for name, pin in source_pins.items():
        assert sha(R / name) == pin
    assert sha(B / 'manifest.json') == '8d9dd7b8b43237288d3e2362e613ab0838120d18bae2772057e9b50fa50e6e95'
    manifest = read(B / 'manifest.json')
    for name, pin in manifest['files'].items():
        assert sha(B / name) == pin
    source_names = ('packed1024-construction-arm-v1.py', 'packed1024-construction-check-v1.py',
        'packed1024-construction-supervisor-v1.py', 'adaptive-numeric-arm-v1.py',
        'adaptive-numeric-check-v1.py', 'adaptive-session-supervisor-v1.py', 'serial-prefix-control-v4-supervisor-root-v2.py')
    sources = {name: sha(G / 'codex' / name) for name in source_names}
    assert sources['packed1024-construction-arm-v1.py'] == source_pins['parent-arm.py']
    assert sources['packed1024-construction-check-v1.py'] == source_pins['src/numeric-check.py']
    assert all(sources[name] == pin for name, pin in SOURCE_PINS.items())
    outer_source = read(O / 'source-plan.json')
    assert outer_source['source_sha256'] == sources['packed1024-construction-supervisor-v1.py']
    assert outer_source['parent_sha256'] == source_pins['parent-arm.py']
    assert outer_source['support_sha256'] == sources['serial-prefix-control-v4-supervisor-root-v2.py']
    owned_bundle = G / 'codex/serial-prefix-control-arm-v4'
    assert sha(owned_bundle / 'manifest.json') == '14409b4f95a1c864363da0081182119012c1f7ee422034e3fd616a9a5483ef70'
    for name, pin in outer_source['reused_ownership_pins'].items():
        assert sha(owned_bundle / name) == pin
    env = read(R / 'expected-env.json')
    assert env['SGLANG_GLM53_ADAPTIVE_PREFILL'] == '0' and env['SGLANG_GLM53_FORCE_DECODE_REFERENCE'] == '1'
    assert env['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'] == '1' and env['SGLANG_GLM53_PREFILL_GEOMETRY_TRACE'] == '0'
    assert sha(G / 'codex/adaptive-numeric-env-v1.json') == '9ff7d23887a8ec310ec1f577d042d005f57ef6139fca0472b2eb4bb620bf3899'
    original_env = read(G / 'codex/adaptive-numeric-env-v1.json')['plain']
    expected_env = dict(original_env, SGLANG_GLM53_ADAPTIVE_PREFILL='0', SGLANG_GLM53_FORCE_DECODE_REFERENCE='1',
        SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC='1', SGLANG_GLM53_PREFILL_GEOMETRY_TRACE='0',
        GLM_EXTRA_ARGS='--prefill-decode-interval 4 --cuda-graph-bs-decode 1 2 3 4', GLM_PM4_BOOTSTRAP=str(B / 'src/pm4-bootstrap'))
    assert env == expected_env
    assert env['GLM_RUNTIME'] == '/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'
    assert env['GLM_SERVE_BIN'] == '/nix/store/jf8bjmfcrhx743nf38cphzl0ady67cm7-glm53-serve/bin/glm53-serve'
    return {'schema': 'glm53-packed1024-construction-saved-independent-v1',
        'status': 'FAILED_ORIGINAL_OBSERVER_WITH_RESTORATION_AND_POSTHOC_GEOMETRY_PASS',
        'observed_outer_tool_exit_supplied_by_caller': observed_outer_exit,
        'auditor_sha256': sha(__file__), 'derived_from_static_auditor_sha256': 'beca8c12f34272b44c34359d919251c045021ff5d3ecf31dedad75eb4bbc9806',
        'inventories': {'arm': inventory(R), 'supervisor': inventory(O)},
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
        'original_host_geometry_sha256': sha(R / 'host-geometry.json'), 'original_host_geometry_status': original_geometry['status'],
        'original_host_geometry_failures': original_geometry['failures'],
        'posthoc_geometry_status': geometry['status'], 'posthoc_source_zero_depth_CPU_control': source_control,
        'host_chronology_recomputed': chronology,
        'host_geometry_scope': geometry['scope'], 'host_depth_filter_sha256': helper.DEPTH_SHA,
        'original_assessment': assessment, 'session': session, 'forced_coverage_recomputed': coverage,
        'supervision': {'parent': parent, 'outer': outer, 'local_pairs': local, 'outer_pairs': outer_pairs,
            'controller_identity': identity(controller),
            'caller_lease': lease, 'acquired_lease': acquired, 'handed_to_parent_lease': handed, 'retained_lease': retained},
        'restoration': {'before': before, 'after': after, 'untrimmed_chat42': True, 'finish_reason_stop': True,
            'final_idle': {n: idle(R / n) for n in ('idle-before.json', 'idle-candidate.json', 'idle-after-restored-chat.json')},
            'idle_after_session_saved': (R / 'idle-after-session.json').exists()},
        'limits': ['Original parent/outer FAIL remains unchanged; post-hoc corrected geometry is a separate saved-evidence interpretation.',
            'Chosen-ID results are bounded observations, not model-law qualification; every old and new comparison is retained.',
            'No cache state tensors or per-layer arithmetic were inspected; no cause assigned.',
            'Full arrays remain in the original saved files; archive retains file hashes and recomputed scalar/vector summaries only.',
            'Vector hashes describe little-endian FP64 encoding of JSON-decoded values, not original GPU storage bits.',
            'Full-vector and position-zero results are diagnostic; original positive chosen-ID policy excludes position zero.',
            'Forced DECODE coverage attests recorded ID/mode/sequence lengths per rank, not all computation geometry.',
            'Four-rank cache-depth events attest host-selected request ranges and donation depths, not copied GPU state or executed tile arithmetic.',
            'Host monotonic timestamps are ordered within each rank; no synchronized cross-host clock or atomic batch claim.',
            'Requested PM4=1 does not attest retained backend, GPU busy time or physical roofline.',
            'Candidate startup and restoration intentionally change production PIDs/births; boots and drop-ins remain fixed.',
            'Campaign EX receipt is not a claim of physical fleet exclusivity.'],
        'GPU_or_network_operations_by_auditor': False, 'model_quality_PASS': False, 'sampled_law_PASS': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--observed-outer-exit', type=int, choices=(1,), required=True)
    args = parser.parse_args()
    output = args.out.absolute()
    assert not output.exists() and not any(p.is_symlink() for p in (output, *output.parents))
    assert not any(output.is_relative_to(p.resolve()) for p in (R, O, B))
    report = run(args.observed_outer_exit)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': report['status'], 'sha256': sha(output), 'bytes': output.stat().st_size}))
