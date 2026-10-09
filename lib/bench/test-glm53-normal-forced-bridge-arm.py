#!/usr/bin/env python3
"""Local CPU checks; prohibit HTTP and preserve all archived fixtures."""
import ast
from copy import deepcopy
import fcntl
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch
import urllib.request

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
FROZEN = G / 'codex/forced-reference-arm-v2'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


m = load(ROOT / 'glm53-normal-forced-bridge-arm.py', 'bridge_cpu')
d = load(ROOT / 'glm53-forced-reference-arm-v2.py', 'bridge_actual_duplicate')
q = load(ROOT / 'glm53-quality-arm.py', 'bridge_actual_guards')
quality = load(ROOT / 'glm53-generated-prefix-check.py', 'bridge_actual_parser')


def fails(function, exceptions=(RuntimeError, AssertionError, ValueError, subprocess.TimeoutExpired)):
    try: function()
    except exceptions: return
    raise AssertionError('Invalid bridge accepted')


def construct(bundle, out):
    (bundle / 'fixtures').mkdir(parents=True); (bundle / 'normal').mkdir()
    (out / 'plain/NORMAL').mkdir(parents=True)
    for kind in m.KINDS:
        original = json.loads((FROZEN / 'fixtures' / (kind + '-requests.json')).read_bytes())
        for case in quality.load_rows(original):
            case['body']['input_ids'] = [x % 8 for x in case['body']['input_ids']]
            case['unscored_ordinary_warm_body']['input_ids'] = deepcopy(case['body']['input_ids'])
            case['input_ids_sha256'] = hashlib.sha256(json.dumps(case['body']['input_ids'], separators=(',', ':')).encode()).hexdigest()
        m.write(bundle / 'fixtures' / (kind + '-requests.json'), original)
        normal = m.normal_fixture(original, quality)
        m.write(bundle / 'normal' / (kind + '-ids.json'), normal)
        groups = []
        for group in normal['groups']:
            rows = []
            for case in group:
                count = case['max_new_tokens']; ids = [(pos + len(case['label'])) % 8 for pos in range(count)]
                vectors = []
                for pos in range(count):
                    logits = [(pos + 1) * (v + 2) % 5 / 7 for v in range(8)]
                    z = math.log(math.fsum(math.exp(v) for v in logits)); vectors.append([v - z for v in logits])
                top = [[(vector[v], v) for v in sorted(range(8), key=lambda v: (-vector[v], v))[:3]] for vector in vectors]
                rows.append({'label': case['label'], 'input_ids': case['input_ids'], 'output_ids': ids,
                    'sampling_params': quality.sampling(case), 'output_logprobs': [vector[token] for token, vector in zip(ids, vectors)],
                    'output_top_logprobs': top, 'output_vocab_logprobs': vectors if kind == 'full' else []})
            groups.append(rows)
        warms = []; seen = set()
        for case in quality.load_rows(normal):
            key = json.dumps(case['input_ids'])
            if key in seen: continue
            seen.add(key); warms.append({'label': case['label'], 'qualification': False, 'prompt_tokens': len(case['input_ids']), 'cached_tokens': 0})
        m.write(out / 'plain/NORMAL' / (kind + '.json'), {'status': 'CAPTURED', 'groups': groups,
            'server': {'speculative_algorithm': None}, 'vocab_size': 8 if kind == 'full' else 0,
            'warmups': warms, 'observations': {'synthetic_cpu_only': True}})
    limits = {kind: {'max_abs_logprob': .002, 'absolute_cap': .02, 'abs_mean_nll': .0005, 'mean_cap': .005} for kind in m.KINDS}
    m.write(bundle / 'bridge-dependency.json', {'calibrated_limits': limits})


def forced_traces(bundle, out):
    for pass_name in m.PASSES:
        (out / 'plain' / pass_name).mkdir()
        for kind in m.KINDS:
            fixture = m.derived_fixture(bundle, out, pass_name, kind)
            trace = deepcopy(json.loads((out / 'plain/NORMAL' / (kind + '.json')).read_bytes()))
            for row, case in zip(quality.load_rows(trace), quality.load_rows(fixture), strict=True):
                row.update(request_sha256=case['expected_request_sha256'], input_ids_sha256=case['input_ids_sha256'], forced_reference=True)
            trace.update(status='CAPTURED_FORCED_REFERENCE', prospective_pass=pass_name, sampling_distribution_tested=False,
                source_trace_sha256=fixture['source_trace_sha256'],
                request_fixture_sha256=m.sha(out / 'derived' / pass_name / (kind + '-requests.json')),
                warmups=[{'input_ids_sha256': value, 'qualification': False, 'tokens': 1}
                    for value in sorted({case['input_ids_sha256'] for case in quality.load_rows(fixture)})])
            m.write(out / 'plain' / pass_name / (kind + '.json'), trace)


def test_construction_and_numeric(directory):
    bundle, out = directory / 'bundle', directory / 'trace'; construct(bundle, out)
    with patch.object(m, 'verify', return_value={}), patch.object(m, 'modules', return_value=(q, None, None, None)), \
         patch.object(q, 'load_module', return_value=quality), patch.object(m, 'base', return_value=d), \
         patch.object(d, 'modules', return_value=(q, None, None, None)), patch.object(m, 'VOCAB_SIZE', 8), patch.object(d, 'VOCAB_SIZE', 8):
        for kind in m.KINDS:
            fixture = json.loads((bundle / 'normal' / (kind + '-ids.json')).read_bytes())
            for case in quality.load_rows(fixture):
                body = quality.generation_body(case, 8 if kind == 'full' else 0)
                assert 'custom_params' not in body['sampling_params'] and 'rid' not in body
                assert body['sampling_params']['ignore_eos'] is True and body['sampling_params']['top_p'] == .95
            trace = json.loads((out / 'plain/NORMAL' / (kind + '.json')).read_bytes())
            m.validate_normal(bundle, kind, trace, quality)
            for mutation in ('prefix', 'id', 'params', 'duplicate', 'nonfinite', 'missing', 'forced', 'warm'):
                bad = deepcopy(trace); row = bad['groups'][0][0]
                if mutation == 'prefix': row['input_ids'][0] += 1
                elif mutation == 'id': row['output_ids'][0] = True
                elif mutation == 'params': row['sampling_params']['temperature'] = .5
                elif mutation == 'duplicate': bad['groups'][1][0]['label'] = row['label']
                elif mutation == 'nonfinite': row['output_logprobs'][1] = float('nan')
                elif mutation == 'missing': row['output_top_logprobs'].pop()
                elif mutation == 'forced': row['forced_reference'] = True
                else: bad['warmups'].pop()
                fails(lambda: m.validate_normal(bundle, kind, bad, quality))
            if kind == 'full':
                for mutation in ('nonfinite', 'norm', 'chosen', 'top3', 'length'):
                    bad = deepcopy(trace); vector = bad['groups'][0][0]['output_vocab_logprobs'][1]
                    if mutation == 'nonfinite': vector[0] = float('inf')
                    elif mutation == 'norm': vector[:] = [-3.] * 8
                    elif mutation == 'chosen': bad['groups'][0][0]['output_logprobs'][1] += .01
                    elif mutation == 'top3': bad['groups'][0][0]['output_top_logprobs'][1][0][0] += .01
                    else: vector.pop()
                    fails(lambda: m.validate_normal(bundle, kind, bad, quality))
        m.derive(bundle, out)
        seen = set()
        for pass_name in m.PASSES:
            for kind in m.KINDS:
                fixture = m.derived_fixture(bundle, out, pass_name, kind)
                normal = json.loads((out / 'plain/NORMAL' / (kind + '.json')).read_bytes())
                for case, row in zip(quality.load_rows(fixture), quality.load_rows(normal), strict=True):
                    assert case['expected_output_ids'] == row['output_ids']
                    assert case['body']['sampling_params']['custom_params']['glm53_forced_decode_ids'] == row['output_ids']
                    assert case['expected_request_sha256'] not in seen; seen.add(case['expected_request_sha256'])
        assert len(seen) == 32
        forced_traces(bundle, out)
        result = m.assess(bundle, out)
        assert result['status'] == 'PASS_NORMAL_FORCED_BRIDGE' and result['sampling_distribution_tested'] is False
        assert result['numerical_bridge']['scores']['comparisons']['A']['NORMAL_minus_forced']['outputs_after_prefill'] == 310
        assert result['numerical_bridge']['full']['comparisons']['B']['NORMAL_minus_forced']['outputs_after_prefill'] == 18
        assert len(result['numerical_bridge']['full']['comparisons']['B']['NORMAL_minus_forced']['full_points']) == 12
        path = out / 'plain/A/scores.json'; saved = path.read_bytes()
        for difference, expected in ((.01, 'FAIL_NORMAL_FORCED_BRIDGE'), (0., 'PASS_NORMAL_FORCED_BRIDGE')):
            value = json.loads(saved); value['groups'][0][0]['output_logprobs'][1] -= difference
            value['groups'][0][0]['output_logprobs'][0] -= 10  # EXTEND0 is diagnostic.
            m.write(path, value); assessment = m.assess(bundle, out)
            assert assessment['status'] == expected
            assert assessment['numerical_bridge']['scores']['unchanged_calibrated_limits']['max_abs_logprob'] == .002
        path.write_bytes(saved)
        # Mutating any ordinary token after the generated-ID seal invalidates replays.
        path = out / 'plain/NORMAL/scores.json'; saved = path.read_bytes()
        value = json.loads(saved); value['groups'][0][0]['output_ids'][1] = (value['groups'][0][0]['output_ids'][1] + 1) % 8
        m.write(path, value); fails(lambda: m.derived_fixture(bundle, out, 'A', 'scores')); path.write_bytes(saved)
        extra = out / 'derived/extra.json'; extra.write_text('{}'); fails(lambda: m.derived_fixture(bundle, out, 'B', 'full')); extra.unlink()
        test_coverage(bundle, out)


def test_coverage(bundle, out):
    initial = {'nodes': {host: {'pid': rank + 100} for host, rank in q.HOST_RANKS}}
    collected = {}
    for host, rank in q.HOST_RANKS:
        records = []
        for pass_name in m.PASSES:
            for kind in m.KINDS:
                for group in m.derived_fixture(bundle, out, pass_name, kind)['groups']:
                    for row, case in enumerate(group):
                        for pos, token in enumerate(case['expected_output_ids']):
                            records.append({'request_sha256': case['expected_request_sha256'], 'row': row,
                                'position': pos, 'token_id': token, 'seq_len': len(case['body']['input_ids']) + pos,
                                'forward_mode': 'EXTEND' if pos == 0 else 'DECODE', 'rank': rank,
                                'pid': rank + 100, 'raw_batch_size': len(group), 'raw_logprobs_before_forcing': True})
        collected[host] = {'records': records, 'invalid_hook_sha256': []}
    coverage = m.reference_function(bundle, out, 'coverage')
    result = coverage(bundle, collected, initial)
    assert all(row['forced_positions'] == 688 and row['decode_positions'] == 656 for row in result['per_rank'].values())
    for mutation in ('missing', 'duplicate', 'mode', 'seq', 'token', 'pid', 'c4'):
        bad = deepcopy(collected); rows = bad['strix-3']['records']
        if mutation == 'missing': rows.pop()
        elif mutation == 'duplicate': rows.append(deepcopy(rows[0]))
        elif mutation == 'mode': rows[1]['forward_mode'] = 'EXTEND'
        elif mutation == 'seq': rows[1]['seq_len'] += 1
        elif mutation == 'token': rows[1]['token_id'] += 1
        elif mutation == 'pid': rows[0]['pid'] += 1
        else:
            for row in rows: row['raw_batch_size'] = 1; row['row'] = 0
        fails(lambda: coverage(bundle, bad, initial))


def test_guard_source():
    fn = lambda tree, name: next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    old, new = ast.parse((ROOT / 'glm53-forced-reference-arm-v2.py').read_text()), ast.parse((ROOT / 'glm53-normal-forced-bridge-arm.py').read_text())
    restoration = lambda tree: next(node for node in fn(tree, 'live').body if isinstance(node, ast.Try)).finalbody
    assert [ast.dump(node) for node in restoration(old)] == [ast.dump(node) for node in restoration(new)], 'Inherited restoration changed'
    assert m.sha(FROZEN / 'bundle.json') == m.BASE_SHA
    d.verify(FROZEN)


def test_restore(directory, mode):
    bundle = directory / ('live-bundle-' + mode); bundle.mkdir(); (bundle / 'guards').mkdir()
    m.write(bundle / 'bundle.json', {}); m.write(bundle / 'expected-env.json', {'plain': {'GLM_RUNTIME': d.RUNTIME}})
    out = directory / ('live-out-' + mode); lock = directory / 'cluster.lock'; lock.touch(exist_ok=True)
    manifest = {'campaign': str(directory), 'remote_python': '/python', 'startup_seconds': 720,
        'reference_seconds': 2130, 'phase_seconds': 300, 'cache_reset_seconds': 30,
        'assessment_seconds': 300, 'remove_seconds': 360, 'chat_seconds': 600, 'bridge_protocol': m.protocol()}
    nodes = {host: {'pid': rank + 100, 'birth': 999, 'reference_flags': {'effective': False}} for host, rank in q.HOST_RANKS}
    m.write(bundle / 'bridge-dependency.json', {'calibration_reference_flags': {host: row['reference_flags'] for host, row in nodes.items()}})
    before = {host: 'same' for host, _ in q.HOST_RANKS}; after = dict(before)
    if mode == 'boot': after['strix-3'] = 'changed'
    calls, configs = [], 0
    def run(command, log, seconds, owner):
        nonlocal configs
        calls.append(command); log.write_text('{}\n')
        m.write(log.with_suffix(log.suffix + '.owner.json'), {'owned': True})
        m.write(log.with_suffix(log.suffix + '.cleanup.json'), {'status': 'PASS', 'remaining_owned_descendants': []})
        if '--remove' in command:
            if mode == 'remove': raise subprocess.CalledProcessError(1, command)
            return
        if command[0] == 'env':
            if mode == 'term': signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            if mode == 'launch': raise subprocess.TimeoutExpired(command, seconds)
        if 'collect-normal' in command and mode == 'normal': raise RuntimeError('Synthetic normal phase failure')
        if 'collect-forced' in command and mode == 'forced': raise RuntimeError('Synthetic forced phase failure')
        if '--out' in command:
            path = Path(command[command.index('--out') + 1])
            if 'configuration' in command:
                configs += 1; value = {'nodes': deepcopy(nodes)}
                if mode == 'restart' and configs == 2: value['nodes']['strix-3']['birth'] += 1
                if mode == 'flags' and configs == 1: value['nodes']['strix-3']['reference_flags']['effective'] = True
                m.write(path, value)
            elif 'journals' in command:
                for host, _ in q.HOST_RANKS:
                    m.write(path / (host + '-forced-journal.json'), {})
                    m.write(path / (host + '-journal-safe.json'), {})
            elif 'clock-marks' in command: m.write(path, {host: (1 if 'before' in path.name else 2) for host, _ in q.HOST_RANKS})
            elif 'assess' in command: m.write(path, {'status': 'FAIL_NORMAL_FORCED_BRIDGE' if mode == 'numeric' else 'PASS_NORMAL_FORCED_BRIDGE'})
            else: m.write(path, {})
    with lock.open('a') as lease:
        if mode != 'unleased': fcntl.flock(lease, fcntl.LOCK_EX)
        with patch.object(m, 'verify', return_value=manifest), patch.object(m, 'base', return_value=d), \
             patch.object(m, 'modules', return_value=(q, None, NS(run_owned=run), None)), \
             patch.object(m, 'reference_function', return_value=lambda *args: {'status': 'PASS'}), \
             patch.object(q, 'timing_coverage', side_effect=RuntimeError('Missing aggregate C4') if mode == 'c4' else None,
                          return_value={'status': 'OBSERVED_C4_DRAW_TARGET_GRAPH'}), \
             patch.object(q, 'wait_idle') as idle, patch.object(q, 'boots', side_effect=[before, after]), patch.object(q, 'chat42') as chat:
            args = NS(bundle=bundle, out=out, lock_fd=lease.fileno(), url='http://strix-3:31041')
            if mode == 'unleased':
                fails(lambda: m.live(args)); assert not calls and not out.exists(); return
            result = m.live(args)
    assert any('--remove' in command for command in calls) and chat.call_count == 1 and idle.call_count >= 2
    receipt = json.loads((out / 'normal-forced-bridge-receipt.json').read_bytes())
    assert receipt['sampling_distribution_tested'] is False and receipt['exclusive_fleet_assessed'] is False
    if mode in ('boot', 'remove'): assert result == 1 and not receipt['restored'] and receipt['status'] == 'FAIL_RESTORATION'
    elif mode == 'success':
        assert result == 0 and receipt['restored'] and receipt['status'] == 'PASS_NORMAL_FORCED_BRIDGE'
        assert sum('reset-cache' in command for command in calls) == 3
        assert sum('collect-normal' in command for command in calls) == 2
        assert sum('collect-forced' in command for command in calls) == 4
        assert sum('clock-marks' in command for command in calls) == 2
        assert sum('derive' in command for command in calls) == 1
    elif mode == 'numeric': assert result == 1 and receipt['restored'] and receipt['status'] == 'FAIL_NORMAL_FORCED_BRIDGE'
    else: assert result == 1 and receipt['restored'] and receipt['status'] == 'FAIL_STAGE'


def main():
    test_guard_source()
    with tempfile.TemporaryDirectory() as tmp, patch('builtins.print'):
        directory = Path(tmp)
        test_construction_and_numeric(directory)
        for mode in ('unleased', 'success', 'numeric', 'launch', 'term', 'normal', 'forced', 'restart', 'flags', 'c4', 'remove', 'boot'):
            test_restore(directory, mode)
    print('PASS CPU: ordinary no-custom request construction; seal every generated ID; 310/18 positive LP positions and12 full diagnostics; exact A/B forced prefixes; duplicates/nonfinite/vector normalization/missing coverage rejected; fixed calibration never widened; actual EX lease; inherited restoration AST equality; launch/TERM/normal/forced/restart/config/C4 failures restore42/idle/same boots; boot/remove failures invalidate. No live calls or sampled-law claim.')


if __name__ == '__main__':
    with patch.object(urllib.request, 'urlopen', side_effect=AssertionError('CPU tests prohibit HTTP')): main()
