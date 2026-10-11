#!/usr/bin/env python3
"""Local CPU tests of duplicate-DECODE construction, coverage and restoration."""
from copy import deepcopy
import ast
import fcntl
import hashlib
import importlib.util
import io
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
import urllib.error

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
FIXTURE = ROOT.parents[2] / 'fixtures'
if not FIXTURE.is_dir(): FIXTURE = G / 'codex/forced-decode-reference-v4'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


arm = load(ROOT / 'glm53-forced-reference-arm-v2.py', 'duplicate_control_test')
q = load(ROOT / 'glm53-quality-arm.py', 'duplicate_control_actual_lease')
quality = load(ROOT / 'glm53-generated-prefix-check.py', 'duplicate_control_quality')
prior_test = load(ROOT / 'test-glm53-forced-reference-arm.py', 'immutable_v1_test_helpers')


def fails(function, exception=(RuntimeError, AssertionError, subprocess.TimeoutExpired)):
    try: function()
    except exception: return
    raise AssertionError('Invalid control accepted')


def fixtures(bundle, synthetic=False):
    (bundle / 'fixtures').mkdir(parents=True)
    for kind in arm.KINDS:
        original = json.loads((FIXTURE / (kind + '-requests.json')).read_bytes())
        if synthetic:
            for group in original['groups']:
                for case in group:
                    case['body']['input_ids'] = [token % 8 for token in case['body']['input_ids']]
                    case['input_ids_sha256'] = hashlib.sha256(json.dumps(case['body']['input_ids'], separators=(',', ':')).encode()).hexdigest()
                    case['expected_output_ids'] = [token % 8 for token in case['expected_output_ids']]
                    case['body']['sampling_params']['custom_params']['glm53_forced_decode_ids'] = case['expected_output_ids']
        arm.write(bundle / 'fixtures' / (kind + '-requests.json'), original)
        for pass_name in arm.PASSES:
            directory = bundle / 'passes' / pass_name; directory.mkdir(parents=True, exist_ok=True)
            arm.write(directory / (kind + '-requests.json'), arm.make_pass_fixture(original, pass_name, kind))


def test_fixture_identity(bundle):
    hashes = set()
    for pass_name in arm.PASSES:
        for kind in arm.KINDS:
            value = arm.pass_fixture(bundle, pass_name, kind)
            original = json.loads((FIXTURE / (kind + '-requests.json')).read_bytes())
            assert [len(g) for g in value['groups']] == [len(g) for g in original['groups']]
            for row, before in zip(quality.load_rows(value), quality.load_rows(original), strict=True):
                assert row['expected_output_ids'] == before['expected_output_ids']
                assert row['body']['input_ids'] == before['body']['input_ids']
                assert row['unscored_ordinary_warm_body'] == before['unscored_ordinary_warm_body']
                assert row['body']['sampling_params'] == before['body']['sampling_params']
                assert row['body']['rid'] != before['body']['rid']
                assert row['expected_request_sha256'] not in hashes
                hashes.add(row['expected_request_sha256'])
    assert len(hashes) == 32
    path = bundle / 'passes/B/scores-requests.json'; saved = path.read_bytes()
    bad = json.loads(saved); bad['groups'][0][0]['body']['rid'] = 'glm53-duplicate-decode-v2-A-scores-collision'
    arm.write(path, bad); fails(lambda: arm.pass_fixture(bundle, 'B', 'scores')); path.write_bytes(saved)


def test_preserved_guards():
    old = ast.parse((ROOT / 'glm53-forced-reference-arm.py').read_text())
    new = ast.parse((ROOT / 'glm53-forced-reference-arm-v2.py').read_text())
    function = lambda tree, name: next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    for name in ('write', 'reference_flag_source', 'journal_source', 'journals'):
        assert ast.dump(function(old, name)) == ast.dump(function(new, name)), name
    restoration = lambda tree: next(node for node in function(tree, 'live').body if isinstance(node, ast.Try)).finalbody
    assert [ast.dump(node) for node in restoration(old)] == [ast.dump(node) for node in restoration(new)]


def test_lease(directory):
    lock, wrong = directory / 'lease.lock', directory / 'wrong.lock'
    lock.touch(); wrong.touch()
    with lock.open('a') as lease, wrong.open('a') as other:
        fails(lambda: arm.require_exclusive_lease(q, lease.fileno(), lock))
        fcntl.flock(lease, fcntl.LOCK_SH)
        fails(lambda: arm.require_exclusive_lease(q, lease.fileno(), lock))
        # Failed SH attestation does not upgrade or release the caller's lock.
        with lock.open('a') as probe:
            fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
        fcntl.flock(lease, fcntl.LOCK_EX)
        arm.require_exclusive_lease(q, lease.fileno(), lock)
        fails(lambda: arm.require_exclusive_lease(q, other.fileno(), lock))


def make_journals(bundle):
    initial = {'nodes': {host: {'pid': 100 + rank, 'birth': 999} for host, rank in q.HOST_RANKS}}
    collected = {}
    for host, rank in q.HOST_RANKS:
        rows = []
        for pass_name in arm.PASSES:
            for kind in arm.KINDS:
                for group in arm.pass_fixture(bundle, pass_name, kind)['groups']:
                    for slot, case in enumerate(group):
                        for pos, token in enumerate(case['expected_output_ids']):
                            rows.append({'request_sha256': case['expected_request_sha256'], 'position': pos,
                                'row': slot, 'rank': rank, 'pid': 100 + rank, 'token_id': token,
                                'seq_len': len(case['body']['input_ids']) + pos,
                                'forward_mode': 'EXTEND' if pos == 0 else 'DECODE',
                                'raw_batch_size': len(group), 'raw_logprobs_before_forcing': True})
        collected[host] = {'records': rows, 'invalid_hook_sha256': [], 'warning_lines': 0, 'error_lines': 0}
    return initial, collected


def test_coverage(bundle):
    initial, collected = make_journals(bundle)
    with patch.object(arm, 'modules', return_value=(q, None, None, None)):
        result = arm.coverage(bundle, collected, initial)
        for row in result['per_rank'].values():
            assert row['forced_positions'] == 688 and row['decode_positions'] == 656
            assert all(p['forced_positions'] == 344 and p['decode_positions'] == 328 for p in row['passes'].values())
        for mutation in ('missing', 'duplicate', 'pid', 'rank', 'token', 'mode', 'seq', 'invalid', 'no-B-c4', 'bool', 'row', 'swap-pass'):
            bad = deepcopy(collected); rows = bad['strix-3']['records']
            if mutation == 'missing': rows.pop()
            elif mutation == 'duplicate': rows.append(deepcopy(rows[0]))
            elif mutation == 'pid': rows[0]['pid'] += 1
            elif mutation == 'rank': rows[0]['rank'] = 1
            elif mutation == 'token': rows[0]['token_id'] += 1
            elif mutation == 'mode': rows[1]['forward_mode'] = 'EXTEND'
            elif mutation == 'seq': rows[1]['seq_len'] += 1
            elif mutation == 'invalid': bad['strix-3']['invalid_hook_sha256'] = ['0' * 64]
            elif mutation == 'no-B-c4':
                for row in rows[344:]: row['raw_batch_size'] = 1; row['row'] = 0
            elif mutation == 'bool': rows[0]['seq_len'] = True
            elif mutation == 'row': rows[0]['row'] = rows[0]['raw_batch_size']
            else: rows[344]['request_sha256'] = rows[0]['request_sha256']
            fails(lambda: arm.coverage(bundle, bad, initial))


def test_collect(bundle):
    bodies = []
    def request(url, body=None, timeout=None):
        assert url in ('http://mock/server_info', 'http://mock/generate')
        if body is None: return {'speculative_algorithm': None}
        bodies.append(deepcopy(body)); params = body['sampling_params']
        forced = params.get('custom_params', {}).get('glm53_forced_decode_ids')
        if forced is None:
            assert params['temperature'] == 1 and params['max_new_tokens'] == 1
            assert 'token_ids_logprob' not in body and 'rid' not in body
            return {'meta_info': {'completion_tokens': 1}}
        if 'token_ids_logprob' in body: assert body['token_ids_logprob'] == list(range(154880))
        return {'output_ids': forced, 'meta_info': {'prompt_tokens': len(body['input_ids']), 'completion_tokens': len(forced),
            'output_token_logprobs': [[-1., token] for token in forced],
            'output_top_logprobs': [[[-.1, 0], [-.2, 1], [-.3, 2]] for _ in forced]}}
    real_parse = quality.parse_generation
    def parse(response, case, vocab, expect_spec):
        row = real_parse(response, case, 0, expect_spec)
        if vocab: row['output_vocab_logprobs'] = 'Construction-only; actual full-vector validation tested independently'
        return row
    with patch.object(arm, 'verify', return_value={}), patch.object(arm, 'modules', return_value=(q, None, None, None)), \
         patch.object(q, 'wait_idle') as idle, patch.object(q, 'http_json', side_effect=request), \
         patch.object(q, 'load_module', return_value=quality), patch.object(quality, 'snapshot', return_value={'speculative_algorithm': None}), \
         patch.object(quality, 'parse_generation', side_effect=parse):
        for pass_name in arm.PASSES:
            for kind, count in (('scores', 320), ('full', 24)):
                result = arm.collect(bundle, kind, pass_name, 'http://mock', 30)
                assert result['prospective_pass'] == pass_name
                assert sum(len(row['output_ids']) for row in quality.load_rows(result)) == count
                assert result['sampling_distribution_tested'] is False
        assert idle.call_count == 8
    assert len({body['rid'] for body in bodies if 'rid' in body}) == 32


def test_reset(bundle):
    calls = []
    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return b'Cache flushed.\nNo raw data needed.\n'
    def request(req, timeout):
        calls.append((req.full_url, req.get_method(), timeout)); return Response()
    with patch.object(arm, 'verify', return_value={}), patch.object(arm, 'modules', return_value=(q, None, None, None)), \
         patch.object(q, 'wait_idle') as idle, patch.object(urllib.request, 'urlopen', side_effect=request):
        result = arm.reset_cache(bundle, 'http://strix-3:31041', 15)
        assert result['status'] == 'PASS_IDLE_CACHE_RESET' and idle.call_count == 2
        assert calls == [('http://strix-3:31041/flush_cache?timeout=10.0', 'POST', 15)]
        fails(lambda: arm.reset_cache(bundle, 'http://other', 15))
        before = (len(calls), idle.call_count)
        for timeout in (10, 14.99, float('nan'), float('inf'), True):
            fails(lambda: arm.reset_cache(bundle, 'http://strix-3:31041', timeout))
        assert (len(calls), idle.call_count) == before
        Response.status = 400; fails(lambda: arm.reset_cache(bundle, 'http://strix-3:31041', 15))
        Response.status = 200
        with patch.object(Response, 'read', return_value=b'Flush cache failed.\n'):
            fails(lambda: arm.reset_cache(bundle, 'http://strix-3:31041', 15))

    class ErrorBody(io.BytesIO):
        def __init__(self, body, unreadable=False):
            super().__init__(body); self.read_sizes = []; self.unreadable = unreadable
        def read(self, size=-1):
            self.read_sizes.append(size)
            if self.unreadable: raise OSError('Private response read diagnostic')
            return super().read(size)

    for body, expected in ((b'Another flush_cache is already in progress.', 'ALREADY_PENDING'),
                           (b'Timed out waiting for idle state.', 'IDLE_WAIT_TIMEOUT'),
                           (b'Flush cache failed.\n', 'FLUSH_REJECTED'),
                           (b'Private response content', 'UNCLASSIFIED_RESPONSE'),
                           (b'Private response content' * 100, 'RESPONSE_TOO_LARGE'),
                           (None, 'RESPONSE_READ_FAILED')):
        fp = ErrorBody(body or b'', unreadable=body is None)
        error = urllib.error.HTTPError('http://private.invalid/?credential=secret', 400,
                                       'Private response header', {}, fp)
        with patch.object(arm, 'verify', return_value={}), patch.object(arm, 'modules', return_value=(q, None, None, None)), \
             patch.object(q, 'wait_idle') as idle, patch.object(urllib.request, 'urlopen', side_effect=error) as post:
            try: arm.reset_cache(bundle, 'http://strix-3:31041', 15)
            except RuntimeError as exc:
                assert str(exc) == f'Cache reset rejected: HTTP 400; reason={expected}'
                assert exc.__suppress_context__ is True
            else: raise AssertionError('Rejected flush accepted')
            assert post.call_count == 1 and idle.call_count == 1
            assert post.call_args.args[0].full_url == 'http://strix-3:31041/flush_cache?timeout=10.0'
            assert post.call_args.kwargs == {'timeout': 15}
        assert fp.read_sizes == [257] and fp.closed


def synthetic_trace(bundle, kind, pass_name):
    fixture = arm.pass_fixture(bundle, pass_name, kind)
    groups = []
    for group in fixture['groups']:
        rows = []
        for case in group:
            vectors = []
            for pos in range(len(case['expected_output_ids'])):
                logits = [(pos + 1) * (v + 2) % 5 / 7 for v in range(8)]
                z = math.log(math.fsum(math.exp(v) for v in logits)); vectors.append([v - z for v in logits])
            full = kind == 'full'
            logs = [vector[token] if full else -2. for token, vector in zip(case['expected_output_ids'], vectors)]
            top = [[(vector[v], v) for v in sorted(range(8), key=lambda v: (-vector[v], v))[:3]] for vector in vectors]
            rows.append({'label': case['label'], 'input_ids': case['body']['input_ids'], 'output_ids': case['expected_output_ids'],
                'sampling_params': quality.sampling(case['body']['sampling_params']), 'output_logprobs': logs,
                'output_top_logprobs': top, 'output_vocab_logprobs': vectors if full else [],
                'request_sha256': case['expected_request_sha256'], 'input_ids_sha256': case['input_ids_sha256'], 'forced_reference': True})
        groups.append(rows)
    return {'status': 'CAPTURED_FORCED_REFERENCE', 'groups': groups, 'prospective_pass': pass_name,
        'server': {'speculative_algorithm': None}, 'sampling_distribution_tested': False, 'vocab_size': 8 if kind == 'full' else 0,
        'source_trace_sha256': fixture['source_trace_sha256'],
        'warmups': [{'input_ids_sha256': value, 'qualification': False, 'tokens': 1}
            for value in sorted({case['input_ids_sha256'] for group in fixture['groups'] for case in group})],
        'request_fixture_sha256': arm.sha(bundle / 'passes' / pass_name / (kind + '-requests.json'))}


def test_assessment(directory):
    bundle, out = directory / 'assessment-bundle', directory / 'assessment-out'
    fixtures(bundle, synthetic=True); (bundle / 'baseline').mkdir()
    for pass_name in arm.PASSES:
        (out / 'plain' / pass_name).mkdir(parents=True)
        for kind in arm.KINDS:
            data = synthetic_trace(bundle, kind, pass_name)
            arm.write(out / 'plain' / pass_name / (kind + '.json'), data)
            if pass_name == 'A': arm.write(bundle / 'baseline' / (kind + '.json'), data)
    with patch.object(arm, 'VOCAB_SIZE', 8), patch.object(arm, 'verify', return_value={}), \
         patch.object(arm, 'modules', return_value=(q, None, None, None)), patch.object(q, 'load_module', return_value=quality):
        result = arm.assess(bundle, out)
        assert result['status'] == 'PASS_DECODE_SELF_CONTROL' and result['sampling_distribution_tested'] is False
        assert result['normal_unforced_hook_preservation_assessed'] is False
        assert result['duplicate_decode_control']['scores']['A_minus_B']['outputs_after_prefill'] == 310
        assert result['duplicate_decode_control']['full']['A_minus_B']['outputs_after_prefill'] == 18
        assert len(result['duplicate_decode_control']['full']['A_minus_B']['full_points']) == 12
        path = out / 'plain/B/scores.json'; saved = path.read_bytes()
        for error, expected in ((.010, 'INCONCLUSIVE_CONTROL'), (0, 'PASS_DECODE_SELF_CONTROL')):
            data = json.loads(saved); data['groups'][0][0]['output_logprobs'][1] -= error
            data['groups'][0][0]['output_logprobs'][0] -= 10  # EXTEND0 never calibrates DECODE.
            arm.write(path, data); assert arm.assess(bundle, out)['status'] == expected
        data = json.loads(saved)
        for row in quality.load_rows(data): row['output_logprobs'] = [row['output_logprobs'][0]] + [v - .0025 for v in row['output_logprobs'][1:]]
        arm.write(path, data); result = arm.assess(bundle, out)
        assert result['status'] == 'INCONCLUSIVE_CONTROL'
        assert result['duplicate_decode_control']['scores']['calibrated_limits']['max_abs_logprob'] < .02
        path.write_bytes(saved)
        for mutation in ('prefix', 'output', 'params', 'label', 'missing', 'nonfinite', 'request'):
            data = json.loads(saved); row = data['groups'][0][0]
            if mutation == 'prefix': row['input_ids'][0] = (row['input_ids'][0] + 1) % 8
            elif mutation == 'output': row['output_ids'][1] = (row['output_ids'][1] + 1) % 8
            elif mutation == 'params': row['sampling_params']['temperature'] = 0 if row['sampling_params']['temperature'] else 1
            elif mutation == 'label': data['groups'][1][0]['label'] = row['label']
            elif mutation == 'missing': row['output_logprobs'].pop()
            elif mutation == 'nonfinite': row['output_logprobs'][1] = float('nan')
            else: row['request_sha256'] = '0' * 64
            path.write_text(json.dumps(data)); fails(lambda: arm.assess(bundle, out)); path.write_bytes(saved)
        path = out / 'plain/B/full.json'; saved = path.read_bytes()
        for mutation in ('nonfinite', 'width', 'normalization', 'position', 'chosen'):
            data = json.loads(saved); row = data['groups'][0][0]
            if mutation == 'nonfinite': row['output_vocab_logprobs'][1][0] = float('inf')
            elif mutation == 'width': row['output_vocab_logprobs'][1].pop()
            elif mutation == 'normalization': row['output_vocab_logprobs'][1] = [v - 1 for v in row['output_vocab_logprobs'][1]]
            elif mutation == 'position': row['output_vocab_logprobs'][1] = deepcopy(row['output_vocab_logprobs'][3])
            else: row['output_logprobs'][1] -= .1
            path.write_text(json.dumps(data)); fails(lambda: arm.assess(bundle, out)); path.write_bytes(saved)


def test_restore(directory, mode):
    bundle = directory / ('bundle-' + mode); bundle.mkdir(); (bundle / 'guards').mkdir()
    arm.write(bundle / 'bundle.json', {}); arm.write(bundle / 'expected-env.json', {'plain': {'GLM_RUNTIME': arm.RUNTIME}})
    out = directory / ('out-' + mode); lock = directory / 'cluster.lock'; lock.touch(exist_ok=True)
    manifest = {'campaign': str(directory), 'remote_python': '/python', 'startup_seconds': 720,
        'reference_seconds': 1260, 'phase_seconds': 300, 'cache_reset_seconds': 30, 'assessment_seconds': 300,
        'remove_seconds': 360, 'chat_seconds': 600}
    before = {host: 'same' for host, _ in q.HOST_RANKS}; after = dict(before, **{'strix-3': 'changed'}) if mode == 'boot' else before
    configs = {'nodes': {host: {'pid': rank + 100, 'birth': 999} for host, rank in q.HOST_RANKS}}
    calls = []; count = 0
    def run(command, log, seconds, owner):
        nonlocal count
        calls.append(command); log.write_text('{}\n')
        arm.write(log.with_suffix(log.suffix + '.owner.json'), {'owned': True})
        arm.write(log.with_suffix(log.suffix + '.cleanup.json'), {'status': 'PASS', 'remaining_owned_descendants': []})
        if '--remove' in command:
            if mode == 'remove': raise subprocess.CalledProcessError(1, command)
            return
        if command[0] == 'env':
            if mode == 'term': signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            if mode == 'launch': raise subprocess.TimeoutExpired(command, seconds)
        if 'collect' in command and mode == 'phase': raise RuntimeError('Synthetic phase failure')
        if 'reset-cache' in command and mode == 'reset': raise RuntimeError('Synthetic reset failure')
        if '--out' in command:
            path = Path(command[command.index('--out') + 1])
            if 'configuration' in command:
                count += 1; value = deepcopy(configs)
                if mode == 'restart' and count == 2: value['nodes']['strix-3']['birth'] += 1
                arm.write(path, value)
            elif 'journals' in command:
                for host, _ in q.HOST_RANKS: arm.write(path / (host + '-forced-journal.json'), {})
            elif 'assess' in command: arm.write(path, {'status': 'INCONCLUSIVE_CONTROL' if mode == 'inconclusive' else 'PASS_DECODE_SELF_CONTROL'})
            else: arm.write(path, {})
    with lock.open('a') as lease:
        if mode != 'unleased': fcntl.flock(lease, fcntl.LOCK_EX)
        with patch.object(arm, 'verify', return_value=manifest), \
             patch.object(arm, 'modules', return_value=(q, None, NS(run_owned=run), None)), \
             patch.object(q, 'wait_idle') as idle, patch.object(q, 'boots', side_effect=[before, after]), patch.object(q, 'chat42') as chat, \
             patch.object(arm, 'coverage', return_value={'status': 'PASS'}):
            args = NS(bundle=bundle, out=out, lock_fd=lease.fileno(), url='http://strix-3:31041')
            if mode == 'unleased':
                fails(lambda: arm.live(args)); assert not calls and not out.exists(); return
            result = arm.live(args)
    assert any('--remove' in command for command in calls) and chat.call_count == 1 and idle.call_count >= 2
    receipt = json.loads((out / 'duplicate-decode-receipt.json').read_bytes())
    assert receipt['sampling_distribution_tested'] is False and receipt['normal_unforced_hook_preservation_assessed'] is False
    if mode in ('remove', 'boot'): assert result == 1 and receipt['status'] == 'FAIL_RESTORATION' and not receipt['restored']
    elif mode == 'inconclusive': assert result == 1 and receipt['status'] == 'INCONCLUSIVE_CONTROL' and receipt['restored']
    elif mode == 'success':
        assert result == 0 and receipt['status'] == 'PASS_DECODE_SELF_CONTROL' and receipt['restored']
        stages = [command for command in calls if 'collect' in command]
        assert [(command[command.index('--pass-name') + 1], command[command.index('--kind') + 1]) for command in stages] == [('A','scores'),('A','full'),('B','scores'),('B','full')]
        assert sum('reset-cache' in command for command in calls) == 2 and not any('replay' in command for command in calls)
    else: assert result == 1 and receipt['status'] == 'FAIL_STAGE' and receipt['restored']


def main():
    arm.fixture_check(FIXTURE)
    test_preserved_guards()
    with tempfile.TemporaryDirectory() as tmp, patch('builtins.print'):
        directory = Path(tmp); bundle = directory / 'construction'; fixtures(bundle)
        test_fixture_identity(bundle); test_coverage(bundle); test_collect(bundle); test_reset(bundle)
        test_assessment(directory); test_lease(directory); prior_test.test_flag_source(directory); prior_test.test_owned(directory)
        for mode in ('unleased', 'success', 'inconclusive', 'launch', 'term', 'phase', 'reset', 'restart', 'remove', 'boot'):
            test_restore(directory, mode)
    print('PASS CPU: exact original320/24 IDs twice; distinct deterministic RIDs; all-rank688-position/656-DECODE/C4 each pass; aligned finite normalized full vectors; unchanged .02/.005 calibration with INCONCLUSIVE failures; source-pinned flags/redaction; actual EX lease and leased-child cleanup; launch/TERM/restart/phase/reset failures restore42/idle/same boots. Normal unforced preservation and sampled law remain unassessed. No live calls.')


if __name__ == '__main__':
    with patch.object(urllib.request, 'urlopen', side_effect=AssertionError('CPU tests prohibit HTTP')): main()
