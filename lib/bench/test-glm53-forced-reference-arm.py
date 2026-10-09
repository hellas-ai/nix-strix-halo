#!/usr/bin/env python3
"""CPU-only tests of frozen requests, numeric redaction and restoring ownership."""
from copy import deepcopy
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import urllib.request

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
FROZEN = ROOT.parents[2] / 'fixtures'
if not FROZEN.is_dir(): FROZEN = G / 'codex/forced-decode-reference-v4'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


arm = load(ROOT / 'glm53-forced-reference-arm.py', 'forced_driver_test')
q = load(ROOT / 'glm53-quality-arm.py', 'forced_quality_guards_test')
quality = load(ROOT / 'glm53-generated-prefix-check.py', 'forced_quality_test')


def fails(function):
    try: function()
    except (RuntimeError, AssertionError, subprocess.TimeoutExpired): return
    raise AssertionError('Unsafe or incomplete reference accepted')


def test_flag_source(directory):
    proc = directory / 'proc/123'; proc.mkdir(parents=True)
    (proc / 'stat').write_text('123 (scheduler) ' + ' '.join(['S'] + ['0'] * 18 + ['999'] + ['0'] * 10))
    source_file = directory / 'source'; source_file.write_text('source')
    sources = {'source': {'path': str(source_file), 'sha256': arm.sha(source_file)}}
    for sanitation in (None, '1'):
        env = {'PRIVATE_API_KEY': 'secret-must-not-persist'}
        if sanitation is not None: env['SGLANG_SANITIZE_NAN_LOGITS'] = sanitation
        (proc / 'environ').write_bytes('\0'.join(key + '=' + value for key, value in env.items()).encode())
        code = arm.reference_flag_source(123, 999, sources).replace('/proc/', str(directory / 'proc') + '/')
        output = []
        with patch('builtins.print', side_effect=output.append): exec(code, {})
        assert 'secret-must-not-persist' not in output[0] and 'PRIVATE_API_KEY' not in output[0]
        result = json.loads(output[0])
        for flag in arm.REFERENCE_FLAGS:
            observed = result['flags'][flag]
            assert observed['pinned_default'] is False
            assert observed['effective'] == (flag == 'SGLANG_SANITIZE_NAN_LOGITS' and sanitation == '1')
        assert ('after enabled' in result['raw_scope']) == (sanitation == '1')
    fails(lambda: exec(arm.reference_flag_source(123, 998, sources).replace('/proc/', str(directory / 'proc') + '/'), {}))
    (proc / 'environ').write_bytes(b'SGLANG_RETURN_ORIGINAL_LOGPROB=yes')
    fails(lambda: exec(code, {}))  # legacy parser's true set is narrower than EnvBool
    inventory = arm.reference_sources()
    assert 'srt/utils/async_probe.py' in inventory and len(inventory) == 5


def make_journals():
    initial = {'nodes': {host: {'pid': 100 + rank} for host, rank in q.HOST_RANKS}}
    collected = {}
    for host, rank in q.HOST_RANKS:
        rows = []
        for kind in ('scores', 'full'):
            fixture = json.loads((FROZEN / (kind + '-requests.json')).read_bytes())
            for group in fixture['groups']:
                for slot, case in enumerate(group):
                    for pos, token in enumerate(case['expected_output_ids']):
                        rows.append({'request_sha256': case['expected_request_sha256'], 'position': pos,
                            'row': slot, 'rank': rank, 'pid': 100 + rank, 'token_id': token,
                            'seq_len': len(case['body']['input_ids']) + pos,
                            'forward_mode': 'EXTEND' if pos == 0 else 'DECODE',
                            'raw_batch_size': len(group), 'raw_logprobs_before_forcing': True})
        collected[host] = {'records': rows, 'invalid_hook_sha256': [], 'warning_lines': 0, 'error_lines': 0}
    return initial, collected


def test_journal_and_coverage():
    initial, collected = make_journals()
    record = collected['strix-3']['records'][0]
    raw = {key: record[key] for key in arm.FIELDS}
    raw['secret-new-field'] = 'secret-must-not-persist'
    entry = {'MESSAGE': 'GLM53_FORCED_DECODE ' + json.dumps(raw), '_PID': '100'}
    invalid = {'MESSAGE': 'GLM53_FORCED_DECODE secret-must-not-persist', '_PID': '100'}
    lines = '\n'.join(json.dumps(item) for item in (entry, invalid, {'MESSAGE': 'PRIVATE_KEY=secret-must-not-persist'}))
    output = []
    def journal(command, **kwargs):
        assert command == ['journalctl', '-u', 'glm53-serve', '--no-pager', '-o', 'json', '--since', '@1234']
        return lines
    with patch.object(subprocess, 'check_output', side_effect=journal), patch('builtins.print', side_effect=output.append):
        exec(arm.journal_source(1234), {})
    assert 'secret-must-not-persist' not in output[0] and 'secret-new-field' not in output[0]
    result = json.loads(output[0]); assert len(result['records']) == len(result['invalid_hook_sha256']) == 1
    assert result['records'][0]['unknown_fields_count'] == 1
    with patch.object(arm, 'modules', return_value=(q, None, None, None)):
        # Actual function reads bundle/fixtures. A minimal wrapper uses the real frozen files.
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp); (bundle / 'fixtures').symlink_to(FROZEN)
            report = arm.coverage(bundle, collected, initial)
            assert all(row['forced_positions'] == 344 and row['decode_positions'] == 328 for row in report['per_rank'].values())
            for mutation in ('missing', 'duplicate', 'pid', 'token', 'mode', 'sequence', 'no-c4', 'invalid'):
                wrong = deepcopy(collected); rows = wrong['strix-3']['records']
                if mutation == 'missing': rows.pop()
                elif mutation == 'duplicate': rows.append(deepcopy(rows[0]))
                elif mutation == 'pid': rows[0]['pid'] += 1
                elif mutation == 'token': rows[0]['token_id'] += 1
                elif mutation == 'mode': rows[1]['forward_mode'] = 'EXTEND'
                elif mutation == 'sequence': rows[1]['seq_len'] += 1
                elif mutation == 'no-c4':
                    for row in rows: row['raw_batch_size'] = 1
                else: wrong['strix-3']['invalid_hook_sha256'] = ['0' * 64]
                fails(lambda: arm.coverage(bundle, wrong, initial))


def test_collect(directory):
    bundle = directory / 'collection'; bundle.mkdir(); (bundle / 'fixtures').symlink_to(FROZEN)
    server = {'speculative_algorithm': None}
    bodies = []
    def request(url, body=None, timeout=None):
        assert url in ('http://mock/server_info', 'http://mock/generate')
        if body is None: return server
        bodies.append(deepcopy(body))
        params = body['sampling_params']; forced = params.get('custom_params', {}).get('glm53_forced_decode_ids')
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
        if vocab: row['output_vocab_logprobs'] = 'CPU construction only; real vector alignment tested separately'
        return row
    with patch.object(arm, 'verify', return_value={}), patch.object(arm, 'modules', return_value=(q, None, None, None)), \
         patch.object(q, 'wait_idle') as idle, patch.object(q, 'http_json', side_effect=request), \
         patch.object(q, 'load_module', return_value=quality), patch.object(quality, 'snapshot', return_value=server), \
         patch.object(quality, 'parse_generation', side_effect=parse):
        for kind, count in (('scores', 320), ('full', 24)):
            result = arm.collect(bundle, kind, 'http://mock', 30)
            assert sum(len(row['output_ids']) for row in quality.load_rows(result)) == count
            assert result['sampling_distribution_tested'] is False
    assert idle.call_count == 4
    fixture = json.loads((FROZEN / 'scores-requests.json').read_bytes())
    assert {body['rid'] for body in bodies if body.get('rid') and 'scores' in body['rid']} == {
        case['body']['rid'] for case in quality.load_rows(fixture)}
    fails(lambda: quality.full_vector([[-1., 0], [float('nan'), 1]], 2))
    fails(lambda: quality.full_vector([[-1., 1], [-2., 1]], 2))


def test_assessment(directory):
    bundle, out = directory / 'assessment-bundle', directory / 'assessment-out'
    (bundle / 'baseline').mkdir(parents=True); (out / 'plain').mkdir(parents=True)
    for kind in ('scores', 'full'):
        fixture = json.loads((FROZEN / (kind + '-requests.json')).read_bytes())
        groups = [[{'label': case['label'], 'input_ids': case['body']['input_ids'],
            'output_ids': case['expected_output_ids'], 'output_logprobs': [-1.] * len(case['expected_output_ids']),
            'output_vocab_logprobs': [[-1., -2.]] * len(case['expected_output_ids']) if kind == 'full' else []}
            for case in group] for group in fixture['groups']]
        trace = {'groups': groups}
        path = out / 'plain' / (kind + '.json'); arm.write(path, trace)
        arm.write(bundle / 'baseline' / (kind + '.json'), trace)
        replay = {'trace_sha256': arm.sha(path), 'geometry': 'serial', 'groups': [[{
            'label': row['label'], 'input_logprobs': [-1.01] * len(row['output_ids'])} for row in group] for group in groups],
            'points': [{'label': row['label'], 'position': pos, 'logprobs': [-1., -2.]}
                for row in quality.load_rows(trace) for pos in (1, 3)] if kind == 'full' else []}
        arm.write(out / 'plain' / (kind + '-prefill-replay.json'), replay)
    with patch.object(arm, 'modules', return_value=(q, None, None, None)), patch.object(q, 'load_module', return_value=quality):
        result = arm.assess(bundle, out)
        assert result['original_vs_forced']['scores']['outputs_after_prefill'] == 310
        assert result['forced_vs_prefill']['full']['tokens_after_prefill'] == 18
        assert len(result['forced_vs_prefill']['full']['full_points']) == 12
        assert result['thresholds_widened'] is False and result['original_caps'] == {'max_abs': .02, 'abs_mean_nll': .005}
        assert result['status'] == 'REFERENCE_DIAGNOSTICS_ONLY' and result['sampling_distribution_tested'] is False
        # A visibly large replay error remains diagnostic; no numeric PASS is manufactured.
        assert result['forced_vs_prefill']['scores']['max_abs_delta'] > .009
        path = out / 'plain/full-prefill-replay.json'; replay = json.loads(path.read_bytes())
        replay['points'].pop(); arm.write(path, replay)
        fails(lambda: arm.assess(bundle, out))


def test_owned(directory):
    source = ROOT.parents[2] / 'support'
    if not (source / 'parent-arm.py').is_file(): source = G / 'codex/corrected-cache-frozen-v4/src'
    owned = load(source / 'parent-arm.py', 'forced_actual_owned_test')
    owner = load(source / 'owned-process.py', 'forced_actual_owner_test')
    for label, code, timeout in (
        ('ok', "print('secret-must-not-persist')", 10),
        ('timeout', "import subprocess,sys,time;subprocess.Popen([sys.executable,'-c','import os,time;os.setsid();time.sleep(30)']);time.sleep(30)", 1),
    ):
        log = directory / (label + '.jsonl')
        try: owned.run_owned([sys.executable, '-c', code], log, timeout, owner)
        except subprocess.TimeoutExpired: assert label == 'timeout'
        assert 'secret-must-not-persist' not in log.read_text()
        receipt = json.loads(log.with_suffix(log.suffix + '.cleanup.json').read_bytes())
        assert receipt['status'] == 'PASS' and not receipt['remaining_owned_descendants']


def test_restore(directory, mode):
    bundle = directory / ('bundle-' + mode); bundle.mkdir(); (bundle / 'guards').mkdir()
    arm.write(bundle / 'bundle.json', {})
    arm.write(bundle / 'expected-env.json', {'plain': {'GLM_RUNTIME': arm.RUNTIME}})
    out = directory / ('out-' + mode)
    manifest = {'campaign': str(directory), 'remote_python': '/python', 'startup_seconds': 720,
        'reference_seconds': 1200, 'phase_seconds': 300, 'remove_seconds': 360, 'chat_seconds': 600}
    before = {host: 'same' for host, _ in q.HOST_RANKS}
    after = dict(before, **{'strix-3': 'different'}) if mode == 'boot' else before
    configs = {'nodes': {host: {'pid': rank + 100, 'birth': 999} for host, rank in q.HOST_RANKS}}
    calls = []; configuration_count = 0
    def run(command, log, seconds, owner):
        nonlocal configuration_count
        calls.append(command); log.write_text('{}\n')
        arm.write(log.with_suffix(log.suffix + '.owner.json'), {'owned': True})
        arm.write(log.with_suffix(log.suffix + '.cleanup.json'), {'status': 'PASS', 'remaining_owned_descendants': []})
        if '--remove' in command:
            if mode == 'remove': raise subprocess.CalledProcessError(1, command)
            return
        if len(command) > 2 and command[0] == 'env':
            if mode == 'term': signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            if mode == 'launch': raise subprocess.TimeoutExpired(command, seconds)
        if 'collect' in command and mode == 'phase': raise RuntimeError('Synthetic phase failure')
        if '--out' in command:
            path = Path(command[command.index('--out') + 1])
            if 'configuration' in command:
                configuration_count += 1; value = deepcopy(configs)
                if mode == 'restart' and configuration_count == 2: value['nodes']['strix-3']['pid'] += 1
                arm.write(path, value)
            elif 'journals' in command:
                for host, _ in q.HOST_RANKS: arm.write(path / (host + '-forced-journal.json'), {})
            else: arm.write(path, {})
    with patch.object(arm, 'verify', return_value=manifest), \
         patch.object(arm, 'modules', return_value=(q, None, SimpleNamespace(run_owned=run), None)), \
         patch.object(q, 'require_lease'), patch.object(q, 'wait_idle') as idle, \
         patch.object(q, 'boots', side_effect=[before, after]), patch.object(q, 'chat42') as chat, \
         patch.object(arm, 'coverage', return_value={'status': 'PASS'}), patch.object(arm, 'assess', return_value={'status': 'DIAGNOSTIC'}):
        code = arm.live(SimpleNamespace(bundle=bundle, out=out, lock_fd=9, url='http://strix-3:31041'))
    assert any('--remove' in command for command in calls) and chat.call_count == 1 and idle.call_count >= 2
    receipt = json.loads((out / 'forced-reference-receipt.json').read_bytes())
    if mode in ('remove', 'boot'): assert code == 1 and receipt['status'] == 'FAIL_RESTORATION' and not receipt['restored']
    elif mode != 'success': assert code == 1 and receipt['status'] == 'FAIL_STAGE' and receipt['restored']
    else: assert code == 0 and receipt['status'] == 'PASS_STRUCTURAL_FORCED_REFERENCE' and receipt['restored']


def main():
    arm.fixture_check(FROZEN)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        test_flag_source(directory)
        test_journal_and_coverage()
        test_collect(directory)
        test_assessment(directory)
        test_owned(directory)
        for mode in ('success', 'launch', 'term', 'phase', 'restart', 'remove', 'boot'): test_restore(directory, mode)
    print('PASS: exact320/24 IDs and request construction; all-rank344-position/C4 fail-closed coverage; source-pinned sanitation/original-logprob/WAR readback; remote numeric redaction; real leased-child timeout/escaped-descendant cleanup; partial launch/TERM/restart failures restore42/strict idle/same boots. No HTTP/GPU/SSH/services.')


if __name__ == '__main__':
    with patch.object(urllib.request, 'urlopen', side_effect=AssertionError('CPU tests prohibit HTTP')): main()
