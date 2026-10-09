#!/usr/bin/env python3
"""CPU-only real flock/process-tree checks and mocked restoration/HTTP guards."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import urllib.request

path = Path(__file__).with_name('glm53-quality-arm.py')
spec = importlib.util.spec_from_file_location('arm', path)
arm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arm)


def fails(function):
    try:
        function()
    except (RuntimeError, subprocess.TimeoutExpired):
        return
    raise AssertionError('Invalid arm guard accepted')


def test_lease(directory):
    lock = directory / 'test.lock'
    lock.touch()
    with lock.open('rb') as caller, lock.open('rb') as wrong:
        fails(lambda: arm.require_lease(caller.fileno(), lock))
        fcntl.flock(caller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        arm.require_lease(caller.fileno(), lock)
        fails(lambda: arm.require_lease(wrong.fileno(), lock))
        # Proof did not release the real caller lock.
        try:
            fcntl.flock(wrong, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise AssertionError('Guard released caller lease')


def test_owned(directory):
    pid_file = directory / 'group.pid'
    code = "import os,subprocess; from pathlib import Path; Path(os.environ['QA_PID']).write_text(str(os.getpid())); subprocess.Popen(['sleep','60'])"
    env = dict(os.environ, QA_PID=str(pid_file))
    arm.run_owned([sys.executable, '-c', code], directory / 'success.log', 5, env=env)
    assert not arm.proc_group_members(int(pid_file.read_text())), 'Success left descendant alive'
    fails(lambda: arm.run_owned([sys.executable, '-c', code + '; import time; time.sleep(60)'],
        directory / 'timeout.log', .2, env=env))
    assert not arm.proc_group_members(int(pid_file.read_text())), 'Timeout left descendant alive'


def test_journal(directory):
    source = arm.journal_source(123)
    row = {'raw_batch_size': 4, 'rank': 0, 'worker': 'target', 'raw_num_tokens': 8,
        'forward_mode': 'TARGET_VERIFY', 'graph_gpu_elapsed_ms': 42.0,
        'api_key': 'secret', 'environment': {'TOKEN': 'secret'}}
    text = 'launch command --api-key secret\nERROR hidden credential\nGLM53_GRAPH_TIMING ' + json.dumps(row)
    output = []
    with patch.object(subprocess, 'check_output', return_value=text), patch('builtins.print', side_effect=output.append):
        exec(source, {})
    filtered = json.loads(output[0])
    assert 'secret' not in output[0] and 'api_key' not in output[0]
    assert filtered['lines_seen'] == 3 and filtered['error_lines'] == 1
    window = {'before': {host: 100 for host, _ in arm.HOST_RANKS},
        'after': {host: 300 for host, _ in arm.HOST_RANKS}}
    row = filtered['timings'][0]
    row['host_submit_end_monotonic_ns'] = 200
    journals = {host: {'timings': [dict(row, rank=rank)]} for host, rank in arm.HOST_RANKS}
    coverage = arm.timing_coverage(journals, 'nextn', window)
    assert coverage['per_rank']['strix-3']['samples'] == 1
    fails(lambda: arm.timing_coverage(journals, 'nextn', None))
    journals['strix-1']['timings'][0]['host_submit_end_monotonic_ns'] = 50
    fails(lambda: arm.timing_coverage(journals, 'nextn', window))
    journals['strix-1']['timings'][0]['host_submit_end_monotonic_ns'] = 200
    journals['strix-3']['timings'][0]['raw_batch_size'] = 3
    fails(lambda: arm.timing_coverage(journals, 'nextn', window))
    journals['strix-3']['timings'][0]['raw_batch_size'] = 4
    journals['strix-3']['timings'][0]['raw_num_tokens'] = 4
    fails(lambda: arm.timing_coverage(journals, 'nextn', window))


def test_idle():
    zero = {key: 0 for key in ('num_running_reqs', 'num_waiting_reqs',
        'num_waiting_uncached_tokens', 'num_active_tokens')}
    with patch.object(arm, 'http_json', return_value={'loads': [zero]}):
        arm.wait_idle('http://mock', seconds=0)
    for key in zero:
        for value in (1, -1, None, False, '0'):
            with patch.object(arm, 'http_json', return_value={'loads': [dict(zero, **{key: value})]}):
                fails(lambda: arm.wait_idle('http://mock', seconds=0))
    with patch.object(arm, 'http_json', return_value={'loads': []}):
        fails(lambda: arm.wait_idle('http://mock', seconds=0))


def test_steps(directory):
    protocol = path.parents[2] / 'lib/bench/results/glm53-quality-protocol-2026-10-09.json'
    shutil.copyfile(protocol, directory / 'protocol.json')
    stages = {stage: arm.command_steps(directory, directory / 'results', 'http://strix-3:31041', stage)
        for stage in ('plain', 'nextn', 'replay')}
    assert [s['index'] for s in stages['plain']] == list(range(1, 11))
    assert [s['index'] for s in stages['nextn']] == list(range(11, 18))
    assert [s['index'] for s in stages['replay']] == list(range(18, 22))
    for stage, steps in stages.items():
        for step in steps:
            assert '<' not in str(step['argv'])
            if 'collect' in step['argv'] and stage == 'nextn':
                assert '--expect-spec' in step['argv']
    assert sum(s['timeout'] for s in stages['nextn'] if 'draws' in s['argv']) == 490
    envs = arm.environments(Path('/runtime'), Path('/serve'))
    keys = [key for key in envs['plain'] if envs['plain'][key] != envs['nextn'][key]]
    assert keys == ['GLM_EXTRA_ARGS']
    for env in envs.values():
        assert env['GLM_PM4'] == '1' and env['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'] == '0'
        assert env['SGLANG_GLM53_ADAPTIVE_PREFILL'] == env['SGLANG_GLM53_INDEXER_16K_GRAPH'] == '0'


def test_restore(directory, which):
    root = directory / which
    root.mkdir()
    bundle, out, campaign = root / 'bundle', root / 'out', root / 'campaign'
    bundle.mkdir(); (bundle / 'guards').mkdir(); campaign.mkdir(); (campaign / 'runs').mkdir()
    for name in ('glm_arm.sh', 'glm_rank.sh'):
        (bundle / 'guards' / name).write_text(name)
        (campaign / name).write_text(name)
    arm.write(bundle / 'bundle.json', {})
    envs = arm.environments(Path('/runtime'), Path('/serve'))
    arm.write(bundle / 'expected-env.json', envs)
    manifest = {'campaign': str(campaign), 'remote_python': '/python', 'serve': '/serve', 'runtime': '/runtime',
        'startup_seconds': 720, 'stage_quality_seconds': {'plain': 1200}, 'restore_remove_seconds': 360}
    argv = SimpleNamespace(bundle=bundle, out=out, lock_fd=9, url='http://strix-3:31041', stage='plain')
    calls = []
    def runner(command, log, timeout, env=None):
        calls.append(command)
        if '--remove' in command and which == 'remove-failure':
            raise subprocess.CalledProcessError(1, command)
        if '--remove' not in command and which in ('partial-launch', 'term-launch'):
            if which == 'term-launch':
                handler = __import__('signal').getsignal(__import__('signal').SIGTERM)
                handler(__import__('signal').SIGTERM, None)
            raise subprocess.TimeoutExpired(command, timeout)
    def actual_steps(*args):
        raise RuntimeError('Synthetic quality failure after real launch/config guards')
    before = {'strix-3': 'same-boot'}
    after = before if which != 'changed-boot' else {'strix-3': 'other-boot'}
    with patch.object(arm, 'verify_bundle', return_value=manifest), patch.object(arm, 'require_lease'), \
        patch.object(arm, 'wait_idle'), patch.object(arm, 'boots', side_effect=[before, after]), \
        patch.object(arm, 'configuration', return_value={'status': 'PASS'}), \
        patch.object(arm, 'collect_journals', return_value={}), \
        patch.object(arm, 'run_owned', side_effect=runner), patch.object(arm, 'chat42') as chat, \
        patch.object(arm, 'command_steps', side_effect=actual_steps):
        result = arm.live(argv)
    assert result == 1 and any('--remove' in command for command in calls)
    chat.assert_called_once()
    receipt = json.loads((out / 'plain-receipt.json').read_bytes())
    assert receipt['restored'] == (which not in ('changed-boot', 'remove-failure'))
    assert receipt['status'] == ('FAIL_RESTORATION' if which in ('changed-boot', 'remove-failure') else 'FAIL_STAGE')
    fails(lambda: arm.prior_receipt(out, 'plain', arm.digest(bundle / 'bundle.json')))


def test_success_receipt(directory):
    root = directory / 'success-receipt'
    root.mkdir()
    bundle, out, campaign = root / 'bundle', root / 'out', root / 'campaign'
    bundle.mkdir(); (bundle / 'guards').mkdir(); campaign.mkdir(); (campaign / 'runs').mkdir()
    for name in ('glm_arm.sh', 'glm_rank.sh'):
        (bundle / 'guards' / name).write_text(name)
        (campaign / name).write_text(name)
    arm.write(bundle / 'bundle.json', {})
    arm.write(bundle / 'expected-env.json', arm.environments(Path('/runtime'), Path('/serve')))
    manifest = {'campaign': str(campaign), 'remote_python': '/python', 'serve': '/serve', 'runtime': '/runtime',
        'startup_seconds': 720, 'stage_quality_seconds': {'plain': 1200}, 'restore_remove_seconds': 360}
    args = SimpleNamespace(bundle=bundle, out=out, lock_fd=9, url='http://strix-3:31041', stage='plain')
    def runner(command, log, timeout, env=None):
        if '--out' in command:
            arm.write(out / 'plain/scores.json', {'status': 'CAPTURED'})
            arm.write(out / 'selection/selection.json', {'status': 'FROZEN_BEFORE_CANDIDATE'})
            arm.write(out / 'selection/confirm-ids.json', {'ids': [1, 2]})
            arm.write(out / 'plain-laws/law-manifest.json', {'status': 'FROZEN_REFERENCE_LAWS'})
    steps = [{'index': 1, 'argv': ['python', 'fixture', '--out', str(out / 'plain/scores.json')],
        'purpose': 'Synthetic success receipt fixture', 'timeout': 5}]
    journals = {'strix-3': {'timings': [{'rank': 0, 'worker': 'target', 'forward_mode': 'DECODE',
        'raw_batch_size': 4, 'raw_num_tokens': 4, 'graph_gpu_elapsed_ms': 40}]}}
    with patch.object(arm, 'verify_bundle', return_value=manifest), patch.object(arm, 'require_lease'), \
        patch.object(arm, 'wait_idle'), patch.object(arm, 'boots', return_value={'strix-3': 'same-boot'}), \
        patch.object(arm, 'configuration', return_value={'status': 'PASS'}), \
        patch.object(arm, 'run_owned', side_effect=runner), patch.object(arm, 'chat42'), \
        patch.object(arm, 'command_steps', return_value=steps), patch.object(arm, 'collect_journals', return_value=journals), \
        patch.object(arm, 'timing_coverage', return_value={'status': 'OBSERVED_C4_DRAW_TARGET_GRAPH'}):
        assert arm.live(args) == 0
    receipt = arm.prior_receipt(out, 'plain', arm.digest(bundle / 'bundle.json'))
    assert set(receipt['quality_files']) == {'plain/scores.json', 'anchor-freeze.json',
        'selection/selection.json', 'selection/confirm-ids.json', 'plain-laws/law-manifest.json'}
    assert receipt['restored'] is True
    (out / 'selection/confirm-ids.json').write_text('Changed anchor IDs')
    fails(lambda: arm.prior_receipt(out, 'plain', arm.digest(bundle / 'bundle.json')))


def run():
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        test_lease(directory)
        test_owned(directory)
        test_journal(directory)
        test_idle()
        test_steps(directory)
        for which in ('partial-launch', 'term-launch', 'phase-failure', 'changed-boot', 'remove-failure'):
            test_restore(directory, which)
        test_success_receipt(directory)
    print('PASS: real held-FD lease proof; success/timeout descendant cleanup; source journal redaction; exact protocol staging; matched settings; partial launch/TERM/phase failure restoration; changed boots and failed prior receipts rejected. No HTTP/GPU/SSH/service operations.')


if __name__ == '__main__':
    with patch.object(urllib.request, 'urlopen', side_effect=AssertionError('CPU tests must not use HTTP')):
        run()
