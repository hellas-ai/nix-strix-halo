#!/usr/bin/env python3
"""CPU checks of actual numeric driver selection, source guards and restoration."""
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


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


root = Path(__file__).parent
arm = load(root / 'glm53-numeric-control-arm.py', 'numeric_arm_test')
q = load(root / 'glm53-quality-arm.py', 'numeric_guard_test')


def fails(function):
    try:
        function()
    except (RuntimeError, AssertionError, subprocess.TimeoutExpired):
        return
    raise AssertionError('Invalid numeric control accepted')


def test_variants():
    base = q.environments(Path('/runtime'), Path('/serve'))['plain']
    for variant, (key, value) in arm.VARIANTS.items():
        expected, diff = arm.expected_variant(base, variant)
        assert expected[key] == value and list(diff) == [key]
        assert all(expected[name] == base[name] for name in base if name != key)
    fails(lambda: arm.expected_variant(dict(base, GLM_PM4='0'), 'shadow-off'))
    fails(lambda: arm.expected_variant(base, 'combined-off'))


def test_steps(directory):
    shutil.copyfile(root / 'results/glm53-quality-protocol-2026-10-09.json', directory / 'protocol.json')
    steps = arm.steps(q, directory, directory / 'results', 'http://mock')
    assert [row['index'] for row in steps] == [1, 2, 3, 4, '4-baseline-scores', '4-baseline-full']
    assert all(not any(value in row['argv'] for value in ('draws', 'select', 'laws', '--expect-spec')) for row in steps)
    for row in (steps[3], steps[-1]):
        assert row['argv'][row['argv'].index('--point-positions') + 1] == '1,3'
        assert row['argv'][row['argv'].index('--point-budget') + 1] == '12'
    assert all(row['timeout'] == 300 for row in steps)
    assert str(directory / 'baseline/scores.json') in steps[-2]['argv']
    assert str(directory / 'baseline/full.json') in steps[-1]['argv']


def test_private_guards(directory):
    base, bundle = directory / 'base', directory / 'private'
    (base / 'guards').mkdir(parents=True)
    bundle.mkdir()
    (base / 'guards/glm_arm.sh').write_text('G=/mnt/Home/src/nixos-config/artifacts/glm53-campaign\nExecStart=$G/glm_rank.sh\n')
    (base / 'guards/glm_rank.sh').write_text('unset LD_PRELOAD\nif [ "${GLM_PM4:-0}" = 1 ]; then\nexport PYTHONPATH=${GLM_PM4_BOOTSTRAP:-/mnt/Home/src/pm4-clr-gatelog/pm4-bootstrap}\nfi\n')
    arm.private_guards(base, bundle, {'bootstrap_directory': '/nix/store/frozen-pm4-bootstrap'})
    assert 'G=' + str(bundle / 'guards') in (bundle / 'guards/glm_arm.sh').read_text()
    assert '/mnt/Home/src/nixos-config/artifacts/glm53-campaign' not in (bundle / 'guards/glm_arm.sh').read_text()
    rank = (bundle / 'guards/glm_rank.sh').read_text()
    assert '/mnt/Home/src/pm4-clr-gatelog' not in rank and '/nix/store/frozen-pm4-bootstrap' in rank
    assert rank.index('unset DS41_PM4_CLR') < rank.index('if [ "${GLM_PM4')
    assert '/mnt/Home/src/pm4-clr-gatelog' in (base / 'guards/glm_rank.sh').read_text()


def test_config(directory, variant):
    bundle = directory / variant
    (bundle / 'guards').mkdir(parents=True)
    for name in ('glm_arm.sh', 'glm_rank.sh'):
        (bundle / 'guards' / name).write_text(name)
    provenance = {'bootstrap_directory': '/nix/store/frozen-pm4-bootstrap',
        'pm4_clr': {'path': '/nix/store/frozen-clr/lib/libamdhip64.so', 'resolved_path': '/nix/store/real-clr.so'},
        'pm4_rocr': {'path': '/nix/store/frozen-rocr/lib/libhsa.so', 'resolved_path': '/nix/store/real-rocr.so'}}
    for name in ('war_scheduler', 'war_environment', 'war_platform'):
        path = bundle / name
        path.write_text(name)
        provenance[name] = {'path': str(path), 'sha256': arm.file_sha(path)}
    arm.save(bundle / 'launcher-provenance.json', provenance)
    expected, _ = arm.expected_variant(q.environments(Path('/runtime'), Path('/serve'))['plain'], variant)
    proc = bundle / 'proc/123'
    proc.mkdir(parents=True)
    environment = dict(expected, PRIVATE_API_KEY='must-never-be-output')
    mapped = []
    if expected['GLM_PM4'] == '1':
        environment.update(PYTHONPATH=provenance['bootstrap_directory'],
            DS41_PM4_CLR=provenance['pm4_clr']['path'], DS41_PM4_ROCR=provenance['pm4_rocr']['path'])
        mapped = [provenance['pm4_clr']['resolved_path'], provenance['pm4_rocr']['resolved_path']]
    (proc / 'maps').write_text('\n'.join('0-1 r-xp 0 0:0 0 ' + name for name in mapped))
    output = []
    def remote(host, python, source):
        source = source.replace('/proc/', str(bundle / 'proc') + '/')
        compile(source, '<actual-source-remote-check>', 'exec')
        output.clear()
        with patch.object(subprocess, 'check_output', return_value='ExecStart=/bin/bash ' + str(bundle / 'guards/glm_rank.sh')), \
             patch('builtins.print', side_effect=output.append):
            exec(source, {})
        assert 'must-never-be-output' not in output[0] and 'PRIVATE_API_KEY' not in output[0]
        return json.loads(output[0])
    result = {'server': {'disable_overlap_schedule': False, 'enable_mixed_chunk': False},
        'nodes': {'strix-3': {'pid': 123}}}
    for flag in (None, '1'):
        env = dict(environment)
        if flag is not None:
            env['SGLANG_ENABLE_WAR_BARRIER'] = flag
        (proc / 'environ').write_bytes('\0'.join(key + '=' + value for key, value in env.items()).encode())
        with patch.object(q, 'configuration', return_value=result), patch.object(q, 'remote_json', side_effect=remote):
            actual = arm.configuration(q, bundle, {'remote_python': '/python'}, expected, 'http://mock')
        observed = actual['nodes']['strix-3']['source_and_mapping']['war_flags']['SGLANG_ENABLE_WAR_BARRIER']
        assert observed['present'] == (flag is not None) and observed['effective_on_hip'] == (flag == '1')
    result['server']['disable_overlap_schedule'] = True
    with patch.object(q, 'configuration', return_value=result):
        fails(lambda: arm.configuration(q, bundle, {'remote_python': '/python'}, expected, 'http://mock'))


def test_restore(directory, which):
    work = directory / which
    work.mkdir()
    bundle, out, campaign = work / 'bundle', work / 'out', work / 'campaign'
    bundle.mkdir(); (bundle / 'guards').mkdir(); campaign.mkdir()
    arm.save(bundle / 'bundle.json', {})
    arm.save(bundle / 'expected-env.json', {'plain': q.environments(Path('/runtime'), Path('/serve'))['plain']})
    manifest = {'campaign': str(campaign), 'variant': 'pm4-off', 'config_diff': {'GLM_PM4': {}},
        'runtime': '/runtime', 'serve': '/serve', 'remote_python': '/python',
        'startup_seconds': 720, 'numeric_seconds': 1800, 'restore_remove_seconds': 360,
        'numeric_limits': {}}
    args = SimpleNamespace(bundle=bundle, out=out, lock_fd=9, url='http://strix-3:31041')
    calls = []
    def runner(command, log, timeout, env=None):
        calls.append(command)
        if '--remove' in command and which == 'remove-failure':
            raise subprocess.CalledProcessError(1, command)
        if '--remove' not in command and '--out' not in command and which in ('partial-launch', 'term-launch'):
            if which == 'term-launch':
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            raise subprocess.TimeoutExpired(command, timeout)
        if '--out' in command:
            if which == 'phase-failure':
                raise RuntimeError('Synthetic bounded phase failure')
            arm.save(Path(command[command.index('--out') + 1]), {'status': 'CAPTURED'})
    step = {'index': 1, 'argv': ['python', 'fixture', '--out', str(out / 'plain/scores.json')],
            'purpose': 'Test actual restoring driver', 'timeout': 5}
    before = {'strix-3': 'same'}
    after = {'strix-3': 'changed'} if which == 'changed-boot' else before
    config_before = {'nodes': {'strix-3': {'pid': 17, 'birth': 23, 'environment_matches': True}}}
    config_after = {'nodes': {'strix-3': {'pid': 19, 'birth': 29, 'environment_matches': True}}} if which == 'scheduler-restarted' else config_before
    status = 'INCONCLUSIVE_CONTROL' if which == 'inconclusive' else 'PASS_NUMERIC_CONTROL'
    with patch.object(arm, 'verify', return_value=manifest), patch.object(arm, 'helpers', return_value=q), \
         patch.object(q, 'require_lease'), patch.object(q, 'wait_idle') as idle, \
         patch.object(q, 'boots', side_effect=[before, after]), patch.object(arm, 'configuration', side_effect=[config_before, config_after]), \
         patch.object(q, 'run_owned', side_effect=runner), patch.object(q, 'chat42') as chat, \
         patch.object(q, 'collect_journals', return_value={}), patch.object(arm, 'steps', return_value=[step]), \
         patch.object(arm, 'numeric_result', return_value={'status': status}):
        code = arm.live(args)
    assert any('--remove' in command for command in calls) and chat.call_count == 1
    assert idle.call_count >= 2  # Initial idle and post-chat idle, even after partial launch.
    receipt = json.loads((out / 'numeric-control-receipt.json').read_bytes())
    if which in ('remove-failure', 'changed-boot'):
        assert receipt['status'] == 'FAIL_RESTORATION' and not receipt['restored'] and code == 1
    elif which in ('partial-launch', 'term-launch', 'phase-failure', 'scheduler-restarted'):
        assert receipt['status'] == 'FAIL_STAGE' and receipt['restored'] and code == 1
    else:
        assert receipt['status'] == status and receipt['restored'] and code == (status != 'PASS_NUMERIC_CONTROL')


def test_actual_numeric_gate(directory):
    bundle, out = directory / 'numeric-bundle', directory / 'numeric-out'
    (bundle / 'baseline').mkdir(parents=True)
    (bundle / 'src/lib/bench').mkdir(parents=True)
    (out / 'plain').mkdir(parents=True)
    shutil.copyfile(root / 'glm53-generated-prefix-check.py', bundle / 'src/lib/bench/glm53-generated-prefix-check.py')
    def make(kind, delta):
        widths, count = ([1, 1, 4, 4], 32) if kind == 'scores' else ([1, 1, 4], 4)
        lp, groups, index = math.log(.6), [], 0
        for width in widths:
            group = []
            for _ in range(width):
                group.append({'label': 'row-' + str(index), 'input_ids': [1, 2], 'output_ids': [0] * count,
                    'output_logprobs': [lp] * count, 'sampling_params': {'temperature': 0 if index == 0 else 1},
                    'output_vocab_logprobs': [] if kind == 'scores' else [[lp, math.log(.4)]] * count})
                index += 1
            groups.append(group)
        trace = {'groups': groups, 'server': {'speculative_algorithm': None}}
        trace_path = out / 'plain' / (kind + '.json')
        arm.save(trace_path, trace)
        shutil.copyfile(trace_path, bundle / 'baseline' / (kind + '.json'))
        replay = {'groups': [[{'label': row['label'], 'input_logprobs': [lp - delta] * count} for row in group]
            for group in groups], 'server': {'speculative_algorithm': None}, 'geometry': 'serial',
            'trace_sha256': arm.file_sha(trace_path), 'points': [] if kind == 'scores' else
            [{'label': row['label'], 'position': pos, 'logprobs': [lp, math.log(.4)]}
             for group in groups for row in group for pos in (1, 3)]}
        arm.save(out / 'plain' / ('score-self-replay.json' if kind == 'scores' else 'full-self-replay.json'), replay)
        arm.save(out / 'plain' / ('baseline-' + kind + '-replay.json'), replay)
    limits = {'absolute_floor': .002, 'absolute_cap': .02, 'mean_floor': .0005, 'mean_cap': .005}
    for delta, expected in ((.001, 'PASS_NUMERIC_CONTROL'), (.003, 'INCONCLUSIVE_CONTROL'), (.011, 'INCONCLUSIVE_CONTROL')):
        make('scores', delta)
        make('full', delta)
        result = arm.numeric_result(q, bundle, out, limits)
        assert result['status'] == expected and result['sampling_distribution_tested'] is False
        report = json.loads((out / 'scores-numeric-control.json').read_bytes())
        assert report['candidate']['tokens_after_prefill'] == 310
        assert report['thresholds']['absolute_cap'] == .02 and report['thresholds']['mean_cap'] == .005
        if delta == .003:
            assert report['thresholds']['max_abs_logprob'] < .02 and report['thresholds']['abs_mean_nll'] > .005
    trace_path = out / 'plain/full.json'
    trace = json.loads(trace_path.read_bytes())
    trace['groups'][-1].pop()
    arm.save(trace_path, trace)
    fails(lambda: arm.numeric_result(q, bundle, out, limits))


def main():
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        test_variants()
        test_steps(directory)
        test_private_guards(directory)
        for variant in arm.VARIANTS:
            test_config(directory, variant)
        test_actual_numeric_gate(directory)
        for which in ('success', 'inconclusive', 'partial-launch', 'term-launch', 'phase-failure', 'changed-boot', 'remove-failure', 'scheduler-restarted'):
            test_restore(directory, which)
    print('PASS: separate one-setting controls; exact phases1-4 and common-ID replays; private rank/bootstrap; actual source readback and WAR absence/default/effective values; secret redaction; partial launch/TERM/failure/inconclusive restoration; same-boot and post-chat strict idle checks. No HTTP/GPU/SSH/service operations.')


if __name__ == '__main__':
    with patch.object(urllib.request, 'urlopen', side_effect=AssertionError('CPU checks cannot access HTTP')):
        main()
