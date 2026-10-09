#!/usr/bin/env python3
"""Freeze and run one prospective, restoring plain numeric control.

prepare is CPU/offline only. run is reserved for the parent holding cluster.lock.
The two variants change one experimental setting each from quality-arm-v3;
neither runs anchor selection, draws, NEXTN, SDK registration or a profiler.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import sys
import time
from types import SimpleNamespace

BASE_SHA = 'be21445110acaeafa64241ac994606d053e37b19d663d7388a250f5cf5eadabc'
BASE_TRACE_SHAS = {'scores.json': '4383ba7aa80b5ed4bc96bb9d5867cfdbf905d8c144b82e73b479386663a4c1ab',
                   'full.json': 'fb1c7edefaf4f1a2202993165257d3986dad64657422905564cfdf537848e3ac'}
VARIANTS = {'pm4-off': ('GLM_PM4', '0'),
            'shadow-off': ('SGLANG_GLM53_BF16_SHADOW_MIN_M', '0')}
WAR_FLAGS = ('SGLANG_ENABLE_WAR_BARRIER', 'SGLANG_FORCE_COARSE_WAR_BARRIER')
DRIVER = 'lib/bench/glm53-numeric-control-arm.py'
TEST = 'lib/bench/test-glm53-numeric-control-arm.py'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def helpers(bundle):
    return load(bundle / 'src/lib/bench/glm53-quality-arm.py', 'numeric_arm_guards')


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def expected_variant(base, variant):
    check(variant in VARIANTS, 'Unknown prospective numeric-control variant')
    key, value = VARIANTS[variant]
    check(base['GLM_PM4'] == '1' and base['SGLANG_GLM53_BF16_SHADOW_MIN_M'] == '16',
          'Base must be the PM4-on, BF16-shadow-16 plain control')
    expected = dict(base, **{key: value})
    diff = {name: {'baseline': base[name], 'control': expected[name]}
            for name in expected if expected[name] != base[name]}
    check(list(diff) == [key], 'Numeric control must change exactly one setting')
    return expected, diff


def launcher_provenance(manifest):
    launcher = Path(manifest['serve']) / 'bin/glm53-serve'
    text = launcher.read_text()
    patterns = {
        'node': r'exec bash (/nix/store/[^\s]+-glm53-node\.sh)',
        'bootstrap': r'export PYTHONPATH=(/nix/store/[^$\s]+-pm4-bootstrap)',
        'pm4_clr': r'export DS41_PM4_CLR=(/nix/store/[^\s]+)',
        'pm4_rocr': r'export DS41_PM4_ROCR=(/nix/store/[^\s]+)',
    }
    paths = {'launcher': launcher}
    for name, pattern in patterns.items():
        match = re.search(pattern, text)
        check(match is not None, 'Pinned launcher source field missing: ' + name)
        paths[name] = Path(match.group(1))
    bootstrap = paths.pop('bootstrap')
    paths['bootstrap_source'] = bootstrap / 'sitecustomize.py'
    result = {name: {'path': str(path), 'resolved_path': str(path.resolve()),
                     'sha256': file_sha(path)} for name, path in paths.items()}
    result['bootstrap_directory'] = str(bootstrap)
    source = Path(manifest['runtime']) / 'lib/python3.13/site-packages/sglang'
    for name, relative in (('war_scheduler', 'srt/managers/scheduler.py'),
                           ('war_environment', 'srt/environ.py'), ('war_platform', 'srt/utils/common.py')):
        path = source / relative
        result[name] = {'path': str(path), 'sha256': file_sha(path)}
    env_text = Path(result['war_environment']['path']).read_text()
    check(all(name + ' = EnvBool(False)' in env_text for name in WAR_FLAGS), 'Pinned WAR defaults changed')
    check('self._war_barrier_enabled = is_cuda() or envs.SGLANG_ENABLE_WAR_BARRIER.get()'
          in Path(result['war_scheduler']['path']).read_text(), 'Pinned scheduler WAR expression changed')
    return result


def private_guards(base, bundle, provenance):
    shutil.copytree(base / 'guards', bundle / 'guards')
    arm = bundle / 'guards/glm_arm.sh'
    source = arm.read_text()
    old = 'G=/mnt/Home/src/nixos-config/artifacts/glm53-campaign'
    check(source.count(old) == 1, 'Unexpected base arm source')
    arm.write_text(source.replace(old, 'G=' + shlex.quote(str(bundle / 'guards'))))
    rank = bundle / 'guards/glm_rank.sh'
    source = rank.read_text()
    fallback = '/mnt/Home/src/pm4-clr-gatelog/pm4-bootstrap'
    check(source.count(fallback) == 1, 'Unexpected base rank bootstrap source')
    source = source.replace(fallback, provenance['bootstrap_directory'])
    # Both prospective controls use the same cleanup. PM4=0 must not inherit
    # production's retained-runtime variables; the pinned launcher sets them
    # itself for PM4=1. This does not change the PM4-on runtime selection.
    marker = 'if [ "${GLM_PM4:-0}" = 1 ]; then'
    check(source.count(marker) == 1, 'Unexpected base PM4 guard source')
    source = source.replace(marker,
        'unset DS41_PM4_CLR DS41_PM4_ROCR DS41_PM4_SITE DEBUG_HIP_GRAPH_PM4 '
        'DEBUG_HIP_GRAPH_PM4_UNQUALIFIED DEBUG_HIP_GRAPH_PM4_SPLIT\n' + marker)
    rank.write_text(source)
    check('G=' + shlex.quote(str(bundle / 'guards')) in arm.read_text(), 'Private arm path missing')


def prepare(args):
    sys.dont_write_bytecode = True
    base, bundle = args.base_bundle.resolve(), args.out.resolve()
    check(file_sha(base / 'bundle.json') == BASE_SHA, 'Expected exact immutable quality-arm-v3')
    q = helpers(base)
    original = q.verify_bundle(base)
    expected, diff = expected_variant(json.loads((base / 'expected-env.json').read_bytes())['plain'], args.variant)
    provenance = launcher_provenance(original)
    bundle.mkdir(parents=True, exist_ok=False)
    shutil.copytree(base / 'src', bundle / 'src', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(base / 'plan', bundle / 'plan')
    shutil.copyfile(base / 'protocol.json', bundle / 'protocol.json')
    check(args.baseline_run is not None, 'Exact historical plain traces are required')
    historical = args.baseline_run.resolve()
    (bundle / 'baseline').mkdir()
    for name in ('scores.json', 'full.json'):
        check(file_sha(historical / 'plain' / name) == BASE_TRACE_SHAS[name], 'Original exact-ID baseline trace changed: ' + name)
        shutil.copyfile(historical / 'plain' / name, bundle / 'baseline' / name)
    save(bundle / 'baseline-provenance.json', {'run': str(historical),
        'files': {name: file_sha(historical / 'plain' / name) for name in ('scores.json', 'full.json')},
        'purpose': 'Exact common generated IDs replayed under each prospective control; no original ID replacement.'})
    for name in (DRIVER, TEST):
        dest = bundle / 'src' / name
        shutil.copyfile(args.source_root.resolve() / name, dest)
    private_guards(base, bundle, provenance)
    save(bundle / 'expected-env.json', {'plain': expected})
    save(bundle / 'config-diff.json', {'variant': args.variant, 'experimental_changes': diff,
        'unchanged': {'disable_overlap_schedule': False, 'enable_mixed_chunk': False,
            'prefill_decode_interval': 1, 'adaptive_prefill': '0', 'indexer_graph': '0',
            'phase_indices': [1, 2, 3, 4], 'replay_geometry': 'serial',
            'full_replay_positions': [1, 3], 'full_replay_budget': 12},
        'administrative_guard_changes': ['ExecStart points to private frozen rank',
            'rank bootstrap fallback pins the already-prepended packaged Nix bootstrap',
            'clear inherited PM4 variables before the pinned launcher sets PM4-on values'],
        'sampling_or_kernel_correctness_claim': False})
    save(bundle / 'launcher-provenance.json', provenance)
    for name in ('launcher', 'node', 'bootstrap_source'):
        dest = bundle / 'nix-source' / name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(provenance[name]['path'], dest)
    cpu_env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', ROCR_VISIBLE_DEVICES='',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    q.run_owned([sys.executable, str(bundle / 'src' / TEST)], bundle / 'driver-cpu.log', 120, env=cpu_env)
    q.run_owned([sys.executable, str(bundle / 'src/lib/bench/test-glm53-quality-fixtures.py'),
        '--plan', str(bundle / 'plan')], bundle / 'fixtures-cpu.log', 120, env=cpu_env)
    source = Path(original['runtime']) / 'lib/python3.13/site-packages/sglang'
    q.run_owned([str(Path(original['runtime']) / 'bin/sglang-python'),
        str(bundle / 'src/lib/bench/test-glm53-generated-prefix-check.py'), '--source', str(source)],
        bundle / 'installed-source-cpu.log', 180, env=cpu_env)
    manifest = {key: original[key] for key in ('campaign', 'runtime', 'serve', 'remote_python', 'launcher_sha256')}
    manifest.update({'status': 'PREPARED_NOT_RUN', 'variant': args.variant,
        'base_bundle': str(base), 'base_bundle_sha256': BASE_SHA,
        'startup_seconds': 720, 'numeric_seconds': 1800, 'restore_remove_seconds': 360,
        'phase_indices': [1, 2, 3, 4], 'config_diff': diff,
        'numeric_limits': {'absolute_floor': .002, 'absolute_cap': .02,
                           'mean_floor': .0005, 'mean_cap': .005},
        'files': {str(path.relative_to(bundle)): file_sha(path)
                  for path in bundle.rglob('*') if path.is_file()}})
    save(bundle / 'bundle.json', manifest)
    print(json.dumps({'status': 'PREPARED_NOT_RUN', 'variant': args.variant,
                      'bundle': str(bundle), 'sha256': file_sha(bundle / 'bundle.json'), 'config_diff': diff}))


def verify(bundle):
    manifest = json.loads((bundle / 'bundle.json').read_bytes())
    check(manifest['base_bundle_sha256'] == BASE_SHA and manifest['phase_indices'] == [1, 2, 3, 4],
          'Wrong frozen numeric-control provenance or phases')
    for name, sha in manifest['files'].items():
        check(file_sha(bundle / name) == sha, 'Frozen numeric-control file changed: ' + name)
    base = Path(manifest['base_bundle'])
    check(file_sha(base / 'bundle.json') == BASE_SHA, 'Immutable base receipt changed')
    q = helpers(bundle)
    q.verify_bundle(base)
    check(all(file_sha(bundle / 'baseline' / name) == sha for name, sha in BASE_TRACE_SHAS.items()),
          'Frozen exact-ID baseline trace changed')
    expected, diff = expected_variant(json.loads((base / 'expected-env.json').read_bytes())['plain'], manifest['variant'])
    check(json.loads((bundle / 'expected-env.json').read_bytes()) == {'plain': expected}
          and diff == manifest['config_diff'], 'Numeric-control settings changed')
    provenance = json.loads((bundle / 'launcher-provenance.json').read_bytes())
    for name in ('launcher', 'node', 'bootstrap_source', 'pm4_clr', 'pm4_rocr',
                 'war_scheduler', 'war_environment', 'war_platform'):
        check(file_sha(provenance[name]['path']) == provenance[name]['sha256'], 'Pinned Nix source/library changed: ' + name)
    return manifest


def steps(q, bundle, out, url):
    selected = [row for row in q.command_steps(bundle, out, url, 'plain') if row['index'] in (1, 2, 3, 4)]
    check([row['index'] for row in selected] == [1, 2, 3, 4], 'Wrong numeric phases')
    check(all(not any(word in row['argv'] for word in ('draws', 'select', 'laws', '--expect-spec')) for row in selected),
          'Numeric control cannot run anchor/draw/speculation phases')
    # Prospective additions are exact-ID replays of the already-frozen original
    # plain trace. They do not select new anchors or change the four original
    # collection/control phases, and have fixed 300-second caps each.
    helper = str(bundle / 'src/lib/bench/glm53-generated-prefix-check.py')
    for kind in ('scores', 'full'):
        argv = [sys.executable, helper, 'replay', '--url', url,
                '--trace', str(bundle / 'baseline' / (kind + '.json')), '--geometry', 'serial',
                '--out', str(out / 'plain' / ('baseline-' + kind + '-replay.json'))]
        if kind == 'full':
            argv.extend(['--point-positions', '1,3', '--point-budget', '12'])
        selected.append({'index': '4-baseline-' + kind, 'argv': argv, 'timeout': 300,
            'purpose': 'Replay original frozen plain ' + kind + ' generated IDs under this one-setting control.'})
    return selected


def configuration(q, bundle, manifest, expected, url):
    result = q.configuration(bundle, manifest, expected, url, 'plain')
    for key in ('disable_overlap_schedule', 'enable_mixed_chunk'):
        check(result['server'].get(key) is False, 'Matched plain overlap/mixed-chunk setting changed')
    provenance = json.loads((bundle / 'launcher-provenance.json').read_bytes())
    source = '''import hashlib,json,os,subprocess
from pathlib import Path
pid=PID
env=dict(x.split('=',1) for x in Path(f'/proc/{pid}/environ').read_bytes().decode().split('\\0') if '=' in x)
expected=EXPECTED
private=PRIVATE
execstart=subprocess.check_output(['systemctl','show','glm53-serve','-p','ExecStart','--value'],text=True)
assert str(Path(private)/'glm_rank.sh') in execstart, 'Serving rank is not the private frozen rank'
for name,sha in HASHES.items():
 assert hashlib.sha256((Path(private)/name).read_bytes()).hexdigest()==sha, 'Private guard source changed'
mapped={line.split()[-1] for line in Path(f'/proc/{pid}/maps').read_text().splitlines() if '/' in line.split()[-1]}
if expected['GLM_PM4']=='1':
 assert env.get('PYTHONPATH','').split(':')[0]==BOOTSTRAP, 'Actual packaged bootstrap is not first'
 assert env.get('DS41_PM4_CLR')==CLR and env.get('DS41_PM4_ROCR')==ROCR, 'Actual PM4 library pins differ'
 assert CLR_RESOLVED in mapped and ROCR_RESOLVED in mapped, 'Pinned PM4 runtimes are not mapped'
else:
 assert BOOTSTRAP not in env.get('PYTHONPATH','').split(':'), 'PM4-off still has PM4 bootstrap'
 assert not any(name in env for name in ('DS41_PM4_CLR','DS41_PM4_ROCR','DEBUG_HIP_GRAPH_PM4')), 'PM4-off inherited retained-runtime variables'
 assert CLR_RESOLVED not in mapped and ROCR_RESOLVED not in mapped, 'PM4-off maps retained PM4 runtime'
war={}
for name in WAR_FLAGS:
 value=env.get(name)
 assert value is None or value.lower() in ('true','1','yes','y','false','0','no','n'), 'WAR flag has invalid non-boolean value'
 war[name]={'present':value is not None,'explicit':None if value is None else value.lower(),
  'default':False,'effective_on_hip':False if value is None else value.lower() in ('true','1','yes','y')}
for name,record in WAR_SOURCE.items():
 assert hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()==record['sha256'], 'Pinned WAR source changed'
print(json.dumps({'private_execstart':True,'frozen_guards_match':True,'runtime_mapping_matches':True,
 'pm4':expected['GLM_PM4'],'shadow_min_m':expected['SGLANG_GLM53_BF16_SHADOW_MIN_M'],
 'war_flags':war,'war_source_sha256':{name:record['sha256'] for name,record in WAR_SOURCE.items()},
 'scope':'Tracked settings only; historical WAR environment was not assessed. Effective values inferred from pinned HIP source.'}))
'''
    mapping = {'EXPECTED': repr(expected), 'PRIVATE': repr(str(bundle / 'guards')),
        'HASHES': repr({name: file_sha(bundle / 'guards' / name) for name in ('glm_arm.sh', 'glm_rank.sh')}),
        'BOOTSTRAP': repr(provenance['bootstrap_directory']), 'CLR_RESOLVED': repr(provenance['pm4_clr']['resolved_path']),
        'ROCR_RESOLVED': repr(provenance['pm4_rocr']['resolved_path']),
        'CLR': repr(provenance['pm4_clr']['path']), 'ROCR': repr(provenance['pm4_rocr']['path']),
        'WAR_FLAGS': repr(WAR_FLAGS), 'WAR_SOURCE': repr({name: provenance[name] for name in
            ('war_scheduler', 'war_environment', 'war_platform')})}
    for host, row in result['nodes'].items():
        code = source.replace('PID', str(row['pid']))
        # Replace the longer identifiers first to preserve their suffixes.
        for key in sorted(mapping, key=len, reverse=True):
            code = re.sub(r'\b' + key + r'\b', lambda _: mapping[key], code)
        row['source_and_mapping'] = q.remote_json(host, manifest['remote_python'], code)
    return result


def numeric_result(q, bundle, out, limits):
    quality = q.load_module(bundle / 'src/lib/bench/glm53-generated-prefix-check.py', 'numeric_prefix_check')
    results = {}
    for kind, replay in (('scores', 'score-self-replay'), ('full', 'full-self-replay')):
        trace_path, replay_path = out / 'plain' / (kind + '.json'), out / 'plain' / (replay + '.json')
        args = SimpleNamespace(trace=trace_path, replay=replay_path, control_trace=trace_path,
                               control_replay=replay_path, **limits)
        result = quality.compare(args)
        trace = json.loads(trace_path.read_bytes())
        check([len(group) for group in trace['groups']] == ([1, 1, 4, 4] if kind == 'scores' else [1, 1, 4]),
              'Numeric control collection groups differ from frozen fixture')
        check(result['candidate']['tokens_after_prefill'] == (310 if kind == 'scores' else 18),
              'Numeric control has missing generated-prefix coverage')
        check(len(result['full_vocab_points']) == (0 if kind == 'scores' else 12), 'Wrong full-vocabulary point count')
        if kind == 'full':
            actual = [(row['label'], row['position']) for row in result['full_vocab_points']]
            labels = [row['label'] for row in quality.load_rows(json.loads(trace_path.read_bytes()))]
            check(set(actual) == {(label, pos) for label in labels for pos in (1, 3)}, 'Wrong exact replay positions')
        save(out / (kind + '-numeric-control.json'), result)
        results[kind] = result
    # Cross-setting metrics use the same archived original generated prefixes.
    # Own-control calibration remains the predeclared gate; cross-setting
    # differences are diagnostics and must not be relabeled candidate quality.
    for kind in ('scores', 'full'):
        args = SimpleNamespace(trace=bundle / 'baseline' / (kind + '.json'),
            replay=out / 'plain' / ('baseline-' + kind + '-replay.json'),
            control_trace=out / 'plain' / (kind + '.json'),
            control_replay=out / 'plain' / ('score-self-replay.json' if kind == 'scores' else 'full-self-replay.json'),
            **limits)
        save(out / ('baseline-' + kind + '-comparison.json'), quality.compare(args))
    passed = all(row['status'] == 'PASS_RAW_LOGPROBS' for row in results.values())
    return {'status': 'PASS_NUMERIC_CONTROL' if passed else 'INCONCLUSIVE_CONTROL',
            'reports': {key: row['status'] for key, row in results.items()},
            'sampling_distribution_tested': False,
            'meaning': 'Qualifies measured replay control only; full-vector diagnostics still require review.'}


def live(args):
    sys.dont_write_bytecode = True
    bundle, out = args.bundle.resolve(), args.out.resolve()
    manifest = verify(bundle)
    q = helpers(bundle)
    campaign = Path(manifest['campaign'])
    q.require_lease(args.lock_fd, campaign / 'cluster.lock')
    check(args.url.rstrip('/') == 'http://strix-3:31041', 'Restoring control uses the fixed rank0 URL')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'plain').mkdir()
    dest = out / 'plain-arm'
    dest.mkdir()
    bundle_sha = file_sha(bundle / 'bundle.json')
    expected = json.loads((bundle / 'expected-env.json').read_bytes())['plain']
    save(dest / 'invocation.json', {'variant': manifest['variant'], 'bundle_sha256': bundle_sha,
        'runtime': manifest['runtime'], 'serve': manifest['serve'], 'config_diff': manifest['config_diff']})
    events = dest / 'phases.jsonl'
    def event(value):
        value = dict(value, wall_time=time.time(), monotonic_ns=time.perf_counter_ns())
        with events.open('a') as stream:
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')
        print(json.dumps(value), flush=True)
    def interrupted(signum, frame):
        raise RuntimeError('Numeric-control arm interrupted by signal ' + str(signum))
    old_handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    changed, restored, status, failure, journals = False, False, 'FAIL_STAGE', None, None
    before, start_epoch = None, int(time.time())
    try:
        q.wait_idle(args.url)
        before = q.boots(manifest['remote_python'], verify=True)
        save(dest / 'boots-before.json', before)
        verify(bundle)
        event({'event': 'startup-start', 'timeout': manifest['startup_seconds']})
        launch_env = dict(os.environ, GLM_UNIT='glm53-serve', GLM_COPY_PATHS=manifest['serve'], GLM_WAIT='600')
        launch = ['bash', str(bundle / 'guards/glm_arm.sh'), manifest['runtime']]
        launch.extend(key + '=' + value for key, value in sorted(expected.items()) if key != 'GLM_RUNTIME')
        changed = True
        q.run_owned(launch, dest / 'arm.log', manifest['startup_seconds'], env=launch_env)
        event({'event': 'startup-complete'})
        q.wait_idle(args.url)
        initial_configuration = configuration(q, bundle, manifest, expected, args.url)
        save(dest / 'configuration.json', initial_configuration)
        deadline = time.monotonic() + manifest['numeric_seconds']
        for step in steps(q, bundle, out, args.url):
            remaining = deadline - time.monotonic()
            check(remaining > 0, 'Predeclared numeric-stage budget exhausted')
            event({'event': 'phase-start', 'index': step['index'], 'purpose': step['purpose'],
                   'timeout': min(step['timeout'], remaining)})
            label = f"{step['index']:02d}" if isinstance(step['index'], int) else step['index']
            q.run_owned(step['argv'], dest / ('phase-' + label + '.log'), min(step['timeout'], remaining))
            output = Path(step['argv'][step['argv'].index('--out') + 1])
            event({'event': 'phase-complete', 'index': step['index'], 'output_sha256': file_sha(output)})
        q.wait_idle(args.url)
        final_configuration = configuration(q, bundle, manifest, expected, args.url)
        save(dest / 'configuration-after.json', final_configuration)
        check(final_configuration['nodes'] == initial_configuration['nodes'],
              'Scheduler identity or tracked configuration changed during numeric requests')
        result = numeric_result(q, bundle, out, manifest['numeric_limits'])
        save(out / 'numeric-result.json', result)
        status = result['status']
        q.wait_idle(args.url)
        verify(bundle)
        journals = q.collect_journals(manifest, start_epoch, dest)
    except Exception as error:
        status = 'FAIL_STAGE'
        failure = {'type': type(error).__name__, 'reason': str(error) if isinstance(error, RuntimeError)
                   else 'Bounded phase failed; inspect phase log and receipt'}
        save(dest / 'failure.json', failure)
        event({'event': 'stage-failed', **failure})
    finally:
        for sig in old_handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            if changed:
                if journals is None:
                    try:
                        q.collect_journals(manifest, start_epoch, dest)
                    except Exception as error:
                        save(dest / 'journal-collection-failure.json', {'type': type(error).__name__})
                event({'event': 'restore-start'})
                errors = []
                operations = [
                    ('remove', lambda: q.run_owned(['bash', str(bundle / 'guards/glm_arm.sh'), '--remove'],
                        dest / 'restore.log', manifest['restore_remove_seconds'], env=dict(os.environ, GLM_UNIT='glm53-serve'))),
                    ('chat42', lambda: q.chat42(args.url, dest / 'production-chat.json', seconds=600)),
                    ('idle-after-chat', lambda: q.wait_idle(args.url)),
                ]
                for name, operation in operations:
                    try:
                        operation()
                    except Exception as error:
                        errors.append({'step': name, 'type': type(error).__name__})
                try:
                    after = q.boots(manifest['remote_python'], verify=True)
                    save(dest / 'boots-after.json', after)
                    check(after == before, 'Boot IDs changed; numeric evidence is VOID')
                except Exception as error:
                    errors.append({'step': 'production-and-boots', 'type': type(error).__name__})
                try:
                    verify(bundle)
                except Exception as error:
                    errors.append({'step': 'frozen-source-after', 'type': type(error).__name__})
                if errors:
                    status = 'FAIL_RESTORATION'
                    save(dest / 'restore-failure.json', {'errors': errors})
                else:
                    restored = True
                    event({'event': 'restore-complete', 'answer': '42', 'same_boots': True})
        finally:
            for sig, previous in old_handlers.items():
                signal.signal(sig, previous)
    receipt = {'status': status, 'restored': restored, 'variant': manifest['variant'],
        'bundle_sha256': bundle_sha, 'failure': failure,
        'files': {str(path.relative_to(out)): file_sha(path) for path in out.rglob('*') if path.is_file()}}
    save(out / 'numeric-control-receipt.json', receipt)
    print(json.dumps({'status': status, 'restored': restored, 'receipt': str(out / 'numeric-control-receipt.json')}))
    return 0 if restored and status == 'PASS_NUMERIC_CONTROL' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    prep = subs.add_parser('prepare', help='Offline only: freeze an exact single-setting control')
    prep.add_argument('--base-bundle', type=Path, required=True)
    prep.add_argument('--variant', choices=tuple(VARIANTS), required=True)
    prep.add_argument('--baseline-run', type=Path, required=True)
    prep.add_argument('--out', type=Path, required=True)
    prep.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[2])
    run = subs.add_parser('run', help='Parent only: restoring phases1-4 under inherited exclusive lease')
    run.add_argument('--bundle', type=Path, required=True)
    run.add_argument('--out', type=Path, required=True)
    run.add_argument('--lock-fd', type=int, required=True)
    run.add_argument('--url', default='http://strix-3:31041')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    else:
        raise SystemExit(live(args))


if __name__ == '__main__':
    main()
