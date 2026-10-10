#!/usr/bin/env python3
"""Static OMP session baseline with sampled per-rank graph interval harvest.

Run static only with a fresh label under the caller's retained exclusive campaign
lease. Each lane restores the original production unit before returning. Startup,
measurement, removal and restoration bounds are 720/900/360/600 seconds; allow
3300 seconds for the outer owned supervisor. No profiler, counters or numerical reference. Four bounded node journal reads
precede removal/restoration. Their clocks are not synchronized across hosts.
"""
import argparse
import hashlib
import importlib.util
import json
import re
import shlex
import shutil
import signal
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
W = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
BUNDLE = G / 'codex/corrected-cache-tail-frozen-v5'
BUNDLE_SHA = '8d9dd7b8b43237288d3e2362e613ab0838120d18bae2772057e9b50fa50e6e95'
LOCK_SOURCE = G / 'prefill/codex/fp8-route-transpose-graph-fixture-v1/parent-arm.py'
LOCK_SHA = '82703f4fc8cd541f39b740bdbddbf5576a303f72209f664d0e3f0e6473c45803'
ENV_SOURCE = G / 'codex/adaptive-numeric-env-v1.json'
ENV_SHA = '9ff7d23887a8ec310ec1f577d042d005f57ef6139fca0472b2eb4bb620bf3899'
RUNTIME = '/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'
SERVE = '/nix/store/jf8bjmfcrhx743nf38cphzl0ady67cm7-glm53-serve'
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
HOSTS = ('strix-1', 'strix-2', 'strix-3', 'strix-4')
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-o', 'ControlMaster=no', '-o', 'ControlPath=none']
SERVE_BIN_SHA = '18f7024b657d9f35523392ed441d059eafc65b53be87f2daaa09fd9260b53237'
JOURNAL = Path(__file__).with_name('glm53-omp-graph-journal.py')
JOURNAL_SHA = '2f3c181063712d29a9679414927db85a95a54a0519c7a4b1f93cd5ab04ff067e'
SOURCE_PINS = {
    'glm53-session-check.py': 'ef8b7476d70c7e9fb42a9d363bd733a1f7a7bc743ec0100041207437182f3925',
    'glm53-api-check.py': 'a8bbacd654559f83c9770c305cb38ab17bfbeee0c25e94d7df43801a622ea0ef',
    'glm53-graph-timing-summary.py': '0dcead11e4410b886ae963eb7e0b83ac64dca34a421592558fd60a427a7b772f',
}
PROMPT_SHA = 'ce26cd0ab0d95b7f56f86b272a3bb80f5262f39c925c827e4271e9f7e309b5e4'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def candidate_env(adaptive):
    assert adaptive == '0' and sha(ENV_SOURCE) == ENV_SHA
    assert sha(Path(SERVE) / 'bin/glm53-serve') == SERVE_BIN_SHA
    env = json.loads(ENV_SOURCE.read_text())['plain']
    assert env['GLM_RUNTIME'] == RUNTIME and env['GLM_SERVE_BIN'] == SERVE + '/bin/glm53-serve'
    env.update(SGLANG_GLM53_ADAPTIVE_PREFILL=adaptive,
               SGLANG_GLM53_FORCE_DECODE_REFERENCE='0',
               SGLANG_GLM53_PREFILL_GEOMETRY_TRACE='0',
               SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC='0',
               GLM_EXTRA_ARGS='--prefill-decode-interval 4 --cuda-graph-bs-decode 1 2 3 4',
               GLM_PM4_BOOTSTRAP=str(BUNDLE / 'src/pm4-bootstrap'))
    return env


def launch_argv(src, env):
    return ['env', 'GLM_COPY_PATHS=' + SERVE, 'GLM_WAIT=600', 'GLM_UNIT=glm53-serve',
            'bash', str(src / 'glm_arm.sh'), RUNTIME,
            *(key + '=' + value for key, value in sorted(env.items()) if key != 'GLM_RUNTIME')]


def measurement_argv(src, out):
    return [PYTHON, '-B', str(src / 'glm53-session-check.py'),
            '--prompt-file', str(src / 'code115k.txt'), '--subagents', '3', '--turns', '4',
            '--append-context-chars', '12000', '--agent-context-chars', '32000',
            '--max-tokens', '1024', '--agent-max-tokens', '512', '--repeats', '1',
            '--report', str(out / 'session-long.json')]


def execute(args):
    assert re.fullmatch('codex-[a-z0-9_-]+', args.label)
    assert sha(BUNDLE / 'manifest.json') == BUNDLE_SHA and sha(LOCK_SOURCE) == LOCK_SHA
    for name, pin in json.loads((BUNDLE / 'manifest.json').read_text())['files'].items():
        assert sha(BUNDLE / name) == pin, name
    base = module('adaptive_session_base', BUNDLE / 'src/parent-arm.py')
    lock = module('adaptive_session_lock', LOCK_SOURCE)
    lock_receipt = lock.lock_attested()
    out = G / 'runs' / args.label
    out.mkdir()  # Existing outputs are never reused.
    src = out / 'src'
    src.mkdir()
    for name in ('checkpoint-support.py', 'owned-process.py', 'glm_arm.sh', 'glm_rank.sh'):
        shutil.copy2(BUNDLE / 'src' / name, src / name)
    for name, pin in SOURCE_PINS.items():
        assert sha(W / 'lib/bench' / name) == pin
        shutil.copy2(W / 'lib/bench' / name, src / name)
    assert sha(JOURNAL) == JOURNAL_SHA
    shutil.copy2(JOURNAL, src / 'graph-journal.py')
    graph = module('omp_graph_journal', src / 'graph-journal.py')
    graph.filter_source()  # Verify and extract only the pinned numeric filter.
    shutil.copy2(graph.FILTER, src / 'graph-filter-original.py')
    summary = module('omp_graph_summary', src / 'glm53-graph-timing-summary.py')
    assert sha(G / 'codex/code115k.txt') == PROMPT_SHA
    shutil.copy2(G / 'codex/code115k.txt', src / 'code115k.txt')
    shutil.copy2(Path(__file__), out / 'parent-arm.py')
    support = module('adaptive_session_support', src / 'checkpoint-support.py')
    support.idle = lock.idle  # Reuse the reviewed seven-counter authoritative idle gate.
    ownership = module('adaptive_session_owned', src / 'owned-process.py')
    expected = candidate_env(args.adaptive)
    base.atom(out / 'caller-lock.json', lock_receipt)
    base.atom(out / 'expected-env.json', expected)
    base.atom(out / 'source-sha256.json', {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()})

    def run(argv, name, timeout, mode=None):
        return base.run_owned(argv, out / name, timeout, ownership, mode)

    def snapshot(label):
        rows = {}
        for host in HOSTS:
            command = shlex.join(['sudo', '-n', PYTHON, '-B', '-c', support.SNAPSHOT])
            values = run([*SSH, host, command], label + '-' + host + '.jsonl', 12, 'snapshot')
            assert len(values) == 1
            rows[host] = values[0]
        base.atom(out / (label + '.json'), rows)
        return rows

    def chat42(timeout=25):
        support.chat42(out / 'production-chat.json', timeout=timeout)
        choice = json.loads((out / 'production-chat.json').read_text())['choices'][0]
        assert choice['message'].get('content') == '42' and choice['finish_reason'] == 'stop'

    def clocks(label):
        rows, errors = {}, []
        for host in HOSTS:
            try:
                destination = out / (label + '-' + host + '.json')
                code = graph.clock_source(graph.HOST_RANKS[host], destination, expected)
                run([*SSH, host, shlex.join(['sudo', '-n', PYTHON, '-B', '-c', code])],
                    label + '-' + host + '.jsonl', 12)
                rows[host] = graph.validate_clock(json.loads(destination.read_text()), graph.HOST_RANKS[host])
            except BaseException as error:
                errors.append(dict(host=host, error_type=type(error).__name__))
        base.atom(out / (label + '.json'), dict(rows=rows, errors=errors))
        return rows, errors

    def harvest(start, end):
        paths, errors = [], []
        for host in HOSTS:
            try:
                destination = out / (host + '-graph-timing.json')
                code = graph.journal_source(graph.HOST_RANKS[host], destination, expected,
                                            start[host], end[host], src / 'graph-filter-original.py')
                run([*SSH, host, shlex.join(['sudo', '-n', PYTHON, '-B', '-c', code])],
                    host + '-graph-journal.jsonl', 45)
                journal = graph.validate_journal(json.loads(destination.read_text()), graph.HOST_RANKS[host],
                                                 start[host], end[host], src / 'graph-filter-original.py')
                path = out / (host + '-graph-DECODE.jsonl')
                rows = [row for row in journal['records'] if row['forward_mode'] == 'DECODE']
                assert rows
                with path.open('x') as stream:
                    for row in rows:
                        stream.write('GLM53_GRAPH_TIMING ' + json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
                paths.append(path)
            except BaseException as error:
                errors.append(dict(host=host, error_type=type(error).__name__))
        base.atom(out / 'graph-harvest.json', dict(errors=errors, completed_hosts=len(paths),
                  raw_journal_persisted=False, per_node_clock_brackets=True, retained_PM4_backend='UNATTESTED'))
        assert not errors and len(paths) == 4
        base.atom(out / 'graph-timing-summary.json', summary.summarize(paths))

    changed = False
    graph_start = None
    graph_end = None
    before = None
    failures = []
    checks = dict(session_completed=False, graph_spans_complete=False, same_four_boots_and_dropins=False,
                  restored_exact42_stop=False, restored_strict_idle=False, owned_cleanup_zero=False)

    def interrupted(signum, frame):
        raise RuntimeError('Parent interrupted')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        support.idle(out / 'idle-before.json')
        before = snapshot('before')
        changed = True
        run(launch_argv(src, expected), 'launch.jsonl', 720)
        support.wait_idle(out / 'idle-candidate.json')
        graph_start, clock_errors = clocks('graph-window-start')
        assert not clock_errors and len(graph_start) == 4
        try:
            run(measurement_argv(src, out), 'session.jsonl', 900)
        finally:
            graph_end, end_clock_errors = clocks('graph-window-end')
        report = json.loads((out / 'session-long.json').read_text())
        assert not report['errors'] and report['summary']['failed'] == 0 and report['summary']['protocol_errors'] == 0
        assert len(report['rows']) == 7 and {row['label'] for row in report['rows']} == (
            {f'r0-main-t{turn}' for turn in range(4)} | {f'r0-agent{agent}' for agent in range(3)})
        checks['session_completed'] = True
        support.wait_idle(out / 'idle-after-session.json')
    except BaseException as exc:
        failures.append(dict(phase='candidate', error_type=type(exc).__name__))
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # End the per-node measurement brackets and harvest before any removal.
        # A failure is recorded without suppressing independent restoration.
        if graph_start is not None:
            try:
                if graph_end is None:
                    graph_end, end_clock_errors = clocks('graph-window-end')
                harvest(graph_start, graph_end)
                assert not end_clock_errors
                checks['graph_spans_complete'] = True
            except BaseException as exc:
                failures.append(dict(phase='graph-harvest', error_type=type(exc).__name__))
        if changed:
            try:
                run(['env', 'GLM_UNIT=glm53-serve', 'bash', str(src / 'glm_arm.sh'), '--remove'], 'restore.jsonl', 360)
            except BaseException as exc:
                failures.append(dict(phase='remove', error_type=type(exc).__name__))
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                try:
                    chat42(min(25, max(.001, deadline - time.monotonic())))
                    checks['restored_exact42_stop'] = True
                    break
                except Exception:
                    time.sleep(min(2, max(0, deadline - time.monotonic())))
        else:
            try:
                chat42()
                checks['restored_exact42_stop'] = True
            except BaseException as exc:
                failures.append(dict(phase='chat42', error_type=type(exc).__name__))
        try:
            after = snapshot('after')
            assert before is not None and all(before[h]['boot'] == after[h]['boot'] and before[h]['dropins'] == after[h]['dropins'] for h in HOSTS)
            checks['same_four_boots_and_dropins'] = True
        except BaseException as exc:
            failures.append(dict(phase='final-snapshot', error_type=type(exc).__name__))
        try:
            support.wait_idle(out / 'idle-after-restored-chat.json')
            checks['restored_strict_idle'] = True
        except BaseException as exc:
            failures.append(dict(phase='final-idle', error_type=type(exc).__name__))
        owners = {p.name.removesuffix('.owner.json') for p in out.glob('*.owner.json')}
        cleanups = {p.name.removesuffix('.cleanup.json') for p in out.glob('*.cleanup.json')}
        receipts = [json.loads(p.read_text()) for p in out.glob('*.cleanup.json')]
        checks['owned_cleanup_zero'] = bool(owners) and owners == cleanups and all(r['status'] == 'PASS' and r['remaining_owned_descendants'] == [] for r in receipts)
        result = int(bool(failures) or not all(checks.values()))
        base.atom(out / 'parent-result.json', dict(exit=result, adaptive=args.adaptive, failures=failures, checks=checks,
                  numerical_equivalence='UNASSESSED', model_quality='UNASSESSED', retained_PM4_backend='UNATTESTED', fleet_exclusive=False,
                  production_PIDs_may_change_due_to_arm_restart=True, caller_lock_required_until_return=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-lock-held', action='store_true', required=True)
    parser.add_argument('--adaptive', choices=('0',), default='0')
    parser.add_argument('--label', required=True)
    return execute(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
