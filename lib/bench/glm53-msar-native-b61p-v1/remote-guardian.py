#!/usr/bin/env python3
"""Bounded native rank guardian, reusing exact reviewed B4 S/O ownership."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time

sys.dont_write_bytecode = True
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
PINS = {'owned.py': 'da659f581e66a7646e03cb014e5328d0544cb66dc5d1ec359245d74a256cd9a7',
        'ownership.py': '8ce2e63d83d0681d2214a6c2ead9f10c3ecfb9ef72dfa029beeb9b75c9257da4'}
SECONDS = 300

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def support(out):
    for name, pin in PINS.items(): assert sha(out / name) == pin
    S = load('msar_remote_owned', out / 'owned.py')
    O = load('msar_remote_identity', out / 'ownership.py'); O.diagnostic_known = {}
    return S, O

def plan(out, expected):
    assert sha(out / 'plan.json') == expected
    p = json.loads((out / 'plan.json').read_text())
    assert p['schema'] == 'GLM53_MSAR_REMOTE_NATIVE_V1' and type(p['rank']) is int and 0 <= p['rank'] < 4
    assert p['lane'] in ('normal', 'delayed', 'normal256', 'bootstrap') and p['seconds'] == SECONDS
    assert p['boot'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert p['files']['remote-guardian.py'] == sha(__file__)
    assert all(sha(out / name) == pin for name, pin in p['files'].items())
    return p

def stop(out, S, O, never_launched=False):
    if not (out / 'cancel.json').exists(): S.durable(out / 'cancel.json', {'cancel': True})
    owner = out / 'guardian-owner.json'
    for path in (out / 'launcher-controller.json', owner):
        if path.exists():
            row = json.loads(path.read_text()); current = O.process(row['pid'])
            if current and current['birth'] == row['birth'] and current['boot'] == row['boot']:
                O.signal_exact(row, signal.SIGTERM)
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        result = out / 'launcher-result.json'
        if result.exists():
            r = json.loads(result.read_text())
            assert r['cleanup']['status'] == 'PASS' and r['cleanup']['remaining_owned_descendants'] == []
            if owner.exists():
                row = json.loads(owner.read_text())
                current = O.process(row['pid'])
                assert current is None or (current['birth'], current['boot']) != (row['birth'], row['boot'])
            print(json.dumps(r, sort_keys=True)); return 0
        # Explicit parent launch bookkeeping, not absence of a receipt alone.
        if never_launched and not owner.exists() and not (out / 'launcher-controller.json').exists():
            print(json.dumps({'status': 'NOT_STARTED', 'cleanup': {'status': 'PASS',
                'remaining_owned_descendants': []}})); return 0
        time.sleep(.1)
    raise RuntimeError('REMOTE_CLOSURE_UNPROVEN')

def guard(out, expected, S, O):
    p = plan(out, expected); cpu = p['lane'] == 'bootstrap'
    records = load('msar_records', out / ('bootstrap-records.py' if cpu else 'records.py'))
    O.enable_subreaper(); S.durable(out / 'guardian-controller.json', O.process(os.getpid()))
    child = None; rows = []; failure = None; code = None; saved = {}
    def interrupted(*_): raise InterruptedError('NATIVE_GUARD_INTERRUPTED')
    signal.signal(signal.SIGHUP, signal.SIG_IGN); signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    saved = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    def filtered(raw):
        safe = None
        try: safe = records.validate(json.loads(raw), p['rank'], p['lane'] == 'delayed')
        except (ValueError, TypeError, KeyError, AssertionError): pass
        if safe is not None and len(rows) < (4096 if cpu else 160): rows.append(safe)
        else: safe = S.unknown(raw)
        with (out / 'numeric.jsonl').open('a') as stream:
            stream.write(json.dumps(safe, sort_keys=True) + '\n'); stream.flush(); os.fsync(stream.fileno())
    try:
        if cpu:
            argv = [str(out / 'tcp-bootstrap'), str(p['rank']), *p['bootstraps']]
        else:
            candidate = {'normal': 'one-shot.so', 'delayed': 'one-shot-delay.so',
                'normal256': 'one-shot-256.so'}[p['lane']]
            argv = [str(out / 'paired-native'), str(out / 'baseline.so'), str(out / candidate), str(p['rank']),
                    *p['bootstraps'], '1000'] + (['--check-only'] if p['lane'] == 'delayed' else [])
        env = dict(os.environ)
        for key in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYTHONPATH', 'ROCP_TOOL_LIBRARIES', 'ROCP_TOOL_ATTACH',
                    'ROCPROFILER_REGISTER_FORCE_LOAD', 'MSCCLPP_IBV_SO'):
            env.pop(key, None)
        if cpu: env.update(HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        child = S.Owned(argv, env, out, 'native', O, filtered)
        deadline = time.monotonic() + SECONDS
        while (code := child.peek()) is None:
            assert time.monotonic() < deadline, 'NATIVE_RANK_DEADLINE'; time.sleep(.05)
        assert code == 0, 'NATIVE_RANK_EXIT'
        closing, child = child, None; closing.close()  # join output readers before assessing rows
        records.complete(rows, p['rank'], p['lane'] == 'delayed')
    except BaseException as e:
        failure = {'type': type(e).__name__, 'sha256': hashlib.sha256(str(e).encode()).hexdigest()}
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN)
        if child is not None:
            try: child.close()
            except BaseException as e: failure = {'type': type(e).__name__, 'phase': 'close'}
        cleanup = S.aggregate_cleanup(O)
        assert cleanup['status'] == 'PASS' and cleanup['remaining_owned_descendants'] == []
        result = {'status': 'COMPLETE_NATIVE_RANK' if failure is None else 'FAILED_NATIVE_RANK',
            'rank': p['rank'], 'lane': p['lane'], 'exit': code, 'failure': failure, 'cleanup': cleanup,
            'records': rows, 'plan_sha256': expected, 'boot': p['boot']}
        S.durable(out / 'remote-result.json', result)
        for sig, handler in saved.items(): signal.signal(sig, handler)
    return int(failure is not None)

def launch(out, expected, S, O):
    plan(out, expected); O.enable_subreaper()
    S.durable(out / 'launcher-controller.json', O.process(os.getpid()))
    signal.signal(signal.SIGHUP, signal.SIG_IGN); signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    def interrupted(*_): raise InterruptedError('LAUNCHER_INTERRUPTED')
    saved = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    # The guardian has file-only output and ignores HUP after exec. An SSH
    # disconnect does not release its local finite bound or owned cleanup.
    digest = hashlib.sha256(); child = None; code = None; failure = None
    try:
        assert not (out / 'cancel.json').exists(), 'CANCELLED_BEFORE_GUARDIAN'
        child = S.Owned([PYTHON, '-B', __file__, 'guard', '--out', str(out), '--plan-sha256', expected],
            None, out, 'guardian', O, digest.update)
        deadline = time.monotonic() + SECONDS + 25
        while (code := child.peek()) is None:
            assert time.monotonic() < deadline, 'GUARDIAN_DEADLINE'; time.sleep(.05)
    except BaseException as e: failure = {'type': type(e).__name__, 'sha256': hashlib.sha256(str(e).encode()).hexdigest()}
    finally:
        if child is not None:
            try: child.close()
            except BaseException as e: failure = {'type': type(e).__name__, 'phase': 'close'}
        cleanup = S.aggregate_cleanup(O)
        assert cleanup['status'] == 'PASS' and cleanup['remaining_owned_descendants'] == []
        S.durable(out / 'launcher-result.json', {'status': 'CLOSED_NATIVE_GUARDIAN', 'exit': code,
            'failure': failure, 'cleanup': cleanup, 'unknown_output_sha256': digest.hexdigest()})
        for sig, handler in saved.items(): signal.signal(sig, handler)
    return 0 if code == 0 and failure is None else 1

if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode', choices=('launch', 'guard', 'stop')); a.add_argument('--out', required=True, type=Path)
    a.add_argument('--plan-sha256'); a.add_argument('--never-launched', action='store_true'); args = a.parse_args()
    assert args.out.is_absolute() and args.out.name.startswith('glm53-msar-') and args.out.is_dir()
    S, O = support(args.out)
    if args.mode == 'stop': plan(args.out, args.plan_sha256)
    raise SystemExit(stop(args.out, S, O, args.never_launched) if args.mode == 'stop'
        else {'guard': guard, 'launch': launch}[args.mode](args.out, args.plan_sha256, S, O))
