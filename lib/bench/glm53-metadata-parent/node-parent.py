#!/usr/bin/env python3
"""Owned node guardian/recovery for fixed read-only metadata helpers."""
import argparse
import hashlib
import importlib.util
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
import schema

HERE = Path(__file__).parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def verified(bundle, manifest_sha):
    raw = (bundle / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest_sha:
        raise ValueError('Manifest pin differs')
    manifest = json.loads(raw)
    for name, expected in manifest['files'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Unapproved source inventory path')
        if hashlib.sha256((bundle / path).read_bytes()).hexdigest() != expected:
            raise ValueError('Source pin differs')
    return json.loads((bundle / 'plan.json').read_text())


def helper_verified(case):
    bundle = Path(case['bundle'])
    raw = (bundle / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != case['manifest_sha256']:
        raise ValueError('Helper manifest differs')
    for name, expected in json.loads(raw)['files'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Unapproved helper source path')
        if hashlib.sha256((bundle / path).read_bytes()).hexdigest() != expected:
            raise ValueError('Helper source differs')


def emit(value):
    schema.validate(value)
    print(json.dumps(value, sort_keys=True), flush=True)


def inspect_run(args, plan, support, ownership):
    out = args.out
    context = json.loads((out / 'bootstrap-context.json').read_text())
    if context['hostname'] != socket.gethostname() or args.hostname != socket.gethostname():
        raise ValueError('Node differs')
    boot = support.boot_id()
    if context['boot'] != boot:
        raise ValueError('Boot differs from preflight')
    if os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0):
        raise ValueError('Guardian session differs')
    ownership.enable_subreaper(); ownership.diagnostic_known = {}
    support.durable(out / 'controller-owner.json', dict(ownership.process(os.getpid()),
                    boot=boot, helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    hostname=args.hostname, mode=args.mode, manifest_sha256=args.manifest_sha256))
    def interrupt(signum, frame):
        raise InterruptedError('Owned node guardian interrupted')
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, interrupt)
    child = None
    code = None
    result = {'kind': 'node_result', 'hostname': args.hostname, 'mode': args.mode,
              'status': 'FAIL'}
    try:
        case = plan['helpers'][args.mode]
        helper_verified(case)
        if (out / 'recovery-stop').exists():
            raise InterruptedError('Recovery stop prevents late queries')
        helper_out = out / 'helper'
        argv = [plan['python'], str(Path(case['bundle']) / case['entry']),
                '--hostname', args.hostname, '--out', str(helper_out)]
        if args.mode == 'watchdog':
            argv.insert(2, 'inspect-watchdog')
            argv.extend(['--busctl', context['tools']['busctl']['resolved'],
                         '--busctl-sha256', plan['tools']['busctl']['sha256']])
        else:
            argv.extend(['--systemctl', context['tools']['systemctl']['resolved'],
                         '--systemctl-sha256', plan['tools']['systemctl']['sha256']])
        # Helper itself owns a new session; no shell/setsid wrapper is needed.
        def discarded(raw):
            with (out / 'helper-output-hashes.jsonl').open('a') as stream:
                stream.write(json.dumps(schema.hashed(raw)) + '\n'); stream.flush(); os.fsync(stream.fileno())
        child = support.Owned(argv, {'PATH': '/run/current-system/sw/bin', 'LC_ALL': 'C'},
                              out, 'helper', ownership, discarded)
        deadline = time.monotonic() + 90
        while (code := child.peek()) is None:
            if time.monotonic() >= deadline:
                raise TimeoutError('Metadata helper deadline')
            if (out / 'recovery-stop').exists():
                raise InterruptedError('Recovery stop observed')
            time.sleep(.025)
        child.close(); child = None
        data = schema.validate(json.loads((helper_out / 'result.json').read_text()))
        result['data'] = data
        result['child_exit'] = code
        result['status'] = 'PASS' if code == 0 and data.get('status') == 'PASS' else 'FAIL'
    except BaseException as exc:
        result['error_type'] = schema.error(exc)
    finally:
        for s in (signal.SIGTERM, signal.SIGINT):
            signal.signal(s, signal.SIG_IGN)
        try:
            if child is not None:
                child.close()
            cleanup = support.aggregate_cleanup(ownership)
            support.durable(out / 'node-owned-cleanup.json', cleanup)
            result['cleanup'] = cleanup
        except BaseException as exc:
            result['status'] = 'FAIL'; result['cleanup_error_type'] = schema.error(exc)
        result['boot_after'] = support.boot_id()
        schema.validate(result); support.durable(out / 'node-result.json', result)
        emit(result)
    return 0 if result['status'] == 'PASS' else 1


def stop(args, support, ownership):
    # This sentinel prevents a delayed SSH/bootstrap from starting new helpers.
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'recovery-stop').open('a') as stream:
        stream.flush(); os.fsync(stream.fileno())
    fd = os.open(args.out, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    current_boot = support.boot_id()
    rows, known = [], {}
    controller = None
    old_boot = False
    for name in ('bootstrap-owner.json', 'controller-owner.json'):
        path = args.out / name
        if path.exists():
            item = json.loads(path.read_text())
            old_boot |= item['boot'] != current_boot
            if item['boot'] == current_boot:
                if item['manifest_sha256'] != args.manifest_sha256:
                    raise ValueError('Ownership manifest differs')
                row = schema.identity({k: item[k] for k in ('pid', 'state', 'ppid', 'pgid', 'session', 'birth')})
                if row['pid'] <= 1:
                    raise ValueError('Cannot own PID1')
                rows.append(row); known[row['pid']] = row['birth']
                if name == 'controller-owner.json':
                    controller = row
    helper_owner = args.out / 'helper-owner.json'
    if helper_owner.exists() and rows:
        row = json.loads(helper_owner.read_text())
        known[row['pid']] = row['birth']
    for path in args.out.glob('*-descendants.json'):
        if not rows:
            break
        for pid, birth in json.loads(path.read_text())['births'].items():
            known[int(pid)] = birth
    if rows:
        for path in (args.out / 'helper').glob('*-owner.json'):
            row = json.loads(path.read_text())
            if 'pid' in row and 'birth' in row:
                known[row['pid']] = row['birth']
        for path in (args.out / 'helper').glob('*-descendants.json'):
            for pid, birth in json.loads(path.read_text())['births'].items():
                known[int(pid)] = birth
    protected = {1}
    for path in (args.out / 'helper').glob('show-*-properties.json'):
        pid = json.loads(path.read_text()).get('MainPID')
        if type(pid) is int and pid > 0:
            protected.add(pid)
    def selected():
        found = {}
        for row in rows:
            found.update(ownership.scan(row['pid'], known, adopt=False))
        if protected & set(found):
            raise ValueError('Serving process cannot be an owned observer')
        return found
    selected()  # Validate the protected PID set before the first signal.
    if controller:
        if controller['pid'] in protected:
            raise ValueError('Serving process cannot be a controller')
        current = ownership.process(controller['pid'])
        if current and current['birth'] == controller['birth']:
            ownership.signal_exact(controller, signal.SIGTERM)
            deadline = time.monotonic() + 40
            while selected() and time.monotonic() < deadline:
                time.sleep(.025)
    # Only exact recorded/current descendants; never a process-name kill.
    for signum, seconds in ((signal.SIGTERM, 1), (signal.SIGKILL, 10)):
        for row in selected().values():
            if row['pid'] <= 1:
                raise ValueError('Cannot signal PID1')
            ownership.signal_exact(row, signum)
        deadline = time.monotonic() + seconds
        while selected() and time.monotonic() < deadline:
            time.sleep(.025)
    remaining = list(selected().values())
    result = {'kind': 'node_cleanup', 'hostname': args.hostname, 'mode': args.mode,
              'current_boot': current_boot, 'status': 'PASS' if not remaining else 'FAIL',
              'remaining_owned_descendants': remaining,
              'exact_boot_birth_only': True, 'model_signals': False,
              'previous_boot_receipts_ignored': old_boot}
    support.durable(args.out / 'recovery-cleanup.json', result); emit(result)
    return 0 if result['status'] == 'PASS' else 1


def main():
    class QuietParser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError('Invalid fixed CLI shape')
    p = QuietParser(description=__doc__)
    p.add_argument('action', choices=('run', 'stop'))
    p.add_argument('--mode', choices=('service', 'watchdog'), required=True)
    p.add_argument('--hostname', choices=('strix-1', 'strix-2', 'strix-3', 'strix-4'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    args = p.parse_args()
    plan = verified(args.bundle, args.manifest_sha256)
    if args.out != Path(plan['node_out']) / args.hostname / args.mode:
        raise ValueError('Output path differs from fixed plan')
    if args.mode == 'watchdog' and args.hostname not in ('strix-1', 'strix-4'):
        raise ValueError('Watchdog node outside scope')
    support = load('metadata_node_support', HERE / 'owned-query.py')
    ownership = load('metadata_node_ownership', HERE / 'owned-process.py')
    if args.action == 'stop':
        return stop(args, support, ownership)
    return inspect_run(args, plan, support, ownership)


if __name__ == '__main__':
    try:
        code = main()
    except BaseException as exc:
        # Refuse raw tracebacks/error messages on the node before SSH transport.
        host = socket.gethostname()
        if host not in ('strix-1', 'strix-2', 'strix-3', 'strix-4'):
            host = 'UNKNOWN'
        mode = 'watchdog' if '--mode' in sys.argv and sys.argv[sys.argv.index('--mode') + 1:][:1] == ['watchdog'] else 'service'
        emit({'kind': 'node_cleanup' if 'stop' in sys.argv[1:2] else 'node_result',
              'hostname': host, 'mode': mode, 'status': 'FAIL', 'error_type': schema.error(exc)})
        code = 1
    raise SystemExit(code)
