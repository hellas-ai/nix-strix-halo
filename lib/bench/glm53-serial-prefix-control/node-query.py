#!/usr/bin/env python3
"""Finite node-side query guardian and exact boot/birth cleanup. No actions on import."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time
import wire

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec); spec.loader.exec_module(obj); return obj


def verified(bundle, expected):
    raw = (bundle / 'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('NODE_MANIFEST_PIN')
    manifest = json.loads(raw)
    for name, sha in manifest['files'].items():
        path = bundle / name
        if path.is_symlink() or not path.resolve().is_relative_to(bundle.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError('NODE_SOURCE_PIN')
    interpreter = manifest['interpreters']['remote_python']
    if hashlib.sha256(Path(interpreter['path']).read_bytes()).hexdigest() != interpreter['sha256']:
        raise ValueError('NODE_INTERPRETER_PIN')
    return manifest


def boot(): return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def guarded_output(out, manifest_sha):
    if not __import__('re').fullmatch('[0-9a-f]{64}', manifest_sha): raise ValueError('NODE_MANIFEST_SHA_SHAPE')
    root = Path('/run/glm53-serial-prefix') / manifest_sha[:12]
    if not out.is_absolute() or '..' in out.parts or any(p.is_symlink() for p in (out, *out.parents)):
        raise ValueError('NODE_OUTPUT_PATH_REFUSED')
    if not out.resolve().is_relative_to(root.resolve()) or out.resolve() == root.resolve():
        raise ValueError('NODE_OUTPUT_SCOPE')
    return out


def stop(out, expected, ownership, support):
    out.mkdir(parents=True, exist_ok=True)
    # Late queued SSH must observe this durable stop before launching its query.
    with (out / 'recovery-stop').open('a') as stream:
        stream.flush(); os.fsync(stream.fileno())
    fd = os.open(out, os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
    current_boot = boot(); known = {}; controllers = []
    for path in out.glob('*-owner.json'):
        row = json.loads(path.read_text())
        if row['boot'] != current_boot:
            continue
        if path.name == 'controller-owner.json' and row['manifest_sha256'] != expected:
            raise ValueError('CLEANUP_MANIFEST_PIN')
        identity = wire.identity({k: row[k] for k in ('pid', 'state', 'ppid', 'pgid', 'session', 'birth', 'boot')})
        known[identity['pid']] = identity['birth']; controllers.append(identity)
    if controllers:
        for path in out.glob('*-descendants.json'):
            known.update({int(p): b for p, b in json.loads(path.read_text())['births'].items()})
    def selected():
        rows = {}
        for controller in controllers:
            rows.update(ownership.scan(controller['pid'], known, adopt=False))
        if any(r['pid'] <= 1 or r['boot'] != current_boot for r in rows.values()):
            raise ValueError('CLEANUP_IDENTITY')
        return {p: r for p, r in rows.items() if r['state'] != 'Z'}
    for sig, seconds in ((signal.SIGTERM, 2), (signal.SIGKILL, 10)):
        for row in selected().values(): ownership.signal_exact(row, sig)
        end = time.monotonic() + seconds
        while selected() and time.monotonic() < end: time.sleep(.025)
    result = {'status': 'PASS' if not selected() else 'FAIL', 'remaining_owned_descendants': list(selected().values()),
        'exact_boot_birth_only': True, 'model_signals': False, 'anchor_reservation_claim': 'NOT_ASSERTED'}
    support.durable(out / 'recovery-cleanup.json', result)
    print(json.dumps({'cleanup': result}, sort_keys=True), flush=True)
    return 0 if result['status'] == 'PASS' else 1


def run(args, manifest, support, ownership):
    context = json.loads(args.context.read_text())
    if args.kind == 'snapshot' and context['boot'] is None:
        # The first read-only snapshot establishes this boot; later queries
        # require that exact previously observed boot. No command has run yet.
        context['boot'] = boot()
    if socket.gethostname() != context['host'] or boot() != context['boot']:
        raise ValueError('NODE_BOOT_OR_HOST_CHANGED')
    if os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0):
        raise ValueError('NODE_SESSION_REQUIRED')
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    if (out / 'recovery-stop').exists(): raise InterruptedError('NODE_STOP_PREVENTS_QUERY')
    ownership.enable_subreaper(); ownership.diagnostic_known = {}
    support.durable(out / 'controller-owner.json', dict(ownership.process(os.getpid()), manifest_sha256=args.manifest_sha256,
        query_sha256=args.query_sha256, parent_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    child = None; safe = []; errors = []; status = 'FAIL'; processed_bytes = [0]; unknown = [0]
    def interrupted(signum, frame): raise InterruptedError('NODE_QUERY_INTERRUPTED')
    for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, interrupted)
    try:
        if hashlib.sha256(args.query.read_bytes()).hexdigest() != args.query_sha256:
            raise ValueError('QUERY_SOURCE_PIN')
        checker = load('node_serial_checker', args.bundle / 'checker.py')
        def receive(raw):
            row = wire.frame(raw, args.kind, context, checker)
            processed_bytes[0] += len(raw)
            if len(safe) >= 20001 or processed_bytes[0] > 128 * 1024 * 1024:
                errors.append('QUERY_OUTPUT_BOUND_EXCEEDED'); return
            if row.get('kind') == 'redacted':
                errors.append('INVALID_QUERY_FRAME'); unknown[0] += 1
                if unknown[0] > 1024: return
            with (out / 'query-output.jsonl').open('a') as stream:
                stream.write(json.dumps(row, sort_keys=True) + '\n'); stream.flush(); os.fsync(stream.fileno())
            if row.get('kind') != 'redacted': safe.append(row)
        if (out / 'recovery-stop').exists(): raise InterruptedError('NODE_STOP_BEFORE_EXEC_GATE')
        child = support.Owned([manifest['binding']['remote_python'], str(args.query)],
            {'PATH': '/run/current-system/sw/bin', 'LC_ALL': 'C'}, out, 'query', ownership, receive)
        end = time.monotonic() + args.seconds
        while (code := child.peek()) is None:
            if time.monotonic() >= end or (out / 'recovery-stop').exists():
                raise TimeoutError('NODE_QUERY_DEADLINE_OR_STOP')
            time.sleep(.025)
        child.close(); child = None
        if code != 0 or errors or not safe or boot() != context['boot']:
            raise ValueError('NODE_QUERY_RESULT')
        for row in safe: print(json.dumps(row, sort_keys=True), flush=True)
        status = 'PASS'
    except BaseException as error:
        support.durable(out / 'query-error.json', {'error_type': type(error).__name__,
                         'error_sha256': hashlib.sha256(str(error).encode()).hexdigest()})
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, signal.SIG_IGN)
        try:
            if child is not None: child.close()
            support.durable(out / 'node-owned-cleanup.json', support.aggregate_cleanup(ownership))
        except BaseException as error:
            status = 'FAIL'; support.durable(out / 'cleanup-error.json', {'error_type': type(error).__name__})
        support.durable(out / 'node-result.json', {'status': status, 'boot_after': boot(), 'raw_output_persisted': False})
    return 0 if status == 'PASS' else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('run', 'stop'))
    p.add_argument('--bundle', required=True, type=Path); p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--query', type=Path); p.add_argument('--query-sha256'); p.add_argument('--context', type=Path)
    p.add_argument('--kind', choices=('snapshot', 'configuration', 'mapping', 'flags', 'sources', 'trace'))
    p.add_argument('--seconds', type=float, default=20)
    args = p.parse_args(); args.out = guarded_output(args.out, args.manifest_sha256)
    manifest = verified(args.bundle, args.manifest_sha256)
    support = load('node_query_owned', HERE / 'owned.py'); ownership = load('node_query_identity', HERE / 'ownership.py')
    if args.action == 'stop': return stop(args.out, args.manifest_sha256, ownership, support)
    if not 0 < args.seconds <= 120: raise ValueError('NODE_QUERY_BOUND')
    return run(args, manifest, support, ownership)


if __name__ == '__main__':
    try: result = main()
    except BaseException as error:
        # No traceback/arguments/environment can cross SSH on a preflight error.
        print(json.dumps({'kind': 'redacted_failure', 'error_type': type(error).__name__,
            'error_sha256': hashlib.sha256(str(error).encode()).hexdigest()}), flush=True); result = 1
    raise SystemExit(result)
