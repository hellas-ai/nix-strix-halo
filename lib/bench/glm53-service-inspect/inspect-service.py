#!/usr/bin/env python3
"""Prospective read-only node-local production service inspection; no live use yet."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import signal
import socket
import stat
import time
from pathlib import Path

HERE = Path(__file__).parent
UNIT = 'glm53-serve.service'
ACTIVE = ('active', 'reloading', 'inactive', 'failed', 'activating',
          'deactivating', 'maintenance', 'refreshing')
SUB = ('dead', 'condition', 'start-pre', 'start', 'start-post', 'running', 'exited',
       'refresh-extensions', 'refresh-credentials', 'reload', 'reload-signal',
       'reload-notify', 'reload-post', 'stop', 'stop-watchdog', 'stop-sigterm',
       'stop-sigkill', 'stop-post', 'final-watchdog', 'final-sigterm', 'final-sigkill',
       'failed', 'dead-before-auto-restart', 'failed-before-auto-restart',
       'dead-resources-pinned', 'auto-restart', 'auto-restart-queued', 'cleaning', 'mounting')
ROOTS = tuple(Path(p) / (UNIT + '.d') for p in
              ('/run/systemd/system', '/etc/systemd/system', '/usr/local/lib/systemd/system', '/usr/lib/systemd/system',
               '/etc/systemd/system.control', '/run/systemd/system.control', '/run/systemd/transient',
               '/run/systemd/generator.early', '/run/systemd/generator', '/run/systemd/generator.late',
               '/etc/systemd/system.attached', '/run/systemd/system.attached'))
EXPECTED = tuple(ROOTS[0] / name for name in ('50-path.conf', '99-glm53.conf'))
KEYS = {'ActiveState', 'SubState', 'MainPID', 'NRestarts', 'DropInPaths'}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def allowed_path(value):
    path = Path(value)
    return (path.parent in ROOTS and
            re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,250}\.conf', path.name) is not None)


def parse_show(raw):
    result = {}
    for line in raw.decode('utf-8').splitlines():
        key, separator, value = line.partition('=')
        if not separator or key not in KEYS or key in result:
            raise ValueError('Unexpected service property shape')
        result[key] = value
    if set(result) != KEYS or result['ActiveState'] not in ACTIVE or result['SubState'] not in SUB:
        raise ValueError('Unexpected service states')
    for key in ('MainPID', 'NRestarts'):
        value = result[key]
        if not re.fullmatch('[0-9]{1,10}', value) or int(value) >= (1 << 32):
            raise ValueError('Unexpected unsigned service property')
        result[key] = int(value)
    paths = result['DropInPaths'].split()
    if len(paths) > 64 or len(paths) != len(set(paths)) or not all(allowed_path(p) for p in paths):
        raise ValueError('Unapproved drop-in path')
    result['DropInPaths'] = sorted(paths)
    return result


def query_show(args, ownership, support, ordinal):
    chunks, length = [], [0]
    def receive(raw):
        length[0] += len(raw)
        if length[0] <= support.MAX_LINE:
            chunks.append(raw)
    argv = [str(args.systemctl), '--no-pager', '--all', 'show', UNIT]
    for key in sorted(KEYS):
        argv.append('--property=' + key)
    child = support.Owned(argv, {'PATH': '/run/current-system/sw/bin', 'LC_ALL': 'C'},
                          args.out, 'show-' + str(ordinal), ownership, receive)
    try:
        deadline = time.monotonic() + 5
        while child.peek() is None:
            if time.monotonic() >= deadline:
                raise TimeoutError('Service property query deadline')
            time.sleep(.01)
        code = child.peek()
        for thread in child.threads:
            thread.join(timeout=.2)
        raw = b''.join(chunks)
        support.durable(args.out / f'show-{ordinal}-response-hash.json',
                        {'sha256': support.digest(raw), 'retained_bytes': len(raw),
                         'bytes': length[0], 'child_exit': code})
        if code != 0 or length[0] > support.MAX_LINE:
            raise ValueError('Service property query failed')
        result = parse_show(raw)
        support.durable(args.out / f'show-{ordinal}-properties.json', result)
        return result
    finally:
        child.close()


def inventory(before, after):
    loaded = set(before['DropInPaths']) | set(after['DropInPaths'])
    paths = loaded | {str(p) for root in ROOTS for p in root.glob('*.conf')}
    if len(paths) > 64 or not all(allowed_path(p) for p in paths):
        raise ValueError('Unapproved inventory paths')
    rows = []
    for value in sorted(paths):
        path = Path(value)
        resolved = path.resolve(strict=True)
        if resolved != path and not str(resolved).startswith('/nix/store/'):
            raise ValueError('Unapproved drop-in symlink destination')
        info = resolved.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 262144:
            raise ValueError('Unapproved drop-in file shape')
        raw = resolved.read_bytes()
        if len(raw) > 262144:
            raise ValueError('Drop-in changed size')
        rows.append({'path': value, 'sha256': hashlib.sha256(raw).hexdigest(),
                     'loaded_before': value in before['DropInPaths'],
                     'loaded_after': value in after['DropInPaths']})
    return {'files': rows, 'runtime_50_99': [{'path': str(p), 'exists': p.exists()} for p in EXPECTED]}


def inspect(args, ownership, support):
    boot_before = support.boot_id()
    before = query_show(args, ownership, support, 1)
    pid = before['MainPID']
    fd = None
    first = None
    try:
        if pid > 0:
            try:
                fd = os.pidfd_open(pid)
                first = ownership.process(pid)
            except ProcessLookupError:
                pass
        after = query_show(args, ownership, support, 2)
        last = ownership.process(pid) if pid > 0 else None
        boot_after = support.boot_id()
        stable = (pid > 0 and before['MainPID'] == after['MainPID'] and
                  boot_before == boot_after and first is not None and last is not None and
                  first['birth'] == last['birth'] and first['state'] != 'Z' and last['state'] != 'Z')
        identity = {'status': 'STABLE_DURING_INSPECTION' if stable else
                    ('NOT_RUNNING' if pid == 0 and after['MainPID'] == 0 else 'UNPROVABLE'),
                    'pid': pid, 'birth': first['birth'] if stable else None}
        return {'kind': 'current_service_snapshot', 'unit': UNIT, 'hostname': args.hostname,
                'boot_before': boot_before, 'boot_after': boot_after,
                'same_boot': boot_before == boot_after, 'before': before, 'after': after,
                'service_properties_unchanged': before == after, 'main_identity': identity,
                'dropins': inventory(before, after), 'production_API_health_proven': False}
    finally:
        if fd is not None:
            os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--hostname', required=True, choices=('strix-1', 'strix-2', 'strix-3', 'strix-4'))
    parser.add_argument('--systemctl', required=True, type=Path)
    parser.add_argument('--systemctl-sha256', required=True)
    args = parser.parse_args()
    if (not args.out.is_absolute() or not args.systemctl.is_absolute() or
            not re.fullmatch('[0-9a-f]{64}', args.systemctl_sha256) or
            hashlib.sha256(args.systemctl.read_bytes()).hexdigest() != args.systemctl_sha256):
        raise ValueError('Invalid pinned service inspector arguments')
    if socket.gethostname() != args.hostname or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0):
        raise RuntimeError('Inspector needs the selected node and its own session')
    args.out.mkdir(mode=0o700)
    support = module('service_inspection_support', HERE / 'owned-query.py')
    ownership = module('service_inspection_ownership', HERE / 'owned-process.py')
    ownership.enable_subreaper(); ownership.diagnostic_known = {}
    support.durable(args.out / 'controller-owner.json', dict(ownership.process(os.getpid()),
        hostname=args.hostname, boot_before=support.boot_id(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        systemctl_sha256=args.systemctl_sha256, no_raw_storage_or_transport=True))
    def interrupted(signum, frame):
        raise InterruptedError('Owned inspection interrupted')
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupted)
    result = {'status': 'FAIL', 'unit': UNIT, 'hostname': args.hostname}
    try:
        result['snapshot'] = inspect(args, ownership, support)
        result['status'] = 'PASS'
    except BaseException as error:
        result['error_type'] = type(error).__name__
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, signal.SIG_IGN)
        try:
            support.durable(args.out / 'all-owned-cleanup.json', support.aggregate_cleanup(ownership))
        except BaseException as error:
            result['status'] = 'FAIL'; result['cleanup_error_type'] = type(error).__name__
        result['boot_after'] = support.boot_id()
        support.durable(args.out / 'result.json', result)
    print(json.dumps(result, sort_keys=True))
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
