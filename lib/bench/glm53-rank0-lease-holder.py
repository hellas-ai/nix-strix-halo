#!/usr/bin/env python3
"""Local source checks by default; root-only continuous EX lease across approval.

Only --hold-lease executes the separately reviewed controller. This wrapper
never creates user authorization or an approval packet and never unlocks an
inherited open description. Children are the only identities seeded for cleanup.
"""
import argparse
import ast
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import time
import uuid

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
B = G / 'codex/serial-prefix-control-arm-v3'
MANIFEST = '1d61ecc25d69ee5c81f2c329c0e8f87c944a54da7d0ec35d8bad3e6a06be7549'
PINS = {'src/owned.py': 'da659f581e66a7646e03cb014e5328d0544cb66dc5d1ec359245d74a256cd9a7',
    'src/ownership.py': '8ce2e63d83d0681d2214a6c2ead9f10c3ecfb9ef72dfa029beeb9b75c9257da4',
    'src/transport.py': 'caf25feccace2e40a0acd9061893d325e8342bcf04e3b8e39bbfd4a7fe7b5c25'}
HEX = re.compile('[0-9a-f]{64}\\Z')
DECISION_SCHEMA = 'GLM53_RANK0_LEASE_DECISION_V1'
PREFLIGHT_SECONDS, EXECUTE_SECONDS, WAIT_SECONDS = 700, 2200, 3600


def need(value, code):
    if not value: raise ValueError(code)


def digest(raw): return hashlib.sha256(raw).hexdigest()
def sha(path): return digest(Path(path).read_bytes())
def read(path): return json.loads(Path(path).read_bytes())


def stable(path, maximum=131072):
    """Read one local, same-UID, non-shared-write file without following links."""
    path = Path(path)
    need(path.is_absolute() and '..' not in path.parts
        and not any(p.is_symlink() for p in (path, *path.parents)), 'LOCAL_FILE_PATH')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_uid == os.getuid() and before.st_nlink == 1
            and not before.st_mode & (stat.S_IWGRP | stat.S_IWOTH) and before.st_size <= maximum,
            'LOCAL_FILE_TYPE_OWNER_OR_BOUND')
        with os.fdopen(fd, 'rb', closefd=False) as stream: raw = stream.read(maximum + 1)
        after = os.fstat(fd); current = path.stat(follow_symlinks=False)
        fields = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        need(len(raw) <= maximum and fields(before) == fields(after) == fields(current), 'LOCAL_FILE_CHANGED')
        return raw
    finally: os.close(fd)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def source_plan(args):
    need(HEX.fullmatch(args.controller_sha256 or '') is not None, 'FINAL_CONTROLLER_SHA_REQUIRED')
    need(sha(B / 'manifest.json') == MANIFEST, 'B3_MANIFEST_PIN')
    manifest = read(B / 'manifest.json')
    for name, pin in PINS.items(): need(manifest['files'][name] == pin and sha(B / name) == pin, 'B3_SUPPORT_PIN')
    need(digest(stable(args.controller, 1048576)) == args.controller_sha256, 'CONTROLLER_SOURCE_PIN')
    need(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,79}', args.label or '') is not None, 'SAFE_FRESH_LABEL')
    need(type(args.approval_wait_seconds) is int and 1 <= args.approval_wait_seconds <= WAIT_SECONDS, 'WAIT_BOUND')
    paths = {'holder': G / 'runs' / ('codex-rank0-lease-' + args.label),
        'preflight': G / 'runs' / ('codex-rank0-preflight-' + args.label),
        'approved': G / 'runs' / ('codex-rank0-approved-' + args.label)}
    for path in paths.values():
        need(not path.exists() and not any(p.is_symlink() for p in (path, *path.parents)), 'THREE_FRESH_NAMESPACES_REQUIRED')
    return {'schema': 'GLM53_RANK0_LEASE_HOLDER_V1', 'status': 'LOCAL_SOURCE_CHECKS_ONLY',
        'wrapper_source_sha256': sha(__file__), 'controller_path': str(args.controller),
        'controller_source_sha256': args.controller_sha256, 'support_manifest_sha256': MANIFEST,
        'support_pins': PINS, 'local_python': manifest['interpreters']['local_python'],
        'namespaces': {k: str(p) for k, p in paths.items()}, 'approval_wait_seconds': args.approval_wait_seconds,
        'preflight_seconds': PREFLIGHT_SECONDS, 'execute_seconds': EXECUTE_SECONDS,
        'live_actions_performed': False, 'authorization_created': False, 'fleet_exclusive': False}


def support():
    S = load('holder_frozen_owned', B / 'src/owned.py')
    O = load('holder_frozen_identity', B / 'src/ownership.py')
    O.diagnostic_known = {}  # Dedicated supervisor: only Owned children populate this ledger.
    # Execute exactly the pinned lease function, avoiding unrelated adapter imports.
    tree = ast.parse((B / 'src/transport.py').read_text())
    node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'lease')
    namespace = {'Path': Path, 'os': os, 'fcntl': fcntl, 'check': need}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'B3.transport.lease', 'exec'), namespace)
    return S, O, namespace['lease']


def tree_pins(directory):
    need(directory.is_dir() and not directory.is_symlink(), 'PREFLIGHT_DIRECTORY')
    paths = list(directory.rglob('*')); need(len(paths) <= 4096 and all(not p.is_symlink() for p in paths), 'PREFLIGHT_TREE_BOUND')
    return {str(p.relative_to(directory)): sha(p) for p in paths if p.is_file()}


def preflight_proof(directory, controller_sha):
    value, result = read(directory / 'preflight.json'), read(directory / 'result.json')
    need(value['status'] == 'PASS_READONLY_PREFLIGHT' and result['status'] == 'PASS_PREFLIGHT_AND_OWNED_CLOSURE'
        and value['controller_source_sha256'] == result['controller_source_sha256'] == controller_sha
        and sha(directory / 'source.py') == controller_sha and result['mode'] == 'preflight'
        and result['failures'] == [] and result['checks'] and all(v is True for v in result['checks'].values()),
        'SUCCESSFUL_SOURCE_BOUND_PREFLIGHT_REQUIRED')
    cleanup = read(directory / 'cleanup.json')
    need(cleanup['remote_errors'] == [] and cleanup['local']['status'] == 'PASS'
        and cleanup['local']['remaining_owned_descendants'] == [], 'CONTROLLER_PREFLIGHT_OWNED_ZERO')
    return {'preflight_path': str(directory / 'preflight.json'), 'preflight_sha256': sha(directory / 'preflight.json'),
        'preflight_result_sha256': sha(directory / 'result.json'), 'preflight_files': tree_pins(directory)}


def decision(path, announcement):
    raw = stable(path); value = json.loads(raw)
    common = {'schema', 'decision', 'lease_id', 'wrapper_source_sha256', 'controller_source_sha256',
        'preflight_sha256', 'preflight_result_sha256'}
    extra = {'approval_path', 'approval_sha256', 'authorization_receipt_path', 'authorization_receipt_sha256'}
    need(type(value) is dict and value.get('decision') in ('APPROVE', 'DECLINE', 'CANCEL')
        and set(value) == (common | extra if value['decision'] == 'APPROVE' else common)
        and value['schema'] == DECISION_SCHEMA, 'EXPLICIT_TYPED_DECISION_REQUIRED')
    for key in common - {'schema', 'decision'}: need(value[key] == announcement[key], 'DECISION_SOURCE_PREFLIGHT_OR_LEASE_MISMATCH')
    if value['decision'] == 'APPROVE':
        need(all(type(value[k]) is str and HEX.fullmatch(value[k]) for k in
            ('approval_sha256', 'authorization_receipt_sha256')), 'APPROVAL_HASH_REQUIRED')
        approval_raw = stable(value['approval_path']); authorization = stable(value['authorization_receipt_path'])
        need(digest(approval_raw) == value['approval_sha256']
            and digest(authorization) == value['authorization_receipt_sha256'], 'ROOT_APPROVAL_OR_AUTHORIZATION_PIN')
        packet = json.loads(approval_raw)
        need(type(packet) is dict and set(packet) == {'schema', 'approved', 'reboot_hosts', 'controller_source_sha256',
            'preflight_path', 'preflight_sha256', 'authorization_receipt_sha256'}
            and packet['schema'] == 'GLM53_RANK0_REBOOT_APPROVAL_V1' and packet['approved'] is True
            and packet['reboot_hosts'] == ['strix-3'] and packet['controller_source_sha256'] == announcement['controller_source_sha256']
            and packet['preflight_path'] == announcement['preflight_path'] and packet['preflight_sha256'] == announcement['preflight_sha256']
            and packet['authorization_receipt_sha256'] == value['authorization_receipt_sha256'], 'EXACT_ROOT_ONE_HOST_APPROVAL')
        return value, digest(raw), approval_raw
    return value, digest(raw), None


def owned_zero(directory, S, O):
    owners = {p.name.removesuffix('-owner.json') for p in directory.glob('*-owner.json')}
    cleanups = {p.name.removesuffix('-cleanup.json') for p in directory.glob('*-cleanup.json')}
    need(owners == cleanups, 'OWNED_LEDGER_BIJECTION')
    for name in owners:
        owner = read(directory / (name + '-owner.json'))
        need(type(owner['pid']) is int and owner['pid'] > 0 and type(owner['birth']) is int and owner['birth'] > 0
            and owner['pgid'] == owner['session'] == owner['pid']
            and HEX.fullmatch(owner['argv_sha256']) is not None
            and owner['exec_gate'] == 'Command cannot execute before fsynced ownership receipt', 'OWNED_EXEC_GATED_IDENTITY')
        cert = read(directory / (name + '-cleanup.json'))
        need(cert['status'] == 'PASS' and cert['remaining_owned_descendants'] == []
            and cert['leader_reserved_until_cleanup'] is True, 'OWNED_CHILD_CLOSURE')
    aggregate = S.aggregate_cleanup(O)
    need(aggregate['status'] == 'PASS' and aggregate['remaining_owned_descendants'] == [], 'AGGREGATE_OWNED_ZERO')
    return {'individual_children': sorted(owners), 'owner_cleanup_bijection': True, 'aggregate': aggregate}


class Cancelled(Exception): pass


def hold(args):
    plan = source_plan(args); S, O, lease = support()
    need(sha(sys.executable) == plan['local_python']['sha256'], 'PINNED_LOCAL_INTERPRETER_REQUIRED')
    paths = {k: Path(v) for k, v in plan['namespaces'].items()}; out = paths['holder']; lock = G / 'cluster.lock'
    fd = os.dup(args.lock_fd) if args.lock_fd is not None else os.open(lock, os.O_RDWR | os.O_NOFOLLOW)
    # Duplicate inherits an already EX description; owned-open acquires EX once.
    try:
        if args.lock_fd is None: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial = lease(fd, lock)
    except BaseException: os.close(fd); raise
    root_identity = None; lease_id = str(uuid.uuid4())
    status = 'HOLDER_ERROR'; failure = None; cleanup = None; child = None
    saved_signals = {}
    try:
        O.enable_subreaper(); root_identity = O.process(os.getpid()); need(root_identity is not None, 'ROOT_IDENTITY_REQUIRED')
        saved_signals = {s: signal.signal(s, lambda *_: (_ for _ in ()).throw(Cancelled())) for s in (signal.SIGTERM, signal.SIGINT)}
        out.mkdir(mode=0o700, parents=True, exist_ok=False); owned = out / 'owned'; owned.mkdir(mode=0o700)
        S.durable(out / 'controller-owner.json', dict(root_identity, source_sha256=plan['wrapper_source_sha256'],
            controller_sha256=args.controller_sha256, lease_id=lease_id, gate='No child executes before this durable root identity'))
        S.durable(out / 'source-plan.json', plan); S.durable(out / 'lease-acquired.json', dict(initial,
            lease_id=lease_id, retained_open_description='One fd retained until owned cleanup; no LOCK_UN', inherited=args.lock_fd is not None))
        controller = out / 'controller-source.py'; raw = stable(args.controller, 1048576)
        need(digest(raw) == args.controller_sha256, 'CONTROLLER_SOURCE_DRIFT')
        with controller.open('xb') as stream: stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        controller.chmod(0o600)

        def gate(stage):
            need(sha(__file__) == plan['wrapper_source_sha256'] and digest(stable(args.controller, 1048576)) == args.controller_sha256
                and sha(controller) == args.controller_sha256, 'SOURCE_DRIFT')
            need(sha(B / 'manifest.json') == MANIFEST and all(sha(B / name) == pin for name, pin in PINS.items()), 'SUPPORT_SOURCE_DRIFT')
            current = O.process(os.getpid())
            need(all(current[k] == root_identity[k] for k in ('pid', 'birth', 'boot')), 'HOLDER_IDENTITY_CHANGED')
            S.durable(out / ('lease-' + stage + '.json'), dict(lease(fd, lock), lease_id=lease_id))

        def run_child(mode, destination, seconds, approval=None):
            nonlocal child
            gate(mode); need(not destination.exists(), 'CONTROLLER_NAMESPACE_CONSUMED')
            argv = [plan['local_python']['path'], '-B', str(controller), '--' + mode,
                '--out', str(destination), '--lock-fd', str(fd)]
            if approval is not None: argv += ['--approval', str(approval), '--approval-sha256', sha(approval)]
            count = [0]
            def filtered(raw):
                count[0] += 1
                if count[0] > 1024: return
                with (owned / (mode + '-output.jsonl')).open('a') as stream:
                    stream.write(json.dumps(S.unknown(raw), sort_keys=True) + '\n'); stream.flush(); os.fsync(stream.fileno())
            child = S.Owned(argv, None, owned, mode, O, filtered, inherited_fds=(fd,))
            code = None
            try:
                end = time.monotonic() + seconds
                while (code := child.peek()) is None:
                    need(time.monotonic() < end, 'OWNED_CONTROLLER_DEADLINE'); time.sleep(.05)
            finally:
                closing, child = child, None
                closing.close()
            need(code == 0, 'CONTROLLER_EXIT_NONZERO')

        run_child('preflight', paths['preflight'], PREFLIGHT_SECONDS)
        proof = preflight_proof(paths['preflight'], args.controller_sha256)
        need(not (out / 'decision.json').exists(), 'DECISION_PRECEDES_COMPLETED_PREFLIGHT')
        announcement = {'schema': 'GLM53_RANK0_LEASE_PENDING_V1', 'status': 'PENDING_EXPLICIT_USER_DECISION',
            'lease_id': lease_id, 'wrapper_source_sha256': plan['wrapper_source_sha256'],
            'controller_source_sha256': args.controller_sha256, **proof,
            'decision_path': str(out / 'decision.json'), 'approval_wait_seconds': args.approval_wait_seconds,
            'reboot_hosts': ['strix-3'], 'authorization_created': False, 'filesystem_UID': os.getuid(),
            'filesystem_UID_is_not_user_or_agent_identity': True}
        gate('waiting'); S.durable(out / 'pending-decision.json', announcement)
        print(json.dumps({k: v for k, v in announcement.items() if k != 'preflight_files'}, sort_keys=True), flush=True)
        end = time.monotonic() + args.approval_wait_seconds
        while True:
            if time.monotonic() >= end: status = 'APPROVAL_TIMEOUT'; break
            if (out / 'decision.json').exists():
                value, decision_sha, approval_raw = decision(out / 'decision.json', announcement)
                need(tree_pins(paths['preflight']) == proof['preflight_files'], 'ORIGINAL_PREFLIGHT_CHANGED')
                gate('decision'); S.durable(out / 'decision-binding.json', {'decision_sha256': decision_sha,
                    'decision': value, 'filesystem_UID': os.getuid(), 'user_identity_verified_by_wrapper': False})
                if value['decision'] != 'APPROVE': status = 'USER_' + value['decision']; break
                packet = out / 'root-approval-pinned.json'
                with packet.open('xb') as stream: stream.write(approval_raw); stream.flush(); os.fsync(stream.fileno())
                packet.chmod(0o600)
                run_child('execute-approved', paths['approved'], EXECUTE_SECONDS, packet)
                result = read(paths['approved'] / 'result.json')
                need(result['status'] == 'PASS_SINGLE_RANK0_REBOOT_RECOVERY'
                    and result['controller_source_sha256'] == args.controller_sha256, 'APPROVED_CONTROLLER_RESULT')
                status = 'APPROVED_CONTROLLER_COMPLETED'; break
            time.sleep(.25)
    except Cancelled: status = 'LOCAL_CANCELLED'
    except BaseException as error:
        failure = {'type': type(error).__name__, 'sha256': digest(str(error).encode())}
    finally:
        try:
            if child is not None: child.close(); child = None
            cleanup = owned_zero(out / 'owned', S, O)
            # Same retained FD is attested after actual child and aggregate zero.
            final_lease = lease(fd, lock)
            if out.is_dir(): S.durable(out / 'owned-zero-and-retained-lease.json', dict(cleanup, lease=final_lease, lease_id=lease_id))
        except BaseException as error:
            status = 'HOLDER_CLEANUP_OR_LEASE_FAILED'
            failure = {'type': type(error).__name__, 'sha256': digest(str(error).encode())}
        finally:
            os.close(fd)  # Never LOCK_UN: inherited duplicates share caller ownership.
            for s, handler in saved_signals.items(): signal.signal(s, handler)
    result = {'status': status, 'failure': failure, 'lease_id': lease_id, 'cleanup': cleanup,
        'holder_fd_closed_after_cleanup_attempt': True, 'explicit_unlock_performed': False,
        'approval_or_authorization_created': False, 'foreign_or_service_PID_seeded': False,
        'fleet_exclusive': False, 'numerical_or_performance_qualified': False}
    if out.is_dir(): S.durable(out / 'result.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if failure is None and status in ('APPROVED_CONTROLLER_COMPLETED', 'USER_DECLINE', 'USER_CANCEL', 'APPROVAL_TIMEOUT', 'LOCAL_CANCELLED') else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller', type=Path, required=True); parser.add_argument('--controller-sha256', required=True)
    parser.add_argument('--label', required=True); parser.add_argument('--approval-wait-seconds', type=int, default=WAIT_SECONDS)
    parser.add_argument('--lock-fd', type=int); parser.add_argument('--hold-lease', action='store_true')
    args = parser.parse_args()
    if args.hold_lease: return hold(args)
    print(json.dumps(source_plan(args), sort_keys=True, indent=2)); return 0


if __name__ == '__main__':
    try: raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status': 'HOLDER_PREFLIGHT_ERROR', 'type': type(error).__name__,
            'error_sha256': digest(str(error).encode())}), flush=True); raise SystemExit(1)
