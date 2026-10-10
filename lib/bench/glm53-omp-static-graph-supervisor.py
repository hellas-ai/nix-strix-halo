#!/usr/bin/env python3
"""Local plan by default; --run holds one EX lease through static OMP and cleanup."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
import uuid

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SUPPORT = G / 'codex/serial-prefix-control-v4-supervisor-root-v2.py'
SUPPORT_SHA = 'd6e2f1b7ea907d8c0d1c4c938082ac7dacbbee0151b1db1d35e41a1baa5bbf95'
FIXTURE = G / 'codex/omp-static-graph-fixture-v2'
MANIFEST_SHA = '77cd6ce3844f517f40953a18511c93edf85dbcdade140d757f534df8afed14c3'
PARENT = FIXTURE / 'parent-arm.py'
PARENT_SHA = '0f8e5ebaf6c7a2ca33287a909f744fc764fc5bd8487e6fea6b172218a6e2398c'
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
OUT = G / 'runs/codex-omp-static-graph-v2-supervisor'
LANES = (('0', 'codex-omp-static-graph-v2'),)
SECONDS = 3300


def helper():
    assert hashlib.sha256(SUPPORT.read_bytes()).hexdigest() == SUPPORT_SHA
    spec = importlib.util.spec_from_file_location('adaptive_session_outer_support', SUPPORT)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    return h


def argv(adaptive, label):
    return [PYTHON, '-B', str(PARENT), '--campaign-lock-held', '--adaptive', adaptive, '--label', label]


def plan(h):
    h.need(h.sha(FIXTURE / 'manifest.json') == MANIFEST_SHA, 'STATIC_OMP_MANIFEST_PIN')
    manifest = h.read(FIXTURE / 'manifest.json')
    paths = list(FIXTURE.rglob('*'))
    h.need(manifest['schema'] == 'GLM53_OMP_STATIC_GRAPH_FIXTURE_V1'
           and manifest['status'] == 'LOCAL_FROZEN_NOT_EXECUTED'
           and len(manifest['files']) == 9 and not FIXTURE.is_symlink()
           and not any(p.is_symlink() for p in (*FIXTURE.parents, *paths))
           and {str(p.relative_to(FIXTURE)) for p in paths if p.is_file()}
               == set(manifest['files']) | {'manifest.json'}, 'STATIC_OMP_EXACT_INVENTORY')
    for relative, pin in manifest['files'].items():
        h.need(h.sha(FIXTURE / relative) == pin, 'STATIC_OMP_FROZEN_SOURCE_PIN')
    for key in ('external_dependency_pins', 'installed_source_pins'):
        for path, pin in manifest[key].items():
            h.need(h.sha(path) == pin, 'STATIC_OMP_REUSED_DEPENDENCY_PIN')
    h.need(h.sha(PARENT) == PARENT_SHA, 'REVIEWED_SESSION_PARENT_PIN')
    for relative, pin in h.PINS.items():
        h.need(h.sha(h.B / relative) == pin, 'REUSED_OWNERSHIP_SOURCE_PIN')
    for path in (OUT, *(G / 'runs' / label for _, label in LANES)):
        h.need(not path.exists() and not any(p.is_symlink() for p in (path, *path.parents)), 'FRESH_SESSION_NAMESPACES_REQUIRED')
    return dict(status='LOCAL_PLAN_ONLY', source_sha256=h.sha(__file__), support_sha256=SUPPORT_SHA,
                parent_sha256=PARENT_SHA, fixture=str(FIXTURE), manifest_sha256=MANIFEST_SHA,
                files=manifest['files'], external_dependency_pins=manifest['external_dependency_pins'],
                installed_source_pins=manifest['installed_source_pins'],
                reused_ownership_pins=h.PINS, out=str(OUT),
                lanes=[dict(adaptive=a, label=l, argv=argv(a, l), seconds=SECONDS) for a, l in LANES],
                lease_or_child_opened=False, fleet_exclusive=False)


def run(h):
    initial = plan(h)
    S, O, lease = h.support()
    h.need(h.sha(sys.executable) == h.sha(PYTHON), 'PINNED_LOCAL_PYTHON_REQUIRED')
    lock = G / 'cluster.lock'
    fd = os.open(lock, os.O_RDWR | os.O_NOFOLLOW)
    try:
        h.fcntl.flock(fd, h.fcntl.LOCK_EX | h.fcntl.LOCK_NB)
        first = lease(fd, lock)
    except BaseException:
        os.close(fd)
        raise
    created = False
    child = None
    saved = {}
    failures = []
    completed = []
    cleanup = None
    lease_id = str(uuid.uuid4())
    try:
        h.need(plan(h) == initial, 'PRELAUNCH_SOURCE_OR_NAMESPACE_DRIFT')
        O.enable_subreaper()
        root = O.process(os.getpid())
        h.need(root is not None, 'DEDICATED_OUTER_IDENTITY_REQUIRED')
        def cancelled(*_):
            raise InterruptedError('Session outer interrupted')
        saved = {s: signal.signal(s, cancelled) for s in (signal.SIGTERM, signal.SIGINT)}
        OUT.mkdir(mode=0o700)
        created = True
        owned = OUT / 'owned'
        owned.mkdir(mode=0o700)
        S.durable(OUT / 'controller-owner.json', dict(root, source_sha256=initial['source_sha256'], lease_id=lease_id,
                  gate='No session parent executes before this fsynced outer PID/birth/boot receipt'))
        S.durable(OUT / 'source-plan.json', initial)
        S.durable(OUT / 'lease-acquired.json', dict(first, lease_id=lease_id))
        for adaptive, label in LANES:
            name = 'off-parent' if adaptive == '0' else 'on-parent'
            h.need(h.sha(PARENT) == PARENT_SHA and h.sha(SUPPORT) == SUPPORT_SHA and h.sha(__file__) == initial['source_sha256'], 'LANE_SOURCE_DRIFT')
            h.need(not (G / 'runs' / label).exists(), 'LANE_OUTPUT_ALREADY_EXISTS')
            S.durable(OUT / (name + '-lease.json'), dict(lease(fd, lock), lease_id=lease_id))
            output = dict(bytes=0, lines=0, digest=hashlib.sha256())
            def filtered(raw):
                output['bytes'] += len(raw)
                output['lines'] += 1
                output['digest'].update(raw)
                if output['lines'] <= 1024:
                    with (owned / (name + '-output.jsonl')).open('a') as stream:
                        stream.write(json.dumps(S.unknown(raw), sort_keys=True) + '\n')
                        stream.flush()
                        os.fsync(stream.fileno())
            child = S.Owned(argv(adaptive, label), None, owned, name, O, filtered, inherited_fds=(fd,))
            pid = child.proc.pid
            try:
                deadline = time.monotonic() + SECONDS
                while (code := child.peek()) is None:
                    h.need(time.monotonic() < deadline, 'SESSION_PARENT_3300_SECOND_DEADLINE')
                    time.sleep(.1)
            finally:
                closing, child = child, None
                closing.close()
                S.durable(OUT / (name + '-stdout-summary.json'), dict(bytes=output['bytes'], lines=output['lines'],
                          sha256=output['digest'].hexdigest(), raw_text_persisted=False))
            owner = h.read(owned / (name + '-owner.json'))
            cert = h.read(owned / (name + '-cleanup.json'))
            h.zero(cert)
            h.need(owner['pid'] == pid and owner['ppid'] == root['pid'] and owner['boot'] == root['boot']
                   and cert['leader_reserved_until_cleanup'] is True, 'ACTUAL_LANE_CHILD_CLEANUP_REQUIRED')
            lane = G / 'runs' / label
            inherited = h.read(lane / 'caller-lock.json')
            h.need(inherited['inherited_fd'] == fd and inherited['device'] == first['device'] and inherited['inode'] == first['inode']
                   and inherited['separate_shared_open_blocked'] is True and inherited['same_open_description_exclusive'] is True, 'INHERITED_EX_LEASE_REQUIRED')
            result = h.read(lane / 'parent-result.json')
            h.need(code == result['exit'] == 0 and result['adaptive'] == adaptive and result['failures'] == []
                   and all(v is True for v in result['checks'].values()), 'LANE_COMPLETION_AND_RESTORATION_REQUIRED')
            completed.append(dict(adaptive=adaptive, label=label, exit=code, child_pid=pid,
                             parent_result_sha256=h.sha(lane / 'parent-result.json'),
                             session_sha256=h.sha(lane / 'session-long.json'),
                             owner_sha256=h.sha(owned / (name + '-owner.json')),
                             cleanup_sha256=h.sha(owned / (name + '-cleanup.json'))))
            S.durable(OUT / (name + '-completion.json'), completed[-1])
    except BaseException as error:
        failures.append(dict(phase='lanes', type=type(error).__name__, error_sha256=h.digest(str(error).encode())))
    finally:
        if child is not None:
            try:
                child.close()
            except BaseException as error:
                failures.append(dict(phase='child-close', type=type(error).__name__, error_sha256=h.digest(str(error).encode())))
        try:
            aggregate = S.aggregate_cleanup(O)
            h.zero(aggregate)
            owners = {p.name.removesuffix('-owner.json') for p in (OUT / 'owned').glob('*-owner.json')} if created else set()
            certs = {p.name.removesuffix('-cleanup.json') for p in (OUT / 'owned').glob('*-cleanup.json')} if created else set()
            h.need(owners == certs, 'OUTER_OWNER_CLEANUP_BIJECTION')
            for name in certs:
                h.zero(h.read(OUT / 'owned' / (name + '-cleanup.json')))
            cleanup = dict(aggregate=aggregate, individual_children=sorted(owners), retained_lease=lease(fd, lock), lease_id=lease_id)
            if created:
                S.durable(OUT / 'owned-zero-and-retained-lease.json', cleanup)
        except BaseException as error:
            failures.append(dict(phase='aggregate-or-ledger', type=type(error).__name__, error_sha256=h.digest(str(error).encode())))
        finally:
            os.close(fd)
            for sig, handler in saved.items():
                signal.signal(sig, handler)
    result = dict(status='COMPLETE_STATIC_OMP_GRAPH_SESSION' if not failures and len(completed) == 1 else 'FAILED_STATIC_OMP_GRAPH_SESSION',
                  failures=failures, completed_lanes=completed, cleanup=cleanup,
                  fd_closed_after_cleanup_attempts=True, explicit_unlock_performed=False,
                  numerical_equivalence='UNASSESSED', fleet_exclusive=False)
    if created:
        S.durable(OUT / 'result.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return int(result['status'] != 'COMPLETE_STATIC_OMP_GRAPH_SESSION')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    h = helper()
    if args.run:
        return run(h)
    print(json.dumps(plan(h), indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
