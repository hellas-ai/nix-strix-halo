#!/usr/bin/env python3
"""Existing root OMP outer; one current NSR2 cold prefill, default local plan."""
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
HERE = Path(__file__).resolve().parent
PARENT = HERE / 'parent.py'
PARENT_SHA = None  # root binds the exact fresh parent source after scope bindings
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
LABEL = 'codex-prefill-current-nsr2-v3'
OUT = G / 'runs' / (LABEL+'-supervisor')
LANES = (('0', LABEL),)
SECONDS = 4200


def helper():
    assert hashlib.sha256(SUPPORT.read_bytes()).hexdigest() == SUPPORT_SHA
    spec = importlib.util.spec_from_file_location('adaptive_session_outer_support', SUPPORT)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    return h


def argv(adaptive, label):
    return [PYTHON, '-B', str(PARENT), '--run', '--campaign-lock-held', '--adaptive', adaptive, '--label', label]


def parent():
    if PARENT_SHA is not None:
        assert hashlib.sha256(PARENT.read_bytes()).hexdigest()==PARENT_SHA
    spec=importlib.util.spec_from_file_location('prefill_reviewed_bound_parent',PARENT)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def plan(h):
    p=parent();value=p.local_plan()
    h.need(p.LABEL==LABEL,'MATCHED_FRESH_LABEL')
    for relative,pin in h.PINS.items():
        h.need(h.sha(h.B/relative)==pin,'REUSED_OWNERSHIP_SOURCE_PIN')
    for path in (OUT,G/'runs'/LABEL):
        h.need(not path.exists() and not any(v.is_symlink() for v in (path,*path.parents)),
               'FRESH_SESSION_NAMESPACES_REQUIRED')
    return dict(status='LOCAL_PLAN_ONLY',source_sha256=h.sha(__file__),support_sha256=SUPPORT_SHA,
                parent_sha256=PARENT_SHA,parent_actual_source_sha256=h.sha(PARENT),parent_plan=value,
                root_binding_pending=PARENT_SHA is None or value['binding_pending'],
                reused_ownership_pins=h.PINS,out=str(OUT),
                lanes=[dict(adaptive=a,label=l,argv=argv(a,l),seconds=SECONDS) for a,l in LANES],
                lease_or_child_opened=False,fleet_exclusive=False)



def run(h):
    h.need(PARENT_SHA is not None, 'PREFILL_ROOT_PARENT_PIN_UNBOUND')
    parent().binding()  # Refusal precedes the existing EX open or child.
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
                    h.need(time.monotonic() < deadline, 'PREFILL_PARENT_4200_SECOND_DEADLINE')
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
                   and all(v is True for v in result['checks'].values()), 'LANE_COMPLETION_AND_OWNED_CLEANUP_REQUIRED')
            expected_checks={'session_completed','same_four_boots','owned_cleanup_zero',
                             'ordinary_seal_complete' if parent().COLLECTION_PLAN is not None else 'metric_scope_complete'}
            h.need(set(result['checks'])==expected_checks,'EXACT_EXPERIMENT_COMPLETION_CHECKS')
            # A serving experiment must settle before its final counter snapshot.
            # Components deliberately stop serving and qualify their own cleanup.
            if not parent().COMPONENT_CHECKS:
                final_idle=h.read(lane/'idle-after-session.json')
                keys=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens',
                      'num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
                h.need(isinstance(final_idle.get('loads'),list) and final_idle['loads'] and
                       all(type(row.get(key)) is int and row[key]==0 for row in final_idle['loads'] for key in keys),
                       'OUTER_SEVEN_COUNTER_SESSION_IDLE')
            if parent().COMPONENT_CHECKS:
                measurement=dict(component_checks_sha256=h.sha(lane/'component-checks.json'))
                component=h.read(lane/'component-checks.json')
                h.need(component['status']=='COMPLETE_SYNTHETIC_MHC_NUMERICS_AND_REMOTE_CLEANUP'
                       and component['remote_cleanup']['status']=='PASS'
                       and component['remote_cleanup']['remaining_owned_descendants']==[],'OUTER_COMPONENT_NUMERICS_AND_REMOTE_ZERO')
            elif parent().COLLECTION_PLAN is not None:
                measurement = parent().ordinary_completion(lane)
            else:
                measurement = dict(request_sha256=h.sha(lane/'cold.json'),
                                   metrics_sha256=h.sha(lane/'prefill-metrics.json'))
            completed.append(dict(adaptive=adaptive, label=label, exit=code, child_pid=pid,
                             parent_result_sha256=h.sha(lane / 'parent-result.json'),
                             **measurement,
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
    complete_status = 'COMPLETE_ORIGINAL_NSR2_ORDINARY_SEAL' if parent().COLLECTION_PLAN is not None else 'COMPLETE_CURRENT_NSR2_PREFILL'
    failed_status = 'FAILED_ORIGINAL_NSR2_ORDINARY_SEAL' if parent().COLLECTION_PLAN is not None else 'FAILED_CURRENT_NSR2_PREFILL'
    result = dict(status=complete_status if not failures and len(completed) == 1 else failed_status,
                  failures=failures, completed_lanes=completed, cleanup=cleanup,
                  fd_closed_after_cleanup_attempts=True, explicit_unlock_performed=False,
                  numerical_equivalence='UNASSESSED', fleet_exclusive=False)
    if created:
        S.durable(OUT / 'result.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return int(result['status'] != complete_status)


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
