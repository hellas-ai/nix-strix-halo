#!/usr/bin/env python3
"""Run the reviewed component parents after production restoration, under one EX lease."""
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
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SUPPORT = G / 'codex/serial-prefix-control-v4-supervisor-root-v2.py'
SUPPORT_SHA = 'd6e2f1b7ea907d8c0d1c4c938082ac7dacbbee0151b1db1d35e41a1baa5bbf95'
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
RESTORED = G / 'runs/codex-serial-prefix-control-v5'
OUT = G / 'runs/codex-independent-kernel-controls-v2'
ROUTE_RUNTIME = '/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20'
LANES = (
    ('route', G / 'prefill/codex/fp8-route-transpose-graph-fixture-v1',
     'b954155bd0d77764614c968b5d1a0c8ffc1206544d39a10baf0a09370da61e3f',
     '82703f4fc8cd541f39b740bdbddbf5576a303f72209f664d0e3f0e6473c45803',
     'codex-fp8-route-transpose-restored-v2'),
    ('carry', G / 'codex/fp8-fn-carry-fixture-v1',
     '297a02751a509e0b60f0c7f39118dc665f3969c5cc6467ce464eae0d48ef81cd',
     '4b4b1a376890f1b70c86c62b1e4d80a2f75d66bd9053400dc5ff6b6dfd851f42',
     'codex-fp8-fn-carry-restored-v2'),
)


def helper():
    assert hashlib.sha256(SUPPORT.read_bytes()).hexdigest() == SUPPORT_SHA
    spec = importlib.util.spec_from_file_location('independent_kernel_support', SUPPORT)
    h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
    return h


def plan(h):
    for _, fixture, manifest, parent, label in LANES:
        h.need(h.sha(fixture / 'manifest.json') == manifest and h.sha(fixture / 'parent-arm.py') == parent, 'COMPONENT_SOURCE_PINS')
        h.need(not (G / 'runs' / label).exists(), 'FRESH_COMPONENT_OUTPUT')
    h.need(not OUT.exists(), 'FRESH_OUTER_OUTPUT')
    return {'status': 'LOCAL_PLAN_ONLY', 'source_sha256': h.sha(__file__), 'lanes': [r[4] for r in LANES],
            'seconds_per_parent': 2100, 'lease_or_child_opened': False,
            'B5_numerical_or_geometry_qualification_required': False}


def run(h):
    initial = plan(h); S, O, lease = h.support()
    h.need(h.sha(sys.executable) == h.sha(PYTHON), 'LOCAL_PYTHON_PIN')
    parent_result = h.read(RESTORED / 'parent-result.json')
    h.need(parent_result['restoration_checks_attempted_independently'] is True
           and all(row['phase'] == 'collection-or-assessment' for row in parent_result['failures']), 'PRODUCTION_RESTORATION_REQUIRED')
    ready = h.read(RESTORED / 'production-ready.json')
    h.need(ready['status'] == 'PASS' and ready['answer'] == '42' and ready['finish_reason'] == 'stop', 'RESTORED_PRODUCTION_READY')
    snapshots = sorted(RESTORED.glob('snapshot-stage-*.json'))
    h.need(len(snapshots) == 2, 'RESTORED_FOUR_HOST_SNAPSHOTS')
    restored = h.read(snapshots[-1]); production = {host: {k: restored[host][k] for k in ('pid', 'birth', 'boot', 'dropins')} for host in h.HOSTS}
    h.need(all(row['active'] is True for row in restored.values()), 'RESTORED_ACTIVE_HOSTS')
    lock = G / 'cluster.lock'; fd = os.open(lock, os.O_RDWR | os.O_NOFOLLOW)
    try:
        h.fcntl.flock(fd, h.fcntl.LOCK_EX | h.fcntl.LOCK_NB); first = lease(fd, lock)
    except BaseException:
        os.close(fd); raise
    child = None; failures = []; results = []; cleanup = None; saved = {}
    try:
        h.need(plan(h) == initial, 'PRELAUNCH_SOURCE_OR_OUTPUT_DRIFT')
        O.enable_subreaper(); root = O.process(os.getpid())
        OUT.mkdir(mode=0o700); owned = OUT / 'owned'; owned.mkdir(mode=0o700)
        S.durable(OUT / 'controller-owner.json', dict(root, source_sha256=initial['source_sha256']))
        S.durable(OUT / 'source-plan.json', initial)
        S.durable(OUT / 'restored-production.json', production)
        S.durable(OUT / 'lease-acquired.json', first)
        def cancelled(*_): raise InterruptedError('Independent component parent interrupted')
        saved = {s: signal.signal(s, cancelled) for s in (signal.SIGTERM, signal.SIGINT)}
        output = hashlib.sha256()
        copy_argv = ['nix-copy-closure', '--to', 'strix-3', ROUTE_RUNTIME]
        child = S.Owned(copy_argv, None, owned, 'route-runtime-copy', O, output.update, inherited_fds=(fd,))
        try:
            end = time.monotonic() + 720
            while (copy_code := child.peek()) is None:
                h.need(time.monotonic() < end, 'RUNTIME_COPY_DEADLINE'); time.sleep(.1)
        finally:
            closing, child = child, None; closing.close()
            S.durable(OUT / 'runtime-copy-output-summary.json', {'sha256': output.hexdigest(), 'raw_text_persisted': False})
        h.zero(h.read(owned / 'route-runtime-copy-cleanup.json'))
        h.need(copy_code == 0, 'EXACT_ROUTE_RUNTIME_COPY')
        for name, fixture, manifest, parent, label in LANES:
            h.need(h.sha(fixture / 'manifest.json') == manifest and h.sha(fixture / 'parent-arm.py') == parent
                   and h.sha(__file__) == initial['source_sha256'], 'COMPONENT_PREEXEC_PINS')
            argv = [PYTHON, '-B', str(fixture / 'parent-arm.py'), '--campaign-lock-held', '--label', label]
            output = hashlib.sha256()
            def filtered(raw): output.update(raw)
            S.durable(OUT / (name + '-lease.json'), lease(fd, lock))
            child = S.Owned(argv, None, owned, name, O, filtered, inherited_fds=(fd,))
            pid = child.proc.pid
            try:
                end = time.monotonic() + 2100
                while (code := child.peek()) is None:
                    h.need(time.monotonic() < end, 'COMPONENT_PARENT_DEADLINE'); time.sleep(.1)
            finally:
                closing, child = child, None; closing.close()
                S.durable(OUT / (name + '-output-summary.json'), {'sha256': output.hexdigest(), 'raw_text_persisted': False})
            h.zero(h.read(owned / (name + '-cleanup.json')))
            lane = G / 'runs' / label; value = h.read(lane / 'parent-result.json'); remote = h.read(lane / 'remote-result.json')
            h.need(code == value['exit'] == remote['fixture_exit'] and value['failures'] == []
                   and all(v is True for v in value['checks'].values()) and remote['execution_status'] == 'COMPLETED'
                   and remote['cleanup']['status'] == 'PASS' and remote['cleanup']['remaining_owned_descendants'] == [], 'COMPONENT_COMPLETION_AND_HEALTH')
            h.need(all(h.read(lane / n) == production for n in ('before.json', 'after.json', 'after-chat.json')), 'FOUR_PRODUCTION_IDENTITIES_UNCHANGED')
            chat = h.read(lane / 'production-chat.json')['choices']
            h.need(len(chat) == 1 and chat[0]['message']['content'] == '42' and chat[0]['finish_reason'] == 'stop', 'EXACT42_STOP')
            idle = h.read(lane / 'idle-after-chat.json')['loads']
            keys = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens', 'num_used_tokens', 'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')
            h.need(bool(idle) and all(type(row.get(k)) is int and row[k] == 0 for row in idle for k in keys), 'SEVEN_IDLE_INTEGER_ZERO')
            results.append({'lane': name, 'out': str(lane), 'component_exit': code, 'actual_parent_pid': pid,
                            'parent_result_sha256': h.sha(lane / 'parent-result.json'), 'remote_result_sha256': h.sha(lane / 'remote-result.json')})
            S.durable(OUT / (name + '-completion.json'), results[-1])
    except BaseException as error:
        failures.append({'type': type(error).__name__, 'error_sha256': h.digest(str(error).encode())})
    finally:
        if child is not None:
            try: child.close()
            except BaseException as error: failures.append({'phase': 'child-close', 'type': type(error).__name__})
        try:
            aggregate = S.aggregate_cleanup(O); h.zero(aggregate)
            owners = {p.name.removesuffix('-owner.json') for p in (OUT / 'owned').glob('*-owner.json')}
            certs = {p.name.removesuffix('-cleanup.json') for p in (OUT / 'owned').glob('*-cleanup.json')}
            h.need(owners == certs, 'OWNED_CHILD_BIJECTION')
            for name in certs: h.zero(h.read(OUT / 'owned' / (name + '-cleanup.json')))
            cleanup = {'aggregate': aggregate, 'individual_children': sorted(owners), 'lease': lease(fd, lock)}
            S.durable(OUT / 'owned-zero-and-retained-lease.json', cleanup)
        except BaseException as error: failures.append({'phase': 'aggregate', 'type': type(error).__name__})
        finally:
            os.close(fd)
            for sig, handler in saved.items(): signal.signal(sig, handler)
    result = {'status': 'COMPLETE_INDEPENDENT_COMPONENTS' if not failures and len(results) == 2 else 'FAILED_INDEPENDENT_COMPONENTS',
              'results': results, 'failures': failures, 'cleanup': cleanup, 'fd_closed_after_cleanup': True,
              'model_quality': 'UNASSESSED', 'physical_roofline': 'UNASSESSED'}
    if OUT.exists(): S.durable(OUT / 'result.json', result)
    print(json.dumps(result), flush=True)
    return int(bool(failures) or len(results) != 2 or any(r['component_exit'] != 0 for r in results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run', action='store_true'); args = p.parse_args(); h = helper()
    if args.run: raise SystemExit(run(h))
    print(json.dumps(plan(h), indent=2))
