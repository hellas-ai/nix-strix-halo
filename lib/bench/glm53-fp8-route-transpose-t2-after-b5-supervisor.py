#!/usr/bin/env python3
"""Local source checks by default; root --run owns the finite frozen T2 parent."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import uuid

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F = G / 'prefill/codex/fp8-route-transpose-graph-fixture-v1'
MANIFEST = 'b954155bd0d77764614c968b5d1a0c8ffc1206544d39a10baf0a09370da61e3f'
PARENT = '82703f4fc8cd541f39b740bdbddbf5576a303f72209f664d0e3f0e6473c45803'
SUPPORT_SHA = '0fa080c7e695a94a76b61c7455d39888acb2be9ac2620026b5073905adb65d0c'
LABEL = 'codex-fp8-route-transpose-graph-v1-after-b5-001'
RUN_OUT = G / 'runs' / LABEL
SUPERVISOR_OUT = G / 'runs' / (LABEL + '-supervisor')
SECONDS = 2100
IDLE = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens', 'num_used_tokens',
    'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')


def helper(args):
    path = Path(args.support_source)
    need(path.is_absolute() and sha(path) == SUPPORT_SHA and not path.is_symlink(), 'REVIEWED_SUPPORT_SOURCE')
    spec = importlib.util.spec_from_file_location('t2_reviewed_local_support', path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def need(value, code):
    if not value: raise ValueError(code)


def digest(raw): return hashlib.sha256(raw).hexdigest()
def sha(path): return digest(Path(path).read_bytes())
def read(path): return json.loads(Path(path).read_bytes())


def fixture():
    need(sha(F / 'manifest.json') == MANIFEST, 'T2_MANIFEST_PIN')
    m = read(F / 'manifest.json'); paths = list(F.rglob('*'))
    need(not F.is_symlink() and all(not p.is_symlink() for p in paths)
        and {str(p.relative_to(F)) for p in paths if p.is_file()} == set(m['files']) | {'manifest.json'}
        and len(m['files']) == 23 and m['files']['parent-arm.py'] == PARENT
        and all(sha(F / p) == h for p, h in m['files'].items()), 'T2_EXACT_FROZEN_INVENTORY')
    need(m['schema'] == 'GLM53_FP8_ROUTE_TRANSPOSE_CAPTURED_EVENTS_BUNDLE_V1'
        and m['status'] == 'FROZEN_CPU_PASS_GPU_NOT_RUN' and m['no_live_actions'] is True, 'T2_SOURCE_SCOPE')
    return m


def completed_b5(args, h):
    parent_path, supervisor_path = Path(args.b5_parent_result), Path(args.b5_supervisor_result)
    need(parent_path == G / 'runs/codex-serial-prefix-control-v5/parent-result.json'
        and supervisor_path == G / 'runs/codex-serial-prefix-control-v5-supervisor/result.json', 'B5_FIXED_COMPLETED_NAMESPACES')
    pins = {}

    def bound(path, expected=None):
        raw = h.stable(path); pin = digest(raw)
        if expected is not None: need(h.HEX.fullmatch(expected or '') and pin == expected, 'B5_INPUT_PIN')
        pins[str(path)] = pin; return json.loads(raw)

    parent = bound(parent_path, args.b5_parent_result_sha256)
    supervisor = bound(supervisor_path, args.b5_supervisor_result_sha256)
    need(parent['status'] == 'COMPLETE_SERIAL_COHORT' and parent['qualified_completed_control'] is True
        and type(parent['numeric_cohort_pass']) is bool and parent['failures'] == []
        and parent['restoration_checks_attempted_independently'] is True, 'RESTORED_COMPLETED_B5_REQUIRED')
    expected = 'B5_COMPLETED_NUMERIC_PASS' if parent['numeric_cohort_pass'] else 'B5_COMPLETED_NUMERIC_FAIL'
    need(supervisor['status'] == expected and supervisor['failures'] == []
        and supervisor['parent_result_sha256'] == pins[str(parent_path)]
        and supervisor['local_owned_zero'] is True and supervisor['remote_closure_claim'] is True
        and supervisor['supervisor_fd_closed_after_cleanup_attempts'] is True
        and supervisor['explicit_unlock_performed'] is False, 'COMPLETED_B5_SUPERVISOR_REQUIRED')
    closure = supervisor['cleanup']; h.zero(closure['aggregate'])
    need(closure['individual']['owner_cleanup_bijection'] is True
        and closure['individual']['individual_children'] == ['b5-parent']
        and closure['lease']['same_open_description_EX'] is True, 'B5_SUPERVISOR_OWNED_CLOSURE')
    source = bound(supervisor_path.parent / 'source-plan.json')
    need(source['supervisor_source_sha256'] == SUPPORT_SHA and source['manifest_sha256'] == h.MANIFEST
        and source['run_out'] == str(parent_path.parent) and source['supervisor_out'] == str(supervisor_path.parent),
        'B5_ACTUAL_REVIEWED_SUPERVISOR_BINDING')
    binding = bound(supervisor_path.parent / 'recovery-to-B5-boot-binding.json')
    after = bound(Path(binding['after']['result_path']), binding['after']['result_sha256'])
    need(Path(binding['after']['result_path']).parent == parent_path.parent and set(after) == h.HOSTS
        and {host: after[host]['boot'] for host in h.HOSTS} == binding['boots'], 'B5_FINAL_SNAPSHOT_BOOT_BINDING')
    return {'parent_result': str(parent_path), 'supervisor_result': str(supervisor_path), 'files': pins,
        'numeric_cohort_pass': parent['numeric_cohort_pass'],
        'production': {host: {k: after[host][k] for k in ('pid', 'birth', 'boot', 'dropins')} for host in sorted(h.HOSTS)}}


def plan(args, h):
    f = fixture(); b = h.bundle(); proof = completed_b5(args, h)
    for path in (RUN_OUT, SUPERVISOR_OUT):
        need(not path.exists() and not any(p.is_symlink() for p in (path, *path.parents)), 'TWO_FRESH_T2_NAMESPACES_REQUIRED')
    return {'schema': 'GLM53_T2_LOCAL_SUPERVISOR_V1', 'status': 'LOCAL_CHECKS_ONLY',
        'source_sha256': sha(__file__), 'support_source': str(args.support_source), 'support_source_sha256': SUPPORT_SHA,
        'ownership_manifest_sha256': h.MANIFEST, 'ownership_pins': h.PINS,
        'fixture': str(F), 'fixture_manifest_sha256': MANIFEST, 'parent_sha256': PARENT,
        'fixture_runtime': f['runtime'], 'local_python': b['interpreters']['local_python'],
        'B5': proof, 'label': LABEL, 'run_out': str(RUN_OUT), 'supervisor_out': str(SUPERVISOR_OUT),
        'whole_parent_seconds': SECONDS, 'lease_or_child_opened': False, 'live_actions_performed': False}


def local_ledger(directory, suffix, parent_pid=None):
    owners = {p.name.removesuffix(suffix + 'owner.json'): p for p in directory.glob('*' + suffix + 'owner.json')}
    cleanups = {p.name.removesuffix(suffix + 'cleanup.json'): p for p in directory.glob('*' + suffix + 'cleanup.json')}
    need(owners and set(owners) == set(cleanups), 'T2_LOCAL_LEDGER_BIJECTION')
    for stem, path in owners.items():
        need(path.is_file() and not path.is_symlink() and cleanups[stem].is_file()
            and not cleanups[stem].is_symlink(), 'T2_LOCAL_LEDGER_FILE_TYPE')
        owner, cert = read(path), read(cleanups[stem])
        gate = 'Command cannot execute before fsynced ownership receipt' if suffix == '-' else 'Owned command blocked until this receipt was fsynced'
        need(all(type(owner[k]) is int and owner[k] > 0 for k in ('pid', 'birth', 'pgid', 'session'))
            and owner['pid'] == owner['pgid'] == owner['session']
            and (parent_pid is None or owner['ppid'] == parent_pid)
            and re.fullmatch('[0-9a-f]{64}', owner['argv_sha256']) and owner['exec_gate'] == gate
            and cert['status'] == 'PASS' and cert['remaining_owned_descendants'] == []
            and cert['leader_reserved_until_cleanup'] is True, 'T2_LOCAL_OWNER_OR_CLEANUP')
    return sorted(owners)


def completion(initial, parent_pid, code):
    parent = read(RUN_OUT / 'parent-result.json'); remote = read(RUN_OUT / 'remote-result.json')
    need(parent['failures'] == [] and set(parent['checks']) == {'unchanged_four_pid_birth_boots', 'exact_chat42', 'owned_cleanup_zero'}
        and all(v is True for v in parent['checks'].values())
        and parent['service_changed'] is False and parent['caller_lock_required_until_return'] is True,
        'T2_COMPLETED_UNCHANGED_HEALTH_REQUIRED')
    need(type(code) is int and type(parent['exit']) is int and type(remote['fixture_exit']) is int
        and code == parent['exit'] == remote['fixture_exit'] == int((RUN_OUT / 'exit-status.txt').read_text())
        and remote['execution_status'] == 'COMPLETED'
        and remote['cleanup']['status'] == 'PASS' and remote['cleanup']['remaining_owned_descendants'] == [],
        'T2_EXECUTION_AND_REMOTE_CLOSURE')
    snapshots = [read(RUN_OUT / name) for name in ('before.json', 'after.json', 'after-chat.json')]
    need(all(rows == initial['B5']['production'] for rows in snapshots), 'T2_SAME_B5_FOUR_IDENTITIES_BOOTS_DROPINS')
    chat = read(RUN_OUT / 'production-chat.json'); choices = chat['choices']
    need(type(choices) is list and len(choices) == 1 and choices[0]['message']['content'] == '42'
        and choices[0]['finish_reason'] == 'stop', 'T2_EXACT42_FINISH_STOP')
    loads = read(RUN_OUT / 'idle-after-chat.json')['loads']
    need(type(loads) is list and loads and all(type(row.get(k)) is int and row[k] == 0 for row in loads for k in IDLE),
        'T2_ALL_SEVEN_INTEGER_ZERO_IDLE')
    local_ledger(RUN_OUT, '.log.', parent_pid)
    return {'parent_result_sha256': sha(RUN_OUT / 'parent-result.json'), 'remote_result_sha256': sha(RUN_OUT / 'remote-result.json'),
        'production_chat_sha256': sha(RUN_OUT / 'production-chat.json'), 'idle_after_chat_sha256': sha(RUN_OUT / 'idle-after-chat.json'),
        'snapshot_sha256': {name: sha(RUN_OUT / name) for name in ('before.json', 'after.json', 'after-chat.json')},
        'component_exit': code, 'component_numerics_or_performance_scope': 'Read sealed component outputs; no model/runtime promotion'}


def run(args, h):
    initial = plan(args, h); S, O, lease = h.support()
    need(sha(sys.executable) == initial['local_python']['sha256'], 'PINNED_LOCAL_INTERPRETER_REQUIRED')
    fd = os.open(G / 'cluster.lock', os.O_RDWR | os.O_NOFOLLOW)
    try:
        h.fcntl.flock(fd, h.fcntl.LOCK_EX | h.fcntl.LOCK_NB); first = lease(fd, G / 'cluster.lock')
    except BaseException: os.close(fd); raise
    out = SUPERVISOR_OUT; created = False; child = None; saved = {}; failures = []; evidence = None; cleanup = None
    lease_id = str(uuid.uuid4())
    try:
        need(plan(args, h) == initial, 'T2_PRELAUNCH_SOURCE_OR_B5_DRIFT')
        O.enable_subreaper(); root = O.process(os.getpid()); need(root is not None, 'DEDICATED_ROOT_IDENTITY')
        def cancelled(*_): raise InterruptedError('T2_LOCAL_SUPERVISOR_INTERRUPTED')
        saved = {s: signal.signal(s, cancelled) for s in (signal.SIGTERM, signal.SIGINT)}
        out.mkdir(mode=0o700, exist_ok=False); created = True; owned = out / 'owned'; owned.mkdir(mode=0o700)
        S.durable(out / 'controller-owner.json', dict(root, source_sha256=initial['source_sha256'], lease_id=lease_id,
            gate='Frozen parent cannot execute before this durable dedicated root identity'))
        S.durable(out / 'source-plan.json', initial)
        S.durable(out / 'lease-acquired.json', dict(first, lease_id=lease_id, retained_open_description='One owned EX fd; no LOCK_UN'))
        output = {'bytes': 0, 'lines': 0, 'digest': hashlib.sha256()}
        def filtered(raw):
            output['bytes'] += len(raw); output['lines'] += 1; output['digest'].update(raw)
            if output['lines'] <= 1024:
                with (owned / 't2-parent-output.jsonl').open('a') as stream:
                    stream.write(json.dumps(S.unknown(raw), sort_keys=True) + '\n'); stream.flush(); os.fsync(stream.fileno())
        argv = [initial['local_python']['path'], '-B', str(F / 'parent-arm.py'), '--campaign-lock-held', '--label', LABEL]
        fixture(); need(sha(__file__) == initial['source_sha256'] and completed_b5(args, h) == initial['B5']
            and not RUN_OUT.exists(), 'T2_SOURCE_B5_OR_NAMESPACE_DRIFT')
        S.durable(out / 'lease-before-exec.json', dict(lease(fd, G / 'cluster.lock'), lease_id=lease_id))
        child = S.Owned(argv, None, owned, 't2-parent', O, filtered, inherited_fds=(fd,)); pid = child.proc.pid
        code = None
        try:
            end = time.monotonic() + SECONDS
            while (code := child.peek()) is None:
                need(time.monotonic() < end, 'WHOLE_T2_PARENT_2100_SECOND_DEADLINE'); time.sleep(.1)
        finally:
            closing, child = child, None; closing.close()
            S.durable(out / 'stdout-summary.json', {'bytes': output['bytes'], 'lines': output['lines'],
                'sha256': output['digest'].hexdigest(), 'raw_text_persisted': False})
        lock = read(RUN_OUT / 'lock-attestation.json')
        need(lock == {'inherited_fd': fd, 'device': first['device'], 'inode': first['inode'],
            'separate_open_blocked': True, 'separate_shared_open_blocked': True, 'same_open_description_exclusive': True},
            'T2_ACTUAL_PARENT_INHERITED_EX_DESCRIPTION')
        evidence = completion(initial, pid, code); S.durable(out / 'completed-parent-health.json', evidence)
        need(completed_b5(args, h) == initial['B5'] and sha(__file__) == initial['source_sha256']
            and sha(args.support_source) == SUPPORT_SHA, 'T2_FINAL_B5_OR_SOURCE_DRIFT')
        fixture(); h.bundle()
    except BaseException as error:
        failures.append({'phase': 'parent-or-source', 'type': type(error).__name__, 'sha256': digest(str(error).encode())})
    finally:
        if child is not None:
            try: child.close()
            except BaseException as error: failures.append({'phase': 'child-close', 'type': type(error).__name__, 'sha256': digest(str(error).encode())})
        try:
            need(created, 'T2_SUPERVISOR_NAMESPACE_NOT_OWNED')
            names = local_ledger(out / 'owned', '-'); need(names == ['t2-parent'], 'T2_EXACT_OUTER_CHILD_LEDGER')
        except BaseException as error:
            names = None; failures.append({'phase': 'local-ledger', 'type': type(error).__name__, 'sha256': digest(str(error).encode())})
        try:
            aggregate = S.aggregate_cleanup(O); h.zero(aggregate)
            cleanup = {'individual_children': names, 'aggregate': aggregate, 'lease': lease(fd, G / 'cluster.lock'), 'lease_id': lease_id}
            if created: S.durable(out / 'owned-zero-and-retained-lease.json', cleanup)
        except BaseException as error: failures.append({'phase': 'aggregate-or-lease', 'type': type(error).__name__, 'sha256': digest(str(error).encode())})
        finally:
            os.close(fd)
            for sig, handler in saved.items(): signal.signal(sig, handler)
    result = {'status': 'T2_SUPERVISOR_FAILED' if failures else ('T2_COMPLETED_COMPONENT_EXIT0' if evidence['component_exit'] == 0 else 'T2_COMPLETED_COMPONENT_NONPASS'),
        'failures': failures, 'evidence': evidence, 'cleanup': cleanup, 'lease_id': lease_id,
        'fd_closed_after_cleanup_attempts': True, 'explicit_unlock_performed': False,
        'local_owned_zero': bool(cleanup and cleanup['individual_children'] == ['t2-parent']),
        'remote_closure_claim': bool(evidence and not failures), 'model_quality_pass': False,
        'GPU_performance_claim': False, 'runtime_promoted': False, 'fleet_exclusive': False}
    if created: S.durable(out / 'result.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if not failures and evidence['component_exit'] == 0 else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--b5-parent-result', type=Path, required=True); p.add_argument('--b5-parent-result-sha256', required=True)
    p.add_argument('--b5-supervisor-result', type=Path, required=True); p.add_argument('--b5-supervisor-result-sha256', required=True)
    p.add_argument('--support-source', type=Path, default=Path(__file__).absolute().with_name('glm53-serial-prefix-v5-supervisor.py'))
    p.add_argument('--run', action='store_true'); args = p.parse_args(); h = helper(args)
    if args.run: return run(args, h)
    print(json.dumps(plan(args, h), sort_keys=True, indent=2)); return 0


if __name__ == '__main__':
    try: raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status': 'T2_LOCAL_PREFLIGHT_REFUSED', 'type': type(error).__name__,
            'error_sha256': digest(str(error).encode())}), flush=True); raise SystemExit(1)
