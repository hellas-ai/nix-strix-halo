#!/usr/bin/env python3
"""Local checks by default; root --run supervises the exact frozen B4 parent.

The 4600-second bound includes independent restoration. Local cleanup does not
prove remote closure when the frozen parent fails to complete its own receipts.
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
B = G / 'codex/serial-prefix-control-arm-v4'
MANIFEST = '14409b4f95a1c864363da0081182119012c1f7ee422034e3fd616a9a5483ef70'
PINS = {'src/owned.py': 'da659f581e66a7646e03cb014e5328d0544cb66dc5d1ec359245d74a256cd9a7',
    'src/ownership.py': '8ce2e63d83d0681d2214a6c2ead9f10c3ecfb9ef72dfa029beeb9b75c9257da4',
    'src/transport.py': 'caf25feccace2e40a0acd9061893d325e8342bcf04e3b8e39bbfd4a7fe7b5c25'}
RUN_OUT = G / 'runs/codex-serial-prefix-control-v4'
SUPERVISOR_OUT = G / 'runs/codex-serial-prefix-control-v4-supervisor'
SECONDS = 4600
HOLDER_SOURCE = '91cab64d4b2eb496e6ff79b00192c46ce75fbfe60c6304ab0206251bcaf1e235'
HEX = re.compile('[0-9a-f]{64}\\Z')
BOOT = re.compile('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\\Z')
HOSTS = {'strix-1', 'strix-2', 'strix-3', 'strix-4'}
CHECKS = {'approved_one_rank_reboot_and_ready', 'independent_exact42_stop', 'strict_seven_key_idle',
    'final_snapshots', 'final_original_configuration', 'new_rank0_and_stable_peers',
    'post_health_stable_identities', 'all_active_with_benign50', 'final_GPU_client_scope',
    'support_source_unchanged', 'owned_closure'}
RESTORE_SOURCE = '3d083f50a37d1b5f532fc63bf30ad76db4a0254bd4219e74923960e0eb1e3fa9'
REBOOT_SOURCE = '953e1d1cfa550d2dc8c2ab9daa36f7eba5525a2ea8cfdb88072691af61ab5b81'


def need(value, code):
    if not value: raise ValueError(code)


def digest(raw): return hashlib.sha256(raw).hexdigest()
def sha(path): return digest(Path(path).read_bytes())
def read(path): return json.loads(Path(path).read_bytes())


def stable(path, maximum=1048576):
    path = Path(path)
    need(path.is_absolute() and '..' not in path.parts
        and not any(p.is_symlink() for p in (path, *path.parents)), 'LOCAL_FILE_PATH')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        need(stat.S_ISREG(before.st_mode) and before.st_uid == os.getuid() and before.st_nlink == 1
            and not before.st_mode & (stat.S_IWGRP | stat.S_IWOTH) and before.st_size <= maximum,
            'LOCAL_FILE_OWNER_OR_BOUND')
        with os.fdopen(fd, 'rb', closefd=False) as stream: raw = stream.read(maximum + 1)
        fields = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        need(len(raw) <= maximum and fields(before) == fields(os.fstat(fd)) == fields(path.stat(follow_symlinks=False)),
            'LOCAL_FILE_CHANGED')
        return raw
    finally: os.close(fd)


def zero(value):
    need(type(value) is dict and value.get('status') == 'PASS'
        and value.get('remaining_owned_descendants') == [], 'LOCAL_OWNED_ZERO_REQUIRED')


def composite_recovery(args, result_path, holder_path, result, holder, bound, pins):
    """An authorized reboot failed its deadline; a separate owned restore passed."""
    checks = {'one_new_rank0_and_stable_peers', 'ready', 'exact42_stop', 'strict_seven_integer_zero_idle',
        'configuration_boot_and_GPU_client_scope', 'source_unchanged', 'owned_closure'}
    source = args.recovery_controller_sha256
    need(source == REBOOT_SOURCE == result['controller_source_sha256']
        and result['restore_orchestration_source_sha256'] == RESTORE_SOURCE
        and result['status'] == 'PASS_POST_REBOOT_PRODUCTION_RESTORE' and result['failure'] is None
        and set(result['checks']) == checks and all(v is True for v in result['checks'].values())
        and type(result['actual_reboots_this_run']) is int and result['actual_reboots_this_run'] == 0
        and result['lock_closed_after_cleanup'] is True, 'COMPLETED_POST_REBOOT_RESTORE_REQUIRED')
    restore_copy = bound(result_path.parent / 'restore-orchestration-source.py')
    helper = G / 'codex/root-post-reboot-restore-v2.py'; pins[str(helper)] = digest(stable(helper))
    need(type(restore_copy) is str and digest(restore_copy.encode()) == pins[str(helper)] == RESTORE_SOURCE,
        'EXACT_RESTORE_JSON_SOURCE_STRING_AND_HELPER')
    old = Path(result['authorized_reboot_attempt'])
    need(old == G / 'runs/codex-rank0-approved-continuation-v4-20261010T1255Z', 'EXACT_AUTHORIZED_REBOOT_ATTEMPT')
    failed = bound(old / 'result.json', result['authorized_reboot_result_sha256'])
    before = bound(old / 'before.json', result['authorized_reboot_before_sha256'])
    need(failed['status'] == 'FAIL_SINGLE_RANK0_REBOOT_RECOVERY' and failed['controller_source_sha256'] == source
        and failed['mode'] == 'execute-approved' and failed['reboot_hosts'] == ['strix-3']
        and failed['production_health_qualified'] is False, 'HISTORICAL_REBOOT_FAILURE_PRESERVED')
    for p in (old / 'source.py', result_path.parent / 'source.py', holder_path.parent / 'controller-source.py'):
        raw = stable(p); need(digest(raw) == source, 'COMPOSITE_CONTROLLER_SOURCE_COPY'); pins[str(p)] = source
    contexts = list((old / 'contexts').glob('*-reboot.json'))
    need(len(contexts) == 1 and contexts[0].name == '053-strix-3-reboot.json', 'ONE_AUTHORIZED_REBOOT_CONTEXT')
    context = bound(contexts[0]); approval = bound(holder_path.parent / 'root-approval-pinned.json', context['approval_sha256'])
    need(context['host'] == 'strix-3' and context['action'] == 'reboot' and context['source_sha256'] == source
        and context['approved_reboot_hosts'] == ['strix-3']
        and context['approval_path'] == str(holder_path.parent / 'root-approval-pinned.json')
        and approval['schema'] == 'GLM53_RANK0_REBOOT_APPROVAL_V1' and approval['approved'] is True
        and approval['reboot_hosts'] == ['strix-3'] and approval['controller_source_sha256'] == source,
        'COMPOSITE_ONE_HOST_APPROVAL_BINDING')
    need(bound(old / 'approval.json') == approval and bound(result_path.parent / 'before-authorized-reboot.json') == before,
        'COMPOSITE_ORIGINAL_REBOOT_BINDING')
    prepared, final = bound(result_path.parent / 'prepared.json'), bound(result_path.parent / 'final.json')
    need(set(before) == set(prepared) == set(final) == HOSTS, 'COMPOSITE_ALL_FOUR_SNAPSHOTS')
    for host in HOSTS:
        need(before[host]['host'] == prepared[host]['host'] == final[host]['host'] == host
            and BOOT.fullmatch(before[host]['boot']) and BOOT.fullmatch(final[host]['boot'])
            and final[host]['boot'] == prepared[host]['boot']
            and (before[host]['boot'] != final[host]['boot']) == (host == 'strix-3')
            and final[host]['active_state'] == 'active' and final[host]['main'] is not None,
            'COMPOSITE_NEW_RANK0_STABLE_PEERS_AND_HEALTH')
    for directory in (old, result_path.parent):
        cleanup = bound(directory / 'cleanup.json'); zero(cleanup['local'])
        need(cleanup['remote_errors'] == [] and cleanup['remote_certificates'], 'COMPOSITE_REMOTE_ZERO')
        for item in cleanup['remote_certificates']:
            cert = item['certificate']
            need((cert.get('status') == 'PASS' and cert.get('remaining_owned_descendants') == [])
                or (cert.get('status') in ('PASS', 'OLD_BOOT_TERMINATED') and cert.get('owned_remaining') == []
                    and cert.get('errors') == []), 'COMPOSITE_REMOTE_CERTIFICATE_ZERO')
    need(holder['status'] == 'HOLDER_ERROR' and type(holder['failure']) is dict
        and holder['holder_fd_closed_after_cleanup_attempt'] is True and holder['explicit_unlock_performed'] is False
        and holder['cleanup']['owner_cleanup_bijection'] is True
        and holder['cleanup']['individual_children'] == ['execute-approved', 'preflight'], 'TERMINAL_FAILED_HOLDER_WITH_ZERO')
    zero(holder['cleanup']['aggregate'])
    holder_plan = bound(holder_path.parent / 'source-plan.json')
    need(holder_plan['wrapper_source_sha256'] == HOLDER_SOURCE and holder_plan['controller_source_sha256'] == source
        and holder_plan['namespaces']['holder'] == str(holder_path.parent)
        and holder_plan['namespaces']['approved'] == str(old), 'COMPOSITE_HOLDER_BINDING')
    return {'result_path': str(result_path), 'holder_path': str(holder_path), 'controller_source_sha256': source, 'files': pins,
        'before_boots': {h: before[h]['boot'] for h in sorted(HOSTS)},
        'recovered_boots': {h: final[h]['boot'] for h in sorted(HOSTS)},
        'recovery_kind': 'COMPLETED_RESTORE_AFTER_FAILED_AUTHORIZED_REBOOT',
        'historical_reboot_status': failed['status'], 'historical_holder_status': holder['status'],
        'scope': 'Sole authorized strix-3 reboot plus separate successful owned restore; old failures remain failures'}


def recovery(args):
    """Read only pinned local artifacts; never authorize, query or restart anything."""
    pins = {}

    def bound(path, expected=None):
        path = Path(path); raw = stable(path); pin = digest(raw)
        if expected is not None: need(HEX.fullmatch(expected or '') and pin == expected, 'RECOVERY_INPUT_PIN')
        pins[str(path)] = pin
        return json.loads(raw)

    result_path, holder_path = Path(args.recovery_result), Path(args.recovery_holder)
    need(result_path.name in ('result.json', 'restore-result.json') and holder_path.name == 'result.json'
        and result_path.parent.parent == holder_path.parent.parent == G / 'runs'
        and result_path.parent != holder_path.parent, 'RECOVERY_NAMESPACE')
    result = bound(result_path, args.recovery_result_sha256)
    holder = bound(holder_path, args.recovery_holder_sha256)
    if result_path.name == 'restore-result.json':
        return composite_recovery(args, result_path, holder_path, result, holder, bound, pins)
    source = args.recovery_controller_sha256
    need(HEX.fullmatch(source or '') and result['controller_source_sha256'] == source
        and result['status'] == 'PASS_SINGLE_RANK0_REBOOT_RECOVERY'
        and result['mode'] == 'execute-approved' and result['reboot_hosts'] == ['strix-3']
        and result['actual_new_rank0_boot_attested'] is True and result['production_health_qualified'] is True
        and result['failures'] == [] and CHECKS <= set(result['checks'])
        and all(v is True for v in result['checks'].values()), 'COMPLETED_ONE_HOST_RECOVERY_REQUIRED')
    for path in (result_path.parent / 'source.py', holder_path.parent / 'controller-source.py'):
        raw = stable(path); need(digest(raw) == source, 'RECOVERY_CONTROLLER_SOURCE')
        pins[str(path)] = source
    approval = bound(result_path.parent / 'approval.json')
    need(approval['schema'] == 'GLM53_RANK0_REBOOT_APPROVAL_V1' and approval['approved'] is True
        and approval['reboot_hosts'] == ['strix-3'] and approval['controller_source_sha256'] == source,
        'RECOVERY_ONE_HOST_APPROVAL_SCOPE')
    before = bound(result_path.parent / 'before.json')
    prepared = bound(result_path.parent / 'prepared-after-new-boot.json')
    need(set(before) == set(prepared) == HOSTS, 'RECOVERY_ALL_FOUR_BOOTS')
    for host in HOSTS:
        need(before[host]['host'] == prepared[host]['host'] == host
            and BOOT.fullmatch(before[host]['boot']) and BOOT.fullmatch(prepared[host]['boot'])
            and (before[host]['boot'] != prepared[host]['boot']) == (host == 'strix-3'),
            'ACTUAL_NEW_RANK0_AND_UNCHANGED_PEER_BOOTS')
    cleanup = bound(result_path.parent / 'cleanup.json')
    need(cleanup['remote_errors'] == [] and type(cleanup['remote_certificates']) is list
        and cleanup['remote_certificates'], 'RECOVERY_REMOTE_CLOSURE')
    zero(cleanup['local'])
    for item in cleanup['remote_certificates']:
        cert = item['certificate']
        need((cert.get('status') == 'PASS' and cert.get('remaining_owned_descendants') == [])
            or (cert.get('status') in ('PASS', 'OLD_BOOT_TERMINATED') and cert.get('owned_remaining') == []
                and cert.get('errors') == []), 'RECOVERY_REMOTE_CERTIFICATE_NOT_ZERO')
    need(holder['status'] == 'APPROVED_CONTROLLER_COMPLETED' and holder['failure'] is None
        and holder['holder_fd_closed_after_cleanup_attempt'] is True
        and holder['explicit_unlock_performed'] is False
        and holder['cleanup']['owner_cleanup_bijection'] is True
        and holder['cleanup']['individual_children'] == ['execute-approved', 'preflight'], 'COMPLETED_HOLDER_REQUIRED')
    zero(holder['cleanup']['aggregate'])
    holder_plan = bound(holder_path.parent / 'source-plan.json')
    need(holder_plan['controller_source_sha256'] == source
        and holder_plan['wrapper_source_sha256'] == HOLDER_SOURCE
        and holder_plan['namespaces']['holder'] == str(holder_path.parent)
        and holder_plan['namespaces']['approved'] == str(result_path.parent), 'HOLDER_RECOVERY_BINDING')
    need(bound(holder_path.parent / 'root-approval-pinned.json') == approval, 'HOLDER_ACTUAL_RECOVERY_APPROVAL')
    retained = bound(holder_path.parent / 'owned-zero-and-retained-lease.json')
    need(retained['owner_cleanup_bijection'] is True and retained['lease_id'] == holder['lease_id']
        and retained['lease']['same_open_description_EX'] is True
        and retained['lease']['separate_shared_and_exclusive_opens_blocked'] is True, 'HOLDER_FINAL_LEASE_CLOSURE')
    zero(retained['aggregate'])
    return {'result_path': str(result_path), 'holder_path': str(holder_path),
        'controller_source_sha256': source, 'files': pins,
        'before_boots': {h: before[h]['boot'] for h in sorted(HOSTS)},
        'recovered_boots': {h: prepared[h]['boot'] for h in sorted(HOSTS)},
        'scope': 'Completed one-strix-3 recovery and holder local/remote closure; no fleet exclusivity claim'}


def bundle():
    need(sha(B / 'manifest.json') == MANIFEST, 'B4_MANIFEST_PIN')
    m = read(B / 'manifest.json'); paths = list(B.rglob('*'))
    need(not B.is_symlink() and all(not p.is_symlink() for p in paths)
        and {str(p.relative_to(B)) for p in paths if p.is_file()} == set(m['files']) | {'manifest.json'}
        and len(m['files']) == 53, 'B4_EXACT_INVENTORY')
    need(m['status'] == 'ROOT_REVIEWED_RUNTIME_SOURCE_BOUND_NOT_EXECUTED'
        and all(sha(B / p) == h for p, h in m['files'].items())
        and all(m['files'][p] == h for p, h in PINS.items()), 'B4_SOURCE_PIN')
    b = m['binding']; interpreter = m['interpreters']['local_python']
    need(interpreter['path'] == b['local_python'] and sha(interpreter['path']) == interpreter['sha256']
        and sha(Path(b['runtime']) / 'bin/sglang-python') == b['runtime_wrapper_sha256']
        and sha(Path(b['serve']) / 'bin/glm53-serve') == b['launcher_sha256'], 'B4_ENTRYPOINT_PINS')
    source = Path(b['runtime']) / 'lib/python3.13/site-packages/sglang'
    need(all(sha(source / p) == h for p, h in b['runtime_source_inventory'].items()), 'B4_INSTALLED_SOURCE_PINS')
    return m


def plan(args):
    m = bundle(); proof = recovery(args)
    for path in (RUN_OUT, SUPERVISOR_OUT):
        need(not path.exists() and not any(p.is_symlink() for p in (path, *path.parents)), 'TWO_FRESH_NAMESPACES_REQUIRED')
    return {'schema': 'GLM53_B4_LOCAL_SUPERVISOR_V1', 'status': 'LOCAL_CHECKS_ONLY',
        'supervisor_source_sha256': sha(__file__), 'bundle': str(B), 'manifest_sha256': MANIFEST,
        'support_pins': PINS, 'local_python': m['interpreters']['local_python'], 'recovery': proof,
        'run_out': str(RUN_OUT), 'supervisor_out': str(SUPERVISOR_OUT), 'whole_parent_seconds': SECONDS,
        'lease_or_child_opened': False, 'numerical_policy_changed': False, 'approval_created': False}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value); return value


def support():
    S = load('b4_supervisor_owned', B / 'src/owned.py')
    O = load('b4_supervisor_identity', B / 'src/ownership.py'); O.diagnostic_known = {}
    node = next(x for x in ast.parse((B / 'src/transport.py').read_text()).body
        if isinstance(x, ast.FunctionDef) and x.name == 'lease')
    ns = {'Path': Path, 'os': os, 'fcntl': fcntl, 'check': need}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'B4.transport.lease', 'exec'), ns)
    return S, O, ns['lease']


def ledger(directory):
    owners = {p.name.removesuffix('-owner.json') for p in directory.glob('*-owner.json')}
    cleanups = {p.name.removesuffix('-cleanup.json') for p in directory.glob('*-cleanup.json')}
    need(owners == cleanups == {'b4-parent'}, 'LOCAL_OWNER_CLEANUP_BIJECTION')
    owner = read(directory / 'b4-parent-owner.json')
    need(type(owner['pid']) is int and owner['pid'] > 1 and type(owner['birth']) is int and owner['birth'] > 0
        and owner['pid'] == owner['pgid'] == owner['session']
        and HEX.fullmatch(owner['argv_sha256'])
        and owner['exec_gate'] == 'Command cannot execute before fsynced ownership receipt', 'LOCAL_GATED_CHILD_IDENTITY')
    cert = read(directory / 'b4-parent-cleanup.json'); zero(cert)
    need(cert['leader_reserved_until_cleanup'] is True, 'LOCAL_WNOWAIT_LEADER_RESERVATION')
    return {'owner_cleanup_bijection': True, 'individual_children': sorted(owners)}


def snapshot_binding(fd, initial, parent):
    # Frozen snapshot_all -> _worker names the receipt from its exact result
    # path. Verify that command hash and closure, rather than selecting a glob
    # of arbitrary JSON values that happen to contain matching boot strings.
    owners = list((RUN_OUT / 'owned').glob('worker-snapshot-*-owner.json'))
    parsed = [re.fullmatch(r'worker-snapshot-(snapshot-stage-([1-9][0-9]*))-owner\.json', p.name) for p in owners]
    need(len(owners) == 2 and all(parsed), 'TWO_AUTHORITATIVE_SNAPSHOT_WORKERS_REQUIRED')
    evidence = []
    for match, path in sorted(zip(parsed, owners), key=lambda pair: int(pair[0][2])):
        result = RUN_OUT / (match[1] + '.json'); owner = read(path)
        argv = [initial['local_python']['path'], str(B / 'src/transport.py'), 'worker', '--bundle', str(B),
            '--manifest-sha256', MANIFEST, '--out', str(RUN_OUT), '--lock-fd', str(fd),
            '--operation', 'snapshot', '--result', str(result)]
        need(owner['argv_sha256'] == digest(json.dumps(argv, separators=(',', ':')).encode())
            and owner['ppid'] == parent['pid'] and owner['boot'] == parent['boot'], 'SNAPSHOT_WORKER_RESULT_COMMAND_BINDING')
        certificate = path.with_name(path.name.removesuffix('-owner.json') + '-cleanup.json')
        cert = read(certificate); zero(cert)
        need(cert['leader_reserved_until_cleanup'] is True, 'SNAPSHOT_WORKER_CLOSURE')
        rows = json.loads(stable(result))
        need(set(rows) == HOSTS and {h: rows[h]['boot'] for h in HOSTS} == initial['recovery']['recovered_boots'],
            'B4_BEFORE_AFTER_RECOVERED_BOOTS')
        evidence.append({'result_path': str(result), 'result_sha256': sha(result),
            'owner_sha256': sha(path), 'cleanup_sha256': sha(certificate)})
    return {'before': evidence[0], 'after': evidence[1], 'boots': initial['recovery']['recovered_boots']}


class Cancelled(Exception): pass


def run(args):
    initial = plan(args); S, O, lease = support()
    need(sha(sys.executable) == initial['local_python']['sha256'], 'PINNED_LOCAL_INTERPRETER_REQUIRED')
    lock = G / 'cluster.lock'; fd = os.open(lock, os.O_RDWR | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); first_lease = lease(fd, lock)
    except BaseException: os.close(fd); raise
    child = None; status = 'SUPERVISOR_FAILED'; failures = []; cleanup = None; parent_result = None
    saved = {}; lease_id = str(uuid.uuid4()); out = SUPERVISOR_OUT; created = False
    try:
        need(plan(args) == initial, 'PRELAUNCH_SOURCE_RECOVERY_OR_NAMESPACE_DRIFT')
        O.enable_subreaper(); root = O.process(os.getpid()); need(root is not None, 'ROOT_IDENTITY_REQUIRED')
        saved = {s: signal.signal(s, lambda *_: (_ for _ in ()).throw(Cancelled())) for s in (signal.SIGTERM, signal.SIGINT)}
        out.mkdir(mode=0o700, exist_ok=False); created = True; owned = out / 'owned'; owned.mkdir(mode=0o700)
        S.durable(out / 'controller-owner.json', dict(root, source_sha256=initial['supervisor_source_sha256'],
            lease_id=lease_id, gate='No frozen parent executes before this durable dedicated root identity'))
        S.durable(out / 'source-plan.json', initial)
        S.durable(out / 'lease-acquired.json', dict(first_lease, lease_id=lease_id,
            retained_open_description='One owned-open EX fd retained through child and aggregate cleanup; no LOCK_UN'))
        with (out / 'source.py').open('xb') as stream:
            stream.write(stable(Path(__file__).absolute())); stream.flush(); os.fsync(stream.fileno())
        output = {'bytes': 0, 'lines': 0, 'digest': hashlib.sha256()}

        def filtered(raw):
            output['bytes'] += len(raw); output['lines'] += 1; output['digest'].update(raw)
            if output['lines'] <= 1024:
                with (owned / 'b4-parent-output.jsonl').open('a') as stream:
                    stream.write(json.dumps(S.unknown(raw), sort_keys=True) + '\n'); stream.flush(); os.fsync(stream.fileno())

        argv = [initial['local_python']['path'], '-B', str(B / 'src/transport.py'), 'run',
            '--bundle', str(B), '--manifest-sha256', MANIFEST, '--out', str(RUN_OUT), '--lock-fd', str(fd)]
        need(sha(__file__) == initial['supervisor_source_sha256'] and recovery(args) == initial['recovery'], 'EXEC_SOURCE_OR_RECOVERY_DRIFT')
        bundle(); need(not RUN_OUT.exists(), 'B4_NAMESPACE_CONSUMED_BEFORE_EXEC')
        S.durable(out / 'lease-before-exec.json', dict(lease(fd, lock), lease_id=lease_id))
        child = S.Owned(argv, None, owned, 'b4-parent', O, filtered, inherited_fds=(fd,))
        code = None
        try:
            end = time.monotonic() + SECONDS
            while (code := child.peek()) is None:
                need(time.monotonic() < end, 'WHOLE_PARENT_4600_SECOND_DEADLINE'); time.sleep(.1)
        finally:
            closing, child = child, None; closing.close()
            S.durable(out / 'stdout-summary.json', {'bytes': output['bytes'], 'lines': output['lines'],
                'sha256': output['digest'].hexdigest(), 'raw_text_persisted': False})
        parent_result = read(RUN_OUT / 'parent-result.json')
        parent_owner = read(RUN_OUT / 'controller-owner.json'); own = read(owned / 'b4-parent-owner.json')
        need(all(parent_owner[k] == own[k] for k in ('pid', 'birth', 'boot'))
            and parent_owner['manifest_sha256'] == MANIFEST and parent_owner['source_sha256'] == PINS['src/transport.py']
            and parent_owner['caller_lease'] == lease(fd, lock), 'ACTUAL_CHILD_PARENT_RESULT_BINDING')
        need(parent_result['qualified_completed_control'] is True and parent_result['status'] == 'COMPLETE_SERIAL_COHORT'
            and parent_result['failures'] == [] and parent_result['restoration_checks_attempted_independently'] is True,
            'FROZEN_PARENT_COMPLETION_AND_RESTORATION_REQUIRED')
        need(type(parent_result['numeric_cohort_pass']) is bool
            and code == (0 if parent_result['numeric_cohort_pass'] else 1), 'PARENT_EXIT_NUMERIC_STATUS_MISMATCH')
        S.durable(out / 'recovery-to-B4-boot-binding.json', snapshot_binding(fd, initial, parent_owner))
        need(recovery(args) == initial['recovery'] and sha(__file__) == initial['supervisor_source_sha256'], 'FINAL_RECOVERY_OR_SOURCE_DRIFT')
        bundle(); status = 'B4_COMPLETED_NUMERIC_PASS' if parent_result['numeric_cohort_pass'] else 'B4_COMPLETED_NUMERIC_FAIL'
    except BaseException as error:
        failures.append({'phase': 'parent-or-source', 'type': type(error).__name__, 'sha256': digest(str(error).encode())})
    finally:
        # All attempts are independent. A failed child-close/ledger cannot skip
        # aggregate cleanup or release the lease early. No foreign PID is seeded.
        if child is not None:
            try: child.close()
            except BaseException as error: failures.append({'phase': 'child-close', 'type': type(error).__name__, 'sha256': digest(str(error).encode())})
        try:
            need(created, 'SUPERVISOR_NAMESPACE_NOT_OWNED'); individual = ledger(out / 'owned')
        except BaseException as error:
            individual = None; failures.append({'phase': 'local-ledger', 'type': type(error).__name__, 'sha256': digest(str(error).encode())})
        try:
            aggregate = S.aggregate_cleanup(O); zero(aggregate)
            cleanup = {'individual': individual, 'aggregate': aggregate, 'lease': lease(fd, lock), 'lease_id': lease_id}
            if created: S.durable(out / 'owned-zero-and-retained-lease.json', cleanup)
        except BaseException as error: failures.append({'phase': 'aggregate-or-lease', 'type': type(error).__name__, 'sha256': digest(str(error).encode())})
        finally:
            os.close(fd)
            for sig, handler in saved.items(): signal.signal(sig, handler)
    if failures: status = 'SUPERVISOR_FAILED'
    result = {'status': status, 'failures': failures, 'cleanup': cleanup, 'lease_id': lease_id,
        'supervisor_fd_closed_after_cleanup_attempts': True, 'explicit_unlock_performed': False,
        'parent_result_sha256': sha(RUN_OUT / 'parent-result.json') if parent_result is not None else None,
        'remote_closure_claim': bool(parent_result and parent_result.get('qualified_completed_control') is True and not failures),
        'local_owned_zero': bool(cleanup and cleanup['individual'] is not None),
        'fleet_exclusive': False, 'sampling_law_pass': False, 'C4_qualified': False, 'NEXTN_qualified': False}
    if created: S.durable(out / 'result.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if status == 'B4_COMPLETED_NUMERIC_PASS' else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recovery-result', type=Path, required=True); p.add_argument('--recovery-result-sha256', required=True)
    p.add_argument('--recovery-holder', type=Path, required=True, help='Completed lease-holder result.json, not its source file')
    p.add_argument('--recovery-holder-sha256', required=True); p.add_argument('--recovery-controller-sha256', required=True)
    p.add_argument('--run', action='store_true'); args = p.parse_args()
    if args.run: return run(args)
    print(json.dumps(plan(args), sort_keys=True, indent=2)); return 0


if __name__ == '__main__':
    try: raise SystemExit(main())
    except Exception as error:
        print(json.dumps({'status': 'LOCAL_PREFLIGHT_REFUSED', 'type': type(error).__name__,
            'error_sha256': digest(str(error).encode())}), flush=True); raise SystemExit(1)
