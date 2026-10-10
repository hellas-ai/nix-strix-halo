#!/usr/bin/env python3
"""Small CPU-only T2 wrapper controls; no frozen parent/helper execution."""
import argparse
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True


def load(path):
    spec = importlib.util.spec_from_file_location('t2_wrapper_cpu', path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value)); path.chmod(0o600)


def fixture(m, h, g):
    parent = g / 'runs/codex-serial-prefix-control-v4/parent-result.json'
    supervisor = g / 'runs/codex-serial-prefix-control-v4-supervisor/result.json'
    rows = {host: {'pid': 17, 'birth': 33, 'boot': '11111111-1111-1111-1111-111111111111', 'dropins': []}
        for host in h.HOSTS}
    put(parent, {'status': 'COMPLETE_SERIAL_COHORT', 'qualified_completed_control': True,
        'numeric_cohort_pass': False, 'failures': [], 'restoration_checks_attempted_independently': True})
    after = parent.parent / 'snapshot-stage-2.json'; put(after, rows)
    put(supervisor, {'status': 'B4_COMPLETED_NUMERIC_FAIL', 'failures': [], 'parent_result_sha256': m.sha(parent),
        'local_owned_zero': True, 'remote_closure_claim': True, 'supervisor_fd_closed_after_cleanup_attempts': True,
        'explicit_unlock_performed': False, 'cleanup': {'aggregate': {'status': 'PASS', 'remaining_owned_descendants': []},
            'individual': {'owner_cleanup_bijection': True, 'individual_children': ['b4-parent']},
            'lease': {'same_open_description_EX': True}}})
    put(supervisor.parent / 'source-plan.json', {'supervisor_source_sha256': m.SUPPORT_SHA, 'manifest_sha256': h.MANIFEST,
        'run_out': str(parent.parent), 'supervisor_out': str(supervisor.parent)})
    put(supervisor.parent / 'recovery-to-B4-boot-binding.json', {'after': {'result_path': str(after), 'result_sha256': m.sha(after)},
        'boots': {host: r['boot'] for host, r in rows.items()}})
    return SimpleNamespace(b4_parent_result=parent, b4_parent_result_sha256=m.sha(parent),
        b4_supervisor_result=supervisor, b4_supervisor_result_sha256=m.sha(supervisor),
        support_source=Path(__file__).with_name('glm53-serial-prefix-v4-supervisor.py')), rows


def reject(fn):
    try: fn()
    except (ValueError, KeyError, FileNotFoundError): return
    raise AssertionError('Expected refusal')


def checks(source):
    m = load(source); args = SimpleNamespace(support_source=source.with_name('glm53-serial-prefix-v4-supervisor.py'))
    h = m.helper(args); f = m.fixture(); b = h.bundle(); S, O, lease = h.support()
    root = Path(tempfile.mkdtemp(prefix='glm53-t2-supervisor-cpu-')); groups = []
    g = root / 'plan'; args, _ = fixture(m, h, g)
    with patch.object(m, 'G', g), patch.object(m, 'RUN_OUT', g / 'runs' / m.LABEL), \
         patch.object(m, 'SUPERVISOR_OUT', g / 'runs' / (m.LABEL + '-supervisor')), \
         patch.object(h.fcntl, 'flock', side_effect=AssertionError('DEFAULT_LEASE_FORBIDDEN')):
        assert m.plan(args, h)['lease_or_child_opened'] is False
        original_parent, original_supervisor = m.read(args.b4_parent_result), m.read(args.b4_supervisor_result)
        parent, supervisor = dict(original_parent, numeric_cohort_pass=True), dict(original_supervisor, status='B4_COMPLETED_NUMERIC_PASS')
        put(args.b4_parent_result, parent); supervisor['parent_result_sha256'] = m.sha(args.b4_parent_result)
        put(args.b4_supervisor_result, supervisor)
        args.b4_parent_result_sha256 = m.sha(args.b4_parent_result); args.b4_supervisor_result_sha256 = m.sha(args.b4_supervisor_result)
        assert m.completed_b4(args, h)['numeric_cohort_pass'] is True
        supervisor['remote_closure_claim'] = False; put(args.b4_supervisor_result, supervisor)
        args.b4_supervisor_result_sha256 = m.sha(args.b4_supervisor_result); reject(lambda: m.completed_b4(args, h))
        supervisor['remote_closure_claim'] = True; put(args.b4_supervisor_result, supervisor)
        args.b4_supervisor_result_sha256 = m.sha(args.b4_supervisor_result)
        parent['qualified_completed_control'] = False; put(args.b4_parent_result, parent)
        args.b4_parent_result_sha256 = m.sha(args.b4_parent_result); reject(lambda: m.completed_b4(args, h))
    groups.append('actual23-file-fixture/pinned-support/default-no-lease/both-B4-numeric-outcomes/incomplete-restoration-refusal')

    for timeout in (False, True):
        g = root / ('timeout' if timeout else 'child'); args, rows = fixture(m, h, g)
        out, supervisor = g / 'runs' / m.LABEL, g / 'runs' / (m.LABEL + '-supervisor')
        g.joinpath('cluster.lock').touch(); fake = g / 'fake-fixture'; fake.mkdir()
        prefix = '\n'.join(f'{k}={v!r}' for k, v in {'LOCK': str(g / 'cluster.lock'), 'SUPERVISOR': str(supervisor),
            'ROWS': rows, 'IDLE': m.IDLE, 'OUT': str(out), 'TIMEOUT': timeout}.items()) + '\n'
        code = '''import argparse,fcntl,json,os,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--campaign-lock-held',action='store_true');p.add_argument('--label');a=p.parse_args()
assert a.campaign_lock_held and (Path(SUPERVISOR)/'controller-owner.json').is_file()
assert (Path(SUPERVISOR)/'owned/t2-parent-owner.json').is_file()
wanted=Path(LOCK).stat();found=[]
for entry in Path('/proc/self/fd').iterdir():
 try:s=os.fstat(int(entry.name))
 except OSError:continue
 if (s.st_dev,s.st_ino)==(wanted.st_dev,wanted.st_ino):found.append(int(entry.name))
assert len(found)==1;fd=found[0]
for kind in (fcntl.LOCK_SH,fcntl.LOCK_EX):
 with Path(LOCK).open('rb') as distinct:
  try:fcntl.flock(distinct,kind|fcntl.LOCK_NB)
  except BlockingIOError:pass
  else:raise AssertionError('EX lease missing')
fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not TIMEOUT or time.sleep(30)
out=Path(OUT);out.mkdir()
def put(name,v):(out/name).write_text(json.dumps(v))
put('lock-attestation.json',dict(inherited_fd=fd,device=wanted.st_dev,inode=wanted.st_ino,separate_open_blocked=True,separate_shared_open_blocked=True,same_open_description_exclusive=True))
put('parent-result.json',dict(exit=0,failures=[],checks=dict(unchanged_four_pid_birth_boots=True,exact_chat42=True,owned_cleanup_zero=True),service_changed=False,caller_lock_required_until_return=True))
put('remote-result.json',dict(fixture_exit=0,execution_status='COMPLETED',cleanup=dict(status='PASS',remaining_owned_descendants=[])))
(out/'exit-status.txt').write_text('0\\n')
for name in ('before.json','after.json','after-chat.json'):put(name,ROWS)
put('production-chat.json',dict(choices=[dict(message=dict(content='42'),finish_reason='stop')]))
put('idle-after-chat.json',dict(loads=[{k:0 for k in IDLE}]))
put('fake-stage.log.owner.json',dict(pid=123,birth=1,ppid=os.getpid(),pgid=123,session=123,argv_sha256='1'*64,exec_gate='Owned command blocked until this receipt was fsynced'))
put('fake-stage.log.cleanup.json',dict(status='PASS',remaining_owned_descendants=[],leader_reserved_until_cleanup=True))
print('CPU_T2_SENTINEL');print('CPU_T2_SENTINEL',file=__import__('sys').stderr)
'''
        fake.joinpath('parent-arm.py').write_text(prefix + code)
        with patch.object(m, 'G', g), patch.object(m, 'F', fake), patch.object(m, 'RUN_OUT', out), \
             patch.object(m, 'SUPERVISOR_OUT', supervisor), patch.object(m, 'fixture', return_value=f), \
             patch.object(h, 'bundle', return_value=b), patch.object(h, 'support', return_value=(S, O, lease)), \
             patch.object(m, 'SECONDS', .05 if timeout else 5):
            O.diagnostic_known = {}
            with contextlib.redirect_stdout(io.StringIO()): code = m.run(args, h)
            result = m.read(supervisor / 'result.json')
            assert code == (1 if timeout else 0) and result['local_owned_zero'] is True
            assert result['remote_closure_claim'] is (not timeout)
            assert result['status'] == ('T2_SUPERVISOR_FAILED' if timeout else 'T2_COMPLETED_COMPONENT_EXIT0')
            assert m.read(supervisor / 'owned/t2-parent-cleanup.json')['leader_reserved_until_cleanup'] is True
            for p in supervisor.rglob('*.json*'): assert b'CPU_T2_SENTINEL' not in p.read_bytes()
            with (g / 'cluster.lock').open('rb') as distinct: h.fcntl.flock(distinct, h.fcntl.LOCK_EX | h.fcntl.LOCK_NB)
            if not timeout:
                initial = m.read(supervisor / 'source-plan.json'); parent_pid = m.read(supervisor / 'owned/t2-parent-owner.json')['pid']
                path = out / 'production-chat.json'; original = path.read_bytes(); value = m.read(path)
                value['choices'][0]['finish_reason'] = 'length'; put(path, value)
                reject(lambda: m.completion(initial, parent_pid, 0)); path.write_bytes(original)
                path = out / 'idle-after-chat.json'; original = path.read_bytes(); value = m.read(path)
                value['loads'][0]['num_total_tokens'] = False; put(path, value)
                reject(lambda: m.completion(initial, parent_pid, 0)); path.write_bytes(original)
                path = out / 'after-chat.json'; original = path.read_bytes(); value = m.read(path)
                value['strix-2']['dropins'] = [{'path': 'UNREVIEWED'}]; put(path, value)
                reject(lambda: m.completion(initial, parent_pid, 0)); path.write_bytes(original)
                reject(lambda: m.plan(args, h))
        groups.append('actual-owned/discovered-inheritedEX/gated-WNOWAIT/hash-only-output/' + ('timeout-invalid-local-zero-no-remote-claim' if timeout else 'finish-stop-seven-int-idle-four-dropin-negatives/nonoverwrite'))
    return {'schema': 'GLM53_T2_LOCAL_SUPERVISOR_CPU_V1', 'status': 'PASS', 'groups': groups,
        'source_sha256': m.sha(source), 'test_sha256': m.sha(__file__), 'support_source_sha256': m.SUPPORT_SHA,
        'fixture_manifest_sha256': m.MANIFEST, 'frozen_parent_or_remote_helper_executed': False,
        'HTTP_SSH_GPU_service_calls': False, 'fake_receipts_are_not_authority': True, 'temporary_artifacts': str(root)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path(__file__).with_name('glm53-fp8-route-transpose-t2-supervisor.py'))
    args = p.parse_args(); print(json.dumps(checks(args.source.absolute()), sort_keys=True, indent=2))
