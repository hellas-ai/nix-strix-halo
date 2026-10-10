#!/usr/bin/env python3
"""Finite CPU controls only: exact frozen ownership, fake local parent/receipts."""
import argparse
import contextlib
import hashlib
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
    spec = importlib.util.spec_from_file_location('b4_supervisor_cpu', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True)); path.chmod(0o600)


def fixture(m, g):
    approved = g / 'runs/codex-approved-fake'; holder = g / 'runs/codex-holder-fake'
    source = b'# CPU fixture controller, never executed\n'; pin = hashlib.sha256(source).hexdigest()
    for p in (approved / 'source.py', holder / 'controller-source.py'):
        p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(source); p.chmod(0o600)
    old = '11111111-1111-1111-1111-111111111111'; new = '22222222-2222-2222-2222-222222222222'
    before = {h: {'host': h, 'boot': old} for h in m.HOSTS}
    after = {h: dict(v, boot=new if h == 'strix-3' else old) for h, v in before.items()}
    result = {'status': 'PASS_SINGLE_RANK0_REBOOT_RECOVERY', 'controller_source_sha256': pin,
        'mode': 'execute-approved', 'reboot_hosts': ['strix-3'], 'actual_new_rank0_boot_attested': True,
        'production_health_qualified': True, 'failures': [], 'checks': {k: True for k in m.CHECKS}}
    approval = {'schema': 'GLM53_RANK0_REBOOT_APPROVAL_V1', 'approved': True,
        'reboot_hosts': ['strix-3'], 'controller_source_sha256': pin}
    zero = {'status': 'PASS', 'remaining_owned_descendants': []}
    children = {'individual_children': ['execute-approved', 'preflight'], 'owner_cleanup_bijection': True, 'aggregate': zero}
    lease = {'same_open_description_EX': True, 'separate_shared_and_exclusive_opens_blocked': True}
    values = {approved / 'result.json': result, approved / 'approval.json': approval,
        approved / 'before.json': before, approved / 'prepared-after-new-boot.json': after,
        approved / 'cleanup.json': {'local': zero, 'remote_errors': [],
            'remote_certificates': [{'name': 'fake', 'certificate': zero}]},
        holder / 'result.json': {'status': 'APPROVED_CONTROLLER_COMPLETED', 'failure': None,
            'holder_fd_closed_after_cleanup_attempt': True, 'explicit_unlock_performed': False,
            'cleanup': children, 'lease_id': 'CPU-ONLY'},
        holder / 'source-plan.json': {'controller_source_sha256': pin, 'wrapper_source_sha256': m.HOLDER_SOURCE,
            'namespaces': {'holder': str(holder), 'approved': str(approved)}},
        holder / 'owned-zero-and-retained-lease.json': dict(children, lease=lease, lease_id='CPU-ONLY'),
        holder / 'root-approval-pinned.json': approval}
    for p, v in values.items(): put(p, v)
    return SimpleNamespace(recovery_result=approved / 'result.json', recovery_result_sha256=m.sha(approved / 'result.json'),
        recovery_holder=holder / 'result.json', recovery_holder_sha256=m.sha(holder / 'result.json'),
        recovery_controller_sha256=pin), values


def reject(fn):
    try: fn()
    except (ValueError, KeyError, FileNotFoundError): return
    raise AssertionError('Expected fail-closed refusal')


def checks(source):
    m = load(source); manifest = m.bundle(); actual_support = m.support()
    root = Path(tempfile.mkdtemp(prefix='glm53-b4-supervisor-cpu-'))
    completed = []

    # Default mode must validate artifacts without opening a lease or child.
    g = root / 'plan'; args, values = fixture(m, g)
    with patch.object(m, 'G', g), patch.object(m, 'RUN_OUT', g / 'runs/codex-serial-prefix-control-v4'), \
         patch.object(m, 'SUPERVISOR_OUT', g / 'runs/codex-serial-prefix-control-v4-supervisor'), \
         patch.object(m.fcntl, 'flock', side_effect=AssertionError('DEFAULT_FLOCK_FORBIDDEN')):
        assert m.plan(args)['lease_or_child_opened'] is False
        assert not m.SUPERVISOR_OUT.exists() and not m.RUN_OUT.exists()
        for path, field, bad in ((args.recovery_result, 'status', 'FAIL_SINGLE_RANK0_REBOOT_RECOVERY'),
                (args.recovery_result, 'controller_source_sha256', '0' * 64),
                (args.recovery_holder, 'failure', {'type': 'CPU_INVALID'})):
            value = dict(values[path], **{field: bad}); put(path, value)
            reject(lambda: m.recovery(args)); put(path, values[path])
        p = args.recovery_result.parent / 'prepared-after-new-boot.json'
        mutated = dict(values[p]); mutated['strix-1'] = dict(mutated['strix-1'], boot=mutated['strix-3']['boot'])
        put(p, mutated); reject(lambda: m.recovery(args)); put(p, values[p])
        m.SUPERVISOR_OUT.mkdir(); reject(lambda: m.plan(args))
    completed.append('actual53-file-bundle/default-no-lease-or-child/recovery-source-status-peer-boot-holder-refusals')

    # These are actual gated CPU children. No real controller, HTTP, SSH, GPU or
    # frozen transport entrypoint runs. Only its Owned + extracted lease run.
    for timeout in (False, True):
        g = root / ('timeout' if timeout else 'child'); args, _ = fixture(m, g)
        out = g / 'runs/codex-serial-prefix-control-v4'; supervisor = g / 'runs/codex-serial-prefix-control-v4-supervisor'
        g.joinpath('cluster.lock').touch(); fake = g / 'fake-bundle'; fake.joinpath('src').mkdir(parents=True)
        code = '''import argparse,fcntl,hashlib,json,os,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('action');p.add_argument('--bundle');p.add_argument('--manifest-sha256');p.add_argument('--out');p.add_argument('--lock-fd',type=int);a=p.parse_args()
supervisor=Path(SUPERVISOR);assert (supervisor/'controller-owner.json').is_file()
assert (supervisor/'owned/b4-parent-owner.json').is_file()
lock=Path(LOCK)
for kind in (fcntl.LOCK_SH,fcntl.LOCK_EX):
 with lock.open('rb') as distinct:
  try:fcntl.flock(distinct,kind|fcntl.LOCK_NB)
  except BlockingIOError:pass
  else:raise AssertionError('Inherited EX absent')
fcntl.flock(a.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB);s=os.fstat(a.lock_fd)
assert not TIMEOUT or time.sleep(30)
out=Path(a.out);out.mkdir()
owner=json.loads((supervisor/'owned/b4-parent-owner.json').read_text())
lease=dict(inherited_fd=a.lock_fd,device=s.st_dev,inode=s.st_ino,separate_shared_and_exclusive_opens_blocked=True,same_open_description_EX=True)
value={k:owner[k] for k in ('pid','birth','boot')};value.update(manifest_sha256=a.manifest_sha256,source_sha256=TRANSPORT_PIN,caller_lease=lease)
(out/'controller-owner.json').write_text(json.dumps(value))
boots=json.loads((supervisor/'source-plan.json').read_text())['recovery']['recovered_boots']
owned=out/'owned';owned.mkdir()
for n in (1,2):
 result=out/('snapshot-stage-'+str(n)+'.json');result.write_text(json.dumps({h:dict(boot=b) for h,b in boots.items()}))
 argv=[PYTHON,str(Path(a.bundle)/'src/transport.py'),'worker','--bundle',a.bundle,'--manifest-sha256',a.manifest_sha256,'--out',a.out,'--lock-fd',str(a.lock_fd),'--operation','snapshot','--result',str(result)]
 stem='worker-snapshot-'+result.stem
 (owned/(stem+'-owner.json')).write_text(json.dumps(dict(ppid=owner['pid'],boot=owner['boot'],argv_sha256=hashlib.sha256(json.dumps(argv,separators=(',',':')).encode()).hexdigest())))
 (owned/(stem+'-cleanup.json')).write_text(json.dumps(dict(status='PASS',remaining_owned_descendants=[],leader_reserved_until_cleanup=True)))
(out/'parent-result.json').write_text(json.dumps(dict(qualified_completed_control=True,status='COMPLETE_SERIAL_COHORT',failures=[],restoration_checks_attempted_independently=True,numeric_cohort_pass=True)))
print('CPU_SENTINEL_STDOUT');print('CPU_SENTINEL_STDERR',file=__import__('sys').stderr)
'''
        prefix = '\n'.join(f'{k}={v!r}' for k, v in {'SUPERVISOR': str(supervisor), 'LOCK': str(g / 'cluster.lock'),
            'TIMEOUT': timeout, 'TRANSPORT_PIN': m.PINS['src/transport.py'], 'PYTHON': manifest['interpreters']['local_python']['path']}.items()) + '\n'
        fake.joinpath('src/transport.py').write_text(prefix + code)
        with patch.object(m, 'G', g), patch.object(m, 'B', fake), patch.object(m, 'RUN_OUT', out), \
             patch.object(m, 'SUPERVISOR_OUT', supervisor), patch.object(m, 'bundle', return_value=manifest), \
             patch.object(m, 'support', return_value=actual_support), patch.object(m, 'SECONDS', .05 if timeout else 5):
            actual_support[1].diagnostic_known = {}
            with contextlib.redirect_stdout(io.StringIO()): result = m.run(args)
            receipt = m.read(supervisor / 'result.json')
            assert result == (1 if timeout else 0)
            assert receipt['status'] == ('SUPERVISOR_FAILED' if timeout else 'B4_COMPLETED_NUMERIC_PASS')
            assert receipt['local_owned_zero'] is True and receipt['explicit_unlock_performed'] is False
            assert receipt['remote_closure_claim'] is (not timeout)
            assert m.read(supervisor / 'owned/b4-parent-cleanup.json')['leader_reserved_until_cleanup'] is True
            assert m.read(supervisor / 'owned-zero-and-retained-lease.json')['lease']['same_open_description_EX'] is True
            for p in supervisor.rglob('*.json*'):
                assert b'CPU_SENTINEL_' not in p.read_bytes()
            with (g / 'cluster.lock').open('rb') as lock:
                m.fcntl.flock(lock, m.fcntl.LOCK_EX | m.fcntl.LOCK_NB)
            if not timeout:
                prior = {str(p): p.read_bytes() for p in supervisor.rglob('*') if p.is_file()}
                reject(lambda: m.plan(args)); assert all(Path(p).read_bytes() == raw for p, raw in prior.items())
                cert = supervisor / 'owned/b4-parent-cleanup.json'; old = cert.read_bytes(); cert.unlink()
                reject(lambda: m.ledger(supervisor / 'owned')); cert.write_bytes(old)
                initial = m.read(supervisor / 'source-plan.json'); parent = m.read(out / 'controller-owner.json')
                fd = m.read(supervisor / 'lease-acquired.json')['inherited_fd']
                snapshot = out / 'snapshot-stage-1.json'; original = snapshot.read_bytes()
                changed = m.read(snapshot); changed['strix-3']['boot'] = '33333333-3333-3333-3333-333333333333'
                put(snapshot, changed); reject(lambda: m.snapshot_binding(fd, initial, parent)); snapshot.write_bytes(original)
                worker = out / 'owned/worker-snapshot-snapshot-stage-1-owner.json'; original = worker.read_bytes()
                changed = m.read(worker); changed['argv_sha256'] = '0' * 64
                put(worker, changed); reject(lambda: m.snapshot_binding(fd, initial, parent)); worker.write_bytes(original)
        completed.append('actual-owned-inheritedEX-durable-gate-WNOWAIT-closure/' + ('timeout-failure-no-remote-claim' if timeout else 'hashed-streams-freshness-missing-cleanup-refusal'))
    return {'schema': 'GLM53_B4_LOCAL_SUPERVISOR_CPU_V1', 'status': 'PASS', 'groups': completed,
        'source_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        'test_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'bundle_manifest_sha256': m.MANIFEST, 'support_pins': m.PINS,
        'actual_B4_entrypoint_or_controller_run': False, 'HTTP_SSH_GPU_service_calls': False,
        'fake_receipts_are_not_authority': True, 'temporary_artifacts': str(root)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path(__file__).with_name('glm53-serial-prefix-v4-supervisor.py'))
    args = p.parse_args(); print(json.dumps(checks(args.source.absolute()), sort_keys=True, indent=2))
