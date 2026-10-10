#!/usr/bin/env python3
"""Focused saved-report controls only: no child, lease, executable or peer operations."""
import argparse, ast, hashlib, importlib.util, json, shutil, sys, tempfile
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('bootstrap_supervisor_cpu', HERE/'bootstrap-supervisor-v2.py')
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

def refuse(call):
    try: call()
    except (AssertionError, KeyError, TypeError, ValueError): return
    raise AssertionError('EXPECTED_REFUSAL')
def save(p, v): p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(v))
def owner(directory, name, pid, boot):
    save(directory/(name+'-owner.json'), dict(pid=pid, birth=pid*10, boot=boot, pgid=pid, session=pid,
        argv_sha256='a'*64, exec_gate='Command cannot execute before fsynced ownership receipt'))
    save(directory/(name+'-descendants.json'), dict(births={str(pid):pid*10}, no_raw_commands=True))
    save(directory/(name+'-cleanup.json'), dict(status='PASS', remaining_owned_descendants=[],
        leader_reserved_until_cleanup=True))
with patch('subprocess.Popen', side_effect=AssertionError('NO_CHILD')), \
     patch('os.open', side_effect=AssertionError('NO_LEASE')), \
     patch('urllib.request.urlopen', side_effect=AssertionError('NO_HTTP')):
    manifest_sha = M.sha(M.F/'manifest.json')
    P, real_plan, source = M.checked(manifest_sha)
    assert source['child_or_lease_opened'] is False and source['lease_owner'] == 'PINNED_PARENT'
    refuse(lambda: M.checked('0'*64))
    assert set(real_plan['binary_paths']) == {'tcp-bootstrap'}
groups = ['actual_frozen_inventory_pins_default_no_child_lease_http_and_wrong_manifest_refusal']
# Load only the existing fixture-row function's AST, without running its test module.
tree = ast.parse((HERE/'test-bootstrap-cpu.py').read_text())
function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'success')
ns = {}; exec(compile(ast.Module(body=[function], type_ignores=[]), 'saved_cpu_rows', 'exec'), ns)
rows = ns['success']
with tempfile.TemporaryDirectory(prefix='glm53-bootstrap-supervisor-cpu-') as tmp:
    out = Path(tmp); plan = dict(real_plan, out=str(out))
    boot = '00000000-0000-0000-0000-000000000001'
    before = {host:dict(pid=100+rank,birth=1000+rank,boot=boot,dropins=[]) for rank,host in enumerate(M.HOSTS)}
    for name in ('before', 'after', 'after-chat', 'bootstrap-before-launch'): save(out/(name+'.json'), before)
    for name in ('idle-before', 'bootstrap-idle-before', 'idle-after', 'idle-after-chat'):
        save(out/(name+'.json'), dict(loads=[{k:0 for k in M.IDLE_KEYS}]))
    save(out/'production-chat.json', dict(choices=[dict(message=dict(content='42'), finish_reason='stop')]))
    lease = dict(inherited_fd=4,device=41,inode=123,same_open_description_EX=True,
        separate_shared_and_exclusive_opens_blocked=True)
    save(out/'lease-acquired.json', lease)
    save(out/'listener-precheck.json', dict(host='strix-3',
        source_sha256=hashlib.sha256(P.LISTENER_PRECHECK.encode()).hexdigest(),
        observation=dict(schema='GLM53_CPU_BOOTSTRAP_LISTENER_V1',
            ports=[dict(port=58621,listening=False),dict(port=58622,listening=False)]),lease=lease))
    save(out/'source-plan.json', plan)
    save(out/'controller-owner.json', dict(pid=1,birth=10,pgid=1,session=1,boot=boot,source_sha256=M.PARENT_SHA))
    names = {'command-001', *('bootstrap-'+host for host in M.HOSTS)}
    for n,name in enumerate(sorted(names)): owner(out/'owned',name,200+n,boot)
    save(out/'owned-zero-and-retained-lease.json', dict(aggregate=dict(status='PASS',
        remaining_owned_descendants=[]), individual_children=sorted(names), lease=lease))
    r = dict(status='PASS_CPU_BOOTSTRAP_COMPONENT', failures=[], cpu_bootstrap_only=True,
        gpu_rdma_correctness='UNASSESSED', checks={k:True for k in M.CHECKS},
        fd_closed_after_cleanup_attempts=True, production_service_changed=False,
        model_quality='UNASSESSED', physical_roofline='UNASSESSED', results=[])
    R = M.load('bootstrap_outer_saved_parser',M.F/'bootstrap-records.py')
    for rank,host in enumerate(M.HOSTS):
        e=out/('bootstrap-'+host+'-evidence');e.mkdir()
        files={'tcp-bootstrap':M.EXE_SHA,'remote-guardian.py':M.GUARDIAN_SHA,
            'bootstrap-records.py':M.sha(M.F/'bootstrap-records.py'),**M.OWNED}
        for name in files:
            src=M.EXE if name=='tcp-bootstrap' else M.F/name if name in ('remote-guardian.py','bootstrap-records.py') else P.load('saved_pinned_support',P.SUPPORT).B/'src'/name
            shutil.copyfile(src,e/name)
        p=dict(schema='GLM53_MSAR_REMOTE_NATIVE_V1',rank=rank,lane='bootstrap',boot=boot,
            seconds=300,bootstraps=plan['bootstraps']['bootstrap'],files=files)
        save(e/'plan.json',p);save(out/('bootstrap-'+host)/'plan.json',p)
        for name,pid in (('guardian',300+rank),('native',400+rank)):owner(e,name,pid,boot)
        save(e/'guardian-controller.json',dict(pid=300+rank,birth=(300+rank)*10,boot=boot,pgid=300+rank,session=300+rank))
        save(e/'launcher-controller.json',dict(pid=500+rank,birth=5000+rank,boot=boot,pgid=500+rank,session=500+rank))
        zero=dict(status='PASS',remaining_owned_descendants=[])
        save(e/'remote-result.json',dict(status='COMPLETE_NATIVE_RANK',exit=0,failure=None,rank=rank,
            lane='bootstrap',boot=boot,plan_sha256=M.sha(e/'plan.json'),records=rows(rank),cleanup=zero))
        save(e/'launcher-result.json',dict(status='CLOSED_NATIVE_GUARDIAN',exit=0,failure=None,
            cleanup=zero,unknown_output_sha256='a'*64))
        (e/'numeric.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in rows(rank)))
        r['results'].append(dict(lane='bootstrap',host=host,summary=R.complete(rows(rank),rank),
            remote_result_sha256=M.sha(e/'remote-result.json')))
    save(out/'parent-result.json',r)
    proof=M.parent_reports(P,plan);assert len(proof['four_remote_reports'])==4
    groups.append('all_four_saved_reports_source_files_controllers_health_lease_and_birth_ledgers_positive')
    def mutation(path, change):
        original=path.read_bytes()
        try:
            data=json.loads(original);change(data);save(path,data)
            refuse(lambda:M.parent_reports(P,plan))
        finally:path.write_bytes(original)
    mutation(out/'listener-precheck.json',lambda v:v['observation']['ports'][0].update(listening=True))
    mutation(out/'listener-precheck.json',lambda v:v['lease'].update(inode=999))
    mutation(out/'listener-precheck.json',lambda v:v.update(source_sha256='0'*64))
    mutation(out/'after-chat.json',lambda v:v[M.HOSTS[0]].update(boot='00000000-0000-0000-0000-000000000002'))
    mutation(out/'idle-after-chat.json',lambda v:v['loads'][0].update(num_active_tokens=1))
    mutation(out/'owned-zero-and-retained-lease.json',lambda v:v['lease'].update(same_open_description_EX=False))
    mutation(out/'owned/command-001-descendants.json',lambda v:v['births'].update({next(iter(v['births'])):1999}))
    mutation(out/'parent-result.json',lambda v:v.update(status='FAILED_NATIVE_COMPONENT'))
    mutation(out/'bootstrap-strix-3-evidence/launcher-result.json',lambda v:v.update(exit=False))
    mutation(out/'bootstrap-strix-3-evidence/native-cleanup.json',lambda v:v.update(remaining_owned_descendants=[400]))
    mutation(out/'bootstrap-strix-3-evidence/guardian-controller.json',lambda v:v.update(birth=1))
    mutation(out/'bootstrap-strix-3-evidence/plan.json',lambda v:v['files'].update({'tcp-bootstrap':'0'*64}))
    extra=out/'owned/extra-cleanup.json';save(extra,dict(status='PASS',remaining_owned_descendants=[]))
    refuse(lambda:M.parent_reports(P,plan));extra.unlink()
    missing=out/'bootstrap-strix-1-evidence/native-owner.json';old=missing.read_bytes();missing.unlink()
    refuse(lambda:M.parent_reports(P,plan));missing.write_bytes(old)
    assert M.parent_reports(P,plan)==proof
    groups.append('failed_arm_listener_birth_cleanup_missing_extra_source_health_and_lease_refusals')
p=argparse.ArgumentParser();p.add_argument('--receipt',type=Path);a=p.parse_args()
receipt=dict(schema='GLM53_MSAR_TCP_BOOTSTRAP_SUPERVISOR_CPU_V2',status='PASS_LOCAL_SOURCE_SAVED_SCHEMA_ONLY',
    groups=groups,count=len(groups),manifest_sha256=manifest_sha,supervisor_sha256=M.sha(HERE/'bootstrap-supervisor-v2.py'),
    test_sha256=M.sha(__file__),freezer_sha256=M.sha(HERE/'freeze-bootstrap-local-v2.py'),
    child_or_lease_opened=False,bootstrap_executable_invoked=False,peer_or_gpu_actions=False,
    live_ownership_and_health='UNASSESSED',original_native_arm='FAILED_UNCHANGED')
if a.receipt:
    with a.receipt.open('x')as f:f.write(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
print(json.dumps(receipt,sort_keys=True))
