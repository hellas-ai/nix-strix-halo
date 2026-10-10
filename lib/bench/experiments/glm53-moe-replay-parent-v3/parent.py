#!/usr/bin/env python3
"""Root-owned serial captured replay; default is a CPU-only unbound plan."""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import sys
import uuid

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
OPS = G/'codex/stream-reference-fixture-v1/parent-arm.py'
OPS_SHA = '47dbbdb212953b6b4a8f8390bfe97b433ac7bb6098b24aaa647433ca17355e4c'
OPS_GUARD_SHA = 'aafb91568ee50c9eeb85e084f64187c595a4c6b02353b526c75d13ec30c7f549'
COMPONENT = HERE.parent/'glm53-moe-operand-route-axis-v3/component.py'
COMPONENT_SHA = 'c9dddfb66ebaefafd6d9686897b7cb043a7616f10b66ef9f29b58df428a788df'
RUNTIME = '/nix/store/0wm0d9hfnj9fz6kkr3l18a6hir5h5z47-sglang-rocm-gfx1151-moe-operands-0.5.20'
RANK_HOST = {0:'strix-3', 1:'strix-4', 2:'strix-2', 3:'strix-1'}
CALLER_SECONDS = 10200


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def fresh(path):
    assert path.is_absolute() and not path.exists()
    assert not any(p.is_symlink() for p in (path,*path.parents)), 'OUTPUT_SYMLINK'


def write(path,value):
    with path.open('x') as file:
        json.dump(value,file,sort_keys=True,indent=2,allow_nan=False);file.write('\n');file.flush();os.fsync(file.fileno())


def ref(path):return {'path':str(path),'sha256':sha(path)}


def bound(args):
    # All actual input/identity/scope/native/output bindings precede lock or ownership work.
    assert args.plan is not None and args.plan_sha256 and args.label is not None, 'UNBOUND_PARENT_INPUT_OUTPUT'
    assert args.plan.is_absolute() and re.fullmatch('[0-9a-f]{64}',args.plan_sha256)
    assert not any(p.is_symlink() for p in (args.plan,*args.plan.parents))
    assert sha(args.plan)==args.plan_sha256, 'BOUND_PLAN_HASH'
    assert re.fullmatch('codex-[a-z0-9_-]+',args.label)
    out=G/'runs'/args.label;fresh(out)
    assert sha(COMPONENT)==COMPONENT_SHA, 'COMPONENT_SOURCE'
    component=load(COMPONENT,'moe_replay_component')
    plan=component.parse(args.plan.read_bytes())
    assert plan['runtime']==RUNTIME and plan['bindings']['baseline_all_ranks'] is None, 'PARENT_OWNS_BASELINE_GATE'
    prepared=component.preflight(plan)
    assert sha(OPS)==OPS_SHA and sha(OPS.with_name('remote-guardian.py'))==OPS_GUARD_SHA
    return component,plan,prepared,out


def validate_candidate(report,rank,prepared,plan):
    assert report['schema']=='GLM53_MOE_CAPTURED_ROUTE_AXIS_REPLAY_V1'
    assert report['status']=='PASS_EAGER_CAPTURED_ROUTE_AXIS_COMPONENT'
    assert type(report['rank']) is int and report['rank']==rank and report['input_id']==prepared['input_id']
    expected={tuple(p['key']):hashlib.sha256(p['fields']['baseline_gate_up']['raw']).hexdigest() for p in prepared['packets'][rank]}
    def equality(row):
        assert isinstance(row['key'],list) and len(row['key'])==3 and type(row['key'][0]) is str
        assert all(type(v) is int for v in row['key'][1:])
        key=tuple(row['key']);assert key in expected
        assert row['bitwise_equal'] is True and type(row['mismatched_elements']) is int and row['mismatched_elements']==0
        assert type(row['nonfinite_elements']) is int and row['nonfinite_elements']==0 and row['first_differences']==[]
        assert row['captured_sha256']==row['actual_sha256']==expected[key]
    for name in ('packets','candidate_packets'):
        rows=report[name];assert len(rows)==48 and {tuple(r['key']) for r in rows}==set(expected)
        for row in rows:equality(row)
    groups=report['timings'];conditions=plan['timing']['conditions']
    assert len(groups)==96 and {(tuple(r['key']),r['condition']) for r in groups}=={(k,c) for k in expected for c in conditions}
    def sample(row,key,label):
        assert row['label']==label and type(row['microseconds']) in (float,int) and math.isfinite(row['microseconds']) and row['microseconds']>=0
        if label!='empty':equality(dict(row,key=list(key)))
    for group in groups:
        key=tuple(group['key']);rows=group['samples'];assert len(rows)==32
        for i,row in enumerate(rows):
            assert type(row['quartet']) is int and row['quartet']==i//4 and type(row['order']) is int and row['order']==i%4
            sample(row,key,'ABBA'[i%4])
        controls=group['controls'];assert len(controls)==8
        for i,control in enumerate(controls):
            kind='AA' if i<4 else 'empty'
            assert control['kind']==kind and type(control['pair']) is int and control['pair']==i%4
            assert len(control['samples'])==(2 if kind=='AA' else 1)
            for row in control['samples']:sample(row,key,'A' if kind=='AA' else 'empty')
    assert type(report['torch_peak_allocated_bytes']) is int and report['torch_peak_allocated_bytes']<=plan['device_working_bytes_limit']


def lane(P,out,component_plan,input_id,rank,mode):
    directory=out/f'{mode}-rank-{rank}';directory.mkdir()
    fixture=directory/'fixture';fixture.mkdir()
    helper=HERE/'remote-helper.py';guardian=HERE/'remote-guardian.py'
    shutil.copyfile(helper,fixture/'remote-helper.py');shutil.copyfile(guardian,directory/'remote-guardian.py')
    wrapper=dict(schema='GLM53_MOE_REPLAY_GUARDIAN_PLAN_V1',runtime=RUNTIME,remote_helper_sha256=sha(helper),
        component_source=ref(COMPONENT),component_plan=ref(component_plan),rank=rank,mode=mode,input_id=input_id)
    write(fixture/'plan.json',wrapper)
    remote='/tmp/glm53-fp8-scale-'+out.name+'-'+mode+'-r'+str(rank)+'-'+uuid.uuid4().hex[:8]
    write(directory/'lane.json',dict(host=RANK_HOST[rank],rank=rank,mode=mode,remote=remote,wrapper=ref(fixture/'plan.json')))
    host=RANK_HOST[rank];created=False;launched=False;errors=[]
    def ssh(argv,name,seconds,allow=False):return P.run([*P.SSH,host,shlex.join(argv)],directory/name,seconds,allow_nonzero=allow)
    try:
        ssh(['mkdir','-m','700',remote],'mkdir.log',12);created=True
        P.run([*P.SCP,'-r',str(fixture),host+':'+remote+'/fixture'],directory/'copy-fixture.log',25)
        P.run([*P.SCP,str(directory/'remote-guardian.py'),host+':'+remote+'/remote-guardian.py'],directory/'copy-guardian.log',12)
        pins={remote+'/fixture/remote-helper.py':sha(helper),remote+'/fixture/plan.json':sha(fixture/'plan.json'),remote+'/remote-guardian.py':sha(guardian),str(COMPONENT):sha(COMPONENT),str(component_plan):sha(component_plan)}
        code='import hashlib;from pathlib import Path;pins='+repr(pins)+';assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in pins.items());print("Pinned replay source PASS")'
        ssh([P.PYTHON,'-c',code],'remote-pins.log',15)
        P.idle(directory/'idle-immediately-before.json')
        launched=True
        status=ssh(['env','NIX_PYTHONPATH=','PYTHONDONTWRITEBYTECODE=1',P.PYTHON,remote+'/remote-guardian.py','launch','--out',remote,
            '--helper-sha',sha(helper),'--plan-sha',sha(fixture/'plan.json')],'launch.log',510,True)
        assert status==0,'NATIVE_LAUNCH_EXIT'
    except BaseException as error:errors.append(dict(phase='lane',error_class=type(error).__name__,error_sha256=hashlib.sha256(str(error).encode()).hexdigest()))
    finally:
        if launched:
            try:ssh([P.PYTHON,remote+'/remote-guardian.py','stop','--out',remote],'stop.log',30)
            except BaseException as error:errors.append(dict(phase='remote-cleanup',error_class=type(error).__name__))
        if created:
            try:P.run([*P.SCP,'-r',host+':'+remote,str(directory/'remote-evidence')],directory/'fetch.log',45)
            except BaseException as error:errors.append(dict(phase='fetch',error_class=type(error).__name__))
        write(directory/'lane-result.json',dict(errors=errors,launched=launched,created=created))
    assert not errors,'LANE_FAILED_SEE_TYPED_RECEIPTS'
    receipt=json.loads((directory/'remote-evidence/remote-result.json').read_text())
    assert receipt['execution_status']=='COMPLETED' and type(receipt['fixture_exit']) is int and receipt['fixture_exit']==0
    assert receipt['cleanup']['status']=='PASS' and receipt['cleanup']['remaining_owned_descendants']==[]
    result=directory/'remote-evidence/gpu.json'
    assert result.read_bytes()==(directory/'remote-evidence/native-output/result.json').read_bytes()
    report=json.loads(result.read_text())
    assert report['rank']==rank and report['input_id']==input_id
    assert type(report['torch_peak_allocated_bytes']) is int and report['torch_peak_allocated_bytes']<=2147483648
    assert report['progress_sha256']==sha(directory/'remote-evidence/native-output/progress.jsonl')
    return result


def aggregate(P,out):
    owner=P.local_ownership();controller=owner.process(os.getpid())
    assert controller and controller['pid']>1 and controller['pid']==controller['pgid']==controller['session'], 'DEDICATED_POSITIVE_CONTROLLER_REQUIRED'
    owners={str(p.relative_to(out)).removesuffix('.owner.json') for p in out.rglob('*.owner.json') if 'remote-evidence' not in p.parts}
    cleanups={str(p.relative_to(out)).removesuffix('.cleanup.json') for p in out.rglob('*.cleanup.json') if 'remote-evidence' not in p.parts}
    known={}
    for name in sorted(owners):
        row=json.loads((out/(name+'.owner.json')).read_text())
        assert type(row['pid']) is int and row['pid']>1 and row['pid']!=controller['pid']
        assert type(row['birth']) is int and row['birth']>0 and row['ppid']==controller['pid']
        assert row['pid']==row['pgid']==row['session'], 'ACTUAL_OWNED_LEDGER_IDENTITY'
        assert row['pid'] not in known or known[row['pid']]==row['birth'], 'LEDGER_PID_BIRTH_COLLISION'
        known[row['pid']]=row['birth']
    def scan_children():
        current=owner.process(controller['pid'])
        assert current and current['birth']==controller['birth'], 'CONTROLLER_IDENTITY_CHANGED'
        selected=owner.scan(controller['pid'],known)
        # The positive controller is a scope anchor, never a cleanup target.
        assert selected.get(controller['pid'],{}).get('birth')==controller['birth'], 'CONTROLLER_SCAN_ANCHOR'
        selected.pop(controller['pid']);known.pop(controller['pid'],None)
        assert all(pid>1 and pid!=controller['pid'] for pid in selected), 'INVALID_CLEANUP_TARGET'
        return selected
    remaining=scan_children();errors=[];attempts=[]
    if remaining:
        row=min(remaining.values(),key=lambda value:value['birth'])
        try:
            receipt=owner.cleanup(row['pid'],known);receipt.pop('leader_reserved_until_cleanup',None)
            attempts.append(dict(anchor=row,receipt=receipt,anchor_reservation_claim='NOT_ASSERTED'))
            assert receipt['status']=='PASS' and receipt['remaining_owned_descendants']==[]
        except BaseException as error:errors.append(type(error).__name__)
    remaining=scan_children()
    receipts=[json.loads((out/(name+'.cleanup.json')).read_text()) for name in sorted(cleanups)]
    passed=not errors and not remaining and owners==cleanups and all(r['status']=='PASS' and r['remaining_owned_descendants']==[] for r in receipts)
    result=dict(status='PASS' if passed else 'FAIL',remaining_owned_descendants=list(remaining.values()),errors=errors,
        attempts=attempts,owner_count=len(owners),cleanup_count=len(cleanups),ledger_bijection=owners==cleanups,
        controller_anchor=controller,controller_selected_for_cleanup=False,anchor_reservation_claim='NOT_ASSERTED')
    write(out/'aggregate-cleanup.json',result);return passed


def execute(args):
    component,plan,prepared,out=bound(args)
    assert args.campaign_lock_held,'CALLER_RETAINED_EX_REQUIRED'
    P=load(OPS,'reviewed_stream_ops');lock=P.lock_attested()
    out.mkdir();source=out/'src';source.mkdir()
    for name in ('parent.py','remote-helper.py','remote-guardian.py'):shutil.copyfile(HERE/name,source/name)
    shutil.copyfile(args.plan,out/'baseline-plan.json')
    write(out/'lock-attestation.json',lock)
    O=P.local_ownership();write(out/'parent-owner.json',dict(**O.process(os.getpid()),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),source=ref(source/'parent.py')))
    failures=[];before=None;reports={};checks={k:False for k in ('all_four_baselines','all_four_candidates','unchanged_four_identities','exact42_stop','strict_idle','owned_zero')}
    def error(phase,exc):failures.append(dict(phase=phase,error_class=type(exc).__name__,error_sha256=hashlib.sha256(str(exc).encode()).hexdigest()))
    def interrupted(signum,frame):raise RuntimeError('Parent interrupted '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        P.idle(out/'idle-before.json');before=P.snapshot(out,'before')
        for rank in range(4):
            P.idle(out/f'idle-baseline-{rank}.json');assert P.snapshot(out,f'before-baseline-{rank}')==before
            reports[str(rank)]=ref(lane(P,out,out/'baseline-plan.json',prepared['input_id'],rank,'baseline'))
            P.wait_idle(out/f'idle-after-baseline-{rank}.json');assert P.snapshot(out,f'after-baseline-{rank}')==before
        gate_path=out/'all-rank-baseline.json';write(gate_path,dict(schema='GLM53_MOE_BASELINE_ALL_RANKS_V1',status='PASS_ALL_CAPTURED_BASELINES',reports=reports))
        component.baseline_gate(ref(gate_path),prepared['input_id'],prepared['packets']);checks['all_four_baselines']=True
        candidate=copy.deepcopy(plan);candidate['bindings']['baseline_all_ranks']=ref(gate_path)
        candidate_path=out/'candidate-plan.json';write(candidate_path,candidate)
        qualified=component.preflight(candidate,candidate=True);assert qualified['input_id']==prepared['input_id']
        for rank in range(4):
            P.idle(out/f'idle-candidate-{rank}.json');assert P.snapshot(out,f'before-candidate-{rank}')==before
            result=lane(P,out,candidate_path,prepared['input_id'],rank,'candidate')
            validate_candidate(component.parse(result.read_bytes()),rank,prepared,plan)
            P.wait_idle(out/f'idle-after-candidate-{rank}.json');assert P.snapshot(out,f'after-candidate-{rank}')==before
        checks['all_four_candidates']=True
    except BaseException as exc:error('component',exc)
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
        def chat():
            P.chat42(out/'production-chat.json');data=json.loads((out/'production-chat.json').read_text())
            assert len(data['choices'])==1 and data['choices'][0]['finish_reason']=='stop';checks['exact42_stop']=True
        for phase,operation in [('idle-after',lambda:P.wait_idle(out/'idle-after.json')),('after',lambda:P.snapshot(out,'after')),
            ('chat42',chat),('idle-after-chat',lambda:P.wait_idle(out/'idle-after-chat.json')),('after-chat',lambda:P.snapshot(out,'after-chat'))]:
            try:
                value=operation()
                if phase in ('after','after-chat'):
                    assert before is not None and value==before
                    if phase=='after-chat':checks['unchanged_four_identities']=True
                if phase=='idle-after-chat':checks['strict_idle']=True
            except BaseException as exc:error(phase,exc)
        try:checks['owned_zero']=aggregate(P,out)
        except BaseException as exc:error('aggregate-cleanup',exc)
        status='PASS_CAPTURED_COMPONENT_AND_HEALTH' if not failures and all(checks.values()) else 'FAIL_CAPTURED_COMPONENT_PARENT'
        write(out/'parent-result.json',dict(schema='GLM53_MOE_REPLAY_PARENT_RESULT_V1',status=status,checks=checks,failures=failures,
            caller_lock_required_until_return=True,caller_outer_seconds=CALLER_SECONDS,service_changed=False,
            physical_roofline_model_quality_or_end_to_end='UNASSESSED',fleet_exclusive=False))
        print(json.dumps(dict(out=str(out),status=status)))
    return 0 if status=='PASS_CAPTURED_COMPONENT_AND_HEALTH' else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--campaign-lock-held',action='store_true');parser.add_argument('--plan',type=Path)
    parser.add_argument('--plan-sha256');parser.add_argument('--label');args=parser.parse_args()
    if not args.run:
        print(json.dumps(dict(status='LOCAL_SOURCE_PLAN_ONLY',capture_identity_scope_native_output_bindings=None,runtime=RUNTIME,
            rank_host=RANK_HOST,native_seconds=450,guardian_seconds=480,caller_outer_seconds=CALLER_SECONDS,lease_or_children_created=False)))
        return 0
    return execute(args)


if __name__=='__main__':raise SystemExit(main())
