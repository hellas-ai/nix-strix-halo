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
COMPONENT = HERE.parent/'glm53-moe-expert-pair-bn1-component-v1/component.py'
COMPONENT_SHA = 'e6bbb62f31a1ca2a39f65151a9e2339044870bb1eb464ebfdcef2d8f28b2bca8'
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


def validate_compiler(report, directory=None, candidate=False):
    evidence=report['compiled_kernels']
    assert set(evidence)=={'schema','kernels','unavailable_launch_result_roles','occupancy','native_counters_used','extra_native_queries','bytes_bound','specialization_bound'}
    assert evidence['schema']=='GLM53_MOE_COMPILED_HOST_EVIDENCE_V1' and evidence['occupancy']=='UNASSESSED'
    assert evidence['native_counters_used'] is False and evidence['extra_native_queries'] is False
    assert type(evidence['bytes_bound']) is int and evidence['bytes_bound']==67108864
    assert type(evidence['specialization_bound']) is int and evidence['specialization_bound']==12
    rows=evidence['kernels'];assert type(rows) is list and len(rows)<=12
    unavailable=evidence['unavailable_launch_result_roles']
    assert type(unavailable) is list and unavailable==sorted(set(unavailable)) and all(v in ('baseline','metadata','paired') for v in unavailable)
    roles=set(unavailable);total=0
    for row in rows:
        assert set(row)=={'role','attributes','artifacts'} and row['role'] in ('baseline','metadata','paired');roles.add(row['role'])
        assert set(row['attributes'])=={'n_regs','n_spills','shared','num_warps'}
        for value in row['attributes'].values():
            assert set(value)=={'status','value'}
            if value['status']=='UNAVAILABLE':assert value['value'] is None
            else:assert value['status']=='OBSERVED_HOST_ATTRIBUTE' and type(value['value']) is int and 0<=value['value']<=1048576
        assert set(row['artifacts'])=={'amdgcn','hsaco'}
        for kind,value in row['artifacts'].items():
            assert set(value)=={'status','ref'}
            if value['status']=='UNAVAILABLE':assert value['ref'] is None;continue
            assert value['status']=='OBSERVED_COMPILE_ARTIFACT'
            ref=value['ref'];assert set(ref)=={'path','sha256','bytes'}
            assert type(ref['sha256']) is str and re.fullmatch('[0-9a-f]{64}',ref['sha256'])
            assert ref['path']=='compiler/'+row['role']+'-'+ref['sha256']+'.'+kind
            assert type(ref['bytes']) is int and 0<ref['bytes']<=16777216;total+=ref['bytes']
            if directory is not None:
                path=directory/ref['path']
                assert path.is_file() and not any(p.is_symlink() for p in (path,path.parent))
                assert path.stat().st_size==ref['bytes'] and sha(path)==ref['sha256']
    assert total<=67108864 and roles==({'baseline','metadata','paired'} if candidate else {'baseline'}), 'COMPILED_ROLE_OR_BOUND'


def validate_report(report,rank,prepared,plan,candidate):
    validate_compiler(report,candidate=candidate)
    assert report['schema']==('GLM53_MOE_CAPTURED_EXPERT_PAIR_REPLAY_V1' if candidate else 'GLM53_MOE_CAPTURED_BASELINE_REPLAY_V2')
    assert report['status']==('PASS_REPEAT16_CAPTURED_EXPERT_PAIR_COMPONENT' if candidate else 'PASS_CAPTURED_GATE_UP_BITWISE')
    assert type(report['rank']) is int and report['rank']==rank and report['input_id']==prepared['input_id']
    assert report['graph_events']==plan['graph_events'] and report['timing_contract']==plan['timing']
    assert report['graph_api_sources']==plan['graph_api_sources']
    assert report['device_working_bytes_limit']==plan['device_working_bytes_limit']
    assert type(report['torch_peak_allocated_bytes']) is int and 0<=report['torch_peak_allocated_bytes']<=plan['device_working_bytes_limit']
    packets={tuple(p['key']):p for p in prepared['packets'][rank]}
    expected={k:hashlib.sha256(p['fields']['baseline_gate_up']['raw']).hexdigest() for k,p in packets.items()}
    def key(row):
        assert type(row['key']) is list and len(row['key'])==3 and type(row['key'][0]) is str
        assert all(type(v) is int for v in row['key'][1:])
        value=tuple(row['key']);assert value in expected;return value
    def equality(row):
        k=key(row)
        assert row['bitwise_equal'] is True and type(row['mismatched_elements']) is int and row['mismatched_elements']==0
        assert type(row['nonfinite_elements']) is int and row['nonfinite_elements']==0 and row['first_differences']==[]
        assert row['captured_sha256']==row['actual_sha256']==expected[k]
    calls=load(COMPONENT.with_name('call-adapter.py'),'pair_evidence_validator')
    def metadata(row,k):
        expected_evidence=calls.expected_evidence(packets[k])
        assert row['metadata_evidence']==expected_evidence
        # JSON identity rejects bool-as-int and extra/missing keys, too.
        assert json.dumps(row['metadata_evidence'],sort_keys=True,allow_nan=False)==json.dumps(expected_evidence,sort_keys=True,allow_nan=False)
    def graph_sample(row,empty=False):
        count=0 if empty else 16
        assert type(row['repeat_count']) is int and row['repeat_count']==count
        whole=row['graph_microseconds'];assert type(whole) in (int,float) and math.isfinite(whole) and (whole>=0 if empty else whole>0)
        paired='metadata_evidence' in row
        average=row['logical_call_average_microseconds' if paired else 'kernel_average_microseconds']
        assert ('kernel_average_microseconds' not in row) if paired else ('logical_call_average_microseconds' not in row)
        if empty:assert average is None
        else:assert type(average) in (int,float) and average==whole/16
    def graph_packet(row):
        k=key(row);equality(row);graph_sample(row)
        kernels=16*calls.CandidateCall.kernel_nodes_per_call(packets[k]) if 'metadata_evidence' in row else 16
        expected_topology=dict(node_count=kernels+2,event_record_nodes=2,kernel_nodes=kernels,edges=kernels+1,
            retained_event_handles_match=True,linear_event_kernel_event_chain=True)
        assert row['topology']==expected_topology and all(type(row['topology'][k]) is type(v) for k,v in expected_topology.items())
        assert row['output_sentinel_overwritten'] is True and row['route_geometry']==packets[k]['route_geometry']
        if 'metadata_evidence' in row:
            metadata(row,k)
            sentinel=True if packets[k]['M']==4 else None
            assert row['metadata_sentinel_overwritten'] is sentinel
    names=['packets','graph_baseline_packets']+(['candidate_packets','graph_candidate_packets'] if candidate else [])
    for name in names:
        rows=report[name];assert len(rows)==48 and {key(r) for r in rows}==set(expected)
        for row in rows:
            equality(row)
            if name.startswith('graph_'):graph_packet(row)
            if name=='packets':assert row['route_geometry']==packets[key(row)]['route_geometry']
            if name in ('candidate_packets','graph_candidate_packets'):metadata(row,key(row))
            else:assert 'metadata_evidence' not in row
    def sample(row,k,label):
        assert row['label']==label;graph_sample(row,label=='empty')
        if label!='empty':equality(dict(row,key=list(k)))
        if label=='B':metadata(row,k)
        else:assert 'metadata_evidence' not in row
    if candidate:
        groups=report['timings'];conditions=plan['timing']['conditions']
        assert len(groups)==96 and {(key(r),r['condition']) for r in groups}=={(k,c) for k in expected for c in conditions}
        for group in groups:
            k=key(group);rows=group['samples'];assert len(rows)==32
            for i,row in enumerate(rows):
                assert type(row['quartet']) is int and row['quartet']==i//4 and type(row['order']) is int and row['order']==i%4
                sample(row,k,'ABBA'[i%4])
            controls=group['controls'];assert len(controls)==8
            for i,control in enumerate(controls):
                kind='AA' if i<4 else 'empty'
                assert control['kind']==kind and type(control['pair']) is int and control['pair']==i%4
                assert len(control['samples'])==(2 if kind=='AA' else 1)
                for row in control['samples']:sample(row,k,'A' if kind=='AA' else 'empty')
    if candidate:
        controls=load(COMPONENT.with_name('route-controls.py'),'pair_route_controls')
        original=next(p for p in prepared['packets'][rank] if p['M']==4)
        expected_controls=controls.make(original)
        rows=report['route_controls'];assert len(rows)==len(expected_controls)==4
        for row,p in zip(rows,expected_controls,strict=True):
            assert set(row)=={'schema','case','key','reference_scope','input_sha256','output_sentinel_overwritten',
                'inactive_positive_zero_elements','reference_inactive_positive_zero_elements','metadata_evidence',
                'bitwise_equal','mismatched_elements','nonfinite_elements','first_differences','baseline_reference_sha256','actual_sha256'}
            assert row['schema']=='GLM53_MOE_PAIR_SYNTHETIC_CONTROL_V1' and row['case']==p['control_case'] and row['key']==p['key']
            assert row['reference_scope']=='ORIGINAL_BASELINE_ON_CLONED_ROUTES' and row['input_sha256']==controls.input_hash(p)
            assert row['metadata_evidence']==calls.expected_evidence(p)
            assert json.dumps(row['metadata_evidence'],sort_keys=True,allow_nan=False)==json.dumps(calls.expected_evidence(p),sort_keys=True,allow_nan=False)
            assert row['bitwise_equal'] is True and row['output_sentinel_overwritten'] is True
            assert type(row['mismatched_elements']) is int and row['mismatched_elements']==0
            assert type(row['nonfinite_elements']) is int and row['nonfinite_elements']==0 and row['first_differences']==[]
            assert type(row['actual_sha256']) is str and re.fullmatch('[0-9a-f]{64}',row['actual_sha256'])
            assert row['actual_sha256']==row['baseline_reference_sha256']
            zeros=controls.zero_slots(bytes(65536),p)
            assert type(row['inactive_positive_zero_elements']) is int and row['inactive_positive_zero_elements']==zeros
            assert type(row['reference_inactive_positive_zero_elements']) is int and row['reference_inactive_positive_zero_elements']==zeros
    return key,graph_packet,sample


def validate_progress(report,raw,rank,prepared,plan,candidate):
    key,graph_packet,sample=validate_report(report,rank,prepared,plan,candidate)
    rows=[json.loads(line) for line in raw.splitlines()];cursor=0
    def take():
        nonlocal cursor
        assert cursor<len(rows), 'NATIVE_PROGRESS_INCOMPLETE'
        value=rows[cursor];cursor+=1;return value
    for name,phase in [('packets','baseline'),('graph_baseline_packets','graph_baseline')]+([('candidate_packets','candidate_correctness'),('graph_candidate_packets','graph_candidate_correctness')] if candidate else []):
        for packet in report[name]:assert take()==dict(phase=phase,**packet), 'CORRECTNESS_PROGRESS_CHANGED'
    if candidate:
        for row in report['route_controls']:assert take()==dict(phase='synthetic_route_control',**row), 'ROUTE_CONTROL_PROGRESS_CHANGED'
        timing={(tuple(r['key']),r['condition']):r for r in report['timings']}
        for packet in prepared['packets'][rank]:
            k=tuple(packet['key'])
            for label in ('A','B'):
                row=take();assert row['phase']=='timing_graph_freshness' and row['label']==label and key(row)==k
                graph_packet(row)
            for i in range(16):
                row=take();assert row['phase']=='graph_warmup' and key(row)==k and type(row['order']) is int and row['order']==i
                sample(row,k,'B' if i%2 else 'A')
            for condition in plan['timing']['conditions']:
                group=timing[(k,condition)]
                for row in group['samples']:assert take()==dict(phase='timing',key=list(k),condition=condition,**row), 'TIMING_PROGRESS_CHANGED'
                for control in group['controls']:
                    for i,row in enumerate(control['samples']):
                        value=dict(phase='control',key=list(k),condition=condition,kind=control['kind'],pair=control['pair'],**row)
                        if control['kind']=='AA':value['order']=i
                        assert take()==value, 'CONTROL_PROGRESS_CHANGED'
    assert cursor==len(rows), 'NATIVE_PROGRESS_EXTRA_ROWS'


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
        binding=json.loads(component_plan.read_text())
        pins.update({str(COMPONENT.parent/name):pin for table in ('component_sources','kernel_modules') for name,pin in binding[table].items()})
        pins.update({str(COMPONENT.parent.parent/ref['path']):ref['sha256'] for ref in binding['dependencies'].values()})
        pins.update({ref['path']:ref['sha256'] for ref in binding['graph_api_sources']})
        pins[str(COMPONENT.with_name('plan-unbound.json'))]=sha(COMPONENT.with_name('plan-unbound.json'))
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
    validate_compiler(report,result.parent/'native-output',mode=='candidate')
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
            result=lane(P,out,out/'baseline-plan.json',prepared['input_id'],rank,'baseline')
            validate_progress(component.parse(result.read_bytes()),(result.parent/'native-output/progress.jsonl').read_bytes(),rank,prepared,plan,False)
            reports[str(rank)]=ref(result)
            P.wait_idle(out/f'idle-after-baseline-{rank}.json');assert P.snapshot(out,f'after-baseline-{rank}')==before
        gate_path=out/'all-rank-baseline.json';write(gate_path,dict(schema='GLM53_MOE_BASELINE_ALL_RANKS_V2',status='PASS_ALL_CAPTURED_BASELINES',reports=reports))
        component.baseline_gate(ref(gate_path),prepared['input_id'],prepared['packets']);checks['all_four_baselines']=True
        candidate=copy.deepcopy(plan);candidate['bindings']['baseline_all_ranks']=ref(gate_path)
        candidate_path=out/'candidate-plan.json';write(candidate_path,candidate)
        qualified=component.preflight(candidate,candidate=True);assert qualified['input_id']==prepared['input_id']
        for rank in range(4):
            P.idle(out/f'idle-candidate-{rank}.json');assert P.snapshot(out,f'before-candidate-{rank}')==before
            result=lane(P,out,candidate_path,prepared['input_id'],rank,'candidate')
            validate_progress(component.parse(result.read_bytes()),(result.parent/'native-output/progress.jsonl').read_bytes(),rank,prepared,plan,True)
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
