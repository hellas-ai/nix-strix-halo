#!/usr/bin/env python3
"""Stdlib saved-only ABBA analysis; authoritative completion, including failure, is retained."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
RUN=G/'runs/codex-moe-captured-route-axis-v1'
ROOT=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments')
HOSTS={'strix-1','strix-2','strix-3','strix-4'}
HEX=re.compile('[0-9a-f]{64}\\Z')
CHECKS={'all_four_baselines','all_four_candidates','unchanged_four_identities','exact42_stop','strict_idle','owned_zero'}
PINS={
    str(ROOT/'glm53-moe-replay-parent-v2/parent.py'):'d545dc442642f197bdba46bb281d6e31c2d4f2253bc93a2b3eef173257a9312b',
    str(ROOT/'glm53-moe-replay-parent-v2/supervisor.py'):'508d0e4594b9e4bdee62f1fa137e2106fc0459e9a53727abf2c77e06364c2e6c',
    str(ROOT/'glm53-moe-replay-parent-v2/remote-helper.py'):'2346fec871a34844820e002771aae08c07aea04c17bd32ab7e1dcb52e1c5d049',
    str(ROOT/'glm53-moe-replay-parent-v2/remote-guardian.py'):'4b4648016fc2b5cd9ad9f8edcccbf0fc942f81619b9531706244f4e09b08a129',
    str(ROOT/'glm53-moe-operand-route-axis-v3/component.py'):'c9dddfb66ebaefafd6d9686897b7cb043a7616f10b66ef9f29b58df428a788df',
    str(ROOT/'glm53-moe-operand-route-axis-v3/native.py'):'1cb59daf9b4f1946dece6df07d3edc794213838390545dce38850e8f4e79f50c',
    str(ROOT/'glm53-moe-operand-route-axis-v3/baseline-kernel.py'):'6d8d91d76930ec7f24b9671afc501a9011ec30dfe5ffa9aa827fe5604df68022',
    str(ROOT/'glm53-moe-operand-route-axis-v3/candidate-kernel.py'):'c1345bacc3571e75c53431c1f87af34a992eef5da8ac1f6bcfa8d3341861373c',
    str(ROOT/'glm53-moe-operand-route-axis-v3/plan-unbound.json'):'78ec341b4ac603b90f48897dbfc7e5c4d6fb8ba71ede8e6f8904760453848dd7',
    str(G/'codex/stream-reference-fixture-v1/parent-arm.py'):'47dbbdb212953b6b4a8f8390bfe97b433ac7bb6098b24aaa647433ca17355e4c',
    str(G/'codex/stream-reference-fixture-v1/remote-guardian.py'):'aafb91568ee50c9eeb85e084f64187c595a4c6b02353b526c75d13ec30c7f549',
    str(G/'codex/adaptive-session-supervisor-v1.py'):'4981e66a3dc3184a1d9dcf135d58f66a3d90c8b8c399c20fe5e71aaf7a62d7b0',
    str(G/'codex/serial-prefix-control-v4-supervisor-root-v2.py'):'d6e2f1b7ea907d8c0d1c4c938082ac7dacbbee0151b1db1d35e41a1baa5bbf95',
    str(G/'codex/serial-prefix-control-arm-v4/src/owned.py'):'da659f581e66a7646e03cb014e5328d0544cb66dc5d1ec359245d74a256cd9a7',
    str(G/'codex/serial-prefix-control-arm-v4/src/ownership.py'):'8ce2e63d83d0681d2214a6c2ead9f10c3ecfb9ef72dfa029beeb9b75c9257da4',
    str(G/'codex/serial-prefix-control-arm-v4/src/transport.py'):'caf25feccace2e40a0acd9061893d325e8342bcf04e3b8e39bbfd4a7fe7b5c25',
}


def need(value,code):
    if not value:raise ValueError(code)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def parse(raw):
    def pairs(items):
        out={}
        for key,value in items:need(key not in out,'DUPLICATE_KEY');out[key]=value
        return out
    def reject(_):raise ValueError('NONFINITE_JSON')
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=reject)


def regular(path,cap=32*1024*1024):
    need(path.is_absolute() and not any(p.is_symlink() for p in (path,*path.parents)),'INPUT_SYMLINK_OR_RELATIVE')
    need(path.is_file() and path.stat().st_size<=cap,'INPUT_MISSING_OR_TOO_LARGE');return path.read_bytes()


def check_ref(ref,inventory):
    need(type(ref) is dict and set(ref)=={'path','sha256'} and HEX.fullmatch(ref['sha256'] or ''),'REFERENCE_SCHEMA')
    path=Path(ref['path']);raw=regular(path);need(sha(raw)==ref['sha256'],'REFERENCE_HASH')
    inventory[str(path)]=ref['sha256'];return raw


def file(path,inventory):
    raw=regular(path);inventory[str(path)]=sha(raw);return parse(raw)


def zero(row):need(row.get('status')=='PASS' and row.get('remaining_owned_descendants')==[],'OWNED_CLOSURE_FAILED')


def terminal(row,supervisor):
    need(row['schema']=='GLM53_MOE_REPLAY_ROOT_TERMINAL_V1','AUTHORITATIVE_TERMINAL_REQUIRED')
    need(type(row['actual_tool_session']) is int and row['actual_tool_session']==1459 and type(row['actual_tool_exit']) is int and row['actual_tool_exit'] in (0,1),'WRONG_ACTUAL_TOOL_COMPLETION')
    need(row['status']==('ROOT_OBSERVED_COMPLETED' if row['actual_tool_exit']==0 else 'ROOT_OBSERVED_FAILED_COMPLETED'),'AUTHORITATIVE_TERMINAL_STATUS')
    actual=row['actual_tool_result']
    need(type(actual) is dict and type(actual.get('exit_code')) is int and actual['exit_code']==row['actual_tool_exit'] and isinstance(actual.get('output'),str),'ACTUAL_TOOL_RESULT_REQUIRED')
    need(parse(actual['output'])==supervisor and supervisor['fd_closed_after_cleanup_attempts'] is True,'ACTUAL_TERMINAL_OUTPUT_MISMATCH')
    return row['actual_tool_exit']


def completion(parent,supervisor,exit_code):
    need(parent['schema']=='GLM53_MOE_REPLAY_PARENT_RESULT_V1' and set(parent['checks'])==CHECKS,'PARENT_SCHEMA')
    need(supervisor['explicit_unlock_performed'] is False,'OUTER_UNLOCK_POLICY')
    if exit_code==0:
        need(parent['status']=='PASS_CAPTURED_COMPONENT_AND_HEALTH' and parent['failures']==[]
            and all(v is True for v in parent['checks'].values()),'PARENT_FAILED_OR_PARTIAL')
        need(supervisor['status']=='COMPLETE_CAPTURED_MOE_COMPONENT' and supervisor['failures']==[],'OUTER_FAILED_OR_PARTIAL')
        return False
    # The sole supported failed-completion path is the independently identified
    # aggregate selector failure, never a numerical/lane/health failure.
    need(parent['status']=='FAIL_CAPTURED_COMPONENT_PARENT' and parent['failures']==[]
        and parent['checks']['owned_zero'] is False and all(parent['checks'][k] is True for k in CHECKS-{'owned_zero'}),'UNQUALIFIED_PARENT_FAILURE')
    need(supervisor['status']=='FAILED_CAPTURED_MOE_COMPONENT' and supervisor['completed_lanes']==[]
        and len(supervisor['failures'])==1 and supervisor['failures'][0]['phase']=='lanes'
        and supervisor['failures'][0]['type']=='AssertionError'
        and supervisor['failures'][0]['error_sha256']==sha(b'LANE_COMPLETION_AND_RESTORATION_REQUIRED'),'UNQUALIFIED_OUTER_FAILURE')
    return True


def equality(row,expected):
    need(row['bitwise_equal'] is True and type(row['mismatched_elements']) is int and row['mismatched_elements']==0
         and type(row['nonfinite_elements']) is int and row['nonfinite_elements']==0 and row['first_differences']==[],'NUMERICAL_NOT_EXACT_FINITE')
    need(row['captured_sha256']==row['actual_sha256']==expected and HEX.fullmatch(expected or ''),'OUTPUT_HASH_MISMATCH')


def key(row):
    value=row['key'];need(type(value) is list and len(value)==3 and type(value[0]) is str
        and all(type(v) is int for v in value[1:]),'PACKET_KEY_DOMAIN');return tuple(value)


def complete_rows(rows,expected):
    need(type(rows) is list and len(rows)==48 and {key(r) for r in rows}==expected,'MISSING_OR_DUPLICATE_PACKET')


def duration(row):
    value=row['microseconds'];need(type(value) in (int,float) and math.isfinite(value) and value>=0,'DURATION_DOMAIN');return value


def mean(values):return math.fsum(values)/len(values)


def ratio(b,a):return b/a if a else None


def group(row,expected):
    samples=row['samples'];need(len(samples)==32,'EIGHT_QUARTETS_REQUIRED')
    quartets=[]
    for q in range(8):
        raw=samples[4*q:4*q+4]
        for i,s in enumerate(raw):
            need(type(s['quartet']) is int and s['quartet']==q and type(s['order']) is int and s['order']==i and s['label']=='ABBA'[i],'ABBA_ORDER_OR_INDEX')
            duration(s);equality(s,expected)
        a=mean([duration(raw[0]),duration(raw[3])]);b=mean([duration(raw[1]),duration(raw[2])])
        quartets.append(dict(quartet=q,raw_microseconds=[duration(s) for s in raw],A_mean_us=a,B_mean_us=b,B_minus_A_us=b-a,B_over_A=ratio(b,a)))
    controls=row['controls'];need(len(controls)==8,'FOUR_AA_AND_FOUR_EMPTY_REQUIRED')
    aa=[];empty=[]
    for i,c in enumerate(controls):
        kind='AA' if i<4 else 'empty';need(c['kind']==kind and type(c['pair']) is int and c['pair']==i%4,'CONTROL_ORDER_OR_INDEX')
        need(len(c['samples'])==(2 if kind=='AA' else 1),'CONTROL_SAMPLE_COUNT')
        for s in c['samples']:need(s['label']==('A' if kind=='AA' else 'empty'),'CONTROL_LABEL');duration(s)
        if kind=='AA':
            for s in c['samples']:equality(s,expected)
            a,b=[duration(s) for s in c['samples']]
            aa.append(dict(pair=i,raw_microseconds=[a,b],second_minus_first_us=b-a,second_over_first=ratio(b,a)))
        else:empty.append(dict(pair=i%4,raw_microseconds=duration(c['samples'][0])))
    a=[duration(s) for s in samples if s['label']=='A'];b=[duration(s) for s in samples if s['label']=='B']
    diffs=[q['B_minus_A_us'] for q in quartets];am,bm=mean(a),mean(b)
    return dict(A_mean_us=am,B_mean_us=bm,A_median_us=statistics.median(a),B_median_us=statistics.median(b),
        B_minus_A_mean_us=bm-am,B_over_A_means=ratio(bm,am),quartet_difference_mean_us=mean(diffs),quartet_difference_median_us=statistics.median(diffs),
        faster_quartets=sum(d<0 for d in diffs),slower_quartets=sum(d>0 for d in diffs),tied_quartets=sum(d==0 for d in diffs),
        quartets=quartets,AA_controls=aa,AA_drift_mean_us=mean([r['second_minus_first_us'] for r in aa]),
        AA_drift_median_us=statistics.median([r['second_minus_first_us'] for r in aa]),empty_controls=empty,
        empty_mean_us=mean([r['raw_microseconds'] for r in empty]),empty_median_us=statistics.median([r['raw_microseconds'] for r in empty]),
        ratio_null_policy='Undefined when denominator is zero; no sample is discarded')


def lifecycle(run,outer,supervisor,failed,inventory):
    names=['before','after','after-chat']+[f'{phase}-{mode}-{rank}' for mode in ('baseline','candidate') for rank in range(4) for phase in ('before','after')]
    before=file(run/'before.json',inventory);need(set(before)==HOSTS,'FOUR_HOST_IDENTITIES_REQUIRED')
    for name in names:need(file(run/(name+'.json'),inventory)==before,'PRODUCTION_IDENTITY_OR_DROPIN_CHANGED')
    for h,r in before.items():
        need(type(r['pid']) is int and r['pid']>0 and type(r['birth']) is int and r['birth']>0,'PRODUCTION_IDENTITY_DOMAIN')
        need(re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',r['boot']) and all(Path(d['path']).name!='99-glm53.conf' for d in r['dropins']),'BOOT_OR_OVERRIDE_DOMAIN')
    idle_names=['idle-before','idle-after','idle-after-chat']+[f'{phase}-{mode}-{rank}' for mode in ('baseline','candidate') for rank in range(4) for phase in ('idle','idle-after')]
    keys=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens','num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
    def idle(rows):need(isinstance(rows,list) and rows and all(type(r.get(k)) is int and r[k]==0 for r in rows for k in keys),'STRICT_IDLE_NOT_ZERO')
    for name in idle_names:idle(file(run/(name+'.json'),inventory)['loads'])
    for mode in ('baseline','candidate'):
        for rank in range(4):
            lane=run/f'{mode}-rank-{rank}'
            idle(file(lane/'idle-immediately-before.json',inventory)['loads'])
            idle(file(lane/'remote-evidence/remote-idle-before.json',inventory))
            row=file(lane/'remote-evidence/remote-result.json',inventory)
            need(row['execution_status']=='COMPLETED' and type(row['fixture_exit']) is int and row['fixture_exit']==0,'REMOTE_NOT_COMPLETED');zero(row['cleanup'])
            lane_result=file(lane/'lane-result.json',inventory);need(lane_result=={'errors':[],'created':True,'launched':True},'LANE_INCOMPLETE')
    owners={str(p.relative_to(run)).removesuffix('.owner.json') for p in run.rglob('*.owner.json') if 'remote-evidence' not in p.parts}
    cleanups={str(p.relative_to(run)).removesuffix('.cleanup.json') for p in run.rglob('*.cleanup.json') if 'remote-evidence' not in p.parts}
    need(owners==cleanups and len(owners)==132,'LOCAL_132_COMMAND_LEDGER_REQUIRED')
    for name in sorted(owners):
        o=file(run/(name+'.owner.json'),inventory);c=file(run/(name+'.cleanup.json'),inventory);zero(c)
        need(o['pid']==o['pgid']==o['session'] and type(o['birth']) is int and o['birth']>0 and c['leader_reserved_until_cleanup'] is True,'LOCAL_EXEC_IDENTITY_AND_RESERVATION')
    aggregate=file(run/'aggregate-cleanup.json',inventory)
    need(aggregate['owner_count']==aggregate['cleanup_count']==132 and aggregate['ledger_bijection'] is True,'PARENT_AGGREGATE_LEDGER')
    if failed:
        need(aggregate['status']=='FAIL' and aggregate['errors']==['PermissionError']
            and aggregate['remaining_owned_descendants'] and aggregate['remaining_owned_descendants'][0]['pid']==2,'ORIGINAL_SELECTOR_FAILURE_NOT_RETAINED')
    else:zero(aggregate);need(aggregate['errors']==[],'PARENT_AGGREGATE_ERRORS')
    child=file(outer/'owned/replay-parent-owner.json',inventory);cert=file(outer/'owned/replay-parent-cleanup.json',inventory);zero(cert)
    parent_owner=file(run/'parent-owner.json',inventory);controller=file(outer/'controller-owner.json',inventory)
    need(all(parent_owner[k]==child[k] for k in ('pid','birth','boot')) and child['ppid']==controller['pid']
        and child['boot']==controller['boot'] and cert['leader_reserved_until_cleanup'] is True,'OUTER_PARENT_IDENTITY_CLOSURE')
    need(parent_owner['source']=={'path':str(run/'src/parent.py'),'sha256':PINS[str(ROOT/'glm53-moe-replay-parent-v2/parent.py')]},'ACTUAL_PARENT_SOURCE')
    for name in ('parent.py','remote-helper.py','remote-guardian.py'):
        check_ref({'path':str(run/'src'/name),'sha256':PINS[str(ROOT/'glm53-moe-replay-parent-v2'/name)]},inventory)
    completed=supervisor['completed_lanes'];need(type(completed) is list,'COMPLETED_PARENT_DOMAIN')
    if failed:need(completed==[] and not (outer/'replay-parent-completion.json').exists(),'ORIGINAL_FAILED_COMPLETION_NOT_RETAINED')
    else:
        need(len(completed)==1,'ONE_COMPLETED_PARENT_REQUIRED')
        need(completed[0]==dict(adaptive='component',label=run.name,exit=0,child_pid=child['pid'],
            parent_result_sha256=inventory[str(run/'parent-result.json')],baseline_gate_sha256=inventory[str(run/'all-rank-baseline.json')],
            owner_sha256=inventory[str(outer/'owned/replay-parent-owner.json')],cleanup_sha256=inventory[str(outer/'owned/replay-parent-cleanup.json')]),'COMPLETED_PARENT_BINDING')
        need(file(outer/'replay-parent-completion.json',inventory)==completed[0],'DURABLE_COMPLETION_BINDING')
    need(file(outer/'owned-zero-and-retained-lease.json',inventory)==supervisor['cleanup'],'OUTER_DURABLE_CLEANUP_BINDING')
    lock=file(run/'lock-attestation.json',inventory);first=file(outer/'lease-acquired.json',inventory)
    for retained in (file(outer/'replay-parent-lease.json',inventory),supervisor['cleanup']['retained_lease']):
        need(all(retained[k]==first[k]==lock[k] for k in ('inherited_fd','device','inode'))
            and retained['separate_shared_and_exclusive_opens_blocked'] is True and retained['same_open_description_EX'] is True,'RETAINED_EX_LEASE')
    need(lock['separate_open_blocked'] is True and lock['separate_shared_open_blocked'] is True and lock['same_open_description_exclusive'] is True
        and supervisor['cleanup']['lease_id']==controller['lease_id']==first['lease_id'],'PARENT_OUTER_EX_BINDING')
    chat=file(run/'production-chat.json',inventory);need(len(chat['choices'])==1 and chat['choices'][0]['message']['content']=='42' and chat['choices'][0]['finish_reason']=='stop','EXACT42_STOP_REQUIRED')
    return dict(stable_snapshot_sets=len(names),normal_local_owned_commands=len(owners),normal_command_cleanup_pass=True,
        remote_zero_lanes=8,strict_idle_records=len(idle_names)+16,exact42_stop=True,outer_actual_aggregate_pass=True,
        original_parent_aggregate_status=aggregate['status'],original_parent_aggregate_sha256=inventory[str(run/'aggregate-cleanup.json')],
        full_parent_owned_zero_qualified=not failed)


def native_copy(run,rank,mode,plan_ref,input_id,inventory):
    lane=run/f'{mode}-rank-{rank}';directory=lane/'remote-evidence'
    for name,source in [('remote-helper.py','remote-helper.py'),('plan.json',None)]:
        left=lane/'fixture'/name;right=directory/'fixture'/name
        need(regular(left)==regular(right),'REMOTE_FIXTURE_COPY');inventory[str(left)]=sha(regular(left));inventory[str(right)]=inventory[str(left)]
        if source:need(inventory[str(left)]==PINS[str(ROOT/'glm53-moe-replay-parent-v2'/source)],'REMOTE_HELPER_SOURCE')
    for p in (lane/'remote-guardian.py',directory/'remote-guardian.py'):
        check_ref({'path':str(p),'sha256':PINS[str(ROOT/'glm53-moe-replay-parent-v2/remote-guardian.py')]},inventory)
    wrapper=file(lane/'fixture/plan.json',inventory)
    need(wrapper==dict(schema='GLM53_MOE_REPLAY_GUARDIAN_PLAN_V1',runtime=plan_ref['runtime'],
        remote_helper_sha256=PINS[str(ROOT/'glm53-moe-replay-parent-v2/remote-helper.py')],
        component_source={'path':str(ROOT/'glm53-moe-operand-route-axis-v3/component.py'),'sha256':PINS[str(ROOT/'glm53-moe-operand-route-axis-v3/component.py')]},
        component_plan=plan_ref['ref'],rank=rank,mode=mode,input_id=input_id),'NATIVE_WRAPPER_BINDING')
    report=file(directory/'gpu.json',inventory)
    need(regular(directory/'gpu.json')==regular(directory/'native-output/result.json'),'NATIVE_REPORT_COPY')
    inventory[str(directory/'native-output/result.json')]=inventory[str(directory/'gpu.json')]
    progress=regular(directory/'native-output/progress.jsonl');need(sha(progress)==report['progress_sha256'],'NATIVE_PROGRESS_HASH')
    inventory[str(directory/'native-output/progress.jsonl')]=sha(progress)
    rows=[parse(line) for line in progress.splitlines()];expected=[dict(phase='baseline',**r) for r in report['packets']]
    if mode=='candidate':
        expected.extend(dict(phase='candidate_correctness',**r) for r in report['candidate_packets'])
        for g in report['timings']:
            expected.extend(dict(phase='timing',key=g['key'],condition=g['condition'],**r) for r in g['samples'])
            for control in g['controls']:
                for i,r in enumerate(control['samples']):
                    fields=dict(phase='control',key=g['key'],condition=g['condition'],kind=control['kind'],pair=control['pair'],**r)
                    if control['kind']=='AA':fields['order']=i
                    expected.append(fields)
    need(rows==expected,'NATIVE_CORRECTNESS_AND_TIMING_PROGRESS_ORDER');return report


def analyze(args):
    inventory={};terminal_row=parse(check_ref({'path':str(args.terminal_receipt),'sha256':args.terminal_sha256},inventory))
    need(terminal_row['run']==str(RUN),'WRONG_RUN_NAMESPACE')
    parent=parse(check_ref(terminal_row['parent_result'],inventory));supervisor=parse(check_ref(terminal_row['supervisor_result'],inventory));exit_code=terminal(terminal_row,supervisor)
    need(terminal_row['parent_result']['path']==str(RUN/'parent-result.json'),'PARENT_NAMESPACE')
    outer=RUN.with_name(RUN.name+'-supervisor');need(terminal_row['supervisor_result']['path']==str(outer/'result.json'),'OUTER_NAMESPACE')
    failed=completion(parent,supervisor,exit_code)
    zero(supervisor['cleanup']['aggregate']);need(supervisor['cleanup']['individual_children']==['replay-parent'],'OUTER_CHILD_LEDGER')
    source_pins=terminal_row['source_pins'];need(all(source_pins.get(p)==h for p,h in PINS.items()),'REVIEWED_SOURCE_PINS_REQUIRED')
    for p,h in source_pins.items():check_ref({'path':p,'sha256':h},inventory)
    raw=check_ref({'path':str(args.plan),'sha256':args.plan_sha256},inventory);plan=parse(raw)
    need(source_pins.get(str(args.plan))==args.plan_sha256,'ORIGINAL_BOUND_PLAN_SOURCE_PIN')
    template=file(ROOT/'glm53-moe-operand-route-axis-v3/plan-unbound.json',inventory)
    need({k:v for k,v in plan.items() if k!='bindings'}=={k:v for k,v in template.items() if k!='bindings'}
        and set(plan['bindings'])==set(template['bindings']),'ORIGINAL_SOURCE_OR_POLICY_CHANGED')
    need(regular(RUN/'baseline-plan.json')==raw,'ORIGINAL_PLAN_COPY');inventory[str(RUN/'baseline-plan.json')]=sha(raw)
    expected_source={**{str(ROOT/'glm53-moe-operand-route-axis-v3'/p):h for p,h in plan['component_sources'].items()},
        **{str(ROOT/'glm53-moe-operand-route-axis-v3'/p):h for p,h in plan['kernel_modules'].items()},
        **{str(ROOT/ref['path']):ref['sha256'] for ref in plan['dependencies'].values()}}
    need(all(source_pins.get(p)==h for p,h in expected_source.items()),'FULL_COMPONENT_DEPENDENCY_PINS_REQUIRED')
    need(plan['bindings']['baseline_all_ranks'] is None,'ORIGINAL_PLAN_ALREADY_HAS_GATE')
    for ref in plan['bindings'].values():
        if ref is not None:check_ref(ref,inventory)
    cp=parse(check_ref(plan['bindings']['capture_plan'],inventory));ms={c['label']:c['actual_M'] for c in cp['cohorts']}
    expected={(c,s,l) for c in ms for s in range(4) for l in (3,24,44)};need(len(expected)==48,'CAPTURE_COHORT_GEOMETRY')
    source_plan=file(outer/'source-plan.json',inventory)
    need(source_plan['original_plan']==str(args.plan) and source_plan['original_plan_sha256']==args.plan_sha256,'ORIGINAL_OUTER_PLAN_BINDING')
    input_id=source_plan['input_id'];need(HEX.fullmatch(input_id or ''),'INPUT_ID_DOMAIN')
    gate=file(RUN/'all-rank-baseline.json',inventory);need(gate['schema']=='GLM53_MOE_BASELINE_ALL_RANKS_V1' and gate['status']=='PASS_ALL_CAPTURED_BASELINES' and set(gate['reports'])=={'0','1','2','3'},'ALL_RANK_BASELINE_GATE_REQUIRED')
    candidate=file(RUN/'candidate-plan.json',inventory);without_gate=json.loads(json.dumps(candidate));without_gate['bindings']['baseline_all_ranks']=None
    need(without_gate==plan and candidate['bindings']['baseline_all_ranks']=={'path':str(RUN/'all-rank-baseline.json'),'sha256':inventory[str(RUN/'all-rank-baseline.json')]},'CANDIDATE_GATE_OR_POLICY_CHANGED')
    health=lifecycle(RUN,outer,supervisor,failed,inventory);cases=[];pooled=defaultdict(lambda:dict(A=[],B=[],quartet_differences=[]))
    for rank in range(4):
        need(gate['reports'][str(rank)]['path']==str(RUN/f'baseline-rank-{rank}/remote-evidence/gpu.json'),'BASELINE_GATE_NAMESPACE')
        check_ref(gate['reports'][str(rank)],inventory)
        baseline=native_copy(RUN,rank,'baseline',{'runtime':plan['runtime'],'ref':{'path':str(RUN/'baseline-plan.json'),'sha256':sha(raw)}},input_id,inventory)
        report=native_copy(RUN,rank,'candidate',{'runtime':plan['runtime'],'ref':{'path':str(RUN/'candidate-plan.json'),'sha256':inventory[str(RUN/'candidate-plan.json')]}},input_id,inventory)
        need(report['schema']=='GLM53_MOE_CAPTURED_ROUTE_AXIS_REPLAY_V1' and report['status']=='PASS_EAGER_CAPTURED_ROUTE_AXIS_COMPONENT','NATIVE_CANDIDATE_INCOMPLETE')
        need(baseline['schema']=='GLM53_MOE_CAPTURED_BASELINE_REPLAY_V1' and baseline['status']=='PASS_CAPTURED_GATE_UP_BITWISE','NATIVE_BASELINE_INCOMPLETE')
        for r in (baseline,report):need(type(r['rank']) is int and r['rank']==rank and r['input_id']==input_id and type(r['torch_peak_allocated_bytes']) is int and 0<=r['torch_peak_allocated_bytes']<=plan['device_working_bytes_limit'],'NATIVE_INPUT_RANK_OR_MEMORY')
        complete_rows(baseline['packets'],expected);captured={key(r):r['captured_sha256'] for r in baseline['packets']}
        for rows in (baseline['packets'],report['packets'],report['candidate_packets']):
            complete_rows(rows,expected)
            for r in rows:equality(r,captured[key(r)])
        geometries={key(r):r['route_geometry'] for r in baseline['packets']}
        rows=report['timings'];need(len(rows)==96 and {(key(r),r['condition']) for r in rows}=={(k,c) for k in expected for c in ('warm','flush256MiB')},'MISSING_OR_DUPLICATE_TIMING_GROUP')
        for r in rows:
            k=key(r);stats=group(r,captured[k]);cases.append(dict(rank=rank,cohort=k[0],actual_M=ms[k[0]],step=k[1],layer=k[2],condition=r['condition'],route_geometry=geometries[k],**stats))
            bucket=pooled[(k[0],r['condition'])]
            for q in stats['quartets']:bucket['A'].extend([q['raw_microseconds'][0],q['raw_microseconds'][3]]);bucket['B'].extend(q['raw_microseconds'][1:3]);bucket['quartet_differences'].append(q['B_minus_A_us'])
    diagnostic=[dict(cohort=c,condition=t,raw_A_samples=len(v['A']),raw_B_samples=len(v['B']),A_mean_us=mean(v['A']),B_mean_us=mean(v['B']),B_over_A_means=ratio(mean(v['B']),mean(v['A'])),quartet_difference_mean_us=mean(v['quartet_differences']),slower_quartets=sum(d>0 for d in v['quartet_differences']),scope='Diagnostic pooling across ranks/layers/steps; not a per-case effect or model speedup') for (c,t),v in sorted(pooled.items())]
    if terminal_row.get('independent_closure') is not None:check_ref(terminal_row['independent_closure'],inventory)
    return dict(schema='GLM53_MOE_SAVED_ABBA_ANALYSIS_V1',status='DIAGNOSTIC_TIMING_FROM_COMPLETED_FAILED_PARENT' if failed else 'COMPLETED_EXACT_COMPONENT_SAVED_ANALYSIS',run=str(RUN),input_id=input_id,
        original_plan_sha256=args.plan_sha256,terminal_receipt_sha256=args.terminal_sha256,actual_tool_session=1459,health=health,
        actual_tool_exit=exit_code,original_parent_result=parent,original_supervisor_result=supervisor,
        independent_root_closure_reference=terminal_row.get('independent_closure'),
        independent_closure_requalification_by_this_analyzer=False,
        cases=cases,diagnostic_pooled_summaries=diagnostic,counts=dict(cases=384,quartets=3072,ABBA_samples=12288,AA_pairs=1536,empty_samples=1536),
        policy='Every raw sample/control/loss retained; no removal, subtraction or performance threshold',scope='Eager HIP event intervals including possible host enqueue/scheduling gaps; no model/graph/physical-DRAM/roofline claim',
        source_scope_unattested=['online_reload','loaded_object_state'],saved_files_sha256=inventory)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--terminal-receipt',type=Path,required=True);p.add_argument('--terminal-sha256',required=True)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    need(args.out.is_absolute() and not args.out.exists() and not any(p.is_symlink() for p in (args.out,*args.out.parents)),'FRESH_OUTPUT_REQUIRED')
    need(not args.out.is_relative_to(RUN) and not args.out.is_relative_to(RUN.with_name(RUN.name+'-supervisor'))
        and not args.out.is_relative_to(ROOT) and not args.out.is_relative_to(Path(__file__).parent),'OUTPUT_INSIDE_COMPLETED_INPUT_OR_SOURCE')
    report=analyze(args)
    with args.out.open('x') as stream:json.dump(report,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    print(json.dumps(dict(out=str(args.out),sha256=sha(args.out.read_bytes()),status=report['status'],cases=len(report['cases']))))


if __name__=='__main__':main()
