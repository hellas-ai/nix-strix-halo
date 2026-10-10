#!/usr/bin/env python3
"""Saved-only repeat16 graph ABBA analysis; no native imports or live actions."""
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
RUN=G/'runs/codex-moe-captured-route-axis-repeat16-v1'
ROOT=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments')
HOSTS={'strix-1','strix-2','strix-3','strix-4'}
HEX=re.compile('[0-9a-f]{64}\\Z')
CHECKS={'all_four_baselines','all_four_candidates','unchanged_four_identities','exact42_stop','strict_idle','owned_zero'}
PINS={
    str(ROOT/'glm53-moe-replay-parent-v4/parent.py'):'d3acab679dbb4f551cc8c0608a32f4833019f0b8a913b2a7f758c6ed4ddc324a',
    str(ROOT/'glm53-moe-replay-parent-v4/supervisor.py'):'50b6869baa56b017532d0e698ee1fbc1fd58ac172f3c1ffaf31c72ba31403425',
    str(ROOT/'glm53-moe-replay-parent-v4/remote-helper.py'):'2346fec871a34844820e002771aae08c07aea04c17bd32ab7e1dcb52e1c5d049',
    str(ROOT/'glm53-moe-replay-parent-v4/remote-guardian.py'):'4b4648016fc2b5cd9ad9f8edcccbf0fc942f81619b9531706244f4e09b08a129',
    str(ROOT/'glm53-moe-operand-route-axis-v4/component.py'):'6311ed279a90ff6ab5456aa9ce19a55e47497b538ce3b2547474a9b4736d8230',
    str(ROOT/'glm53-moe-operand-route-axis-v4/graph-timer.py'):'a729fee517e2f9a58d481d876ca6db26a2fc78f0a281202850d41380f6d3d975',
    str(ROOT/'glm53-moe-operand-route-axis-v4/prepare.py'):'b9cf2daf86285fcc3ada6be14933f106f2a50d85b8fa1dd1e1a020a52bad71cf',
    str(ROOT/'glm53-moe-operand-route-axis-v4/native.py'):'699ba271633c11f8570b3eaa585eabca5cd17333476f1e708ffc8b8029469990',
    str(ROOT/'glm53-moe-operand-route-axis-v4/baseline-kernel.py'):'6d8d91d76930ec7f24b9671afc501a9011ec30dfe5ffa9aa827fe5604df68022',
    str(ROOT/'glm53-moe-operand-route-axis-v4/candidate-kernel.py'):'c1345bacc3571e75c53431c1f87af34a992eef5da8ac1f6bcfa8d3341861373c',
    str(ROOT/'glm53-moe-operand-route-axis-v4/plan-unbound.json'):'3b72fd2ab754deaafa93c485fedb50d2321ac1d0faf09814e22970321cb8e33e',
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
    need(type(row['actual_tool_session']) is int and row['actual_tool_session']==71683 and type(row['actual_tool_exit']) is int and row['actual_tool_exit']==0,'WRONG_ACTUAL_TOOL_COMPLETION')
    need(row['status']=='ROOT_OBSERVED_COMPLETED','AUTHORITATIVE_TERMINAL_STATUS')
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
    raise ValueError('FAILED_OR_PARTIAL_COMPLETION_NOT_ANALYZABLE')


def equality(row,expected):
    need(row['bitwise_equal'] is True and type(row['mismatched_elements']) is int and row['mismatched_elements']==0
         and type(row['nonfinite_elements']) is int and row['nonfinite_elements']==0 and row['first_differences']==[],'NUMERICAL_NOT_EXACT_FINITE')
    need(row['captured_sha256']==row['actual_sha256']==expected and HEX.fullmatch(expected or ''),'OUTPUT_HASH_MISMATCH')


def key(row):
    value=row['key'];need(type(value) is list and len(value)==3 and type(value[0]) is str
        and all(type(v) is int for v in value[1:]),'PACKET_KEY_DOMAIN');return tuple(value)


def complete_rows(rows,expected):
    need(type(rows) is list and len(rows)==48 and {key(r) for r in rows}==expected,'MISSING_OR_DUPLICATE_PACKET')


def duration(row,empty=False):
    value=row['graph_microseconds'];count=0 if empty else 16
    need(type(value) in (int,float) and math.isfinite(value) and (value>=0 if empty else value>0),'GRAPH_DURATION_DOMAIN')
    need(type(row['repeat_count']) is int and row['repeat_count']==count,'GRAPH_REPEAT_COUNT')
    average=row['kernel_average_microseconds']
    need(average is None if empty else type(average) in (int,float) and average==value/16,'GRAPH_AVERAGE_DOMAIN')
    return value


def graph_packet(row,expected,geometry):
    equality(row,expected);duration(row)
    topology=dict(node_count=18,event_record_nodes=2,kernel_nodes=16,edges=17,
        retained_event_handles_match=True,linear_event_kernel_event_chain=True)
    need(row['topology']==topology and all(type(row['topology'][k]) is type(v) for k,v in topology.items()),'GRAPH_TOPOLOGY')
    need(row['output_sentinel_overwritten'] is True and row['route_geometry']==geometry,'GRAPH_OUTPUT_FRESHNESS_OR_GEOMETRY')


def mean(values):return math.fsum(values)/len(values)


def ratio(b,a):return b/a if a else None


def group(row,expected):
    samples=row['samples'];need(len(samples)==32,'EIGHT_QUARTETS_REQUIRED');quartets=[]
    for q in range(8):
        raw=samples[4*q:4*q+4]
        for i,r in enumerate(raw):
            need(type(r['quartet']) is int and r['quartet']==q and type(r['order']) is int and r['order']==i and r['label']=='ABBA'[i],'ABBA_ORDER_OR_INDEX')
            duration(r);equality(r,expected)
        spans=[duration(r) for r in raw];a=mean([spans[0],spans[3]]);b=mean(spans[1:3])
        quartets.append(dict(quartet=q,raw_graph_microseconds=spans,raw_kernel_average_microseconds=[r['kernel_average_microseconds'] for r in raw],
            A_span_mean_us=a,B_span_mean_us=b,B_minus_A_span_us=b-a,B_over_A=ratio(b,a),
            A_diagnostic_average_us=a/16,B_diagnostic_average_us=b/16,B_minus_A_diagnostic_average_us=(b-a)/16))
    controls=row['controls'];need(len(controls)==8,'FOUR_AA_AND_FOUR_EMPTY_REQUIRED');aa=[];empty=[]
    for i,c in enumerate(controls):
        kind='AA' if i<4 else 'empty';need(c['kind']==kind and type(c['pair']) is int and c['pair']==i%4,'CONTROL_ORDER_OR_INDEX')
        need(len(c['samples'])==(2 if kind=='AA' else 1),'CONTROL_SAMPLE_COUNT')
        for r in c['samples']:need(r['label']==('A' if kind=='AA' else 'empty'),'CONTROL_LABEL');duration(r,kind=='empty')
        if kind=='AA':
            for r in c['samples']:equality(r,expected)
            a,b=[duration(r) for r in c['samples']]
            aa.append(dict(pair=i,raw_graph_microseconds=[a,b],raw_kernel_average_microseconds=[r['kernel_average_microseconds'] for r in c['samples']],
                second_minus_first_span_us=b-a,second_minus_first_diagnostic_average_us=(b-a)/16,second_over_first=ratio(b,a)))
        else:empty.append(dict(pair=i%4,raw_graph_microseconds=duration(c['samples'][0],True),repeat_count=0,kernel_average_microseconds=None))
    a=[duration(r) for r in samples if r['label']=='A'];b=[duration(r) for r in samples if r['label']=='B'];diffs=[q['B_minus_A_span_us'] for q in quartets]
    am,bm=mean(a),mean(b);drift=[r['second_minus_first_span_us'] for r in aa];empties=[r['raw_graph_microseconds'] for r in empty]
    return dict(repeat_count=16,A_span_mean_us=am,B_span_mean_us=bm,A_span_median_us=statistics.median(a),B_span_median_us=statistics.median(b),
        B_minus_A_span_mean_us=bm-am,B_over_A_means=ratio(bm,am),quartet_span_difference_mean_us=mean(diffs),quartet_span_difference_median_us=statistics.median(diffs),
        A_diagnostic_average_mean_us=am/16,B_diagnostic_average_mean_us=bm/16,B_minus_A_diagnostic_average_mean_us=(bm-am)/16,
        quartet_diagnostic_average_difference_mean_us=mean(diffs)/16,quartet_diagnostic_average_difference_median_us=statistics.median(diffs)/16,
        faster_quartets=sum(d<0 for d in diffs),slower_quartets=sum(d>0 for d in diffs),tied_quartets=sum(d==0 for d in diffs),
        quartets=quartets,AA_controls=aa,AA_span_drift_mean_us=mean(drift),AA_span_drift_median_us=statistics.median(drift),
        AA_diagnostic_average_drift_mean_us=mean(drift)/16,AA_diagnostic_average_drift_median_us=statistics.median(drift)/16,
        empty_controls=empty,empty_span_mean_us=mean(empties),empty_span_median_us=statistics.median(empties),
        average_scope='Whole captured span divided by16; no isolated kernel busy-time or additive empty-control assumption')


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
    need(not failed,'FAILED_COMPLETION_NOT_ANALYZABLE');zero(aggregate);need(aggregate['errors']==[],'PARENT_AGGREGATE_ERRORS')
    child=file(outer/'owned/replay-parent-owner.json',inventory);cert=file(outer/'owned/replay-parent-cleanup.json',inventory);zero(cert)
    parent_owner=file(run/'parent-owner.json',inventory);controller=file(outer/'controller-owner.json',inventory)
    anchor=aggregate['controller_anchor']
    need(all(anchor[k]==parent_owner[k] for k in ('pid','birth','pgid','session')) and type(anchor['pid']) is int and anchor['pid']>1
        and aggregate['controller_selected_for_cleanup'] is False,'POSITIVE_CONTROLLER_AGGREGATE_ANCHOR')
    need(all(parent_owner[k]==child[k] for k in ('pid','birth','boot')) and child['ppid']==controller['pid']
        and child['boot']==controller['boot'] and cert['leader_reserved_until_cleanup'] is True,'OUTER_PARENT_IDENTITY_CLOSURE')
    need(parent_owner['source']=={'path':str(run/'src/parent.py'),'sha256':PINS[str(ROOT/'glm53-moe-replay-parent-v4/parent.py')]},'ACTUAL_PARENT_SOURCE')
    for name in ('parent.py','remote-helper.py','remote-guardian.py'):
        check_ref({'path':str(run/'src'/name),'sha256':PINS[str(ROOT/'glm53-moe-replay-parent-v4'/name)]},inventory)
    completed=supervisor['completed_lanes'];need(type(completed) is list,'COMPLETED_PARENT_DOMAIN')
    if not failed:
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
        if source:need(inventory[str(left)]==PINS[str(ROOT/'glm53-moe-replay-parent-v4'/source)],'REMOTE_HELPER_SOURCE')
    for p in (lane/'remote-guardian.py',directory/'remote-guardian.py'):
        check_ref({'path':str(p),'sha256':PINS[str(ROOT/'glm53-moe-replay-parent-v4/remote-guardian.py')]},inventory)
    wrapper=file(lane/'fixture/plan.json',inventory)
    need(wrapper==dict(schema='GLM53_MOE_REPLAY_GUARDIAN_PLAN_V1',runtime=plan_ref['runtime'],
        remote_helper_sha256=PINS[str(ROOT/'glm53-moe-replay-parent-v4/remote-helper.py')],
        component_source={'path':str(ROOT/'glm53-moe-operand-route-axis-v4/component.py'),'sha256':PINS[str(ROOT/'glm53-moe-operand-route-axis-v4/component.py')]},
        component_plan=plan_ref['ref'],rank=rank,mode=mode,input_id=input_id),'NATIVE_WRAPPER_BINDING')
    report=file(directory/'gpu.json',inventory)
    need(regular(directory/'gpu.json')==regular(directory/'native-output/result.json'),'NATIVE_REPORT_COPY')
    inventory[str(directory/'native-output/result.json')]=inventory[str(directory/'gpu.json')]
    progress=regular(directory/'native-output/progress.jsonl');need(sha(progress)==report['progress_sha256'],'NATIVE_PROGRESS_HASH')
    inventory[str(directory/'native-output/progress.jsonl')]=sha(progress)
    validate_progress(report,progress,mode);return report


def validate_progress(report,progress,mode):
    rows=[parse(line) for line in progress.splitlines()];cursor=0
    captured={key(r):r['captured_sha256'] for r in report['packets']}
    geometries={key(r):r['route_geometry'] for r in report['packets']}
    def take():
        nonlocal cursor
        need(cursor<len(rows),'NATIVE_PROGRESS_INCOMPLETE');r=rows[cursor];cursor+=1;return r
    headers=[('packets','baseline'),('graph_baseline_packets','graph_baseline')]
    if mode=='candidate':headers.extend([('candidate_packets','candidate_correctness'),('graph_candidate_packets','graph_candidate_correctness')])
    for name,phase in headers:
        for r in report[name]:need(take()==dict(phase=phase,**r),'NATIVE_CORRECTNESS_PROGRESS_ORDER')
    if mode=='candidate':
        timing={(key(r),r['condition']):r for r in report['timings']}
        for packet in report['packets']:
            k=key(packet)
            for label in ('A','B'):
                r=take();need(r['phase']=='timing_graph_freshness' and r['label']==label and key(r)==k,'TIMING_GRAPH_FRESHNESS_ORDER')
                graph_packet(r,captured[k],geometries[k])
            for i in range(16):
                r=take();need(r['phase']=='graph_warmup' and key(r)==k and type(r['order']) is int and r['order']==i
                    and r['label']==('B' if i%2 else 'A'),'GRAPH_WARMUP_ORDER')
                duration(r);equality(r,captured[k])
            for condition in ('warm','flush256MiB'):
                g=timing[(k,condition)]
                for r in g['samples']:need(take()==dict(phase='timing',key=list(k),condition=condition,**r),'NATIVE_TIMING_PROGRESS_ORDER')
                for control in g['controls']:
                    for i,r in enumerate(control['samples']):
                        value=dict(phase='control',key=list(k),condition=condition,kind=control['kind'],pair=control['pair'],**r)
                        if control['kind']=='AA':value['order']=i
                        need(take()==value,'NATIVE_CONTROL_PROGRESS_ORDER')
    need(cursor==len(rows)==(5280 if mode=='candidate' else 96),'NATIVE_PROGRESS_EXTRA_OR_WRONG_COUNT')


def analyze(args):
    inventory={};terminal_row=parse(check_ref({'path':str(args.terminal_receipt),'sha256':args.terminal_sha256},inventory))
    need(terminal_row['run']==str(RUN),'WRONG_RUN_NAMESPACE')
    parent=parse(check_ref(terminal_row['parent_result'],inventory));supervisor=parse(check_ref(terminal_row['supervisor_result'],inventory));exit_code=terminal(terminal_row,supervisor)
    need(terminal_row['parent_result']['path']==str(RUN/'parent-result.json'),'PARENT_NAMESPACE')
    outer=RUN.with_name(RUN.name+'-supervisor');need(terminal_row['supervisor_result']['path']==str(outer/'result.json'),'OUTER_NAMESPACE')
    failed=completion(parent,supervisor,exit_code)
    zero(supervisor['cleanup']['aggregate']);need(supervisor['cleanup']['individual_children']==['replay-parent'],'OUTER_CHILD_LEDGER')
    need(args.plan_sha256=='8d0c1df420763366ce58ba5306fe9262bc734d4337899fe0b84d4ba7ccf77e33','ORIGINAL_GRAPH_PLAN_PIN')
    source_pins=terminal_row['source_pins'];need(all(source_pins.get(p)==h for p,h in PINS.items()),'REVIEWED_SOURCE_PINS_REQUIRED')
    for p,h in source_pins.items():check_ref({'path':p,'sha256':h},inventory)
    raw=check_ref({'path':str(args.plan),'sha256':args.plan_sha256},inventory);plan=parse(raw)
    need(source_pins.get(str(args.plan))==args.plan_sha256,'ORIGINAL_BOUND_PLAN_SOURCE_PIN')
    template=file(ROOT/'glm53-moe-operand-route-axis-v4/plan-unbound.json',inventory)
    need({k:v for k,v in plan.items() if k!='bindings'}=={k:v for k,v in template.items() if k!='bindings'}
        and set(plan['bindings'])==set(template['bindings']),'ORIGINAL_SOURCE_OR_POLICY_CHANGED')
    need(regular(RUN/'baseline-plan.json')==raw,'ORIGINAL_PLAN_COPY');inventory[str(RUN/'baseline-plan.json')]=sha(raw)
    expected_source={**{str(ROOT/'glm53-moe-operand-route-axis-v4'/p):h for p,h in plan['component_sources'].items()},
        **{str(ROOT/'glm53-moe-operand-route-axis-v4'/p):h for p,h in plan['kernel_modules'].items()},
        **{str(ROOT/ref['path']):ref['sha256'] for ref in plan['dependencies'].values()},
        **{ref['path']:ref['sha256'] for ref in plan['graph_api_sources']}}
    need(all(source_pins.get(p)==h for p,h in expected_source.items()),'FULL_COMPONENT_DEPENDENCY_PINS_REQUIRED')
    need(plan['bindings']['baseline_all_ranks'] is None,'ORIGINAL_PLAN_ALREADY_HAS_GATE')
    for ref in plan['bindings'].values():
        if ref is not None:check_ref(ref,inventory)
    cp=parse(check_ref(plan['bindings']['capture_plan'],inventory));ms={c['label']:c['actual_M'] for c in cp['cohorts']}
    expected={(c,s,l) for c in ms for s in range(4) for l in (3,24,44)};need(len(expected)==48,'CAPTURE_COHORT_GEOMETRY')
    source_plan=file(outer/'source-plan.json',inventory)
    need(source_plan['original_plan']==str(args.plan) and source_plan['original_plan_sha256']==args.plan_sha256,'ORIGINAL_OUTER_PLAN_BINDING')
    input_id=source_plan['input_id'];need(input_id=='48eb8458e5b6a0fe828a12c84ac8d4b9d70b63015d0d68606abf7d8286175d86','ORIGINAL_GRAPH_INPUT_ID')
    gate=file(RUN/'all-rank-baseline.json',inventory);need(gate['schema']=='GLM53_MOE_BASELINE_ALL_RANKS_V2' and gate['status']=='PASS_ALL_CAPTURED_BASELINES' and set(gate['reports'])=={'0','1','2','3'},'ALL_RANK_BASELINE_GATE_REQUIRED')
    candidate=file(RUN/'candidate-plan.json',inventory);without_gate=json.loads(json.dumps(candidate));without_gate['bindings']['baseline_all_ranks']=None
    need(without_gate==plan and candidate['bindings']['baseline_all_ranks']=={'path':str(RUN/'all-rank-baseline.json'),'sha256':inventory[str(RUN/'all-rank-baseline.json')]},'CANDIDATE_GATE_OR_POLICY_CHANGED')
    health=lifecycle(RUN,outer,supervisor,failed,inventory);cases=[];pooled=defaultdict(lambda:dict(A=[],B=[],quartet_differences=[]))
    for rank in range(4):
        need(gate['reports'][str(rank)]['path']==str(RUN/f'baseline-rank-{rank}/remote-evidence/gpu.json'),'BASELINE_GATE_NAMESPACE')
        check_ref(gate['reports'][str(rank)],inventory)
        baseline=native_copy(RUN,rank,'baseline',{'runtime':plan['runtime'],'ref':{'path':str(RUN/'baseline-plan.json'),'sha256':sha(raw)}},input_id,inventory)
        report=native_copy(RUN,rank,'candidate',{'runtime':plan['runtime'],'ref':{'path':str(RUN/'candidate-plan.json'),'sha256':inventory[str(RUN/'candidate-plan.json')]}},input_id,inventory)
        need(report['schema']=='GLM53_MOE_CAPTURED_ROUTE_AXIS_REPLAY_V2' and report['status']=='PASS_REPEAT16_CAPTURED_ROUTE_AXIS_COMPONENT','NATIVE_CANDIDATE_INCOMPLETE')
        need(baseline['schema']=='GLM53_MOE_CAPTURED_BASELINE_REPLAY_V2' and baseline['status']=='PASS_CAPTURED_GATE_UP_BITWISE','NATIVE_BASELINE_INCOMPLETE')
        for r in (baseline,report):need(type(r['rank']) is int and r['rank']==rank and r['input_id']==input_id and type(r['torch_peak_allocated_bytes']) is int and 0<=r['torch_peak_allocated_bytes']<=plan['device_working_bytes_limit'],'NATIVE_INPUT_RANK_OR_MEMORY')
        for r in (baseline,report):
            need(r['graph_events']==plan['graph_events'] and r['timing_contract']==plan['timing']
                and r['graph_api_sources']==plan['graph_api_sources'] and r['device_working_bytes_limit']==plan['device_working_bytes_limit'],'NATIVE_GRAPH_POLICY_OR_API_CHANGED')
        complete_rows(baseline['packets'],expected);captured={key(r):r['captured_sha256'] for r in baseline['packets']}
        for rows in (baseline['packets'],report['packets'],report['candidate_packets']):
            complete_rows(rows,expected)
            for r in rows:equality(r,captured[key(r)])
        geometries={key(r):r['route_geometry'] for r in baseline['packets']}
        for graph_rows in (baseline['graph_baseline_packets'],report['graph_baseline_packets'],report['graph_candidate_packets']):
            complete_rows(graph_rows,expected)
            for r in graph_rows:graph_packet(r,captured[key(r)],geometries[key(r)])
        rows=report['timings'];need(len(rows)==96 and {(key(r),r['condition']) for r in rows}=={(k,c) for k in expected for c in ('warm','flush256MiB')},'MISSING_OR_DUPLICATE_TIMING_GROUP')
        for r in rows:
            k=key(r);stats=group(r,captured[k]);cases.append(dict(rank=rank,cohort=k[0],actual_M=ms[k[0]],step=k[1],layer=k[2],condition=r['condition'],route_geometry=geometries[k],**stats))
            bucket=pooled[(k[0],r['condition'])]
            for q in stats['quartets']:bucket['A'].extend([q['raw_graph_microseconds'][0],q['raw_graph_microseconds'][3]]);bucket['B'].extend(q['raw_graph_microseconds'][1:3]);bucket['quartet_differences'].append(q['B_minus_A_span_us'])
    diagnostic=[dict(cohort=c,condition=t,raw_A_samples=len(v['A']),raw_B_samples=len(v['B']),
        A_span_mean_us=mean(v['A']),B_span_mean_us=mean(v['B']),B_over_A_means=ratio(mean(v['B']),mean(v['A'])),
        A_diagnostic_average_mean_us=mean(v['A'])/16,B_diagnostic_average_mean_us=mean(v['B'])/16,
        quartet_span_difference_mean_us=mean(v['quartet_differences']),quartet_diagnostic_average_difference_mean_us=mean(v['quartet_differences'])/16,
        slower_quartets=sum(d>0 for d in v['quartet_differences']),
        scope='Diagnostic pooling across ranks/layers/steps; not a per-case effect or model speedup') for (c,t),v in sorted(pooled.items())]
    return dict(schema='GLM53_MOE_SAVED_GRAPH_ABBA_ANALYSIS_V1',status='COMPLETED_GRAPH_COMPONENT_SAVED_ANALYSIS',run=str(RUN),input_id=input_id,
        original_plan_sha256=args.plan_sha256,terminal_receipt_sha256=args.terminal_sha256,actual_tool_session=71683,health=health,
        actual_tool_exit=exit_code,original_parent_result=parent,original_supervisor_result=supervisor,
        cases=cases,diagnostic_pooled_summaries=diagnostic,counts=dict(cases=384,quartets=3072,ABBA_samples=12288,AA_pairs=1536,empty_samples=1536,
            eager_all_rank_baselines=192,graph_all_rank_baselines=192,local_candidate_eager_comparisons=192,local_candidate_graph_comparisons=192),
        repeat_count=16,policy='Every raw graph span/sample/control/loss retained; no removal, subtraction or performance threshold',
        scope='Captured sequential gate/up graph spans include device graph/event scheduling; span/16 is a diagnostic average, not isolated kernel busy time. One pressure write precedes the whole graph. No model/OMP/physical-DRAM/roofline claim.',
        intermediate_16_outputs='UNOBSERVED; final sentinel-overwritten output checked',exclusive_HIP_provider_attestation='UNASSESSED',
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
