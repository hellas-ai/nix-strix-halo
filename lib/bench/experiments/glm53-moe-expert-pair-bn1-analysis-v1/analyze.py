#!/usr/bin/env python3
"""Default-unbound saved-only fixed BN1 expert-pair analysis; no native action."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments')
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
HOSTS={'strix-1','strix-2','strix-3','strix-4'}
HEX=re.compile(r'[0-9a-f]{64}\Z')
CHECKS={'all_four_baselines','all_four_candidates','unchanged_four_identities','exact42_stop','strict_idle','owned_zero'}
RUN=None
PINS={}
EXECUTION=None
PARENT=None
PREPARED=None
PLAN=None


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
    need(type(row['actual_tool_session']) is int and row['actual_tool_session']==EXECUTION['actual_tool_session'] and type(row['actual_tool_exit']) is int and row['actual_tool_exit']==0,'WRONG_ACTUAL_TOOL_COMPLETION')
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


def average(row):
    field="logical_call_average_microseconds" if "metadata_evidence" in row else "kernel_average_microseconds"
    need(("kernel_average_microseconds" not in row) if field.startswith("logical") else ("logical_call_average_microseconds" not in row),"AMBIGUOUS_SAMPLE_AVERAGE")
    return row[field]


def duration(row,empty=False):
    value=row['graph_microseconds'];count=0 if empty else 16
    need(type(value) in (int,float) and math.isfinite(value) and (value>=0 if empty else value>0),'GRAPH_DURATION_DOMAIN')
    need(type(row['repeat_count']) is int and row['repeat_count']==count,'GRAPH_REPEAT_COUNT')
    value_average=average(row)
    need(value_average is None if empty else type(value_average) in (int,float) and value_average==value/16,'GRAPH_AVERAGE_DOMAIN')
    return value


def graph_packet(row,expected,geometry):
    equality(row,expected);duration(row)
    kernels=32 if row.get('metadata_evidence',{}).get('mode')=='GPU_PAIR_MAP_FINAL_OUTPUT' else 16
    topology=dict(node_count=kernels+2,event_record_nodes=2,kernel_nodes=kernels,edges=kernels+1,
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
        quartets.append(dict(quartet=q,raw_graph_microseconds=spans,raw_logical_call_average_microseconds=[average(r) for r in raw],raw_average_fields=['logical_call_average_microseconds' if 'metadata_evidence' in r else 'kernel_average_microseconds' for r in raw],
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
            aa.append(dict(pair=i,raw_graph_microseconds=[a,b],raw_kernel_average_microseconds=[average(r) for r in c['samples']],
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
        average_scope='Whole captured span/16: A is one baseline kernel per call; C4 B includes metadata and projection. No kernel busy-time or additive empty-control assumption')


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
    need(parent_owner['source']=={'path':str(run/'src/parent.py'),'sha256':PINS[str(ROOT/'glm53-moe-expert-pair-bn1-parent-v1/parent.py')]},'ACTUAL_PARENT_SOURCE')
    for name in ('parent.py','remote-helper.py','remote-guardian.py'):
        check_ref({'path':str(run/'src'/name),'sha256':PINS[str(ROOT/'glm53-moe-expert-pair-bn1-parent-v1'/name)]},inventory)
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
        if source:need(inventory[str(left)]==PINS[str(ROOT/'glm53-moe-expert-pair-bn1-parent-v1'/source)],'REMOTE_HELPER_SOURCE')
    for p in (lane/'remote-guardian.py',directory/'remote-guardian.py'):
        check_ref({'path':str(p),'sha256':PINS[str(ROOT/'glm53-moe-expert-pair-bn1-parent-v1/remote-guardian.py')]},inventory)
    wrapper=file(lane/'fixture/plan.json',inventory)
    need(wrapper==dict(schema='GLM53_MOE_REPLAY_GUARDIAN_PLAN_V1',runtime=plan_ref['runtime'],
        remote_helper_sha256=PINS[str(ROOT/'glm53-moe-expert-pair-bn1-parent-v1/remote-helper.py')],
        component_source={'path':str(ROOT/'glm53-moe-expert-pair-bn1-component-v1/component.py'),'sha256':PINS[str(ROOT/'glm53-moe-expert-pair-bn1-component-v1/component.py')]},
        component_plan=plan_ref['ref'],rank=rank,mode=mode,input_id=input_id),'NATIVE_WRAPPER_BINDING')
    report=file(directory/'gpu.json',inventory)
    need(regular(directory/'gpu.json')==regular(directory/'native-output/result.json'),'NATIVE_REPORT_COPY')
    inventory[str(directory/'native-output/result.json')]=inventory[str(directory/'gpu.json')]
    progress=regular(directory/'native-output/progress.jsonl');need(sha(progress)==report['progress_sha256'],'NATIVE_PROGRESS_HASH')
    inventory[str(directory/'native-output/progress.jsonl')]=sha(progress)
    validate_progress(report,progress,mode)
    PARENT.validate_compiler(report,directory/'native-output',mode=='candidate')
    for kernel in report['compiled_kernels']['kernels']:
        for artifact in kernel['artifacts'].values():
            if artifact['ref'] is not None:
                ref=artifact['ref'];path=directory/'native-output'/ref['path']
                inventory[str(path)]=sha(regular(path,16*1024*1024))
    return report


def validate_progress(report,progress,mode):
    need(mode in ('baseline','candidate'),'NATIVE_MODE')
    rows=[parse(line) for line in progress.splitlines()]
    need(len(rows)==(5284 if mode=='candidate' else 96),'NATIVE_PROGRESS_COUNT')
    PARENT.validate_progress(report,progress,report['rank'],PREPARED,PLAN,mode=='candidate')


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def source_check(binding):
    template=parse(regular(HERE/'binding-unbound.json'))
    need(set(binding)==set(template),'BINDING_SCHEMA')
    need({k:v for k,v in binding.items() if k!='bindings'}=={k:v for k,v in template.items() if k!='bindings'},'ANALYSIS_SOURCE_OR_POLICY_CHANGED')
    need(set(binding['bindings'])==set(template['bindings']),'EXECUTION_BINDING_SCHEMA')
    inventory={}
    for path,pin in binding['required_source_pins'].items():check_ref(dict(path=path,sha256=pin),inventory)
    check_ref(binding['reviewed_graph_analyzer'],inventory)
    check_ref(binding['reviewed_corrected_BN2_analyzer'],inventory)
    configuration(parse(regular(ROOT/'glm53-moe-expert-pair-bn1-component-v1/plan-unbound.json')))
    return inventory


def bind(binding):
    global RUN,PINS,EXECUTION
    need(type(binding) is dict and type(binding.get('bindings')) is dict,'BINDING_SCHEMA')
    e=binding['bindings']
    for name in ('run_dir','terminal_receipt','original_plan','outer_source','actual_tool_session','input_id'):
        need(e.get(name) is not None,'UNBOUND_'+name)
    need(type(e['actual_tool_session']) is int and e['actual_tool_session']>0,'ACTUAL_SESSION_DOMAIN')
    need(type(e['input_id']) is str and HEX.fullmatch(e['input_id']),'BOUND_INPUT_ID')
    need(type(e['run_dir']) is str and re.fullmatch('codex-[a-z0-9_-]+',Path(e['run_dir']).name),'RUN_NAMESPACE')
    run=Path(e['run_dir']);need(run.parent==G/'runs' and not any(p.is_symlink() for p in (run,*run.parents)),'RUN_PATH')
    inventory=source_check(binding)
    for name in ('terminal_receipt','original_plan','outer_source'):check_ref(e[name],inventory)
    EXECUTION=e;RUN=run;PINS=dict(binding['required_source_pins'])
    PINS[e['outer_source']['path']]=e['outer_source']['sha256']
    return inventory


def compiler_rows(report,rank,mode):
    rows=[]
    for i,row in enumerate(report['compiled_kernels']['kernels']):
        rows.append(dict(rank=rank,lane=mode,specialization_index=i,role=row['role'],
            **{key:value['value'] for key,value in row['attributes'].items()},
            attribute_status={key:value['status'] for key,value in row['attributes'].items()},
            artifacts=row['artifacts'],occupancy='UNASSESSED'))
    for role in report['compiled_kernels']['unavailable_launch_result_roles']:
        rows.append(dict(rank=rank,lane=mode,role=role,specialization_index=None,n_regs=None,n_spills=None,shared=None,num_warps=None,
            attribute_status='LAUNCH_RESULT_UNAVAILABLE',artifacts=None,occupancy='UNASSESSED'))
    return rows


def configuration(plan):
    baseline=dict(BLOCK_N=2,K=4096,KG=16,MUL_ROUTE=False,N=1024,SKIP_ZERO_ROUTE=True,TOP_K=8,num_stages=1,num_warps=4)
    paired={**baseline,'BLOCK_N':1}
    encode=lambda x:json.dumps(x,sort_keys=True,allow_nan=False)
    need(encode(plan['call'])==encode(baseline) and encode(plan['paired_call'])==encode(paired),'FIXED_BN1_PAIRED_BN2_BASELINE_CALLS')
    return dict(baseline_A_and_C1_call=baseline,paired_C4_call=paired,
        A_and_C1_grid=[512,'M*8'],paired_C4_grid=[1024,32],metadata_grid=[1],
        repeat_count=16,A_kernel_nodes=16,B_C1_kernel_nodes=16,B_C4_kernel_nodes=32)


def capture_files(structure,root):
    need(structure['schema']=='GLM53_MOE_SAVED_OPERANDS_STRUCTURE_V2'
        and structure['status']=='PASS_SAVED_OPERAND_STRUCTURE','CAPTURE_STRUCTURE_SCHEMA')
    rows=structure['ranks']
    need(type(rows) is list and len(rows)==4,'CAPTURE_STRUCTURE_FOUR_RANK_LIST')
    inventory={}
    for rank,row in enumerate(rows):
        need(type(row['rank']) is int and row['rank']==rank,'CAPTURE_STRUCTURE_RANK_ORDER')
        pins=row['file_sha256']
        need(type(pins) is dict and set(pins)=={'operands.bin','records.jsonl'}
            and all(type(pin) is str and HEX.fullmatch(pin) for pin in pins.values()),'CAPTURE_STRUCTURE_FILE_PINS')
        for name,pin in pins.items():inventory[str(root/f'rank-{rank}'/name)]=pin
    return inventory


def analyze(binding):
    global PARENT,PREPARED,PLAN
    inventory=bind(binding)
    terminal_row=parse(check_ref(EXECUTION['terminal_receipt'],inventory))
    need(terminal_row['run']==str(RUN),'WRONG_RUN_NAMESPACE')
    parent=parse(check_ref(terminal_row['parent_result'],inventory))
    supervisor=parse(check_ref(terminal_row['supervisor_result'],inventory));exit_code=terminal(terminal_row,supervisor)
    need(terminal_row['parent_result']['path']==str(RUN/'parent-result.json'),'PARENT_NAMESPACE')
    outer=RUN.with_name(RUN.name+'-supervisor')
    need(terminal_row['supervisor_result']['path']==str(outer/'result.json'),'OUTER_NAMESPACE')
    failed=completion(parent,supervisor,exit_code)
    zero(supervisor['cleanup']['aggregate']);need(supervisor['cleanup']['individual_children']==['replay-parent'],'OUTER_CHILD_LEDGER')
    source_pins=terminal_row['source_pins']
    need(all(source_pins.get(p)==h for p,h in PINS.items()),'REVIEWED_SOURCE_PINS_REQUIRED')
    for p,h in source_pins.items():check_ref(dict(path=p,sha256=h),inventory)
    plan_ref=EXECUTION['original_plan'];raw=check_ref(plan_ref,inventory);plan=parse(raw)
    need(source_pins.get(plan_ref['path'])==plan_ref['sha256'],'BOUND_PLAN_SOURCE_PIN')
    template=file(ROOT/'glm53-moe-expert-pair-bn1-component-v1/plan-unbound.json',inventory)
    need({k:v for k,v in plan.items() if k!='bindings'}=={k:v for k,v in template.items() if k!='bindings'}
        and set(plan['bindings'])==set(template['bindings']),'ORIGINAL_SOURCE_OR_POLICY_CHANGED')
    config=configuration(plan)
    need(regular(RUN/'baseline-plan.json')==raw,'ORIGINAL_PLAN_COPY');inventory[str(RUN/'baseline-plan.json')]=sha(raw)
    for ref in plan['bindings'].values():
        if ref is not None:check_ref(ref,inventory)
    need(plan['bindings']['baseline_all_ranks'] is None,'ORIGINAL_PLAN_ALREADY_HAS_GATE')
    component=load(ROOT/'glm53-moe-expert-pair-bn1-component-v1/component.py','saved_pair_component')
    PREPARED=component.preflight(plan);PLAN=plan
    PARENT=load(ROOT/'glm53-moe-expert-pair-bn1-parent-v1/parent.py','saved_pair_parent')
    need(PREPARED['input_id']==EXECUTION['input_id'],'PREPARED_INPUT_ID')
    cp=parse(check_ref(plan['bindings']['capture_plan'],inventory));ms={c['label']:c['actual_M'] for c in cp['cohorts']}
    package=Path(plan['runtime'])/'lib/python3.13/site-packages/sglang'
    for name,pin in {**plan['installed_sources'],**cp['source_sha256']}.items():
        check_ref(dict(path=str(package/name),sha256=pin),inventory)
    inventory.update(capture_files(PREPARED['structure'],Path(cp['capture_root'])))
    native=PREPARED['native_environment']
    for ref in [native['python'],*native['modules'].values()]:check_ref(ref,inventory)
    scope=parse(check_ref(plan['bindings']['scope_attestation'],inventory))
    for row in scope['ranks'].values():check_ref(row['evidence'],inventory)
    expected={(cohort,s,l) for cohort in ms for s in range(4) for l in (3,24,44)}
    need(len(expected)==48 and sorted(ms.values())==[1,1,4,4],'CAPTURE_COHORT_GEOMETRY')
    source_plan=file(outer/'source-plan.json',inventory)
    need(source_plan['source_sha256']==EXECUTION['outer_source']['sha256'] and source_plan['parent_sha256']==PINS[str(ROOT/'glm53-moe-expert-pair-bn1-parent-v1/parent.py')],'OUTER_AND_PARENT_SOURCE_BINDING')
    need(source_plan['original_plan']==plan_ref['path'] and source_plan['original_plan_sha256']==plan_ref['sha256'],'OUTER_PLAN_BINDING')
    input_id=source_plan['input_id'];need(input_id==EXECUTION['input_id'],'OUTER_INPUT_ID')
    gate=file(RUN/'all-rank-baseline.json',inventory)
    need(gate['schema']=='GLM53_MOE_BASELINE_ALL_RANKS_V2' and gate['status']=='PASS_ALL_CAPTURED_BASELINES' and set(gate['reports'])=={'0','1','2','3'},'ALL_RANK_BASELINE_GATE')
    component.baseline_gate(dict(path=str(RUN/'all-rank-baseline.json'),sha256=inventory[str(RUN/'all-rank-baseline.json')]),input_id,PREPARED['packets'])
    candidate=file(RUN/'candidate-plan.json',inventory)
    without_gate=parse(json.dumps(candidate).encode());without_gate['bindings']['baseline_all_ranks']=None
    need(without_gate==plan and candidate['bindings']['baseline_all_ranks']==dict(path=str(RUN/'all-rank-baseline.json'),sha256=inventory[str(RUN/'all-rank-baseline.json')]),'CANDIDATE_GATE_OR_POLICY_CHANGED')
    health=lifecycle(RUN,outer,supervisor,failed,inventory)
    cases=[];compiled=[];controls=[];evidence=[]
    for rank in range(4):
        need(gate['reports'][str(rank)]['path']==str(RUN/f'baseline-rank-{rank}/remote-evidence/gpu.json'),'BASELINE_GATE_NAMESPACE')
        check_ref(gate['reports'][str(rank)],inventory)
        refs={mode:dict(runtime=plan['runtime'],ref=dict(path=str(RUN/(mode+'-plan.json')),
            sha256=inventory[str(RUN/(mode+'-plan.json'))])) for mode in ('baseline','candidate')}
        baseline=native_copy(RUN,rank,'baseline',refs['baseline'],input_id,inventory)
        report=native_copy(RUN,rank,'candidate',refs['candidate'],input_id,inventory)
        for mode,row in (('baseline',baseline),('candidate',report)):
            need(row['rank']==rank and row['input_id']==input_id,'REPORT_RANK_OR_INPUT_ID')
            compiled.extend(compiler_rows(row,rank,mode))
            evidence.append(dict(rank=rank,lane=mode,report=dict(path=str(RUN/f'{mode}-rank-{rank}/remote-evidence/gpu.json'),sha256=inventory[str(RUN/f'{mode}-rank-{rank}/remote-evidence/gpu.json')]),
                progress_rows=5284 if mode=='candidate' else 96,torch_peak_allocated_bytes=row['torch_peak_allocated_bytes'],
                graph_final_outputs_only=True,compiler_evidence=row['compiled_kernels']))
        captured={key(r):r['captured_sha256'] for r in baseline['packets']}
        geometries={key(r):r['route_geometry'] for r in baseline['packets']}
        controls.append(dict(rank=rank,reference_scope='ORIGINAL_BASELINE_ON_CLONED_ROUTES',rows=report['route_controls']))
        for row in report['timings']:
            k=key(row);stats=group(row,captured[k])
            cases.append(dict(rank=rank,cohort=k[0],actual_M=ms[k[0]],step=k[1],layer=k[2],condition=row['condition'],route_geometry=geometries[k],
                A_kernel_nodes=16,B_kernel_nodes=32 if ms[k[0]]==4 else 16,
                B_logical_call='GPU metadata then fixed BN1 pair projection' if ms[k[0]]==4 else 'Unchanged original BN2 baseline',
                **stats))
    need(len(cases)==384,'ALL_384_CASES_REQUIRED')
    return dict(schema='GLM53_MOE_EXPERT_PAIR_BN1_SAVED_ABBA_ANALYSIS_V1',status='COMPLETED_EXPERT_PAIR_BN1_COMPONENT_SAVED_ANALYSIS',
        run=str(RUN),input_id=input_id,actual_tool_session=EXECUTION['actual_tool_session'],actual_tool_exit=exit_code,
        original_plan_sha256=plan_ref['sha256'],terminal_receipt_sha256=EXECUTION['terminal_receipt']['sha256'],
        health=health,original_parent_result=parent,original_supervisor_result=supervisor,cases=cases,configuration=config,
        synthetic_baseline_reference_controls=controls,compiler_specialization_table=compiled,native_evidence=evidence,
        prepared_capture_structure=PREPARED['structure'],working_tensor_upper_bound=PREPARED['working_tensor_upper_bound'],
        counts=dict(cases=384,quartets=3072,ABBA_samples=12288,AA_pairs=1536,empty_samples=1536,
            eager_all_rank_baselines=192,graph_all_rank_baselines=192,local_candidate_eager_comparisons=192,
            local_candidate_graph_comparisons=192,synthetic_baseline_reference_controls=16),repeat_count=16,
        scope='Fixed paired C4 BN1: B is32 kernels representing16 metadata+BN1 projection logical calls; C1 B and A are16 original BN2 baseline kernels. Whole event span/16 is a logical-call diagnostic, not kernel busy time. No kernel/clock/cache/host-causality, occupancy/DRAM/model/OMP gain inference.',
        policy='Every8 ABBA/4 AA/4 empty samples, measured first samples and losses retained; no subtraction, removal or performance threshold.',
        intermediate_16_outputs='UNOBSERVED; final sentinel-overwritten output/map checked',
        constructor_first_replay='Not persisted by native producer; no claim to reconstruct it',
        first_timed_ABBA_sample='Retained in quartet0 for every case',
        source_scope_unattested=['online_reload','loaded_object_state'],exclusive_HIP_provider_attestation='UNASSESSED',
        saved_files_sha256=inventory)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binding',type=Path,default=HERE/'binding-unbound.json');p.add_argument('--binding-sha256')
    p.add_argument('--analyze',action='store_true');p.add_argument('--out',type=Path)
    args=p.parse_args();raw=regular(args.binding);binding=parse(raw)
    if not args.analyze:
        source_check(binding)
        print(json.dumps(dict(status='LOCAL_UNBOUND_SOURCE_PLAN_ONLY',execution_bindings=binding['bindings'],live_actions=False)))
        return
    need(args.binding_sha256 is not None and sha(raw)==args.binding_sha256,'BINDING_HASH_REQUIRED')
    need(args.out is not None and args.out.is_absolute() and not args.out.exists()
        and not any(p.is_symlink() for p in (args.out,*args.out.parents)),'FRESH_OUTPUT_REQUIRED')
    run=binding['bindings'].get('run_dir')
    if run:
        need(not args.out.is_relative_to(Path(run)) and not args.out.is_relative_to(Path(run+'-supervisor')),'OUTPUT_INSIDE_RUN')
    need(not args.out.is_relative_to(ROOT) and not args.out.is_relative_to(HERE),'OUTPUT_INSIDE_SOURCE')
    report=analyze(binding)
    with args.out.open('x') as stream:
        json.dump(report,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    print(json.dumps(dict(status=report['status'],out=str(args.out),sha256=sha(args.out.read_bytes()),cases=len(report['cases']))))


if __name__=='__main__':main()
