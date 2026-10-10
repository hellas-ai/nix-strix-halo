#!/usr/bin/env python3
"""REPORT_ONLY native clock diagnostic bound to the reviewed frozen fixture."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import struct
import sys

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE = G/'codex/bf16-layout-prefill-supervisor-v1.py'
BASE_SHA = 'f6eb35857c6865199263474a48b843456b998146d79e365bdc775f253c270aac'
FIXTURE = G/'codex/phase-clock-rate-diagnostic-fixture-v1'
MANIFEST_SHA = '9e15d685062c85d516e6d79a880b1d6d566ffdbf74127ee3e94c9df052c61c34'
PARENT_SHA = 'a2d9b3705d9638e79c0b4f37b3ee0cb4b1d601d698694c1e02fe83673491a38c'
LABEL = 'codex-phase-clock-rate-diagnostic-v1'
COUNTS = (2, 512, 2048, 4096)
CAPTURE_COUNTS = (0, *COUNTS)
MODES = ('trace_disabled', 'flag_disabled', 'flag_enabled')
HIP_PATH = '/nix/store/78y0gd6mgfzi329mpqjm85j6qdawdal7-python3.13-therock-python-wheels-gfx1151-10.0.0/lib/python3.13/site-packages/_rocm_sdk_core/lib/libamdhip64.so.7'
HIP_SHA = '1a8bcd00d05cce36bebcf4acf30289f36f6562ec532e9c618c42e9bd2d90ed05'
CLOCK_POLICY = dict(ratio_min=.8, ratio_max=1.05, ratio_min_marker_nodes=512,
    containment_floor_us=1., containment_RTC_ticks=2,
    interpretation='EMPIRICAL_GUARD_NOT_PHYSICAL_CLOCK_PRECISION_PROOF')
FIT_POLICY = dict(training_payload=False, training_counts=[2,512,2048], training_reps=[0,1],
    later_counts=[2,512,2048], later_reps=[2,3], long_held_out_count=4096,
    equation='graph_us = intercept_us + slope_us_per_RTC_tick * tick_delta',
    corrected_timestamps=False, numerical_or_physical_qualification=False)
SYMBOLS = {
    'helper': ('hipGetDevice','hipMalloc','hipHostMalloc','hipMemset','hipDeviceGetAttribute',
        'hipFree','hipHostFree','__hipPushCallConfiguration','__hipPopCallConfiguration','hipLaunchKernel',
        'hipGetLastError','hipMemsetAsync','hipMemcpyAsync','__hipRegisterFatBinary',
        '__hipRegisterFunction','__hipUnregisterFatBinary'),
    'torch_graph_events': ('hipStreamBeginCapture','hipStreamEndCapture','hipGraphInstantiate','hipGraphLaunch',
        'hipEventCreateWithFlags','hipEventRecord','hipEventRecordWithFlags','hipEventQuery','hipEventElapsedTime'),
    'graph_inspector': ('hipGraphGetNodes','hipGraphGetEdges','hipGraphNodeGetType','hipGraphEventRecordNodeGetEvent'),
}


class InvalidDiagnostic(ValueError): pass


def need(value, code):
    if not value: raise InvalidDiagnostic(code)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def integer(value, low=0): return type(value) is int and value >= low


def finite(value, low=0): return type(value) in (int,float) and math.isfinite(value) and value >= low


def pin(value): return type(value) is str and re.fullmatch('[0-9a-f]{64}',value) is not None


def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def require_bindings():
    need(pin(MANIFEST_SHA) and pin(PARENT_SHA), 'UNBOUND_SOURCE_ONLY_NO_LEASE')


def same(actual, expected):
    # This tolerance compares independent floating-point summary evaluation,
    # not physical clocks. Raw queried-rate assessments below compare exactly.
    if type(expected) is float:
        return type(actual) in (int,float) and math.isfinite(actual) and math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-10)
    if type(expected) is dict:
        return type(actual) is dict and actual.keys()==expected.keys() and all(same(actual[k],v) for k,v in expected.items())
    if type(expected) is list:
        return type(actual) is list and len(actual)==len(expected) and all(same(a,b) for a,b in zip(actual,expected))
    return type(actual) is type(expected) and actual==expected


def exact(actual, expected):
    if type(actual) is not type(expected): return False
    if type(expected) is dict:
        return actual.keys()==expected.keys() and all(exact(actual[k],v) for k,v in expected.items())
    if type(expected) is list:
        return len(actual)==len(expected) and all(exact(a,b) for a,b in zip(actual,expected))
    return actual==expected


def check_assessment(assessment, ticks, frequency, graph_us, count):
    need(integer(frequency,1) and finite(graph_us) and graph_us>0 and integer(ticks['first'],1)
         and integer(ticks['last'],1) and ticks['first']<ticks['last'],'CLOCK_RAW_INPUTS')
    chain=(ticks['last']-ticks['first'])*1000/frequency;ratio=chain/graph_us
    allowance=max(1.,2*1000/frequency);contained=chain<=graph_us+allowance
    required=count>=512;ratio_pass=.8<=ratio<=1.05;accepted=contained and (not required or ratio_pass)
    expected=dict(status=('PASS_EMPIRICAL_RATIO_AND_CONTAINMENT' if required else 'PASS_CONTAINMENT_ONLY')
        if accepted else 'FAIL_EMPIRICAL_CLOCK_AGREEMENT',accepted=accepted,chain_elapsed_us=chain,
        graph_elapsed_us=graph_us,chain_to_graph_ratio=ratio,containment_allowance_us=allowance,
        contained=contained,two_sided_ratio_required=required,two_sided_ratio_accepted=ratio_pass,
        native_clock_khz=frequency,policy=CLOCK_POLICY)
    need(exact(assessment,expected),'QUERIED_RATE_ASSESSMENT_RECOMPUTED')
    return chain


def check_ticks(tick,count):
    need(tick['count']==count and type(tick['count']) is int and tick['strictly_increasing'] is True
         and tick['unused_endpoints_zero'] is True and integer(tick['first'],1)
         and integer(tick['last'],1) and tick['first']<tick['last'] and pin(tick['ticks_sha256']), 'COMPLETE_RAW_TICKS')


def fit(points):
    x=[p['tick_delta'] for p in points];y=[p['graph_elapsed_us'] for p in points]
    xm=math.fsum(x)/len(x);ym=math.fsum(y)/len(y)
    denominator=math.fsum((a-xm)**2 for a in x);need(denominator>0,'FIT_RANGE')
    slope=math.fsum((a-xm)*(b-ym) for a,b in zip(x,y))/denominator
    intercept=ym-slope*xm;need(finite(slope) and slope>0 and math.isfinite(intercept),'FIT_FINITE')
    return dict(status='AFFINE_FIT_RECORDED_NO_QUALIFICATION',points=len(points),intercept_us=intercept,
        slope_us_per_RTC_tick=slope,effective_khz_diagnostic=1000/slope,equation=FIT_POLICY['equation'])


def predictions(points,model):
    rows=[]
    for p in points:
        value=model['intercept_us']+model['slope_us_per_RTC_tick']*p['tick_delta']
        rows.append(dict(payload_kernel=p['payload_kernel'],marker_nodes=p['marker_nodes'],rep=p['rep'],
            graph_prediction_us=value,prediction_residual_us=p['graph_elapsed_us']-value))
    r=[p['prediction_residual_us'] for p in rows]
    return dict(points=len(points),residual_us_min=min(r),residual_us_max=max(r),residual_us_median=statistics.median(r),
        residual_us_RMS=math.sqrt(math.fsum(v*v for v in r)/len(r)),raw_predictions=rows)


def check_summary(report,points):
    training=[p for p in points if not p['payload_kernel'] and p['marker_nodes'] in (2,512,2048) and p['rep']<2]
    later=[p for p in points if not p['payload_kernel'] and p['marker_nodes'] in (2,512,2048) and p['rep']>=2]
    long=[p for p in points if not p['payload_kernel'] and p['marker_nodes']==4096]
    payload=[p for p in points if p['payload_kernel']]
    need(list(map(len,(training,later,long,payload)))==[6,6,4,16],'PREDECLARED_DISJOINT_COHORTS')
    a,b=fit(training),fit(later);control=report['controls']['backpressure']['clock_agreements']
    expected=dict(status='REPORT_ONLY_AFFINE_AND_HELD_OUT_PREDICTIONS',policy=FIT_POLICY,
        training_points=training,training_fit=a,training_residuals=predictions(training,a),
        later_empty_cohort=predictions(later,a),long_empty_held_out=predictions(long,a),payload_held_out=predictions(payload,a),
        later_empty_fit=b,cohort_drift=dict(effective_khz_difference=b['effective_khz_diagnostic']-a['effective_khz_diagnostic'],
            effective_khz_difference_percent=100*(b['effective_khz_diagnostic']/a['effective_khz_diagnostic']-1),
            intercept_us_difference=b['intercept_us']-a['intercept_us'],interpretation='ORDERED_EMPTY_REPETITION_COHORTS_NOT_PHYSICAL_CLOCK_DRIFT_PROOF'),
        queried_rate_assessment_counts=dict(timed_chains=32,timed_disagreements=sum(not p['queried_rate_assessment']['accepted'] for p in points),
            backpressure_chains=4,backpressure_disagreements=sum(not r['clock_agreement']['accepted'] for r in control)),
        corrected_timestamps=False,calibration_qualification='NOT_QUALIFIED_REPORT_ONLY',physical_clock_precision='UNASSESSED')
    need(same(report['rate_diagnostic'],expected),'INDEPENDENT_PREDECLARED_FIT_AND_HELD_OUT_RECOMPUTED')


def check_sidecars(report,root,chronology):
    root=Path(root)
    need('..' not in root.parts and root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents)), 'SAFE_EVIDENCE_ROOT')
    directories=[root/'replay-records',root/'remote-evidence'/'replay-records']
    expected={f'{i:03d}.json' for i in range(100)}
    for directory in directories:
        need(directory.is_dir() and not any(p.is_symlink() for p in (directory,*directory.parents))
             and {p.name for p in directory.iterdir()}==expected,'EXACT_EXCLUSIVE_RAW_FILE_INVENTORY')
    refs=report['replay_checkpoints'];need(len(refs)==100,'HUNDRED_RAW_REFERENCES')
    for sequence,((kind,metadata,row),ref) in enumerate(zip(chronology,refs)):
        name=f'replay-records/{sequence:03d}.json';path=root/name
        need(set(ref)=={'sequence','kind','file','sha256'} and integer(ref['sequence']) and ref['sequence']==sequence
             and ref['kind']==kind and ref['file']==name and pin(ref['sha256']),'CONFINED_CHRONOLOGICAL_RAW_REFERENCE')
        need(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=65536
             and sha(path)==ref['sha256']==sha(directories[1]/path.name),'RAW_HASH_AND_ORIGINAL_COPY')
        raw=json.loads(path.read_text())
        actual={k:v for k,v in row.items() if k not in ('durable_replay_checkpoint','rep')}
        need(set(raw)=={'schema','sequence','kind','metadata','raw'} and raw['schema']=='GLM53_PHASE_CLOCK_RAW_REPLAY_V1'
             and integer(raw['sequence']) and raw['sequence']==sequence and raw['kind']==kind
             and exact(raw['metadata'],metadata) and exact(raw['raw'],actual) and exact(row['durable_replay_checkpoint'],ref),
             'EXCLUSIVE_RAW_AGGREGATE_CORRESPONDENCE')


def validate_data(report,plan,root):
    need(plan['schema']=='GLM53_PHASE_CLOCK_RATE_DIAGNOSTIC_PLAN_V1' and plan['counts']==list(COUNTS)
         and plan['capture_counts']==list(CAPTURE_COUNTS) and plan['modes']==list(MODES) and plan['repetitions']==4
         and exact(plan['clock_policy'],CLOCK_POLICY) and exact(plan['fit_policy'],FIT_POLICY) and plan['report_only'] is True,'PREDECLARED_PLAN')
    need(report['status']=='PHASE_CLOCK_RATE_DIAGNOSTIC_RECORDED' and report['scope']==plan['scope']
         and report['timing_scope']=='RAW_CAPTURED_AND_COMPLETE_CALL' and report['native_clock_slots_canaries']=='PASS'
         and report['model_quality']==report['PM4_retention']=='UNASSESSED' and report['model_requests'] is False
         and report['hardware_counters'] is False and report['report_only'] is True
         and report['calibration_qualification']=='NOT_QUALIFIED_REPORT_ONLY' and exact(report['fit_policy'],FIT_POLICY)
         and report['clock_records_scope']=='SLOT_PUBLICATION_ONLY_CLOCK_RATE_UNQUALIFIED'
         and report['stage']=={'name':'FINALIZE'} and report['gpu_arch'].split(':')[0]=='gfx1151','REPORT_ONLY_COMPLETION_SCOPE')
    frequency=report['native_clock_khz'];need(integer(frequency,1),'QUERIED_RATE')
    identity=report['HIP_API_identity'];symbols=identity['symbols']
    need(identity['status']=='ONE_RESOLVED_HIP_ELF' and identity['path']==str(Path(HIP_PATH).resolve())
         and identity['sha256']==HIP_SHA and report['loaded_HIP_runtime']=={identity['path']:HIP_SHA}
         and identity['retained_PM4_backend']=='UNASSESSED' and len(symbols)==29
         and {(r['scope'],r['symbol']) for r in symbols}=={(k,n) for k,v in SYMBOLS.items() for n in v}
         and {r['resolved_path'] for r in symbols}=={identity['path']} and {r['sha256'] for r in symbols}=={HIP_SHA}
         and len({r['ELF_base'] for r in symbols})==1 and all(integer(r['address'],1) and integer(r['ELF_base'],1) for r in symbols),'ONE_HIP_ELF_AND_EXACT_29_SYMBOLS')
    topologies=report['topologies'];groups=report['timings']
    need([(r['payload_kernel'],r['marker_nodes']) for r in topologies]==[(p,c) for p in (False,True) for c in CAPTURE_COUNTS]
         and [(r['payload_kernel'],r['marker_nodes']) for r in groups]==[(p,c) for p in (False,True) for c in COUNTS],'EXACT_CAPTURE_TIMING_GROUPS')
    topology_by={}
    for r in topologies:
        t=r['topology'];c=r['marker_nodes'];p=r['payload_kernel'];k=c+int(p)
        need(type(p) is bool and integer(c) and r['instantiated'] is True and finite(r['prior_event_window_us']) and r['prior_event_window_us']>0
             and r['payload_pair_ordinal']==(((c//2)&~1)//2 if p and c else None)
             and t['kernel_nodes']==k and t['node_count']==k+2 and t['event_record_nodes']==2 and t['edges']==k+1
             and t['retained_event_handles_match'] is True and t['linear_event_kernel_event_chain'] is True
             # HIP's null stream handle selects the default replay stream;
             # captured markers still require their explicit capture stream.
             and integer(r['capture_stream_handle'],1) and integer(r['replay_stream_handle']),'EXTERNAL_CAPTURE_TOPOLOGY')
        topology_by[p,c]=r
    need(len({r['capture_stream_handle'] for r in topologies if r['marker_nodes']})==1
         and len({r['replay_stream_handle'] for r in topologies})==1,'SHARED_CAPTURE_MARKER_CAPACITY_AND_REPLAY_STREAM')
    lookup={};points=[];sampled={}
    for group in groups:
        p,c=group['payload_kernel'],group['marker_nodes'];rows=group['raw']
        need(len(rows)==12 and group['disabled_enabled_same_graph'] is True
             and group['numerical_freshness_canaries_input_bits_exact'] is True and group['scope']==plan['scope'],'TIMED_GUARDS')
        for rep in range(4):
            modes=MODES if rep%2==0 else tuple(reversed(MODES))
            for mode,row in zip(modes,rows[rep*3:rep*3+3]):
                need(row['mode']==mode and integer(row['rep']) and row['rep']==rep and row['payload_kernel'] is p
                     and row['marker_nodes']==(0 if mode=='trace_disabled' else c) and row['transport_enabled'] is (mode=='flag_enabled')
                     and row['event_completed_before_read'] is True and row['empty_control_subtracted'] is False
                     and integer(row['host_enqueue_ns']) and finite(row['graph_elapsed_us']) and finite(row['complete_stream_operation_us']),'RAW_BALANCED_MODE_AND_COMPLETED_SPANS')
                lookup[p,c,rep,mode]=row
                if mode=='flag_enabled':
                    check_ticks(row['ticks'],c)
                    chain=check_assessment(row['clock_agreement'],row['ticks'],frequency,row['graph_elapsed_us'],c)
                    need(row['chain_elapsed_us']==chain and integer(row['clock_sample_step'],1) and row['clock_sample_slot']==0,'TIMED_CHAIN_AND_SLOT')
                    points.append(dict(payload_kernel=p,marker_nodes=c,rep=rep,tick_delta=row['ticks']['last']-row['ticks']['first'],
                        graph_elapsed_us=row['graph_elapsed_us'],queried_rate_chain_us=chain,queried_rate_assessment=row['clock_agreement']))
    chronology=[];step=0
    for p in (False,True):
        for rep in range(4):
            for c in (COUNTS if rep%2==0 else tuple(reversed(COUNTS))):
                for mode in (MODES if rep%2==0 else tuple(reversed(MODES))):
                    row=lookup[p,c,rep,mode];chronology.append(('timed_replay',dict(rep=rep,payload_kernel=p,marker_nodes=c),row))
                    if mode=='flag_enabled':
                        step+=1;need(row['clock_sample_step']==step,'TIMED_SAMPLE_CHRONOLOGY');sampled[step]=(p,c,row)
    control=report['controls'];b=control['backpressure'];raw=b['clock_agreements']
    need(set(control)=={'flag_disabled_zero_writes','backpressure'} and control['flag_disabled_zero_writes'] is True
         and b['selected_slots']==[0,1,2,3] and b['fifth_refused'] is True and b['dropped']==1 and b['drained_slots']==4
         and b['query_visibility']=='HOST_WITHHELD_UNTIL_REAL_EVENTS_COMPLETE' and b['natural_GPU_backpressure']=='UNASSESSED'
         and b['model_step_waiting']=='NOT_EXERCISED' and len(raw)==len(b['snapshots'])==4
         and len({r['first'] for r in b['snapshots']})==4,'FOUR_SLOT_WITHHELD_DRAIN_AND_ZERO_WRITES')
    for i,row in enumerate(raw):
        need(row['sequence']==i and row['control']=='withheld_host_completion' and row['interval_scope']=='REPLAY_ONLY_EXTERNAL_EVENT_PAIR'
             and row['ticks']==b['snapshots'][i] and row['clock_sample_step']==33+i and row['clock_sample_slot']==i,'CONTROL_BINDING')
        check_ticks(row['ticks'],4096);check_assessment(row['clock_agreement'],row['ticks'],frequency,row['clock_agreement']['graph_elapsed_us'],4096)
        sampled[33+i]=(True,4096,row);chronology.append(('backpressure_replay',dict(payload_kernel=True,marker_nodes=4096,sequence=i),row))
    check_sidecars(report,root,chronology)
    records=report['clock_records'];need(len(records)==1133,'EXACT_PUBLICATION_COUNT');armed={};parts={};drop=[]
    for row in records:
        s=row['sampled_step'];need(integer(s,1) and integer(row['rank']) and row['rank']==0 and integer(row['pid'],1),'SAMPLE_IDENTITY_TYPES')
        if row['record']=='sample_armed':
            need(s not in armed and s in sampled,'UNIQUE_ARMED_STEP');armed[s]=row
        elif row['record']=='sample_part':
            need(row['status']=='COMPLETE' and row['invalid_count']==0 and row['invalid']==[] and row['clock_khz']==frequency,'COMPLETE_PART_ONLY')
            parts.setdefault(s,[]).append(row)
        else:
            need(row['record']=='sample_dropped' and row['status']=='INVALID_BUSY_SLOTS' and s==37 and row['dropped_busy_slots']==1,'SINGLE_EXPECTED_DROP');drop.append(row)
    need(set(armed)==set(parts)==set(range(1,37)) and len(drop)==1 and sum(map(len,parts.values()))==1096
         and len({r['pid'] for r in records})==1,'EXACT_36_CHAIN_MULTIPART_INVENTORY')
    expected_order=[]
    for s in range(1,33):
        expected_order.append(('sample_armed',s))
        expected_order.extend([('sample_part',s)]*((sampled[s][1]//2+31)//32))
    expected_order.extend(('sample_armed',s) for s in range(33,37));expected_order.append(('sample_dropped',37))
    for s in range(33,37):expected_order.extend([('sample_part',s)]*64)
    need([(r['record'],r['sampled_step']) for r in records]==expected_order,'EXACT_PUBLICATION_CHRONOLOGY')
    for s,(p,c,rawrow) in sampled.items():
        a=armed[s];rows=parts[s];intervals=[];total=(c//2+31)//32
        need(a['sample_slot']==rawrow['clock_sample_slot'] and a['expected_intervals']==c//2 and a['marker_nodes']==c
             and integer(a['sample_every'],1) and a['sample_every']==1 and integer(a['host_select_monotonic_ns'],1)
             and a['diagnostic']=='target_decode_graph_phase_clock','ARMED_RAW_BINDING')
        context=dict(rep=rawrow['rep'],payload_kernel=p) if s<=32 else dict(control='withheld_host_completion',sequence=s-33)
        need(all(exact(a[k],v) for k,v in context.items()),'ARMED_CONTEXT')
        for index,r in enumerate(rows):
            need(r['part']==index and r['parts']==total and r['interval_count']==c//2 and r['sample_slot']==a['sample_slot']
                 and r['marker_nodes']==c and r['sample_every']==1 and r['hidden_size']==4096 and r['num_hidden_layers']==45
                 and r['collected_on_step']==(s if s<=32 else 37) and r['dropped_busy_slots']==(0 if s<=32 else 1)
                 and len(r['intervals'])==min(32,c//2-32*index) and r['host_select_monotonic_ns']==a['host_select_monotonic_ns']
                 and integer(r['host_snapshot_submit_monotonic_ns'],1) and r['host_snapshot_submit_monotonic_ns']>=a['host_select_monotonic_ns']
                 and r['diagnostic']=='target_decode_graph_phase_clock' and all(exact(r[k],v) for k,v in context.items())
                 and r['scope']=='per-source-call stream intervals, nested/overlapping; no busy-time sum','COMPLETE_ORDERED_PART_BINDING')
            intervals.extend(r['intervals'])
        need(len(rows)==total and len(intervals)==c//2,'COMPLETE_PAIR_COVERAGE');ticks=[]
        for ordinal,v in enumerate(intervals):
            need(v['phase']=='calibration' and v['layer']==-1 and integer(v['ordinal']) and v['ordinal']==ordinal and v['operand_geometry']=={}
                 and v['stream_handle']==topology_by[p,c]['capture_stream_handle'] and integer(v['start_tick'],1)
                 and integer(v['end_tick'],1) and v['start_tick']<v['end_tick']
                 and v['elapsed_us']==(v['end_tick']-v['start_tick'])*1000.0/frequency,'PAIR_ENDPOINTS_AND_QUERIED_RATE')
            ticks.extend((v['start_tick'],v['end_tick']))
        need(all(x<y for x,y in zip(ticks,ticks[1:])) and ticks[0]==rawrow['ticks']['first'] and ticks[-1]==rawrow['ticks']['last']
             and hashlib.sha256(b''.join(struct.pack('<Q',v) for v in [*ticks,*([0]*(4096-c))])).hexdigest()==rawrow['ticks']['ticks_sha256'],'FULL_ENDPOINT_HASH_AND_CHAIN_CORRESPONDENCE')
    need(set(report['memory'])=={'torch','torch_final'},'MEMORY_RECEIPTS')
    for memory in report['memory'].values():
        need(all(integer(memory[k]) and memory[k]<1<<30 for k in ('allocated_bytes','reserved_bytes','max_allocated_bytes','max_reserved_bytes')),'TORCH_MEMORY_BOUND')
    check_summary(report,points)
    return dict(status='REPORT_ONLY_RECOMPUTED_STRUCTURE_AND_OBSERVATIONS',raw_replays=100,sampled_chains=36,
        publication_records=1133,calibration_qualification='NOT_QUALIFIED_REPORT_ONLY',physical_clock_precision='UNASSESSED',
        retained_PM4='UNASSESSED',model_quality='UNASSESSED')


def validate_report(h,report):
    root=G/'runs'/LABEL
    owner=h.read(root/'fixture-owner.json')
    h.need(integer(owner['pid'],1) and integer(owner['birth'],1)
           and all(r['pid']==owner['pid'] for r in report['clock_records']),'ACTUAL_GATED_FIXTURE_PID_BINDING')
    return validate_data(report,h.read(FIXTURE/'plan.json'),root)


def supervisor():
    require_bindings()  # precedes support import, any lease and all native work
    need(sha(BASE)==BASE_SHA,'REUSED_OUTER_SOURCE')
    outer=load(BASE,'report_only_reused_BF16_outer')
    outer.OUT=G/'runs'/(LABEL+'-supervisor');outer.LANES=(('clock',FIXTURE,MANIFEST_SHA,PARENT_SHA,LABEL),)
    outer.validate_report=validate_report;previous=outer.plan
    def plan(h):
        result=previous(h);parent=load(FIXTURE/'parent-arm.py','report_only_frozen_parent');parent.verify_manifest(FIXTURE)
        manifest=h.read(FIXTURE/'manifest.json')
        h.need({p.name for p in FIXTURE.iterdir()}==set(manifest['files'])|{'manifest.json'}
               and not any(p.is_symlink() for p in (FIXTURE,*FIXTURE.parents,*FIXTURE.iterdir())),'EXACT_FROZEN_SOURCE_INVENTORY')
        return dict(result,reused_outer_sha256=BASE_SHA,fixture_manifest_sha256=MANIFEST_SHA,
            calibration_qualification='NOT_QUALIFIED_REPORT_ONLY',physical_clock_precision='UNASSESSED',retained_PM4='UNASSESSED')
    outer.plan=plan;outer.__file__=__file__;return outer


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.run:
        outer=supervisor();raise SystemExit(outer.run(outer.helper()))
    if MANIFEST_SHA is None or PARENT_SHA is None:
        print(json.dumps(dict(status='SOURCE_ONLY_UNBOUND_NO_LEASE',label=LABEL,manifest_sha256=MANIFEST_SHA,parent_sha256=PARENT_SHA,
            calibration_qualification='NOT_QUALIFIED_REPORT_ONLY',GPU_run=False,lease_or_child_opened=False),sort_keys=True))
    else:
        outer=supervisor();print(json.dumps(outer.plan(outer.helper()),sort_keys=True,indent=2))
