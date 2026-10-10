#!/usr/bin/env python3
"""Completed CPU/map and nonblocking Python stack audit; saved reads only."""
import argparse, ast, hashlib, importlib.util, json, math, os, re, sys
from pathlib import Path
sys.dont_write_bytecode=True
BASE=Path(__file__).with_name('audit-startup-observation-v13.py')
BASE_SHA='8a1bd468d2518f8a83a521fa70b2d8bb98197e70fdb1fb110a936658f9b9f925'
assert hashlib.sha256(BASE.read_bytes()).hexdigest()==BASE_SHA
s=importlib.util.spec_from_file_location('startup_cpu_stack_saved_base',BASE);P=importlib.util.module_from_spec(s);s.loader.exec_module(P)
F=P.F;G=F.G
R17=G/'runs/codex-production-startup-observation-v17'
R18=G/'runs/codex-production-startup-stack-v18'
S17=G/'codex/root-observe-production-startup-v17.py'
S18=G/'codex/root-observe-production-stacks-v18.py'
SOURCE_PINS={S17:'95f89197d81b4e33665d40e9c636054a75b9a7b7680ea9ee0c167c10f6907ae5',S18:'19f3daa5777807a24796cf8fb25af299292be5b00f109397bdb273272c187aa9'}
RESULT_PINS={R17:'3782f580b5723e95d13554007c588e6a919d5337cb23c45c3f37430407465d50',R18:'f4e4275b3a95a16cd86a349bfae6c5794561cdf0d1b670923d1d8c60371b8b02'}
ENV_KEYS={'GLM_PM4','DEBUG_HIP_PM4_REPLAY','AMD_UNQUALIFIED_PM4','AMD_PM4_RETAINED_SPLIT','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','GLM53_PREFILL_GEOMETRY_TRACE','DS41_PM4_CLR','DS41_PM4_ROCR'}
FRAME_BASES={'NSR_SOURCE':P.NSR/'lib/python3.13/site-packages/sglang',
 'TORCH_SOURCE':Path('/nix/store/78y0gd6mgfzi329mpqjm85j6qdawdal7-python3.13-therock-python-wheels-gfx1151-10.0.0/lib/python3.13/site-packages/torch'),
 'CPYTHON_SOURCE':Path('/nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15/lib/python3.13')}
FILE_PINS={}

def stable(a,b):return all(a[k]==b[k] for k in ('pid','birth','boot','ppid'))

def cpu_measurement(row):
    before=row['CPU_ticks_before'];after=row['CPU_ticks_after'];hz=row['CPU_clock_ticks_per_second'];duration=row['CPU_sample_duration_seconds']
    F.need(set(before)==set(after)=={'user','system'} and all(type(v) is int and v>=0 for v in (*before.values(),*after.values())),'Typed process CPU tick endpoints')
    F.need(type(hz) is int and hz>0 and type(duration) in (float,int) and math.isfinite(duration) and duration>0,'Finite monotonic window and positive HZ')
    delta={k:after[k]-before[k] for k in before};F.need(all(v>=0 for v in delta.values()),'Nondecreasing same-process CPU ticks')
    return {'delta_ticks':delta,'HZ':hz,'window_seconds':duration,'average_user_cpu_cores':delta['user']/hz/duration,
            'average_system_cpu_cores':delta['system']/hz/duration,'scope':'Process-wide all-thread utime/stime; child-process CPU and thread attribution excluded'}

def runtime_measurement(row):
    data=row['runtime_metadata'];env=data['selected_environment'];maps=data['mapped_selected_libraries']
    F.need(data['raw_environment_or_maps_persisted'] is False and data['loaded_source_or_complete_runtime_attested'] is False,'Projected runtime metadata limits')
    F.need(set(env)<=ENV_KEYS,'Only source-allowlisted environment names')
    for key,value in env.items():
        F.need(set(value)<={'value_sha256','numeric_devices','empty','artifact_path','enum'} and re.fullmatch('[0-9a-f]{64}',value['value_sha256']),'Environment values projected or hashed only')
        if 'artifact_path' in value:
            F.need(key in ('DS41_PM4_CLR','DS41_PM4_ROCR') and re.fullmatch(r'/nix/store/[a-z0-9]{32}-[A-Za-z0-9+._-]+/lib/lib(?:amdhip64|hsa-runtime64)\.so\.[0-9]+',value['artifact_path']),'Allowlisted artifact path')
            F.need(hashlib.sha256(value['artifact_path'].encode()).hexdigest()==value['value_sha256'],'Environment path/hash consistency')
    for path,value in maps.items():
        F.need(re.fullmatch(r'/nix/store/[a-z0-9]{32}-[A-Za-z0-9+._-]+/[A-Za-z0-9_./-]+',path) and value['role'] in ('HIP_RUNTIME','HSA_RUNTIME','RCCL_LIBRARY','TORCH_HIP_LIBRARY','TORCH_CUDA_LIBRARY','MSAR_LIBRARY'),'Selected mapped-library role/path')
        if path not in FILE_PINS:FILE_PINS[path]=F.sha(Path(path))
        F.need(FILE_PINS[path]==value['node_read_file_sha256'],'Selected map names bind actual local file pins')
    return {'selected_environment':env,'mapped_selected_libraries':maps,'missing_environment_keys_mean_disabled':False,
            'loaded_source_or_complete_runtime_attested':False}

def frame_proof(frame):
    F.need(type(frame['line']) is int and 0<=frame['line']<=10000000 and frame['scope'] in {*FRAME_BASES,'OTHER_HASHED'},'Typed frame projection')
    if frame['scope']!='OTHER_HASHED':
        relative=Path(frame['relative_file']);F.need(not relative.is_absolute() and '..' not in relative.parts and re.fullmatch(r'[A-Za-z0-9_./-]+\.py',str(relative)),'Safe scope-relative source file')
        path=FRAME_BASES[frame['scope']]/relative
        F.need(hashlib.sha256(str(path).encode()).hexdigest()==frame['file_sha256'],'Projected frame filename hash')
        if str(path) not in FILE_PINS:FILE_PINS[str(path)]=F.sha(path)
        F.need(FILE_PINS[str(path)]==frame['node_read_source_sha256'],'Frame node-read source pin matches local file')
    return frame

def stack_snapshot(row,expected):
    F.need(row['target_identity_stable'] is True and stable(row['target_identity'],expected),'Stable sampled target birth/boot/parent')
    F.need(row['clocks_synchronized_attested'] is False,'No cross-host clock synchronization claim')
    F.need(all(type(row[k]) is int and row[k]>0 for k in ('capture_begin_UTC_ns','capture_end_UTC_ns')) and type(row['capture_duration_seconds']) in (float,int)
           and math.isfinite(row['capture_duration_seconds']) and 0<row['capture_duration_seconds']<=10,'Positive wall stamps and bounded monotonic capture duration')
    main=[t for t in row['threads'] if t['main_thread']]
    F.need(len(main)==1 and main[0]['os_thread_id']==expected['pid'],'One projected target main thread')
    for thread in row['threads']:
        F.need(all(type(thread[k]) is bool for k in ('main_thread','active','owns_gil')) and type(thread['frames']) is list and len(thread['frames'])<=256,'Typed bounded projected threads')
        for frame in thread['frames']:frame_proof(frame)
    return {'role':row['role'],'target_identity':row['target_identity'],'main_thread':main[0],
            'capture_begin_UTC_ns':row['capture_begin_UTC_ns'],'capture_end_UTC_ns':row['capture_end_UTC_ns'],
            'capture_duration_seconds':row['capture_duration_seconds'],'cross_host_clock_alignment':False,'nonblocking_snapshot_consistency_guaranteed':False}

def audit(session17,session18):
    F.need(type(session17) is int and session17==85126 and type(session18) is int and session18==57703,'Explicit completed parent sessions required')
    F.source_review()
    for path,pin in SOURCE_PINS.items():F.need(F.sha(path)==pin,'Pinned observer source')
    for path,pin in RESULT_PINS.items():F.need(F.sha(path/'result.json')==pin,'Pinned completed observer result')
    for source in SOURCE_PINS:
        node,_=F.definition(source,'query')
        F.need(not any(isinstance(n,ast.Attribute) and n.attr in ('diagnostic_known','cleanup','scan','kill','killpg','signal_exact') for n in ast.walk(node)),'Service targets remain outside cleanup known')
    inventories={str(r):F.inventory(r) for r in RESULT_PINS};data17=F.read(R17/'result.json');data18=F.read(R18/'result.json')
    F.need(data17['status']=='PASS_READONLY_STARTUP_OBSERVATION' and data18['status']=='PASS_NONBLOCKING_PYTHON_STACK_COLLECTION','Completed metadata collection statuses')
    for data in (data17,data18):
        F.need(data['failures']==[] and set(data['nodes'])==F.HOSTS and data['production_health_qualified'] is False and data['causal_assignment'] is None and data['GPU_calls'] is False,'Metadata-only four-node collection')
        F.aggregate(data['local_cleanup'])
    prior13=F.read(P.R/'result.json');prior14=F.read(G/'runs/codex-serial-prefix-control-v3-diagnostic-v14/result.json')
    F.need(F.sha(P.R/'result.json')==P.RESULT_SHA and F.sha(G/'runs/codex-serial-prefix-control-v3-diagnostic-v14/result.json')=='e13c0998344fad2bb882551f9ef8f07c4d1f33df35adba01458cb05476dfe75e','Pinned prior process/journal identities')
    F.need(data18['prior_process_sha256']==P.RESULT_SHA and data18['prior_journal_sha256']=='e13c0998344fad2bb882551f9ef8f07c4d1f33df35adba01458cb05476dfe75e','Stack capture exact prior bindings')
    observations={};scheduler_maps=[]
    for host in F.HOSTS:
        old=prior13['nodes'][host][0]['process_observation'];before={r['identity']['pid']:r for r in old['processes']}
        rows17=data17['nodes'][host];P.node_observation(host,rows17,old['unit_main'])
        F.need(set(rows17[0]['process_observation']['unit_main'])==set(old['unit_main']),'Saved unit identity schema')
        processes=rows17[0]['process_observation']['processes'];now={r['identity']['pid']:r for r in processes}
        F.need(set(now)==set(before) and all(stable(r['identity'],before[pid]['identity']) for pid,r in now.items()),'All service row identities match prior snapshot')
        scheduler=[e['pid'] for e in prior14['nodes'][host][0]['node_diagnostic']['journal']['selected_events'] if e['tags']==['distributed_begin']]
        F.need(len(scheduler)==1 and scheduler[0] in now,'Current distributed-begin target identity')
        launcher=[r['identity']['pid'] for r in processes if r['runtime_paths']];F.need(len(launcher)==1,'One NSR argv launcher')
        cpu={str(pid):cpu_measurement(r) for pid,r in now.items()};runtime={str(pid):runtime_measurement(r) for pid,r in now.items()}
        scheduler_maps.append(runtime[str(scheduler[0])]['mapped_selected_libraries'])
        rows18=data18['nodes'][host];F.need(len(rows18)==2 and set(rows18[0])=={'stack_observation'} and set(rows18[1])=={'remote_cleanup'},'Stack observation and remote aggregate certificate')
        F.aggregate(rows18[1]['remote_cleanup']);stack=rows18[0]['stack_observation']
        F.need(stack['host']==host and stable(stack['unit_main'],old['unit_main']) and all(stack[k] is False for k in ('target_pause_requested','locals_requested','subprocesses_or_native_requested','raw_frame_output_persisted','model_signals','GPU_calls')) and stack['causal_assignment'] is None,'Nonblocking projected stack request/scope')
        F.need(stack['tool_sha256']=='e05de14af56b6675ef2f13670003b03c1fc51b740002c1a32bc6457caf6e70fb','Pinned py-spy observer tool')
        snapshots={r['role']:r for r in stack['snapshots']};F.need(len(snapshots)==len(stack['snapshots'])==2 and set(snapshots)=={'PYTHON_LAUNCHER','DISTRIBUTED_BEGIN_CHILD'},'Two distinct sampled targets')
        snapshots={role:stack_snapshot(r,now[(launcher[0] if role=='PYTHON_LAUNCHER' else scheduler[0])]['identity']) for role,r in snapshots.items()}
        observations[host]={'unit_main':old['unit_main'],'scheduler_PID':scheduler[0],'launcher_PID':launcher[0],'CPU':cpu,'runtime_metadata':runtime,'stack_snapshots':snapshots}
    F.need(all(m==scheduler_maps[0] for m in scheduler_maps),'Four schedulers map identical selected libraries/file pins')
    F.need({v['role'] for v in scheduler_maps[0].values()}=={'HIP_RUNTIME','HSA_RUNTIME','TORCH_HIP_LIBRARY','RCCL_LIBRARY'},'Four selected mapped library roles')
    for root,source,data in [(R17,S17,data17),(R18,S18,data18)]:
        F.need(data['source_sha256']==SOURCE_PINS[source] and F.read(root/'controller-owner.json')['source_sha256']==SOURCE_PINS[source],'Result/controller source pin')
        for host,records in data['nodes'].items():F.need([json.loads(l) for l in (root/'owned'/(host+'-output.jsonl')).read_bytes().splitlines()]==records,'Accepted saved output equals final record')
    owned={str(r):F.local_owned(r) for r in RESULT_PINS}
    F.need(all(F.inventory(Path(r))==files for r,files in inventories.items()),'Saved inventories unchanged through read-only audit')
    return {'schema':'GLM53_STARTUP_V17_V18_PREFILL_REVIEW_V1','status':'AUDITED_CPU_MAPS_AND_SAMPLED_WORLD_GROUP_ASYMMETRY_CAUSE_UNASSIGNED',
            'root_completed_sessions':{'v17':{'session':session17,'exit':0},'v18':{'session':session18,'exit':0}},'source_pins':{str(p):h for p,h in SOURCE_PINS.items()},
            'source_citations':{str(p)+':'+n:F.citation(p,n) for p,names in [(S17,('runtime_metadata','query')),(S18,('frame','capture','query'))] for n in names},
            'result_pins':{str(r/'result.json'):h for r,h in RESULT_PINS.items()},'inventories':inventories,'inventory_counts':{r:len(v) for r,v in inventories.items()},
            'local_owner_cleanup_pairs':owned,'remote_aggregate_zero_exports':{'v17':4,'v18':4},'observations':observations,'verified_local_source_and_library_files':FILE_PINS,
            'process_cpu_ticks_are_main_thread_attribution':False,'empty_environment_proves_disabled_flags':False,'production_runtime_complete_attested':False,'production_health_PASS':False,
            'cause_assigned':None,'source_script_sha256':F.sha(__file__),'this_audit':{'live_calls':False,'GPU_initialized':False,'signals_or_service_actions':False},
            'limits':['CPU windows are per-process, sequential and node-local; no overlap sum or synchronized cross-host rate claim',
                      'Empty selected environment dictionaries do not establish disabled flags; process-title changes can alter the proc environment region',
                      'Mapped filenames/file hashes bind selected library files, not mapped-page integrity or complete runtime/source equivalence',
                      'Nonblocking Python snapshots can be inconsistent and do not provide native stacks, GPU completion or root-cause attribution',
                      'Target pause/locals/native/subprocess requests are absent from the pinned CLI; this audit does not independently observe every observer-internal syscall']}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--completed-v17-session',type=int);p.add_argument('--completed-v18-session',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out
    F.need(out.is_absolute() and '..' not in out.parts and not any(x.is_symlink() for x in (out,*out.parents)),'Fresh nonsymlink output')
    F.need(not out.is_relative_to(G/'runs') and not any((x/'manifest.json').exists() for x in out.parents),'No saved/frozen output mutation')
    result=audit(a.completed_v17_session,a.completed_v18_session)
    fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:json.dump(result,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    print(json.dumps({'status':result['status'],'sha256':F.sha(out)},sort_keys=True))

if __name__=='__main__':main()
