#!/usr/bin/env python3
"""Audit a root-confirmed completed graph run using local saved bytes only."""
import argparse,collections,hashlib,json,math,pathlib,re,statistics

G=pathlib.Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F=G/'prefill/codex/fp8-scale-graph-fixture-v1'
MANIFEST_SHA='f591d8e106b7140fd80303577a67ed4f157b56500d267412e98d4c0902c4f628'
KEYS=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens','num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
PATH_SHA='004b712a80eaee4b45ea92e07ad6a7e441444599faaf87c11ffd02db99ae009a'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
def need(condition,message):
    if not condition:raise ValueError(message)
def finite(value,positive=False):return type(value) in (int,float) and math.isfinite(value) and (value>0 if positive else value>=0)
def files(root):
    result={}
    for path in sorted(root.rglob('*')):
        need(not path.is_symlink(),'Symlink in saved evidence namespace')
        if path.is_file():result[str(path.relative_to(root))]=sha(path)
    return result
def numerical(gpu):
    cases=gpu['correctness'];need(len(cases)==47,'Incomplete numerical coverage')
    need(collections.Counter(r['kind'] for r in cases)==dict(scale_edges=37,projection=8,graph_replay=2),'Wrong numerical case kinds')
    need(collections.Counter(r['kg'] for r in cases if r['kind']=='scale_edges')=={1:18,2:9,4:5,8:3,16:2},'Wrong scale-edge coverage')
    expected=G/'runs/codex-fp8-scale-native-v5/gpu.json'
    need(sha(expected)=='63bbfc51c027df0f590e23e62ad4f6f07205016a26deab0f7df3cd0a7a3efe3d','Prior numerical case inventory changed')
    def identity(row):
        return (row['kind'],row['kg'],tuple(row['input_bits'])) if row['kind']=='scale_edges' else (row['kind'],row['name'] if row['kind']=='projection' else row['turn'])
    need(collections.Counter(map(identity,cases))==collections.Counter(map(identity,read(expected)['correctness'])),'Repeated/missing declared numerical case')
    for row in cases:
        need(row['accepted'] is True and row['non_nan_bits_exact'] is True and row['non_nan_differing_elements']==0 and row['nan_positions_exact'] is True,'Numerical identity failed')
        need(type(row['nan_payload_differing_elements']) is int and row['nan_payload_differing_elements']>=0,'Invalid NaN policy data')
        if row['kind']=='projection':need(row['canaries_exact'] is True and row['invalid_rows_zero'] is True,'Projection canary/invalid row failed')
        if row['kind']=='graph_replay':need(row['changed_inputs'] is True and row['changed_scales'] is True,'Changed graph inputs/scales absent')
        if 'fp64_reference' in row:
            ref=row['fp64_reference'];need(ref['finite'] is True and finite(ref['max_absolute_error']),'Nonfinite independent reference error')
            need(ref['relative_l2_error'] is None or finite(ref['relative_l2_error']),'Invalid reference norm/error')
    need(gpu['wrong_index_rejected'] is True and gpu['native_exactness_status']=='PASS','Wrong-index/native gate failed')
    return dict(status='PASS',cases=47,scale_edges=37,projections=8,changed_input_scale_graph_replays=2,non_nan_bit_differences=0,
                NaN_payload_differences=sum(r['nan_payload_differing_elements'] for r in cases),NaN_output_count=sum(r['nan_count'] for r in cases),NaN_positions_exact=True,wrong_index_rejected=True,
                policy='Exact non-NaN bits and identical NaN positions; payload differences reported',
                FP64_reference_errors=[dict(name=r['name'],**r['fp64_reference']) for r in cases if 'fp64_reference' in r],FP64_equivalence='NOT_CLAIMED')

def graphs(gpu):
    groups=gpu['graph_controls'];expected={(m,p) for m in (1,2,4,8) for p in ('uniform64','shared8')}
    need(len(groups)==8 and {(r['rows'],r['routing']) for r in groups}==expected,'Incomplete graph controls')
    for row in groups:
        nodes=row['node_receipts'];need(len(nodes)==4,'Missing graph node receipts')
        for node,kernels in zip(nodes,(1,1,0,4)):
            need(node==dict(node_count=kernels+2,event_record_nodes=2,kernel_nodes=kernels,edges=kernels+1,retained_event_handles_match=True,linear_event_kernel_event_chain=True),'Wrong recorded HIP graph topology/identity')
        prior=row['pre_capture_us'];first=row['first_replay_us'];need(len(prior)==len(first)==4,'Missing prior/replay intervals')
        need(all(finite(v,True) for v in prior) and all(finite(v,i!=2) for i,v in enumerate(first)) and all(a!=b for a,b in zip(prior,first)),'Stale/invalid first replay interval')
        control=row['zero_one_four_control_us'];need(set(control)=={'single','empty','four'},'Wrong workload controls')
        for name,values in control.items():need(len(values)==3 and all(finite(v,name!='empty') for v in values),'Invalid workload control intervals')
        need(statistics.median(control['four'])>statistics.median(control['single'])>statistics.median(control['empty']),'Workload response absent')
        need(len(row['output_freshness'])==3 and row['output_bits_exact'] is True,'Missing output freshness proof')
        for check in row['output_freshness']:need(check['output_sentinel_overwritten'] is True and check['output_bits_exact'] is True and finite(check['elapsed_us'],True),'Captured output stale or wrong')
    return dict(status='RECORDED_HIP_TOPOLOGY_AND_CONTROLS_PASS',groups=8,graphs=32,event_record_nodes=64,kernel_nodes=48,
                node_topology_requeried=False,scope='Saved receipts of actual HIP C-API checks; independent GPU graph requery is not performed',raw_groups=groups)

def timings(gpu,scope):
    groups=gpu['timings'];expected={(m,p,c) for m in (1,2,4,8) for p in ('uniform64','shared8') for c in ('warm','flushed256MiB')}
    need(len(groups)==16 and {(r['rows'],r['routing'],r['cache_mode']) for r in groups}==expected,'Incomplete timing geometry')
    rows=[]
    for row in groups:
        pairs=row['baseline_candidate_pairs_us'];aa=row['baseline_duplicate_pairs_us'];empty=row['empty_event_control_us']
        need(len(pairs)==16 and len(aa)==4 and all(len(p)==2 and all(finite(v,True) for v in p) for p in pairs+aa),'Invalid timing pairs')
        need(len(empty)==4 and all(finite(v) for v in empty),'Invalid raw empty intervals')
        need(row['unique_experts']==(row['rows']*8 if row['routing']=='uniform64' else 8),'Wrong synthetic expert count')
        need(row['scope']==scope and row['empty_control_subtracted'] is False and row['per_replay_read_before_reuse'] is True,'Timing scope/reuse/subtraction changed')
        deltas=[b-a for a,b in pairs];noise=[b-a for a,b in aa]
        need(row['median_paired_delta_us']==statistics.median(deltas),'Stored paired median does not match raw data')
        rows.append(dict(rows=row['rows'],routing=row['routing'],cache_mode=row['cache_mode'],unique_experts=row['unique_experts'],
            baseline_median_us=statistics.median(a for a,b in pairs),candidate_median_us=statistics.median(b for a,b in pairs),
            median_paired_candidate_minus_baseline_us=statistics.median(deltas),median_paired_percent=statistics.median(100*(b-a)/a for a,b in pairs),
            candidate_slower_pairs=sum(d>0 for d in deltas),candidate_faster_pairs=sum(d<0 for d in deltas),
            raw_AB_BA_pairs_us=pairs,raw_AA_pairs_us=aa,raw_empty_event_control_us=empty,paired_deltas_us=deltas,
            AA_second_minus_first_us=noise,AA_median_delta_us=statistics.median(noise),AA_delta_range_us=[min(noise),max(noise)],
            empty_median_us=statistics.median(empty),empty_control_subtracted=False,
            noise_scope='Four sequential AA controls after AB/BA pairs; not an interleaved correction or fleet isolation guarantee'))
    return rows

def strict_idle(rows):need(isinstance(rows,list) and bool(rows) and all(isinstance(r,dict) and all(type(r.get(k)) is int and r[k]==0 for k in KEYS) for r in rows),'Strict seven-key idle failed')

def source_copy(prefix,manifest):
    need(sha(prefix/'manifest.json')==MANIFEST_SHA and set(files(prefix))==set(manifest['files'])|{'manifest.json'},'Copied source namespace/pins changed')
    for name,pin in manifest['files'].items():need(sha(prefix/name)==pin,'Frozen/copied source bytes changed')

def health_and_ownership(run,parent,remote):
    need(parent['exit']==0 and parent['failures']==[] and parent['checks']==dict(unchanged_four_pid_birth_boots=True,exact_chat42=True,owned_cleanup_zero=True),'Parent completion/health failed')
    need(parent['service_changed'] is False and parent['caller_lock_required_until_return'] is True,'Parent scope changed')
    need(remote['fixture_exit']==0 and remote['execution_status']=='COMPLETED' and remote['subreaper'] is True,'Remote completion failed')
    need(remote['cleanup']==dict(status='PASS',remaining_owned_descendants=[],leader_reserved_until_cleanup=True) and finite(remote['wall_seconds'],True) and remote['wall_seconds']<630,'Remote bounded cleanup failed')
    owners=sorted(run.glob('*.owner.json'));cleanups=sorted(run.glob('*.cleanup.json'))
    need(len(owners)==len(cleanups)==19 and {p.name.replace('.owner.json','.cleanup.json') for p in owners}=={p.name for p in cleanups},'Owned receipt bijection failed')
    for path in owners:
        owner=read(path);cleanup=read(path.with_name(path.name.replace('.owner.json','.cleanup.json')))
        need(owner['pid']==owner['pgid']==owner['session'] and type(owner['birth']) is int and owner['birth']>0 and 'fsynced' in owner['exec_gate'],'Preexec ownership failed')
        need(re.fullmatch('[0-9a-f]{64}',owner['argv_sha256']) is not None,'Owner argv hash missing')
        need(cleanup==dict(status='PASS',remaining_owned_descendants=[],leader_reserved_until_cleanup=True),'Local owned cleanup failed')
    owner=read(run/'fixture-owner.json');guard=read(run/'guardian-owner.json');sub=read(run/'subreaper.json')
    need(owner['pid']==owner['pgid']==owner['session'] and owner['birth']>0 and owner['ppid']==guard['pid'] and owner['guardian']==guard,'Remote fixture owner failed')
    need(guard['pid']==guard['pgid']==guard['session'] and guard['birth']>0 and sub['subreaper'] is True and (sub['pid'],sub['birth'])==(guard['pid'],guard['birth']),'Guardian/subreaper identity failed')
    need(owner['deadline_seconds']==600 and owner['guardian_total_bound_seconds']==630 and 'fsynced' in owner['gate'] and owner['remote_bytecode_suppression']=='PYTHONDONTWRITEBYTECODE=1','Remote preexec bounds/env gate failed')
    before=read(run/'before.json');need(set(before)=={'strix-1','strix-2','strix-3','strix-4'} and before==read(run/'after.json')==read(run/'after-chat.json'),'Four service identities changed')
    for node in before.values():
        need(type(node['pid']) is int and node['pid']>0 and type(node['birth']) is int and node['birth']>0 and re.fullmatch('[0-9a-f-]{36}',node['boot']),'Invalid positive service identity')
        need(node['dropins']==[dict(path='/run/systemd/system/glm53-serve.service.d/50-path.conf',sha256=PATH_SHA)],'PATH drop-in changed or experimental override present')
    for name in ('idle-before.json','idle-immediately-before.json','idle-after.json','idle-after-chat.json'):strict_idle(read(run/name)['loads'])
    strict_idle(read(run/'remote-evidence/remote-idle-before.json'))
    chat=read(run/'production-chat.json');need(chat['choices'][0]['message']['content']=='42' and chat['choices'][0]['finish_reason']=='stop','Exact production response failed')
    samples=[json.loads(line) for line in (run/'idle-after-chat.samples.jsonl').read_text().splitlines()]
    need(bool(samples) and samples[-1]['passed'] is True,'Final bounded idle sample did not pass')
    for i,row in enumerate(samples):
        need(row['attempt']==i+1 and type(row['passed']) is bool,'Invalid bounded idle chronology')
        if row['raw_file'] is not None:
            name=row['raw_file'];need(pathlib.Path(name).name==name,'Idle sample namespace escaped')
            saved=read(run/name)['loads']
            if row['passed']:strict_idle(saved)
    lock=read(run/'lock-attestation.json');need(all(lock[k] is True for k in ('separate_shared_open_blocked','separate_open_blocked','same_open_description_exclusive')),'Preexisting EX lease proof failed')
    return dict(local_owner_cleanup_pairs=19,remote_cleanup='PASS',zero_owned_descendants_at_recorded_completion=True,caller_EX_attestation=lock,remote_fixture_identity={k:owner[k] for k in ('pid','birth','pgid','session')},guardian_identity={k:guard[k] for k in ('pid','birth','pgid','session')},remote_wall_seconds=remote['wall_seconds']),dict(stable_four_PID_birth_boot_dropins=before,strict_seven_key_idle=True,exact_untrimmed_chat='42',finish_reason='stop',post_chat_samples_passed=[r['passed'] for r in samples],service_changed=False,no_busy_sample_cause_assigned=True)

def audit(run):
    need(run.parent.resolve()==(G/'runs').resolve() and re.fullmatch('codex-fp8-scale-graph-[a-z0-9_-]+',run.name),'Wrong saved-run namespace')
    need((run/'exit-status.txt').read_text().strip()=='0','Saved run has not completed successfully')
    root_receipt=G/'codex/fp8-scale-graph-root-final-v1.json'
    need(sha(root_receipt)=='834485ef5d71f90b805ea813cb2b06ba2cbe12b977c7e393e4c7d3db045e2a07','Root final verification receipt changed')
    need(read(root_receipt)['status']=='PASS_COMPONENT_EXACTNESS_CAPTURE_SUPPORT_AND_HEALTH','Root final verification did not pass')
    need(sha(run/'gpu.json')=='5318bdbed26ff12f7ad80ef4e48a0dbdabeb14779a74d8960b81a87581d80f41' and sha(run/'parent-result.json')=='d5d1b95c73e6b1b9bafc5871a76f24cefa1862d33b163b96de51063935d22678','Completed run pin changed')
    inventory=files(run);need(sha(F/'manifest.json')==MANIFEST_SHA,'Frozen manifest changed');manifest=read(F/'manifest.json')
    for prefix in (F,run/'fixture',run/'remote-evidence/fixture'):source_copy(prefix,manifest)
    need(len(manifest['files'])==17,'Wrong frozen source count')
    for name in ('parent-arm.py','remote-guardian.py'):need(sha(run/name)==manifest['files'][name],'Parent/guardian source changed')
    need(sha(run/'remote-evidence/remote-guardian.py')==manifest['files']['remote-guardian.py'],'Remote guardian changed')
    frozen=read(run/'frozen-sha256.json');need(len(frozen)==21,'Wrong launch source inventory count')
    for name,pin in frozen.items():
        need(not pathlib.Path(name).is_absolute() and '..' not in pathlib.Path(name).parts and sha(run/name)==pin,'Launch inventory changed')
    for name in ('gpu.json','progress.json','progress.jsonl','remote-result.json','fixture-owner.json','guardian-owner.json','subreaper.json','fixture.log'):need(sha(run/name)==sha(run/'remote-evidence'/name),'Copied result/evidence bytes differ')
    plan=read(F/'plan.json');native=read(F/'native-v5-plan.json')
    for row in plan['API_sources']+native['source_inventory']:need(sha(pathlib.Path(row['path']))==row['sha256'],'Installed API/runtime source pin changed')
    gpu=read(run/'gpu.json');parent=read(run/'parent-result.json');remote=read(run/'remote-result.json')
    need(gpu['status']=='CAPTURED_EVENT_COMPONENT_COMPLETE' and gpu['timing_status']=='CAPTURED_EXTERNAL_EVENTS_SUPPORTED' and gpu['gpu_arch']=='gfx1151','GPU capture support incomplete')
    need(gpu['scope']==plan['scope'] and gpu['model_requests'] is False and gpu['hardware_counters'] is False and gpu['model_numerical_quality']=='UNASSESSED','GPU measurement scope changed')
    need(gpu['HIP_runtime_library_sha256']==next(r['sha256'] for r in plan['API_sources'] if r['path'].endswith('/lib/libamdhip64.so.7')),'Loaded HIP library byte pin changed')
    nums=numerical(gpu);graph=graphs(gpu);timing=timings(gpu,plan['scope']);ownership,production=health_and_ownership(run,parent,remote)
    mem=gpu['memory']['final'];need(0<mem['max_allocated_bytes']<1<<30 and 0<mem['max_reserved_bytes']<1<<30,'Measured memory bound failed')
    progress=[json.loads(line) for line in (run/'progress.jsonl').read_text().splitlines()]
    need([r['sequence'] for r in progress]==list(range(1,len(progress)+1)) and all(r['schema']=='GLM53_FP8_SCALE_PROGRESS_V1' for r in progress),'Progress chronology/schema failed')
    need(all(finite(r['host_elapsed_seconds']) for r in progress) and all(b['host_elapsed_seconds']>=a['host_elapsed_seconds'] for a,b in zip(progress,progress[1:])),'Progress time invalid')
    need(progress[-1]['event']=='COMPLETE' and progress[-1]['stage']=='captured-runner' and progress[-1]==parent['last_progress']==read(run/'progress.json'),'Final progress mismatch')
    need(files(run)==inventory,'Saved evidence changed during audit')
    return dict(schema='GLM53_FP8_CAPTURED_EVENT_ACTUAL_GPU_ARCHIVE_V1',status='INDEPENDENT_COMPLETED_SAVED_RUN_AUDIT_PASS',data_source=str(run),analysis_operations='Local saved-source/data reads only; no API/SSH/GPU/process scans',
        source_manifest_sha256=MANIFEST_SHA,source_files=17,launch_inventory_files=21,completed_run_inventory_files=len(inventory),run_inventory=inventory,GPU_json_sha256=sha(run/'gpu.json'),
        root_independent_verification=dict(path=str(root_receipt),sha256=sha(root_receipt)),
        frozen_sources=manifest['files'],API_source_pins=plan['API_sources'],runtime_source_pins=native['source_inventory'],
        numerical=nums,graph=graph,timings=timing,ownership=ownership,production=production,
        progress=dict(events=len(progress),final=progress[-1]),memory=dict(max_allocated_bytes=mem['max_allocated_bytes'],max_reserved_bytes=mem['max_reserved_bytes'],cap_exclusive_bytes=1<<30,scope='Torch fixture accounting; excludes driver/production residency'),
        geometry=plan['timing'],scope=plan['scope'],full_model_quality='UNASSESSED',physical_roofline='UNASSESSED',fleet_hardware_exclusive=False,
        limits=['Recorded actual HIP topology was source-verified; no independent live graph requery','Graph/event/device scheduling remains included; no pure kernel busy-time assertion','Empty/four controls are raw and never automatically subtracted','256MiB pressure does not prove DRAM-cold','Synthetic64-expert patterns are not captured official288-expert route frequencies','Other CLI/hardware/reboot activity remains permitted; observed pair/control noise must accompany comparisons'])

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--parent-completion-confirmed',action='store_true',required=True);parser.add_argument('--run',type=pathlib.Path,required=True);parser.add_argument('--out',type=pathlib.Path,required=True);args=parser.parse_args()
    need(not args.out.exists() and not args.out.resolve().is_relative_to(args.run.resolve()),'Use a new archive output outside completed run')
    report=audit(args.run)
    with args.out.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':report['status'],'sha256':sha(args.out),'numeric_cases':47,'timing_groups':16,'graph_controls':8,'local_owner_cleanup_pairs':19}))
if __name__=='__main__':main()
