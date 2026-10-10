#!/usr/bin/env python3
"""Audit a root-confirmed completed BLOCK_N v1 run from local saved bytes only."""
import argparse,collections,hashlib,importlib.util,json,pathlib,re,sys

sys.dont_write_bytecode=True
G=pathlib.Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F=G/'prefill/codex/fp8-blockn-graph-fixture-v1'
MANIFEST_SHA='e5847d6f71d858747a361aef90d31d93ff3c6e2f5b657d9787b2a4d3b35345a4'
HELPER_SHA='4e9240710415d61ed95031fea0ebad6bc8e2cd1111cc42b3e91bf2991a0ca4df'
PRIOR=pathlib.Path(__file__).parent.parent/'fp8-graph-wrapper/archive-saved-run.py'
PRIOR_SHA='a008e6ef72cba56b53ff2dc84636b27deafaf2231761ed9f2ec688d03cf4525d'
ROOT_REVIEW=G/'codex/fp8-blockn-root-frozen-cpu-v1.json'
ROOT_REVIEW_SHA='b75a71867c2f85392211ddf85bc59163520a6dc6f5e8a59bd1ea9e1c98ade4eb'
VK_FINAL=G/'codex/fp8-blockn-vk-independent-final-v1.json'
VK_FINAL_SHA='a87ec678478231e949ed87f8e06e1b97851af122569604857511b6106ee85c2c'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
if sha(PRIOR)!=PRIOR_SHA:raise RuntimeError('Reviewed saved graph auditor changed')
spec=importlib.util.spec_from_file_location('blockn_prior_saved_archive',PRIOR)
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
need=legacy.need

def load_helper():
    need(sha(F/'remote-helper.py')==HELPER_SHA,'Reviewed BLOCK_N output/gate source changed')
    spec=importlib.util.spec_from_file_location('blockn_saved_source_helper',F/'remote-helper.py')
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def numerical_rows(cases,wrong_index,native_gate):
    """Check field/coverage contracts only; this function cannot attest origin."""
    report=dict(correctness=cases,wrong_index_rejected=wrong_index)
    try:load_helper().require_exactness(report)
    except (KeyError,TypeError,RuntimeError) as error:raise ValueError('Native numerical contract rejected') from error
    expected=dict(scale_edges=37,projection=8,graph_replay=2,direct_full32_scale_edges=32,direct_k4096_projection=12,full_gate_up_geometry=4)
    need(collections.Counter(r['kind'] for r in cases)==expected,'Wrong95 case kinds')
    old=dict(correctness=[r for r in cases if r['kind'] in ('scale_edges','projection','graph_replay')],wrong_index_rejected=wrong_index,native_exactness_status='PASS')
    old_report=legacy.numerical(old)
    edge=[0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,0x3f800000,0xbf800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc00000,0xffc00000,0x7f800001,0xff800001]
    scales=[r for r in cases if r['kind']=='direct_full32_scale_edges']
    need(collections.Counter((r['shift'],tuple(r['input_bits'])) for r in scales)==collections.Counter((shift,tuple(edge[(i+shift)%len(edge)] for i in range(32))) for shift in range(32)),'Wrong32-group scale inputs')
    refs=[]
    for row in cases:
        for key in ('non_nan_differing_elements','nan_payload_differing_elements'):
            need(type(row[key]) is int and row[key]==0,'Nonzero/untyped native bit difference')
        need(type(row['nan_count']) is int and row['nan_count']>=0,'Untyped NaN count')
        if row['kind']=='scale_edges':need(type(row['kg']) is int and all(type(v) is int for v in row['input_bits']),'Untyped scale inputs')
        if row['kind']=='direct_full32_scale_edges':need(type(row['shift']) is int and all(type(v) is int for v in row['input_bits']),'Untyped full32 inputs')
        if row['kind'] in ('projection','direct_k4096_projection','full_gate_up_geometry'):
            need(type(row['n']) is int and type(row['k']) is int,'Untyped projection dimensions')
        if row['kind']=='graph_replay':need(type(row['turn']) is int,'Untyped replay identity')
        if row['kind']=='direct_k4096_projection':
            need(type(row['mul_route']) is bool and type(row['skip_zero']) is bool,'Untyped route controls')
            if row['name']=='cancel_group_order':need(row['negative_group_order_rejected'] is True,'Missing cancellation control')
            else:need('negative_group_order_rejected' not in row,'Wrong cancellation attribution')
            if row['name']=='fn_nan_codes':need(row['nan_count']>0 and 'fp64_reference' not in row,'NaN diagnostic lost coverage or claimed finite reference')
            else:need('fp64_reference' in row,'Missing independent direct reference')
        if row['kind']=='full_gate_up_geometry':
            need(type(row['rows']) is int and type(row['topk']) is int and type(row['repeated_scalar_wrong_index_rejected']) is int,'Untyped fullN controls')
            need(row['nan_count']==0,'Known finite fullN control produced NaNs')
            need(row['negative_inputs']=='Roll128-row weight scales and swap K groups1/2; separate deliberate input perturbations, not positive lanes','Changed negative-control meaning')
        if 'fp64_reference' in row:
            ref=row['fp64_reference'];need(ref['finite'] is True and legacy.finite(ref['max_absolute_error']) and (ref['relative_l2_error'] is None or legacy.finite(ref['relative_l2_error'])),'Nonfinite independent reference/error')
            refs.append(dict(name=row['name'],**({key:row[key] for key in ('mul_route','skip_zero') if key in row}),**ref))
    need(native_gate=='PASS_ALL95_DIRECT_COMPARISONS','Missing95 pre-timing gate')
    return dict(status='ROW_CONTRACTS_PASS_ORIGIN_NOT_ATTESTED',cases=95,case_kinds=expected,original47=old_report,
                full32_scale_edges=32,direct_k4096_projections=12,full_gate_up_geometry_cases=4,
                NaN_output_count=sum(r['nan_count'] for r in cases),NaN_positions_sign_payload_exact=True,
                non_nan_bit_differences=0,NaN_payload_differences=0,wrong_index_rejected=True,
                cancellation_order_rejections=7,weight_scale_row_index_rejections=4,repeated_scalar_wrong_index_rejections=24,
                FP64_reference_errors=refs,FP64_equivalence='NOT_CLAIMED',
                policy='Exact bits in both original-source lanes; gather OFF, KG16; origin is attested only by completed-run/source/owner pins in audit')


def numerical(gpu):
    need(gpu['status']=='BLOCK_N_CAPTURED_EVENT_COMPONENT_COMPLETE' and gpu['gpu_arch']=='gfx1151','Not a completed native BLOCK_N report')
    need(not any(key in gpu for key in ('GPU_run','GPU_initialized','FAKE','CPU_FAKE_ONLY','numerical_evidence')),'CPU/fake artifact cannot become native evidence')
    return numerical_rows(gpu['correctness'],gpu['wrong_index_rejected'],gpu['native_exactness_status'])


def dispatches(gpu):
    rows=gpu['actual_dispatches'];need(isinstance(rows,list) and len(rows)==2,'Missing two native lane submission receipts')
    expected_keys={
        (128,128,4,(1,1),2,False,False),
        (128,512,4,(4,1),2,False,False),(128,512,4,(4,1),2,False,True),
        (128,4096,4,(32,1),2,False,False),
        (128,4096,4,(64,2),1,True,False),(128,4096,4,(64,2),2,False,False),(128,4096,4,(64,2),2,False,True),
        (256,512,4,(8,2),1,True,False),(256,4096,4,(64,2),2,False,False),
    }|{(1024,4096,routes,(32,1),8,False,False) for routes in (8,16,32,64)}|{(1024,4096,routes,(64,2),8,False,True) for routes in (32,64)}
    all_keys=[]
    for bn,lane in zip((2,4),rows):
        need(isinstance(lane,list) and bool(lane),'Empty native lane submission receipt')
        keys=[]
        for row in lane:
            expected={'n','k','routes','activation_scale_strides','topk','mul_route','skip_zero','BLOCK_N','KG','caller_grid','dispatched_grid','calls','num_warps','num_stages','compiled_shared_bytes','count_scope'}
            need(set(row)==expected,'Changed dispatch receipt schema')
            for key in ('n','k','routes','topk','BLOCK_N','KG','calls','num_warps','num_stages'):
                need(type(row[key]) is int and row[key]>0,'Untyped/nonpositive dispatch metadata')
            need(type(row['compiled_shared_bytes']) is int and row['compiled_shared_bytes']>=0,'Untyped/negative compiled shared metadata')
            need(type(row['mul_route']) is bool and type(row['skip_zero']) is bool,'Untyped dispatch route flags')
            for key in ('activation_scale_strides','caller_grid','dispatched_grid'):
                need(isinstance(row[key],list) and len(row[key])==2 and all(type(v) is int and v>0 for v in row[key]),'Untyped dispatch dimensions/strides')
            need(row['n'] in (128,256,1024) and row['k'] in (128,512,4096) and row['BLOCK_N']==bn and row['KG']==min(16,row['k']//128),'Changed source/tile geometry')
            need(row['num_warps']==4 and row['num_stages']==1 and row['caller_grid']==[row['n']//2,row['routes']] and row['dispatched_grid']==[row['n']//bn,row['routes']],'Candidate was not actually retiled')
            need(row['count_scope']=='Host JIT submissions/capture-time calls; not per-replay GPU execution counts','Host counts promoted to GPU replays')
            if row['n']==1024 and row['k']==4096:need(row['compiled_shared_bytes']=={2:128,4:256}[bn],'Wrong fullN compiled shared memory')
            keys.append(tuple(row[k] if not isinstance(row[k],list) else tuple(row[k]) for k in ('n','k','routes','activation_scale_strides','topk','mul_route','skip_zero')))
        need(len(keys)==len(set(keys)) and set(keys)==expected_keys,'Repeated, changed or missing native dispatch shape')
        full=[r for r in lane if r['n']==1024 and r['k']==4096]
        need({r['routes'] for r in full if r['topk']==8 and r['skip_zero'] is False}=={8,16,32,64},'Missing captured M1/2/4/8 submissions')
        need({r['routes'] for r in full if r['topk']==8 and r['skip_zero'] is True}=={32,64},'Missing pre-timing M4/M8 fullN submissions')
        all_keys.append(set(keys))
    need(all_keys[0]==all_keys[1],'Native lane submission geometries differ')
    return dict(status='HOST_SUBMISSION_AND_COMPILED_METADATA_CONTRACTS_PASS',BLOCK_N=[2,4],KG=[16,16],fullN_compiled_shared_bytes=[128,256],raw_lanes=rows,
                scope='Host eager/capture-time submissions; not per-replay GPU executions. Pinned helper checks fullN metadata/geometry before timing; saved final counters also include subsequent submissions.')


def typed_capture(gpu):
    """Reject numeric aliases in saved identities before legacy value checks."""
    for row in gpu['graph_controls']:
        need(type(row['rows']) is int and row['routing'] in ('uniform64','shared8'),'Untyped graph geometry')
        for node in row['node_receipts']:
            for key in ('node_count','event_record_nodes','kernel_nodes','edges'):
                need(type(node[key]) is int and node[key]>=0,'Untyped native HIP graph count')
            for key in ('retained_event_handles_match','linear_event_kernel_event_chain'):
                need(type(node[key]) is bool,'Untyped native HIP graph identity flag')
    for row in gpu['timings']:
        need(type(row['rows']) is int and type(row['unique_experts']) is int,'Untyped timing geometry')
        need(type(row['median_paired_delta_us']) in (int,float),'Untyped timing median')


def typed_ownership(run,parent,remote,plan):
    """Bind recorded native exec to the copied reviewed helper and runtime."""
    need(type(parent['exit']) is int and type(remote['fixture_exit']) is int,'Untyped native exit status')
    for path in sorted(run.glob('*.owner.json')):
        owner=read(path)
        for key in ('pid','ppid','birth','pgid','session'):
            need(type(owner[key]) is int and owner[key]>0,'Untyped/nonpositive local owner identity')
    owner=read(run/'fixture-owner.json');guard=read(run/'guardian-owner.json');sub=read(run/'subreaper.json')
    for row in (owner,guard,remote['guardian_session']):
        for key in ('pid','ppid','birth','pgid','session'):
            need(type(row[key]) is int and row[key]>0,'Untyped/nonpositive native owner identity')
    need(remote['guardian_session']==guard,'Remote final guardian identity differs')
    for key in ('pid','birth'):
        need(type(sub[key]) is int and sub[key]>0,'Untyped subreaper identity')
    for key in ('deadline_seconds','guardian_total_bound_seconds'):
        need(type(owner[key]) is int,'Untyped guardian bound')
    directory=(run/'remote-directory.txt').read_text().strip()
    need(re.fullmatch('/tmp/glm53-fp8-scale-'+re.escape(run.name)+'-[0-9a-f]{8}',directory) is not None,'Native remote namespace changed')
    need(owner['argv']==[plan['runtime']+'/bin/sglang-python',directory+'/fixture/remote-helper.py','run','--campaign-lock-held',
                         '--plan',directory+'/fixture/plan.json','--out',directory+'/gpu.json'],'Native exec not the pinned runtime/copied helper')
    lock=read(run/'lock-attestation.json')
    for key in ('inherited_fd','device','inode'):
        need(type(lock[key]) is int and lock[key]>=0,'Untyped caller lock identity')


def source_copy(prefix,manifest):
    need(sha(prefix/'manifest.json')==MANIFEST_SHA and set(legacy.files(prefix))==set(manifest['files'])|{'manifest.json'},'BLOCK_N copied namespace/manifest changed')
    for name,pin in manifest['files'].items():need(sha(prefix/name)==pin,'BLOCK_N copied source pin changed')

def progress_check(run,parent):
    rows=[json.loads(line) for line in (run/'progress.jsonl').read_text().splitlines()]
    need(bool(rows) and all(type(r['sequence']) is int for r in rows) and [r['sequence'] for r in rows]==list(range(1,len(rows)+1)) and all(r['schema']=='GLM53_FP8_SCALE_PROGRESS_V1' for r in rows),'Progress sequence/schema invalid')
    need(all(legacy.finite(r['host_elapsed_seconds']) for r in rows) and all(b['host_elapsed_seconds']>=a['host_elapsed_seconds'] for a,b in zip(rows,rows[1:])),'Progress chronology invalid')
    stages=[];active=None;first_timing=None
    for index,row in enumerate(rows):
        if row['event']=='BEGIN':
            need(active is None,'Overlapping numerical/profiling stages')
            active=row['stage']
            if active=='graph-timing-allocation-and-API':first_timing=index
        elif row['event']=='END':
            need(active==row['stage'],'Unpaired progress stage')
            stages.append((row['stage'],index));active=None
        else:need(row['event'] in ('START','COMPLETE') and index in (0,len(rows)-1),'Failed/unsupported or repeated final progress event')
    need(active is None and first_timing is not None,'Unfinished or missing graph timing stage')
    direct={'full-gate-up-control-allocation'}|{'full-gate-up-control-M'+str(m)+'-'+pattern for m in (4,8) for pattern in ('uniform64','shared8')}|{'direct-full32-scale-edges'}|{'direct-'+name+'-mul'+str(int(mul))+'-skip'+str(int(skip)) for name in ('random_finite','all_finite_fn_codes','fn_nan_codes','cancel_group_order') for mul,skip in ((False,False),(True,False),(False,True))}
    original={'scale-edges-KG'+str(kg) for kg in (1,2,4,8,16)}|{'wrong-index-control'}|{'projection-'+name for name in ('all_finite_FN','all_FN_including_NaNs','nan_weight','scale_edges','route_and_invalid','skip_zero_route','signed_zero','cancellation_and_rounding')}
    ended=[stage for stage,index in stages if index<first_timing]
    need(all(ended.count(stage)==1 for stage in direct|original),'Original and full direct numerical stages must finish before timing')
    need(rows[0]['event']=='START' and rows[0]['stage']=='blockn-captured-runner','Wrong runner start')
    need(rows[-1]['event']=='COMPLETE' and rows[-1]['stage']=='blockn-captured-runner' and rows[-1]==parent['last_progress']==read(run/'progress.json'),'Final runner progress mismatch')
    return dict(events=len(rows),final=rows[-1],all18_added_direct_stages_completed_before_timing=True,all14_original_named_stages_completed_before_timing=True,
                replay_comparison_order='Both original changed-input graph comparisons precede the pinned helper require_exactness call and graph_timings; no separate progress stage is emitted for them')

def completed_gate(run,root_receipt,root_sha,gpu_sha,parent_sha):
    need(run.parent.resolve()==(G/'runs').resolve() and re.fullmatch('codex-fp8-blockn-graph-v1[a-z0-9_-]*',run.name),'Use only fresh BLOCK_N v1 saved-run namespace')
    need(not run.is_symlink() and (run/'exit-status.txt').read_text().strip()=='0','Run not successfully completed')
    for value in (root_sha,gpu_sha,parent_sha):need(re.fullmatch('[0-9a-f]{64}',value) is not None,'Explicit completed evidence pins required')
    need(root_receipt.parent.resolve()==(G/'codex').resolve() and not root_receipt.is_symlink(),'Root receipt namespace invalid')
    need(sha(root_receipt)==root_sha,'Pinned root completion verification changed')
    root=read(root_receipt)
    need(root.get('schema')=='GLM53_FP8_BLOCK_N_ROOT_FINAL_V1' and root.get('status')=='PASS_COMPONENT_EXACT95_CAPTURE_SUPPORT_AND_HEALTH','Pinned native root completion verification absent')
    need(root.get('run')==str(run) and root.get('GPU_json_sha256')==gpu_sha and root.get('parent_json_sha256')==parent_sha and root.get('source_manifest_sha256')==MANIFEST_SHA,'Root completion binds different evidence')
    need(sha(run/'gpu.json')==gpu_sha and sha(run/'parent-result.json')==parent_sha,'Completed data pins changed')

def audit(run,root_receipt,root_sha,gpu_sha,parent_sha):
    completed_gate(run,root_receipt,root_sha,gpu_sha,parent_sha)
    inventory=legacy.files(run);need(inventory==read(root_receipt)['run_inventory'],'Root and independent saved inventory differ')
    need(sha(VK_FINAL)==VK_FINAL_SHA,'Independent VK completed receipt changed')
    vk=read(VK_FINAL)
    need(vk['status']=='PASS_SAVED_COMPONENT_95_BITS_GRAPH_SUPPORT_AND_HEALTH_NOT_MODEL_OR_UNCONDITIONAL_GAIN' and vk['run']==str(run) and vk['gpu_sha256']==gpu_sha and vk['manifest_sha256']==MANIFEST_SHA,'Independent VK receipt binds different scope/evidence')
    need(vk['input_inventory']['files']==inventory,'VK and independent saved inventory differ')
    need(sha(F/'manifest.json')==MANIFEST_SHA,'Frozen BLOCK_N manifest changed')
    manifest=read(F/'manifest.json');need(len(manifest['files'])==21,'Wrong BLOCK_N source count')
    for prefix in (F,run/'fixture',run/'remote-evidence/fixture'):source_copy(prefix,manifest)
    for name in ('parent-arm.py','remote-guardian.py'):need(sha(run/name)==manifest['files'][name],'Launch parent/guardian changed')
    need(sha(run/'remote-evidence/remote-guardian.py')==manifest['files']['remote-guardian.py'],'Remote guardian source changed')
    frozen=read(run/'frozen-sha256.json');need(len(frozen)==25,'Wrong BLOCK_N launch source inventory')
    for name,pin in frozen.items():need(not pathlib.Path(name).is_absolute() and '..' not in pathlib.Path(name).parts and sha(run/name)==pin,'Launch source inventory mismatch')
    for name in ('gpu.json','progress.json','progress.jsonl','remote-result.json','fixture-owner.json','guardian-owner.json','subreaper.json','fixture.log'):need(sha(run/name)==sha(run/'remote-evidence'/name),'Copied completed evidence differs')
    need(sha(ROOT_REVIEW)==ROOT_REVIEW_SHA and read(ROOT_REVIEW)['manifest_sha256']==MANIFEST_SHA,'Root source/CPU review pin changed')
    plan=read(F/'plan.json');native=read(F/'native-v5-plan.json')
    for row in plan['API_sources']+native['source_inventory']:need(sha(pathlib.Path(row['path']))==row['sha256'],'Installed API/runtime source changed')
    gpu=read(run/'gpu.json');parent=read(run/'parent-result.json');remote=read(run/'remote-result.json')
    need(gpu['status']=='BLOCK_N_CAPTURED_EVENT_COMPONENT_COMPLETE' and gpu['timing_status']=='CAPTURED_EXTERNAL_EVENTS_SUPPORTED' and gpu['gpu_arch']=='gfx1151','GPU component incomplete or unsupported')
    need(gpu['scope']==plan['scope'] and gpu['gather_OFF_both_lanes'] is True and gpu['KG']==[16,16] and gpu['BLOCK_N']==[2,4] and gpu['model_requests'] is False and gpu['hardware_counters'] is False and gpu['model_numerical_quality']=='UNASSESSED','BLOCK_N component scope changed')
    need(gpu['HIP_runtime_library_sha256']==next(r['sha256'] for r in plan['API_sources'] if r['path'].endswith('/lib/libamdhip64.so.7')),'Loaded HIP library pin changed')
    nums=numerical(gpu);submitted=dispatches(gpu);typed_capture(gpu);graphs=legacy.graphs(gpu);timings=legacy.timings(gpu,plan['scope'])
    typed_ownership(run,parent,remote,plan);ownership,production=legacy.health_and_ownership(run,parent,remote);progress=progress_check(run,parent)
    mem=gpu['memory']['final'];need(type(mem['max_allocated_bytes']) is int and type(mem['max_reserved_bytes']) is int and 0<mem['max_allocated_bytes']<1<<30 and 0<mem['max_reserved_bytes']<1<<30,'Measured memory bound failed')
    need(legacy.files(run)==inventory,'Saved run changed during audit')
    nums['status']='PASS_ALL95_DIRECT_NATIVE_COMPARISONS_COMPLETED_SOURCE_OWNER_ATTESTED'
    return dict(schema='GLM53_FP8_BLOCK_N_CAPTURED_ACTUAL_GPU_ARCHIVE_V1',status='INDEPENDENT_COMPLETED_BLOCK_N_V1_SAVED_RUN_AUDIT_PASS',data_source=str(run),analysis_operations='Local saved-source/data reads only; no API/SSH/GPU/process scans',
        assessor_source_sha256=sha(pathlib.Path(__file__)),
        source_manifest_sha256=MANIFEST_SHA,source_files=21,launch_inventory_files=25,completed_run_inventory_files=len(inventory),run_inventory=inventory,
        GPU_json_sha256=gpu_sha,parent_json_sha256=parent_sha,root_final_verification=dict(path=str(root_receipt),sha256=root_sha),root_source_review=dict(path=str(ROOT_REVIEW),sha256=ROOT_REVIEW_SHA),
        independent_VK_final_verification=dict(path=str(VK_FINAL),sha256=VK_FINAL_SHA),
        reviewed_legacy_auditor=dict(repository_path='lib/bench/fp8-graph-wrapper/archive-saved-run.py',sha256=PRIOR_SHA,reused_functions=['graphs','timings','health_and_ownership','strict_idle','files','finite']),
        frozen_sources=manifest['files'],API_source_pins=plan['API_sources'],runtime_source_pins=native['source_inventory'],
        numerical=nums,actual_host_dispatches=submitted,graph=graphs,timings=timings,ownership=ownership,production=production,progress=progress,
        memory=dict(max_allocated_bytes=mem['max_allocated_bytes'],max_reserved_bytes=mem['max_reserved_bytes'],cap_exclusive_bytes=1<<30,scope='Torch fixture accounting; excludes driver/production residency'),
        geometry=plan['timing'],scope=plan['scope'],lanes=dict(baseline='original BLOCK_N2',candidate='original BLOCK_N4',KG=[16,16],gather=False),
        unconditional_upgrade_supported=all(row['median_paired_candidate_minus_baseline_us']<0 and row['candidate_faster_pairs']==16 for row in timings),
        candidate_disposition='Retain original BLOCK_N2 default; component evidence supports investigating routing/cache-specific selection only. Full-model route distribution and selection cost are unmeasured.',
        full_model_quality='UNASSESSED',physical_roofline='UNASSESSED',fleet_hardware_exclusive=False,
        numerical_origin_attestation='Only completed-run/source/runtime/owner/health pins qualify native origin; row-contract tests alone do not',
        limits=['Saved actual HIP receipts; no independent live graph requery','Graph/event/device scheduling included; no pure busy-time assertion','Empty/four controls reported raw, without subtraction','256MiB pressure does not prove DRAM-cold','Synthetic64-expert patterns are not sampled official288-expert route frequencies','Other CLI/hardware activity remains permitted; raw paired/control noise accompanies comparisons'])

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--parent-completion-confirmed',action='store_true',required=True)
    for name in ('run','out','root-final-receipt'):parser.add_argument('--'+name,type=pathlib.Path,required=True)
    for name in ('root-final-sha','gpu-sha','parent-sha'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    # The source-only helper's reviewed path guards reject sealed bundles,
    # symlinks and existing outputs; importing it does not initialize a GPU.
    need(sha(F/'remote-helper.py')==HELPER_SHA,'Output guard source changed')
    spec=importlib.util.spec_from_file_location('blockn_archive_output_guards',F/'remote-helper.py');guards=importlib.util.module_from_spec(spec);spec.loader.exec_module(guards)
    out=guards.fresh_output(args.out,F);need(not out.is_relative_to(args.run.resolve()),'Archive must be outside completed run')
    report=audit(args.run,args.root_final_receipt,args.root_final_sha,args.gpu_sha,args.parent_sha)
    guards.fresh_json(out,report)
    print(json.dumps(dict(status=report['status'],sha256=sha(out),numeric_cases=95,timing_groups=16,graph_controls=8,local_owner_cleanup_pairs=19)))
if __name__=='__main__':main()
