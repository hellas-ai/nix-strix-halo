#!/usr/bin/env python3
"""Audit a root-confirmed completed KG v2 run from local saved bytes only."""
import argparse,collections,hashlib,importlib.util,json,pathlib,re,sys

sys.dont_write_bytecode=True
G=pathlib.Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F=G/'prefill/codex/fp8-kg-graph-fixture-v2'
MANIFEST_SHA='b38af5fc33a5112da31b936bd6e6141805c0c39c1c7c989d2b0cb4fa4a3239ff'
PRIOR=pathlib.Path(__file__).parent.parent/'fp8-graph-wrapper/archive-saved-run.py'
PRIOR_SHA='a008e6ef72cba56b53ff2dc84636b27deafaf2231761ed9f2ec688d03cf4525d'
ROOT_REVIEW=G/'codex/fp8-kg-root-review-v2.json'
ROOT_REVIEW_SHA='6c77520704a55bc530d79027a07b288c8892b2d5f75fe79850620217006675bb'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
if sha(PRIOR)!=PRIOR_SHA:raise RuntimeError('Reviewed saved graph auditor changed')
spec=importlib.util.spec_from_file_location('kg_prior_saved_archive',PRIOR)
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
need=legacy.need

def numerical(gpu):
    cases=gpu['correctness']
    expected=dict(scale_edges=37,projection=8,graph_replay=2,direct_full32_scale_edges=32,direct_k4096_projection=12)
    need(len(cases)==91 and collections.Counter(r['kind'] for r in cases)==expected,'Incomplete or repeated KG case kinds')
    old=dict(gpu,correctness=[r for r in cases if r['kind'] in ('scale_edges','projection','graph_replay')],native_exactness_status='PASS')
    old_report=legacy.numerical(old)
    cpu=read(F/'kg-cpu.json')
    scales=[r for r in cases if r['kind']=='direct_full32_scale_edges']
    identity=lambda r:(r['shift'],tuple(r['input_bits']))
    need(collections.Counter(map(identity,scales))==collections.Counter(map(identity,cpu['scale_cases'])),'Wrong full32 scale-edge identities')
    direct=[r for r in cases if r['kind']=='direct_k4096_projection']
    expected_names={(r['kind'],r['mul_route'],r['skip_zero']) for r in cpu['projection_cases']}
    need({(r['name'],r['mul_route'],r['skip_zero']) for r in direct}==expected_names,'Missing or repeated full4096 projection geometry')
    refs=[]
    for row in cases:
        need(row['accepted'] is True and row['non_nan_bits_exact'] is True and row['non_nan_differing_elements']==0 and row['nan_positions_exact'] is True,'Direct native KG bits differ')
        need(type(row['nan_payload_differing_elements']) is int and row['nan_payload_differing_elements']==0,'NaN sign/payload differs')
        need(type(row['nan_count']) is int and row['nan_count']>=0,'Invalid NaN count')
    for row in direct:
        need(type(row['mul_route']) is bool and type(row['skip_zero']) is bool,'Untyped routing controls')
        need(row['KG']==[16,8] and row['n']==128 and row['k']==4096 and row['activation_scale_strides']==[64,2],'Changed direct kernel or scale-stride geometry')
        need(row['canaries_exact'] is True and row['invalid_rows_zero'] is True,'Direct output/invalid-row canary failed')
        if row['name']=='cancel_group_order':need(row['negative_group_order_rejected'] is True,'Cancellation-order control did not reject')
        else:need('negative_group_order_rejected' not in row,'Unexpected cancellation control attribution')
        if row['name']!='fn_nan_codes':
            ref=row['fp64_reference']
            need(ref['finite'] is True and legacy.finite(ref['max_absolute_error']) and (ref['relative_l2_error'] is None or legacy.finite(ref['relative_l2_error'])),'Nonfinite FP64 reference/error')
            refs.append(dict(name=row['name'],mul_route=row['mul_route'],skip_zero=row['skip_zero'],**ref))
        else:need('fp64_reference' not in row,'FN NaN diagnostic claimed finite reference')
    need(gpu['wrong_index_rejected'] is True and gpu['native_exactness_status']=='PASS_ALL91_DIRECT_COMPARISONS','Native pre-timing gate absent')
    return dict(status='PASS_ALL91_DIRECT_NATIVE_COMPARISONS',cases=91,case_kinds=expected,
                original47=old_report,full32_scale_edges=32,direct_k4096_projections=12,
                NaN_output_count=sum(r['nan_count'] for r in cases),NaN_positions_sign_payload_exact=True,
                non_nan_bit_differences=0,NaN_payload_differences=0,wrong_index_rejected=True,
                cancellation_order_rejections=3,FP64_reference_errors=refs,FP64_equivalence='NOT_CLAIMED',
                policy='Both lanes use original kernel, gather OFF; finite and NaN bits exact before timing')

def source_copy(prefix,manifest):
    need(sha(prefix/'manifest.json')==MANIFEST_SHA and set(legacy.files(prefix))==set(manifest['files'])|{'manifest.json'},'KG copied namespace/manifest changed')
    for name,pin in manifest['files'].items():need(sha(prefix/name)==pin,'KG copied source pin changed')

def progress_check(run,parent):
    rows=[json.loads(line) for line in (run/'progress.jsonl').read_text().splitlines()]
    need(bool(rows) and [r['sequence'] for r in rows]==list(range(1,len(rows)+1)) and all(r['schema']=='GLM53_FP8_SCALE_PROGRESS_V1' for r in rows),'Progress sequence/schema invalid')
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
        else:need(row['event'] in ('START','COMPLETE'),'Failed/unsupported progress event')
    need(active is None and first_timing is not None,'Unfinished or missing graph timing stage')
    direct={'direct-full32-scale-edges'}|{'direct-'+name+'-mul'+str(int(mul))+'-skip'+str(int(skip)) for name in ('random_finite','all_finite_fn_codes','fn_nan_codes','cancel_group_order') for mul,skip in ((False,False),(True,False),(False,True))}
    ended=[stage for stage,index in stages if index<first_timing]
    need(all(ended.count(stage)==1 for stage in direct),'Full direct numerical stages must finish before timing')
    need(rows[0]['event']=='START' and rows[0]['stage']=='kg-captured-runner','Wrong runner start')
    need(rows[-1]['event']=='COMPLETE' and rows[-1]['stage']=='kg-captured-runner' and rows[-1]==parent['last_progress']==read(run/'progress.json'),'Final runner progress mismatch')
    return dict(events=len(rows),final=rows[-1],all13_added_direct_stages_completed_before_timing=True)

def completed_gate(run,root_receipt,root_sha,gpu_sha,parent_sha):
    need(run.parent.resolve()==(G/'runs').resolve() and re.fullmatch('codex-fp8-kg-graph-v2[a-z0-9_-]*',run.name),'Use only fresh KG v2 saved-run namespace')
    need(not run.is_symlink() and (run/'exit-status.txt').read_text().strip()=='0','Run not successfully completed')
    for value in (root_sha,gpu_sha,parent_sha):need(re.fullmatch('[0-9a-f]{64}',value) is not None,'Explicit completed evidence pins required')
    need(root_receipt.parent.resolve()==(G/'codex').resolve() and not root_receipt.is_symlink(),'Root receipt namespace invalid')
    need(sha(root_receipt)==root_sha and str(read(root_receipt)['status']).startswith('PASS'),'Pinned root completion verification absent')
    need(sha(run/'gpu.json')==gpu_sha and sha(run/'parent-result.json')==parent_sha,'Completed data pins changed')

def audit(run,root_receipt,root_sha,gpu_sha,parent_sha):
    completed_gate(run,root_receipt,root_sha,gpu_sha,parent_sha)
    inventory=legacy.files(run);need(sha(F/'manifest.json')==MANIFEST_SHA,'Frozen KG manifest changed')
    manifest=read(F/'manifest.json');need(len(manifest['files'])==40,'Wrong KG source count')
    for prefix in (F,run/'fixture',run/'remote-evidence/fixture'):source_copy(prefix,manifest)
    for name in ('parent-arm.py','remote-guardian.py'):need(sha(run/name)==manifest['files'][name],'Launch parent/guardian changed')
    need(sha(run/'remote-evidence/remote-guardian.py')==manifest['files']['remote-guardian.py'],'Remote guardian source changed')
    frozen=read(run/'frozen-sha256.json');need(len(frozen)==44,'Wrong KG launch source inventory')
    for name,pin in frozen.items():need(not pathlib.Path(name).is_absolute() and '..' not in pathlib.Path(name).parts and sha(run/name)==pin,'Launch source inventory mismatch')
    for name in ('gpu.json','progress.json','progress.jsonl','remote-result.json','fixture-owner.json','guardian-owner.json','subreaper.json','fixture.log'):need(sha(run/name)==sha(run/'remote-evidence'/name),'Copied completed evidence differs')
    need(sha(ROOT_REVIEW)==ROOT_REVIEW_SHA and read(ROOT_REVIEW)['manifest_sha256']==MANIFEST_SHA,'Root source/CPU review pin changed')
    plan=read(F/'plan.json');native=read(F/'native-v5-plan.json')
    for row in plan['API_sources']+native['source_inventory']:need(sha(pathlib.Path(row['path']))==row['sha256'],'Installed API/runtime source changed')
    gpu=read(run/'gpu.json');parent=read(run/'parent-result.json');remote=read(run/'remote-result.json')
    need(gpu['status']=='KG_CAPTURED_EVENT_COMPONENT_COMPLETE' and gpu['timing_status']=='CAPTURED_EXTERNAL_EVENTS_SUPPORTED' and gpu['gpu_arch']=='gfx1151','GPU component incomplete or unsupported')
    need(gpu['scope']==plan['scope'] and gpu['gather_OFF_both_lanes'] is True and gpu['KG']==[16,8] and gpu['model_requests'] is False and gpu['hardware_counters'] is False and gpu['model_numerical_quality']=='UNASSESSED','KG component scope changed')
    need(gpu['HIP_runtime_library_sha256']==next(r['sha256'] for r in plan['API_sources'] if r['path'].endswith('/lib/libamdhip64.so.7')),'Loaded HIP library pin changed')
    nums=numerical(gpu);graphs=legacy.graphs(gpu);timings=legacy.timings(gpu,plan['scope'])
    ownership,production=legacy.health_and_ownership(run,parent,remote);progress=progress_check(run,parent)
    mem=gpu['memory']['final'];need(type(mem['max_allocated_bytes']) is int and type(mem['max_reserved_bytes']) is int and 0<mem['max_allocated_bytes']<1<<30 and 0<mem['max_reserved_bytes']<1<<30,'Measured memory bound failed')
    need(legacy.files(run)==inventory,'Saved run changed during audit')
    return dict(schema='GLM53_FP8_KG_CAPTURED_ACTUAL_GPU_ARCHIVE_V1',status='INDEPENDENT_COMPLETED_KG_V2_SAVED_RUN_AUDIT_PASS',data_source=str(run),analysis_operations='Local saved-source/data reads only; no API/SSH/GPU/process scans',
        source_manifest_sha256=MANIFEST_SHA,source_files=40,launch_inventory_files=44,completed_run_inventory_files=len(inventory),run_inventory=inventory,
        GPU_json_sha256=gpu_sha,parent_json_sha256=parent_sha,root_final_verification=dict(path=str(root_receipt),sha256=root_sha),root_source_review=dict(path=str(ROOT_REVIEW),sha256=ROOT_REVIEW_SHA),
        reviewed_legacy_auditor=dict(repository_path='lib/bench/fp8-graph-wrapper/archive-saved-run.py',sha256=PRIOR_SHA,reused_functions=['graphs','timings','health_and_ownership','strict_idle','files','finite']),
        frozen_sources=manifest['files'],API_source_pins=plan['API_sources'],runtime_source_pins=native['source_inventory'],
        numerical=nums,graph=graphs,timings=timings,ownership=ownership,production=production,progress=progress,
        memory=dict(max_allocated_bytes=mem['max_allocated_bytes'],max_reserved_bytes=mem['max_reserved_bytes'],cap_exclusive_bytes=1<<30,scope='Torch fixture accounting; excludes driver/production residency'),
        geometry=plan['timing'],scope=plan['scope'],lanes=dict(baseline='original KG16',candidate='original KG8',gather=False),
        full_model_quality='UNASSESSED',physical_roofline='UNASSESSED',fleet_hardware_exclusive=False,
        prior_v1='Namespace-rejected launch remains a separate invalid attempt; no v1 evidence contributes to this numerical/timing PASS',
        limits=['Saved actual HIP receipts; no independent live graph requery','Graph/event/device scheduling included; no pure busy-time assertion','Empty/four controls reported raw, without subtraction','256MiB pressure does not prove DRAM-cold','Synthetic64-expert patterns are not sampled official288-expert route frequencies','Other CLI/hardware activity remains permitted; raw paired/control noise accompanies comparisons'])

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--parent-completion-confirmed',action='store_true',required=True)
    for name in ('run','out','root-final-receipt'):parser.add_argument('--'+name,type=pathlib.Path,required=True)
    for name in ('root-final-sha','gpu-sha','parent-sha'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    # The source-only helper's reviewed path guards reject sealed bundles,
    # symlinks and existing outputs; importing it does not initialize a GPU.
    need(sha(F/'remote-helper.py')=='73498cf50f38a385ac9b1fd5f9bac57ed400e9afc2f7c9d7fa797e079489dfdc','Output guard source changed')
    spec=importlib.util.spec_from_file_location('kg_archive_output_guards',F/'remote-helper.py');guards=importlib.util.module_from_spec(spec);spec.loader.exec_module(guards)
    out=guards.fresh_output(args.out,F);need(not out.is_relative_to(args.run.resolve()),'Archive must be outside completed run')
    report=audit(args.run,args.root_final_receipt,args.root_final_sha,args.gpu_sha,args.parent_sha)
    guards.fresh_json(out,report)
    print(json.dumps(dict(status=report['status'],sha256=sha(out),numeric_cases=91,timing_groups=16,graph_controls=8,local_owner_cleanup_pairs=19)))
if __name__=='__main__':main()
