#!/usr/bin/env python3
"""Local source/CPU evidence only; never imports Torch or executes a fleet action."""
import argparse,ast,hashlib,json,pathlib,re
G=pathlib.Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F=G/'prefill/codex/fp8-scale-graph-fixture-v1';OLD=F.with_name('fp8-scale-native-fixture-v5')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def segment(source,name):
    nodes=[n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name]
    assert len(nodes)==1
    return ast.get_source_segment(source,nodes[0])
assert sha(OLD/'manifest.json')=='06812b6437367cab7dafc5d6a4494746167b57ae2b54cf3121848b7d11ccf554'
for name,pin in json.loads((OLD/'manifest.json').read_text())['files'].items():assert sha(OLD/name)==pin
unchanged={}
for before,after in [('remote-helper.py','native-v5-helper.py'),('plan.json','native-v5-plan.json'),('baseline.py','baseline.py'),('candidate.py','candidate.py'),('pinned-torch-order-test-source.py','pinned-torch-order-test-source.py')]:
    assert sha(OLD/before)==sha(F/after);unchanged[after]=sha(F/after)
functions={}
for filename,names in {
    'parent-arm.py':['BoundedLog','BoundedWriter','local_ownership','run_owned','run','lock_attested','idle','wait_idle','snapshot','chat42'],
    'remote-guardian.py':['process','enable_subreaper','scan','signal_exact','cleanup','launch','stop_owned','main']}.items():
    old=(OLD/filename).read_text();new=(F/filename).read_text()
    for name in names:
        value=segment(new,name);assert value==segment(old,name);functions[filename+':'+name]=hashlib.sha256(value.encode()).hexdigest()
new=(F/'remote-guardian.py').read_text();old=(OLD/'remote-guardian.py').read_text()
guard=segment(new,'guard').replace("                    os.environ['PYTHONDONTWRITEBYTECODE']='1'\n",'').replace("remote_bytecode_suppression='PYTHONDONTWRITEBYTECODE=1',",'')
assert guard==segment(old,'guard'),'Unexpected guardian execution/ownership delta'
assert "os.environ['PYTHONDONTWRITEBYTECODE']='1'\n                    os.execv" in new
plan=json.loads((F/'plan.json').read_text());assert plan['remote_helper_sha256']==sha(F/'remote-helper.py')
assert plan['timing']['rows']==[1,2,4,8] and plan['model_requests'] is False and plan['hardware_counters'] is False
report=dict(schema='GLM53_FP8_CAPTURED_EVENT_SOURCE_REVIEW_V1',status='SOURCE_REUSE_PASS_GPU_NOT_RUN',live_actions=False,
    origin_manifest_sha256=sha(OLD/'manifest.json'),unchanged_numerical_and_reference_sources=unchanged,
    unchanged_ownership_lock_idle_and_health_functions=functions,guardian_delta=['Explicit remote PYTHONDONTWRITEBYTECODE=1 before exec','Record declared bytecode suppression in fsynced child-owner receipt','Local import bytecode suppression'],
    parent_delta=['New graph bundle/helper/plan pins','Exact manifest schema/inventory and invoked-parent/guardian identity checks','Copy only sealed manifest entries, ignoring unsealed cache files','Graph availability exit3 label'],
    numerical_coverage=dict(original_v5_cases=47,scalar=37,projection=8,changed_inputs_scales_graph_replay=2,policy='Exact non-NaN bits and matching NaN positions, payload differences reported; no tolerance relaxation'),
    capture_contract=['External timing events initialized and retained outside capture','Two actual HIP EventRecord nodes, exact retained event handles and linear dependencies','Exact zero/one/four kernel node counts','Instantiate before replay; synchronize/query/read every replay before overwrite','New output sentinel must be overwritten by exact captured result','Prior-window equality and unsupported/nonfinite/incomplete timing fail closed','Raw empty and repeated-work controls, no overhead subtraction'],
    API_sources=plan['API_sources'],memory_bounds=plan['bounds'],fleet_hardware_exclusive=False,
    limits=['Source and CPU checks are not GPU timestamp/graph support or speedup evidence','Captured elapsed includes graph/event/device scheduling; not isolated kernel busy time','256MiB pressure does not prove DRAM-cold','Synthetic64-expert patterns are not official288-expert frequency evidence','No full model quality, serving throughput or physical roofline claim'])
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=pathlib.Path,required=True);args=parser.parse_args()
assert not args.out.exists(),'Never overwrite an archived review'
args.out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'status':report['status'],'source_review_sha256':sha(args.out),'unchanged_functions':len(functions)}))
