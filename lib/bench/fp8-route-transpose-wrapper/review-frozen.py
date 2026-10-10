#!/usr/bin/env python3
"""Reproduce saved-byte/source review of the sealed F23 control; no live calls."""
import argparse, ast, hashlib, json, os, sys
from pathlib import Path
sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F=G/'prefill/codex/fp8-route-transpose-graph-fixture-v1'
OLD=G/'prefill/codex/fp8-blockn-graph-fixture-v1'
MANIFEST='b954155bd0d77764614c968b5d1a0c8ffc1206544d39a10baf0a09370da61e3f'
EVIDENCE={
    'fp8-route-transpose-root-frozen-cpu-v1.json':'e4e2880df7ef7b9915f15c98fa87605ca2d27b0b8e18f81e9ce77470679fb8a0',
    'fp8-route-transpose-root-freeze-review-v1.json':'c840a9bd7818a447d90960feae38086cae938b6ae03feccafd325abaff563f45',
    'fp8-route-transpose-prefill-frozen-cpu-v1.json':'a4d79a6e0c5bae86ce80ff75d39ff36ebec1074fb08491ff2044cfb38fc1be69',
    'fp8-route-transpose-prefill-freeze-repro-v1.json':'c840a9bd7818a447d90960feae38086cae938b6ae03feccafd325abaff563f45',
    'root-qualify-fp8-route-transpose-freeze-v1.py':'835f36cd19100a117bf9893d8208001b3fd16b5d6737eaef05e39dbe28b5a7d9',
    'root-audit-fp8-route-transpose-freeze-v1.py':'c8119153ddb628ff505be15209fc04351da7efbc4c08964beb1d6d4a61563228',
}
SUITES={'test-transpose.py':16,'test-parent-guardian.py':18,'test-graph.py':11,'test-native.py':7}
def need(value,message):
    if not value:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def node(source,name):
    matches=[n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name]
    need(len(matches)==1,'One source definition required: '+name);return matches[0]
def segment(source,name):return ast.get_source_segment(source,node(source,name))
def citation(path,name):
    source=path.read_text();n=node(source,name)
    return dict(path=str(path),function=name,line=n.lineno,last_line=n.end_lineno,sha256=hashlib.sha256(segment(source,name).encode()).hexdigest())
def ordering(source):
    run=node(source,'run')
    calls=sorted((n for n in ast.walk(run) if isinstance(n,ast.Call)),key=lambda n:(n.lineno,n.col_offset))
    def first(name):
        values=[n for n in calls if ast.unparse(n.func)==name]
        need(values,'Required call: '+name);return (values[0].lineno,values[0].col_offset)
    chain=['run_outputs','verify','fresh_json','native.initialize','native.correctness','direct_checks','gate_up_checks','require_exactness','dispatch_receipts','graph.graph_timings']
    lines=[first(name) for name in chain];need(lines==sorted(lines) and len(lines)==len(set(lines)),'Native/dispatch gates must precede timing')
    loads=[ast.unparse(n.args[0]) for n in calls if ast.unparse(n.func)=='native.load']
    need(loads==["bundle / 'baseline.py'","bundle / 'transposed.py'"],'Exactly original and transposed module loads')
    lanes=[n for n in ast.walk(run) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='Lane']
    need([(ast.unparse(n.args[0]),ast.literal_eval(n.args[1])) for n in lanes]==[('original',1),('transposed',0)],'Correct actual kernel lane axes')
    return dict(gating_chain=dict(zip(chain,lines)),module_loads=loads,lane_axes=[1,0],scope='Source order, not observed GPU execution')
def cpu_contract(receipt,files):
    need(receipt['status']=='PASS_52_ACTUAL_FROZEN_CPU_TESTS_NATIVE_UNTESTED' and type(receipt['tests']) is int and receipt['tests']==52,'Actual52 CPU status')
    need(set(receipt['suites'])==set(SUITES),'Exactly four frozen CPU suites')
    for name,count in SUITES.items():
        row=receipt['suites'][name]
        need(type(row['tests']) is int and row['tests']==count and row['status']=='PASS' and type(row['returncode']) is int and row['returncode']==0
             and row['source_sha256']==files[name],'Bound CPU suite: '+name)
    need(receipt['manifest_sha256']==MANIFEST and receipt['helper_sha256']==files['remote-helper.py'] and receipt['plan_sha256']==files['plan.json']
         and receipt['parent_sha256']==files['parent-arm.py'],'CPU source identities')
    need(receipt['real_torch_triton_imports_forbidden'] is True and receipt['unsealed_bridge']['run_in_frozen_52'] is False,'CPU-only runner and bridge exclusion')
    need(all(receipt[key] is False for key in ('GPU_initialized','live_actions','native_bit_pass','performance_gain_claim')),'No native/live claim from CPU')
    return receipt
def comparable_cpu(value):
    value=json.loads(json.dumps(value))
    for row in value['suites'].values():
        row.pop('stdout_sha256');row.pop('stderr_sha256')
    return value

def review():
    need(sha(F/'manifest.json')==MANIFEST,'Bound F23 manifest')
    need(not any(p.is_symlink() for p in (F,*F.parents,*F.rglob('*'))) and all(p.is_file() for p in F.iterdir()),'Flat nonsymlink bundle')
    manifest=json.loads((F/'manifest.json').read_text());files=manifest['files']
    need(len(files)==23 and {p.name:sha(p) for p in F.iterdir()}==dict(files,**{'manifest.json':MANIFEST}),'Exact23 complete file pins')
    for name,value in EVIDENCE.items():need(sha(G/'codex'/name)==value,'Pinned saved evidence: '+name)
    root=json.loads((G/'codex/fp8-route-transpose-root-freeze-review-v1.json').read_text())
    need(root['files']==files and root['manifest_sha256']==MANIFEST and root['status']=='ROOT_EXACT23_FILE_FREEZE_AND52_CPU_REVIEW_PASS_GPU_NOT_RUN','Root saved audit correspondence')
    need((G/'codex/fp8-route-transpose-root-freeze-review-v1.json').read_bytes()==(G/'codex/fp8-route-transpose-prefill-freeze-repro-v1.json').read_bytes(),'Root audit byte reproduction')
    for name,row in root['source_correspondence'].items():need(sha(row['source'])==files[name]==row['sha256'],'Root input correspondence: '+name)
    for path,value in root['API_sources'].items():need(sha(path)==value,'Installed API source pin')
    for row in root['reviews'].values():need(sha(row['path'])==row['sha256'],'Review pin')
    source=json.loads((F/'source-review.json').read_text());boundaries={}
    for identity,value in source['unchanged_functions'].items():
        name,function=identity.split(':');a=(F/name).read_text();b=(OLD/name).read_text()
        need(segment(a,function)==segment(b,function) and hashlib.sha256(segment(a,function).encode()).hexdigest()==value,'Unchanged approved boundary: '+identity)
        boundaries[identity]=citation(F/name,function)
    need(len(boundaries)==21 and sha(F/'remote-guardian.py')==sha(OLD/'remote-guardian.py')==source['unchanged_guardian_sha256'],'Unchanged21 boundaries and guardian')
    helper=(F/'remote-helper.py').read_text();order=ordering(helper)
    for function,pin in source['numerical_functions'].items():need(hashlib.sha256(segment(helper,function).encode()).hexdigest()==pin,'Numerical gate pin: '+function)
    plan=json.loads((F/'plan.json').read_text())
    need(plan['numerics']==source['required_numerics'] and plan['program_ID_axes']==dict(route=[1,0],N=[0,1]),'Native95 axes/numerics contract')
    for name in ('bounds','timing','events'):need(plan[name]==source[name],'Unchanged control contract: '+name)
    cpus=[cpu_contract(json.loads((G/'codex'/name).read_text()),files) for name in ('fp8-route-transpose-root-frozen-cpu-v1.json','fp8-route-transpose-prefill-frozen-cpu-v1.json')]
    need(comparable_cpu(cpus[0])==comparable_cpu(cpus[1]),'Independent actual52 status/source/path/interpreter correspondence')
    parent=(F/'parent-arm.py').read_text();chat=segment(parent,'chat42')
    need("=='42'" in chat and 'finish_reason' not in chat,'Preserved content-only chat guard limitation')
    return dict(schema='GLM53_FP8_ROUTE_TRANSPOSE_PREFILL_FROZEN_REVIEW_V1',status='PASS_SAVED_FROZEN_SOURCE_AND52_CPU_NATIVE_UNTESTED',findings=[],
        manifest_sha256=MANIFEST,files=files,saved_evidence={name:dict(path=str(G/'codex'/name),sha256=value) for name,value in EVIDENCE.items()},
        root_audit_byte_reproduced=True,actual_CPU_tests=52,CPU_suite_counts=SUITES,CPU_asset_relocation=cpus[1]['transpose_CPU_asset_relocation'],
        frozen_bridge_tests_claimed=False,reviewed_bridge_tests=4,unchanged_boundaries=boundaries,source_order=order,
        control_scope=dict(native_required=95,captured_timing_groups=16,rows=[1,2,4,8],gather=False,KG=[16,16],BLOCK_N=[2,2],
                           fullN_dynamic_shared_both_lanes=128,replay_output_freshness=True,empty_subtracted=False),
        guardian_sha256=files['remote-guardian.py'],source_script_sha256=sha(__file__),GPU_initialized=False,live_actions=False,new_freeze=False,compile_performed=False,
        native_equality='UNMEASURED',timing='UNMEASURED',production_health='UNASSESSED',model_quality='UNASSESSED',
        limits=['Actual frozen CPU methods use mock tensors/fleet and owned CPU subprocesses; no GPU/native qualification',
                'Three prepare-only CPU asset paths relocated explicitly; frozen source bytes unchanged',
                'Raw subprocess log hashes differ across CPU reruns; all source/status/count/interpreter/contract fields agree',
                'Parent chat guard checks untrimmed content42 only; saved live audit must independently require finish_reason stop for that claim',
                'No current fleet-readiness, hardware dispatch order, cache cause, model performance or physical roofline assertion'])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path);args=p.parse_args();result=review()
    text=json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if args.out:
        out=args.out;need(out.is_absolute() and '..' not in out.parts and not any(x.is_symlink() for x in (out,*out.parents)),'Safe absolute output')
        need(not any((x/'manifest.json').exists() for x in out.parents),'No output under sealed origins')
        fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'w') as stream:stream.write(text);stream.flush();os.fsync(stream.fileno())
        print(json.dumps(dict(status=result['status'],sha256=sha(out)),sort_keys=True))
    else:sys.stdout.write(text)
if __name__=='__main__':main()
