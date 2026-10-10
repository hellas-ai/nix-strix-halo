#!/usr/bin/env python3
"""Audit the unsealed route-axis draft; stdlib/source/saved bytes only."""
import argparse,ast,hashlib,importlib.util,json,pathlib,sys
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).parent
HELPER=HERE.parent/'glm53-fp8-route-transpose-graph.py'
G=pathlib.Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
OLD=G/'prefill/codex/fp8-blockn-graph-fixture-v1'
OLD_SHA='e5847d6f71d858747a361aef90d31d93ff3c6e2f5b657d9787b2a4d3b35345a4'
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def need(value,message):
    if not value:raise ValueError(message)
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def segment(path,name):
    text=pathlib.Path(path).read_text();nodes=[n for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name]
    need(len(nodes)==1,'Missing/duplicated function '+name);return ast.get_source_segment(text,nodes[0])

def audit():
    need(sha(OLD/'manifest.json')==OLD_SHA,'Origin manifest changed')
    for name,pin in json.loads((OLD/'manifest.json').read_text())['files'].items():need(sha(OLD/name)==pin,'Origin source changed')
    unchanged={}
    for name in ('BoundedLog','BoundedWriter','local_ownership','run_owned','run','lock_attested','idle','wait_idle','snapshot','chat42','stage_manifest','main'):
        text=segment(HERE/'parent-arm.py',name);need(text==segment(OLD/'parent-arm.py',name),'Changed parent lifecycle '+name)
        unchanged['parent-arm.py:'+name]=hashlib.sha256(text.encode()).hexdigest()
    need(segment(HERE/'parent-arm.py','verify_manifest')==segment(OLD/'parent-arm.py','verify_manifest').replace('GLM53_FP8_BLOCK_N_CAPTURED_EVENTS_BUNDLE_V1','GLM53_FP8_ROUTE_TRANSPOSE_CAPTURED_EVENTS_BUNDLE_V1'),'Unexpected manifest verifier change')
    need(sha(HERE/'remote-guardian.py')==sha(OLD/'remote-guardian.py'),'Guardian bytes changed')
    for name in ('sha','plain_path','fresh_json','run_outputs','atom','load','main','ScaleLane','case_identity'):
        text=segment(HELPER,name);need(text==segment(OLD/'remote-helper.py',name),'Changed reused helper boundary '+name)
        unchanged['remote-helper.py:'+name]=hashlib.sha256(text.encode()).hexdigest()
    numerical={}
    for name in ('direct_checks','gate_up_checks','require_exactness'):
        text=segment(HELPER,name)
        old=segment(OLD/'remote-helper.py',name).replace('BLOCK_N=[2,4]','BLOCK_N=[2,2]').replace("row.get('BLOCK_N')!=[2,4]","row.get('BLOCK_N')!=[2,2]")
        need(text==old,'Changed numerical cases/gates beyond lane report labels '+name)
        numerical[name]=hashlib.sha256(text.encode()).hexdigest()
    f=load(HELPER,'transpose_source_review_helper')
    source=f.load(f.CONTRACT,'transpose_source_review_contract').source_contract((OLD/'baseline.py').read_text(),f.TRANSPOSED.read_text())
    old_plan=json.loads((OLD/'plan.json').read_text())
    for actual,name in ((f.TIMING,'timing'),(f.EVENTS,'events'),(f.BOUNDS,'bounds')):need(actual==old_plan[name],'Changed timing/events/bounds '+name)
    numerics=json.loads(json.dumps(old_plan['numerics']));numerics['BLOCK_N']=[2,2]
    need(f.NUMERICS==numerics and f.AXES==dict(route=[1,0],N=[0,1]),'Changed numerical scope or physical axes')
    text=HELPER.read_text()
    need("original=native.load(bundle/'baseline.py'" in text and "transposed=native.load(bundle/'transposed.py'" in text,'Wrong actual loaded kernel modules')
    need('modules=[Lane(original,1),Lane(transposed,0)]' in text,'Wrong selected program axes')
    need("native.load(bundle/'candidate.py'" not in text,'Legacy unused gather candidate executed')
    need(text.index('require_exactness(report);')<text.index('graph.graph_timings(') and text.index("report['actual_dispatches']=dispatch_receipts(modules)")<text.index('graph.graph_timings('),'Timing before native/dispatch gates')
    need((HERE/'parent-arm.py').read_text().count('UNSEALED_ROUTE_TRANSPOSE_DRAFT_NO_LIVE_RUN')==2,'Parent can execute an unsealed draft')
    inputs=(HELPER,HERE/'parent-arm.py',HERE/'remote-guardian.py',HERE/'test-parent-helper.py',HERE.parent/'test-glm53-fp8-route-transpose-graph.py',pathlib.Path(__file__),f.TRANSPOSED,f.CONTRACT)
    return dict(schema='GLM53_FP8_ROUTE_TRANSPOSE_UNSEALED_SOURCE_REUSE_V1',status='SOURCE_REUSE_AND_AXES_ONLY_PASS_NATIVE_UNTESTED_UNSEALED',
                live_actions=False,GPU_initialized=False,source_freeze=False,origin_manifest_sha256=OLD_SHA,
                source_files={str(p.relative_to(HERE.parent)):sha(p) for p in inputs},unchanged_functions=unchanged,
                unchanged_guardian_sha256=sha(HERE/'remote-guardian.py'),numerical_functions=numerical,
                numerical_deltas='Only reported BLOCK_N lane labels2/4→2/2; all95 cases, negative/canary/graph-bit gates and numerical implementations otherwise byte-identical',
                kernel_source_contract=source,feasibility_receipt_sha256=f.FEASIBILITY_SHA,
                reviewed_capture_dependencies={name:sha(OLD/name) for name in f.COPIES},required_numerics=f.NUMERICS,
                timing=f.TIMING,events=f.EVENTS,bounds=f.BOUNDS,program_ID_axes=f.AXES,
                parent_deltas='Future bundle/schema/inventory and intentionally invalid UNSEALED pins only; guardian-supported glm53-fp8-scale namespace and all lifecycle functions unchanged',
                launch_deltas='Original16 arguments unchanged; actual legacy[N/2,routes] grid retained in baseline, transposed to[routes,N/2] only for the candidate. Both BN2 fullN metadata.shared128 required.',
                limits=['CPU CLI bridge and gate tests use fake fleet/tensors/comparison rows, explicitly marked CPU-only; no native evidence',
                        'Hardware workgroup order, cache effect, performance, model quality and physical roofline remain unmeasured',
                        'All16 timing groups retain every raw AB/BA/AA/empty/first/four sample without subtraction',
                        'No sorting, route permutation, additional kernel, installed patch or default changes'])

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=pathlib.Path,required=True);args=parser.parse_args();report=audit()
    with args.out.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=report['status'],sha256=sha(args.out),unchanged_functions=len(report['unchanged_functions']))))
if __name__=='__main__':main()
