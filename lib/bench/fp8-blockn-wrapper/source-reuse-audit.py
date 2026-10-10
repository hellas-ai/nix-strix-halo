#!/usr/bin/env python3
"""Audit the unsealed BLOCK_N draft's source reuse; no Torch/device/fleet calls."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
HERE=Path(__file__).parent
HELPER=HERE.parent/'glm53-fp8-blockn-graph.py'
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
OLD=G/'prefill/codex/fp8-kg-graph-fixture-v2'
OLD_SHA='b38af5fc33a5112da31b936bd6e6141805c0c39c1c7c989d2b0cb4fa4a3239ff'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def need(condition,message):
    if not condition:raise ValueError(message)

def segment(path,name):
    text=path.read_text();nodes=[n for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name]
    need(len(nodes)==1,'Missing/duplicated source function '+name)
    return ast.get_source_segment(text,nodes[0])

def audit():
    need(sha(OLD/'manifest.json')==OLD_SHA,'Origin manifest changed')
    for name,pin in json.loads((OLD/'manifest.json').read_text())['files'].items():need(sha(OLD/name)==pin,'Origin source changed')
    functions={}
    parent_names=['BoundedLog','BoundedWriter','local_ownership','run_owned','run','lock_attested','idle','wait_idle','snapshot','chat42','stage_manifest','main']
    for name in parent_names:
        text=segment(HERE/'parent-arm.py',name);need(text==segment(OLD/'parent-arm.py',name),'Changed parent lifecycle '+name)
        functions['parent-arm.py:'+name]=hashlib.sha256(text.encode()).hexdigest()
    need(segment(HERE/'parent-arm.py','verify_manifest')==segment(OLD/'parent-arm.py','verify_manifest').replace('GLM53_FP8_KG_CAPTURED_EVENTS_BUNDLE_V1','GLM53_FP8_BLOCK_N_CAPTURED_EVENTS_BUNDLE_V1'),'Unexpected manifest-verifier change')
    need(sha(HERE/'remote-guardian.py')==sha(OLD/'remote-guardian.py'),'Changed guardian bytes')
    helper_names=['sha','plain_path','fresh_json','run_outputs','atom','load','main']
    for name in helper_names:
        text=segment(HELPER,name);need(text==segment(OLD/'remote-helper.py',name),'Changed reused helper boundary '+name)
        functions['remote-helper.py:'+name]=hashlib.sha256(text.encode()).hexdigest()
    text=segment(HELPER,'direct_checks')
    need(text==segment(OLD/'remote-helper.py','direct_checks').replace('KG=[16,8],n=n,k=k','KG=[16,16],BLOCK_N=[2,4],n=n,k=k'),'Changed retained full-K numerical implementation')
    native_sources={name:sha(OLD/name) for name in ('native-v5-helper.py','native-v5-plan.json','graph-v1-helper.py','graph-v1-plan.json','baseline.py','candidate.py')}
    spec=importlib.util.spec_from_file_location('blockn_source_draft',HELPER);f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
    need(f.NUMERICS==dict(original_cases=47,full32_group_scale_cases=32,direct_k4096_cases=12,full_gate_up_geometry_cases=4,total_cases=95,gather=False,KG=[16,16],BLOCK_N=[2,4],policy='Exact non-NaN bits AND NaN positions/sign/payload; no tolerance before timing'),'Changed numerical plan')
    need(f.TIMING['rows']==[1,2,4,8] and f.TIMING['patterns']==['uniform64','shared8'] and f.TIMING['cache_modes']==['warm','flushed256MiB'],'Changed captured geometry')
    need(f.TIMING==json.loads((OLD/'plan.json').read_text())['timing'],'Changed original16 timing groups/control counts')
    need(f.EVENTS==json.loads((OLD/'plan.json').read_text())['events'],'Changed event support protocol')
    need(f.BOUNDS==json.loads((OLD/'plan.json').read_text())['bounds'],'Changed ownership/memory/deadline bounds')
    source=HELPER.read_text();need("native.load(bundle/'baseline.py'" in source and "native.load(bundle/'candidate.py'" not in source,'Changed executed kernel source')
    need(source.index('require_exactness(report);')<source.index('graph.graph_timings('),'Timing precedes exactness')
    need(source.index("report['actual_dispatches']=dispatch_receipts(modules)")<source.index('graph.graph_timings('),'Timing precedes dispatch checks')
    parent=(HERE/'parent-arm.py').read_text();need(parent.count('UNSEALED_BLOCK_N_DRAFT_NO_LIVE_RUN')==2,'Draft parent must refuse unsealed execution')
    triton=Path('/nix/store/78y0gd6mgfzi329mpqjm85j6qdawdal7-python3.13-therock-python-wheels-gfx1151-10.0.0/lib/python3.13/site-packages/triton')
    launch_sources={str(triton/name):sha(triton/name) for name in ('runtime/jit.py','compiler/compiler.py','backends/amd/compiler.py','backends/amd/driver.c','backends/amd/driver.py')}
    return dict(schema='GLM53_FP8_BLOCK_N_UNSEALED_SOURCE_REUSE_V1',status='SOURCE_REUSE_PASS_NATIVE_UNTESTED_UNSEALED',live_actions=False,GPU_initialized=False,
        source_files={str(p.relative_to(HERE.parent)):sha(p) for p in (HELPER,HERE/'parent-arm.py',HERE/'remote-guardian.py',HERE/'test-parent-helper.py',HERE.parent/'test-glm53-fp8-blockn-graph.py',Path(__file__))},
        origin_manifest_sha256=OLD_SHA,unchanged_functions=functions,unchanged_guardian_sha256=sha(HERE/'remote-guardian.py'),
        numerical_capture_dependencies_from_reviewed_origin=native_sources,retained_fullK_function_changes='Only report lane labels KG[16,16]/BLOCK_N[2,4]; numerical implementation is byte-identical after this annotation substitution',
        draft_parent_deltas=['Future bundle path, intentionally non-hash UNSEALED helper/plan pins, schema and planned inventory only','Supported /tmp/glm53-fp8-scale- namespace and main/lifecycle/staging code remain exact'],
        helper_deltas=['Same original source; launch argument13 BLOCK_N2→4 and grid N/2→N/4 only; KG16 retained',
            'Record actual returned compiled metadata.shared; reject fullN1024/K4096 metadata other than128/256 before timing',
            'Host submission/capture-time counters explicitly exclude per-replay GPU execution counts',
            'Original91 cases preserved; fourM4/M8 fullgate/up cases add known outputs,128-row scale-index/group-order negatives and repeated wrong-index diagnostics',
            'Require95 exact identities, non-NaN bits, NaN positions/payloads, canaries, changed-input graph controls and all negatives before unchanged graph timer',
            'Preparation returns detached plan data; verifier contracts cannot be altered through returned mutable aliases'],
        pinned_JIT_AMD_launcher_sources=launch_sources,compiled_shared_memory_provenance='JIT.run passes kernel.packed_metadata; HIPBackend.pack_metadata uses metadata.shared; AMD driver forwards shared_memory to HIP. Adapter does not override allocation.',
        required_numerics=f.NUMERICS,timing=f.TIMING,events=f.EVENTS,bounds=f.BOUNDS,feasibility_receipt_sha256=f.FEASIBILITY_SHA,
        limits=['No live or sealed fixture created by this audit','CPU CLI bridge uses fake fleet/tensor work and comparison rows; it proves contracts, not native arithmetic',
            'Native bit checks remain mandatory: DPP/permlanex16/readlane31/LDS/barrier structure is not a full symbolic lane/address proof',
            'Raw captured intervals retain graph/event/device scheduling and AA/empty/four-launch controls; no subtraction',
            '256MiB pressure does not prove DRAM-cold traffic or physical roofline; no model, official routing-frequency, fleet-exclusivity or performance claim'])

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    report=audit()
    with args.out.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=report['status'],sha256=sha(args.out),unchanged_functions=len(report['unchanged_functions']))))
if __name__=='__main__':main()
