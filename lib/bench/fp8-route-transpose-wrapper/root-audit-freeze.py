#!/usr/bin/env python3
"""Independent local saved-byte F23 freeze audit; never runs kernels or the fleet parent."""
import argparse, ast, hashlib, importlib.util, json, os, re, sys
from pathlib import Path
sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
W=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
F=G/'prefill/codex/fp8-route-transpose-graph-fixture-v1'
OLD=G/'prefill/codex/fp8-blockn-graph-fixture-v1'
OLD_SHA='e5847d6f71d858747a361aef90d31d93ff3c6e2f5b657d9787b2a4d3b35345a4'
UNSEALED='UNSEALED_ROUTE_TRANSPOSE_DRAFT_NO_LIVE_RUN'
SOURCE_PAIRS={
    'lib/bench/glm53-fp8-route-transpose-graph.py':'remote-helper.py',
    'lib/bench/test-glm53-fp8-route-transpose-graph.py':'test-transpose.py',
    'lib/bench/fp8-route-transpose-wrapper/test-parent-helper.py':'test-parent-helper.py',
    'lib/bench/fp8-route-transpose-wrapper/remote-guardian.py':'remote-guardian.py',
    'lib/bench/fp8-route-transpose-wrapper/source-reuse-audit.py':'source-reuse-audit.py',
    'lib/bench/results/glm53-fp8-route-transpose-draft-source.json':'source-review.json',
    'lib/bench/results/glm53-fp8-route-transpose-draft-qualification.json':'qualification-cpu.json',
    'lib/bench/experiments/glm53-fp8-route-transposed-kernel.py':'transposed.py',
    'lib/bench/experiments/glm53-fp8-route-transpose-contract.py':'transpose-contract.py',
    'lib/bench/results/glm53-fp8-route-transpose-offline-feasibility.json':'transpose-feasibility.json',
}
REVIEWS={
    'fp8-route-transpose-offline-root-review-v1.json':'02d52a0c69ba7af6c717a48c1adec1b650f2224e347c98c7dac353d6ea4a3c04',
    'fp8-route-transpose-independent-review-v1.json':'11dbd5defc68a79032fa8ca2bd9336836df71d5e7240b23682368c3b58ff48ad',
    'fp8-route-transpose-vk-independent-draft-v1.json':'ce57e3d71b43f33e311e6e8feccb6889b628559a6b9e6add224fdb0237cd114a',
    'fp8-route-transpose-root-source-repro-v1.json':'42d13fafea09778289705dc7490e9d29bbd81e04269607ab521f7c9c7b23c7fd',
}
SUITES={'test-transpose.py':16,'test-parent-guardian.py':18,'test-graph.py':11,'test-native.py':7}

def need(value,message):
    if not value:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def clean(path):
    path=Path(path);need(path.is_absolute() and '..' not in path.parts,'Absolute nontraversing path required')
    need(not any(p.is_symlink() for p in (path,*path.parents)),'Symlink path or ancestor refused')
    return path
def pin(path,expected):
    path=clean(path);need(re.fullmatch('[0-9a-f]{64}',expected) is not None,'Required SHA256 pin')
    need(path.is_file() and sha(path)==expected,'Pinned input mismatch: '+path.name)
    return dict(path=str(path),sha256=expected)
def fresh(path):
    path=clean(path);need(not path.exists() and path.parent.is_dir(),'Fresh receipt under existing parent required')
    need(not any((p/'manifest.json').exists() for p in path.parents),'Receipt beneath frozen bundle refused')
    return path
def inventory(directory):
    clean(directory);need(not any(p.is_symlink() for p in directory.rglob('*')) and all(p.is_file() for p in directory.iterdir()),'Flat nonsymlink source bundle required')
    return {p.name:sha(p) for p in directory.iterdir()}
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj
def sealed_parent(source,helper_pin,plan_pin):
    for key,value in [('HELPER_SHA',helper_pin),('PLAN_SHA',plan_pin)]:
        need(re.fullmatch('[0-9a-f]{64}',value) is not None,'Fixed SHA256 required')
        before=key+"='"+UNSEALED+"'";need(source.count(before)==1,'Exactly two parent seal substitutions')
        source=source.replace(before,key+"='"+value+"'")
    return source
def exclusive(path,value):
    clean(path);fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-sha256',required=True)
    parser.add_argument('--cpu-receipt',type=Path,required=True)
    parser.add_argument('--cpu-receipt-sha256',required=True)
    parser.add_argument('--qualifier-script',type=Path,required=True)
    parser.add_argument('--draft-review',type=Path,required=True)
    parser.add_argument('--draft-review-sha256',required=True)
    parser.add_argument('--out',type=Path,default=G/'codex/fp8-route-transpose-root-freeze-review-v1.json')
    args=parser.parse_args();out=fresh(args.out)
    pin(F/'manifest.json',args.manifest_sha256);manifest=json.loads((F/'manifest.json').read_text())
    need(len(manifest['files'])==23 and inventory(F)==dict(manifest['files'],**{'manifest.json':args.manifest_sha256}),'Exact F23 recursive inventory and pins')
    reviews={name:pin(G/'codex'/name,value) for name,value in REVIEWS.items()}
    reviews['root_draft_review']=pin(args.draft_review,args.draft_review_sha256)
    parent=load('root_audit_sealed_transpose_parent',F/'parent-arm.py')
    helper=load('root_audit_sealed_transpose_helper',F/'remote-helper.py')
    need(parent.verify_manifest(F)==manifest,'Actual sealed parent verifier')
    plan=json.loads((F/'plan.json').read_text());helper.verify(plan,F)
    need(helper.cpu(plan,F)==json.loads((F/'cpu.json').read_text()),'Actual helper CPU receipt reproduced')
    need('torch' not in sys.modules and 'triton' not in sys.modules,'No device imports in freeze audit')
    source=(W/'lib/bench/fp8-route-transpose-wrapper/parent-arm.py').read_text()
    need(sha(W/'lib/bench/fp8-route-transpose-wrapper/parent-arm.py')=='469ad8b922c85bd7dc7cb293a94477061f7c0f44ef5a4f35a0a9d3cbc94f4600','Reviewed root parent source')
    need(sealed_parent(source,sha(F/'remote-helper.py'),sha(F/'plan.json'))==(F/'parent-arm.py').read_text(),'Parent only two hash substitutions')
    correspondence={}
    for before,after in SOURCE_PAIRS.items():
        need((W/before).read_bytes()==(F/after).read_bytes(),'Exact reviewed root source: '+after)
        correspondence[after]=dict(source=str(W/before),sha256=sha(F/after))
    pin(OLD/'manifest.json',OLD_SHA);old=json.loads((OLD/'manifest.json').read_text())
    need(inventory(OLD)==dict(old['files'],**{'manifest.json':OLD_SHA}),'Exact immutable BN origin pins')
    need(helper.ORIGIN_SHA==OLD_SHA,'Correct reviewed origin')
    inherited=set(helper.COPIES)|{'test-parent-guardian.py','pinned-torch-order-test-source.py','test-native.py','test-graph.py'}
    for name in inherited:
        need((OLD/name).read_bytes()==(F/name).read_bytes(),'Unchanged inherited file: '+name)
        correspondence[name]=dict(source=str(OLD/name),sha256=sha(F/name))
    cp=pin(args.cpu_receipt,args.cpu_receipt_sha256);cpu=json.loads(args.cpu_receipt.read_text())
    need(cpu['status']=='PASS_52_ACTUAL_FROZEN_CPU_TESTS_NATIVE_UNTESTED' and type(cpu['tests']) is int and cpu['tests']==52,'Actual52 frozen CPU suite required')
    need(set(cpu['suites'])==set(SUITES) and all(cpu['suites'][n]['tests']==count and type(cpu['suites'][n]['tests']) is int
         and cpu['suites'][n]['status']=='PASS' and cpu['suites'][n]['returncode']==0 and cpu['suites'][n]['source_sha256']==sha(F/n)
         for n,count in SUITES.items()),'Exactly16+18+11+7 bound test sources passed')
    for key,name in [('manifest_sha256','manifest.json'),('parent_sha256','parent-arm.py'),('helper_sha256','remote-helper.py'),('plan_sha256','plan.json')]:
        need(cpu[key]==sha(F/name),'Bound CPU receipt source: '+key)
    pin(args.qualifier_script,cpu['source_script_sha256'])
    qualifier=load('root_audit_qualifier_contract',args.qualifier_script)
    need(cpu['CPU_runner_sha256']==hashlib.sha256(qualifier.RUNNER.encode()).hexdigest(),'Exact CPU runner bytes')
    need(cpu['interpreter']==dict(path=sys.executable,sha256=sha(sys.executable)),'Exact CPU interpreter')
    relocation={key:dict(path=str(F/name),sha256=sha(F/name)) for key,name in {'FEASIBILITY':'transpose-feasibility.json','TRANSPOSED':'transposed.py','CONTRACT':'transpose-contract.py'}.items()}
    need(cpu['transpose_CPU_asset_relocation']==relocation and cpu['real_torch_triton_imports_forbidden'] is True,'Only three explicit CPU flat-asset paths')
    need(cpu['unsealed_bridge']==dict(path=str(F/'test-parent-helper.py'),sha256=sha(F/'test-parent-helper.py'),reviewed_tests=4,
         run_in_frozen_52=False,scope='Preserved review source; its repository layout contracts are not claimed as flat sealed tests.'),'Bridge excluded from frozen52')
    need(all(cpu[key] is False for key in ('GPU_initialized','live_actions','native_bit_pass','performance_gain_claim')),'CPU-only limits')
    api={row['path']:row['sha256'] for row in plan['API_sources']}
    need(len(api)==len(plan['API_sources']) and all(sha(path)==value for path,value in api.items()),'Exact installed API pins')
    need(inventory(F)==dict(manifest['files'],**{'manifest.json':args.manifest_sha256}),'Audit leaves source bundle unchanged')
    receipt=dict(status='ROOT_EXACT23_FILE_FREEZE_AND52_CPU_REVIEW_PASS_GPU_NOT_RUN',files=manifest['files'],manifest_sha256=args.manifest_sha256,
        parent_sealing_only=['HELPER_SHA','PLAN_SHA'],source_correspondence=correspondence,original_bundle_sha256=OLD_SHA,
        plan_sha256=sha(F/'plan.json'),helper_sha256=sha(F/'remote-helper.py'),CPU_receipt=dict(**cp,actual_frozen_tests=52),
        CPU_asset_relocation=relocation,unsealed_bridge_frozen_tests=False,reviews=reviews,API_sources=api,source_script_sha256=sha(__file__),
        GPU_initialized=False,live_actions=False,native_bit_pass=False,timing_or_model_gain_claim=False,
        checks=['Exact flat nonsymlink F23 inventory and all hashes','Actual sealed parent verifier and helper verify/cpu called; cpu.json reproduced',
                'Reviewed root worktree sources and parent only two hash substitutions','Immutable BN21 origin dependencies copied byte-identically',
                'Actual52 CPU methods:16 transpose +18 parent/guardian +11 graph +7 native; separate4 bridge review not counted',
                'Prepare-only CPU asset paths relocated to three bound flat copies; helper and test bytes unchanged',
                'Actual two-axis-only AST contract and full address bijection invoked by helper CPU check',
                'Native95 and actual dispatch metadata128 both lanes gate unchanged external graph timer',
                'No physical dispatch-order, cache-locality, bandwidth, model-quality or performance claim'])
    exclusive(out,receipt)
    print(json.dumps(dict(status=receipt['status'],sha256=sha(out)),sort_keys=True))
if __name__=='__main__':main()
