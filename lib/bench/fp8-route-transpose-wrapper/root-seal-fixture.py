#!/usr/bin/env python3
"""Root-owned fresh local preparation/sealing only; never launches the parent."""
import argparse, ast, hashlib, importlib.util, json, os, re, sys
from pathlib import Path
sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
W = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
F = G/'prefill/codex/fp8-route-transpose-graph-fixture-v1'
OLD = G/'prefill/codex/fp8-blockn-graph-fixture-v1'
OLD_SHA = 'e5847d6f71d858747a361aef90d31d93ff3c6e2f5b657d9787b2a4d3b35345a4'
RUNTIME = '/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20'
UNSEALED = 'UNSEALED_ROUTE_TRANSPOSE_DRAFT_NO_LIVE_RUN'
HELPER = 'lib/bench/glm53-fp8-route-transpose-graph.py'
PARENT = 'lib/bench/fp8-route-transpose-wrapper/parent-arm.py'
SOURCE_PAIRS = {
    'lib/bench/test-glm53-fp8-route-transpose-graph.py':'test-transpose.py',
    'lib/bench/fp8-route-transpose-wrapper/test-parent-helper.py':'test-parent-helper.py',
    'lib/bench/fp8-route-transpose-wrapper/remote-guardian.py':'remote-guardian.py',
    'lib/bench/fp8-route-transpose-wrapper/source-reuse-audit.py':'source-reuse-audit.py',
    'lib/bench/results/glm53-fp8-route-transpose-draft-source.json':'source-review.json',
    'lib/bench/results/glm53-fp8-route-transpose-draft-qualification.json':'qualification-cpu.json',
}
SOURCE_PINS = {
    HELPER:'fd71f836b3e495ffa38dc26f05215c716f745c04d2d5dd2149afc6ecc46d3079',
    PARENT:'469ad8b922c85bd7dc7cb293a94477061f7c0f44ef5a4f35a0a9d3cbc94f4600',
    'lib/bench/test-glm53-fp8-route-transpose-graph.py':'15d8c078af22cf24685081e44db6640f092ab9265dc0a3e4d017b2474fde7428',
    'lib/bench/fp8-route-transpose-wrapper/test-parent-helper.py':'6bdfea21327e182cc9f96adbda3bfb71d839a0e8dbe36930f5043eb309d7cc90',
    'lib/bench/fp8-route-transpose-wrapper/remote-guardian.py':'32872f826e66de80ab8aa8bb41e6c6e279f14861614b2c174dc81eabbfa46fb5',
    'lib/bench/fp8-route-transpose-wrapper/source-reuse-audit.py':'47b4b8f29d6901dcb0e260c64528e65a18e89e4c8d079d5937fbced220bb1d8b',
    'lib/bench/results/glm53-fp8-route-transpose-draft-source.json':'42d13fafea09778289705dc7490e9d29bbd81e04269607ab521f7c9c7b23c7fd',
    'lib/bench/results/glm53-fp8-route-transpose-draft-qualification.json':'0f0c5b4bf6ffccf182241f85b1ac9393c7fa5bd9161991e71bcdb4ed1d89f74b',
    'lib/bench/experiments/glm53-fp8-route-transposed-kernel.py':'a42ebc3543404d6c5f240791722bf474da3d3762d999dbba2e1e068ae2ed9258',
    'lib/bench/experiments/glm53-fp8-route-transpose-contract.py':'44b231a2ffa5382d8f6280acb9883d28a5da7febe7ab5248e7a90c23a06c4ae2',
    'lib/bench/results/glm53-fp8-route-transpose-offline-feasibility.json':'848f8e2f3b6121d8cefbdfe00adb42f331c4e6b89d997630af5a395382141342',
}
REVIEWS = {
    'fp8-route-transpose-offline-root-review-v1.json':'02d52a0c69ba7af6c717a48c1adec1b650f2224e347c98c7dac353d6ea4a3c04',
    'fp8-route-transpose-independent-review-v1.json':'11dbd5defc68a79032fa8ca2bd9336836df71d5e7240b23682368c3b58ff48ad',
    'fp8-route-transpose-vk-independent-draft-v1.json':'ce57e3d71b43f33e311e6e8feccb6889b628559a6b9e6add224fdb0237cd114a',
    'fp8-route-transpose-root-source-repro-v1.json':'42d13fafea09778289705dc7490e9d29bbd81e04269607ab521f7c9c7b23c7fd',
}
OLD_TESTS = {'test-parent-guardian.py','pinned-torch-order-test-source.py','test-native.py','test-graph.py'}

def need(value, message):
    if not value: raise ValueError(message)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def clean(path):
    path = Path(path)
    need(path.is_absolute() and '..' not in path.parts, 'Absolute nontraversing path required')
    need(not any(p.is_symlink() for p in (path,*path.parents)), 'Symlink path or ancestor refused')
    return path
def pin(path, expected):
    path=clean(path)
    need(re.fullmatch('[0-9a-f]{64}',expected) is not None, 'Required SHA256 pin')
    need(path.is_file() and sha(path)==expected, 'Pinned input mismatch: '+path.name)
    return {'path':str(path),'sha256':expected}
def fresh(path):
    path=clean(path);need(not path.exists() and path.parent.is_dir(), 'Fresh target under existing parent required')
    need(not any((p/'manifest.json').exists() for p in path.parents), 'Target under sealed origin refused')
    return path
def exclusive(path, value):
    clean(path)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:
        stream.write(value);stream.flush();os.fsync(stream.fileno())
def assigned(source, name):
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)]
    need(len(nodes)==1,'Single source assignment required: '+name)
    return ast.literal_eval(nodes[0].value)
def seal_parent(source, helper_pin, plan_pin):
    for key,value in [('HELPER_SHA',helper_pin),('PLAN_SHA',plan_pin)]:
        need(re.fullmatch('[0-9a-f]{64}',value) is not None,'Fixed SHA256 required')
        before=key+"='"+UNSEALED+"'"
        need(source.count(before)==1,'Exactly one unsealed substitution: '+key)
        source=source.replace(before,key+"='"+value+"'")
    return source
def partition(helper, parent_source):
    prepared=set(helper.MODULES)|{'remote-helper.py','plan.json','cpu.json'}
    copied=set(SOURCE_PAIRS.values())
    wanted=assigned(parent_source,'FROZEN_FILES')
    need(len(prepared)==12 and len(OLD_TESTS)==4 and len(copied)==6 and len(wanted)==23,'Exact F23 partition counts')
    pieces=[prepared,OLD_TESTS,copied,{'parent-arm.py'}]
    need(sum(map(len,pieces))==len(set.union(*pieces)) and set.union(*pieces)==wanted,'Exact disjoint F23 parent inventory')
    return wanted,prepared
def inventory(directory):
    need(not any(p.is_symlink() for p in directory.rglob('*')),'Bundle symlink refused')
    need(all(p.is_file() for p in directory.iterdir()),'Flat source-only bundle required')
    return {p.name:sha(p) for p in directory.iterdir()}
def load(path):
    spec=importlib.util.spec_from_file_location('root_prepare_transpose_source',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft-review',type=Path,required=True)
    parser.add_argument('--draft-review-sha256',required=True)
    args=parser.parse_args()
    fresh(F)  # Refuse a previous partial preparation, target symlink or ancestor before writes.
    reviews={name:pin(G/'codex'/name,value) for name,value in REVIEWS.items()}
    reviews['root_draft_review']=pin(args.draft_review,args.draft_review_sha256)
    for name,value in SOURCE_PINS.items():pin(W/name,value)
    pin(OLD/'manifest.json',OLD_SHA)
    origin=json.loads((OLD/'manifest.json').read_text())
    need(inventory(OLD)==dict(origin['files'],**{'manifest.json':OLD_SHA}),'Exact reviewed BN origin inventory')
    need(len(origin['files'])==21,'Reviewed BN21 origin required')
    parent_source=(W/PARENT).read_text();helper=load(W/HELPER)
    wanted,prepared=partition(helper,parent_source)
    need(assigned(parent_source,'HELPER_SHA')==UNSEALED and assigned(parent_source,'PLAN_SHA')==UNSEALED,'Unsealed parent source required')
    qualification=json.loads((W/'lib/bench/results/glm53-fp8-route-transpose-draft-qualification.json').read_text())
    need(qualification['status']=='PASS20_ACTUAL_SOURCE_CPU_CONTRACT_TESTS_NATIVE_UNTESTED' and qualification['tests']==20,'Actual source CPU review required')
    plan=helper.prepare(F)  # This is the only prepare invocation, executed by root after review.
    need(set(inventory(F))==prepared,'Exact prepared12 source inventory')
    for name in sorted(OLD_TESTS):exclusive(F/name,(OLD/name).read_text())
    for before,after in SOURCE_PAIRS.items():exclusive(F/after,(W/before).read_text())
    for name in OLD_TESTS:need(sha(F/name)==origin['files'][name],'Copied inherited byte identity: '+name)
    for before,after in SOURCE_PAIRS.items():need(sha(F/after)==sha(W/before),'Copied reviewed byte identity: '+after)
    text=seal_parent(parent_source,sha(F/'remote-helper.py'),sha(F/'plan.json'))
    exclusive(F/'parent-arm.py',text)
    actual=inventory(F);need(set(actual)==wanted and len(actual)==23,'Exact23 final source inventory')
    need(plan==json.loads((F/'plan.json').read_text()),'Prepared plan identity')
    manifest=dict(schema='GLM53_FP8_ROUTE_TRANSPOSE_CAPTURED_EVENTS_BUNDLE_V1',status='FROZEN_CPU_PASS_GPU_NOT_RUN',runtime=RUNTIME,
                  helper_sha256=sha(F/'remote-helper.py'),plan_sha256=sha(F/'plan.json'),files=actual,no_live_actions=True)
    exclusive(F/'manifest.json',json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(status='SEALED_SOURCE_CPU_REVIEW_PASS_52_FROZEN_REPLAY_PENDING',files=23,
          manifest_sha256=sha(F/'manifest.json'),plan_sha256=sha(F/'plan.json'),helper_sha256=sha(F/'remote-helper.py'),
          parent_sha256=sha(F/'parent-arm.py'),reviews=reviews,source_script_sha256=sha(__file__),GPU_initialized=False,live_actions=False),sort_keys=True))
if __name__=='__main__':main()
