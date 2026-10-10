#!/usr/bin/env python3
"""Run only the 52 bound frozen CPU tests; never invokes the fleet parent."""
import argparse, ast, hashlib, json, os, re, subprocess, sys
from pathlib import Path
sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F=G/'prefill/codex/fp8-route-transpose-graph-fixture-v1'
SUITES={'test-transpose.py':16,'test-parent-guardian.py':18,'test-graph.py':11,'test-native.py':7}
RELOCATION={'FEASIBILITY':'transpose-feasibility.json','TRANSPOSED':'transposed.py','CONTRACT':'transpose-contract.py'}
RUNNER=r'''
import hashlib,importlib.abc,runpy,sys,unittest
from pathlib import Path
sys.dont_write_bytecode=True
class NoDeviceImports(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in ('torch','triton'):raise RuntimeError('Real device module import forbidden in CPU qualification')
sys.meta_path.insert(0,NoDeviceImports())
path=Path(sys.argv[1]);relocate=sys.argv[2]=='transpose'
namespace=runpy.run_path(str(path),run_name='frozen_cpu_test_import')
if relocate:
 module=namespace['f']
 for key,name,pin_key in [('FEASIBILITY','transpose-feasibility.json','FEASIBILITY_SHA'),('TRANSPOSED','transposed.py','TRANSPOSED_SHA'),('CONTRACT','transpose-contract.py','CONTRACT_SHA')]:
  flat=path.parent/name
  assert hashlib.sha256(flat.read_bytes()).hexdigest()==getattr(module,pin_key)
  setattr(module,key,flat)
suite=unittest.TestSuite()
for obj in namespace.values():
 if isinstance(obj,type) and issubclass(obj,unittest.TestCase):suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(obj))
result=unittest.TextTestRunner(verbosity=2).run(suite)
assert 'torch' not in sys.modules and 'triton' not in sys.modules,'Device module remains imported'
raise SystemExit(0 if result.wasSuccessful() else 1)
'''

def need(value,message):
    if not value:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def clean(path):
    path=Path(path)
    need(path.is_absolute() and '..' not in path.parts,'Absolute nontraversing path required')
    need(not any(p.is_symlink() for p in (path,*path.parents)),'Symlink path or ancestor refused')
    return path
def fresh(path):
    path=clean(path);need(not path.exists() and path.parent.is_dir(),'Fresh receipt under existing parent required')
    need(not any((p/'manifest.json').exists() for p in path.parents),'Receipt beneath frozen bundle refused')
    return path
def verify_inventory(directory,expected):
    clean(directory);need(re.fullmatch('[0-9a-f]{64}',expected) is not None,'Required manifest SHA256')
    need(sha(directory/'manifest.json')==expected,'Bound manifest mismatch')
    manifest=json.loads((directory/'manifest.json').read_text())
    need(set(manifest)=={'schema','status','runtime','helper_sha256','plan_sha256','files','no_live_actions'},'Exact manifest fields required')
    need(manifest['schema']=='GLM53_FP8_ROUTE_TRANSPOSE_CAPTURED_EVENTS_BUNDLE_V1' and manifest['status']=='FROZEN_CPU_PASS_GPU_NOT_RUN'
         and manifest['no_live_actions'] is True,'CPU-only transpose bundle required')
    need(manifest['runtime']=='/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20','Exact pinned runtime required')
    source=(directory/'parent-arm.py').read_text()
    fields=[n for n in ast.parse(source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_FILES' for t in n.targets)]
    need(len(fields)==1,'Exact parent inventory assignment')
    wanted=ast.literal_eval(fields[0].value)
    need(len(wanted)==23 and set(manifest['files'])==wanted,'Exact F23 inventory')
    need(not any(p.is_symlink() for p in directory.rglob('*')) and all(p.is_file() for p in directory.iterdir()),'Flat nonsymlink bundle required')
    need(set(p.name for p in directory.iterdir())==wanted|{'manifest.json'},'No unsealed bundle files allowed')
    for name,value in manifest['files'].items():
        need(re.fullmatch('[0-9a-f]{64}',value) is not None and sha(directory/name)==value,'Frozen source mismatch: '+name)
    need(manifest['helper_sha256']==sha(directory/'remote-helper.py') and manifest['plan_sha256']==sha(directory/'plan.json'),'Helper/plan identity')
    return manifest
def run_suite(name,count):
    result=subprocess.run([sys.executable,'-B','-c',RUNNER,str(F/name),'transpose' if name=='test-transpose.py' else 'plain'],
        capture_output=True,timeout=60,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','HIP_VISIBLE_DEVICES':'','ROCR_VISIBLE_DEVICES':'',
        'ROCP_TOOL_LIBRARIES':'','OMP_NUM_THREADS':'1'})
    raw=result.stdout+result.stderr
    passed=result.returncode==0 and re.findall(rb'Ran ([0-9]+) tests?',raw)==[str(count).encode()] and raw.rstrip().endswith(b'OK')
    return dict(tests=count,status='PASS' if passed else 'FAIL',returncode=result.returncode,source_sha256=sha(F/name),
                stdout_sha256=hashlib.sha256(result.stdout).hexdigest(),stderr_sha256=hashlib.sha256(result.stderr).hexdigest())
def exclusive(path,value):
    clean(path);fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:
        json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-sha256',required=True)
    parser.add_argument('--out',type=Path,default=G/'codex/fp8-route-transpose-root-frozen-cpu-v1.json')
    args=parser.parse_args();out=fresh(args.out)
    manifest=verify_inventory(F,args.manifest_sha256)
    suites={name:run_suite(name,count) for name,count in SUITES.items()}
    verify_inventory(F,args.manifest_sha256)  # Tests cannot mutate signed bytes or leave caches behind.
    passed=all(row['status']=='PASS' for row in suites.values())
    receipt=dict(status='PASS_52_ACTUAL_FROZEN_CPU_TESTS_NATIVE_UNTESTED' if passed else 'FAIL_FROZEN_CPU_QUALIFICATION',tests=sum(SUITES.values()),
        suites=suites,manifest_sha256=args.manifest_sha256,helper_sha256=manifest['helper_sha256'],plan_sha256=manifest['plan_sha256'],
        parent_sha256=sha(F/'parent-arm.py'),interpreter=dict(path=sys.executable,sha256=sha(sys.executable)),source_script_sha256=sha(__file__),
        CPU_runner_sha256=hashlib.sha256(RUNNER.encode()).hexdigest(),real_torch_triton_imports_forbidden=True,
        transpose_CPU_asset_relocation={key:dict(path=str(F/name),sha256=sha(F/name)) for key,name in RELOCATION.items()},
        relocation_scope='Only three prepare-only asset Path globals on the imported frozen CPU test helper; helper and test source bytes unchanged.',
        unsealed_bridge=dict(path=str(F/'test-parent-helper.py'),sha256=sha(F/'test-parent-helper.py'),reviewed_tests=4,
                             run_in_frozen_52=False,scope='Preserved review source; its repository layout contracts are not claimed as flat sealed tests.'),
        GPU_initialized=False,live_actions=False,native_bit_pass=False,performance_gain_claim=False)
    exclusive(out,receipt)
    print(json.dumps(dict(status=receipt['status'],tests=receipt['tests'],sha256=sha(out)),sort_keys=True))
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
