#!/usr/bin/env python3
"""Local plan by default. Root stages only the pinned v3 library closure under EX."""
import argparse,hashlib,importlib.util,json,os,re,signal,sys
from pathlib import Path
sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE=G/'codex/kda-runtime-stage-v1.py'
BASE_SHA='125f1234de86b2860dcf9e5f85001f49af11a24de3aee47918c849baf1a00cfa'
OPS=G/'codex/glm53-startup-ops-v1.py'
OPS_SHA='dac6077f8197146cc8562ab750f6795d335f0fafaff7056fa96b0a3ae77a32a0'
HEALTH=G/'prefill/codex/fp8-route-transpose-graph-fixture-v1/parent-arm.py'
HEALTH_SHA='82703f4fc8cd541f39b740bdbddbf5576a303f72209f664d0e3f0e6473c45803'
F=G/'codex/msar-tcp-bootstrap-arm-v3'
MANIFEST='59b0dd8772a5fc4153e196fa2b8ebf837b4765e688810b991090cce12ddfc04c'
COMPILE=G/'codex/msar-tcp-bootstrap-patched-offline-build-v1/compile-receipt.json'
COMPILE_SHA='51fe17d867ee5362784425a1b7e87e07cbf07465e95b52a785f3767f42e38310'
PYTHON='/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
LABEL='codex-msar-bootstrap-library-stage-v3'
HOSTS=('strix-1','strix-2','strix-3','strix-4')
IDLE_KEYS=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens',
 'num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
REMOTE=r'''
import hashlib,json
from pathlib import Path
checks={p:Path(p).exists() for p in plan['required_dependency_paths']}
library=Path(plan['library_file'])
match=library.is_file() and hashlib.sha256(library.read_bytes()).hexdigest()==plan['library_sha256']
python=Path(plan['python'])
python_match=python.is_file() and hashlib.sha256(python.read_bytes()).hexdigest()==plan['python_sha256']
print(json.dumps({'schema':'GLM53_MSAR_LIBRARY_STAGE_VERIFY_V1','library':plan['library_file'],
 'library_hash_match':match,'required_dependencies':checks,'python_hash_match':python_match,
 'GPU_or_RDMA_initialization':False,'serving_mutations':False},sort_keys=True))
'''
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def plan(require_frozen=False):
 assert sha(BASE)==BASE_SHA and sha(OPS)==OPS_SHA and sha(HEALTH)==HEALTH_SHA and sha(COMPILE)==COMPILE_SHA
 c=read(COMPILE);p=c['library_build_profile'];library=Path(c['library'])
 assert c['status']=='PASS_CPU_COMPILE_ONLY' and c['generated_outputs_executed'] is False
 assert sha(library)==c['library_sha256']==p['library_sha256']
 assert sha(p['derivation'])==p['derivation_sha256'] and all(sha(n)==v for n,v in p['patches'].items())
 executable=COMPILE.parent/'tcp-bootstrap';assert sha(executable)==c['outputs']['tcp-bootstrap']
 dependencies={v.decode() for v in re.findall(rb'/nix/store/[a-z0-9]{32}-[^/\x00\s:]+',executable.read_bytes())}
 assert str(library.parent.parent) in dependencies and len(dependencies)==5
 ready=(F/'manifest.json').exists()
 if ready:
  assert sha(F/'manifest.json')==MANIFEST
  m=read(F/'manifest.json');assert m['schema']=='GLM53_MSAR_TCP_BOOTSTRAP_FROZEN_V3' and len(m['files'])==12
  assert {str(n.relative_to(F))for n in F.rglob('*')if n.is_file()}==set(m['files'])|{'manifest.json'}
  assert all(sha(F/n)==pin for n,pin in m['files'].items())
  assert all(m['files'][n]==pin for n,pin in c['sources'].items())
  assert read(F/'library-profile.json')==p
  assert m['external_pins']=={str(OPS):OPS_SHA,str(COMPILE):COMPILE_SHA,
   str(executable):c['outputs']['tcp-bootstrap'],str(library):c['library_sha256'],p['derivation']:p['derivation_sha256']}
 assert ready or not require_frozen,'FROZEN_V3_REQUIRED_BEFORE_STAGE'
 assert not (G/'runs'/LABEL).exists() and not (G/'runs'/LABEL).is_symlink()
 return {'schema':'GLM53_MSAR_LIBRARY_STAGE_PLAN_V3','status':'LOCAL_PLAN_ONLY',
  'source_sha256':sha(__file__),'base_helper_sha256':BASE_SHA,'ops_sha256':OPS_SHA,'health_sha256':HEALTH_SHA,
  'bootstrap_manifest_sha256':MANIFEST,'bootstrap_frozen_ready':ready,'compile_receipt_sha256':COMPILE_SHA,
  'library_store_path':str(library.parent.parent),'library_file':str(library),'library_sha256':c['library_sha256'],
  'required_dependency_paths':sorted(dependencies),'python':PYTHON,'python_sha256':sha(PYTHON),
  'rank_hosts':list(HOSTS),'label':LABEL,'copy_bound_per_host_seconds':120,'whole_root_outer_bound_seconds':1000,
  'lease_or_child_opened':False,'serving_mutations':False,'GPU_or_RDMA_initialization':False}

def verified(row,p):
 assert type(row)is dict and set(row)=={'schema','library','library_hash_match','required_dependencies',
  'python_hash_match','GPU_or_RDMA_initialization','serving_mutations'}
 assert row['schema']=='GLM53_MSAR_LIBRARY_STAGE_VERIFY_V1' and row['library']==p['library_file']
 assert row['library_hash_match'] is True and row['python_hash_match'] is True
 assert row['GPU_or_RDMA_initialization'] is False and row['serving_mutations'] is False
 assert type(row['required_dependencies'])is dict and set(row['required_dependencies'])==set(p['required_dependency_paths'])
 assert all(v is True for v in row['required_dependencies'].values())
 return row

def strict_idle(path):
 rows=read(path)['loads'];assert type(rows)is list and rows
 for row in rows:assert all(type(row[k])is int and row[k]==0 for k in IDLE_KEYS)

def run():
 p=plan(require_frozen=True)
 assert os.getpid()==os.getpgrp()==os.getsid(0),'DEDICATED_ROOT_STAGE_PROCESS_REQUIRED'
 ops=load('stage_ops',OPS);health=load('stage_health',HEALTH)
 P=load('stage_v3_snapshot_contract',F/'bootstrap-parent-v3.py')
 op=ops.Ops(LABEL,exclusive=True);failures=[];before={};after={};confirmed={};closure=None
 def fail(phase,e,host=None):
  failures.append({'phase':phase,'host':host,'type':type(e).__name__,'error_sha256':hashlib.sha256(str(e).encode()).hexdigest()})
 def cancelled(*_):raise InterruptedError('MSAR_LIBRARY_STAGE_INTERRUPTED')
 saved={s:signal.signal(s,cancelled)for s in (signal.SIGTERM,signal.SIGINT)}
 try:
  ops.S.durable(op.out/'source-plan.json',p)
  health.idle(op.out/'idle-before.json');strict_idle(op.out/'idle-before.json')
  for host in HOSTS:
   rows=op.remote(host,health.SNAPSHOT,'before',20,True);assert len(rows)==1
   before[host]=P.snapshot_row(rows[0])
  ops.S.durable(op.out/'before.json',before)
  for host in HOSTS:
   op.run(['nix','copy','--to','ssh://root@'+host,p['library_store_path']],'copy-library-'+host,120)
   rows=op.remote(host,'plan='+repr(p)+'\n'+REMOTE,'verify-library',20,True);assert len(rows)==1
   confirmed[host]=verified(rows[0],p)
   ops.S.durable(op.out/('library-verified-'+host+'.json'),confirmed[host])
 except BaseException as e:fail('stage',e)
 finally:
  for sig in saved:signal.signal(sig,signal.SIG_IGN)
  for host in HOSTS:
   try:
    rows=op.remote(host,health.SNAPSHOT,'after',20,True);assert len(rows)==1
    after[host]=P.snapshot_row(rows[0])
   except BaseException as e:fail('after',e,host)
  try:
   assert set(before)==set(after)==set(HOSTS) and after==before,'PRODUCTION_IDENTITY_CHANGED'
  except BaseException as e:fail('health-identity',e)
  try:health.idle(op.out/'idle-after.json');strict_idle(op.out/'idle-after.json')
  except BaseException as e:fail('health-idle',e)
  try:ops.S.durable(op.out/'after.json',after)
  except BaseException as e:fail('save-after',e)
  try:
   assert sha(__file__)==p['source_sha256'] and sha(OPS)==OPS_SHA and sha(HEALTH)==HEALTH_SHA
   assert sha(COMPILE)==COMPILE_SHA and sha(F/'manifest.json')==MANIFEST
  except BaseException as e:fail('source-after',e)
  try:
   op.close();closure=read(op.out/'owned-zero.json');ops.h.zero(closure['cleanup'])
   initial_lease=read(op.out/'lease-acquired.json')
   for value in (initial_lease,closure['lease']):
    assert value['same_open_description_EX'] is True and value['separate_shared_and_exclusive_opens_blocked'] is True
    assert all(type(value[k])is int and value[k]>0 for k in ('inherited_fd','device','inode'))
   assert all(initial_lease[k]==closure['lease'][k]for k in ('inherited_fd','device','inode'))
   owners={n.name.removesuffix('-owner.json')for n in op.owned.glob('*-owner.json')}
   certs={n.name.removesuffix('-cleanup.json')for n in op.owned.glob('*-cleanup.json')}
   assert owners and owners==certs
   for name in owners:ops.h.zero(read(op.owned/(name+'-cleanup.json')))
   try:os.fstat(op.fd)
   except OSError:pass
   else:raise AssertionError('EX_DESCRIPTION_NOT_CLOSED')
  except BaseException as e:fail('owned-close',e)
  finally:
   for sig,handler in saved.items():signal.signal(sig,handler)
 result={'schema':'GLM53_MSAR_LIBRARY_STAGE_RESULT_V3',
  'status':'PINNED_MSAR_LIBRARY_STAGED'if not failures and set(confirmed)==set(HOSTS) and closure else'FAILED_MSAR_LIBRARY_STAGE',
  'library_store_path':p['library_store_path'],'library_sha256':p['library_sha256'],'verified_hosts':confirmed,
  'bootstrap_manifest_sha256':MANIFEST,'failures':failures,'same_four_production_identities':bool(before) and before==after,
  'owned_closure':closure,'changes_to_serving':False,'GPU_or_RDMA_initialization':False}
 ops.S.durable(op.out/'result.json',result)
 print(json.dumps({'status':result['status'],'failures':failures,'library_store_path':p['library_store_path']},sort_keys=True))
 return int(result['status']!='PINNED_MSAR_LIBRARY_STAGED')
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');a=ap.parse_args()
 if a.run:raise SystemExit(run())
 print(json.dumps(plan(),sort_keys=True,indent=2))
