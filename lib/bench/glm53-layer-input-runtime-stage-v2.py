#!/usr/bin/env python3
"""Stage the built capture launcher closure; serving stays on its current runtime."""
import argparse,hashlib,importlib.util,json,os,re,signal,sys
from pathlib import Path
sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE=G/'codex/msar-bootstrap-library-stage-v3.py'
BASE_SHA='de6f9f53ddb4b83481b65b7b91d33645c20caa68e47535662a570681ffa1e4e5'
OPS=G/'codex/glm53-startup-ops-v1.py'
OPS_SHA='dac6077f8197146cc8562ab750f6795d335f0fafaff7056fa96b0a3ae77a32a0'
HEALTH=G/'prefill/codex/fp8-route-transpose-graph-fixture-v1/parent-arm.py'
HEALTH_SHA='82703f4fc8cd541f39b740bdbddbf5576a303f72209f664d0e3f0e6473c45803'
F=G/'codex/msar-tcp-bootstrap-arm-v3'
MANIFEST='59b0dd8772a5fc4153e196fa2b8ebf837b4765e688810b991090cce12ddfc04c'
COMPILE=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/results/glm53-layer-input-capture-build-v2.json')
COMPILE_SHA='68257e267cc3436e7bd8776ed5ab82335e5d42970d6f8f2c5098d158f3da7f58'
PYTHON='/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
LABEL='codex-glm53-layer-input-runtime-stage-v2'
HOSTS=('strix-1','strix-2','strix-3','strix-4')
IDLE_KEYS=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens',
 'num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
REMOTE=r"""
import hashlib,json
from pathlib import Path
checks={name:Path(name).is_file() and hashlib.sha256(Path(name).read_bytes()).hexdigest()==pin
        for name,pin in plan['file_pins'].items()}
print(json.dumps({'schema':'GLM53_LAYER_CAPTURE_STAGE_VERIFY_V2','files':checks,
 'GPU_or_RDMA_initialization':False,'serving_mutations':False},sort_keys=True))
"""
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def plan(require_frozen=False):
 assert sha(BASE)==BASE_SHA and sha(OPS)==OPS_SHA and sha(HEALTH)==HEALTH_SHA and sha(COMPILE)==COMPILE_SHA
 assert sha(F/'manifest.json')==MANIFEST
 m=read(F/'manifest.json');assert all(sha(F/n)==h for n,h in m['files'].items())
 c=read(COMPILE);assert c['schema']=='GLM53_LAYER_INPUT_CAPTURE_BUILD_V2'
 assert c['status']=='PASS_CPU_PACKAGE_BUILD_AND_SOURCE_PINS' and c['actual_build_exit']==0
 assert c['capture_enabled_by_default'] is False and c['fleet_staging_or_activation_performed'] is False
 assert sha(c['plan']['path'])==c['plan']['sha256'] and sha(c['patch']['path'])==c['patch']['sha256']
 runtime=Path(c['runtime']);launcher=Path(c['launcher']);site=runtime/'lib/python3.13/site-packages/sglang'
 pins={str(site/n):v for n,v in c['source_correspondence']['installed_source_pins'].items()}
 pins.update({str(site/n):v for n,v in c['topology_guard']['actual_installed_source_pins'].items()})
 for name in ('runtime_derivation','launcher_derivation','launcher_script','native_msar'):
  assert sha(c[name]['path'])==c[name]['sha256']
 pins[c['launcher_script']['path']]=c['launcher_script']['sha256']
 pins[c['native_msar']['path']]=c['native_msar']['sha256']
 pins['/nix/store/b61p3g78rkw9xyzgmcf53zbildc44gcc-mscclpp-gfx1151-0.9.0/lib/libmscclpp.so.0']='1766e76e9ceed8d7a2df97d8c1f8b5edd4d738b05951fe9d860dab25e8d49b30'
 pins[PYTHON]=sha(PYTHON)
 assert len(pins)==21 and all(sha(n)==v for n,v in pins.items())
 assert str(runtime) in Path(c['launcher_script']['path']).read_text()
 assert not (G/'runs'/LABEL).exists() and not (G/'runs'/LABEL).is_symlink()
 return {'schema':'GLM53_LAYER_CAPTURE_RUNTIME_STAGE_PLAN_V2','status':'LOCAL_PLAN_ONLY',
  'source_sha256':sha(__file__),'base_helper_sha256':BASE_SHA,'ops_sha256':OPS_SHA,'health_sha256':HEALTH_SHA,
  'bootstrap_manifest_sha256':MANIFEST,'compile_receipt_sha256':COMPILE_SHA,
  'copy_store_path':str(launcher),'runtime':str(runtime),'file_pins':pins,'label':LABEL,
  'rank_hosts':list(HOSTS),'copy_bound_per_host_seconds':120,'whole_root_outer_bound_seconds':1000,
  'lease_or_child_opened':False,'serving_mutations':False,'GPU_or_RDMA_initialization':False}

def verified(row,p):
 assert type(row)is dict and set(row)=={'schema','files','GPU_or_RDMA_initialization','serving_mutations'}
 assert row['schema']=='GLM53_LAYER_CAPTURE_STAGE_VERIFY_V2'
 assert row['GPU_or_RDMA_initialization'] is False and row['serving_mutations'] is False
 assert type(row['files'])is dict and set(row['files'])==set(p['file_pins'])
 assert all(v is True for v in row['files'].values())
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
 def cancelled(*_):raise InterruptedError('LAYER_CAPTURE_STAGE_INTERRUPTED')
 saved={s:signal.signal(s,cancelled)for s in (signal.SIGTERM,signal.SIGINT)}
 try:
  ops.S.durable(op.out/'source-plan.json',p)
  health.idle(op.out/'idle-before.json');strict_idle(op.out/'idle-before.json')
  for host in HOSTS:
   rows=op.remote(host,health.SNAPSHOT,'before',20,True);assert len(rows)==1
   before[host]=P.snapshot_row(rows[0])
  ops.S.durable(op.out/'before.json',before)
  for host in HOSTS:
   op.run(['nix','copy','--to','ssh://root@'+host,p['copy_store_path']],'copy-runtime-'+host,120)
   rows=op.remote(host,'plan='+repr(p)+'\n'+REMOTE,'verify-runtime',20,True);assert len(rows)==1
   confirmed[host]=verified(rows[0],p)
   ops.S.durable(op.out/('runtime-verified-'+host+'.json'),confirmed[host])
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
 result={'schema':'GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V2',
  'status':'PINNED_LAYER_CAPTURE_RUNTIME_STAGED'if not failures and set(confirmed)==set(HOSTS) and closure else'FAILED_LAYER_CAPTURE_RUNTIME_STAGE',
  'copy_store_path':p['copy_store_path'],'build_receipt_sha256':COMPILE_SHA,'verified_hosts':confirmed,
  'bootstrap_manifest_sha256':MANIFEST,'failures':failures,'same_four_production_identities':bool(before) and before==after,
  'owned_closure':closure,'changes_to_serving':False,'GPU_or_RDMA_initialization':False}
 ops.S.durable(op.out/'result.json',result)
 print(json.dumps({'status':result['status'],'failures':failures,'copy_store_path':p['copy_store_path']},sort_keys=True))
 return int(result['status']!='PINNED_LAYER_CAPTURE_RUNTIME_STAGED')
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');a=ap.parse_args()
 if a.run:raise SystemExit(run())
 print(json.dumps(plan(),sort_keys=True,indent=2))
