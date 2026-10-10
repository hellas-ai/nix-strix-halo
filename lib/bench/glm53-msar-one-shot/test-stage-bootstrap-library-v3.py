#!/usr/bin/env python3
"""Focused stage adapter checks; no fleet, copy, lease or real child."""
import argparse,hashlib,importlib.util,json,os,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('stage_v3',HERE/'stage-bootstrap-library-v3.py');M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def refuse(fn):
 try:fn()
 except (AssertionError,ValueError,TypeError,KeyError):return
 raise AssertionError('EXPECTED_REFUSAL')
groups=[]
with patch('subprocess.Popen',side_effect=AssertionError('NO_CHILD')),patch('os.open',side_effect=AssertionError('NO_LEASE')),patch('urllib.request.urlopen',side_effect=AssertionError('NO_HTTP')):
 p=M.plan();assert not p['lease_or_child_opened'] and len(p['required_dependency_paths'])==5
 rows=[]
 with patch('builtins.print',side_effect=lambda text:rows.append(json.loads(text))):
  exec(compile(M.REMOTE,'actual_stage_remote_query','exec'),{'plan':p})
 assert len(rows)==1 and M.verified(rows[0],p)==rows[0]
 for delta in ({'library_hash_match':False},{'python_hash_match':1},{'serving_mutations':True},{'unknown':'PRIVATE'}):
  refuse(lambda delta=delta:M.verified(dict(rows[0],**delta),p))
 bad=dict(rows[0],required_dependencies=dict(rows[0]['required_dependencies']));bad['required_dependencies'].pop(p['required_dependency_paths'][0])
 refuse(lambda:M.verified(bad,p))
groups.append('actual_local_plan_and_remote_hash_presence_query_strict_typing_no_child_lease_http')
# Exercise the real orchestration with only callbacks mocked, preserving its
# all-host final checks and close on a failed second copy.
P=M.load('actual_v3_snapshot_contract',HERE/'bootstrap-v3/bootstrap-parent-v3.py')
with tempfile.TemporaryDirectory(prefix='glm53-msar-stage-cpu-')as temp:
 for fail_copy in (False,True):
  d=Path(temp)/str(fail_copy);d.mkdir();events=[]
  before={h:dict(pid=i+1,birth=i+2,boot='0'*36,dropins=[])for i,h in enumerate(M.HOSTS)}
  class S:
   @staticmethod
   def durable(path,value):Path(path).write_text(json.dumps(value))
  def zero(v):assert v['status']=='PASS' and v['remaining_owned_descendants']==[]
  class Ops:
   def __init__(self,label,exclusive=False):
    assert label==M.LABEL and exclusive is True
    self.out=d;self.owned=d/'owned';self.owned.mkdir();self.fd=123456
    self.lease={'same_open_description_EX':True,'separate_shared_and_exclusive_opens_blocked':True,'inherited_fd':self.fd,'device':8,'inode':9}
    S.durable(d/'lease-acquired.json',self.lease)
    S.durable(self.owned/'fake-owner.json',{})
    S.durable(self.owned/'fake-cleanup.json',{'status':'PASS','remaining_owned_descendants':[]})
   def remote(self,host,code,label,seconds,record):
    assert seconds==20 and record is True;events.append((label,host))
    if label in ('before','after'):return [before[host]]
    assert label=='verify-library';return [rows[0]]
   def run(self,argv,label,seconds):
    assert argv==['nix','copy','--to','ssh://root@'+label.removeprefix('copy-library-'),p['library_store_path']]
    assert seconds==120;events.append(('copy',label))
    if fail_copy and label.endswith('strix-2'):raise TimeoutError('FAKE_COPY_BOUND')
   def close(self):
    events.append(('close',None));S.durable(d/'owned-zero.json',{'cleanup':{'status':'PASS','remaining_owned_descendants':[]},'lease':self.lease})
  def idle(path):S.durable(path,{'loads':[{k:0 for k in M.IDLE_KEYS}]})
  ops=SimpleNamespace(Ops=Ops,S=S,h=SimpleNamespace(zero=zero));health=SimpleNamespace(SNAPSHOT='PINNED_SOURCE_SNAPSHOT',idle=idle)
  actual_sha=M.sha
  def fixture_sha(path):return M.MANIFEST if Path(path)==M.F/'manifest.json' else actual_sha(path)
  def fake_load(name,path):
   if Path(path)==M.OPS:return ops
   if Path(path)==M.HEALTH:return health
   assert name=='stage_v3_snapshot_contract';return P
  with patch.object(M,'plan',return_value=p),patch.object(M,'load',side_effect=fake_load),patch.object(M,'sha',side_effect=fixture_sha),patch('os.getpgrp',return_value=os.getpid()),patch('os.getsid',return_value=os.getpid()),patch('builtins.print'),patch('subprocess.Popen',side_effect=AssertionError('NO_CHILD')):
   assert M.run()==int(fail_copy)
  assert [h for name,h in events if name=='after']==list(M.HOSTS) and events[-1]==('close',None)
  result=json.loads((d/'result.json').read_text())
  assert result['same_four_production_identities'] is True and result['owned_closure']['cleanup']['status']=='PASS'
  assert result['status']==('FAILED_MSAR_LIBRARY_STAGE'if fail_copy else'PINNED_MSAR_LIBRARY_STAGED')
groups.append('actual_four_copy_120s_exclusive_adapter_all_final_peers_close_and_failed_copy_refusal_mocked_only')
ap=argparse.ArgumentParser();ap.add_argument('--receipt',type=Path);a=ap.parse_args()
r={'schema':'GLM53_MSAR_LIBRARY_STAGE_CPU_CHECK_V3','status':'PASS_LOCAL_CPU_CALLBACK_ONLY','count':len(groups),'groups':groups,
 'sources':{n:sha(HERE/n)for n in ('stage-bootstrap-library-v3.py','test-stage-bootstrap-library-v3.py')},
 'base_helper_sha256':M.BASE_SHA,'bootstrap_manifest_sha256':M.MANIFEST,'compile_receipt_sha256':M.COMPILE_SHA,
 'stage_performed':False,'fleet_or_gpu_calls':False,'actual_lease_or_child_opened':False,
 'ownership_scope':'MOCKED_CALLBACK_CLOSURE_NOT_OWNERSHIP_QUALIFICATION'}
if a.receipt:
 with a.receipt.open('x')as f:f.write(json.dumps(r,sort_keys=True,indent=2)+'\n')
print(json.dumps(r,sort_keys=True))
