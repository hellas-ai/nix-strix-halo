#!/usr/bin/env python3
"""Focused local v4 checks; real syscalls, SSH, fleet and bootstrap execution forbidden."""
import argparse,ast,hashlib,importlib.util,json,os,subprocess,sys,tempfile
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
CXX='/nix/store/z4c6k0mrlkwl3s4w9ysxc8vq1wylm3ms-gcc-wrapper-15.3.0/bin/c++'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def refuse(fn):
 try:fn()
 except (AssertionError,TypeError,ValueError,KeyError):return
 raise AssertionError('EXPECTED_REFUSAL')
R=load('v3records',HERE/'bootstrap-records.py');P=load('v3parent',HERE/'bootstrap-parent-v4.py')
groups=[]
source=(HERE/'tcp-bootstrap.cpp').read_text()
start=source.index('static std::atomic<int>');end=source.index('// Fail before common runtime')
actual=source[start:end]
for name in ('poll','getsockopt','close','socket'):
 actual=actual.replace('extern "C" int '+name+'(', 'int observed_'+name+'(')
actual=actual.replace('dlsym(', 'fake_dlsym(').replace('::write(', 'fake_write(').replace('_exit(', 'fake_exit(')
fixture=(HERE/'interposer-cpu.cpp.in').read_text().replace('@ACTUAL_INTERPOSERS@',actual)
with tempfile.TemporaryDirectory(prefix='glm53-bootstrap-v3-cpu-') as temp:
 d=Path(temp);(d/'fixture.cpp').write_text(fixture)
 subprocess.run([CXX,'-std=c++17','-O2',str(d/'fixture.cpp'),'-o',str(d/'fixture')],check=True)
 for mode in ('refused','timeout','connected','get-failure','socket-failure','other-option','inactive','limit'):
  rows=[json.loads(v)for v in subprocess.check_output([str(d/'fixture'),mode]).splitlines()]
  for row in rows:R.validate(row,2)
  assert {r['seq']for r in rows}==set(range(len(rows)))
  if mode in ('inactive','limit'):assert rows==[]
  elif mode=='other-option':assert [r['event']for r in rows]==['poll']
  elif mode in ('connected','get-failure'):assert [r['event']for r in rows]==['poll','so_error']
  else:
   assert [r['event']for r in rows]==['poll','so_error','retry','retry']
   assert rows[-2]['stage']==1 and rows[-1]['stage']==2
  if mode=='get-failure':assert rows[1]['rc']==-1 and rows[1]['errno']==13 and not rows[1]['valid']
  if mode=='socket-failure':assert rows[-1]['rc']==-1 and rows[-1]['errno']==12
 groups.append('actual_interposers_eight_cases_close_minus_one_EBADF_no_sequence_plus_real_retry_forward_once_cap')
 # Reproduce only the source-known numeric destructor observation, using the
 # immutable v3 formatter and fixed recorded rank/sequence/context. No original
 # unknown bytes are retrieved or synthesized into the archived cohort.
 old_source=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/msar-tcp-bootstrap-arm-v3/tcp-bootstrap.cpp')
 assert sha(old_source)=='bfeff8bc25e64cc4988082a8f2e5eed4cbae5b1cdb422e422e852934f9fdeccc'
 old=old_source.read_text();old=old[old.index('static std::atomic<int>'):old.index('// Fail before common runtime')]
 for name in ('poll','getsockopt','close','socket'):old=old.replace('extern "C" int '+name+'(', 'int observed_'+name+'(')
 old=old.replace('dlsym(', 'fake_dlsym(').replace('::write(', 'fake_write(').replace('_exit(', 'fake_exit(')
 (d/'old.cpp').write_text((HERE/'interposer-cpu.cpp.in').read_text().replace('@ACTUAL_INTERPOSERS@',old))
 subprocess.run([CXX,'-std=c++17','-O2',str(d/'old.cpp'),'-o',str(d/'old')],check=True)
 reproduced=[]
 for rank,host in enumerate(('strix-3','strix-4','strix-2','strix-1')):
  archive=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-msar-tcp-bootstrap-v3')/('bootstrap-'+host+'-evidence/numeric.jsonl')
  saved=[json.loads(line)for line in archive.read_text().splitlines()]
  numeric=[row for row in saved if row.get('event') in ('step','poll','so_error','retry')]
  unknown=[row for row in saved if row.get('kind')=='filtered_unknown'];assert len(unknown)==1
  holes=set(range(max(row['seq']for row in numeric)+1))-{row['seq']for row in numeric};assert len(holes)==1
  seq=holes.pop()
  raw=subprocess.check_output([str(d/'old'),'old-destructor',str(rank),str(seq)])
  assert len(raw)==unknown[0]['bytes'] and hashlib.sha256(raw).hexdigest()==unknown[0]['sha256']
  reproduced.append({'host':host,'rank':rank,'seq':seq,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),
   'archive_sha256':sha(archive),'source_generated_match':True})
 groups.append('immutable_v3_close_minus_one_observer_formatter_matches_all_four_unknown_hashes')

# Strict diagnostic mutations cannot become numeric evidence.
base=dict(event='so_error',rank=2,seq=0,instance=0,phase=1,peer=-1,fd=5,rc=0,errno=0,valid=True,so_error=111)
for delta in ({'so_error':float('nan')},{'valid':1},{'errno':True},{'fd':False},{'seq':4096},{'unknown':'PRIVATE'}):
 refuse(lambda delta=delta:R.validate(dict(base,**delta),2))
groups.append('strict_so_error_unknown_bool_nonfinite_bound_refusal')
# The actual helper must attempt all peer fetches even if any close/fetch fails.
events=[];failures=[]
def close(key):
 events.append(('close',key))
 if key=='1':raise AssertionError('CLOSE_FAILED')
def fetch(key):
 events.append(('fetch',key))
 if key=='2':raise AssertionError('FETCH_FAILED')
assert P.collect_phase(list(map(str,range(4))),close,fetch,lambda phase,error:failures.append(phase)) is False
assert events==[('close',str(i))for i in range(4)]+[('fetch',str(i))for i in range(4)] and len(failures)==2
tree=ast.parse((HERE/'bootstrap-parent-v4.py').read_text())
run=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='run')
loop=next(n for n in ast.walk(run)if isinstance(n,ast.While)and 'len(codes)'in ast.unparse(n.test))
assert not any(isinstance(n,ast.Raise)or isinstance(n,ast.Assert) for n in ast.walk(loop))
text=ast.unparse(run);assert text.index('archived = collect_phase(')<text.index('raise AssertionError(phase_error)')
groups.append('actual_all_peer_close_fetch_failure_isolation_before_launcher_failure')
# Recreate complete success schedules from the historical, pinned CPU source.
old=load('old_records',HERE.parent/'bootstrap-records.py')
old_test=ast.parse((HERE.parent/'test-bootstrap-cpu.py').read_text())
fn=next(n for n in old_test.body if isinstance(n,ast.FunctionDef)and n.name=='success');ns={}
exec(compile(ast.Module(body=[fn],type_ignores=[]),'pinned_success_schedule','exec'),ns)
for rank in range(4):
 rows=ns['success'](rank);rows.insert(1,dict(base,rank=rank,seq=1,so_error=0))
 for n,row in enumerate(rows):row['seq']=n
 assert R.complete(rows,rank)['diagnostic_counts']['so_error']==1
 refuse(lambda:R.complete(rows[:-1],rank))
 bad=[dict(r)for r in rows];bad[1]['seq']=0;refuse(lambda:R.complete(bad,rank))
 bad=[dict(r)for r in rows];bad[1]['valid']=False;bad[1]['so_error']=-1;refuse(lambda:R.complete(bad,rank))
groups.append('unchanged_35_step_four_rank_payload_schedule_with_diagnostics_missing_duplicate_refusal')
with patch('subprocess.Popen',side_effect=AssertionError('NO_CHILD')),patch('os.open',side_effect=AssertionError('NO_LEASE')),patch('urllib.request.urlopen',side_effect=AssertionError('NO_HTTP')):
 plan=P.local_plan(argparse.Namespace(label='codex-msar-tcp-bootstrap-v4-cpu-plan',bootstrap_only=True,include_256=False))[3]
 assert plan['bootstrap_library']['path'].startswith('/nix/store/b61p3') and plan['phases']==['bootstrap']
 assert plan['seconds_per_rank']==300 and plan['whole_parent_outer_bound_seconds']==3000
 refuse(lambda:P.local_plan(argparse.Namespace(label='codex-msar-native-forbidden',bootstrap_only=False,include_256=False)))
groups.append('actual_patched_library_plan_no_lease_child_http_original_bounds')
# Actual guardian reader joins on failure; then the actual evidence validator
# accepts partial diagnostics without treating them as a completed rank.
Q=load('v3guardian',HERE/'remote-guardian.py')
class O:
 @staticmethod
 def enable_subreaper():pass
 @staticmethod
 def process(pid):return {'pid':pid,'birth':1,'boot':'CPU_FAKE'}
class S:
 output=[]
 @staticmethod
 def durable(p,v):Path(p).write_text(json.dumps(v))
 @staticmethod
 def unknown(raw):return {'kind':'filtered_unknown','bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
 @staticmethod
 def aggregate_cleanup(_):return {'status':'PASS','remaining_owned_descendants':[]}
 class Owned:
  def __init__(self,argv,env,out,name,ownership,callback):
   assert len(argv)==4 and Path(argv[0]).name=='tcp-bootstrap'
   assert env['HIP_VISIBLE_DEVICES']==env['ROCR_VISIBLE_DEVICES']==''
   self.callback=callback
  def peek(self):return 2
  def close(self):
   for row in S.output:self.callback(json.dumps(row).encode()+b'\n')
   self.callback(b'UNKNOWN_ERROR_DETAIL_HASH_ONLY\n')
with tempfile.TemporaryDirectory(prefix='glm53-bootstrap-v3-failed-evidence-')as temp:
 d=Path(temp)
 for n in ('remote-guardian.py','bootstrap-records.py'):(d/n).write_bytes((HERE/n).read_bytes())
 (d/'tcp-bootstrap').write_bytes(b'FAKE_NEVER_EXECUTED')
 plan={'schema':'GLM53_MSAR_REMOTE_NATIVE_V1','rank':2,'lane':'bootstrap','seconds':300,
  'boot':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'bootstraps':P.BOOTSTRAP_ENDPOINTS,
  'files':{n:sha(d/n)for n in ('remote-guardian.py','bootstrap-records.py','tcp-bootstrap')}}
 (d/'plan.json').write_text(json.dumps(plan));entry={'plan_sha256':sha(d/'plan.json')}
 S.output=[ns['success'](2)[0],dict(base,seq=1),dict(ns['success'](2)[1],seq=2,edge=2,error_class=1,error_code=1,literal=1)]
 with patch('subprocess.Popen',side_effect=AssertionError('NO_REAL_CHILD')):
  assert Q.guard(d,entry['plan_sha256'],S,O)==1
 remote=json.loads((d/'remote-result.json').read_text());assert remote['records']==S.output and remote['exit']==2
 (d/'launcher-result.json').write_text(json.dumps({'status':'CLOSED_NATIVE_GUARDIAN','exit':1,'failure':None,
  'unknown_output_sha256':'0'*64,'cleanup':S.aggregate_cleanup(O)}))
 zero=lambda v: v['status']=='PASS' and v['remaining_owned_descendants']==[]
 def required_zero(v):assert zero(v)
 r,l,summary=P.evidence_rows(d,entry,plan,2,R,lambda p:json.loads(Path(p).read_text()),required_zero)
 assert summary['native_exit']==2 and summary['typed_records']==3 and summary['unknown_records']==1
 refuse(lambda:R.complete(r['records'],2))
 saved=(d/'numeric.jsonl').read_text();(d/'numeric.jsonl').write_text(saved.replace('"so_error": 111','"so_error": 112'))
 refuse(lambda:P.evidence_rows(d,entry,plan,2,R,lambda p:json.loads(Path(p).read_text()),required_zero))
 (d/'numeric.jsonl').write_text(saved)
 corrupt=dict(plan,boot='0'*36);refuse(lambda:P.evidence_rows(d,entry,corrupt,2,R,lambda p:json.loads(Path(p).read_text()),required_zero))
groups.append('actual_failed_guardian_callback_to_partial_evidence_hash_unknown_alignment_plan_refusal')
p=argparse.ArgumentParser();p.add_argument('--receipt',type=Path);args=p.parse_args()
receipt={'schema':'GLM53_MSAR_TCP_BOOTSTRAP_CPU_TEST_V4','status':'PASS_LOCAL_CPU_ONLY',
 'groups':groups,'count':len(groups),'sources':{n:sha(HERE/n)for n in ('tcp-bootstrap.cpp','bootstrap-records.py','bootstrap-parent-v4.py','remote-guardian.py','build-bootstrap-local.py','library-profile.json','interposer-cpu.cpp.in','test-cpu.py')},
 'destructor_source_generated_matches':reproduced,
 'compile_receipt_sha256':P.BOOTSTRAP_RECEIPT,'bootstrap_executable_executed':False,'network_or_gpu_actions':False}
if args.receipt:
 with args.receipt.open('x')as f:f.write(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
print(json.dumps(receipt,sort_keys=True))
