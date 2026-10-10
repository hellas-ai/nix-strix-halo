#!/usr/bin/env python3
"""Read only terminal local stage/v3 archives; never qualify the failed observer arm."""
import argparse,ast,hashlib,importlib.util,json,re,sys
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
STAGE=G/'runs/codex-msar-bootstrap-library-stage-v3'
ARM=G/'runs/codex-msar-tcp-bootstrap-v3'
OUTER=G/'runs/codex-msar-tcp-bootstrap-v3-supervisor'
F=G/'codex/msar-tcp-bootstrap-arm-v3'
CPU=G/'codex/msar-tcp-bootstrap-v4-cpu-check-v1.json'
HOSTS=('strix-3','strix-4','strix-2','strix-1')
IDLE_KEYS=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens',
 'num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def zero(v):assert v['status']=='PASS' and v['remaining_owned_descendants']==[]
def idle(p):
 rows=read(p)['loads'];assert rows
 for row in rows:assert all(type(row[k])is int and row[k]==0 for k in IDLE_KEYS)
def ledger(p):
 owners={n.name.removesuffix('-owner.json')for n in p.glob('*-owner.json')}
 certs={n.name.removesuffix('-cleanup.json')for n in p.glob('*-cleanup.json')};assert owners and owners==certs
 pins={}
 for name in sorted(owners):
  owner=read(p/(name+'-owner.json'));certificate=read(p/(name+'-cleanup.json'));zero(certificate)
  assert certificate['leader_reserved_until_cleanup'] is True
  assert all(type(owner[k])is int and owner[k]>0 for k in ('pid','birth','pgid','session'))
  assert owner['pid']==owner['pgid']==owner['session']
  assert owner['exec_gate']=='Command cannot execute before fsynced ownership receipt'
  births=read(p/(name+'-descendants.json'))['births'];assert births[str(owner['pid'])]==owner['birth']
  for suffix in ('-owner.json','-descendants.json','-cleanup.json'):pins[name+suffix]=sha(p/(name+suffix))
 return {'children':len(owners),'pins_digest':hashlib.sha256(json.dumps(pins,sort_keys=True).encode()).hexdigest()}
def leases(start,end):
 for v in (start,end):
  assert v['same_open_description_EX'] is True and v['separate_shared_and_exclusive_opens_blocked'] is True
  assert all(type(v[k])is int and v[k]>0 for k in ('inherited_fd','device','inode'))
 assert all(start[k]==end[k] for k in ('inherited_fd','device','inode'))
def file_pins(root,names):return {n:sha(root/n)for n in names}
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path);a=ap.parse_args()
 assert sha(F/'manifest.json')=='59b0dd8772a5fc4153e196fa2b8ebf837b4765e688810b991090cce12ddfc04c'
 m=read(F/'manifest.json');assert all(sha(F/n)==pin for n,pin in m['files'].items())
 spec=importlib.util.spec_from_file_location('saved_v3_records',F/'bootstrap-records.py');R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)
 stage=read(STAGE/'result.json');assert stage['status']=='PINNED_MSAR_LIBRARY_STAGED' and stage['failures']==[]
 assert stage['same_four_production_identities'] is True and stage['changes_to_serving'] is False
 assert set(stage['verified_hosts'])==set(HOSTS)
 assert read(STAGE/'before.json')==read(STAGE/'after.json')
 for name in ('idle-before.json','idle-after.json'):idle(STAGE/name)
 zero(stage['owned_closure']['cleanup']);assert stage['owned_closure']==read(STAGE/'owned-zero.json')
 leases(read(STAGE/'lease-acquired.json'),stage['owned_closure']['lease'])
 for row in stage['verified_hosts'].values():
  assert row['library_hash_match'] is True and row['python_hash_match'] is True
  assert row['GPU_or_RDMA_initialization'] is False and row['serving_mutations'] is False
  assert len(row['required_dependencies'])==5 and all(v is True for v in row['required_dependencies'].values())
 parent=read(ARM/'parent-result.json');outer=read(OUTER/'result.json')
 assert parent['status']=='FAILED_CPU_BOOTSTRAP_COMPONENT' and outer['status']=='FAILED_CPU_BOOTSTRAP_SUPERVISED'
 assert parent['checks']['cpu_bootstrap_payloads_and_phases'] is False
 assert all(v is True for k,v in parent['checks'].items()if k!='cpu_bootstrap_payloads_and_phases')
 assert parent['fd_closed_after_cleanup_attempts'] is True and parent['production_service_changed'] is False
 assert read(ARM/'before.json')==read(ARM/'after.json')==read(ARM/'after-chat.json')==read(ARM/'bootstrap-before-launch.json')
 for name in ('idle-before.json','bootstrap-idle-before.json','idle-after.json','idle-after-chat.json'):idle(ARM/name)
 choices=read(ARM/'production-chat.json')['choices'];assert len(choices)==1 and choices[0]['message']['content']=='42' and choices[0]['finish_reason']=='stop'
 closure=read(ARM/'owned-zero-and-retained-lease.json');zero(closure['aggregate']);leases(read(ARM/'lease-acquired.json'),closure['lease'])
 zero(read(OUTER/'owned-zero.json')['cleanup'])
 # Compare only the 35 saved payload phase fields, leaving diagnostic sequences
 # and the failed original strict gate entirely untouched.
 tree=ast.parse((HERE/'test-bootstrap-cpu.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='success');ns={}
 exec(compile(ast.Module(body=[fn],type_ignores=[]),'known_35_step_schedule','exec'),ns)
 cpu=read(CPU);matches={v['host']:v for v in cpu['destructor_source_generated_matches']}
 rank_results={}
 for rank,host in enumerate(HOSTS):
  e=ARM/('bootstrap-'+host+'-evidence');remote=read(e/'remote-result.json');launcher=read(e/'launcher-result.json');plan=read(e/'plan.json')
  assert plan==read(ARM/('bootstrap-'+host)/'plan.json') and plan['rank']==rank
  assert remote['plan_sha256']==sha(e/'plan.json') and remote['rank']==rank and remote['boot']==plan['boot']
  assert type(remote['exit'])is int and remote['exit']==0 and remote['status']=='FAILED_NATIVE_RANK'
  assert launcher['exit']==1;zero(remote['cleanup']);zero(launcher['cleanup'])
  saved=[json.loads(line)for line in (e/'numeric.jsonl').read_text().splitlines()]
  rows=[v for v in saved if v.get('event')in('step','poll','so_error','retry')];unknown=[v for v in saved if v.get('kind')=='filtered_unknown']
  assert rows==remote['records'] and len(unknown)==1
  for row in rows:R.validate(row,rank)
  steps=[v for v in rows if v['event']=='step'];expected=ns['success'](rank)
  fields=('instance','phase','peer','edge','error_class','error_code','literal')
  assert len(steps)==35 and [tuple(v[k]for k in fields)for v in steps]==[tuple(v[k]for k in fields)for v in expected]
  holes=set(range(max(v['seq']for v in rows)+1))-{v['seq']for v in rows};assert len(holes)==1
  assert matches[host]['sha256']==unknown[0]['sha256'] and matches[host]['bytes']==unknown[0]['bytes'] and matches[host]['seq']==next(iter(holes))
  errors=Counter(v['so_error']for v in rows if v['event']=='so_error')
  retries=Counter(v['stage']for v in rows if v['event']=='retry');assert retries[1]==retries[2]
  assert all(v['rc']>=0 for v in rows if v['event']=='retry')
  rank_results[host]={'rank':rank,'native_exit':0,'launcher_exit':1,'saved_payload_steps':35,
   'so_error_counts':dict(sorted(errors.items())),'retry_close_count':retries[1],'retry_socket_count':retries[2],
   'sequence_hole':next(iter(holes)),'filtered_unknown':unknown[0],
   'source_generated_invalid_close_hash_match':True,'ledger':ledger(e),
   'pins':file_pins(e,('plan.json','remote-result.json','launcher-result.json','numeric.jsonl'))}
 assert rank_results['strix-2']['so_error_counts'][111]==17 and rank_results['strix-1']['so_error_counts'][111]==13
 result={'schema':'GLM53_MSAR_STAGE_AND_TCP_V3_SAVED_AUDIT_V1','status':'PASS_LOCAL_FAILURE_ARCHIVE',
  'stage_status':stage['status'],'original_tcp_parent_status':parent['status'],'original_tcp_outer_status':outer['status'],
  'original_arm_qualified':False,'rank_diagnostics':rank_results,'manifest_sha256':sha(F/'manifest.json'),
  'stage_pins':file_pins(STAGE,('result.json','source-plan.json','before.json','after.json','idle-before.json','idle-after.json','lease-acquired.json','owned-zero.json')),
  'parent_pins':file_pins(ARM,('parent-result.json','source-plan.json','before.json','after.json','after-chat.json','production-chat.json','lease-acquired.json','owned-zero-and-retained-lease.json')),
  'outer_pins':file_pins(OUTER,('result.json','source-plan.json','owned-zero.json')),
  'stage_ledger':ledger(STAGE/'owned'),'parent_ledger':ledger(ARM/'owned'),'outer_ledger':ledger(OUTER/'owned'),
  'cpu_reproduction_receipt':{'path':str(CPU),'sha256':sha(CPU)},'auditor_sha256':sha(__file__),
  'historical_files_changed':False,'unknown_original_bytes_retrieved_or_inserted':False,
  'gpu_rdma_correctness':'UNASSESSED','model_quality':'UNASSESSED','performance':'UNMEASURED',
  'scope':'SAVED_CPU_TCP_PAYLOAD_FIELDS_AND_SOCKET_DIAGNOSTICS; STRICT_ORIGINAL_OBSERVER_GATE_FAILED'}
 if a.out:
  with a.out.open('x')as f:f.write(json.dumps(result,sort_keys=True,indent=2)+'\n')
 print(json.dumps({'status':result['status'],'tcp_status':parent['status'],'stage_status':stage['status'],
  'out_sha256':sha(a.out)if a.out else None,'native_exit0_ranks':4,'saved_payload_steps_per_rank':35,
  'ECONNREFUSED_counts':{h:v['so_error_counts'].get(111,0)for h,v in rank_results.items()}},sort_keys=True))
if __name__=='__main__':main()
