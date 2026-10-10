#!/usr/bin/env python3
"""Independently check terminal saved CPU TCP v4 evidence; never query the fleet."""
import argparse,ast,hashlib,importlib.util,json,re,shlex,sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F=G/'codex/msar-tcp-bootstrap-arm-v4'
MANIFEST='5fadeab1718cac37ed95f622afd882714f6fe29b63f96fa167ddf1f0de26ceae'
A=G/'runs/codex-msar-tcp-bootstrap-v4'
OUTER=G/'runs/codex-msar-tcp-bootstrap-v4-supervisor'
PARENT_RESULT='8b97486bec9c21856ae658a323e25ec27ddddb06c371487405a040f557044777'
V3=G/'runs/codex-msar-tcp-bootstrap-v3'
V3OUTER=G/'runs/codex-msar-tcp-bootstrap-v3-supervisor'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def pins(root,names):return {n:sha(root/n)for n in names}
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path);args=ap.parse_args()
 assert sha(F/'manifest.json')==MANIFEST
 manifest=read(F/'manifest.json');assert manifest['schema']=='GLM53_MSAR_TCP_BOOTSTRAP_FROZEN_V4'
 assert len(manifest['files'])==12 and {str(p.relative_to(F))for p in F.rglob('*')if p.is_file()}==set(manifest['files'])|{'manifest.json'}
 assert all(sha(F/n)==pin for n,pin in manifest['files'].items())
 assert all(sha(p)==pin for p,pin in manifest['external_pins'].items())
 assert sha(A/'parent-result.json')==PARENT_RESULT
 plan=read(A/'source-plan.json');outer=read(OUTER/'result.json');parent=read(A/'parent-result.json')
 # Re-execute the frozen strict receipt validators only, with every live route
 # blocked. Do not call checked(), run(), local_plan() or a bootstrap executable.
 with patch('subprocess.Popen',side_effect=AssertionError('NO_CHILD')),patch('os.open',side_effect=AssertionError('NO_LEASE')),patch('urllib.request.urlopen',side_effect=AssertionError('NO_HTTP')):
  S=load('saved_v4_supervisor',F/'bootstrap-supervisor-v4.py')
  P=load('saved_v4_parent',F/'bootstrap-parent-v4.py')
  R=load('saved_v4_records',F/'bootstrap-records.py')
  reports=S.parent_reports(P,plan)
 assert outer['status']=='PASS_CPU_BOOTSTRAP_SUPERVISED' and outer['failures']==[]
 assert outer['parent_actual_EX_attested'] is True and outer['manifest_sha256']==MANIFEST
 assert outer['parent_reports']==reports and reports['local_children']==49
 assert outer['source_sha256']==sha(F/'bootstrap-supervisor-v4.py')
 outer_owned=S.ledger(OUTER/'owned',expected={'001-bootstrap-parent'})
 assert outer_owned==outer['local_owned_closure']['owner_identities']
 S.zero(read(OUTER/'owned-zero.json')['cleanup'])
 assert read(OUTER/'owned-zero.json')['lease'] is None
 assert sha(OUTER/'owned-zero.json')==outer['local_owned_closure']['aggregate_sha256']
 assert all(plan['sources'][n]==manifest['files'][n]for n in plan['sources'])
 assert plan['rank_hosts']==list(S.HOSTS) and plan['cpu_bootstrap_only'] is True and plan['phases']==['bootstrap']
 assert sha(P.SUPPORT)==plan['support_sha256'] and sha(P.HEALTH)==plan['health_source_sha256']
 assert sha(plan['bootstrap_source'])==plan['bootstrap_source_sha256']
 assert sha(P.BOOTSTRAP_BUILD/'compile-receipt.json')==plan['bootstrap_compile_receipt_sha256']==S.COMPILE_SHA
 c=read(S.COMPILE);profile=c['library_build_profile']
 assert c['status']=='PASS_CPU_COMPILE_ONLY' and c['generated_outputs_executed'] is False
 assert all(manifest['files'][n]==pin for n,pin in c['sources'].items())
 assert sha(profile['derivation'])==profile['derivation_sha256']
 assert all(sha(p)==pin for p,pin in profile['patches'].items()) and len(profile['patches'])==4
 assert all(sha(p)==pin for p,pin in c['producer_sources'].items())
 assert read(F/'library-profile.json')==profile
 assert sha(c['library'])==c['library_sha256']==plan['bootstrap_library']['sha256']
 assert c['library']==plan['bootstrap_library']['path']
 assert all(sha(Path(profile['library'])/n)==pin for n,pin in c['header_pins'].items())
 assert sha(S.EXE)==c['outputs']['tcp-bootstrap']==plan['binary_pins']['tcp-bootstrap']
 assert b'__hipRegisterFatBinary'not in S.EXE.read_bytes()
 for name,value in c['elf_dynamic'].items():
  assert sha(value['path'])==value['sha256']
  assert sha(S.COMPILE.parent/(name+'-dynamic.txt'))==value['dynamic_sha256']
 elf_text=(S.COMPILE.parent/'executable-dynamic.txt').read_text()
 assert '[libmscclpp.so.0]'in elf_text and '['+profile['library']+'/lib:' in elf_text
 # Rebuild the actual source-known preflight query and bind its complete argv to
 # each Owned receipt, plus the exact acknowledged fixed literal output hash.
 tree=ast.parse((F/'bootstrap-parent-v4.py').read_text())
 node=next(n for n in ast.walk(tree)if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='preflight'for t in n.targets)and 'PINNED_CPU_BOOTSTRAP_DEPENDENCIES_PRESENT'in ast.unparse(n))
 deps={P.PYTHON}|{v.decode()for v in re.findall(rb'/nix/store/[a-z0-9]{32}-[^/\x00\s:]+',S.EXE.read_bytes())}
 ns={'dependencies':deps,'required_hashes':{c['library']:c['library_sha256'],P.PYTHON:sha(P.PYTHON)}}
 exec(compile(ast.Module(body=[node],type_ignores=[]),'exact_saved_cpu_preflight','exec'),ns)
 preflight=[];ack=b'PINNED_CPU_BOOTSTRAP_DEPENDENCIES_PRESENT\n'
 for index,host in enumerate(P.HOSTS):
  name=f'command-{5+4*index:03d}'
  argv=[*P.SSH,host,shlex.join([P.PYTHON,'-B','-c',ns['preflight']])]
  owner=read(A/'owned'/(name+'-owner.json'))
  assert owner['argv_sha256']==hashlib.sha256(json.dumps(argv,separators=(',',':')).encode()).hexdigest()
  saved=[json.loads(v)for v in (A/(name+'.jsonl')).read_text().splitlines()]
  assert saved==[{'bytes':len(ack),'kind':'filtered_unknown','sha256':hashlib.sha256(ack).hexdigest()}]
  preflight.append({'host':host,'query_sha256':hashlib.sha256(ns['preflight'].encode()).hexdigest(),
   'owner_sha256':sha(A/'owned'/(name+'-owner.json')),'ack_sha256':sha(A/(name+'.jsonl'))})
 ranks={}
 for rank,host in enumerate(P.HOSTS):
  e=A/('bootstrap-'+host+'-evidence');remote=read(e/'remote-result.json');rows=remote['records']
  saved=[json.loads(v)for v in (e/'numeric.jsonl').read_text().splitlines()]
  assert rows==saved and all(v['event']in('step','poll','so_error','retry')for v in saved)
  summary=R.complete(rows,rank)
  assert len([r for r in rows if r['event']=='step'])==35
  assert sha(e/'tcp-bootstrap')==c['outputs']['tcp-bootstrap']
  assert all(sha(e/n)==pin for n,pin in read(e/'plan.json')['files'].items())
  errors=Counter(r['so_error']for r in rows if r['event']=='so_error')
  retries=Counter(r['stage']for r in rows if r['event']=='retry')
  assert retries[1]==retries[2]==errors.get(111,0)
  ranks[host]={'native_exit':remote['exit'],'typed_rows':len(rows),'payload_steps':35,
   'unknown_rows':0,'contiguous_sequences':True,'so_error_counts':dict(sorted(errors.items())),
   'retry_close_count':retries[1],'retry_socket_count':retries[2],'strict_summary':summary,
   'file_pins':pins(e,('plan.json','remote-result.json','launcher-result.json','numeric.jsonl','tcp-bootstrap')),
   'owners':reports['four_remote_reports'][host]['owner_identities']}
 prior=HERE.parent/'results/glm53-msar-stage-and-tcp-v3-saved-audit-v1.json'
 assert sha(prior)=='3f4de91ebc5f1378cd36f0ffca87a4b53776eedee649932484083ecefcedd4cc'
 previous=read(prior)
 assert sha(V3/'parent-result.json')==previous['parent_pins']['parent-result.json']
 assert sha(V3OUTER/'result.json')==previous['outer_pins']['result.json']
 assert read(V3/'parent-result.json')['status']=='FAILED_CPU_BOOTSTRAP_COMPONENT'
 assert read(V3OUTER/'result.json')['status']=='FAILED_CPU_BOOTSTRAP_SUPERVISED'
 result={'schema':'GLM53_TCP_BOOTSTRAP_V4_INDEPENDENT_SAVED_AUDIT_V1','status':'PASS_SAVED_CPU_TCP_BOOTSTRAP_ONLY',
  'auditor_sha256':sha(__file__),'frozen_manifest_sha256':MANIFEST,'frozen_inventory_files':12,
  'strict_parent_report_recomputed':True,'parent_owned_children':49,'outer_owned_children':1,
  'parent_file_pins':pins(A,('source-plan.json','parent-result.json','before.json','after.json','after-chat.json','production-chat.json','lease-acquired.json','owned-zero-and-retained-lease.json')),
  'outer_file_pins':pins(OUTER,('source-plan.json','result.json','owned-zero.json')),
  'rank_reports':ranks,'all_production_health_and_cleanup_checks':parent['checks'],
  'library_identity':{'local_library_sha256':c['library_sha256'],'library_path':c['library'],
   'compile_receipt_sha256':S.COMPILE_SHA,'installed_header_count':len(c['header_pins']),
   'installed_header_pins_digest':digest(c['header_pins']),'derivation_sha256':profile['derivation_sha256'],
   'patch_pins':profile['patches'],'four_preexec_library_hash_acknowledgments':preflight,
   'elf_selected_library':'PINNED_B61P_RUNPATH_AND_NEEDED','past_process_loaded_library_maps':'UNASSESSED_NO_SAVED_MAPS'},
  'prior_v3_failure_audit_sha256':sha(prior),
  'preserved_v3_failure_pins':{str(V3/'parent-result.json'):sha(V3/'parent-result.json'),str(V3OUTER/'result.json'):sha(V3OUTER/'result.json')},
  'fleet_or_gpu_actions':False,'historical_files_changed':False,'new_lease_or_child_opened':False,
  'gpu_rdma_correctness':'UNASSESSED','model_quality':'UNASSESSED','physical_roofline':'UNASSESSED','performance':'UNMEASURED',
  'original_native_failure_initiating_cause':'UNASSIGNED'}
 if args.out:
  with args.out.open('x')as f:f.write(json.dumps(result,sort_keys=True,indent=2)+'\n')
 print(json.dumps({'status':result['status'],'receipt_sha256':sha(args.out)if args.out else None,
  'native_exit0_ranks':4,'payload_steps_per_rank':35,'parent_owned_children':49,
  'so_error_counts':{h:r['so_error_counts']for h,r in ranks.items()}},sort_keys=True))
if __name__=='__main__':main()
