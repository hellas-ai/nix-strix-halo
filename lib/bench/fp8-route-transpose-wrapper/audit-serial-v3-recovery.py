#!/usr/bin/env python3
"""Source and finalized saved recovery evidence only; no transport methods execute."""
import argparse, ast, hashlib, importlib.util, json, os, re, sys
from pathlib import Path
sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
B=G/'codex/serial-prefix-control-arm-v3'
R=G/'runs/codex-production-after-serial-v3-recovery-v1'
PREVIOUS=G/'runs/codex-serial-prefix-control-v3'
SOURCE=G/'codex/root-recover-production-after-serial-v3-v1.py'
SOURCE_SHA='c15b891c52c53210fc900f39503542c22c7382404ca9f10c165e4dc222f9c8d4'
MANIFEST_SHA='1d61ecc25d69ee5c81f2c329c0e8f87c944a54da7d0ec35d8bad3e6a06be7549'
ROOT=G/'codex/serial-prefix-control-v3-root-final-audit.json'
ROOT_SHA='fbeb52570f10b1a57ffc008bbbe5a9023c5aad035c08fa6f51fcc26ee4b58ed5'
VK=G/'codex/serial-prefix-control-v3-vk-independent-final-audit.json'
VK_SHA='170fbc0b09e799a12dc8ee50e93091ff1f29577d3312b32e07ea7d7d3df9a3f4'
RESULT_SHA='c9f1ffad18dd3bf3887e81b55aed62ff0a378b4981c1df0f13db783f4ddd09f8'
PYTHON='/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
HOSTS={'strix-1','strix-2','strix-3','strix-4'}
PATH_SHA='004b712a80eaee4b45ea92e07ad6a7e441444599faaf87c11ffd02db99ae009a'
IDLE_KEYS={'num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens','num_total_tokens','num_active_tokens','num_prealloc_ready_tokens'}
REQUIRED={'before_snapshot','remove_and_restart','exact_ready42_stop','independent_chat42_stop','strict_idle','after_snapshot','boots_benign_dropins_unchanged','source_unchanged','owned_cleanup_zero'}
def need(value,message):
    if not value:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def pin(path,value):
    need(Path(path).is_file() and not Path(path).is_symlink() and sha(path)==value,'Pinned input: '+Path(path).name)
    return dict(path=str(path),sha256=value)
def inventory(directory):
    need(not any(p.is_symlink() for p in (directory,*directory.parents,*directory.rglob('*'))),'Nonsymlink saved namespace')
    return {str(p.relative_to(directory)):sha(p) for p in sorted(directory.rglob('*')) if p.is_file()}
def segment(path,name):
    source=Path(path).read_text();tree=ast.parse(source)
    if '.' in name:
        container,method=name.split('.');classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==container]
        need(len(classes)==1,'One source class: '+container);nodes=[n for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name==method]
    else:
        nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name]
        if not nodes:nodes=[n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name]
    need(len(nodes)==1,'One source definition: '+name);n=nodes[0]
    return dict(path=str(path),function=name,line=n.lineno,last_line=n.end_lineno,sha256=hashlib.sha256(ast.get_source_segment(source,n).encode()).hexdigest())
def source_review():
    pins={name:pin(path,value) for name,path,value in [('recovery',SOURCE,SOURCE_SHA),('B3',B/'manifest.json',MANIFEST_SHA),('prior_root',ROOT,ROOT_SHA),('prior_VK',VK,VK_SHA)]}
    manifest=read(B/'manifest.json');need(inventory(B)==dict(manifest['files'],**{'manifest.json':MANIFEST_SHA}),'Exact immutable B3 source inventory')
    previous=read(ROOT);independent=read(VK)
    need(previous['production_restored'] is False and previous['all_certificates_PASS_and_zero'] is True,'Prior invalid recovery scope')
    prior=previous['run_inventory'];need(len(prior)==441 and independent['run_inventory']['count']==441 and independent['run_inventory']['files']==prior,'Exact two prior441 inventories')
    need(all(sha(PREVIOUS/name)==value for name,value in prior.items()),'All441 prior pins preserved')
    main=SOURCE.read_text()
    need("fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);os.set_inheritable(fd,True)" in main,'Owned inheritable EX acquisition')
    chain=["initial_source=adapter.source_attestation()","adapter.assert_reviewed_exclusive_binding(","attempt('before_snapshot'", "attempt('remove_and_restart'", "attempt('exact_ready42_stop'", "attempt('independent_chat42_stop'", "attempt('strict_idle'", "attempt('after_snapshot'", "attempt('source_unchanged'", "attempt('owned_cleanup_zero'"]
    positions=[main.index(x) for x in chain];need(positions==sorted(positions),'Independent recovery phase ordering')
    shell=(B/'guards/glm_arm.sh').read_text();remove=shell.split('if [ "${1:-}" = --remove ]; then',1)[1].split('\nfi',1)[0]
    need('restart_all' in remove and 'exit 0' in remove and 'nix copy' not in remove,'Recovery remove-only shell path')
    chat=(B/'src/transport.py').read_text().split('    def _chat(',1)[1].split('    def owned_cleanup_zero',1)[0]
    need(".get('content') == '42'" in chat and ".get('finish_reason') == 'stop'" in chat and '.strip()' not in chat,'Exact chat42 and finishstop source')
    binding=manifest['binding'];support_source=Path(binding['runtime'])/'lib/python3.13/site-packages/sglang'
    need(all(sha(support_source/name)==value for name,value in binding['runtime_source_inventory'].items()),'B3 support-runtime source pins')
    need(sha(Path(binding['runtime'])/'bin/sglang-python')==binding['runtime_wrapper_sha256'] and sha(Path(binding['serve'])/'bin/glm53-serve')==binding['launcher_sha256'],'Bound support wrapper/launcher')
    citations={}
    for path,names in [(SOURCE,['main']),(B/'src/transport.py',['lease','source_attestation','Adapter.source_attestation','_owned','_worker','remove','_chat','owned_cleanup_zero']),
                       (B/'src/owned.py',['Owned','durable','aggregate_cleanup']),(B/'src/ownership.py',['cleanup','signal_exact'])]:
        for name in names:citations[str(path.relative_to(G))+':'+name]=segment(path,name)
    return dict(status='SOURCE_REVIEW_ONLY_RECOVERY_FINAL_UNASSESSED',pins=pins,B3_source_files=len(manifest['files']),prior441_pins_verified=True,
        citations=citations,source_order=chain,production_runtime_attested=False,
        limits=['Shell --remove waits for stop and start-queue SSH groups; start uses --no-block, so health requires subsequent chats and snapshots',
                'Shell wait exit alone does not certify each node; final independent health and no99 gates are required',
                'Source attestation binds immutable B3 support/runtime source, not restored production runtime',
                'No success, final inventory or live-process assertion from source review'])
def snapshot(value):
    need(type(value) is dict and set(value)==HOSTS,'Four saved production snapshots')
    for row in value.values():
        need(set(row)=={'pid','birth','boot','dropins','active'} and row['active'] is True,'Active typed snapshot')
        need(all(type(row[k]) is int and row[k]>1 for k in ('pid','birth')) and re.fullmatch(r'[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}',row['boot']),'Positive PID/birth and boot')
        need(row['dropins']==[{'path':'/run/systemd/system/glm53-serve.service.d/50-path.conf','sha256':PATH_SHA}],'Only pinned benign PATH/no99')
    return value
def exact_chat(value):
    need(value=={'status':'PASS','answer':'42','finish_reason':'stop','raw_response_persisted':False},'Exact saved42 finishstop guard projection')
    return value
def strict_idle(value):
    need(type(value) is dict and set(value)=={'loads'} and type(value['loads']) is list and 0<len(value['loads'])<=4,'Saved authoritative idle envelope')
    need(all(type(r) is dict and set(r)==IDLE_KEYS and all(type(r[k]) is int and r[k]==0 for k in IDLE_KEYS) for r in value['loads']),'Seven typed zero counters')
    return value
def local_closure(directory):
    owners={p.name.removesuffix('-owner.json'):p for p in directory.glob('*-owner.json')}
    cleanups={p.name.removesuffix('-cleanup.json'):p for p in directory.glob('*-cleanup.json')}
    need(owners and set(owners)==set(cleanups),'Local owner/cleanup bijection')
    rows={}
    for name,path in owners.items():
        owner=read(path);clean=read(cleanups[name])
        need(set(owner)=={'pid','state','ppid','pgid','session','birth','boot','argv_sha256','exec_gate'} and all(type(owner[k]) is int and owner[k]>1 for k in ('pid','birth','pgid','session')),'Typed child owner')
        need(owner['pid']==owner['pgid']==owner['session'] and owner['exec_gate']=='Command cannot execute before fsynced ownership receipt','Durable pre-exec new session')
        need(type(owner['ppid']) is int and owner['ppid']>=0 and type(owner['state']) is str and re.fullmatch('[A-ZIt]',owner['state'])
             and type(owner['boot']) is str and re.fullmatch(r'[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}',owner['boot']),'Typed local owner identity')
        need(type(owner['argv_sha256']) is str and re.fullmatch('[0-9a-f]{64}',owner['argv_sha256']),'Hashed command only')
        need(clean=={'status':'PASS','remaining_owned_descendants':[],'leader_reserved_until_cleanup':True},'Child cleanup zero/WNOWAIT reservation')
        known=read(directory/(name+'-descendants.json'));need(known['no_raw_commands'] is True and known['births'][str(owner['pid'])]==owner['birth'],'Saved owned descendant identity')
        stderr=read(directory/(name+'-stderr-summary.json'));need(stderr['raw_text_persisted'] is False,'No raw stderr persistence')
        rows[name]=dict(owner_sha256=sha(path),cleanup_sha256=sha(cleanups[name]),pid=owner['pid'],birth=owner['birth'],boot=owner['boot'])
    return rows
def aggregate(value):
    need(value['status']=='PASS' and value['remaining_owned_descendants']==[] and value['anchor_reservation_claim']=='NOT_ASSERTED'
         and 'leader_reserved_until_cleanup' not in value,'Aggregate zero without historical leader reservation')
def remote_closure(directory):
    launches={p.name.removesuffix('.launch.json'):p for p in directory.glob('*.launch.json')}
    cleanups={p.name.removesuffix('.cleanup.json'):p for p in directory.glob('*.cleanup.json')}
    need(launches and set(launches)==set(cleanups),'Remote launch/cleanup bijection')
    declaration=next(n for n in ast.parse((B/'snapshot.py').read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SNAPSHOT' for t in n.targets))
    snapshot_sha=hashlib.sha256(ast.literal_eval(declaration.value).encode()).hexdigest()
    rows={}
    for name,path in launches.items():
        owner=read(path);clean=read(cleanups[name]);context=read(directory/(name+'.context.json'))
        need(owner['kind']=='snapshot' and owner['host'] in HOSTS and owner['manifest_sha256']==MANIFEST_SHA,'Only four-rank snapshot queries')
        prefix=Path('/run/glm53-serial-prefix')/MANIFEST_SHA[:12]/R.name
        need(Path(owner['remote_out']).is_relative_to(prefix) and '..' not in Path(owner['remote_out']).parts,'Owned node namespace')
        need(sha(directory/(name+'.py'))==owner['query_sha256']==snapshot_sha and sha(directory/(name+'.context.json'))==owner['context_sha256'] and context['host']==owner['host'],'Durable exact immutable snapshot query/context pins')
        need(context['rank']=={'strix-1':3,'strix-2':2,'strix-3':0,'strix-4':1}[owner['host']],'Host/rank query correspondence')
        need(clean=={'cleanup':{'status':'PASS','remaining_owned_descendants':[],'exact_boot_birth_only':True,'model_signals':False,'anchor_reservation_claim':'NOT_ASSERTED'}},'Remote exact-identity closure zero')
        rows[name]=dict(host=owner['host'],owner_sha256=sha(path),cleanup_sha256=sha(cleanups[name]))
    need(len(rows)==8 and all(sum(r['host']==host for r in rows.values())==2 for host in HOSTS),'Before and after snapshot per rank')
    return rows

def final_audit(root_session,root_exit):
    need(type(root_session) is int and root_session>0 and type(root_exit) is int and root_exit in (0,1),'Explicit completed root parent status required')
    source=source_review();files=inventory(R);result=read(R/'result.json');plan=read(R/'recovery-plan.json')
    pin(R/'result.json',RESULT_SHA)
    need(set(result['checks'])==REQUIRED and all(type(v) is bool for v in result['checks'].values()) and type(result['failures']) is list,'All nine typed recovery outcomes')
    passed=not result['failures'] and all(result['checks'].values())
    need(result['status']==('PASS_PRODUCTION_RECOVERY' if passed else 'FAIL_PRODUCTION_RECOVERY') and root_exit==(0 if passed else 1),'Observed completed status agrees with saved result')
    need(result['exact_untrimmed42_and_stop'] is passed and result['strict_idle_zero'] is result['checks']['strict_idle'],'Saved health flags agree with actual outcomes')
    need(all(result[k] is False for k in ('performance_pass','model_quality_pass','numerical_control_qualified','production_runtime_attested','fleet_exclusive')),'Recovery-only bounds')
    need(result['foreign_Claude_left_running'] is True and result['original_invalid_serial_run_preserved'] is True,'Preserved foreign session and invalid run')
    need(plan['source_sha256']==SOURCE_SHA and plan['frozen_support_manifest_sha256']==MANIFEST_SHA and plan['prior_root_final_audit_sha256']==ROOT_SHA
         and plan['prior_independent_final_audit_sha256']==VK_SHA and plan['production_runtime_attested'] is False,'Saved recovery source pins and limited scope')
    lease=plan['inherited_EX_lease'];need(all(type(lease[k]) is int and lease[k]>0 for k in ('device','inode','inherited_fd'))
         and lease['same_open_description_EX'] is True and lease['separate_shared_and_exclusive_opens_blocked'] is True,'Saved actual EX attestation')
    controller=read(R/'controller-owner.json');need(controller['caller_lease']==lease and controller['manifest_sha256']==MANIFEST_SHA
         and controller['source_sha256']==read(B/'manifest.json')['files']['src/transport.py'],'Controller source/lease binding')
    before=snapshot(result['before']);after=snapshot(result['after']);previous=read(ROOT)['after']
    need(all(before[h]['boot']==after[h]['boot']==previous[h]['boot'] and before[h]['dropins']==after[h]['dropins']==previous[h]['dropins'] for h in HOSTS),'Stable four boots/benign dropins across prior and recovery')
    snapshots=[read(p) for p in R.glob('snapshot-stage-*.json')];need(len(snapshots)==2 and before in snapshots and after in snapshots,'Saved full before/after snapshots')
    chat_evidence={}
    for name,key in [('production-ready.json','exact_ready42_stop'),('production-chat.json','independent_chat42_stop')]:
        path=R/name;chat_evidence[name]=dict(checked_PASS=result['checks'][key],saved_summary_present=path.is_file())
        need(path.is_file() is result['checks'][key],'Health summary exists only for successful checked chat')
        if path.is_file():exact_chat(read(path))
    idle_files=list(R.glob('idle-stage-*.json'));need(len(idle_files)==(1 if result['checks']['strict_idle'] else 0),'Successful strict-idle stage exists only when zero gate passed')
    for path in idle_files:strict_idle(read(path))
    local=local_closure(R/'owned');remote=remote_closure(R/'queries')
    argv=['env','GLM_UNIT=glm53-serve','bash',str(B/'guards/glm_arm.sh'),'--remove']
    need(read(R/'owned/production-remove-owner.json')['argv_sha256']==hashlib.sha256(json.dumps(argv,separators=(',',':')).encode()).hexdigest(),'Only synchronized remove command executed')
    workers={p.name:read(p) for p in R.glob('worker-*-aggregate-*.json')};need(len(workers)==6,'Two snapshots, two chats, idle and remote-cleanup worker aggregates')
    for value in workers.values():aggregate(value)
    final=read(R/'local-aggregate-cleanup.json');aggregate(final)
    need(final['controller_birth_identity_checked'] is True and final['controller_owner_sha256']==sha(R/'controller-owner.json'),'Aggregate anchored to actual saved controller identity')
    need(inventory(R)==files,'Final saved inventory unchanged during audit')
    return dict(schema='GLM53_PRODUCTION_AFTER_SERIAL_V3_PREFILL_FINAL_AUDIT_V1',status='PASS_SAVED_PRODUCTION_RECOVERY_ONLY' if passed else 'AUDITED_COMPLETED_RECOVERY_FAILED_HEALTH_OR_CHECKS',
        root_completion=dict(session=root_session,reported_exit=root_exit,authority='Explicit parent completion signal; no live process scan'),
        source_review=source,recovery_result_sha256=sha(R/'result.json'),recovery_plan_sha256=sha(R/'recovery-plan.json'),
        run=str(R),run_inventory=files,inventory_files=len(files),before=before,after=after,inherited_EX=lease,
        local_owner_cleanup_pairs=local,remote_launch_cleanup_pairs=remote,worker_aggregate_pins={name:sha(R/name) for name in workers},
        controller_owner_sha256=sha(R/'controller-owner.json'),aggregate_cleanup_sha256=sha(R/'local-aggregate-cleanup.json'),
        production_restored=passed,checks=result['checks'],failures=result['failures'],chat_evidence=chat_evidence,
        exact_ready_and_independent_untrimmed42_finishstop=all(result['checks'][key] for key in ('exact_ready42_stop','independent_chat42_stop')),
        strict_idle_zero=result['checks']['strict_idle'],stable_boots_and_benign_dropins_no99=True,all_owner_cleanup_certificates_zero=True,
        production_runtime_attested=False,performance_pass=False,model_quality_pass=False,numerical_control_qualified=False,fleet_exclusive=False,
        source_script_sha256=sha(__file__),this_audit=dict(saved_source_CPU_only=True,live_calls=False,GPU_initialized=False,signals=False,new_freeze=False))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-only',action='store_true');p.add_argument('--completed-root-session',type=int)
    p.add_argument('--root-exit',type=int);p.add_argument('--out',type=Path);args=p.parse_args()
    result=source_review() if args.source_only else final_audit(args.completed_root_session,args.root_exit)
    text=json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if args.out:
        out=args.out;need(out.is_absolute() and '..' not in out.parts and not any(x.is_symlink() for x in (out,*out.parents)),'Safe fresh absolute output')
        need(not any((x/'manifest.json').exists() for x in out.parents) and not out.is_relative_to(R),'No mutation of frozen or saved run')
        fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'w') as stream:stream.write(text);stream.flush();os.fsync(stream.fileno())
        print(json.dumps(dict(status=result['status'],sha256=sha(out)),sort_keys=True))
    else:sys.stdout.write(text)
if __name__=='__main__':main()
