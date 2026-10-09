#!/usr/bin/env python3
"""Prospective parent-owned retained PM4 submission control; no live work in prepare or CPU tests."""
import argparse
import ast
import concurrent.futures
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
sys.dont_write_bytecode=True

G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ORIGINAL_CAMPAIGN=G
W=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
RUNTIME='/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20'
SERVE='/nix/store/db3l1zh8pdaja9plnlxbrchxa9pzyxhj-glm53-serve'
REVISION='6071e7c604d22975805d60211adf86c2616e3ee5'
DERIVER='/nix/store/iblsjymbf0qh8n1kndzxanzdbfvcxcsp-sglang-rocm-gfx1151-0.5.20.drv'
PYTHON='/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
HOSTS=('strix-1','strix-2','strix-3','strix-4')
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ControlMaster=no','-o','ControlPath=none']
REFERENCE=G/'codex/pm4-model-frozen-v3'
REVIEWED=G/'codex/native-parent-frozen-v3'
PLAN_SHA='a9f139e6a71037fc4be235ce8a76e403f37e81b5fa7e772ef4323878f554bbe9'
INVENTORY_SHA='8435f537632f56e48e145d31a7f5a9ab096152baedae6e7ef5fa244ab94e315b'
ENV_SHA='05fd4eb4f33ecd72d54960f24be8edb607abb78e4b136148d580a0e16c7abaea'
OLD_WRAPPER_SHA='ac2982a5ac889c01f1fded79764b9144695944f99e24dff31935256909730c62'
BOUNDS={'install':180,'start':720,'collect':240,'cleanup':90,'remove':360,'ready':600,'snapshot_host':12,'idle':15}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def atom(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as stream:
        json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    temp.replace(path)

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

def caller_lock_attested():
    """Prove the caller inherited the actual exclusive flock open description."""
    target=(G/'cluster.lock').stat();owned_fds=[]
    for entry in Path('/proc/self/fd').iterdir():
        try:row=os.fstat(int(entry.name))
        except OSError:continue
        if (row.st_dev,row.st_ino)==(target.st_dev,target.st_ino):owned_fds.append(int(entry.name))
    if not owned_fds:raise RuntimeError('Inherited caller cluster.lock descriptor required')
    with (G/'cluster.lock').open('r') as separate:
        try:fcntl.flock(separate,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:
            fcntl.flock(separate,fcntl.LOCK_UN)
            raise RuntimeError('Caller exclusive cluster.lock was not held')
    # A separate shared lock must also fail: do not upgrade a caller's shared lease.
    with (G/'cluster.lock').open('r') as shared:
        try:fcntl.flock(shared,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:
            fcntl.flock(shared,fcntl.LOCK_UN)
            raise RuntimeError('Caller must hold an exclusive, not shared, lease')
    for fd in owned_fds:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:continue
        return {'inherited_fd':fd,'device':target.st_dev,'inode':target.st_ino,
                'separate_open_blocked':True,'same_open_description_exclusive':True}
    raise RuntimeError('Only another process holds cluster.lock')

def run_owned(argv,log,timeout,ownership,record_mode=None,depth=None):
    """Hash unknown output before persistence; reserve the leader until group cleanup."""
    ownership.enable_subreaper()
    records=[];reader_errors=[];known={};code=None
    gate_read,gate_write=os.pipe()
    gate='import os,sys;fd=int(sys.argv[1]);go=os.read(fd,1);os.close(fd);assert go==b"G";os.execvp(sys.argv[2],sys.argv[2:])'
    child=subprocess.Popen([sys.executable,'-c',gate,str(gate_read),*argv],pass_fds=(gate_read,),
                           start_new_session=True,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    os.close(gate_read)
    reader=None
    def read_output():
        with log.open('w') as stream:
            for line in iter(lambda:child.stdout.readline(65536),''):
                safe=None
                if record_mode=='snapshot':
                    try:
                        candidate=json.loads(line)
                        assert set(candidate)=={'pid','birth','boot','dropins','unit_fragment_sha256'}
                        assert type(candidate['pid']) is int and type(candidate['birth']) is int
                        assert re.fullmatch('[0-9a-f-]{36}',candidate['boot'])
                        assert re.fullmatch('[0-9a-f]{64}',candidate['unit_fragment_sha256'])
                        assert isinstance(candidate['dropins'],list)
                        for dropin in candidate['dropins']:
                            assert set(dropin)=={'path','sha256'} and dropin['path'].startswith('/run/systemd/system/glm53-serve.service.d/')
                            assert re.fullmatch('[0-9a-f]{64}',dropin['sha256'])
                        safe=candidate
                    except (ValueError,KeyError,TypeError,AssertionError):reader_errors.append('Invalid snapshot output')
                elif record_mode=='cleanup':
                    try:safe=cleanup_record(json.loads(line))
                    except (ValueError,KeyError,TypeError,AssertionError):reader_errors.append('Invalid cleanup output')
                if safe is not None:records.append(safe);stream.write(json.dumps(safe,sort_keys=True)+'\n')
                else:stream.write(json.dumps({'redacted_line_sha256':hashlib.sha256(line.encode()).hexdigest(),'bytes':len(line.encode())})+'\n')
                stream.flush()
    deadline=time.monotonic()+timeout
    try:
        row=ownership.process(child.pid);assert row and row['pgid']==child.pid
        known[child.pid]=row['birth'];atom(log.with_suffix(log.suffix+'.owner.json'),dict(**row,
            argv_sha256=hashlib.sha256(json.dumps(argv,separators=(',',':')).encode()).hexdigest(),executable=Path(argv[0]).name,
            exec_gate='Owned command blocked until this receipt was fsynced'))
        def checked_read_output():
            try:read_output()
            except BaseException as exc:reader_errors.append('Output reader error type: '+type(exc).__name__)
        reader=threading.Thread(target=checked_read_output,daemon=True);reader.start()
        os.write(gate_write,b'G');os.close(gate_write);gate_write=None
        while True:
            ownership.scan(child.pid,known)
            status=os.waitid(os.P_PID,child.pid,os.WEXITED|os.WNOHANG|os.WNOWAIT)
            if status is not None:
                code=status.si_status if status.si_code==os.CLD_EXITED else 128+status.si_status;break
            if time.monotonic()>=deadline:raise subprocess.TimeoutExpired('owned child',timeout)
            time.sleep(.05)
    finally:
        if gate_write is not None:os.close(gate_write)
        try:receipt=ownership.cleanup(child.pid,known)
        except BaseException as exc:
            atom(log.with_suffix(log.suffix+'.cleanup.json'),{'status':'FAIL','error_type':type(exc).__name__,
                'remaining_owned_descendants':'UNPROVEN','leader_not_reaped':True})
            raise
        atom(log.with_suffix(log.suffix+'.cleanup.json'),receipt)
        child.wait(timeout=3)
        if reader is not None:reader.join(timeout=3)
        assert (reader is None or not reader.is_alive()) and receipt['remaining_owned_descendants']==[]
        child.stdout.close()
    if code:raise subprocess.CalledProcessError(code,'owned child')
    if reader_errors:raise RuntimeError(reader_errors[0])
    return records


def cleanup_record(value):
    """Retain only numeric process identities; never save a remote command line."""
    assert isinstance(value,list)
    result=[]
    def numeric(row):
        assert set(row)=={'pid','state','pgid','birth','command'}
        assert all(type(row[k]) is int and row[k]>0 for k in ('pid','pgid','birth'))
        assert type(row['state']) is str and re.fullmatch('[A-ZIt]',row['state'])
        assert type(row['command']) is str
        return {**{k:row[k] for k in ('pid','state','pgid','birth')},
                'command_sha256':hashlib.sha256(row['command'].encode()).hexdigest()}
    for row in value:
        assert set(row)=={'owner','remaining'} and isinstance(row['remaining'],list)
        result.append({'owner':numeric(row['owner']),'remaining':[numeric(r) for r in row['remaining']]})
    return result


def source_functions(path,names):
    source=path.read_text();tree=ast.parse(source)
    found={n.name:ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names}
    assert set(found)==set(names)
    return '\n\n'.join(found[name] for name in names)+'\n'


def package_proof(out):
    """Read actual output/derivation/source pins. Do not import Torch or initialize HIP."""
    raw=subprocess.check_output(['nix','derivation','show',DERIVER],text=True)
    document=json.loads(raw);derivation=next(iter(document['derivations'].values()))
    env=derivation['env'];assert env['out']==RUNTIME
    post=env['postInstall'];patches={}
    for name in ('0039-glm53-absolute-checkpoint-grid.patch','0060-glm53-cache-depth-diagnostic.patch'):
        matches=re.findall(r'/nix/store/[a-z0-9]{32}-'+re.escape(name),post)
        assert len(matches)==1
        path=Path(matches[0]);relative='pkgs/sglang/glm53/patches/'+name
        git_bytes=subprocess.check_output(['git','-C',str(W),'show',REVISION+':'+relative])
        assert hashlib.sha256(git_bytes).hexdigest()==sha(path)
        patches[name]={'runtime_derivation_patch':str(path),'sha256':sha(path),'git_path':relative,'revision':REVISION}
    receipts={}
    for kind in ('grid','diagnostic'):
        source=G/f'codex/checkpoint-grid-package-{kind}.json'
        data=json.loads(source.read_text());assert data['status']=='PASS' and data['GPU'] is False
        receipt=data['receipt'];assert receipt['gpu_initialized'] is False
        if kind=='grid':assert receipt['runtime']==RUNTIME
        for relative,digest in receipt['source_inventory'].items():
            assert sha(Path(RUNTIME)/'lib/python3.13/site-packages/sglang/srt'/relative)==digest
        shutil.copy2(source,out/f'package-{kind}-cpu.json');receipts[kind]=sha(source)
    proof={'runtime':RUNTIME,'deriver':DERIVER,'derivation_file_sha256':sha(Path(DERIVER)),
        'revision':REVISION,'revision_link':'0039/0060 patch bytes match this Git revision and the output derivation; actual installed source hashes match CPU receipts',
        'whole_build_git_revision_claim':False,'patches':patches,'package_cpu_receipts':receipts,
        'GPU_initialized':False,'live_model_correctness':'UNASSESSED'}
    atom(out/'package-source-proof.json',proof)
    return proof


def qualified_plan(plan,expected):
    assert plan['runtime']==RUNTIME and plan['serve']==SERVE
    assert expected['GLM_RUNTIME']==RUNTIME and expected['GLM_PM4']=='1' and expected['GLM_CUDA_GRAPH']=='1'
    assert expected['SGLANG_GLM53_ADAPTIVE_PREFILL']=='1' and expected['SGLANG_GLM53_INDEXER_16K_GRAPH']=='1'
    assert expected['SGLANG_GLM53_GRAPH_TIMING']=='1' and expected['SPT_NOENV']=='1'
    assert not any(re.search('API_KEY|PASSWORD|SECRET|AUTH|CREDENTIAL',key) for key in expected)
    assert all(type(k) is str and type(v) is str for k,v in expected.items())
    root=Path(plan['remote_code_root']);assert root.parent==Path('/run/glm53-pm4-model-proof') and re.fullmatch('[0-9a-f]{12}',root.name)
    assert expected['GLM_SERVE_BIN']==str(root/'pm4_graph_serve.sh')
    assert expected['GLM_PM4_PROOF_SERVE']==SERVE+'/bin/glm53-serve'
    collector=plan['private_collector_template']
    assert collector[:2]==['--campaign-lock-held','--pm4-proof-arm']
    assert collector[collector.index('--runtime')+1]==RUNTIME
    assert collector[collector.index('--remote-code-root')+1]==str(root)
    assert collector[collector.index('--max-tokens')+1]=='64' and collector[collector.index('--repeats')+1]=='2'
    return collector


def prepare(args):
    reference=args.reference.resolve();reviewed=args.reviewed.resolve()
    assert sha(reference/'plan.json')==PLAN_SHA and sha(reference/'source-inventory.json')==INVENTORY_SHA
    assert sha(reference/'expected-env.json')==ENV_SHA
    assert sha(ORIGINAL_CAMPAIGN/'codex/pm4-model-arm.py')==OLD_WRAPPER_SHA
    inventory=json.loads((reference/'source-inventory.json').read_text());assert len(inventory)==17
    for name,row in inventory.items():assert sha(reference/'src'/name)==row['sha256']
    assert sha(reviewed/'manifest.json')=='0bc897d2b4fffa1779cfaf7e12d9026af1dc55a0b7364e5fbb70fb2b4d4f44b2'
    native_manifest=json.loads((reviewed/'manifest.json').read_text())
    for name,digest in native_manifest['files'].items():assert sha(reviewed/name)==digest
    original=json.loads((reference/'plan.json').read_text());expected=json.loads((reference/'expected-env.json').read_text())
    assert expected['GLM_PM4']=='1' and expected['GLM_RUNTIME']==original['runtime']
    assert original['proof_kernel_uprobe_cap_seconds']==30 and original['SDK_attach_or_activity_callbacks_enabled'] is False
    assert original['timings_only_after_observers_removed'] is True
    old_collector=shlex.split(original['commands_inside_parent_restoration_trap']['collect_native_control'])
    assert old_collector[:5]==['timeout','--signal=TERM','--kill-after=20','180','python3']
    out=args.out.resolve();out.mkdir();src=out/'src';src.mkdir()
    shutil.copytree(reference,out/'pm4',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    helper=module('prospective_pm4_prepare',Path(__file__).with_name('prepare_inputs.py'))
    changes=helper.private_sources(reference,reviewed,out/'pm4/src')
    for name in ('guards.py','owned-process.py','pm4_owned.py','pm4_redaction.py','prepare_inputs.py','test-parent.py'):
        shutil.copy2(Path(__file__).with_name(name),src/name)
    shutil.copy2(Path(__file__),src/'parent-arm.py')
    for name in ('glm_arm.sh','glm_rank.sh','pm4-bootstrap/sitecustomize.py'):
        (src/name).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(reviewed/'src'/name,src/name)
    guard=src/'guards.py';text=guard.read_text()
    text=text.replace("print(json.dumps({'pid':pid,'birth':born,'boot':boot,'dropins':dropins}))",
        "fragment=Path(subprocess.check_output(['systemctl','show',unit,'-p','FragmentPath','--value'],text=True).strip())\nassert fragment.is_file()\nprint(json.dumps({'pid':pid,'birth':born,'boot':boot,'dropins':dropins,'unit_fragment_sha256':hashlib.sha256(fragment.read_bytes()).hexdigest()}))")
    guard.write_text(text)
    for relative in ('package-grid-cpu.json','package-diagnostic-cpu.json','package-source-proof.json'):
        shutil.copy2(reviewed/relative,out/relative)
    proof=json.loads((out/'package-source-proof.json').read_text());assert proof['runtime']==RUNTIME
    for kind in ('grid','diagnostic'):
        data=json.loads((out/f'package-{kind}-cpu.json').read_text());assert data['status']=='PASS' and data['GPU'] is False
        for relative,digest in data['receipt']['source_inventory'].items():
            assert sha(Path(RUNTIME)/'lib/python3.13/site-packages/sglang/srt'/relative)==digest
    binaries=original['model_runtime_binaries']
    for row in binaries.values():assert sha(Path(row['path']))==row['sha256']
    symbols=helper.elf_symbols(Path(binaries['CLR']['path']),[0x188070,0x633110])
    installed=json.loads((out/'pm4/source-inventory.json').read_text())
    for file in (out/'pm4/src').iterdir():
        if file.is_file():installed[file.name]={'sha256':sha(file),'remote_install':file.name in (
            'pm4_graph_serve.sh','pm4_model_remote.py','pm4_model_check.py','pm4_model_proof.bt','graph_attach_control.py',
            'pm4_owned.py','pm4_redaction.py','owned-process.py')}
    atom(out/'pm4/source-inventory.json',installed)
    expected['GLM_RUNTIME']=RUNTIME;expected['GLM_PM4_PROOF_SERVE']=SERVE+'/bin/glm53-serve'
    root_hash=hashlib.sha256(json.dumps({'remote_files':{k:v for k,v in installed.items() if v['remote_install']},
        'expected_without_wrapper':{k:v for k,v in expected.items() if k!='GLM_SERVE_BIN'}},sort_keys=True).encode()).hexdigest()[:12]
    root='/run/glm53-pm4-model-proof/'+root_hash;expected['GLM_SERVE_BIN']=root+'/pm4_graph_serve.sh'
    plan=original.copy();plan.update(runtime=RUNTIME,serve=SERVE,remote_code_root=root,expected_env_file=str(out/'pm4/expected-env.json'),
        reference_native_bundle=str(reviewed),startup_diagnostics='Original flags/readiness caps; observer stdout protocol-filtered, stderr/GDB hashed on node; gated PID/birth ownership before exec',
        commands_inside_parent_restoration_trap={'execute_only_via_private_parent':str(out/'src/parent-arm.py')},
        restoration=['Frozen parent independently attempts remote observer cleanup, remove, exact42, all four snapshots and four-key idle under the inherited exclusive lease'])
    collector=old_collector[6:]
    collector[collector.index('--runtime')+1]=RUNTIME
    collector[collector.index('--remote-code-root')+1]=root
    collector[collector.index('--expected-env')+1]=str(out/'pm4/expected-env.json')
    plan['private_collector_template']=collector
    inputs=out/'inputs';inputs.mkdir();prompt=Path(collector[collector.index('--prompt-file')+1]);shutil.copy2(prompt,inputs/'code16k.txt')
    atom(out/'original-plan.json',original);atom(out/'original-inventory.json',inventory);atom(out/'original-env.json',json.loads((reference/'expected-env.json').read_text()))
    atom(out/'pm4/expected-env.json',expected);atom(out/'pm4/plan.json',plan);qualified_plan(plan,expected)
    atom(out/'source-deltas.json',changes)
    atom(out/'probe-source-receipt.json',{'original_plan_sha256':PLAN_SHA,'original_inventory_sha256':INVENTORY_SHA,'old_wrapper_sha256':OLD_WRAPPER_SHA,
        'probe_sha256':sha(out/'pm4/src/pm4_model_proof.bt'),'parser_sha256':sha(out/'pm4/src/pm4_model_check.py'),
        'exact_probe_and_parser_bytes_preserved':True,'model_runtime_binaries':binaries,'actual_ELF_function_symbols':symbols,
        'uprobe_attachpoints':['uprobe:0x188070','uretprobe:0x633110','uretprobe:0x188070'],
        'readiness':'exactly7 attached probes plus PM4_PROOF_READY BEGIN marker;20s readiness cap;30s BPF interval cap',
        'scope':'CPU retained-submission proof inside GraphExecSegmented::Run only; no GPU duration/kernel/DAG/retained-fraction/completion proof',
        'instrumented_requests_are_performance_controls':False,'timings_only_after_all_observers_removed':True,
        'runtime_rebinding':{'original_runtime':original['runtime'],'prospective_runtime':RUNTIME,'original_serve':original['serve'],'prospective_serve':SERVE},
        'cluster_actions':False})
    files={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}
    atom(out/'manifest.json',{'schema':3,'runtime':RUNTIME,'serve':SERVE,'revision':REVISION,'files':files,
        'original_pm4_plan_sha256':PLAN_SHA,'original_pm4_inventory_sha256':INVENTORY_SHA,'original_pm4_env_sha256':ENV_SHA,
        'reviewed_native_manifest_sha256':sha(reviewed/'manifest.json'),'bounds_seconds':BOUNDS,'optional_cache_helper':None,
        'scope':'Limited PM4 CPU retained-submission proof plus post-observer unprofiled controls; numerical equivalence and winner utilization UNASSESSED',
        'executed':False})
    return out


def verify_bundle(bundle):
    manifest=json.loads((bundle/'manifest.json').read_text())
    assert manifest['schema']==3 and manifest['runtime']==RUNTIME and manifest['serve']==SERVE and manifest['revision']==REVISION
    assert manifest['original_pm4_plan_sha256']==PLAN_SHA and manifest['original_pm4_inventory_sha256']==INVENTORY_SHA
    assert manifest['original_pm4_env_sha256']==ENV_SHA and manifest['optional_cache_helper'] is None
    assert manifest['bounds_seconds']==BOUNDS
    for name,digest in manifest['files'].items():
        path=bundle/name;assert path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(bundle)
        assert sha(path)==digest,name
    assert sha(Path(__file__))==manifest['files']['src/parent-arm.py']
    return manifest


def execution_plan(bundle,out):
    original=json.loads((bundle/'pm4/plan.json').read_text());expected=json.loads((bundle/'pm4/expected-env.json').read_text())
    collector=qualified_plan(original,expected);pm4=out/'bundle/pm4';src=out/'bundle/src'
    plan=json.loads(json.dumps(original));plan['expected_env_file']=str(pm4/'expected-env.json')
    collector=[PYTHON,str(pm4/'src/pm4_model_capture.py'),*collector]
    collector[collector.index('--expected-env')+1]=str(pm4/'expected-env.json')
    collector[collector.index('--prompt-file')+1]=str(out/'bundle/inputs/code16k.txt')
    collector[collector.index('--out')+1]=str(out/'capture')
    extras=[plan['serve'],plan['bpftrace_closure'],plan['startup_diagnostic_closure'],
        *(str(Path(row['path']).parents[1]) for row in plan['model_runtime_binaries'].values())]
    launch=['env','GLM_UNIT=glm53-serve','GLM_WAIT=600','GLM_COPY_PATHS='+' '.join(extras),'bash',str(src/'glm_arm.sh'),plan['runtime'],
        *(key+'='+value for key,value in sorted(expected.items()) if key!='GLM_RUNTIME')]
    installer=[PYTHON,str(pm4/'src/install_pm4_model.py'),'--campaign-lock-held','--plan',str(out/'execution-plan.json')]
    plan.update({'original_plan_sha256':PLAN_SHA,'original_inventory_sha256':INVENTORY_SHA,
        'original_env_sha256':ENV_SHA,'private_bundle_manifest_sha256':sha(bundle/'manifest.json'),'revision':REVISION,
        'actual_closure_copy_paths':[plan['runtime'],*extras],'private_installer_argv':installer,
        'private_launch_argv':launch,'private_collector_argv':collector,'optional_cache_helper':None,
        'arithmetic_quality':'UNASSESSED','bounds_seconds':BOUNDS})
    plan['commands_inside_parent_restoration_trap']={'install_helpers_and_verify_hashes':shlex.join(installer),
        'launch_PM4_arm':shlex.join(launch),'collect_PM4_control':shlex.join(collector),
        'cleanup_before_service_restore':'Frozen parent owns numeric observer cleanup'}
    atom(out/'execution-plan.json',plan);return plan


def install(plan_path):
    plan=json.loads(plan_path.read_text());paths=plan['actual_closure_copy_paths']
    assert paths[:2]==[RUNTIME,SERVE] and len(paths)==6
    assert paths[2:4]==[plan['bpftrace_closure'],plan['startup_diagnostic_closure']]
    assert paths[4:]==[str(Path(row['path']).parents[1]) for row in plan['model_runtime_binaries'].values()]
    assert all(re.fullmatch('/nix/store/[a-z0-9]{32}-[A-Za-z0-9._+-]+',p) for p in paths)
    def copy(host):subprocess.run(['nix','copy','--to','ssh://root@'+host,*paths],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(copy,HOSTS))
    command=plan['private_installer_argv'];assert command[0]==PYTHON and command[-1]==str(plan_path)
    assert Path(command[1])==plan_path.parent/'bundle/pm4/src/install_pm4_model.py'
    os.execv(command[0],command)


def execute(args):
    bundle=args.bundle.resolve();manifest=verify_bundle(bundle)
    assert re.fullmatch('codex-[a-z0-9_-]+',args.label)
    lease=caller_lock_attested()  # Before any child execution or candidate mutation.
    out=G/'runs'/args.label;out.mkdir();atom(out/'caller-lock.json',lease)
    shutil.copytree(bundle,out/'bundle');src=out/'bundle/src'
    support=module('native_parent_guards',src/'guards.py');ownership=module('native_parent_ownership',src/'owned-process.py')
    plan=execution_plan(bundle,out)
    shutil.copy2(out/'bundle/pm4/expected-env.json',out/'expected-env.json')
    expected=json.loads((out/'expected-env.json').read_text())
    (out/'arm.txt').write_text('RUNTIME='+plan['runtime']+'\nREVISION='+manifest['revision']+'\n'+''.join(k+'='+v+'\n' for k,v in sorted(expected.items())))
    atom(out/'frozen-sha256.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})
    def run(argv,name,timeout,mode=None):return run_owned(argv,out/name,timeout,ownership,mode)
    def snapshot(label):
        rows={};errors=[]
        # Attempt all four hosts even if a previous snapshot fails.
        for host in HOSTS:
            try:
                values=run([*SSH,host,shlex.join(['sudo','-n',PYTHON,'-c',support.SNAPSHOT])],label+'-'+host+'.jsonl',BOUNDS['snapshot_host'],'snapshot')
                assert len(values)==1;rows[host]=values[0]
            except BaseException as exc:errors.append({'host':host,'error_type':type(exc).__name__})
        atom(out/(label+'.json'),{'nodes':rows,'errors':errors})
        assert not errors and set(rows)==set(HOSTS),'Four-node snapshot unproven'
        return rows
    def remote_cleanup():
        path=out/'capture/capture.json'
        if not path.exists():
            atom(out/'remote-cleanup.json',{'status':'NOT_STARTED','manifest_absent_before_owner_start':True,'remaining':[]});return True
        data=json.loads(path.read_text());owners=data['remote_owners'];root=Path(data['remote_code_root'])
        assert root==Path(plan['remote_code_root']) and set(owners)==set(HOSTS)
        results={};errors=[]
        for host in HOSTS:
            try:
                owner=owners[host];assert set(owner)=={'rank','out','python','privileged_attach_owner','helper'} and owner['helper']=='pm4_model_remote.py'
                assert owner['rank']=={'strix-3':0,'strix-4':1,'strix-2':2,'strix-1':3}[host] and owner['privileged_attach_owner'] is True
                assert owner['python']==RUNTIME+'/bin/sglang-python'
                path=Path(owner['out']);assert path.parent==Path('/mnt/Home/services/glm53-campaign')/host/'prof'
                assert re.fullmatch('pm4-model-[0-9a-f]{32}',path.name)
                command=['sudo','-n','--',owner['python'],str(root/'pm4_model_remote.py'),'cleanup','--rank',str(owner['rank']),
                    '--expected',str(root/'expected-env.json'),'--out',str(path)]
                values=run([*SSH,host,shlex.join(command)],'remote-cleanup-'+host+'.jsonl',20,'cleanup')
                assert len(values)==1 and all(not row['remaining'] for row in values[0]);results[host]=values[0]
            except BaseException as exc:errors.append({'host':host,'error_type':type(exc).__name__})
        okay=not errors and set(results)==set(HOSTS)
        atom(out/'remote-cleanup.json',{'status':'PASS' if okay else 'FAIL','nodes':results,'errors':errors})
        return okay
    before=None;mutation_attempted=False;result=1;failures=[]
    checks={'restored_exact42':False,'final_four_key_idle':False,'same_four_boots':False,
        'benign_dropins_unchanged':False,'experimental99_absent_four_nodes':False,'production_unit_source_unchanged':False,
        'owned_cleanup_zero':False,'remote_observer_cleanup_zero':False}
    def interrupted(signum,frame):raise RuntimeError('Parent interrupted')
    old_signals={s:signal.getsignal(s) for s in (signal.SIGTERM,signal.SIGINT)}
    for signum in old_signals:signal.signal(signum,interrupted)
    try:
        support.idle(out/'idle-before.json');before=snapshot('before')
        # Even an installer that fails partway receives the full restoration sequence.
        mutation_attempted=True
        run([PYTHON,str(src/'parent-arm.py'),'install','--plan',str(out/'execution-plan.json')],'install.jsonl',BOUNDS['install'])
        run(plan['private_launch_argv'],'launch.jsonl',BOUNDS['start'])
        support.wait_idle(out/'idle-candidate.json',BOUNDS['idle'])
        run(plan['private_collector_argv'],'capture.jsonl',BOUNDS['collect'])
        report=json.loads((out/'capture/capture.json').read_text());assert report['complete'] is True,'PM4 submission proof incomplete'
        assert set(report['targets'])==set(HOSTS)
        for host,target in report['targets'].items():
            assert target['program_sha256']==manifest['files']['pm4/src/pm4_model_proof.bt']
            assert target['expected_environment']['GLM_RUNTIME']==RUNTIME
            for label,row in plan['model_runtime_binaries'].items():
                assert target['exact_runtime'][label]['sha256']==row['sha256']
        source_checks=json.loads((out/'installed-helper-hashes.json').read_text());assert set(source_checks)==set(HOSTS)
        declared=json.loads((out/'bundle/pm4/source-inventory.json').read_text())
        for host,row in source_checks.items():
            for name,metadata in declared.items():
                if metadata['remote_install']:assert row['hashes'][name]==metadata['sha256']
        result=0
    except BaseException as exc:failures.append({'phase':'candidate','error_type':type(exc).__name__})
    finally:
        for signum in old_signals:signal.signal(signum,signal.SIG_IGN)
        try:checks['remote_observer_cleanup_zero']=remote_cleanup()
        except BaseException as exc:failures.append({'phase':'remote-cleanup','error_type':type(exc).__name__})
        if mutation_attempted:
            try:run(['env','GLM_UNIT=glm53-serve','bash',str(src/'glm_arm.sh'),'--remove'],'remove.jsonl',BOUNDS['remove'])
            except BaseException as exc:failures.append({'phase':'remove','error_type':type(exc).__name__})
        # Readiness is independent of remove status. No child/output failure skips it.
        deadline=time.monotonic()+(BOUNDS['ready'] if mutation_attempted else 25)
        while time.monotonic()<deadline:
            try:
                support.chat42(out/'production-chat.json',timeout=min(25,max(.001,deadline-time.monotonic())))
                checks['restored_exact42']=True;break
            except Exception:time.sleep(min(2,max(0,deadline-time.monotonic())))
        if not checks['restored_exact42']:failures.append({'phase':'chat42','error_type':'NoExact42'})
        try:
            after=snapshot('after');checks['experimental99_absent_four_nodes']=True
            assert before is not None
            checks['same_four_boots']=all(before[h]['boot']==after[h]['boot'] for h in HOSTS)
            checks['benign_dropins_unchanged']=all(before[h]['dropins']==after[h]['dropins'] for h in HOSTS)
            checks['production_unit_source_unchanged']=all(before[h]['unit_fragment_sha256']==after[h]['unit_fragment_sha256'] for h in HOSTS)
        except BaseException as exc:failures.append({'phase':'final-snapshot','error_type':type(exc).__name__})
        try:support.wait_idle(out/'idle-after-restored-chat.json',BOUNDS['idle']);checks['final_four_key_idle']=True
        except BaseException as exc:failures.append({'phase':'final-idle','error_type':type(exc).__name__})
        receipts=[json.loads(p.read_text()) for p in out.glob('*.cleanup.json')]
        checks['owned_cleanup_zero']=bool(receipts) and len(receipts)==len(list(out.glob('*.owner.json'))) and all(r['status']=='PASS' and r['remaining_owned_descendants']==[] and r['leader_reserved_until_cleanup'] for r in receipts)
        if failures or not all(checks.values()):result=1
        atom(out/'parent-result.json',{'exit':result,'failures':failures,'checks':checks,'original_pm4_plan_sha256':PLAN_SHA,
            'execution_plan_sha256':sha(out/'execution-plan.json'),'frozen_manifest_sha256':sha(bundle/'manifest.json'),
            'arithmetic_quality':'UNASSESSED','performance_claim':False,'caller_lease_required_through_return':True})
        for signum,value in old_signals.items():signal.signal(signum,value)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path,default=REFERENCE);p.add_argument('--reviewed',type=Path,default=REVIEWED)
    r=sub.add_parser('run');r.add_argument('--bundle',type=Path,required=True);r.add_argument('--label',required=True);r.add_argument('--campaign-lock-held',action='store_true',required=True)
    i=sub.add_parser('install');i.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='prepare':print(json.dumps({'prepared':str(prepare(args)),'executed':False}));return 0
    if args.action=='install':install(args.plan.resolve());return 0
    return execute(args)


if __name__=='__main__':raise SystemExit(main())
