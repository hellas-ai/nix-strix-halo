#!/usr/bin/env python3
"""Frozen parent-owned native HIP control. Prepare/CPU checks perform no cluster work."""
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
REFERENCE=G/'codex/native-profile-frozen-v10'
REVIEWED=G/'codex/corrected-cache-frozen-v4'
PLAN_SHA='fb7f51f3c05b098487b1aad86f68015308a4f45b812273480f3abf2150da543a'
INVENTORY_SHA='93d38f66e9aad7353f1249819e2b1d21b0a38dac6a3aeb079128b79aa689d032'
ENV_SHA='94bde437a7311b94ac66eb17f816fd9154f3ac99e45bea9bc9e3ea22651c5de8'
BOUNDS={'install':180,'start':720,'collect':300,'cleanup':90,'remove':360,'ready':600,'snapshot_host':12,'idle':15}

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
                        assert set(candidate)=={'pid','birth','boot','dropins'}
                        assert type(candidate['pid']) is int and type(candidate['birth']) is int
                        assert re.fullmatch('[0-9a-f-]{36}',candidate['boot'])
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
    assert expected['GLM_RUNTIME']==RUNTIME and expected['GLM_PM4']=='0' and expected['GLM_CUDA_GRAPH']=='1'
    assert expected['SGLANG_GLM53_ADAPTIVE_PREFILL']=='1' and expected['SGLANG_GLM53_INDEXER_16K_GRAPH']=='1'
    assert expected['SGLANG_GLM53_GRAPH_TIMING']=='1' and expected['SPT_NOENV']=='1'
    assert not any(re.search('API_KEY|PASSWORD|SECRET|AUTH|CREDENTIAL',key) for key in expected)
    assert all(type(k) is str and type(v) is str for k,v in expected.items())
    root=Path(plan['remote_code_root']);assert root.parent==Path('/run/glm53-native-profile') and re.fullmatch('[0-9a-f]{12}',root.name)
    assert expected['GLM_SERVE_BIN']==str(root/'native_graph_serve.sh')
    assert expected['GLM_NATIVE_PROFILE_SERVE']==SERVE+'/bin/glm53-serve'
    assert expected['TMPDIR']==expected['ROCPROF_TMPDIR']==str(root/'target-tmp')
    assert re.fullmatch('/nix/store/[a-z0-9]{32}-therock-rocm-from-source-gfx1151-full-10[.]0',plan['sdk'])
    commands=plan['commands_inside_parent_restoration_trap']
    launch=shlex.split(commands['launch_native_arm']);index=launch.index('bash')
    assert launch[:index]==['env','GLM_COPY_PATHS='+SERVE+' '+plan['sdk'],'GLM_WAIT=600']
    assert launch[index+1:index+3]==[str(ORIGINAL_CAMPAIGN/'glm_arm.sh'),RUNTIME]
    settings=dict(part.split('=',1) for part in launch[index+3:])
    assert len(settings)==len(launch[index+3:]) and settings=={k:v for k,v in expected.items() if k!='GLM_RUNTIME'}
    collector=shlex.split(commands['collect_native_control'])
    assert collector[:5]==['timeout','--signal=TERM','--kill-after=20','300','python3']
    assert collector[5].endswith('/src/profile_native_capture.py')
    assert collector[6:8]==['--campaign-lock-held','--native-profile-arm']
    assert collector[collector.index('--runtime')+1]==RUNTIME
    assert collector[collector.index('--remote-code-root')+1]==str(root)
    assert collector[collector.index('--max-tokens')+1]=='64'
    return collector


def prepare(args):
    reference=args.reference.resolve();reviewed=args.reviewed.resolve()
    assert sha(reference/'plan.json')==PLAN_SHA and sha(reference/'source-inventory.json')==INVENTORY_SHA
    assert sha(reference/'expected-env.json')==ENV_SHA
    inventory=json.loads((reference/'source-inventory.json').read_text())
    assert len(inventory)==12
    for name,row in inventory.items():assert sha(reference/'src'/name)==row['sha256']
    old_manifest=json.loads((reviewed/'manifest.json').read_text())
    for name,digest in old_manifest['files'].items():assert sha(reviewed/name)==digest
    plan=json.loads((reference/'plan.json').read_text());expected=json.loads((reference/'expected-env.json').read_text())
    collector=qualified_plan(plan,expected)
    out=args.out.resolve();out.mkdir();src=out/'src';src.mkdir()
    shutil.copytree(reference,out/'native',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ('glm_arm.sh','glm_rank.sh','pm4-bootstrap/sitecustomize.py'):
        (src/name).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(reviewed/'src'/name,src/name)
    assert 'copy-$1.log' not in (src/'glm_arm.sh').read_text()
    assert '"$(dirname "$0")" "$R"' in (src/'glm_arm.sh').read_text()
    shutil.copy2(Path(__file__),src/'parent-arm.py')
    tests=Path(__file__).with_name('test_native_parent_v2.py')
    if not tests.exists():tests=Path(__file__).with_name('test-parent.py')
    shutil.copy2(tests,src/'test-parent.py')
    guard=reviewed/'src/checkpoint-support.py';text=guard.read_text();tree=ast.parse(text)
    snapshot=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SNAPSHOT' for t in n.targets))
    guard_text='import hashlib,json,os,shutil,time,urllib.request\nfrom pathlib import Path\n'+ast.get_source_segment(text,snapshot)+'\n'
    guard_text+=source_functions(guard,('idle','wait_idle','chat42'))
    guard_text=guard_text.replace('else repr(last)','else type(last).__name__').replace('{last!r}','{type(last).__name__}')
    guard_text=guard_text.replace("=='42',data","=='42','Exact42 content required'")
    (src/'guards.py').write_text(guard_text)
    own=reviewed/'src/owned-process.py'
    own_text='import ctypes,os,signal,time\nfrom pathlib import Path\n'+source_functions(own,('process','scan','signal_exact','cleanup'))
    # Become the reaper for double-forked/setsid survivors. Never reap the reserved leader.
    own_text+= '''\ndef enable_subreaper():
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(36,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'Cannot establish child subreaper')
    flag=ctypes.c_int()
    if libc.prctl(37,ctypes.byref(flag),0,0,0)!=0 or flag.value!=1:raise RuntimeError('Child subreaper not proven')

def reap_orphans(leader,known):
    for pid,born in list(known.items()):
        row=process(pid)
        if pid!=leader and row and row['birth']==born and row['state']=='Z' and row['ppid']==os.getpid():
            try:os.waitpid(pid,os.WNOHANG)
            except ChildProcessError:pass
'''
    old="r['pgid']==leader or r['session']==leader or known.get(pid)==r['birth']"
    assert own_text.count(old)==1
    own_text=own_text.replace(old,old+" or (r['ppid']==os.getpid() and known.get(leader) is not None and r['birth']>=known[leader])")
    own_text=own_text.replace('            owned=scan(leader,known)','            reap_orphans(leader,known)\n            owned=scan(leader,known)')
    own_text=own_text.replace('        owned=scan(leader,known)\n        if not any','        reap_orphans(leader,known)\n        owned=scan(leader,known)\n        if not any')
    (src/'owned-process.py').write_text(own_text)
    # Explicit local delta, with original-v10 inventory retained. No frozen v10 file changes.
    capture=out/'native/src/profile_native_capture.py';original=capture.read_text()
    needle="stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)"
    assert original.count(needle)==1
    modified=original.replace(needle,"stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True,text=True,encoding='utf-8',errors='replace')\n        self.owner_log_error_type=None\n        def record_owner():\n            try:\n                for line in iter(lambda:self.process.stdout.readline(65536),''):\n                    self.log.write(json.dumps({'redacted_line_sha256':hashlib.sha256(line.encode()).hexdigest(),'bytes':len(line.encode())})+'\\n')\n                    self.log.flush()\n            except BaseException as exc:self.owner_log_error_type=type(exc).__name__\n        self.log_reader=threading.Thread(target=record_owner,daemon=True)\n        self.log_reader.start()")
    modified=modified.replace('            self.log.close()',"            self.log_reader.join(timeout=3)\n            assert not self.log_reader.is_alive(),'Owner log reader did not drain'\n            self.process.stdout.close()\n            self.log.close()\n            assert self.owner_log_error_type is None,'Owner log reader failed'")
    modified=modified.replace("result={'cleanup_error':repr(exc)}","result={'cleanup_error_type':type(exc).__name__}")
    capture.write_text(modified)
    checks=out/'native/src/profile_native_cpu_check.py';check_text=checks.read_text()
    assert check_text.count('def close(self):pass')==1
    check_text=check_text.replace('def close(self):pass',"def __init__(self):self.text=''\n        def write(self,value):self.text+=value\n        def flush(self):pass\n        def close(self):pass")
    assert check_text.count('calls.append((command,kwargs)) or object()')==1
    check_text=check_text.replace('calls.append((command,kwargs)) or object()',"calls.append((command,kwargs)) or SimpleNamespace(stdout=io.StringIO('OWNER_PRIVATE_CANARY\\n'))")
    check_text=check_text.replace('    try:owner.start()','    try:\n        owner.start();owner.log_reader.join(timeout=3)\n        assert not owner.log_reader.is_alive() and owner.owner_log_error_type is None\n        assert \'OWNER_PRIVATE_CANARY\' not in owner.log.text and \'redacted_line_sha256\' in owner.log.text')
    checks.write_text(check_text)
    copied_inventory=json.loads((out/'native/source-inventory.json').read_text())
    copied_inventory['profile_native_capture.py']['sha256']=sha(capture)
    copied_inventory['profile_native_cpu_check.py']['sha256']=sha(checks)
    atom(out/'native/source-inventory.json',copied_inventory)
    prompt=Path(collector[collector.index('--prompt-file')+1]);inputs=out/'inputs';inputs.mkdir()
    shutil.copy2(prompt,inputs/'code16k.txt')
    proof=package_proof(out)
    atom(out/'source-deltas.json',{'profile_native_capture.py':{'original_sha256':inventory['profile_native_capture.py']['sha256'],
        'private_sha256':sha(capture),'changes':['Hash remote-owner output before local persistence','Record cleanup error type only','Drain reader and fail on reader error']},
        'profile_native_cpu_check.py':{'original_sha256':inventory['profile_native_cpu_check.py']['sha256'],
            'private_sha256':sha(checks),'changes':['Adapt existing command-only mock to a real stdout/log interface and assert private owner log canary excluded']},
        'guards.py':'Selected actual reviewed guard functions; redact assertion/error message only',
        'owned-process.py':'Selected actual numeric ownership methods; add subreaper + orphan reap excluding reserved leader + adopted-child discovery',
        'caller_lock_attested':'Reviewed same-open-description proof plus rejection of shared leases'})
    files={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}
    atom(out/'manifest.json',{'schema':2,'runtime':RUNTIME,'serve':SERVE,'revision':REVISION,
        'native_reference':str(reference),'original_native_plan_sha256':PLAN_SHA,'original_native_inventory_sha256':INVENTORY_SHA,
        'original_expected_env_sha256':ENV_SHA,'reviewed_parent_manifest_sha256':sha(reviewed/'manifest.json'),
        'files':files,'bounds_seconds':BOUNDS,'package_source_proof_sha256':sha(out/'package-source-proof.json'),
        'optional_cache_helper':None,'scope':'Native HIP kernel attribution control with profiler overhead; arithmetic quality UNASSESSED',
        'executed':False,'cluster_actions_in_prepare':False})
    return out


def verify_bundle(bundle):
    manifest=json.loads((bundle/'manifest.json').read_text())
    assert manifest['schema']==2 and manifest['runtime']==RUNTIME and manifest['serve']==SERVE and manifest['revision']==REVISION
    assert manifest['original_native_plan_sha256']==PLAN_SHA and manifest['original_native_inventory_sha256']==INVENTORY_SHA
    assert manifest['original_expected_env_sha256']==ENV_SHA and manifest['optional_cache_helper'] is None
    assert manifest['bounds_seconds']==BOUNDS
    for name,digest in manifest['files'].items():
        path=bundle/name;assert path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(bundle)
        assert sha(path)==digest,name
    assert sha(Path(__file__))==manifest['files']['src/parent-arm.py'],'Executing parent source differs from frozen bundle'
    return manifest


def execution_plan(bundle,out):
    original=json.loads((bundle/'native/plan.json').read_text());expected=json.loads((bundle/'native/expected-env.json').read_text())
    collector=qualified_plan(original,expected)
    native=out/'bundle/native';src=out/'bundle/src'
    reference=Path(original['expected_env_file']).parent
    # Rebind only declared local helper/input/output paths. Remote source paths stay exact.
    plan=json.loads(json.dumps(original).replace(str(reference),str(native)))
    plan['reference_arm']=str(native/'reference-arm.txt')
    plan['expected_env_file']=str(native/'expected-env.json')
    collector=[str(native)+part[len(str(reference)):] if part.startswith(str(reference)+'/') else part for part in collector[4:]]
    assert collector[0]=='python3';collector[0]=PYTHON
    collector[collector.index('--prompt-file')+1]=str(out/'bundle/inputs/code16k.txt')
    collector[collector.index('--out')+1]=str(out/'capture')
    launch=['env','GLM_UNIT=glm53-serve','GLM_WAIT=600','GLM_COPY_PATHS='+plan['serve']+' '+plan['sdk'],
        'bash',str(src/'glm_arm.sh'),plan['runtime'],*(k+'='+v for k,v in sorted(expected.items()) if k!='GLM_RUNTIME')]
    installer=[PYTHON,str(native/'src/install_native_profile.py'),'--campaign-lock-held','--plan',str(out/'execution-plan.json')]
    plan.update({'original_plan_sha256':PLAN_SHA,'original_inventory_sha256':INVENTORY_SHA,
        'original_expected_env_sha256':ENV_SHA,'private_bundle_manifest_sha256':sha(bundle/'manifest.json'),
        'revision':REVISION,'actual_closure_copy_paths':[plan['runtime'],plan['serve'],plan['sdk']],
        'private_installer_argv':installer,'private_launch_argv':launch,'private_collector_argv':collector,
        'optional_cache_helper':None,'arithmetic_quality':'UNASSESSED','bounds_seconds':BOUNDS})
    plan['post_detach_cache_invariant_test']='DISABLED: no optional cache helper is declared by this frozen parent'
    plan['commands_inside_parent_restoration_trap']={'install_helpers_and_verify_hashes':shlex.join(installer),
        'launch_native_arm':shlex.join(launch),'collect_native_control':shlex.join(collector),
        'cleanup_before_service_restore':'Owned numeric remote cleanup handled by frozen parent; no mutable helper invocation'}
    atom(out/'execution-plan.json',plan)
    return plan


def install(plan_path):
    """One owned180s stage: copy exactly plan closures, then run exact private installer."""
    plan=json.loads(plan_path.read_text());paths=plan['actual_closure_copy_paths']
    assert paths==[plan['runtime'],plan['serve'],plan['sdk']] and plan['runtime']==RUNTIME and plan['serve']==SERVE
    assert all(re.fullmatch('/nix/store/[a-z0-9]{32}-[A-Za-z0-9._+-]+',p) for p in paths)
    def copy(host):
        subprocess.run(['nix','copy','--to','ssh://root@'+host,*paths],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(copy,HOSTS))
    command=plan['private_installer_argv'];assert command[0]==PYTHON and command[-1]==str(plan_path)
    assert Path(command[1])==plan_path.parent/'bundle/native/src/install_native_profile.py'
    os.execv(command[0],command)


def execute(args):
    bundle=args.bundle.resolve();manifest=verify_bundle(bundle)
    assert re.fullmatch('codex-[a-z0-9_-]+',args.label)
    lease=caller_lock_attested()  # Before any child execution or candidate mutation.
    out=G/'runs'/args.label;out.mkdir();atom(out/'caller-lock.json',lease)
    shutil.copytree(bundle,out/'bundle');src=out/'bundle/src'
    support=module('native_parent_guards',src/'guards.py');ownership=module('native_parent_ownership',src/'owned-process.py')
    plan=execution_plan(bundle,out)
    shutil.copy2(out/'bundle/native/expected-env.json',out/'expected-env.json')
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
                owner=owners[host];assert set(owner)=={'rank','out','python','privileged_attach_owner'}
                assert owner['rank']=={'strix-3':0,'strix-4':1,'strix-2':2,'strix-1':3}[host] and owner['privileged_attach_owner'] is True
                assert owner['python']==RUNTIME+'/bin/sglang-python'
                path=Path(owner['out']);assert path.parent==Path('/mnt/Home/services/glm53-campaign')/host/'prof'
                assert re.fullmatch('native-graph-[0-9a-f]{32}',path.name)
                command=['sudo','-n','--',owner['python'],str(root/'profile_native_remote.py'),'cleanup','--rank',str(owner['rank']),
                    '--expected',str(root/'expected-env.json'),'--out',str(path)]
                values=run([*SSH,host,shlex.join(command)],'remote-cleanup-'+host+'.jsonl',20,'cleanup')
                assert len(values)==1 and all(not row['remaining'] for row in values[0]);results[host]=values[0]
            except BaseException as exc:errors.append({'host':host,'error_type':type(exc).__name__})
        okay=not errors and set(results)==set(HOSTS)
        atom(out/'remote-cleanup.json',{'status':'PASS' if okay else 'FAIL','nodes':results,'errors':errors})
        return okay
    before=None;mutation_attempted=False;result=1;failures=[]
    checks={'restored_exact42':False,'final_four_key_idle':False,'same_four_boots':False,
        'benign_dropins_unchanged':False,'experimental99_absent_four_nodes':False,
        'owned_cleanup_zero':False,'remote_profiler_cleanup_zero':False}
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
        assert json.loads((out/'capture/capture.json').read_text())['complete'] is True,'Native trace not qualified'
        result=0
    except BaseException as exc:failures.append({'phase':'candidate','error_type':type(exc).__name__})
    finally:
        for signum in old_signals:signal.signal(signum,signal.SIG_IGN)
        try:checks['remote_profiler_cleanup_zero']=remote_cleanup()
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
        except BaseException as exc:failures.append({'phase':'final-snapshot','error_type':type(exc).__name__})
        try:support.wait_idle(out/'idle-after-restored-chat.json',BOUNDS['idle']);checks['final_four_key_idle']=True
        except BaseException as exc:failures.append({'phase':'final-idle','error_type':type(exc).__name__})
        receipts=[json.loads(p.read_text()) for p in out.glob('*.cleanup.json')]
        checks['owned_cleanup_zero']=bool(receipts) and len(receipts)==len(list(out.glob('*.owner.json'))) and all(r['status']=='PASS' and r['remaining_owned_descendants']==[] and r['leader_reserved_until_cleanup'] for r in receipts)
        if failures or not all(checks.values()):result=1
        atom(out/'parent-result.json',{'exit':result,'failures':failures,'checks':checks,'original_native_plan_sha256':PLAN_SHA,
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
