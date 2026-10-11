#!/usr/bin/env python3
"""Parent-owned single-node checkpoint fixture; caller holds cluster.lock throughout."""
import argparse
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
import urllib.request
import uuid
from pathlib import Path

G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BUNDLE=None
HELPER_SHA=None
PLAN_SHA=None
REMOTE_SSH_TIMEOUT=660
PYTHON='/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
HOSTS=('strix-1','strix-2','strix-3','strix-4')
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ControlMaster=no','-o','ControlPath=none']
SCP=['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ControlMaster=no','-o','ControlPath=none']

SNAPSHOT='''
import hashlib,json,subprocess
from pathlib import Path
unit='glm53-serve.service'
subprocess.run(['systemctl','is-active','--quiet',unit],check=True)
pid=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value'],text=True).strip())
assert pid>0
def birth():return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])
born=birth()
paths=sorted(p for p in Path('/run/systemd/system/glm53-serve.service.d').glob('*') if p.is_file())
assert not any(p.name=='99-glm53.conf' for p in paths),'Experimental99-glm53.conf must be absent'
dropins=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
assert birth()==born
print(json.dumps({'pid':pid,'birth':born,'boot':boot,'dropins':dropins}))
'''


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()



LOCAL_OWNERSHIP=None
MAX_LOG_BYTES=262144


def atom(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


class BoundedLog:
    """Cap persisted bytes; unknown lines are already hashes before this boundary."""
    def __init__(self,path):self.path=path
    def with_suffix(self,suffix):return self.path.with_suffix(suffix)
    @property
    def suffix(self):return self.path.suffix
    def open(self,mode):return BoundedWriter(self.path,mode)


class BoundedWriter:
    def __init__(self,path,mode):
        self.stream=path.open(mode);self.total=0;self.saved=0;self.digest=hashlib.sha256();self.truncated=False
    def __enter__(self):return self
    def write(self,text):
        raw=text.encode();self.total+=len(raw);self.digest.update(raw)
        if self.saved+len(raw)<=MAX_LOG_BYTES:
            self.stream.write(text);self.saved+=len(raw)
        else:self.truncated=True
    def flush(self):self.stream.flush()
    def __exit__(self,*args):
        self.stream.write(json.dumps({'bounded_log_summary':True,'saved_bytes':self.saved,'processed_redacted_bytes':self.total,
           'redacted_stream_sha256':self.digest.hexdigest(),'truncated':self.truncated})+'\n')
        self.stream.flush();os.fsync(self.stream.fileno());self.stream.close()


def local_ownership():
    global LOCAL_OWNERSHIP
    if LOCAL_OWNERSHIP is None:
        spec=importlib.util.spec_from_file_location('safe_gate_local_owner',Path(__file__).with_name('remote-guardian.py'))
        obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);obj.enable_subreaper();LOCAL_OWNERSHIP=obj
    return LOCAL_OWNERSHIP


def run_owned(argv,log,timeout,ownership,record_mode=None,depth=None):
    """Hash unknown output before persistence; reserve the leader until group cleanup."""
    records=[];reader_errors=[];known={};code=None
    gate_read,gate_write=os.pipe()
    gate='import os,sys;fd=int(sys.argv[1]);go=os.read(fd,1);os.close(fd);assert go==b"G";os.execvp(sys.argv[2],sys.argv[2:])'
    child=subprocess.Popen([sys.executable,'-c',gate,str(gate_read),*argv],pass_fds=(gate_read,),
                           start_new_session=True,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT,text=True)
    os.close(gate_read)
    reader=None
    def read_output():
        with log.open('w') as stream:
            for line in iter(lambda:child.stdout.readline(65536),''):
                safe=None
                if record_mode=='journal':
                    try:
                        candidate=json.loads(line)
                        if candidate.get('kind')=='depth':
                            depth.validate(candidate['row'])
                            assert type(candidate['tp_rank']) is int
                            safe={k:candidate[k] for k in ('kind','tp_rank','row')}
                        elif candidate.get('kind')=='prefill':
                            assert set(candidate)=={'kind','new_sequences','new_tokens','cached_tokens'}
                            assert all(type(candidate[k]) is int and candidate[k]>=0 for k in ('new_sequences','new_tokens','cached_tokens'))
                            safe=candidate
                        elif candidate.get('kind')=='invalid_depth':
                            assert re.fullmatch('[0-9a-f]{64}',candidate['line_sha256'])
                            safe={'kind':'invalid_depth','line_sha256':candidate['line_sha256']}
                    except (ValueError,KeyError,TypeError,AssertionError):reader_errors.append('Invalid source-filter output')
                elif record_mode=='snapshot':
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
                if safe is not None and len(records)>=16:
                    reader_errors.append('Owned output exceeds validated-record limit');safe=None
                if safe is not None:records.append(safe);stream.write(json.dumps(safe,sort_keys=True)+'\n')
                else:stream.write(json.dumps({'redacted_line_sha256':hashlib.sha256(line.encode()).hexdigest(),'bytes':len(line.encode())})+'\n')
                stream.flush()
    deadline=time.monotonic()+timeout
    try:
        row=ownership.process(child.pid);assert row and row['pgid']==child.pid
        known[child.pid]=row['birth'];atom(log.with_suffix(log.suffix+'.owner.json'),dict(**row,
            argv_sha256=hashlib.sha256(json.dumps(argv,separators=(',',':')).encode()).hexdigest(),executable=Path(argv[0]).name,
            exec_gate='Owned command blocked until this receipt was fsynced'))
        reader=threading.Thread(target=read_output,daemon=True);reader.start()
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

def run(argv,log,timeout,allow_nonzero=False,record_mode=None):
    try:
        records=run_owned(argv,BoundedLog(log),timeout,local_ownership(),record_mode)
    except subprocess.CalledProcessError as error:
        if allow_nonzero:return error.returncode
        raise
    return records if record_mode is not None else 0


def lock_attested():
    """Prove the caller inherited the actual exclusive flock open description."""
    target=(G/'cluster.lock').stat();owned_fds=[]
    for entry in Path('/proc/self/fd').iterdir():
        try:row=os.fstat(int(entry.name))
        except OSError:continue
        if (row.st_dev,row.st_ino)==(target.st_dev,target.st_ino):owned_fds.append(int(entry.name))
    if not owned_fds:raise RuntimeError('Inherited caller cluster.lock descriptor required')
    with (G/'cluster.lock').open('r') as separate:
        # A fresh SH open succeeds when the caller holds only SH or no lock.
        # Reject before attempting EX on any inherited description: flock(EX)
        # would otherwise silently upgrade a lone SH holder.
        try:fcntl.flock(separate,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:
            fcntl.flock(separate,fcntl.LOCK_UN)
            raise RuntimeError('Caller preexisting exclusive cluster.lock was not held')
        try:fcntl.flock(separate,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:
            fcntl.flock(separate,fcntl.LOCK_UN)
            raise RuntimeError('Caller exclusive cluster.lock was not held')
    for fd in owned_fds:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:continue
        return {'inherited_fd':fd,'device':target.st_dev,'inode':target.st_ino,
                'separate_open_blocked':True,'separate_shared_open_blocked':True,
                'same_open_description_exclusive':True}
    raise RuntimeError('Only another process holds cluster.lock')

def idle(output,timeout=5):
    with urllib.request.urlopen('http://strix-3:31041/v1/loads?include=core,spec',timeout=timeout) as response:
        data=json.load(response)
    # Preserve actual authoritative rows even when the following strict gate fails.
    output.write_text(json.dumps(data,indent=2)+'\n')
    loads=data.get('loads');keys=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_active_tokens')
    assert isinstance(loads,list) and loads and all(isinstance(r,dict) and type(r.get(k)) is int and r[k]==0 for r in loads for k in keys),'Server busy or invalid authoritative loads'


def wait_idle(output,budget=15):
    """Bounded final zero gate; retain every observed load row and transport error."""
    deadline=time.monotonic()+budget;attempt=0;last=None
    while time.monotonic()<deadline:
        attempt+=1;sample=output.with_name(output.stem+f'-sample-{attempt:02d}.json')
        passed=False
        try:
            idle(sample,timeout=min(5,max(.001,deadline-time.monotonic())))
            passed=True
        except Exception as exc:last=exc
        if sample.exists():shutil.copy2(sample,output)
        row={'attempt':attempt,'passed':passed,'raw_file':sample.name if sample.exists() else None,
             'error':None if passed else repr(last),'monotonic':time.monotonic()}
        with output.with_suffix('.samples.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n');stream.flush();os.fsync(stream.fileno())
        if passed:return
        remaining=deadline-time.monotonic()
        if remaining>0:time.sleep(min(.25,remaining))
    raise RuntimeError(f'Authoritative idle not proven within{budget}s: {last!r}')


def snapshot(out,label):
    values={}
    for host in HOSTS:
        log=out/f'{label}-{host}.log'
        rows=run([*SSH,host,shlex.join(['sudo','-n',PYTHON,'-c',SNAPSHOT])],log,12,record_mode='snapshot')
        assert len(rows)==1,'One validated snapshot row required'
        values[host]=rows[0]
    (out/f'{label}.json').write_text(json.dumps(values,indent=2)+'\n')
    return values


def chat42(output):
    request=urllib.request.Request('http://strix-3:31041/v1/chat/completions',json.dumps({
        'model':'glm-5.3-flash','messages':[{'role':'user','content':'What is 6*7? Answer with just the number.'}],
        'temperature':0,'max_tokens':96}).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=25) as response:data=json.load(response)
    output.write_text(json.dumps(data,indent=2)+'\n')
    assert data['choices'][0]['message'].get('content')=='42',data
    assert data['choices'][0]['finish_reason']=='stop',data



def load_adapter(name):
    path=Path(__file__).with_name(name+'.py')
    spec=importlib.util.spec_from_file_location('kda_replay_parent_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def fetch_evidence(out,remote):
    """Explicit bounded whitelist, retaining partial files after failed helpers."""
    fetch=load_adapter('fetch');deadline=time.monotonic()+180
    def remaining(maximum):
        value=deadline-time.monotonic()
        if value<=0:raise TimeoutError('Bounded saved snapshot fetch exceeded180s')
        return min(maximum,value)
    source=remote+'/fixture/fetch.py'
    packed=json.loads((BUNDLE/'plan.json').read_bytes())['schema']=='GLM53_KDA_PACKED_BOUNDARY_REPLAY_OWNED_PLAN_V2'
    raw_max=fetch.PACKED_RAW_MAX if packed else fetch.RAW_MAX
    extra=['--raw-max-bytes',str(raw_max)] if packed else []
    run([*SSH,'strix-3',shlex.join([PYTHON,'-B',source,'--root',remote,*extra])],out/'fetch-snapshot.log',remaining(30))
    target=out/'remote-evidence';target.mkdir()
    run([*SCP,'strix-3:'+remote+'/saved-fetch/fetch-manifest.json',str(target/'fetch-manifest.json')],out/'fetch-manifest.log',remaining(12))
    manifest=json.loads((target/'fetch-manifest.json').read_bytes());fetch.validate(manifest,raw_max=raw_max)
    for i,(name,row) in enumerate(sorted(manifest['files'].items())):
        destination=target/name;destination.parent.mkdir(exist_ok=True)
        run([*SCP,'strix-3:'+remote+'/saved-fetch/'+name,str(destination)],out/f'fetch-file-{i:02d}.log',remaining(60))
    fetch.checked_local(target,manifest,raw_max=raw_max)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-lock-held',action='store_true')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--manifest-sha')
    parser.add_argument('--label');args=parser.parse_args()
    if not args.run:
        print(json.dumps({'status':'LOCAL_SOURCE_PLAN_ONLY','bundle':str(BUNDLE),'helper_sha256':HELPER_SHA,'plan_sha256':PLAN_SHA,'source_CPU_only':True,'guardian_runtime':None if BUNDLE is None else json.loads((BUNDLE/'plan.json').read_bytes())['runtime'],'GPU_network_lease_service_calls':False}));return 0
    assert BUNDLE is not None and HELPER_SHA is not None and PLAN_SHA is not None,'UNBOUND_BEFORE_LEASE'
    assert args.campaign_lock_held and args.label
    assert args.manifest_sha and re.fullmatch('[0-9a-f]{64}',args.manifest_sha)
    assert sha(BUNDLE/'manifest.json')==args.manifest_sha,'Explicit caller manifest pin required'
    assert re.fullmatch(r'codex-[a-z0-9_-]+',args.label)
    assert sha(BUNDLE/'remote-helper.py')==HELPER_SHA and sha(BUNDLE/'plan.json')==PLAN_SHA
    assert json.loads((BUNDLE/'cpu.json').read_text())['status']=='CPU_BOUND_CAPTURE_PROVIDER_REPLAY_INPUTS_PASS'
    for name,expected in json.loads((BUNDLE/'manifest.json').read_text())['files'].items():
        assert sha(BUNDLE/name)==expected,'Frozen bundle file changed: '+name
    adapter=load_adapter('owned')
    verified=adapter.verify(BUNDLE,json.loads((BUNDLE/'plan.json').read_bytes()))
    lock_receipt=lock_attested()
    out=G/'runs'/args.label;out.mkdir();shutil.copytree(BUNDLE,out/'fixture')
    (out/'lock-attestation.json').write_text(json.dumps(lock_receipt,indent=2)+'\n')
    shutil.copy2(Path(__file__),out/'parent-arm.py')
    remote_guard=Path(__file__).with_name('remote-guardian.py');shutil.copy2(remote_guard,out/'remote-guardian.py')
    inventory={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}
    (out/'frozen-sha256.json').write_text(json.dumps(inventory,indent=2)+'\n')
    remote='/tmp/glm53-safe-gate-'+args.label+'-'+uuid.uuid4().hex[:8]
    (out/'remote-directory.txt').write_text(remote+'\n')
    before=None;remote_created=False;launched=False;result=1;failures=[]
    checks={'unchanged_four_pid_birth_boots':False,'exact_chat42':False,'owned_cleanup_zero':False}
    def interrupted(signum,frame):raise RuntimeError(f'Parent interrupted by signal {signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        idle(out/'idle-before.json');before=snapshot(out,'before')
        run([*SSH,'strix-3',shlex.join(['mkdir','-m','700',remote])],out/'remote-mkdir.log',12);remote_created=True
        run([*SCP,'-r',str(out/'fixture'),'strix-3:'+remote+'/fixture'],out/'copy-fixture.log',25)
        run([*SCP,str(out/'remote-guardian.py'),'strix-3:'+remote+'/remote-guardian.py'],out/'copy-guardian.log',12)
        code='import hashlib;from pathlib import Path;p=Path('+repr(remote)+');assert hashlib.sha256((p/"remote-guardian.py").read_bytes()).hexdigest()=='+repr(sha(out/'remote-guardian.py'))+';print("Guardian checksum PASS")'
        run([*SSH,'strix-3',shlex.join([PYTHON,'-c',code])],out/'remote-guardian-hash.log',12)
        idle(out/'idle-immediately-before.json')
        argv=[PYTHON,remote+'/remote-guardian.py','launch','--out',remote,'--helper-sha',HELPER_SHA,'--plan-sha',PLAN_SHA]
        launched=True
        result=run([*SSH,'strix-3',shlex.join(argv)],out/'remote-launch.log',REMOTE_SSH_TIMEOUT,allow_nonzero=True)
    except BaseException as exc:failures.append({'phase':'fixture','error':repr(exc)})
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
        if launched:
            try:
                run([*SSH,'strix-3',shlex.join([PYTHON,remote+'/remote-guardian.py','stop','--out',remote])],out/'remote-cleanup.log',30)
                checks['owned_cleanup_zero']=True
            except BaseException as exc:failures.append({'phase':'remote-cleanup','error':repr(exc)})
        if remote_created:
            try:fetch_evidence(out,remote)
            except BaseException as exc:failures.append({'phase':'copy-evidence','error':repr(exc)})
            for name in ('failure.json','subreaper.json','gpu.json','progress.json','progress.jsonl','fixture.log','guardian-error.json','remote-result.json','fixture-owner.json','guardian-owner.json'):
                source=out/'remote-evidence'/name
                if source.exists():shutil.copy2(source,out/name)
        # Every final check gets its own attempt. A failed idle/snapshot check
        # must not suppress the actual production response check.
        for phase,operation in [('idle-after',lambda:idle(out/'idle-after.json')),
                                ('snapshot-after',lambda:snapshot(out,'after')),
                                ('chat42',lambda:chat42(out/'production-chat.json')),
                                ('idle-after-chat',lambda:wait_idle(out/'idle-after-chat.json')),
                                ('snapshot-after-chat',lambda:snapshot(out,'after-chat'))]:
            try:
                observed=operation()
                if phase=='chat42':checks['exact_chat42']=True
                if phase.startswith('snapshot'):
                    assert before is not None and observed==before,'Live PID/birth/boot/drop-in state changed'
                    if phase=='snapshot-after-chat':checks['unchanged_four_pid_birth_boots']=True
            except BaseException as exc:failures.append({'phase':phase,'error':repr(exc)})
        remote_result=out/'remote-result.json'
        if launched:
            if not remote_result.exists():failures.append({'phase':'evidence','error':'Missing remote-result.json'})
            else:
                receipt=json.loads(remote_result.read_text())
                if receipt['cleanup']['status']!='PASS':failures.append({'phase':'evidence','error':'Remote cleanup did not PASS'})
                if receipt['cleanup'].get('remaining_owned_descendants')!=[]:
                    checks['owned_cleanup_zero']=False;failures.append({'phase':'evidence','error':'Remaining owned descendants not proven zero'})
                result=receipt['fixture_exit']
        if result==0 and launched:
            try:
                component=adapter.load(BUNDLE/'component/component.py','kda_replay_parent_component')
                adapter.validate_output(out/'remote-evidence',component,json.loads((BUNDLE/'plan.json').read_bytes()),provider=verified[-1],reader_report=verified[2]['reader_report'])
                checks['complete_raw_collection_without_numerical_pass']=True
            except BaseException as exc:failures.append({'phase':'raw-collection-validation','error_type':type(exc).__name__})
        if failures:result=1
        last_progress=json.loads((out/'progress.json').read_text()) if (out/'progress.json').exists() else None
        (out/'parent-result.json').write_text(json.dumps({'exit':result,'failures':failures,'checks':checks,'last_progress':last_progress,
            'service_changed':False,'caller_lock_required_until_return':True,'gpu_numerics':'Diagnostic differences retained; successful collection is not numerical or model quality PASS'},indent=2)+'\n')
        (out/'exit-status.txt').write_text(str(result)+'\n')
        print(json.dumps({'out':str(out),'exit':result,'failures':failures}))
    return result


if __name__=='__main__':raise SystemExit(main())
