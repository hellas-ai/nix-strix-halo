#!/usr/bin/env python3
"""Separate parent-owned corrected plain-cache arm; prepare is entirely offline."""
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
from pathlib import Path

G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
W=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
PREFILL=Path('/mnt/Home/src/nix-strix-halo-glm53-prefill')
RUNTIME='/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20'
SERVE='/nix/store/db3l1zh8pdaja9plnlxbrchxa9pzyxhj-glm53-serve'
REVISION='6071e7c6'
REFERENCE_PLAN_SHA='3a2c4d46ba3c0791dcdadbfc167d41bd24c1befeb0f169ff7aa28612c23c24a2'
PYTHON='/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
HOSTS=('strix-1','strix-2','strix-3','strix-4')
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ControlMaster=no','-o','ControlPath=none']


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
    for fd in owned_fds:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:continue
        return {'inherited_fd':fd,'device':target.st_dev,'inode':target.st_ino,
                'separate_open_blocked':True,'same_open_description_exclusive':True}
    raise RuntimeError('Only another process holds cluster.lock')


def prepare(args):
    assert args.runtime==RUNTIME and args.serve==SERVE and args.revision.startswith(REVISION)
    assert re.fullmatch('[0-9a-f]{8,40}',args.revision)
    reference=args.reference_run.resolve()
    original=json.loads((reference/'frozen-sha256.json').read_text())
    assert sha(reference/'expected-env.json')==original['expected-env.json']
    expected=json.loads((reference/'expected-env.json').read_text())
    assert expected['GLM_RUNTIME']=='/nix/store/nvfjxp4r2vkkx0pgnwalqwjyyfy2czdy-sglang-rocm-gfx1151-0.5.20'
    assert expected['GLM_PM4']=='1' and expected['SPT_NOENV']=='1'
    assert expected['GLM_EXTRA_ARGS']=='--prefill-decode-interval 1 --cuda-graph-bs-decode 1 2 3 4'
    assert not any(re.search('API_KEY|PASSWORD|SECRET|AUTH|CREDENTIAL',key) for key in expected)
    out=args.out;out.mkdir();src=out/'src';src.mkdir()
    sources={
        'parent-arm.py':Path(__file__),
        'checkpoint-support.py':G/'codex/checkpoint-arm.py',
        'owned-process.py':G/'codex/checkpoint-remote.py',
        'cache-configuration.py':G/'codex/cache-configuration.py',
        'glm53-session-check.py':W/'lib/bench/glm53-session-check.py',
        'glm53-api-check.py':W/'lib/bench/glm53-api-check.py',
        'glm53-adaptive-cache-check.py':reference/'src/glm53-adaptive-cache-check.py',
        'glm53-cache-depth-check.py':PREFILL/'lib/bench/glm53-cache-depth-check.py',
        'glm_arm.sh':G/'glm_arm.sh',
        'glm_rank.sh':G/'glm_rank.sh',
        'pm4-bootstrap/sitecustomize.py':Path('/mnt/Home/src/pm4-clr-gatelog/pm4-bootstrap/sitecustomize.py'),
    }
    for name,path in sources.items():
        (src/name).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,src/name)
    assert sha(src/'glm53-adaptive-cache-check.py')==original['src/glm53-adaptive-cache-check.py']
    # This copy is private to this new arm. Never persist raw nix-copy output.
    shell=src/'glm_arm.sh';text=shell.read_text()
    needle='> "$G/logs/copy-$1.log" 2>&1'
    assert text.count(needle)==1
    text=text.replace(needle,'> /dev/null 2>&1')
    assert text.count('\"$G\" \"$R\"')==1
    text=text.replace('\"$G\" \"$R\"','\"$(dirname \"$0\")\" \"$R\"')
    shell.write_text(text)
    support=src/'checkpoint-support.py';text=support.read_text()
    assert text.count('def chat42(output):')==1 and text.count('urlopen(request,timeout=25)')==1
    text=text.replace('def chat42(output):','def chat42(output,timeout=25):').replace('urlopen(request,timeout=25)','urlopen(request,timeout=timeout)')
    text=text.replace('else repr(last)', 'else type(last).__name__')
    support.write_text(text)
    config=src/'cache-configuration.py';text=config.read_text()
    text=text.replace("assert not bad, bad","assert not bad, sorted(bad)")
    text=text.replace("assert expected['GLM_PM4']", "assert expected['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC']=='1'\nassert expected['GLM_PM4']",1)
    config.write_text(text)
    plan=json.loads((reference/'cache-plan.json').read_text())
    assert sha(reference/'cache-plan.json')==REFERENCE_PLAN_SHA
    assert len(plan['requests'])==11
    for request in plan['requests']:
        actual=hashlib.sha256(json.dumps(request['payload']['input_ids'],separators=(',',':')).encode()).hexdigest()
        assert actual==request['sha256'] and request['prompt_len']==len(request['payload']['input_ids'])
    expected['GLM_RUNTIME']=args.runtime;expected['GLM_SERVE_BIN']=args.serve+'/bin/glm53-serve'
    expected['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC']='1'
    atom(out/'base-env.json',expected);atom(out/'cache-plan-original.json',plan)
    # Archive the package's actual-source CPU receipts and verify their source pins.
    receipts={}
    for kind in ('grid','diagnostic'):
        source=G/f'codex/checkpoint-grid-package-{kind}.json'
        data=json.loads(source.read_text());assert data['status']=='PASS'
        data=data.get('receipt',data)
        if kind=='grid':assert data['runtime']==args.runtime and data['gpu_initialized'] is False
        shutil.copy2(source,out/f'package-{kind}-cpu.json');receipts[kind]=sha(source)
    for relative,expected_sha in json.loads((out/'package-grid-cpu.json').read_text())['receipt']['source_inventory'].items():
        assert sha(Path(args.runtime)/'lib/python3.13/site-packages/sglang/srt'/relative)==expected_sha
    inventory={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}
    atom(out/'manifest.json',{'schema':1,'runtime':args.runtime,'serve':args.serve,'revision':args.revision,
        'reference_run':str(reference),'reference_cache_plan_sha256':sha(reference/'cache-plan.json'),
        'files':inventory,'scope':'Corrected0039 + diagnostic0060 metadata/cache quality only; no performance claim',
        'request_identity':'All11 exact token lists/RIDs/salts/forced probes preserved from the old reference plan',
        'package_cpu_receipts':receipts,'executed':False})
    return out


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


def execute(args):
    bundle=args.bundle.resolve();manifest=json.loads((bundle/'manifest.json').read_text())
    assert manifest['runtime']==RUNTIME and manifest['serve']==SERVE and manifest['revision'].startswith(REVISION)
    for name,expected in manifest['files'].items():assert sha(bundle/name)==expected,name
    assert re.fullmatch('codex-[a-z0-9_-]+',args.label)
    support=module('corrected_checkpoint_support',bundle/'src/checkpoint-support.py')
    support.G=G;lock_receipt=caller_lock_attested()
    out=G/'runs'/args.label;out.mkdir();atom(out/'caller-lock.json',lock_receipt);shutil.copytree(bundle,out/'bundle');src=out/'bundle/src'
    ownership=module('corrected_owned_process',src/'owned-process.py');depth=module('corrected_depth',src/'glm53-cache-depth-check.py')
    expected=json.loads((out/'bundle/base-env.json').read_text());expected['SGLANG_GLM53_ADAPTIVE_PREFILL']=args.adaptive
    expected['GLM_PM4_BOOTSTRAP']=str(src/'pm4-bootstrap')
    atom(out/'expected-env.json',expected)
    plan=json.loads((out/'bundle/cache-plan-original.json').read_text());plan['configuration']['SGLANG_GLM53_ADAPTIVE_PREFILL']=args.adaptive
    plan['configuration']['cold_budget']=4096 if args.adaptive=='1' else 1024
    if args.adaptive=='0':
        plan=depth.static_plan(plan)
    plan['source_proof']='Actual installed0039 grid CPU receipt +0060 logged metadata required; source expectation alone is not observation.'
    atom(out/'cache-plan.json',plan);shutil.copy2(Path(__file__),out/'parent-arm.py')
    atom(out/'execution-plan.json',{'runtime':RUNTIME,'serve':SERVE,'revision':manifest['revision'],
        'adaptive':args.adaptive,'diagnostic':1,'no_performance_claim':True,'caller_lock_required_until_restoration':True})
    atom(out/'frozen-sha256.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})
    def run(argv,name,timeout,mode=None):return run_owned(argv,out/name,timeout,ownership,mode,depth)
    def snapshot(label):
        result={}
        for host in HOSTS:
            command=shlex.join(['sudo','-n',PYTHON,'-c',support.SNAPSHOT])
            values=run([*SSH,host,command],label+'-'+host+'.jsonl',12,'snapshot')
            assert len(values)==1;result[host]=values[0]
        atom(out/(label+'.json'),result);return result
    def collect():
        source=(src/'glm53-cache-depth-check.py').read_text()
        for host in HOSTS:
            code='import sys;sys.argv=["journal-filter","filter","--since",'+repr(str(started))+'];exec(compile('+repr(source)+',"frozen-journal-filter","exec"),{"__name__":"__main__"})'
            run([*SSH,host,shlex.join(['sudo','-n',PYTHON,'-c',code])],host+'-journal.jsonl',30,'journal')
        geometry=depth.analyze(plan,{host:out/(host+'-journal.jsonl') for host in HOSTS})
        atom(out/'cache-depth.json',geometry)
        assert geometry['status']=='PASS','Logged cache geometry did not PASS'
    changed=False;before=None;started=int(time.time());result=1;failures=[];collected=False
    checks={'same_four_boots':False,'restored_exact42':False,'experimental_overrides_absent':False,'owned_cleanup_zero':False}
    def interrupted(signum,frame):raise RuntimeError('Parent interrupted')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        support.idle(out/'idle-before.json');before=snapshot('before')
        launch=['env','GLM_COPY_PATHS='+SERVE,'GLM_WAIT=600','GLM_UNIT=glm53-serve','bash',str(src/'glm_arm.sh'),RUNTIME,
                *(key+'='+value for key,value in sorted(expected.items()) if key!='GLM_RUNTIME')]
        changed=True;run(launch,'launch.jsonl',720)
        support.wait_idle(out/'idle-candidate.json')
        run([sys.executable,str(src/'cache-configuration.py'),str(out/'expected-env.json'),str(out/'configuration.json')],'configuration.jsonl',60)
        run([sys.executable,str(src/'glm53-adaptive-cache-check.py'),'run',str(out/'cache-plan.json'),
             '--base-url','http://strix-3:31041','--output',str(out/'cache-responses.json'),
             '--configuration-evidence',str(out/'configuration.json'),'--deadline-seconds','120'],'cache-http.jsonl',150)
        support.wait_idle(out/'idle-after-http.json')
        run([sys.executable,str(src/'cache-configuration.py'),str(out/'expected-env.json'),str(out/'configuration-after.json')],'configuration-after.jsonl',60)
        initial=json.loads((out/'configuration.json').read_text())['nodes'];final=json.loads((out/'configuration-after.json').read_text())['nodes']
        stable=('rank','pid','birth','hostname','cgroup','environment','pm4_mapped_libraries')
        assert all(all(initial[host][key]==final[host][key] for key in stable) for host in HOSTS),'Candidate scheduler/configuration changed during requests'
        run([sys.executable,str(src/'glm53-adaptive-cache-check.py'),'analyze',str(out/'cache-plan.json'),str(out/'cache-responses.json'),str(out/'cache-invariant.json')],'cache-analyze.jsonl',15)
        assert json.loads((out/'cache-invariant.json').read_text())['structural_cache_status']=='PASS'
        collect();collected=True;result=0
    except BaseException as exc:failures.append({'phase':'candidate','error_type':type(exc).__name__})
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
        if changed and not collected:
            try:collect()
            except BaseException as exc:failures.append({'phase':'journal-evidence','error_type':type(exc).__name__})
        if changed:
            try:run(['env','GLM_UNIT=glm53-serve','bash',str(src/'glm_arm.sh'),'--remove'],'restore.jsonl',360)
            except BaseException as exc:failures.append({'phase':'remove','error_type':type(exc).__name__})
            # Always attempt readiness even if removal failed; keep lock ownership.
            deadline=time.monotonic()+600
            while time.monotonic()<deadline:
                try:support.chat42(out/'production-chat.json',timeout=min(25,max(.001,deadline-time.monotonic())));checks['restored_exact42']=True;break
                except Exception:time.sleep(min(2,max(0,deadline-time.monotonic())))
        else:
            try:support.chat42(out/'production-chat.json');checks['restored_exact42']=True
            except BaseException as exc:failures.append({'phase':'chat42','error_type':type(exc).__name__})
        if not checks['restored_exact42']:failures.append({'phase':'restoration','error_type':'NoExact42'})
        try:
            after=snapshot('after');checks['experimental_overrides_absent']=True
            assert before is not None and all(before[h]['boot']==after[h]['boot'] and before[h]['dropins']==after[h]['dropins'] for h in HOSTS)
            checks['same_four_boots']=True
        except BaseException as exc:failures.append({'phase':'final-snapshot','error_type':type(exc).__name__})
        try:support.wait_idle(out/'idle-after-restored-chat.json')
        except BaseException as exc:failures.append({'phase':'final-idle','error_type':type(exc).__name__})
        receipts=[json.loads(p.read_text()) for p in out.glob('*.cleanup.json')]
        checks['owned_cleanup_zero']=bool(receipts) and len(receipts)==len(list(out.glob('*.owner.json'))) and all(r['status']=='PASS' and r['remaining_owned_descendants']==[] for r in receipts)
        if failures or not all(checks.values()):result=1
        atom(out/'parent-result.json',{'exit':result,'failures':failures,'checks':checks,
             'geometry_status':'read cache-depth.json','numerical_equivalence':'UNASSESSED','performance_claim':False,
             'production_PIDs_may_change_due_to_authorized_arm_restart':True,'caller_lock_required_until_return':True})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--out',type=Path,required=True);p.add_argument('--runtime',required=True);p.add_argument('--serve',required=True);p.add_argument('--revision',required=True);p.add_argument('--reference-run',type=Path,required=True)
    r=sub.add_parser('run');r.add_argument('--bundle',type=Path,required=True);r.add_argument('--adaptive',choices=('0','1'),required=True);r.add_argument('--label',required=True);r.add_argument('--campaign-lock-held',action='store_true',required=True)
    args=parser.parse_args()
    if args.action=='prepare':print(json.dumps({'prepared':str(prepare(args)),'executed':False}));return 0
    return execute(args)


if __name__=='__main__':raise SystemExit(main())
