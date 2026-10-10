#!/usr/bin/env python3
"""Finite saved-error/proc metadata read; no service/device mutation."""
import argparse, fcntl, hashlib, importlib.util, json, os, shlex, sys, time
from pathlib import Path
sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SOURCE=G/'codex/rank0-recovery-controller-root-v2.py'
PIN='e05b69c27e0e5166db8b61f0ac54cb4ee30dc5c24029f81d4db42bc341957678'
FAILED=G/'runs/codex-rank0-approved-recovery-v3-20261010T1214Z'
OUT=G/'runs/codex-rank0-preflight-inner-error-v1-20261010T1221Z'
HERE=Path(__file__).resolve()
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==PIN
spec=importlib.util.spec_from_file_location('saved_error_controller',SOURCE)
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
LABELS=('PREFLIGHT_MAIN_BIRTH_CHANGED','BOOT_OR_ORIGINAL_CONFIG_CHANGED','SNAPSHOT_IDENTITY_CHANGED','STAGE_TICKET_EXPIRED','SHARED_OR_NODE_CANCELLATION','NODE_STAGE_DEADLINE','GPU_CLIENT_BIRTH_CHANGED')

def query():
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==C.read(FAILED/'before.json')['strix-4']['boot']
    p=C.REMOTE_ROOT/FAILED.name/'008-strix-4-stop'/'output.jsonl'
    assert p.is_file() and not any(x.is_symlink() for x in (p,*p.parents))
    raw=p.read_bytes();assert len(raw)<=65536
    frames=[json.loads(line) for line in raw.splitlines()];assert len(frames)<=16
    hashes={v['sha256'] for v in frames if v.get('kind')=='filtered_unknown'}
    matches=[]
    for label in LABELS:
        frame={'status':'CONTROLLER_ERROR','type':'ValueError','error_sha256':hashlib.sha256(label.encode()).hexdigest()}
        if hashlib.sha256((json.dumps(frame)+'\n').encode()).hexdigest() in hashes:matches.append(label)
    print(json.dumps({'saved_inner_error':{'host':'strix-4','path':str(p),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'filtered_error_hashes':sorted(hashes),'matching_static_labels':matches,'device_or_service_actions':False}},sort_keys=True),flush=True)

def accept(v):
    if set(v)=={'saved_inner_error'}:
        r=v['saved_inner_error'];assert set(r)=={'host','path','sha256','bytes','filtered_error_hashes','matching_static_labels','device_or_service_actions'}
        assert r['host']=='strix-4' and r['device_or_service_actions'] is False
        assert set(r['matching_static_labels'])<=set(LABELS)
    else:
        assert set(v)=={'remote_cleanup'} and v['remote_cleanup']['status']=='PASS' and v['remote_cleanup']['remaining_owned_descendants']==[]
    return True

def owned(S,O,argv,out,name,seconds):
    values=[]
    def filtered(raw):
        try:v=json.loads(raw);assert accept(v);values.append(v)
        except Exception:v=S.unknown(raw)
        with (out/(name+'-output.jsonl')).open('a') as f:f.write(json.dumps(v,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
    child=S.Owned(argv,None,out,name,O,filtered);code=None
    try:
        end=time.monotonic()+seconds
        while (code:=child.peek()) is None:
            assert time.monotonic()<end;time.sleep(.025)
    finally:child.close()
    assert code==0;return values

def node():
    m,S,O=C.support();O.diagnostic_known={};O.enable_subreaper()
    out=Path('/run/glm53-recovery-inner-error-v1-20261010T1221Z');out.mkdir(mode=0o700,exist_ok=False)
    S.durable(out/'controller-owner.json',dict(O.process(os.getpid()),source_sha256=C.sha(HERE)))
    try:
        values=owned(S,O,[m['binding']['remote_python'],str(HERE),'--query'],out,'query',15)
        assert len(values)==1
        print(json.dumps(values[0],sort_keys=True),flush=True)
    finally:
        cleanup=S.aggregate_cleanup(O);S.durable(out/'aggregate-cleanup.json',cleanup)
        print(json.dumps({'remote_cleanup':cleanup},sort_keys=True),flush=True)

def run():
    assert C.read(FAILED/'result.json')['status']=='FAIL_SINGLE_RANK0_REBOOT_RECOVERY'
    assert not any(json.loads(p.read_bytes()).get('action')=='reboot' for p in (FAILED/'contexts').glob('*.json'))
    fd=os.open(G/'cluster.lock',os.O_RDWR|os.O_NOFOLLOW)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        args=argparse.Namespace(out=OUT,lock_fd=fd,preflight=True,execute_approved=False,approval=None,approval_sha256=None)
        c=C.Controller(args);values=None;snapshots=None;failure=None
        try:
            argv=[*C.SSH,'strix-4',shlex.join(['sudo','-n','setsid','--wait',c.plan['remote_python'],str(HERE),'--node'])]
            values=c.owned(argv,'saved-inner-error',30,accept)
            assert len(values)==2
            snapshots=c.all_snapshots(C.read(FAILED/'before.json'))
            C.fresh(OUT/'current-snapshots.json',snapshots)
        except Exception as e:failure={'type':type(e).__name__,'sha256':hashlib.sha256(str(e).encode()).hexdigest()}
        finally:c.final_cleanup()
        result={'status':'PASS_SAVED_ERROR_AND_CURRENT_SNAPSHOTS' if failure is None else 'FAIL_READONLY_DIAGNOSIS','source_sha256':C.sha(HERE),'controller_sha256':PIN,'values':values,'failure':failure,'device_or_service_actions':False}
        C.fresh(OUT/'diagnostic-result.json',result)
        print(json.dumps(result,sort_keys=True),flush=True)
        return 0 if failure is None else 1
    finally:os.close(fd)

if __name__=='__main__':
    p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group();m.add_argument('--run',action='store_true');m.add_argument('--node',action='store_true');m.add_argument('--query',action='store_true');a=p.parse_args()
    if a.query:query()
    elif a.node:node()
    elif a.run:raise SystemExit(run())
    else:print(json.dumps({'status':'LOCAL_SOURCE_ONLY','source_sha256':C.sha(HERE),'mutations':False},sort_keys=True))
