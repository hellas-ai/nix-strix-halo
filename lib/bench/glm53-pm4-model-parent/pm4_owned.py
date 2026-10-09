"""Gated local/node observer children; no model, API, service or activity calls."""
import hashlib
import importlib.util
import json
import os
import subprocess
import signal
import sys
import threading
import time
from pathlib import Path

from pm4_redaction import filtered_bpf_line,filtered_output_line

spec=importlib.util.spec_from_file_location('pm4_numeric_ownership',Path(__file__).with_name('owned-process.py'))
numeric=importlib.util.module_from_spec(spec);spec.loader.exec_module(numeric)
_jobs={}


def durable(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as stream:
        json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    temp.replace(path)


def safe_owner(row):
    return {k:row[k] for k in ('pid','state','pgid','birth')}|{'command':''}


def refresh(proc,adopt=False):
    job=_jobs[proc.pid]
    numeric.scan(proc.pid,job['known'],adopt)
    durable(job['prefix'].with_suffix('.descendants.json'),{'leader_pid':proc.pid,
        'births':{str(k):v for k,v in job['known'].items()},'no_raw_commands':True})


def spawn_owned(argv,env,prefix,ownership_path,children,stdout_kind='unknown'):
    numeric.enable_subreaper();prefix=Path(prefix)
    gate_read,gate_write=os.pipe()
    gate='import os,sys;fd=int(sys.argv[1]);go=os.read(fd,1);os.close(fd);assert go==b"G";os.execvp(sys.argv[2],sys.argv[2:])'
    proc=subprocess.Popen([sys.executable,'-c',gate,str(gate_read),*argv],env=env,pass_fds=(gate_read,),
        start_new_session=True,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
        text=True,encoding='utf-8',errors='replace')
    os.close(gate_read);job=None
    try:
        row=numeric.process(proc.pid)
        assert row and row['pgid']==proc.pid and row['session']==proc.pid
        owner=safe_owner(row);children.append((proc,owner))
        receipt=dict(row,argv_sha256=hashlib.sha256(json.dumps(argv,separators=(',',':')).encode()).hexdigest(),
            executable=Path(argv[0]).name,exec_gate='Child blocked until both owner receipts were fsynced')
        durable(prefix.with_suffix('.exec-owner.json'),receipt)
        durable(ownership_path,[value for _,value in children])
        job={'known':{proc.pid:row['birth']},'prefix':prefix,'threads':[],'errors':[],'owner':owner}
        _jobs[proc.pid]=job
        # Readiness polling may start as soon as exec is released.
        for suffix in ('.jsonl','.stderr'):prefix.with_suffix(suffix).write_text('')
        def reader(pipe,path,kind):
            try:
                with path.open('w') as output:
                    for line in iter(lambda:pipe.readline(65536),''):
                        safe=filtered_bpf_line(line) if kind=='bpf' else filtered_output_line(line)
                        output.write(json.dumps(safe,sort_keys=True)+'\n');output.flush()
            except BaseException as exc:job['errors'].append(type(exc).__name__)
        for pipe,suffix,kind in ((proc.stdout,'.jsonl',stdout_kind),(proc.stderr,'.stderr','unknown')):
            thread=threading.Thread(target=reader,args=(pipe,prefix.with_suffix(suffix),kind),daemon=True)
            job['threads'].append(thread);thread.start()
        os.write(gate_write,b'G');os.close(gate_write);gate_write=None
        return proc,owner
    finally:
        if gate_write is not None:
            os.close(gate_write)
            # Even registration/output failure reaches exact numeric cleanup.
            known={proc.pid:row['birth']} if 'row' in locals() and row else {}
            numeric.cleanup(proc.pid,known,adopt=False);proc.wait(timeout=3)
            for pipe in (proc.stdout,proc.stderr):pipe.close()


def peek_owned(proc):
    if proc.returncode is not None:return proc.returncode
    refresh(proc)
    status=os.waitid(os.P_PID,proc.pid,os.WEXITED|os.WNOHANG|os.WNOWAIT)
    if status is None:return None
    return status.si_status if status.si_code==os.CLD_EXITED else -status.si_status


def cleanup_owned(children,global_scope=True):
    if not children:return []
    known={};reserved=[]
    for proc,owner in children:
        job=_jobs.get(proc.pid)
        if job:
            numeric.scan(proc.pid,job['known'],False);known.update(job['known'])
        known[owner['pid']]=owner['birth']
        current=numeric.process(owner['pid'])
        if current and current['birth']==owner['birth']:reserved.append((proc,owner))
        if proc.returncode is None:
            status=os.waitid(os.P_PID,proc.pid,os.WEXITED|os.WNOHANG|os.WNOWAIT)
            if status is not None and job is not None:job['observed_exit']=status.si_status if status.si_code==os.CLD_EXITED else -status.si_status
    # The earliest unreaped observer reserves the global job tree identity.
    anchor=min(reserved or children,key=lambda pair:pair[1]['birth'])
    receipt=numeric.cleanup(anchor[0].pid,known,adopt=global_scope)
    for proc,owner in children:
        if proc.returncode is None:
            proc.wait(timeout=3)
            if _jobs.get(proc.pid,{}).get('observed_exit') is not None:proc.returncode=_jobs[proc.pid]['observed_exit']
        job=_jobs.get(proc.pid)
        if job:
            for thread in job['threads']:thread.join(timeout=3)
            assert all(not thread.is_alive() for thread in job['threads']) and not job['errors'],'Owned output reader failed'
            proc.stdout.close();proc.stderr.close()
            durable(job['prefix'].with_suffix('.cleanup.json'),dict(receipt,
                scope='all observer jobs including adopted forks' if global_scope else 'this job group/session/known descendants; final global drain still required'))
    return [{'owner':owner,'live_members_remaining':[]} for _,owner in children]


def finish_owned(proc,owner,seconds,children=None,global_scope=False):
    deadline=time.monotonic()+seconds
    while True:
        code=peek_owned(proc)
        if code is not None:break
        if time.monotonic()>=deadline:raise subprocess.TimeoutExpired('owned observer',seconds)
        time.sleep(.025)
    cleanup_owned(children if children is not None else [(proc,owner)],global_scope=global_scope)
    return code


def recover_persisted(out,model_pid,controller_helper):
    """External recovery: signal only birth-bound controller/observer identities.

    No adoption of this recovery process's children. Task receipts and the
    controller's still-live ancestry identify escaped observer descendants.
    The graceful controller gets the first opportunity to reap its children.
    """
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # A delayed SSH run must not create observers after cleanup returned.
    (out/'recovery-stop').touch()
    owners=[];controller=None;known={}
    path=out/'ownership.json'
    if path.exists():owners=json.loads(path.read_text())
    controller_path=out/'controller-owner.json'
    if controller_path.exists():controller=json.loads(controller_path.read_text())
    # Registration failure can leave an exec-gate receipt before the combined
    # owner ledger; that child still belongs to this exact task.
    for path in out.glob('*.exec-owner.json'):
        row=json.loads(path.read_text())
        assert set(row)=={'pid','state','ppid','pgid','session','birth','argv_sha256','executable','exec_gate'}
        candidate=safe_owner(row)
        existing=[owner for owner in owners if owner['pid']==candidate['pid']]
        if existing:assert existing==[candidate]
        else:owners.append(candidate)
    for owner in owners+([controller] if controller else []):
        assert set(owner)=={'pid','state','pgid','birth','command'}
        assert all(type(owner[key]) is int and owner[key]>0 for key in ('pid','pgid','birth'))
        assert owner['pid']==owner['pgid'] and owner['pid']!=model_pid
        known[owner['pid']]=owner['birth']
    for path in out.glob('*.descendants.json'):
        receipt=json.loads(path.read_text())
        assert receipt['leader_pid'] in known and receipt['no_raw_commands'] is True
        for pid,born in receipt['births'].items():
            assert pid.isdigit() and type(born) is int and born>0 and int(pid)!=model_pid
            known[int(pid)]=born
    def selected():
        rows={}
        for owner in owners+([controller] if controller else []):
            rows.update(numeric.scan(owner['pid'],known,False))
        assert model_pid not in rows,'Serving process cannot be an owned observer'
        return rows
    if controller:
        row=numeric.process(controller['pid'])
        if row and row['birth']==controller['birth'] and row['state']!='Z':
            raw=Path(f"/proc/{row['pid']}/cmdline").read_bytes().replace(b'\0',b' ').decode(errors='replace')
            assert controller_helper+' run' in raw,'Controller command differs from its receipt'
            selected();numeric.signal_exact(row,signal.SIGTERM)
            # Controller cleanup itself has a three-second TERM grace; allow
            # it to finish instead of interrupting that handler a second time.
            deadline=time.monotonic()+4
            while selected() and time.monotonic()<deadline:time.sleep(.025)
    for signum,budget in ((signal.SIGTERM,.5),(signal.SIGKILL,8)):
        for row in selected().values():
            if row['state']!='Z' and not (signum==signal.SIGTERM and controller and row['pid']==controller['pid']):
                numeric.signal_exact(row,signum)
        deadline=time.monotonic()+budget
        while selected() and time.monotonic()<deadline:time.sleep(.025)
    remaining=selected()
    result=[{'owner':owner,'remaining':[safe_owner(row) for row in remaining.values()]} for owner in owners+([controller] if controller else [])]
    durable(out/'recovery-cleanup.json',{'status':'PASS' if not remaining else 'FAIL','records':result,
        'birth_bound_only':True,'no_model_signals':True})
    return result
