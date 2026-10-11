#!/usr/bin/env python3
"""Bounded, detached guardian for one synthetic checkpoint fixture; no service/API operations."""
import argparse
import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

RUNTIME=None
FIXTURE_SECONDS=600
GUARDIAN_BOUND_SECONDS=630
LAUNCH_WAIT_SECONDS=635


def atom(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


def process(pid):
    try:
        row=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,state=row[0],ppid=int(row[1]),pgid=int(row[2]),session=int(row[3]),birth=int(row[19]))
    except (FileNotFoundError,ProcessLookupError):return None


ADOPTION_ROOT=None
REAPED=[]


def enable_subreaper():
    """One supervisor owns all its child commands; adopted orphans stay attributable."""
    global ADOPTION_ROOT
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(36,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'PR_SET_CHILD_SUBREAPER failed')
    value=ctypes.c_int()
    if libc.prctl(37,ctypes.byref(value),0,0,0)!=0 or value.value!=1:raise RuntimeError('Subreaper verification failed')
    ADOPTION_ROOT=process(os.getpid())
    return {'pid':ADOPTION_ROOT['pid'],'birth':ADOPTION_ROOT['birth'],'subreaper':True,
            'scope':'Dedicated supervisor; all direct/adopted children belong to its serialized owned commands'}


def scan(leader,known):
    rows={}
    for name in Path('/proc').iterdir():
        if name.name.isdigit():
            row=process(int(name.name))
            if row:rows[row['pid']]=row
    root=ADOPTION_ROOT
    current=process(os.getpid())
    adoption=bool(root and current and root['pid']==os.getpid() and root['birth']==current['birth'])
    selected={pid:r for pid,r in rows.items() if r['pgid']==leader or r['session']==leader or known.get(pid)==r['birth']
              or (adoption and r['ppid']==root['pid'])}
    while True:
        more={pid:r for pid,r in rows.items() if r['ppid'] in selected and pid not in selected}
        if not more:break
        selected.update(more)
    known.update({pid:r['birth'] for pid,r in selected.items()})
    # Preserve the reserved leader. Reap only identified zombie children which
    # this dedicated supervisor owns, including orphaned escaped-session forks.
    for pid,row in list(selected.items()):
        if pid==leader or row['state']!='Z' or row['ppid']!=os.getpid():continue
        current=process(pid)
        if not current or current['birth']!=known[pid]:continue
        try:done,status=os.waitpid(pid,os.WNOHANG)
        except ChildProcessError:continue
        if done:
            REAPED.append({'pid':pid,'birth':row['birth'],'wait_status':status});selected.pop(pid)
    return selected


def signal_exact(row,signum):
    # A pidfd pins the selected process across the birth check and signal.
    try:fd=os.pidfd_open(row['pid'])
    except ProcessLookupError:return
    try:
        current=process(row['pid'])
        if current and current['birth']==row['birth']:
            signal.pidfd_send_signal(fd,signum)
    except ProcessLookupError:pass
    finally:os.close(fd)


def cleanup(leader,known):
    # Caller keeps leader unreaped, reserving its process-group identity.
    owned=scan(leader,known)
    leader_row=owned.get(leader)
    group_owned=bool(leader_row and leader_row['pgid']==leader and leader_row['birth']==known.get(leader))
    if any(pid!=leader for pid in owned) or owned.get(leader,{}).get('state')!='Z':
        if group_owned:
            try:os.killpg(leader,signal.SIGTERM)
            except ProcessLookupError:pass
        for row in owned.values():
            if not group_owned or row['pgid']!=leader:signal_exact(row,signal.SIGTERM)
        end=time.monotonic()+3
        while time.monotonic()<end:
            owned=scan(leader,known)
            if not any(pid!=leader or r['state']!='Z' for pid,r in owned.items()):break
            time.sleep(.05)
    if group_owned:
        try:os.killpg(leader,signal.SIGKILL)
        except ProcessLookupError:pass
    for row in scan(leader,known).values():
        if not group_owned or row['pgid']!=leader:signal_exact(row,signal.SIGKILL)
    end=time.monotonic()+10
    while time.monotonic()<end:
        owned=scan(leader,known)
        if not any(pid!=leader or r['state']!='Z' for pid,r in owned.items()):
            return {'status':'PASS','remaining_owned_descendants':[],'leader_reserved_until_cleanup':True}
        time.sleep(.05)
    raise RuntimeError('Owned descendants remained after group kill: '+repr(list(owned.values())))


def serving_environment(fixture,plan):
    if 'original_serving_provider' not in plan:return None
    sys.dont_write_bytecode=True
    import importlib.util
    path=fixture/'owned.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['files']['owned.py'],'Serving provider validator changed'
    spec=importlib.util.spec_from_file_location('guardian_serving_provider',path)
    owned=importlib.util.module_from_spec(spec);spec.loader.exec_module(owned)
    return owned.serving_exec_environment(fixture,plan,os.environ)


def guard(args):
    out=args.out
    start=time.monotonic();leader=None;known={};exitcode=1;execution_status='ERROR'
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    signal.signal(signal.SIGPIPE,signal.SIG_IGN)
    def interrupted(signum,frame):raise RuntimeError(f'Guardian interrupted by signal {signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        assert os.getpid()==os.getpgrp()==os.getsid(0),'Guardian must own a new session'
        atom(out/'subreaper.json',enable_subreaper())
        atom(out/'guardian-owner.json',process(os.getpid()))
        for name,expected in [('remote-helper.py',args.helper_sha),('plan.json',args.plan_sha)]:
            assert hashlib.sha256((out/'fixture'/name).read_bytes()).hexdigest()==expected,name
        plan=json.loads((out/'fixture/plan.json').read_text());assert plan['runtime']==RUNTIME
        assert plan['remote_helper_sha256']==args.helper_sha
        if plan.get('component_checks') is not None:
            import importlib.util
            sys.dont_write_bytecode=True
            spec=importlib.util.spec_from_file_location('guardian_mhc_component',out/'fixture/remote-helper.py')
            component=importlib.util.module_from_spec(spec);spec.loader.exec_module(component)
            assert component.COMPONENT_CHECKS is True and plan['component_checks']==component.component_checks_profile()
            assert FIXTURE_SECONDS==1240 and GUARDIAN_BOUND_SECONDS==1270 and LAUNCH_WAIT_SECONDS==1275
            original_serving_environment=component.component_environment(out,'1')
            argv=[RUNTIME+'/bin/sglang-python',str(out/'fixture/remote-helper.py'),'--request',
                  '--campaign-lock-held','--out',str(out/'gpu.json')]
        else:
            original_serving_environment=serving_environment(out/'fixture',plan)
            argv=[RUNTIME+'/bin/sglang-python',str(out/'fixture/remote-helper.py'),'run','--campaign-lock-held',
                  '--plan',str(out/'fixture/plan.json'),'--out',str(out/'gpu.json')]
        read_fd,write_fd=os.pipe()
        leader=os.fork()
        if leader==0:
            try:
                os.close(write_fd);os.setsid()
                for signum in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(signum,signal.SIG_DFL)
                with (out/'fixture.log').open('ab',buffering=0) as log:
                    os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
                    with open(os.devnull,'rb') as inp:os.dup2(inp.fileno(),0)
                    go=os.read(read_fd,1);os.close(read_fd)
                    if go!=b'G':os._exit(125)
                    if original_serving_environment is None:os.execv(argv[0],argv)
                    else:os.execve(argv[0],argv,original_serving_environment)
            except BaseException:os._exit(126)
        os.close(read_fd)
        row=process(leader)
        if row:known[leader]=row['birth']
        try:
            end=time.monotonic()+2
            while True:
                row=process(leader)
                if row and row['pgid']==leader and row['session']==leader:break
                if time.monotonic()>=end:raise RuntimeError('Fixture child session handshake failed')
                time.sleep(.005)
            known[leader]=row['birth']
            atom(out/'fixture-owner.json',dict(**row,argv=argv,guardian=process(os.getpid()),deadline_seconds=FIXTURE_SECONDS,
                                              guardian_total_bound_seconds=GUARDIAN_BOUND_SECONDS,gate='GPU exec blocked until this receipt was fsynced'))
            if original_serving_environment is not None and plan.get('component_checks') is None:
                witness=json.loads((out/'fixture-owner.json').read_bytes())
                witness['original_serving_provider']=dict(
                    prepared_environment={k:original_serving_environment[k] for k in plan['original_serving_provider']['launch_environment']},
                    scope='Fixed allowlist prepared for the gated child exec; actual bootstrap and loaded libraries checked by helper before CUDA init.')
                atom(out/'fixture-owner.json',witness)
            if plan.get('component_checks') is not None:
                atom(out/'remote-idle-before.json',component.component_stopped('strix-3',plan['boot']))
            else:
                with urllib.request.urlopen('http://192.168.23.25:31041/v1/loads?include=core,spec',timeout=5) as response:
                    loads=json.load(response)['loads']
                keys=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_active_tokens')
                atom(out/'remote-idle-before.json',loads)
                assert loads and all(type(r.get(k)) is int and r[k]==0 for r in loads for k in keys),'Production busy before GPU exec'
            os.write(write_fd,b'G')
        finally:os.close(write_fd)
        deadline=min(time.monotonic()+FIXTURE_SECONDS,start+GUARDIAN_BOUND_SECONDS-15)
        while True:
            scan(leader,known)
            status=os.waitid(os.P_PID,leader,os.WEXITED|os.WNOHANG|os.WNOWAIT)
            if status is not None:
                exitcode=status.si_status if status.si_code==os.CLD_EXITED else 128+status.si_status
                execution_status='COMPLETED'
                break
            if time.monotonic()>=deadline:raise TimeoutError(f'Fixture exceeded{FIXTURE_SECONDS}s deadline')
            time.sleep(.05)
    except BaseException as exc:
        execution_status='TIMED_OUT' if isinstance(exc,TimeoutError) else 'ERROR'
        atom(out/'guardian-error.json',{'error':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
        exitcode=1
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
        receipt={'status':'NOT_STARTED','remaining_owned_descendants':[]}
        if leader is not None:
            try:receipt=cleanup(leader,known)
            except BaseException as exc:
                receipt={'status':'FAIL','error':repr(exc)};exitcode=1
            finally:
                end=time.monotonic()+2
                while True:
                    try:reaped=os.waitpid(leader,os.WNOHANG)[0]
                    except ChildProcessError:reaped=leader
                    if reaped:break
                    if time.monotonic()>=end:
                        receipt={'status':'FAIL','error':'Leader did not reap after SIGKILL'};exitcode=1;break
                    time.sleep(.05)
        atom(out/'remote-result.json',{'fixture_exit':exitcode,'execution_status':execution_status,'cleanup':receipt,'wall_seconds':time.monotonic()-start,
                                      'guardian_session':process(os.getpid()),'subreaper':ADOPTION_ROOT is not None,'reaped_owned_descendants':REAPED})
    return exitcode


def launch(args):
    argv=[sys.executable,__file__,'guard','--out',str(args.out),'--helper-sha',args.helper_sha,'--plan-sha',args.plan_sha]
    with (args.out/'guardian.log').open('ab',buffering=0) as log:
        child=subprocess.Popen(argv,start_new_session=True,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        # Its separate session and file-only stdio survive an SSH disconnect.
        atom(args.out/'launcher-owner.json',dict(launcher=process(os.getpid()),guardian=process(child.pid)))
        return child.wait(timeout=LAUNCH_WAIT_SECONDS)


def stop_owned(args):
    owner_path=args.out/'guardian-owner.json'
    if owner_path.exists():
        row=json.loads(owner_path.read_text());current=process(row['pid'])
        if current and current['birth']==row['birth']:signal_exact(row,signal.SIGTERM)
    end=time.monotonic()+20
    while time.monotonic()<end:
        result=args.out/'remote-result.json'
        if result.exists():
            data=json.loads(result.read_text())
            assert data['cleanup']['status'] in ('PASS','NOT_STARTED'),data
            owner=args.out/'fixture-owner.json'
            if owner.exists():
                child=json.loads(owner.read_text());current=process(child['pid'])
                assert current is None or current['birth']!=child['birth'],'Fixture leader is still alive'
                assert not scan(child['pid'],{}),'Owned process group/session still populated'
            print(json.dumps(data));return 0
        time.sleep(.1)
    raise RuntimeError('Guardian cleanup was not proven in20s')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('launch','guard','stop'));p.add_argument('--out',type=Path,required=True)
    p.add_argument('--helper-sha');p.add_argument('--plan-sha');args=p.parse_args()
    assert args.out.is_dir() and args.out.name.startswith('glm53-safe-gate-')
    if args.mode!='stop':
        assert args.helper_sha and args.plan_sha
    return {'launch':launch,'guard':guard,'stop':stop_owned}[args.mode](args)


if __name__=='__main__':raise SystemExit(main())
