"""Private copy of reviewed numeric ownership; add boot equality to PID-fd signals.
Dedicated serialized supervisors only; no serving process is selected by name.
"""
import ctypes,os,signal,time
from pathlib import Path
def process(pid):
    try:
        row=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,state=row[0],ppid=int(row[1]),pgid=int(row[2]),session=int(row[3]),birth=int(row[19]),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except (FileNotFoundError,ProcessLookupError):return None

def scan(leader,known,adopt=True):
    rows={}
    for name in Path('/proc').iterdir():
        if name.name.isdigit():
            row=process(int(name.name))
            if row:rows[row['pid']]=row
    reserved=rows.get(leader,{}).get('birth')==known.get(leader) and known.get(leader) is not None
    selected={pid:r for pid,r in rows.items() if (reserved and (r['pgid']==leader or r['session']==leader)) or known.get(pid)==r['birth'] or (adopt and r['ppid']==os.getpid() and known.get(leader) is not None and r['birth']>=known[leader])}
    while True:
        more={pid:r for pid,r in rows.items() if r['ppid'] in selected and pid not in selected}
        if not more:break
        selected.update(more)
    known.update({pid:r['birth'] for pid,r in selected.items()})
    return selected

def signal_exact(row,signum):
    # A pidfd pins the selected process across the birth check and signal.
    try:fd=os.pidfd_open(row['pid'])
    except ProcessLookupError:return
    try:
        current=process(row['pid'])
        if current and current['birth']==row['birth'] and current['boot']==row['boot']:
            signal.pidfd_send_signal(fd,signum)
    except ProcessLookupError:pass
    finally:os.close(fd)

def cleanup(leader,known,adopt=True):
    # Caller keeps leader unreaped, reserving its process-group identity.
    owned=scan(leader,known,adopt)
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
            reap_orphans(leader,known)
            owned=scan(leader,known,adopt)
            if not any(pid!=leader or r['state']!='Z' for pid,r in owned.items()):break
            time.sleep(.05)
    if group_owned:
        try:os.killpg(leader,signal.SIGKILL)
        except ProcessLookupError:pass
    for row in scan(leader,known,adopt).values():
        if not group_owned or row['pgid']!=leader:signal_exact(row,signal.SIGKILL)
    end=time.monotonic()+10
    while time.monotonic()<end:
        reap_orphans(leader,known)
        owned=scan(leader,known,adopt)
        if not any(pid!=leader or r['state']!='Z' for pid,r in owned.items()):
            return {'status':'PASS','remaining_owned_descendants':[],'leader_reserved_until_cleanup':True}
        time.sleep(.05)
    raise RuntimeError('Owned descendants remained after group kill: '+repr(list(owned.values())))

def enable_subreaper():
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
