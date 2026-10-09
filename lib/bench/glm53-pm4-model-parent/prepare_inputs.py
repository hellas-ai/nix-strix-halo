"""Private source deltas for the prospective PM4 parent; never executes an arm."""
import ast
import hashlib
import json
import re
import shutil
import struct
from pathlib import Path


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(text,old,new,count=1):
    assert text.count(old)==count,(old[:80],text.count(old))
    return text.replace(old,new)


def elf_symbols(path,addresses):
    """Read actual pinned ELF symbol values without a toolchain or GPU library load."""
    data=path.read_bytes();assert data[:6]==b'\x7fELF\x02\x01'
    offset=struct.unpack_from('<Q',data,40)[0]
    size,count=struct.unpack_from('<HH',data,58)
    sections=[struct.unpack_from('<IIQQQQIIQQ',data,offset+i*size) for i in range(count)]
    found={address:[] for address in addresses}
    for section in sections:
        if section[1] not in (2,11):continue
        strings=sections[section[6]];names=data[strings[4]:strings[4]+strings[5]]
        for at in range(section[4],section[4]+section[5],section[9]):
            name,info,other,index,value,length=struct.unpack_from('<IBBHQQ',data,at)
            if value in found and info&15==2:
                symbol=names[name:names.find(b'\0',name)].decode()
                found[value].append(symbol)
    assert all(found.values()),'Pinned probe entry lacks an ELF function symbol'
    return {hex(address):sorted(set(names)) for address,names in found.items()}


def private_sources(reference,native,src):
    for name in ('pm4_owned.py','pm4_redaction.py','owned-process.py'):
        shutil.copy2(Path(__file__).with_name(name),src/name)
    # Keep native generation/readback functions byte-for-byte; replace only
    # private owner/log handling with the reviewed native-v3 collector.
    shutil.copy2(native/'native/src/profile_native_capture.py',src/'profile_native_capture.py')
    native_capture=src/'profile_native_capture.py'
    native_capture.write_text(replace(native_capture.read_text(),
        'from profile_native_remote import checked_timing_snapshot',
        'from pm4_redaction import checked_timing_snapshot'))
    source=src/'pm4_model_capture.py';text=source.read_text()
    text=replace(text,'from profile_capture import request, wait_idle',
        'from profile_capture import request, wait_idle\nfrom pm4_redaction import checked_timing_snapshot,proof_snapshot\nfrom pm4_owned import spawn_owned,finish_owned')
    start=text.index('    def start(self):');end=text.index('    def attached(self):',start)
    text=text[:start]+'''    def start(self):
        self.local_children=[]
        argv=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ControlMaster=no','-o','ControlPath=none',self.host,
            shlex.join(['sudo','-n','--','/run/current-system/sw/bin/setsid',*self.command('run')[3:]])]
        self.process,self.local_owner=spawn_owned(argv,None,self.args.out/(self.host+'-owner'),
            self.args.out/(self.host+'-local-ownership.json'),self.local_children)

    def finish(self):
        code=finish_owned(self.process,self.local_owner,45,self.local_children)
        assert code==0,'Remote PM4 controller failed'
        return json.loads(self.ssh(['cat',str(self.out/'result.json')]))

    def cleanup(self):
        try:result=json.loads(self.ssh(self.command('cleanup'),timeout=15))
        except Exception as exc:result={'cleanup_error_type':type(exc).__name__}
        if self.process:
            from pm4_owned import cleanup_owned
            cleanup_owned(self.local_children,global_scope=False)
        return result

'''+text[end:]
    start=text.index("            journal=remote.ssh(['journalctl'")
    end=text.index('            phases={}',start)
    text=text[:start]+'''            journal=checked_timing_snapshot(json.loads(remote.ssh(remote.command('timing-journal',
                '--since-ns',str(report['started_realtime_ns'])),timeout=45)),report['targets'][remote.host]['pid'],remote.rank)
            write(args.out/f'{remote.host}-graph-timing.json',journal)
            samples=journal['records']
'''+text[end:]
    start=text.index('            # Raw BPF aggregate output')
    end=text.index("        report['complete']=True",start)
    text=text[:start]+'''            # The node already filtered stdout/stderr before persistence.
            proof=json.loads(remote.ssh(remote.command('proof-output')))
            clean=proof_snapshot(''.join(json.dumps(row)+'\\n' for row in proof['records']),
                ''.join(json.dumps(row)+'\\n' for row in proof['stderr']))
            assert set(proof)=={'schema','records','stderr'} and proof==clean,'Invalid filtered proof snapshot'
            write(args.out/f'{remote.host}-proof.json',clean)
'''+text[end:]
    source.write_text(text)
    source=src/'pm4_model_remote.py';text=source.read_text()
    text=replace(text,'from pm4_model_check import ready, records, markers, validate',
        'from pm4_model_check import ready, records, markers, validate\nfrom pm4_redaction import timing_journal_snapshot,proof_snapshot\nfrom pm4_owned import spawn_owned,peek_owned,finish_owned,cleanup_owned,durable,numeric,safe_owner')
    start=text.index('def write(path, value):');end=text.index('\n\ndef availability():',start)
    text=text[:start]+'def write(path,value):durable(path,value)\n'+text[end:]
    text=replace(text,"'feature_report': subprocess.check_output([str(BPFTRACE), '--info'], text=True, stderr=subprocess.STDOUT, timeout=15),",
        "'feature_report_sha256': hashlib.sha256(subprocess.check_output([str(BPFTRACE), '--info'], stderr=subprocess.STDOUT, timeout=15)).hexdigest(),")
    text=replace(text,"return {'observer':current, 'at_monotonic_ns':time.monotonic_ns(),",
        "return {'observer':safe_owner(current), 'at_monotonic_ns':time.monotonic_ns(),")
    start=text.index("    with (out/'observer-startup-stack.txt').open('w')")
    end=text.index('\n\ndef run(args):',start)
    text=text[:start]+'''    # Replaces legacy observer-startup-stack.txt with node-filtered output.
    proc,child=spawn_owned(command,environment,out/'observer-startup-stack',out/'ownership.json',children)
    result={'available':True,'observer_pid':owner['pid']}
    try:result['returncode']=finish_owned(proc,child,5)
    except subprocess.TimeoutExpired:result['timed_out']=True
    finally:result['cleanup']=cleanup_owned([(proc,child)],global_scope=False)
    return result
'''+text[end:]
    text=replace(text,"    owner = process_info(os.getpid())","    numeric.enable_subreaper()\n    owner = safe_owner(process_info(os.getpid()))")
    text=replace(text,"        result['availability'] = availability()",
        "        assert not (args.out/'recovery-stop').exists(),'Cleanup already requested'\n        result['availability'] = availability()")
    start=text.index("        with (args.out/'bpftrace.jsonl').open('w')")
    first=text.index('            deadline = time.monotonic() + 20',start)
    # Dedent the previous with body; output is now filtered by owned pipe readers.
    tail=text[first:];end=tail.index('    except BaseException as exc:')
    body='\n'.join(line[4:] if line.startswith('    ') else line for line in tail[:end].splitlines())+'\n'
    text=text[:start]+'''        assert not (args.out/'recovery-stop').exists(),'Cleanup already requested'
        proc,child_owner=spawn_owned([str(BPFTRACE), '--no-warnings', '-v', '-B', 'line', '-f', 'json', '-p', str(target['pid']),
            str(HERE/'pm4_model_proof.bt'),str(target['pid'])],env,args.out/'bpftrace',args.out/'ownership.json',children,'bpf')
        wait_owned_command(proc,child_owner,[str(BPFTRACE)])
'''+body+tail[end:]
    text=text.replace('proc.poll()','peek_owned(proc)')
    text=replace(text,'        proc.wait(timeout=8)','        code=finish_owned(proc,child_owner,8,children,global_scope=True)')
    text=replace(text,"        assert proc.returncode == 0, 'Observer did not detach cleanly'","        assert code == 0, 'Observer did not detach cleanly'")
    text=replace(text,"        result['error'] = repr(exc)","        result['error_type'] = type(exc).__name__")
    text=replace(text,"        result['cleanup'] = cleanup(children)","        result['cleanup'] = cleanup_owned(children,global_scope=True)")
    # Recovery never logs raw argv; source guard keeps the model outside signals.
    text=replace(text,"result.append({'owner':owner,'remaining':owned_group_members(owner)})",
        "result.append({'owner':safe_owner(owner),'remaining':[safe_owner(row) for row in owned_group_members(owner)]})")
    start=text.index('def recovery(args):');end=text.index('\n\ndef main():',start)
    text=text[:start]+'''def recovery(args):
    assert os.geteuid()==0
    from pm4_owned import recover_persisted
    target_path=args.out/'target.json'
    target=json.loads(target_path.read_text()) if target_path.exists() else None
    rows=recover_persisted(args.out,None if target is None else target['pid'],str(HERE/'pm4_model_remote.py'))
    print(json.dumps(rows,sort_keys=True))
'''+text[end:]
    text=replace(text,"choices=('availability','resolve','run','phase','mark','stop','cleanup')",
        "choices=('availability','resolve','run','phase','mark','stop','cleanup','timing-journal','proof-output')")
    text=replace(text,"    p.add_argument('--label',default='')","    p.add_argument('--label',default='')\n    p.add_argument('--since-ns',type=int)")
    text=replace(text,"    elif args.action == 'run':run(args)",'''    elif args.action == 'timing-journal':
        target=json.loads((args.out/'target.json').read_text());same_target(target)
        assert target['rank']==args.rank and type(args.since_ns) is int and args.since_ns>0
        try:raw=subprocess.check_output(['journalctl','-u','glm53-serve.service','--since','@'+str(args.since_ns//1000000000),
            '--no-pager','-o','cat'],text=True,stderr=subprocess.DEVNULL,timeout=35)
        except (subprocess.SubprocessError,OSError):raise RuntimeError('Unable to collect filtered timing journal') from None
        print(json.dumps(timing_journal_snapshot(raw.splitlines(),target['pid'],args.rank),sort_keys=True,allow_nan=False))
    elif args.action == 'proof-output':
        print(json.dumps(proof_snapshot((args.out/'bpftrace.jsonl').read_text(),(args.out/'bpftrace.stderr').read_text()),sort_keys=True))
    elif args.action == 'run':run(args)''')
    source.write_text(text)
    source=src/'graph_attach_control.py';text=source.read_text()
    # The observer startup check must not reap a failed gate/exec leader.
    text=replace(text,'if current["state"] == "Z" or proc.poll() is not None:',
        'if current["state"] == "Z" or __import__("pm4_owned").peek_owned(proc) is not None:')
    source.write_text(text)
    # Installer owns only its exclusive local code root; all newly imported
    # helper sources are installed/hash-checked before model startup.
    source=src/'install_pm4_model.py';text=source.read_text()
    text=replace(text,"'pm4_model_proof.bt','graph_attach_control.py')",
        "'pm4_model_proof.bt','graph_attach_control.py','pm4_owned.py','pm4_redaction.py','owned-process.py')")
    source.write_text(text)
    # Protocol/parser/function offsets remain exact original bytes.
    for name in ('pm4_model_proof.bt','pm4_model_check.py','pm4_graph_serve.sh'):
        assert (src/name).read_bytes()==(reference/'src'/name).read_bytes()
    return {name:{'original_sha256':sha(reference/'src'/name) if (reference/'src'/name).exists() else None,
        'private_sha256':sha(src/name)} for name in ('pm4_model_capture.py','pm4_model_remote.py','profile_native_capture.py',
            'install_pm4_model.py','graph_attach_control.py','pm4_owned.py','pm4_redaction.py','owned-process.py')}
