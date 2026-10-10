#!/usr/bin/env python3
"""Local plan by default; finite continuation with bounded read-only FD-race observations."""
import argparse, fcntl, hashlib, importlib.util, ipaddress, json, math, os, re
import shlex, signal, socket, subprocess, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
B = G/'codex/serial-prefix-control-arm-v3'
MANIFEST = '1d61ecc25d69ee5c81f2c329c0e8f87c944a54da7d0ec35d8bad3e6a06be7549'
PINS = {'src/transport.py':'caf25feccace2e40a0acd9061893d325e8342bcf04e3b8e39bbfd4a7fe7b5c25',
        'src/owned.py':'da659f581e66a7646e03cb014e5328d0544cb66dc5d1ec359245d74a256cd9a7',
        'src/ownership.py':'8ce2e63d83d0681d2214a6c2ead9f10c3ecfb9ef72dfa029beeb9b75c9257da4'}
HOSTS = ('strix-1','strix-2','strix-3','strix-4')
RANKS = {'strix-1':3,'strix-2':2,'strix-3':0,'strix-4':1}
UNIT = 'glm53-serve.service'
LAUNCHER = '/nix/store/l32sbq645v6qxsmqwbm751ypzhmlf1jb-glm53-serve/bin/glm53-serve'
RUNTIME = '/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20'
SOURCE_PINS = {LAUNCHER:'528acc561584a09bcf6261a18a281dab795a7fb7c88d8d9e82309f8ce1cbd96f',
 RUNTIME+'/bin/sglang-python':'f26fc843f939a6e87a8062b0e4abde262d37400c627d282292d0d9f259a00d52',
 '/nix/store/sv4cy8imw63axx9s0kw7rkghyfmd3fqp-glm53-node.sh':'8ba67a4d98d1f2f29d98b4d7cab17ce7484bdc969e529e98966b086a628ecb94'}
PATH_FILE = '/run/systemd/system/glm53-serve.service.d/50-path.conf'
PATH_BYTES = b'[Service]\nEnvironment=PATH=/run/current-system/sw/bin\n'
PATH_SHA = '004b712a80eaee4b45ea92e07ad6a7e441444599faaf87c11ffd02db99ae009a'
REMOTE_ROOT = Path('/run/glm53-rank0-continuation-v4')
FAILED = G/'runs/codex-rank0-approved-recovery-v3-20261010T1214Z'
FAILED_PINS = {'result.json':'28da576087cd101337701d50a0ff55abea59f1c4d2e8c8c31a65ee52e8ee58ca',
 'before.json':'b646b674cf50d14fa80295aa78fd5293a781db4da6722643d6c0a967e6b11e7d',
 'source.py':'e05b69c27e0e5166db8b61f0ac54cb4ee30dc5c24029f81d4db42bc341957678',
 'cleanup.json':'a6673fd07e6df18ee25edb6837f03dab6416fa79d6a255b4eefd158410a00d3e'}
FAILED_CONTEXT_INVENTORY = '11c28708eb213579bc10235d97586a150d3df32a4e4a062eb5e914a52c9d8e8f'
AUTHORIZATION = G/'runs/codex-rank0-lease-recovery-v3-20261010T1214Z/root-user-authorization.json'
AUTHORIZATION_SHA = '4b4432ac3024a085fcfc884ae6ed69078cc4d84d0ad657e8054e9fbde36cf2b4'
INNER_ERROR = G/'runs/codex-rank0-preflight-inner-error-v1-20261010T1221Z/diagnostic-result.json'
INNER_ERROR_SHA = '9dff10ff9bbe02692a11422adfbfd75ad3548c2c48abc4005df626d306ef2007'
SSH = ('ssh','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ControlMaster=no','-o','ControlPath=none')

def need(value, code):
    if not value: raise ValueError(code)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v): return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(p): return json.loads(Path(p).read_bytes())
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def fresh(path,value):
    path=Path(path)
    need(path.is_absolute() and '..' not in path.parts and not any(p.is_symlink() for p in (path,*path.parents)), 'OUTPUT_SYMLINK_OR_RELATIVE')
    path.parent.mkdir(parents=True,exist_ok=True)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as f:json.dump(value,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def support():
    need(sha(B/'manifest.json')==MANIFEST,'SUPPORT_MANIFEST')
    m=read(B/'manifest.json')
    for n,h in PINS.items():need(m['files'][n]==h and sha(B/n)==h,'SUPPORT_PIN')
    sys.path.insert(0,str(B/'src'))
    return m,load('rank0_owned',B/'src/owned.py'),load('rank0_identity',B/'src/ownership.py')
def local_plan():
    m,_,_=support()
    for p,h in SOURCE_PINS.items():need(sha(p)==h,'LOCAL_PRODUCTION_SOURCE')
    need(hashlib.sha256(PATH_BYTES).hexdigest()==PATH_SHA,'PATH_BYTES')
    return {'schema':'GLM53_RANK0_REBOOT_CONTINUATION_V4','status':'LOCAL_SOURCE_PLAN_ONLY',
      'controller_sha256':sha(__file__),'failed_attempt':failed_attempt()['pins'],'support_manifest_sha256':MANIFEST,'support_pins':PINS,
      'eligible_production_launcher':LAUNCHER,'eligible_runtime':RUNTIME,'source_pins':SOURCE_PINS,
      'local_python':m['binding']['local_python'],'remote_python':m['binding']['remote_python'],
      'reboot_hosts':['strix-3'],'outer_seconds':2100,'stop_seconds':350,'reboot_return_seconds':360,
      'ready_seconds':600,'independent_chat_seconds':60,'strict_idle_seconds':30,
      'readonly_sampling_seconds':120,'maximum_four_host_cohorts':8,'required_consecutive_zero_error_samples_per_host':2,
      'readonly_pair_scope':'ASYNCHRONOUS_PER_HOST_NATIVE_CAPTURE_PAIRS','atomic_or_global_two_zero_cohorts_claim':False,
      'foreign_Claude_left_running':True,'fleet_exclusive':False,'live_action_performed':False,
      'PM4_off_or_arithmetic_change':False,'current_production_binding_attested':False}

def command(raw,host):
    """Exclude dynamic systemd execution timestamps/status from the command hash."""
    need(len(raw)<=65536 and raw.count('argv[]=')==raw.count('path=')==1,'ONE_EXECSTART')
    m=re.search(r'path=([^;]+?)\s*;\s*argv\[\]=([^;]+?)\s*;\s*ignore_errors=(yes|no)',raw)
    need(m is not None and m[3]=='no','EXECSTART_ENCODING')
    path=m[1].strip();argv=shlex.split(m[2].strip())
    need(len(argv)==9 and argv[0]==path and re.fullmatch(r'/nix/store/[a-z0-9]{32}-[^/]+/bin/flock',path),'EXECSTART_FLOCK')
    need(argv[1:6]==['--exclusive','--wait','600','/tmp/ds41-gpu.lock',LAUNCHER]
         and argv[6:8]==[str(RANKS[host]),'--host'],'UNCHANGED_PRODUCTION_COMMAND')
    ip=ipaddress.ip_address(argv[8]);need(ip.version==4 and not ip.is_loopback and not ip.is_unspecified,'PRODUCTION_BIND_ADDRESS')
    return {'normalized_sha256':digest({'path':path,'argv':argv,'ignore_errors':False}),
            'flock_path':path,'launcher':LAUNCHER,'rank':RANKS[host],'host_arg_sha256':hashlib.sha256(argv[8].encode()).hexdigest()}

def proc(pid):
    try:
        a=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return {'pid':pid,'birth':int(a[19]),'ppid':int(a[1]),'boot':Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (FileNotFoundError,ProcessLookupError):return None
def clients(service):
    """Proc FD symlink reads only; no device opens, queries or profiler calls."""
    paths=[p for p in Path('/proc').iterdir() if p.name.isdecimal()];need(len(paths)<=16384,'PROC_BOUND')
    rows=[];errors={};gone=0;count=0
    for p in paths:
        before=proc(int(p.name))
        if before is None:gone+=1;continue
        try:
            directory=os.open(p/'fd',os.O_RDONLY|os.O_DIRECTORY|os.O_CLOEXEC);devices=set();fd_count=0
            try:
                # Streaming reads keep scandir's own duplicate FD alive during a self-scan.
                with os.scandir(directory) as entries:
                    for fd in entries:
                        fd_count+=1;need(fd_count<=8192,'FD_BOUND')
                        try:target=os.readlink(fd.name,dir_fd=directory)
                        except FileNotFoundError:
                            errors['FD_DISAPPEARED']=errors.get('FD_DISAPPEARED',0)+1;continue
                        if re.fullmatch(r'/dev/(?:kfd|dri/(?:renderD|card)[0-9]+)',target):devices.add(target)
            finally:os.close(directory)
            count+=1
            if devices:
                after=proc(before['pid'])
                need(after==before,'GPU_CLIENT_BIRTH_CHANGED')
                rows.append({'identity':before,'devices':sorted(devices),'role':'PRODUCTION_CGROUP' if before['pid'] in service else 'OTHER_GPU_CLIENT'})
                need(len(rows)<=256,'CLIENT_BOUND')
        except FileNotFoundError:
            if proc(before['pid']) is None:gone+=1
            else:errors['LIVE_PROC_READ_FAILED']=errors.get('LIVE_PROC_READ_FAILED',0)+1
        except (OSError,ValueError) as e:errors[type(e).__name__]=errors.get(type(e).__name__,0)+1
    return {'GPU_clients':rows,'proc_read_errors':errors,'process_directories':len(paths),'FD_directories_read':count,
            'processes_gone_before_read':gone,'device_opens':False,'complete_GPU_exclusivity_claim':False}

def snapshot(host):
    need(socket.gethostname()==host and host in HOSTS,'HOST')
    props=['ActiveState','SubState','MainPID','ControlGroup','ExecStart','Environment','FragmentPath','DropInPaths','NRestarts']
    raw=subprocess.check_output(['systemctl','show',UNIT,*['--property='+p for p in props]],text=True,timeout=5)
    need(len(raw)<=131072,'UNIT_BOUND');v=dict(line.split('=',1) for line in raw.splitlines());need(set(v)==set(props),'UNIT_FIELDS')
    cmd=command(v['ExecStart'],host);env=shlex.split(v['Environment'])
    need(len(env)<=256 and all(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*=.*',e,re.S) for e in env),'UNIT_ENV_ENCODING')
    need(len({e.split('=',1)[0] for e in env})==len(env),'UNIT_ENV_DUPLICATE')
    env=sorted(env);epath=[e for e in env if e.startswith('PATH=')]
    declared=Path(v['FragmentPath']);fragment=declared.resolve(strict=True)
    need(str(declared)==('/etc/systemd/system/'+UNIT) or declared==fragment,'BASE_FRAGMENT_DECLARATION')
    need(re.fullmatch(r'/nix/store/[a-z0-9]{32}-[^/]+/glm53-serve\.service',str(fragment)),'BASE_FRAGMENT')
    drop=[]
    for name in shlex.split(v['DropInPaths']):
        need(name==PATH_FILE and not Path(name).is_symlink(),'UNREVIEWED_DROPIN')
        drop.append({'path':name,'sha256':sha(name)})
    need(drop in ([],[{'path':PATH_FILE,'sha256':PATH_SHA}]),'PATH_DROPIN_PIN')
    cg=v['ControlGroup'];need(cg in ('','/system.slice/'+UNIT),'CGROUP')
    root=Path('/sys/fs/cgroup/system.slice')/UNIT;pids=set()
    if root.is_dir():
        files=list(root.rglob('cgroup.procs'));need(len(files)<=128,'CGROUP_BOUND')
        for p in files:
            text=p.read_text();need(len(text)<=32768,'CGROUP_PID_BOUND')
            pids.update(int(x) for x in text.split());need(len(pids)<=512,'CGROUP_MEMBERS_BOUND')
    identities=[proc(p) for p in sorted(pids)];need(all(identities),'CGROUP_IDENTITY_RACE')
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();need(re.fullmatch(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',boot),'BOOT')
    main=int(v['MainPID']);ident=proc(main) if main else None
    need(main==0 or (ident is not None and main in pids),'MAIN_CGROUP')
    for p,h in SOURCE_PINS.items():need(sha(p)==h,'REMOTE_PRODUCTION_SOURCE')
    wrapper=Path(RUNTIME)/'bin/sglang-python';need(wrapper.is_file(),'RUNTIME_WRAPPER')
    c=clients(pids)
    need((proc(main) if main else None)==ident and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot,'SNAPSHOT_IDENTITY_CHANGED')
    return {'host':host,'boot':boot,'main':ident,'active_state':v['ActiveState'],'sub_state':v['SubState'],'restart_count':int(v['NRestarts']),
      'command':cmd,'environment_sha256':digest(env),'environment_without_PATH_sha256':digest([e for e in env if not e.startswith('PATH=')]),
      'PATH_value_sha256':hashlib.sha256(epath[0].encode()).hexdigest() if epath else None,
      'base_fragment':{'path':str(fragment),'sha256':sha(fragment)},'dropins':drop,
      'source_pins':{**SOURCE_PINS,str(wrapper):sha(wrapper)},'cgroup_processes':identities,'GPU':c,
      'capture_UTC_ns':time.time_ns(),'raw_environment_or_commands_persisted':False,'source_is_complete_runtime_attestation':False}

def equivalent(current,expected,allow_missing_path=False):
    keys=('host','boot','command','base_fragment','source_pins','environment_without_PATH_sha256')
    need(all(current[k]==expected[k] for k in keys),'BOOT_OR_ORIGINAL_CONFIG_CHANGED')
    if not allow_missing_path:
        need(current['dropins']==expected['dropins'] and current['environment_sha256']==expected['environment_sha256'],'ORIGINAL_ENV_OR_DROPINS_CHANGED')
    else:need(current['dropins'] in ([],expected['dropins']),'UNREVIEWED_BOOT_DROPINS')
def clean_stopped(row):
    need(row['main'] is None and row['active_state']=='inactive' and not row['cgroup_processes'],'UNIT_NOT_FULLY_STOPPED')
    need(row['GPU']['proc_read_errors']=={} and row['GPU']['GPU_clients']==[],'GPU_CLIENTS_NOT_ZERO')

def safe_record(value,context):
    """Only locally defined projections can cross stdout; unknown bytes become hashes."""
    need(type(value) is dict,'FRAME_DICT')
    if set(value)=={'remote_cleanup'}:
        v=value['remote_cleanup'];need(type(v) is dict and v.get('status')=='PASS' and v.get('remaining_owned_descendants')==[],'ZERO_CLEANUP_FRAME')
        need(set(v)=={'status','remaining_owned_descendants','scope','anchor_reservation_claim'}
             and v['scope']=='aggregate prior birth identities and this controllers adopted children'
             and v['anchor_reservation_claim']=='NOT_ASSERTED','CLEANUP_SCOPE');return True
    need(set(value)=={'record'},'RECORD_ENVELOPE');r=value['record']
    need(type(r) is dict and r.get('host')==context['host'],'RECORD_HOST')
    if context['action']!='snapshot':
        keys={'host','action','boot','accepted'}|({'PATH_sha256'} if context['action']=='repair-path' else set())
        need(set(r)==keys and r['action']==context['action'] and r['accepted'] is True,'ACTION_RECORD')
        if 'PATH_sha256' in r:need(r['PATH_sha256']==PATH_SHA,'PATH_ACTION_PIN')
    else:
        keys={'host','boot','main','active_state','sub_state','restart_count','command','environment_sha256','environment_without_PATH_sha256','PATH_value_sha256',
              'base_fragment','dropins','source_pins','cgroup_processes','GPU','capture_UTC_ns','raw_environment_or_commands_persisted','source_is_complete_runtime_attestation'}
        need(set(r)==keys and r['raw_environment_or_commands_persisted'] is False and r['source_is_complete_runtime_attestation'] is False,'SNAPSHOT_SCOPE')
        for k in ('environment_sha256','environment_without_PATH_sha256'):need(re.fullmatch('[0-9a-f]{64}',r[k]),'ENV_HASH')
        need(r['PATH_value_sha256'] is None or re.fullmatch('[0-9a-f]{64}',r['PATH_value_sha256']),'PATH_HASH')
        need(r['source_pins']==SOURCE_PINS,'SNAPSHOT_SOURCE_PINS')
        need(r['dropins'] in ([],[{'path':PATH_FILE,'sha256':PATH_SHA}]),'SNAPSHOT_DROPIN')
        need(set(r['base_fragment'])=={'path','sha256'} and re.fullmatch(r'/nix/store/[a-z0-9]{32}-[^/]+/glm53-serve\.service',r['base_fragment']['path'])
             and re.fullmatch('[0-9a-f]{64}',r['base_fragment']['sha256']),'SNAPSHOT_BASE')
        cmd=r['command'];need(set(cmd)=={'normalized_sha256','flock_path','launcher','rank','host_arg_sha256'} and cmd['launcher']==LAUNCHER
             and type(cmd['rank']) is int and cmd['rank']==RANKS[r['host']] and re.fullmatch(r'/nix/store/[a-z0-9]{32}-[^/]+/bin/flock',cmd['flock_path'])
             and all(re.fullmatch('[0-9a-f]{64}',cmd[k]) for k in ('normalized_sha256','host_arg_sha256')),'SNAPSHOT_COMMAND')
        need(r['active_state'] in ('active','inactive','activating','deactivating','failed') and re.fullmatch('[a-z-]{1,64}',r['sub_state'])
             and type(r['restart_count']) is int and r['restart_count']>=0 and type(r['capture_UTC_ns']) is int and r['capture_UTC_ns']>0,'SNAPSHOT_UNIT_TYPES')
        ids=r['cgroup_processes'];need(type(ids) is list and len(ids)<=512,'SNAPSHOT_MEMBER_BOUND')
        def ident(a):
            need(type(a) is dict and set(a)=={'pid','birth','ppid','boot'} and all(type(a[k]) is int and a[k]>=0 for k in ('pid','birth','ppid'))
                 and a['pid']>1 and a['birth']>0 and a['boot']==r['boot'],'SNAPSHOT_IDENTITY')
        for a in ids:ident(a)
        if r['main'] is not None:ident(r['main']);need(r['main'] in ids,'SNAPSHOT_MAIN_MEMBER')
        gpu=r['GPU'];need(set(gpu)=={'GPU_clients','proc_read_errors','process_directories','FD_directories_read','processes_gone_before_read','device_opens','complete_GPU_exclusivity_claim'}
             and gpu['device_opens'] is False and gpu['complete_GPU_exclusivity_claim'] is False,'GPU_METADATA_SCOPE')
        need(all(type(gpu[k]) is int and 0<=gpu[k]<=16384 for k in ('process_directories','FD_directories_read','processes_gone_before_read')),'GPU_COUNTS')
        need(type(gpu['proc_read_errors']) is dict and all(re.fullmatch('[A-Za-z_]{1,64}',k) and type(n) is int and 0<n<=16384 for k,n in gpu['proc_read_errors'].items()),'GPU_ERRORS')
        need(type(gpu['GPU_clients']) is list and len(gpu['GPU_clients'])<=256,'GPU_CLIENT_BOUND')
        for a in gpu['GPU_clients']:
            need(set(a)=={'identity','devices','role'} and a['role'] in ('PRODUCTION_CGROUP','OTHER_GPU_CLIENT'),'GPU_CLIENT_FIELDS');ident(a['identity'])
            need(type(a['devices']) is list and 0<len(a['devices'])<=16 and all(re.fullmatch(r'/dev/(?:kfd|dri/(?:renderD|card)[0-9]+)',d) for d in a['devices']),'GPU_DEVICES')
    need(re.fullmatch(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',r['boot']),'RECORD_BOOT');return True

def ticket(context):
    """Shared ticket cancellation remains effective after failed/disconnected SSH."""
    need(not Path(context['shared_cancel']).exists() and not Path(context['remote_out'],'cancel').exists(),'SHARED_OR_NODE_CANCELLATION')
    need(time.time_ns()<=context['expires_UTC_ns'],'STAGE_TICKET_EXPIRED')
    if context['action']!='snapshot':
        p=Path(context['approval_path']);need(sha(p)==context['approval_sha256'],'NODE_APPROVAL_PIN')
        a=read(p);need(a['approved'] is True and a['reboot_hosts']==['strix-3'] and a['controller_source_sha256']==context['source_sha256'],'NODE_APPROVAL_SCOPE')

def worker(context):
    ticket(context)
    host=context['host'];action=context['action']
    row=snapshot(host) if action=='snapshot' else mutation_pair(context)
    if context.get('expected') is not None:
        expected=context['expected'];equivalent(row,expected,allow_missing_path=context.get('allow_missing_path',False))
        if context.get('same_main'):need(row['main']==expected['main'],'PREFLIGHT_MAIN_BIRTH_CHANGED')
    ticket(context)
    if action=='snapshot':return row
    if action=='stop':
        stop_cohort(row)
        subprocess.run(['systemctl','stop','--no-block',UNIT],check=True,timeout=10)
        return {'host':host,'action':action,'boot':row['boot'],'accepted':True}
    clean_stopped(row)
    if action=='repair-path':
        p=Path(PATH_FILE)
        if not p.exists():
            ticket(context)
            p.parent.mkdir(parents=True,exist_ok=True)
            fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,'wb') as f:f.write(PATH_BYTES);f.flush();os.fsync(f.fileno())
        need(sha(p)==PATH_SHA,'PATH_REPAIR_MISMATCH')
        ticket(context)
        subprocess.run(['systemctl','daemon-reload'],check=True,timeout=10)
        return {'host':host,'action':action,'boot':row['boot'],'accepted':True,'PATH_sha256':sha(p)}
    if action=='start':
        ticket(context)
        subprocess.run(['systemctl','reset-failed',UNIT],check=True,timeout=10)
        ticket(context)
        subprocess.run(['systemctl','start','--no-block',UNIT],check=True,timeout=10)
        return {'host':host,'action':action,'boot':row['boot'],'accepted':True}
    need(action=='reboot' and host=='strix-3' and context['approved_reboot_hosts']==['strix-3'],'ONLY_APPROVED_RANK0_REBOOT')
    ticket(context)
    # This is the sole reboot site. No direct service or foreign-process signals.
    subprocess.run(['systemctl','reboot'],check=True,timeout=15)
    return {'host':host,'action':action,'boot':row['boot'],'accepted':True}

def node(args):
    need(sha(__file__)==args.source_sha256,'NODE_SOURCE_PIN')
    m,S,O=support();need(sha(args.context)==args.context_sha256,'NODE_CONTEXT_PIN')
    c=read(args.context);need(c['source_sha256']==args.source_sha256 and c['host']==socket.gethostname(),'NODE_CONTEXT')
    out=Path(c['remote_out']);need(out.is_relative_to(REMOTE_ROOT) and '..' not in out.parts and not any(p.is_symlink() for p in (out,*out.parents)),'NODE_NAMESPACE')
    if args.node=='worker':
        need(sha(args.context)==args.context_sha256,'WORKER_CONTEXT_PIN')
        value=worker(c);print(json.dumps({'record':value},sort_keys=True),flush=True);return 0
    out.mkdir(parents=True,exist_ok=True)
    if args.node=='cancel':
        fd=os.open(out/'cancel',os.O_WRONLY|os.O_CREAT|os.O_NOFOLLOW,0o600);os.fsync(fd);os.close(fd)
        fd=os.open(out,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
        old=(c.get('expected') or {}).get('boot');current=S.boot_id()
        O.enable_subreaper();O.diagnostic_known={};controllers=[];known={};receipts=[];errors=[]
        for p in out.glob('*-owner.json'):
            r=read(p)
            if r['boot']==current:controllers.append(r);known[r['pid']]=r['birth']
        for p in out.glob('*-descendants.json'):known.update({int(k):v for k,v in read(p)['births'].items()})
        # Close the pre-receipt startup gap by matching only this exact private
        # source/context/hash argv, never a model/service name or foreign CLI.
        targets=[];entries=[p for p in Path('/proc').iterdir() if p.name.isdecimal()];need(len(entries)<=16384,'CANCEL_PROC_BOUND')
        suffixes=[[str(Path(__file__).resolve()),'--node',mode,'--source-sha256',args.source_sha256,'--context',str(args.context),'--context-sha256',args.context_sha256] for mode in ('run','worker')]
        for p in entries:
            before=O.process(int(p.name))
            if before is None:continue
            try:
                with (p/'cmdline').open('rb') as f:raw=f.read(65537)
                prefix=raw.split(b'\0',2)
                if len(prefix)<2 or prefix[1]!=str(Path(__file__).resolve()).encode():continue
                need(len(raw)<=65536,'CANCEL_ARGV_BOUND');parts=[v.decode() for v in raw.split(b'\0') if v]
                if len(parts)==10 and parts[1:] in suffixes and Path(parts[0]).resolve()==Path(m['binding']['remote_python']).resolve():
                    after=O.process(before['pid']);need(after is not None and all(after[k]==before[k] for k in ('birth','boot','ppid')),'CANCEL_PRIVATE_IDENTITY_RACE')
                    targets.append(before);known[before['pid']]=before['birth']
            except FileNotFoundError:
                if O.process(before['pid']) is not None:errors.append('LIVE_PRIVATE_SCAN_READ_FAILED')
            except (OSError,UnicodeError,ValueError) as e:errors.append(type(e).__name__)
        controllers.extend(r for r in targets if r['pid'] not in {v['pid'] for v in controllers})
        def selected():
            rows={}
            for r in controllers:
                for pid,row in O.scan(r['pid'],known,adopt=False).items():
                    if row['state']!='Z':rows[pid]=row
            return rows
        # These historical anchors are not this process's unreaped children.
        # Use exact boot/birth pidfd signals, never a killpg reservation claim.
        for sig,seconds in ((signal.SIGTERM,2),(signal.SIGKILL,10)):
            before=selected()
            for row in before.values():
                try:O.signal_exact(row,sig)
                except Exception as e:errors.append(type(e).__name__)
            end=time.monotonic()+seconds
            while selected() and time.monotonic()<end:time.sleep(.025)
            remaining=selected()
            receipts.append({'signal':int(sig),'selected_before':[{'pid':v['pid'],'birth':v['birth'],'boot':v['boot']} for v in before.values()],
                             'remaining_after':list(remaining.values()),'anchor_reservation_claim':'NOT_ASSERTED'})
            if not remaining:break
        remaining=selected()
        status='PASS' if not errors and not remaining else 'FAIL'
        result={'status':status,'owned_remaining':list(remaining.values()),'cleanup_receipts':receipts,'errors':errors,
                'private_intent_scan_performed':True,'raw_argv_persisted':False,'anchor_reservation_claim':'NOT_ASSERTED',
                'old_expected_boot':old,'observed_boot':current,'owner_receipt_count':len(list(out.glob('*-owner.json')))}
        S.durable(out/'cancel-cleanup.json',result)
        print(json.dumps({'remote_cleanup':result},sort_keys=True),flush=True);return 0 if status=='PASS' else 1
    need(os.getpid()==os.getpgrp()==os.getsid(0),'NODE_NEW_SESSION')
    ticket(c)
    O.enable_subreaper();O.diagnostic_known={}
    S.durable(out/'controller-owner.json',dict(O.process(os.getpid()),source_sha256=args.source_sha256,context_sha256=sha(args.context)))
    child=None;records=[]
    def accept(raw):
        try:
            value=json.loads(raw);safe_record(value,c);need(set(value)=={'record'},'WORKER_FRAME');records.append(value)
        except Exception:value=S.unknown(raw)
        with (out/'output.jsonl').open('a') as f:f.write(json.dumps(value,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
    try:
        ticket(c)
        end=time.monotonic()+c['seconds']
        fresh(out/'node-budget.json',{'deadline_monotonic':end,'context_value_sha256':digest(c),'source_sha256':c['source_sha256']})
        child=S.Owned([m['binding']['remote_python'],str(Path(__file__).resolve()),'--node','worker','--source-sha256',args.source_sha256,
              '--context',str(args.context),'--context-sha256',sha(args.context)],{'PATH':'/run/current-system/sw/bin','LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1'},out,'worker',O,accept)
        while (code:=child.peek()) is None:
            need(time.monotonic()<end and not (out/'cancel').exists(),'NODE_STAGE_DEADLINE');time.sleep(.025)
        child.close();child=None;need(code==0 and len(records)==1,'NODE_STAGE_RESULT')
        print(json.dumps(records[0],sort_keys=True),flush=True)
    finally:
        if child is not None:child.close()
        aggregate=S.aggregate_cleanup(O);S.durable(out/'aggregate-cleanup.json',aggregate)
        print(json.dumps({'remote_cleanup':aggregate},sort_keys=True),flush=True)
    return 0

class Controller:
    def __init__(self,args):
        self.args=args;self.plan=local_plan();self.out=args.out
        need(self.out is not None and self.out.is_absolute() and self.out.parent==G/'runs'
             and re.fullmatch(r'codex-rank0-(?:preflight|approved)-continuation-[A-Za-z0-9_-]+',self.out.name),'FRESH_CONTROLLER_NAMESPACE')
        need(not self.out.exists() and not any(p.is_symlink() for p in (self.out,*self.out.parents)),'FRESH_CONTROLLER_OUTPUT')
        T=load('rank0_frozen_transport',B/'src/transport.py');self.lease=T.lease(args.lock_fd,G/'cluster.lock');os.set_inheritable(args.lock_fd,True)
        self.out.mkdir(mode=0o700);self.source=self.out/'source.py'
        fd=os.open(self.source,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as f:f.write(Path(__file__).read_bytes());f.flush();os.fsync(f.fileno())
        self.adapter=T.Adapter(B,MANIFEST,self.out,args.lock_fd)
        self.S=self.adapter.support;self.O=self.adapter.ownership;self.counter=0;self.launches=[];self.remote_certificates=[]
        self.initial_source=self.adapter.source_attestation()
        self.end=time.monotonic()+2100;self.failure=[];self.expected=None;self.observation_deadline=None
        fresh(self.out/'local-plan.json',dict(self.plan,lease=self.lease,mode='preflight' if args.preflight else 'execute-approved'))
    def budget(self,seconds,reserve=0):
        remaining=self.end-time.monotonic()-reserve;need(remaining>0,'OUTER_DEADLINE');return min(seconds,remaining)
    def owned(self,argv,name,seconds,accept=None):
        values=[];out=self.out/'owned';out.mkdir(exist_ok=True)
        def filtered(raw):
            try:
                v=json.loads(raw);need(accept is not None and accept(v),'TYPED_FRAME');values.append(v)
            except Exception:v=self.S.unknown(raw)
            with (out/(name+'-output.jsonl')).open('a') as f:f.write(json.dumps(v,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
        child=self.S.Owned(argv,None,out,name,self.O,filtered,inherited_fds=(self.args.lock_fd,));code=None
        try:
            end=time.monotonic()+seconds
            while (code:=child.peek()) is None:
                need(time.monotonic()<end,'OWNED_STAGE_DEADLINE');time.sleep(.025)
        finally:child.close()
        need(code==0,'OWNED_STAGE_EXIT');return values
    def remote(self,host,action,expected=None,same_main=False,allow_missing_path=False):
        self.counter+=1;name=f'{self.counter:03d}-{host}-{action}'
        need(self.counter<=128,'REMOTE_STAGE_COUNT_BOUND')
        need(host in HOSTS and (action=='snapshot' or self.args.execute_approved),'READONLY_MODE')
        seconds=self.budget(25 if action!='reboot' else 20)
        if self.observation_deadline is not None:
            need(action=='snapshot','READONLY_OBSERVATION_ONLY')
            seconds=min(seconds,self.observation_deadline-time.monotonic()-25)
            need(seconds>0,'READONLY_OBSERVATION_DEADLINE')
        context={'host':host,'action':action,'seconds':seconds,'source_sha256':sha(self.source),'expected':expected,'same_main':same_main,'allow_missing_path':allow_missing_path,
          'approved_reboot_hosts':['strix-3'] if self.args.execute_approved else [],'remote_out':str(REMOTE_ROOT/self.out.name/name),
          'shared_cancel':str(self.out/'contexts'/(name+'.cancel.json')),'expires_UTC_ns':time.time_ns()+int((seconds+10)*1e9),
          'approval_path':str(self.args.approval) if self.args.approval else None,'approval_sha256':self.args.approval_sha256}
        p=self.out/'contexts'/(name+'.json');fresh(p,context);self.launches.append((name,p,context))
        argv=[*SSH,host,shlex.join(['sudo','-n','setsid','--wait',self.plan['remote_python'],str(self.source),'--node','run',
              '--source-sha256',sha(self.source),'--context',str(p),'--context-sha256',sha(p)])]
        begin=time.time_ns()
        rows=self.owned(argv,name,seconds+3,lambda v:safe_record(v,context))
        records=[v['record'] for v in rows if 'record' in v];cert=[v['remote_cleanup'] for v in rows if 'remote_cleanup' in v]
        need(len(records)==len(cert)==1 and cert[0]['status']=='PASS' and cert[0]['remaining_owned_descendants']==[],'REMOTE_STAGE_OR_CLEANUP')
        if action=='snapshot':need(begin-5_000_000_000<=records[0]['capture_UTC_ns']<=time.time_ns()+5_000_000_000,'TICKET_CLOCK_BOUND')
        self.remote_certificates.append({'name':name,'certificate':cert[0]});return records[0]
    def all_snapshots(self,expected=None,same_main=False):
        return {h:self.remote(h,'snapshot',(expected or {}).get(h),same_main) for h in HOSTS}
    def stopped(self,hosts,expected,same_main=False,allow_missing_path=False):
        deadline=time.monotonic()+self.budget(350,reserve=150)
        for host in hosts:self.remote(host,'stop',expected[host],same_main,allow_missing_path)
        while True:
            rows={h:self.remote(h,'snapshot',expected[h],allow_missing_path=allow_missing_path) for h in hosts}
            try:
                for r in rows.values():clean_stopped(r)
                return rows
            except ValueError:
                need(time.monotonic()<deadline,'STOP_COMPLETION_DEADLINE');time.sleep(.25)
    def final_cleanup(self):
        errors=[];durable=set();aggregate=None
        def failure(name,phase,e):
            errors.append({'name':name,'phase':phase,'type':type(e).__name__,'error_sha256':hashlib.sha256(str(e).encode()).hexdigest()})
        # Shared tombstones are durable BEFORE any cancellation SSH and prevent delayed mutations.
        try:
            for name,p,c in self.launches:
                try:fresh(Path(c['shared_cancel']),{'cancelled':True,'context_sha256':sha(p)});durable.add(name)
                except Exception as e:failure(name,'shared_tombstone',e)
            end=time.monotonic()+90
            completed={r['name'] for r in self.remote_certificates}
            for name,p,c in self.launches:
                if name in completed or name not in durable:continue
                try:
                    seconds=min(15,end-time.monotonic());need(seconds>0,'REMOTE_CLEANUP_DEADLINE')
                    argv=[*SSH,c['host'],shlex.join(['sudo','-n',self.plan['remote_python'],str(self.source),'--node','cancel',
                           '--source-sha256',sha(self.source),'--context',str(p),'--context-sha256',sha(p)])]
                    rows=self.owned(argv,name+'-cancel',seconds,lambda v:set(v)=={'remote_cleanup'})
                    need(len(rows)==1 and rows[0]['remote_cleanup']['status'] in ('PASS','OLD_BOOT_TERMINATED') and rows[0]['remote_cleanup']['owned_remaining']==[],'REMOTE_FINAL_CLEANUP')
                    self.remote_certificates.append({'name':name+'-cancel','certificate':rows[0]['remote_cleanup']})
                except Exception as e:failure(name,'remote_cancel',e)
        finally:
            try:aggregate=self.S.aggregate_cleanup(self.O)
            except Exception as e:failure('local','aggregate_cleanup',e)
            fresh(self.out/'cleanup.json',{'remote_errors':errors,'remote_certificates':self.remote_certificates,'durable_tombstones':sorted(durable),'local':aggregate})
        need(not errors and aggregate is not None and aggregate['status']=='PASS' and not aggregate['remaining_owned_descendants'],'FINAL_OWNED_CLEANUP')

def failed_attempt():
    """Bind to completed failed attempt and prove no reboot was submitted by its source path."""
    for name,pin in FAILED_PINS.items():need(sha(FAILED/name)==pin,'FAILED_ATTEMPT_PIN')
    result=read(FAILED/'result.json');cleanup=read(FAILED/'cleanup.json');before=read(FAILED/'before.json')
    need(result['status']=='FAIL_SINGLE_RANK0_REBOOT_RECOVERY' and result['controller_source_sha256']==FAILED_PINS['source.py']
         and result['checks']['owned_closure'] is True and set(before)==set(HOSTS),'FAILED_ATTEMPT_COMPLETED')
    need(cleanup['local']['status']=='PASS' and cleanup['local']['remaining_owned_descendants']==[]
         and cleanup['remote_errors']==[],'FAILED_ATTEMPT_OWNED_ZERO')
    contexts={p.name:sha(p) for p in sorted((FAILED/'contexts').glob('*.json')) if not p.name.endswith('.cancel.json')}
    need(len(contexts)==16 and digest(contexts)==FAILED_CONTEXT_INVENTORY,'FAILED_CONTEXT_INVENTORY')
    need(all(read(FAILED/'contexts'/name)['action'] in ('snapshot','stop') for name in contexts),'OLD_REBOOT_CONTEXT_EXISTS')
    need(not any('reboot' in p.name for p in FAILED.iterdir()),'OLD_REBOOT_SUBMISSION_EXISTS')
    need(sha(AUTHORIZATION)==AUTHORIZATION_SHA and sha(INNER_ERROR)==INNER_ERROR_SHA,'AUTHORIZATION_AND_INNER_ERROR_PINS')
    authorization=read(AUTHORIZATION);diagnostic=read(INNER_ERROR)
    need(authorization['approved'] is True and authorization['reboot_hosts']==['strix-3'] and authorization['reboot_limit']==1,'EXISTING_ONE_REBOOT_AUTHORIZATION')
    need(diagnostic['status']=='PASS_SAVED_ERROR_AND_CURRENT_SNAPSHOTS' and diagnostic['device_or_service_actions'] is False
         and diagnostic['source_sha256']=='86e8a7ecfdc97f59f4f892cc8035723af2c50d6349ec0e7594c1883b9ccc10fb'
         and diagnostic['values'][0]['saved_inner_error']['matching_static_labels']==['PREFLIGHT_MAIN_BIRTH_CHANGED'],'SAVED_IDENTITY_GUARD_FAILURE_PROOF')
    return {'before':before,'pins':dict(FAILED_PINS,contexts_inventory_sha256=FAILED_CONTEXT_INVENTORY,
        authorization_receipt_sha256=AUTHORIZATION_SHA,inner_error_receipt_sha256=INNER_ERROR_SHA),'reboot_submitted_by_failed_attempt':False}

def client_scope(row,allow_fd_disappeared=False):
    errors=row['GPU']['proc_read_errors']
    need(errors=={} or (allow_fd_disappeared and set(errors)=={'FD_DISAPPEARED'}
         and type(errors['FD_DISAPPEARED']) is int and errors['FD_DISAPPEARED']>0),'NONRETRYABLE_GPU_SCAN_ERROR')
    need(all(v['role']=='PRODUCTION_CGROUP'
         and v['identity'] in row['cgroup_processes'] for v in row['GPU']['GPU_clients']),'CONTINUATION_GPU_CLIENT_PROOF')

def entry_cohort(row,allow_fd_disappeared=False):
    """Read-only entry accepts active production or already completed clean inactive peers."""
    need(row['dropins']==[{'path':PATH_FILE,'sha256':PATH_SHA}],'CONTINUATION_BENIGN50_ONLY')
    client_scope(row,allow_fd_disappeared)
    if row['active_state']=='inactive':
        need(row['main'] is None and not row['cgroup_processes'] and not row['GPU']['GPU_clients'],'INACTIVE_COHORT_NOT_CLEAN')
        return 'CLEAN_INACTIVE'
    need(row['active_state']=='active' and row['main'] is not None and row['main'] in row['cgroup_processes'],'CONTINUATION_ACTIVE_MAIN')
    return 'ACTIVE_PRODUCTION'

def stable_cohorts(rows,repeat,original,allow_fd_disappeared=False):
    need(set(rows)==set(repeat)==set(original)==set(HOSTS),'CONTINUATION_FOUR_HOSTS')
    for host in HOSTS:
        equivalent(rows[host],original[host]);equivalent(repeat[host],original[host])
        need(entry_cohort(rows[host],allow_fd_disappeared)==entry_cohort(repeat[host],allow_fd_disappeared),'CONTINUATION_COHORT_CHANGED')
        need(rows[host]['main']==repeat[host]['main'] and rows[host]['cgroup_processes']==repeat[host]['cgroup_processes']
             and rows[host]['GPU']['GPU_clients']==repeat[host]['GPU']['GPU_clients'],'CONTINUATION_IDENTITIES_OR_CLIENTS_CHANGED')

def stop_cohort(row):
    """Stop may encounter TP peer auto-restart; configuration/boot and client guards remain."""
    client_scope(row)
    need(row['active_state'] in ('active','activating','deactivating','inactive','failed'),'STOP_UNIT_STATE')
    if row['active_state']=='inactive':clean_stopped(row)
    if row['main'] is not None:need(row['main'] in row['cgroup_processes'],'STOP_MAIN_OUTSIDE_CGROUP')

def actual_new_boot(after,expected,before):
    need(after['strix-3']['boot']!=before['strix-3']['boot'] and expected['strix-3']['boot']!=before['strix-3']['boot']
         and all(after[h]['boot']==expected[h]['boot'] for h in HOSTS)
         and all(after[h]['boot']==before[h]['boot'] for h in HOSTS if h!='strix-3'),'ACTUAL_NEW_RANK0_AND_STABLE_PEERS_REQUIRED')

def observed_pair(c,original,anchor=None,label='entry'):
    """At most8 full rounds certify asynchronous per-host pairs; every row stays anchored."""
    start=time.monotonic();deadline=start+min(120,c.budget(120));prior_deadline=c.observation_deadline
    scope='ASYNCHRONOUS_PER_HOST_NATIVE_CAPTURE_PAIRS'
    fresh(c.out/(label+'-sampling-plan.json'),{'budget_seconds':120,'maximum_cohorts':8,'required_consecutive_zero_error_samples_per_host':2,
        'retryable_scan_error':'FD_DISAPPEARED','fixed_anchor_from_preflight':anchor is not None,
        'pair_scope':scope,'atomic_or_global_two_zero_cohorts_claim':False,'all_four_hosts_read_and_guarded_every_round':True})
    consecutive={h:[] for h in HOSTS};certified={};fixed=anchor
    c.observation_deadline=deadline
    try:
        for index in range(1,9):
            rows={};error=None;sample_path=c.out/(label+f'-sample-{index}.json')
            try:
                for host in HOSTS:
                    need(time.monotonic()<deadline,'READONLY_OBSERVATION_DEADLINE')
                    rows[host]=c.remote(host,'snapshot',(fixed or original)[host],fixed is not None)
                need(time.monotonic()<=deadline,'READONLY_OBSERVATION_DEADLINE')
                # Eligible FD errors never waive a boot/configuration/client/identity check.
                # This validates even hosts that already have a certified clean pair.
                stable_cohorts(fixed or rows,rows,original,allow_fd_disappeared=True)
            except Exception as exc:
                error={'type':type(exc).__name__,'error_sha256':hashlib.sha256(str(exc).encode()).hexdigest()}
                raise
            finally:
                fresh(sample_path,{'index':index,'elapsed_seconds':time.monotonic()-start,
                    'complete_four_hosts':set(rows)==set(HOSTS),'rows':rows,'fatal_error':error})
            if fixed is None:fixed=rows
            sample_sha=sha(sample_path)
            for host in HOSTS:
                if rows[host]['GPU']['proc_read_errors']=={}:
                    entry={'sample_index':index,'sample_file':sample_path.name,'sample_sha256':sample_sha,
                        'capture_UTC_ns':rows[host]['capture_UTC_ns'],'row_sha256':digest(rows[host]),'row':rows[host]}
                    consecutive[host]=(consecutive[host]+[entry])[-2:]
                    if len(consecutive[host])==2:certified[host]=list(consecutive[host])
                else:
                    # Reset the current streak; retain the latest earlier certified pair.
                    consecutive[host]=[]
            accepted=set(certified)==set(HOSTS)
            fresh(c.out/(label+f'-decision-{index}.json'),{'index':index,'pair_scope':scope,
                'zero_scan_errors_by_host':{h:rows[h]['GPU']['proc_read_errors']=={} for h in HOSTS},
                'consecutive_zero_error_samples_by_host':{h:len(consecutive[h]) for h in HOSTS},
                'certified_pair_sample_indices':{h:[v['sample_index'] for v in pair] for h,pair in certified.items()},
                'original_boot_config_and_production_scope_valid':True,'identity_anchor_compared':anchor is not None or index>1,
                'atomic_or_global_two_zero_cohorts_claim':False,
                'decision':'ACCEPT_PER_HOST_PAIRS' if accepted else ('COHORTS_EXHAUSTED' if index==8 else 'READONLY_NEXT_OBSERVATION')})
            if accepted:
                first={h:certified[h][0]['row'] for h in HOSTS};repeat={h:certified[h][1]['row'] for h in HOSTS}
                stable_cohorts(first,repeat,original)
                need(time.monotonic()<=deadline,'READONLY_OBSERVATION_DEADLINE')
                fresh(c.out/(label+'-pair-proof.json'),{'pair_scope':scope,'atomic_or_global_two_zero_cohorts_claim':False,
                    'all_observed_rows_fixed_anchor_checked':True,'maximum_cohorts':8,'budget_seconds':120,
                    'completed_rounds':index,'elapsed_seconds':time.monotonic()-start,
                    'rows_returned_unchanged_from_native_captures':True,
                    'host_pairs':{h:[{k:v for k,v in entry.items() if k!='row'} for entry in pair] for h,pair in certified.items()},
                    'capture_clocks_synchronized_claim':False,'complete_GPU_exclusivity_claim':False})
                return first,repeat
        raise ValueError('READONLY_OBSERVATION_COHORTS_EXHAUSTED')
    finally:c.observation_deadline=prior_deadline

def mutation_pair(context):
    """At most8 private read-only samples precede exactly one original mutation sequence."""
    need(context['action'] in ('stop','start','repair-path','reboot'),'MUTATION_OBSERVATION_ACTION')
    out=Path(context['remote_out']);budget=read(out/'node-budget.json');start=time.monotonic()
    need(budget['context_value_sha256']==digest(context) and budget['source_sha256']==context['source_sha256']
         and type(budget['deadline_monotonic']) in (int,float) and math.isfinite(budget['deadline_monotonic']),'NODE_OBSERVATION_BUDGET_PIN')
    deadline=min(start+10,budget['deadline_monotonic'],start+(context['expires_UTC_ns']-time.time_ns())/1e9)
    need(deadline>start,'NODE_OBSERVATION_DEADLINE')
    fresh(out/'mutation-sampling-plan.json',{'maximum_seconds':10,'maximum_samples':8,'required_consecutive_zero_error_samples':2,
         'deadline_monotonic':deadline,'action':context['action']})
    fixed=None;consecutive=0
    for index in range(1,9):
        row=None;error=None
        try:
            ticket(context);need(time.monotonic()<deadline,'NODE_OBSERVATION_DEADLINE')
            row=snapshot(context['host']);need(time.monotonic()<=deadline,'NODE_OBSERVATION_DEADLINE')
            if context.get('expected') is not None:equivalent(row,context['expected'],context.get('allow_missing_path',False))
            if context['action']=='stop':
                client_scope(row,allow_fd_disappeared=True)
                need(row['active_state'] in ('active','activating','deactivating','inactive','failed'),'STOP_UNIT_STATE')
                if row['main'] is not None:need(row['main'] in row['cgroup_processes'],'STOP_MAIN_OUTSIDE_CGROUP')
            else:client_scope(row,allow_fd_disappeared=True)
            if context['action']!='stop' or row['active_state']=='inactive':
                need(row['main'] is None and row['active_state']=='inactive' and not row['cgroup_processes']
                     and not row['GPU']['GPU_clients'],'MUTATION_UNIT_NOT_CLEANLY_STOPPED')
            if fixed is not None:
                equivalent(row,fixed)
                need(row['main']==fixed['main'] and row['cgroup_processes']==fixed['cgroup_processes']
                     and row['GPU']['GPU_clients']==fixed['GPU']['GPU_clients'],'NODE_OBSERVATION_IDENTITIES_OR_CLIENTS_CHANGED')
        except Exception as exc:
            error={'type':type(exc).__name__,'error_sha256':hashlib.sha256(str(exc).encode()).hexdigest()};raise
        finally:fresh(out/f'mutation-sample-{index}.json',{'index':index,'elapsed_seconds':time.monotonic()-start,'row':row,'fatal_error':error})
        if fixed is None:fixed=row
        consecutive=consecutive+1 if row['GPU']['proc_read_errors']=={} else 0
        fresh(out/f'mutation-decision-{index}.json',{'index':index,'consecutive_zero_error_samples':consecutive,
            'decision':'ACCEPT_PAIR' if consecutive==2 else ('SAMPLES_EXHAUSTED' if index==8 else 'READONLY_NEXT_OBSERVATION')})
        if consecutive==2:
            ticket(context);need(time.monotonic()<=deadline,'NODE_OBSERVATION_DEADLINE');client_scope(row)
            return row
    raise ValueError('NODE_OBSERVATION_SAMPLES_EXHAUSTED')

def preflight(c):
    evidence=failed_attempt();original=evidence['before']
    rows,repeat=observed_pair(c,original,label='preflight')
    fresh(c.out/'preflight.json',{'status':'PASS_READONLY_PREFLIGHT','controller_source_sha256':sha(c.source),'local_plan_sha256':sha(c.out/'local-plan.json'),
       'lease':c.lease,'before':rows,'repeat':repeat,'readonly_pair_proof':read(c.out/'preflight-pair-proof.json'),'failed_attempt_pins':evidence['pins'],'entry_cohorts':{h:entry_cohort(rows[h]) for h in HOSTS},
       'current_source_and_GPU_clients_guarded':True,'GPU_or_model_requests':False,
       'complete_GPU_exclusivity_claim':False,'foreign_Claude_left_running':True})
    return rows

def approved(c):
    a=c.args;need(a.approval is not None and a.approval_sha256 and sha(a.approval)==a.approval_sha256,'APPROVAL_PLAN_PIN')
    approval=read(a.approval)
    need(set(approval)=={'schema','approved','reboot_hosts','controller_source_sha256','preflight_path','preflight_sha256','authorization_receipt_sha256'}
         and approval['schema']=='GLM53_RANK0_REBOOT_APPROVAL_V1' and approval['approved'] is True
         and approval['reboot_hosts']==['strix-3'] and approval['controller_source_sha256']==sha(c.source)
         and approval['authorization_receipt_sha256']==AUTHORIZATION_SHA,'EXPLICIT_ONE_HOST_APPROVAL')
    p=Path(approval['preflight_path']);need(p.is_absolute() and p.parent.parent==G/'runs' and p.name=='preflight.json'
       and not any(x.is_symlink() for x in (p,*p.parents)) and sha(p)==approval['preflight_sha256'],'APPROVED_PREFLIGHT_PIN')
    old=read(p);final=read(p.parent/'result.json')
    evidence=failed_attempt()
    need(old['failed_attempt_pins']==evidence['pins'],'PREFLIGHT_FAILED_ATTEMPT_BINDING')
    need(old['status']=='PASS_READONLY_PREFLIGHT' and final['status']=='PASS_PREFLIGHT_AND_OWNED_CLOSURE'
         and old['controller_source_sha256']==sha(c.source) and sha(p.parent/'source.py')==sha(c.source),'COMPLETED_SOURCE_BOUND_PREFLIGHT')
    need(old['lease']['device']==c.lease['device'] and old['lease']['inode']==c.lease['inode'],'SAME_LOCK_INODE')
    fresh(c.out/'approval.json',approval)
    c.expected=old['repeat']
    _,current=observed_pair(c,evidence['before'],anchor=old['repeat'],label='execution-entry');c.expected=current
    fresh(c.out/'before.json',current)
    stopped=c.stopped(HOSTS,current,False);fresh(c.out/'stopped-before-reboot.json',stopped)
    # Fresh read of all peers must preserve their approved configurations/boots and prove zero clients.
    _,gate=observed_pair(c,current,anchor=stopped,label='reboot-final-read')
    for r in gate.values():clean_stopped(r)
    fresh(c.out/'reboot-pre-exec.json',gate)
    submission=None
    try:submission=c.remote('strix-3','reboot',current['strix-3'])
    except Exception as e:
        fresh(c.out/'reboot-submission-uncertain.json',{'type':type(e).__name__,'error_sha256':hashlib.sha256(str(e).encode()).hexdigest(),'new_boot_not_yet_attested':True})
    if submission is not None:fresh(c.out/'reboot-submission.json',submission)
    deadline=time.monotonic()+c.budget(360,reserve=750);new=None;attempt=0
    while time.monotonic()<deadline:
        attempt+=1
        try:
            row=c.remote('strix-3','snapshot')
            if row['boot']!=current['strix-3']['boot']:new=row;break
        except Exception as e:fresh(c.out/'return-attempts'/f'{attempt}.json',{'type':type(e).__name__,'error_sha256':hashlib.sha256(str(e).encode()).hexdigest()})
        time.sleep(2)
    need(new is not None,'NEW_RANK0_BOOT_DEADLINE')
    # Config proof excludes the changed boot and temporarily lost benign PATH only.
    wanted=dict(current['strix-3'],boot=new['boot']);equivalent(new,wanted,True)
    expected=dict(current);expected['strix-3']=wanted;c.expected=expected
    c.stopped(('strix-3',),{'strix-3':wanted},allow_missing_path=True)
    c.remote('strix-3','repair-path',wanted,allow_missing_path=True)
    _,prepared=observed_pair(c,expected,label='prepared-final-read')
    for r in prepared.values():clean_stopped(r)
    fresh(c.out/'prepared-after-new-boot.json',prepared)
    need(c.end-time.monotonic()>840,'READY_AND_FINAL_BUDGET_RESERVED')
    for h in HOSTS:c.remote(h,'start',expected[h])
    ready=c.adapter.ready(c.budget(600,reserve=180));fresh(c.out/'ready.json',ready)
    return expected

def run(args):
    c=Controller(args);checks={};before=None;expected=None
    def attempt(name,fn):
        try:value=fn();checks[name]=True;return value
        except Exception as e:
            checks[name]=False;c.failure.append({'phase':name,'type':type(e).__name__,'error_sha256':hashlib.sha256(str(e).encode()).hexdigest()});return None
    try:
        if args.preflight:before=attempt('readonly_preflight',lambda:preflight(c))
        else:expected=attempt('approved_one_rank_reboot_and_ready',lambda:approved(c))
    finally:
        # Never repeat a reboot/start automatically. Independent final evidence remains mandatory after failure.
        if args.execute_approved:
            attempt('independent_exact42_stop',lambda:c.adapter.production_chat(c.budget(60,reserve=90)))
            attempt('strict_seven_key_idle',lambda:c.adapter.strict_idle(c.budget(30,reserve=90)))
            expected=c.expected
            pair=attempt('final_snapshots',lambda:observed_pair(c,c.expected or failed_attempt()['before'],label='final-health-read'))
            after,repeat=pair if pair is not None else (None,None)
            if expected is not None and after is not None:
                attempt('final_original_configuration',lambda:[equivalent(after[h],expected[h]) for h in HOSTS])
                attempt('new_rank0_and_stable_peers',lambda:actual_new_boot(after,expected,failed_attempt()['before']))
                if repeat is not None:
                    attempt('post_health_stable_identities',lambda:stable_cohorts(after,repeat,expected))
                    attempt('all_active_with_benign50',lambda:need(all(r['main'] is not None and r['active_state']=='active' and r['dropins']==[{'path':PATH_FILE,'sha256':PATH_SHA}] for r in repeat.values()),'FINAL_UNIT_NOT_HEALTHY'))
                    attempt('final_GPU_client_scope',lambda:need(all(not r['GPU']['proc_read_errors'] and all(v['role']=='PRODUCTION_CGROUP' for v in r['GPU']['GPU_clients']) for r in repeat.values()),'FINAL_GPU_CLIENT_SCOPE'))
        attempt('support_source_unchanged',lambda:need(c.adapter.source_attestation()==c.initial_source,'SUPPORT_CHANGED'))
        attempt('owned_closure',c.final_cleanup)
    success=not c.failure and all(checks.values())
    result={'status':('PASS_PREFLIGHT_AND_OWNED_CLOSURE' if args.preflight else 'PASS_SINGLE_RANK0_REBOOT_RECOVERY') if success else ('FAIL_PREFLIGHT' if args.preflight else 'FAIL_SINGLE_RANK0_REBOOT_RECOVERY'),
       'checks':checks,'failures':c.failure,'controller_source_sha256':sha(c.source),'mode':'preflight' if args.preflight else 'execute-approved',
       'reboot_hosts':['strix-3'] if args.execute_approved else [],'foreign_Claude_left_running':True,'fleet_exclusive':False,
       'production_health_qualified':success if args.execute_approved else False,'numerical_or_performance_qualified':False,
       'no_automatic_further_reboot_or_restart':True,'runtime_default_thresholds_changed':False,
       'failed_attempt_pins':failed_attempt()['pins'],'actual_new_rank0_boot_attested':checks.get('new_rank0_and_stable_peers',False)}
    fresh(c.out/'result.json',result)
    if args.preflight and success:
        fresh(c.out/'approval-template.json',{'schema':'GLM53_RANK0_REBOOT_APPROVAL_V1','approved':False,'reboot_hosts':['strix-3'],
         'controller_source_sha256':sha(c.source),'preflight_path':str(c.out/'preflight.json'),'preflight_sha256':sha(c.out/'preflight.json'),'authorization_receipt_sha256':AUTHORIZATION_SHA})
    print(json.dumps({'status':result['status'],'result_sha256':sha(c.out/'result.json')}),flush=True);return 0 if success else 1

def main():
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group()
    mode.add_argument('--local-plan',action='store_true');mode.add_argument('--preflight',action='store_true');mode.add_argument('--execute-approved',action='store_true')
    p.add_argument('--out',type=Path);p.add_argument('--lock-fd',type=int);p.add_argument('--approval',type=Path);p.add_argument('--approval-sha256')
    p.add_argument('--node',choices=('run','worker','cancel'),help=argparse.SUPPRESS);p.add_argument('--context',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--source-sha256',help=argparse.SUPPRESS);p.add_argument('--context-sha256',help=argparse.SUPPRESS);args=p.parse_args()
    if args.node:return node(args)
    if not args.preflight and not args.execute_approved:
        value=local_plan()
        if args.out:fresh(args.out,value)
        else:print(json.dumps(value,sort_keys=True,indent=2))
        return 0
    need(type(args.lock_fd) is int and args.lock_fd>=0,'INHERITED_EX_FD_REQUIRED')
    need(args.out is not None and args.out.name.startswith('codex-rank0-preflight-' if args.preflight else 'codex-rank0-approved-'),'SEPARATE_MODE_NAMESPACE')
    return run(args)

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:
        print(json.dumps({'status':'CONTROLLER_ERROR','type':type(e).__name__,'error_sha256':hashlib.sha256(str(e).encode()).hexdigest()}),flush=True);raise SystemExit(1)
