#!/usr/bin/env python3
"""Local checks by default. Root --run owns a bounded four-rank native component."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import signal
import sys
import time
import uuid

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BUILD = G / 'codex/msar-tc-abba-offline-build-v1'
RECEIPT = 'bb4b948d134847544c07b70d800c19ad5db77ed184a9b31f488d26fb6cddf6a2'
SUPPORT = G / 'codex/serial-prefix-control-v4-supervisor-root-v2.py'
SUPPORT_SHA = 'd6e2f1b7ea907d8c0d1c4c938082ac7dacbbee0151b1db1d35e41a1baa5bbf95'
HEALTH = G / 'prefill/codex/fp8-route-transpose-graph-fixture-v1/parent-arm.py'
HEALTH_SHA = '82703f4fc8cd541f39b740bdbddbf5576a303f72209f664d0e3f0e6473c45803'
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
HOSTS = ('strix-3', 'strix-4', 'strix-2', 'strix-1')
IP = {'strix-3': '192.168.25.103', 'strix-4': '192.168.25.104',
      'strix-2': '192.168.25.102', 'strix-1': '192.168.25.101'}
PHASE_TC = {'tc0-a':0,'tc106-a':106,'tc106-b':106,'tc0-b':0}
BOOTSTRAPS = {lane: ['cx5fabric0:192.168.25.103:' + str(58631 + 2*i+j) for j in range(2)]
              for i,lane in enumerate(PHASE_TC)}
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-o', 'ControlMaster=no', '-o', 'ControlPath=none']
SCP = ['scp', '-q', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-o', 'ControlMaster=no', '-o', 'ControlPath=none']
FILES = ('baseline.so','paired-native')
SOURCE_FILES = ('parent.py','remote-guardian.py','records.py','library-profile.json','shape-profile.json','nic-counters.py','proxy-affinity.h')
FROZEN_FILES = {'parent.py','remote-guardian.py','records.py','baseline.hip.cpp','paired-native.hip.cpp',
    'proxy-affinity.h','build-local.py','outer.py','library-profile.json','shape-profile.json','nic-counters.py'}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def checked():
    assert sha(SUPPORT)==SUPPORT_SHA and sha(HEALTH)==HEALTH_SHA
    h=load('tc_reviewed_support',SUPPORT)
    assert all(h.sha(h.B/name)==pin for name,pin in h.PINS.items())
    assert h.sha(h.B/'manifest.json')==h.MANIFEST
    m=h.read(h.B/'manifest.json');assert m['interpreters']['local_python']['path']==PYTHON
    assert sha(PYTHON)==m['interpreters']['local_python']['sha256']
    assert sha(BUILD/'compile-receipt.json')==RECEIPT
    receipt=h.read(BUILD/'compile-receipt.json')
    assert sha(receipt['baseline_proven_compile_path'])==receipt['baseline_proven_compile_sha256']
    assert receipt['status']=='PASS_CPU_COMPILE_ONLY' and receipt['generated_outputs_executed'] is False
    assert receipt['GPU_initialized'] is False and receipt['host_syntax_controls_passed']==1
    assert all(sha(BUILD/name)==receipt['outputs'][name] for name in FILES)
    assert all(sha(HERE/name)==pin for name,pin in receipt['sources'].items())
    profile=receipt['library_build_profile'];library=Path(profile['library'])
    assert h.read(HERE/'library-profile.json')==profile
    assert sha(library/'lib/libmscclpp.so.0')==profile['library_sha256']
    assert sha(profile['derivation'])==profile['derivation_sha256']
    assert all(sha(n)==pin for n,pin in profile['patches'].items())
    assert all(sha(library/n)==pin for n,pin in receipt['header_pins'].items())
    assert all(sha(n)==pin for n,pin in receipt['producer_sources'].items())
    assert all(sha(BUILD/(name+'.dynamic.txt'))==v['dynamic_sha256'] for name,v in receipt['elf_dynamic'].items())
    assert receipt['max_payload_bytes']==131072 and receipt['requested_ib_traffic_classes']==[0,106]
    shape=h.read(HERE/'shape-profile.json');assert shape['hidden_size']==4096 and shape['rows']==[1,2,3,4]
    assert sha(shape['checkpoint_archive'])==shape['checkpoint_archive_sha256']
    assert all(sha(n)==pin for n,pin in shape['runtime_source_pins'].items())
    return h,load('tc_reviewed_health',HEALTH),receipt

class ConcurrentOwnership:
    """Exact O with adoption disabled for an individual concurrent launcher.

    Actual aggregate adoption runs only after all individual children close.
    The dedicated parent owns every adopted child; no serving PID is seeded.
    """
    def __init__(self, O): self.O = O; self.diagnostic_known = O.diagnostic_known
    def process(self, pid): return self.O.process(pid)
    def scan(self, pid, known, adopt=True): return self.O.scan(pid, known, adopt=False)
    def cleanup(self, pid, known, adopt=True): return self.O.cleanup(pid, known, adopt=False)

def local_plan(args):
    h,health,receipt=checked()
    assert re.fullmatch('codex-msar-[a-z0-9_-]+',args.label)
    out=G/'runs'/args.label;assert not out.exists() and not out.is_symlink()
    network=Path('/mnt/Home/src/nixos-config/network.nix')
    assert 'prefix = "192.168.25";' in network.read_text()
    assert re.search(r'"strix-3"\s*=\s*\{.*?fabric\s*=\s*103;',network.read_text(),re.S)
    return h,health,receipt,{'schema':'GLM53_MSAR_TC_NATIVE_PARENT_V1','status':'LOCAL_PLAN_ONLY',
        'out':str(out),'sources':{n:sha(HERE/n) for n in SOURCE_FILES},
        'support_sha256':SUPPORT_SHA,'ownership_pins':h.PINS,'health_source_sha256':HEALTH_SHA,
        'build_receipt_sha256':RECEIPT,'cpu_bootstrap_only':False,
        'native_library':{'path':str(Path(receipt['library_build_profile']['library'])/'lib/libmscclpp.so.0'),
                          'sha256':receipt['library_build_profile']['library_sha256']},
        'native_shapes':{'hidden':4096,'rows':[1,2,3,4],'dtypes':['bf16','f32'],'max_payload_bytes':131072},
        'timing_order':'four fresh processes TC0/106/106/0; two identical two-shot handles per process with proxy-core-balanced ABBA',
        'traffic_class':{'phase_values':PHASE_TC,'readback':'both actual env()->ibTrafficClass and resolved env-library identity',
                         'on_wire_classification':'UNASSESSED'},
        'fixture_overhead':'second inactive proxy remains present, balanced across TC classes; not single-proxy model equivalence',
        'nic_counter_readonly':bool(getattr(args,'nic_counters',False)),
        'qos_policy_changed':False,'qos_scope':'optional NIC brackets require PFC3 enabled, DSCP26 mapping to priority3 and global RX/TX pause off; read-only snapshots do not prove no transient change',
        'binary_pins':receipt['outputs'],'binary_paths':{n:str(BUILD/n) for n in FILES},
        'phases':list(PHASE_TC),'rank_hosts':list(HOSTS),'bootstrap_source':str(network),
        'bootstrap_source_sha256':sha(network),'bootstraps':BOOTSTRAPS,
        'seconds_per_rank':300,'seconds_per_concurrent_phase':350,'whole_parent_outer_bound_seconds':6000,
        'lease_or_child_opened':False,'live_actions_performed':False}

def collect_phase(keys, close_rank, fetch_rank, record_failure):
    """Attempt every owned close/fetch before the caller raises launcher failure."""
    good=True
    for key in keys:
        try: close_rank(key)
        except BaseException as e: good=False;record_failure('rank-close-'+key,e)
    for key in keys:
        try: fetch_rank(key)
        except BaseException as e: good=False;record_failure('rank-evidence-'+key,e)
    return good

def evidence_rows(evidence, entry, expected_plan, rank, records, read, zero):
    """Validate partial typed evidence without declaring a failed rank complete."""
    assert read(evidence/'plan.json')==expected_plan and sha(evidence/'plan.json')==entry['plan_sha256']
    assert all(sha(evidence/n)==pin for n,pin in expected_plan['files'].items())
    r=read(evidence/'remote-result.json');launcher=read(evidence/'launcher-result.json')
    zero(r['cleanup']);zero(launcher['cleanup'])
    assert r['rank']==rank and type(r['rank']) is int and r['lane']==expected_plan['lane']
    assert r['boot']==expected_plan['boot'] and r['plan_sha256']==entry['plan_sha256']
    assert r['status'] in ('COMPLETE_NATIVE_RANK','FAILED_NATIVE_RANK')
    assert launcher['status']=='CLOSED_NATIVE_GUARDIAN'
    for failure in (r['failure'],launcher['failure']):
        if failure is not None:
            assert type(failure) is dict and set(failure) in ({'type','sha256'},{'type','phase'})
            assert failure['type'] in ('AssertionError','InterruptedError','RuntimeError','ValueError','KeyError','TypeError','OSError')
            if 'sha256' in failure: assert re.fullmatch('[0-9a-f]{64}',failure['sha256'])
            else: assert failure['phase']=='close'
    assert re.fullmatch('[0-9a-f]{64}',launcher['unknown_output_sha256'])
    assert r['exit'] is None or type(r['exit']) is int
    assert launcher['exit'] is None or type(launcher['exit']) is int
    numeric=[];unknown=[]
    for line in (evidence/'numeric.jsonl').read_text().splitlines():
        row=read_json(line)
        if row.get('phase') in ('environment','native_bits','timing','affinity','completed'):
            numeric.append(records.validate(row,rank,expected_plan['traffic_class']))
        else:
            assert set(row)=={'kind','bytes','sha256'} and row['kind']=='filtered_unknown'
            assert type(row['bytes']) is int and row['bytes']>=0 and re.fullmatch('[0-9a-f]{64}',row['sha256'])
            unknown.append(row)
    assert numeric==r['records']
    return r,launcher,{'typed_records':len(numeric),'unknown_records':len(unknown),
        'native_exit':r['exit'],'launcher_exit':launcher['exit'],
        'remote_status':r['status'],'remote_failure':r['failure'],'launcher_failure':launcher['failure'],
        'remote_result_sha256':sha(evidence/'remote-result.json'),
        'launcher_result_sha256':sha(evidence/'launcher-result.json'),
        'numeric_sha256':sha(evidence/'numeric.jsonl')}

def read_json(value): return json.loads(value)

def snapshot_row(value):
    assert set(value) == {'pid', 'birth', 'boot', 'dropins'}
    assert all(type(value[k]) is int and value[k] > 0 for k in ('pid', 'birth'))
    assert re.fullmatch('[0-9a-f-]{36}', value['boot'])
    assert type(value['dropins']) is list
    for row in value['dropins']:
        assert set(row) == {'path', 'sha256'} and re.fullmatch('[0-9a-f]{64}', row['sha256'])
        assert row['path'].startswith('/run/systemd/system/glm53-serve.service.d/')
        assert row['path'].endswith('.conf') and '/99-glm53.conf' not in row['path']
    return value

def run(args):
    h, health, receipt, initial = local_plan(args); S, O, lease = h.support()
    assert sha(sys.executable) == sha(PYTHON)
    fd = os.open(G / 'cluster.lock', os.O_RDWR | os.O_NOFOLLOW)
    try: h.fcntl.flock(fd, h.fcntl.LOCK_EX | h.fcntl.LOCK_NB); lock = lease(fd, G / 'cluster.lock')
    except BaseException: os.close(fd); raise
    out = Path(initial['out']); failures = []; before = None; remote = {}; active = {}; results = []; outputs = {}
    checks = {'unchanged_four_pid_birth_boot_dropins': False, 'exact42_stop': False,
              'strict_seven_idle': False, 'local_owned_zero': False, 'remote_owned_zero': False,
              **{lane+'_native_bits_and_timing':False for lane in PHASE_TC}}
    try:
        O.enable_subreaper(); individual = ConcurrentOwnership(O)
        out.mkdir(mode=0o700); owned = out / 'owned'; owned.mkdir(mode=0o700)
        S.durable(out / 'controller-owner.json', dict(O.process(os.getpid()), source_sha256=initial['sources']['parent.py']))
        S.durable(out / 'source-plan.json', initial); S.durable(out / 'lease-acquired.json', lock)
    except BaseException:
        os.close(fd); raise  # no child has been created at this point
    count = 0
    def command(argv, seconds=15, parse=None):
        nonlocal count
        count += 1; name = f'command-{count:03d}'; rows = []
        def filtered(raw):
            value = None
            if parse:
                try: value = parse(json.loads(raw))
                except (ValueError, TypeError, KeyError, AssertionError): pass
            if value is not None: rows.append(value)
            else: value = S.unknown(raw)
            with (out / (name + '.jsonl')).open('a') as stream: stream.write(json.dumps(value, sort_keys=True) + '\n')
        child = S.Owned(argv, None, owned, name, individual, filtered, inherited_fds=(fd,))
        try:
            deadline = time.monotonic() + seconds
            while (code := child.peek()) is None:
                assert time.monotonic() < deadline, 'OWNED_COMMAND_DEADLINE'; time.sleep(.05)
            assert code == 0, 'OWNED_COMMAND_EXIT'
        finally: child.close()
        return rows
    def ssh(host, argv, seconds=15, parse=None): return command([*SSH, host, shlex.join(argv)], seconds, parse)
    def snapshot(label):
        value = {}
        for host in HOSTS:
            rows = ssh(host, ['sudo', '-n', PYTHON, '-B', '-c', health.SNAPSHOT], parse=snapshot_row)
            assert len(rows) == 1, 'ONE_SNAPSHOT_ROW'; value[host] = rows[0]
        S.durable(out / (label + '.json'), value); return value
    def counters(lane, point):
        if not initial['nic_counter_readonly']:return
        parser=load('tc_counter_parser',HERE/'nic-counters.py');rows={}
        for host in HOSTS:
            values=ssh(host,['sudo','-n',PYTHON,'-B','-c',(HERE/'nic-counters.py').read_text()],seconds=25,parse=parser.validate)
            assert len(values)==1 and values[0]['boot']==before[host]['boot'],'NIC_COUNTER_BOOT_OR_SCHEMA'
            rows[host]=values[0]
        S.durable(out/(lane+'-nic-'+point+'.json'),rows)
        if point=='after':
            first=h.read(out/(lane+'-nic-before.json'));delta={}
            for host in HOSTS:
                assert rows[host]['tools']==first[host]['tools'],'NIC_COUNTER_TOOL_CHANGED'
                assert rows[host]['policy']==first[host]['policy'],'NIC_QOS_POLICY_CHANGED'
                common=set(rows[host]['counters'])&set(first[host]['counters'])
                delta[host]={key:rows[host]['counters'][key]-first[host]['counters'][key] for key in sorted(common)}
                assert all(v>=0 for v in delta[host].values()),'NIC_COUNTER_RESET_OR_WRAP'
            S.durable(out/(lane+'-nic-delta.json'),{'deltas':delta,
                'scope':'shared physical port/background and inactive second proxy; corroboration only, no isolated wire proof'})
    def fail(phase, e): failures.append({'phase': phase, 'type': type(e).__name__, 'sha256': h.digest(str(e).encode())})
    def interrupted(*_): raise InterruptedError('MSAR_PARENT_INTERRUPTED')
    saved = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        health.idle(out / 'idle-before.json'); before = snapshot('before')
        dependencies = {str(PYTHON)}
        for path in initial['binary_paths'].values():
            dependencies.update(s.decode() for s in re.findall(
                rb'/nix/store/[a-z0-9]{32}-[^/\x00\s:]+', Path(path).read_bytes()))
        for lane in initial['phases']:
            health.idle(out / (lane + '-idle-before.json'))
            for rank, host in enumerate(HOSTS):
                directory = '/tmp/glm53-msar-' + args.label + '-' + lane + '-' + uuid.uuid4().hex[:8]
                key = lane + '-' + host
                remote[key] = {'host': host, 'directory': directory, 'staged': False, 'attempted': False}
                # CPU-only path/NIC prerequisites; no closure copying or loading.
                preflight = ('from pathlib import Path;import ctypes,json;'
                    'assert all(Path(p).exists() for p in ' + repr(sorted(dependencies)) + ');'
                    'behind=list(Path("/sys/class/net/cx5fabric0/device/infiniband").iterdir());'
                    'assert len(behind)==1;'
                    'lib=ctypes.CDLL("/nix/store/0nh7cq00nq607dyfh909ldfzj48xhnpi-rdma-core-usb4-64.0/lib/libibverbs.so.1");'
                    'lib.ibv_get_device_list.argtypes=[ctypes.POINTER(ctypes.c_int)];'
                    'lib.ibv_get_device_list.restype=ctypes.POINTER(ctypes.c_void_p);'
                    'lib.ibv_get_device_name.argtypes=[ctypes.c_void_p];lib.ibv_get_device_name.restype=ctypes.c_char_p;'
                    'lib.ibv_free_device_list.argtypes=[ctypes.POINTER(ctypes.c_void_p)];lib.ibv_free_device_list.restype=None;'
                    'count=ctypes.c_int();devices=lib.ibv_get_device_list(ctypes.byref(count));'
                    'assert devices and count.value>1;'
                    '\ntry:\n names=[lib.ibv_get_device_name(devices[i]).decode("ascii") for i in range(count.value)]\n'
                    'finally:lib.ibv_free_device_list(devices)\n'
                    'assert names[1]==behind[0].name;'
                    'base=behind[0].resolve()/"ports/1";'
                    'assert (base/"gids/3").read_text().strip().lower()=="0000:0000:0000:0000:0000:ffff:"+'
                    '"%02x%02x:%02x%02x"%tuple(int(v) for v in ' + repr(IP[host]) + '.split("."));'
                    'assert "v2" in (base/"gid_attrs/types/3").read_text();'
                    'print("PINNED_DEPENDENCIES_AND_IB1_GID3_PRESENT")')
                native=initial['native_library']
                preflight=('from pathlib import Path;import hashlib;'
                    'assert hashlib.sha256(Path('+repr(native['path'])+').read_bytes()).hexdigest()=='
                    +repr(native['sha256'])+';'+preflight)
                ssh(host, [PYTHON, '-B', '-c', preflight])
                ssh(host, ['mkdir', '-m', '700', directory])
                stage = out / key; stage.mkdir()
                files = dict(initial['binary_pins'])
                parser_name = 'records.py'
                files.update({n: sha(HERE / n) for n in ('remote-guardian.py', parser_name)})
                files.update({n.removeprefix('src/'): pin for n, pin in h.PINS.items() if n != 'src/transport.py'})
                p = {'schema': 'GLM53_MSAR_REMOTE_NATIVE_V1', 'rank': rank, 'lane': lane,
                    'boot': before[host]['boot'], 'seconds':300,'traffic_class':PHASE_TC[lane],'bootstraps':initial['bootstraps'][lane],'files':files}
                S.durable(stage / 'plan.json', p)
                paths = list(initial['binary_paths'].values()) + [str(HERE / n) for n in ('remote-guardian.py', parser_name)]
                paths += [str(h.B / n) for n in ('src/owned.py', 'src/ownership.py')] + [str(stage / 'plan.json')]
                command([*SCP, *paths, host + ':' + directory + '/'], 40)
                ssh(host, ['chmod', '700', directory + '/paired-native'])
                remote[key].update(staged=True, plan_sha256=sha(stage / 'plan.json'))
            assert snapshot(lane + '-before-launch') == before, 'PREEXEC_PRODUCTION_IDENTITY'
            counters(lane,'before')
            for rank, host in enumerate(HOSTS):
                key = lane + '-' + host; entry = remote[key]; entry['attempted'] = True
                argv = [*SSH, host, shlex.join([PYTHON, '-B', entry['directory'] + '/remote-guardian.py',
                    'launch', '--out', entry['directory'], '--plan-sha256', entry['plan_sha256']])]
                unknown = hashlib.sha256()
                outputs[key] = unknown
                active[key] = S.Owned(argv, None, owned, key, individual, unknown.update, inherited_fds=(fd,))
            deadline = time.monotonic() + 350; codes = {}; phase_error=None
            while len(codes) != 4:
                for key, child in active.items():
                    if key not in codes and (code := child.peek()) is not None: codes[key] = code
                if any(code!=0 for code in codes.values()): phase_error='RANK_LAUNCHER_EXIT';break
                if time.monotonic()>=deadline: phase_error='CONCURRENT_PHASE_DEADLINE';break
                time.sleep(.05)
            counters(lane,'after')
            def close_rank(key):
                child=active[key]
                try:
                    child.close();del active[key]
                finally: S.durable(out/(key+'-output-summary.json'),
                    {'sha256':outputs[key].hexdigest(),'raw_text_persisted':False})
            def fetch_rank(key):
                entry=remote[key];host=entry['host'];evidence=out/(key+'-evidence')
                # Stop and fetch are independent attempts. The exact guardian
                # closes only its recorded identities, including surviving peers.
                stop_error=None
                try:
                    ssh(host,[PYTHON,'-B',entry['directory']+'/remote-guardian.py','stop',
                        '--out',entry['directory'],'--plan-sha256',entry['plan_sha256']],35)
                except BaseException as e: stop_error=e
                command([*SCP,'-r',host+':'+entry['directory'],str(evidence)],30)
                parser=load('msar_parent_records',HERE/'records.py')
                r,launcher,partial=evidence_rows(evidence,entry,h.read(out/key/'plan.json'),
                    HOSTS.index(host),parser,h.read,h.zero)
                S.durable(out/(key+'-evidence-summary.json'),partial)
                if stop_error is not None: raise stop_error
                assert r['status']=='COMPLETE_NATIVE_RANK' and r['exit']==0 and r['failure'] is None
                assert launcher['exit']==0 and launcher['failure'] is None
                summary=parser.complete(r['records'],r['rank'],PHASE_TC[lane])
                results.append({'lane':lane,'host':host,'summary':summary,
                    'remote_result_sha256':sha(evidence/'remote-result.json')})
            archived=collect_phase([lane+'-'+host for host in HOSTS],close_rank,fetch_rank,fail)
            if phase_error is not None: raise AssertionError(phase_error)
            assert archived, 'RANK_EVIDENCE_INVALID'
            checks[lane+'_native_bits_and_timing']=True
    except BaseException as e: fail('component', e)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGINT, signal.SIG_IGN)
        for key, child in list(active.items()):
            try: child.close()
            except BaseException as e: fail('close-' + key, e)
            try: S.durable(out / (key + '-output-summary.json'), {'sha256': outputs[key].hexdigest(), 'raw_text_persisted': False})
            except BaseException as e: fail('summary-' + key, e)
        active.clear()
        remote_zero = True
        for key, entry in remote.items():
            if not entry['staged']: continue
            try:
                argv = [PYTHON, '-B', entry['directory'] + '/remote-guardian.py', 'stop', '--out', entry['directory'],
                    '--plan-sha256', entry['plan_sha256']]
                if not entry['attempted']: argv.append('--never-launched')
                ssh(entry['host'], argv, 35)
            except BaseException as e: remote_zero = False; fail('remote-stop-' + key, e)
        checks['remote_owned_zero'] = remote_zero and bool(remote)
        for phase, operation in (
            ('idle-after', lambda: health.idle(out / 'idle-after.json')),
            ('after', lambda: snapshot('after')),
            ('chat42', lambda: health.chat42(out / 'production-chat.json')),
            ('idle-after-chat', lambda: health.wait_idle(out / 'idle-after-chat.json')),
            ('after-chat', lambda: snapshot('after-chat'))):
            try:
                value = operation()
                if phase in ('after', 'after-chat'):
                    assert before is not None and value == before, 'PRODUCTION_IDENTITY_CHANGED'
                    if phase == 'after-chat': checks['unchanged_four_pid_birth_boot_dropins'] = True
                if phase == 'chat42':
                    choices = h.read(out / 'production-chat.json')['choices']
                    assert len(choices) == 1 and choices[0]['message']['content'] == '42' and choices[0]['finish_reason'] == 'stop'
                    checks['exact42_stop'] = True
                if phase == 'idle-after-chat': checks['strict_seven_idle'] = True
            except BaseException as e: fail(phase, e)
        try:
            aggregate = S.aggregate_cleanup(O); h.zero(aggregate)
            owners = {p.name.removesuffix('-owner.json') for p in owned.glob('*-owner.json')}
            certs = {p.name.removesuffix('-cleanup.json') for p in owned.glob('*-cleanup.json')}
            assert owners == certs
            for name in owners: h.zero(h.read(owned / (name + '-cleanup.json')))
            assert all(sha(HERE / n) == pin for n, pin in initial['sources'].items())
            S.durable(out / 'owned-zero-and-retained-lease.json', {'aggregate': aggregate,
                'individual_children': sorted(owners), 'lease': lease(fd, G / 'cluster.lock')})
            checks['local_owned_zero'] = True
        except BaseException as e: fail('local-cleanup-and-source', e)
        finally:
            os.close(fd)
            for sig, handler in saved.items(): signal.signal(sig, handler)
    success = 'PASS_TC_NATIVE_COMPONENT'
    failure = 'FAILED_TC_NATIVE_COMPONENT'
    result = {'status': success if not failures and all(checks.values()) else failure,
        'cpu_bootstrap_only': initial['cpu_bootstrap_only'], 'gpu_rdma_correctness': 'UNASSESSED',
        'checks': checks, 'failures': failures, 'results': results, 'fd_closed_after_cleanup_attempts': True,
        'production_service_changed': False, 'model_quality': 'UNASSESSED', 'physical_roofline': 'UNASSESSED'}
    S.durable(out / 'parent-result.json', result); print(json.dumps(result, sort_keys=True))
    return int(result['status'] != success)


def reviewed_manifest(expected):
    assert type(expected) is str and re.fullmatch('[0-9a-f]{64}',expected), 'FROZEN_REVIEW_REQUIRED'
    assert sha(HERE/'manifest.json')==expected
    value=json.loads((HERE/'manifest.json').read_bytes())
    assert value['schema']=='GLM53_MSAR_TC_FROZEN_V1'
    assert set(value['files'])==FROZEN_FILES
    assert {str(p.relative_to(HERE)) for p in HERE.rglob('*') if p.is_file()} == FROZEN_FILES|{'manifest.json'}
    assert not any(p.is_symlink() for p in HERE.rglob('*'))
    assert all(type(pin) is str and re.fullmatch('[0-9a-f]{64}',pin) for pin in value['files'].values())
    assert all(sha(HERE/name)==pin for name,pin in value['files'].items())
    assert value['files']['parent.py']==sha(__file__)
    assert value['compile_receipt_sha256']==RECEIPT
    return value

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run', action='store_true')
    p.add_argument('--manifest-sha256', help='Explicit root-reviewed frozen package pin required for --run')
    p.add_argument('--nic-counters',action='store_true',help='Read-only per-priority NIC counters bracketing each native phase')
    p.add_argument('--label', default='codex-msar-tc-abba-v1'); args = p.parse_args()
    if args.run:
        reviewed_manifest(args.manifest_sha256)
        raise SystemExit(run(args))
    print(json.dumps(local_plan(args)[3], sort_keys=True, indent=2))
