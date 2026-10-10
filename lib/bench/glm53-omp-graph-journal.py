#!/usr/bin/env python3
"""Source builders for bounded, node-filtered OMP graph-span journals."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
FILTER = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/profile_native_remote.py')
FILTER_SHA = 'd61365f1d424817fe1188ac9ca0b16ca70397af05337cf4cd3ac8b1b6204ffbc'
RUNTIME = '/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'
HOST_RANKS = {'strix-3': 0, 'strix-4': 1, 'strix-2': 2, 'strix-1': 3}
MAX_RECORDS = 10000
MAX_BYTES = 32 * 1024 * 1024


def filter_source(path=FILTER):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == FILTER_SHA
    text = data.decode()
    names = {'TIMING_INTS', 'TIMING_FLOATS', 'TIMING_ENUMS', 'TIMING_KEYS', 'TIMING_COUNT_KEYS',
             'numeric_graph_timing', 'timing_journal_snapshot', 'checked_timing_snapshot'}
    selected = []
    for node in ast.parse(text).body:
        name = node.name if isinstance(node, ast.FunctionDef) else (
            node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
        if name in names:
            selected.append(ast.get_source_segment(text, node))
            names.remove(name)
    assert not names
    return 'import hashlib,json,math,re\n' + '\n\n'.join(selected) + '\n'


def filter_module(path=FILTER):
    namespace = {}
    exec(compile(filter_source(path), '<pinned-numeric-graph-filter>', 'exec'), namespace)
    return namespace


IDENTITY_SOURCE = '''
import hashlib,json,os,re,subprocess,time
from pathlib import Path
assert time.get_clock_info('monotonic').implementation==time.get_clock_info('perf_counter').implementation
def identity():
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert re.fullmatch('[0-9a-f-]{36}',boot)
    group=subprocess.check_output(['systemctl','show','glm53-serve.service','-p','ControlGroup','--value'],
                                  stderr=subprocess.DEVNULL,text=True,timeout=5).strip()
    assert group.startswith('/') and group!='/'
    root=Path('/sys/fs/cgroup')/group.lstrip('/')
    assert root.resolve().is_relative_to(Path('/sys/fs/cgroup').resolve())
    pids={int(value) for path in root.rglob('cgroup.procs') for value in path.read_text().split()}
    found=[]
    for pid in pids:
        try:
            command=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\\0',1)[0].decode()
            if not command.startswith('sglang::scheduler'):continue
            ranks=re.findall(r'(?:^|_)TP(\\d+)(?:_|\\s|$)',command)
            assert ranks==[str(RANK)]
            fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
            assert fields[0]!='Z'
            birth=int(fields[19])
            env=dict(value.split('=',1) for value in Path(f'/proc/{pid}/environ').read_bytes().decode().split('\\0') if '=' in value)
            cache_id=RUNTIME+('-pm4' if EXPECTED.get('GLM_PM4')=='1' else '')
            assert env.get('SGLANG_CACHE_NUMERICS_ID')==cache_id
            checked={key:value for key,value in EXPECTED.items() if key.startswith('SGLANG_') or key in
                     ('GLM_PM4','GLM_CUDA_GRAPH','SPT_NOENV','NCCL_MIN_NCHANNELS','NCCL_MAX_NCHANNELS')}
            assert all(env.get(key)==value for key,value in checked.items())
            assert int(Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19])==birth
            found.append(dict(pid=pid,birth=birth,boot=boot,rank=RANK,
                              cgroup_sha256=hashlib.sha256(group.encode()).hexdigest(),
                              expected_flags_match=True,runtime_environment_match=True))
        except FileNotFoundError:
            raise RuntimeError('Scheduler identity unavailable') from None
    assert len(found)==1
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
    return found[0]
def write(value):
    with Path(DEST).open('x') as stream:
        json.dump(value,stream,sort_keys=True,allow_nan=False);stream.write('\\n');stream.flush();os.fsync(stream.fileno())
'''


def clock_source(rank, destination, expected):
    assert rank in range(4)
    return ('RANK=' + repr(rank) + '\nDEST=' + repr(str(destination)) + '\nRUNTIME=' + repr(RUNTIME)
            + '\nEXPECTED=' + repr(expected) + '\n' + IDENTITY_SOURCE + '''
row=identity()
row.update(monotonic_ns=time.monotonic_ns(),realtime_ns=time.time_ns())
assert identity()=={key:value for key,value in row.items() if key not in ('monotonic_ns','realtime_ns')}
write(row)
''')


def identity_fields(row):
    return {key: row[key] for key in ('pid', 'birth', 'boot', 'rank', 'cgroup_sha256',
                                    'expected_flags_match', 'runtime_environment_match')}


def validate_clock(row, rank):
    assert set(row) == {'pid', 'birth', 'boot', 'rank', 'cgroup_sha256', 'expected_flags_match',
                        'runtime_environment_match', 'monotonic_ns', 'realtime_ns'}
    assert row['rank'] == rank and type(row['rank']) is int
    assert all(type(row[key]) is int and row[key] > 0 for key in ('pid', 'birth', 'monotonic_ns', 'realtime_ns'))
    assert re.fullmatch('[0-9a-f-]{36}', row['boot']) and re.fullmatch('[0-9a-f]{64}', row['cgroup_sha256'])
    assert row['expected_flags_match'] is True and row['runtime_environment_match'] is True
    return row


def journal_source(rank, destination, expected, start, end, path=FILTER):
    validate_clock(start, rank); validate_clock(end, rank)
    assert identity_fields(start) == identity_fields(end)
    assert 0 < end['monotonic_ns'] - start['monotonic_ns'] < 1000 * 10**9
    # Reject a wall-clock discontinuity that can invalidate the journalctl seek.
    assert abs((end['realtime_ns'] - start['realtime_ns']) -
               (end['monotonic_ns'] - start['monotonic_ns'])) < 10**9
    return ('RANK=' + repr(rank) + '\nDEST=' + repr(str(destination)) + '\nRUNTIME=' + repr(RUNTIME)
            + '\nEXPECTED=' + repr(expected) + '\nSTART=' + repr(start) + '\nEND=' + repr(end)
            + '\nMAX_RECORDS=' + repr(MAX_RECORDS) + '\nMAX_BYTES=' + repr(MAX_BYTES) + '\n'
            + IDENTITY_SOURCE + filter_source(path) + '''
assert identity()=={key:value for key,value in START.items() if key not in ('monotonic_ns','realtime_ns')}
command=['journalctl','_SYSTEMD_UNIT=glm53-serve.service','_PID='+str(START['pid']),
         '_BOOT_ID='+START['boot'].replace('-',''),'--no-pager','--all','--output=json',
         '--output-fields=MESSAGE,_PID,_BOOT_ID,__MONOTONIC_TIMESTAMP,__REALTIME_TIMESTAMP',
         '--grep=GLM53_GRAPH_TIMING ','--lines='+str(MAX_RECORDS+1),
         '--since=@'+format((START['realtime_ns']-10**9)/10**9,'.9f'),
         '--until=@'+format((END['realtime_ns']+10**9)/10**9,'.9f')]
raw=subprocess.check_output(command,stderr=subprocess.DEVNULL,timeout=35)
assert len(raw)<=MAX_BYTES
lines=raw.decode().splitlines();assert len(lines)<=MAX_RECORDS
messages=[]
for line in lines:
    value=json.loads(line)
    assert value['_PID']==str(START['pid']) and value['_BOOT_ID']==START['boot'].replace('-','')
    assert type(value['MESSAGE']) is str
    messages.append(value['MESSAGE'])
filtered=timing_journal_snapshot(messages,START['pid'],RANK)
checked_timing_snapshot(filtered,START['pid'],RANK)
eligible=[row for row in filtered['records']
          if START['monotonic_ns']<=row['host_submit_end_monotonic_ns']<=END['monotonic_ns']]
excluded=len(filtered['records'])-len(eligible);filtered['records']=eligible
assert identity()=={key:value for key,value in START.items() if key not in ('monotonic_ns','realtime_ns')}
write(dict(schema='GLM53_OMP_GRAPH_JOURNAL_V1',start=START,end=END,journal=filtered,
           excluded_outside_submit_window=excluded,journal_lines=len(lines),journal_bytes=len(raw),
           raw_journal_persisted=False,window_scope='Per-node monotonic host-submit bracket; not atomic fleet capture'))
''')


def validate_journal(value, rank, start, end, path=FILTER):
    assert set(value) == {'schema', 'start', 'end', 'journal', 'excluded_outside_submit_window',
                         'journal_lines', 'journal_bytes', 'raw_journal_persisted', 'window_scope'}
    assert value['schema'] == 'GLM53_OMP_GRAPH_JOURNAL_V1' and value['start'] == start and value['end'] == end
    assert value['raw_journal_persisted'] is False
    assert value['window_scope'] == 'Per-node monotonic host-submit bracket; not atomic fleet capture'
    assert all(type(value[key]) is int and value[key] >= 0 for key in
               ('excluded_outside_submit_window', 'journal_lines', 'journal_bytes'))
    assert value['journal_lines'] <= MAX_RECORDS and value['journal_bytes'] <= MAX_BYTES
    ns = filter_module(path)
    journal = ns['checked_timing_snapshot'](value['journal'], start['pid'], rank)
    assert all(journal['counts'][key] == 0 for key in ('invalid_records', 'other_target_records', 'unknown_field_records'))
    assert journal['unknown_fields_sha256'] == journal['rejected_records_sha256'] == []
    assert journal['records'] and all(row['worker'] == 'target' and
           start['monotonic_ns'] <= row['host_submit_end_monotonic_ns'] <= end['monotonic_ns'] for row in journal['records'])
    return journal
