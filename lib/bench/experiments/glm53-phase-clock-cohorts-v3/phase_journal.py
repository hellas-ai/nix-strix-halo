"""Prospective node-side whole-only phase filter; no fleet action on import.

Only fixed numeric/enum records leave the node. Query from startup through a
separately bounded publication grace window, so delayed parts can match their
arms. Incomplete and rejected evidence remains explicitly invalid.
"""
import hashlib
import json
import math
import os
import selectors
import time
from pathlib import Path
import re
import subprocess

MARKER = 'GLM53_PHASE_CLOCK '
MAX_RECORDS = 10000
MAX_BYTES = 32 * 1024 * 1024
MAX_LINE_BYTES = 65536
MAX_HASHES = 128
HIP_SYMBOLS = {
    'helper': ('hipGetDevice','hipMalloc','hipHostMalloc','hipMemset','hipDeviceGetAttribute',
        'hipFree','hipHostFree','__hipPushCallConfiguration','__hipPopCallConfiguration',
        'hipLaunchKernel','hipGetLastError','hipMemsetAsync','hipMemcpyAsync',
        '__hipRegisterFatBinary','__hipRegisterFunction','__hipUnregisterFatBinary'),
    'torch_allocation': ('hipMalloc','hipHostMalloc','hipFree','hipHostFree','hipMemsetAsync','hipMemcpyAsync'),
    'torch_graph_events': ('hipStreamBeginCapture','hipStreamEndCapture','hipGraphInstantiate',
        'hipGraphLaunch','hipEventCreateWithFlags','hipEventRecord','hipEventRecordWithFlags',
        'hipEventQuery','hipEventElapsedTime'),
}
PROVENANCE = {'pid','rank','birth','boot','startup_identity_sha256'}
BATCH = {'forward_mode','raw_batch_size','raw_num_tokens','captured_key_size','capture_size_unit',
    'captured_num_tokens','captured_tokens_per_request','ragged_verify','attention_variant','lora_variant',
    'stream_index','live_context_lengths','live_context_max'}
META = BATCH | PROVENANCE | {'host_select_monotonic_ns','sample_every','diagnostic','clock_cohort',
                            'selected_layer','module_flags'}
ATTENTION = {None,'dense','sparse','sparse16k'}
LORA = {None,'lora','nolora'}
RATE_SCOPE = 'QUERIED_RATE_ONLY_NOT_CALIBRATED'
INTERVAL_SCOPE = 'per-source-call raw queried-rate stream intervals, nested/overlapping; no busy-time sum'
COUNTERS = ('malformed_records','unknown_fields','wrong_identity','outside_query_window','startup_window_errors',
    'duplicate_identity','duplicate_capture','capture_inventory_errors','cadence_errors','slot_reuse',
    'unmatched_parts','duplicate_parts','partial_samples','drop_samples','drop_counter_errors','binding_errors')


class Invalid(ValueError):
    pass


def need(condition, code):
    if not condition: raise Invalid(code)


def integer(value, low=0, high=2**63):
    return type(value) is int and low <= value < high


def digest(value):
    return hashlib.sha256((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()).hexdigest()


def hex64(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}',value) is not None


def no_duplicates(pairs):
    result={}
    for key,value in pairs:
        need(key not in result,'DUPLICATE_JSON_KEY');result[key]=value
    return result


def loads(text):
    return json.loads(text,object_pairs_hook=no_duplicates,
        parse_constant=lambda value: (_ for _ in ()).throw(Invalid('NONFINITE_JSON')))


def key_fields(value):
    need(type(value) is dict and set(value)=={'captured_key_size','attention_variant','lora_variant','stream_index'},'CAPTURE_KEY')
    need(integer(value['captured_key_size'],1,5) and value['attention_variant'] in ATTENTION
        and value['lora_variant'] in LORA and value['stream_index'] is None,'CAPTURE_KEY')
    return tuple(value[k] for k in ('captured_key_size','attention_variant','lora_variant','stream_index'))


def binding_checked(binding):
    need(type(binding) is dict and set(binding)=={'pid','birth','boot','rank','provider_path','provider_sha256',
        'expected_capture_keys','sample_every'},'BINDING')
    need(integer(binding['pid'],1) and integer(binding['birth'],1) and integer(binding['rank'],0,4)
        and type(binding['boot']) is str and re.fullmatch('[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}',binding['boot']), 'BINDING')
    need(type(binding['provider_path']) is str and binding['provider_path'].startswith('/')
        and len(binding['provider_path'])<=4096 and hex64(binding['provider_sha256'])
        and integer(binding['sample_every'],1,2**31),'BINDING')
    keys=binding['expected_capture_keys'];need(type(keys) is list and 4<=len(keys)<=12,'BINDING_CAPTURE_KEYS')
    parsed=[key_fields(key) for key in keys]
    need(len(set(parsed))==len(parsed) and {key[0] for key in parsed}=={1,2,3,4},'BINDING_CAPTURE_KEYS')
    return set(parsed)


def windows_checked(windows):
    need(type(windows) is dict and set(windows)=={'startup_start_ns','startup_end_ns','measurement_start_ns',
        'measurement_end_ns','publication_end_ns'},'WINDOWS')
    need(all(integer(value,1) for value in windows.values()),'WINDOWS')
    a,b,c,d,e=(windows[k] for k in ('startup_start_ns','startup_end_ns','measurement_start_ns',
                                  'measurement_end_ns','publication_end_ns'))
    need(a<b<=c<d<=e and e-a<=3600*10**9 and e-d<=30*10**9,'WINDOWS')


def exact_keys(row, keys):
    need(type(row) is dict and set(row)==keys,'ROW_FIELDS')


def phase_tag(row):
    exact_keys(row,{'phase','layer','ordinal','stream_handle'})
    need(row['phase']=='full_forward' and type(row['layer']) is int and row['layer']==-1
        and type(row['ordinal']) is int and row['ordinal']==0 and integer(row['stream_handle'],0,2**64),'PHASE_TAG')
    return row['stream_handle']


def common_meta(row):
    need(row['clock_cohort']=='whole' and row['selected_layer']==-1 and type(row['selected_layer']) is int
        and row['module_flags']=={} and row['diagnostic']=='target_decode_graph_phase_clock'
        and integer(row['host_select_monotonic_ns'],1) and integer(row['sample_every'],1,2**31),'META')
    need(row['forward_mode']=='DECODE' and row['capture_size_unit']=='requests' and row['ragged_verify'] is False
        and integer(row['raw_batch_size'],1,5) and row['raw_num_tokens']==row['raw_batch_size']
        and type(row['raw_num_tokens']) is int and row['captured_tokens_per_request']==1
        and type(row['captured_tokens_per_request']) is int,'BATCH')
    key_fields({key:row[key] for key in ('captured_key_size','attention_variant','lora_variant','stream_index')})
    need(row['captured_num_tokens']==row['captured_key_size'] and type(row['captured_num_tokens']) is int
        and row['raw_batch_size']<=row['captured_key_size'],'BATCH')
    lengths=row['live_context_lengths']
    need(lengths is None or (type(lengths) is list and len(lengths)==row['raw_batch_size']
        and all(integer(x,0,2**31) for x in lengths)),'CONTEXT')
    need(row['live_context_max']==(max(lengths) if lengths else None)
        and (row['live_context_max'] is None or type(row['live_context_max']) is int),'CONTEXT')


def identity_checked(row,binding):
    keys=PROVENANCE|{'record','schema','clock_cohort','status','provider_path','provider_sha256','ELF_base',
        'api_symbols','narrow_HIP_mappings','clock_khz','host_identity_monotonic_ns','retained_PM4_backend','clock_rate_qualification'}
    exact_keys(row,keys)
    need(row['schema']=='GLM53_PHASE_CLOCK_HIP_IDENTITY_V1' and row['clock_cohort']=='whole'
        and row['status']=='ONE_RESOLVED_HIP_ELF' and row['retained_PM4_backend']=='UNASSESSED'
        and row['clock_rate_qualification']==RATE_SCOPE and integer(row['clock_khz'],1,2**31)
        and integer(row['host_identity_monotonic_ns'],1) and integer(row['ELF_base'],1,2**64),'IDENTITY')
    need(all(row[k]==binding[k] for k in ('provider_path','provider_sha256'))
        and row['narrow_HIP_mappings']=={binding['provider_path']:binding['provider_sha256']},'HIP_PROVIDER')
    symbols=row['api_symbols'];expected={(scope,name) for scope,names in HIP_SYMBOLS.items() for name in names}
    need(type(symbols) is list and len(symbols)==len(expected),'HIP_SYMBOLS')
    seen=set()
    for symbol in symbols:
        exact_keys(symbol,{'scope','symbol','address','ELF_base'})
        pair=(symbol['scope'],symbol['symbol'])
        need(pair in expected and pair not in seen and integer(symbol['address'],1,2**64)
            and integer(symbol['ELF_base'],1,2**64) and symbol['ELF_base']==row['ELF_base'],'HIP_SYMBOLS')
        seen.add(pair)
    need(row['startup_identity_sha256']==digest({k:v for k,v in row.items() if k!='startup_identity_sha256'}),'IDENTITY_DURABLE_HASH')


def record_checked(row,binding):
    need(type(row) is dict and type(row.get('record')) is str,'ROW')
    for key in PROVENANCE-{'startup_identity_sha256'}:
        need(type(row.get(key)) is type(binding[key]) and row.get(key)==binding[key],'IDENTITY_BINDING')
    need(hex64(row.get('startup_identity_sha256')),'IDENTITY_BINDING')
    kind=row['record']
    if kind=='hip_identity':identity_checked(row,binding)
    elif kind=='capture_inventory':
        exact_keys(row,PROVENANCE|{'record','clock_cohort','selected_layer','capture_key','captured_intervals',
            'marker_nodes','cohort_max_marker_nodes','cumulative_registry_pairs','module_flags','phases'})
        need(row['clock_cohort']=='whole' and row['selected_layer']==-1 and type(row['selected_layer']) is int
            and row['module_flags']=={} and all(type(row[k]) is int and row[k]==v for k,v in
            {'captured_intervals':1,'marker_nodes':2,'cohort_max_marker_nodes':2}.items())
            and integer(row['cumulative_registry_pairs'],1,5),'CAPTURE')
        key_fields(row['capture_key']);need(type(row['phases']) is list and len(row['phases'])==1,'CAPTURE')
        phase_tag(row['phases'][0])
    elif kind=='sample_armed':
        exact_keys(row,META|{'record','sample_slot','sampled_step','expected_intervals','marker_nodes'})
        common_meta(row)
        need(type(row['expected_intervals']) is int and row['expected_intervals']==1 and type(row['marker_nodes']) is int
            and row['marker_nodes']==2,'ARM')
    elif kind=='sample_part':
        exact_keys(row,META|{'record','host_snapshot_submit_monotonic_ns','status','invalid_count','clock_khz',
            'marker_nodes','sample_slot','sampled_step','collected_on_step','dropped_busy_slots','hidden_size','num_hidden_layers',
            'cohort_max_marker_nodes','clock_rate_qualification','scope','part','parts','interval_count','intervals','invalid'})
        common_meta(row)
        need(row['status'] in ('COMPLETE','INVALID_PARTIAL') and all(type(row[k]) is int and row[k]==v for k,v in
            {'marker_nodes':2,'cohort_max_marker_nodes':2,'hidden_size':4096,'num_hidden_layers':45,'part':0,'parts':1}.items())
            and row['clock_rate_qualification']==RATE_SCOPE and row['scope']==INTERVAL_SCOPE
            and integer(row['clock_khz'],1,2**31) and integer(row['collected_on_step'],row['sampled_step'])
            and integer(row['dropped_busy_slots']) and integer(row['host_snapshot_submit_monotonic_ns'],row['host_select_monotonic_ns']), 'PART')
        need(type(row['intervals']) is list and type(row['invalid']) is list
            and integer(row['interval_count'],0,2) and integer(row['invalid_count'],0,2)
            and row['interval_count']==len(row['intervals']) and row['invalid_count']==len(row['invalid'])
            and row['interval_count']+row['invalid_count']==1
            and (row['status']=='COMPLETE')==(row['invalid_count']==0),'PART_COUNTS')
        for interval in row['intervals']:
            exact_keys(interval,{'phase','layer','ordinal','stream_handle','start_tick','end_tick','elapsed_us','operand_geometry'})
            phase_tag({key:interval[key] for key in ('phase','layer','ordinal','stream_handle')})
            need(integer(interval['start_tick'],1,2**64) and integer(interval['end_tick'],interval['start_tick'],2**64)
                and interval['operand_geometry']=={} and type(interval['elapsed_us']) in (int,float)
                and math.isfinite(interval['elapsed_us'])
                and math.isclose(interval['elapsed_us'],(interval['end_tick']-interval['start_tick'])*1000/row['clock_khz'],rel_tol=1e-12,abs_tol=0),'RAW_QUERIED_RATE')
        for invalid in row['invalid']:
            exact_keys(invalid,{'phase','layer','ordinal','reason'})
            need(invalid=={'phase':'full_forward','layer':-1,'ordinal':0,'reason':'MISSING_OR_REVERSED_ENDPOINT'}
                and type(invalid['layer']) is int and type(invalid['ordinal']) is int,'INVALID_ENDPOINT')
    elif kind=='sample_dropped':
        exact_keys(row,PROVENANCE|{'record','status','sampled_step','host_select_monotonic_ns','dropped_busy_slots'})
        need(row['status']=='INVALID_BUSY_SLOTS' and integer(row['host_select_monotonic_ns'],1)
            and integer(row['dropped_busy_slots'],1),'DROP')
    else:raise Invalid('RECORD_KIND')
    if kind in ('sample_armed','sample_part','sample_dropped'):
        need(integer(row['sampled_step'],1) and row['sampled_step']%binding['sample_every']==0,'CADENCE')
        if kind!='sample_dropped':need(integer(row['sample_slot'],0,4) and row['sample_every']==binding['sample_every'],'SLOT_OR_CADENCE')
    return row


def filter_entries(entries,binding,windows,*,truncated=False,input_bytes=None):
    expected_keys=binding_checked(binding);windows_checked(windows)
    need(type(truncated) is bool and (input_bytes is None or integer(input_bytes)),'INPUT_BOUND_METADATA')
    if input_bytes is not None and input_bytes>MAX_BYTES:truncated=True
    result=dict(schema='GLM53_WHOLE_PHASE_JOURNAL_V3',status='INVALID',binding=binding,windows=windows,
        counts={key:0 for key in COUNTERS},sanitized_records=[],rejected_sha256=[],rejected_hashes_omitted=0,
        input_records=0,input_bytes=input_bytes,truncated=bool(truncated),raw_journal_persisted=False,
        clock_rate_qualification=RATE_SCOPE,physical_busy_DRAM_roofline='UNASSESSED')
    counts=result['counts'];identity=None;captures={};tags=set();arms={};active_slots={};closed=set();attempt_step=0;drops=0;last_journal_mono=0
    def reject(code,raw):
        counts[code]+=1
        if len(result['rejected_sha256'])<MAX_HASHES:result['rejected_sha256'].append(hashlib.sha256(raw.encode()).hexdigest())
        else:result['rejected_hashes_omitted']+=1
    def problem(code):counts[code]+=1
    for entry in entries:
        result['input_records']+=1
        if result['input_records']>MAX_RECORDS:result['truncated']=True;break
        raw=entry if type(entry) is str else json.dumps(entry,sort_keys=True,default=lambda value:type(value).__name__)
        if len(raw.encode())>MAX_LINE_BYTES:result['truncated']=True;reject('malformed_records',raw);continue
        try:
            value=loads(entry) if type(entry) is str else entry
            need(type(value) is dict and {'MESSAGE','_PID','_BOOT_ID','__MONOTONIC_TIMESTAMP','__REALTIME_TIMESTAMP'}<=value.keys()
                and set(value)<={'MESSAGE','_PID','_BOOT_ID','__MONOTONIC_TIMESTAMP','__REALTIME_TIMESTAMP','__CURSOR'},'ENVELOPE')
            need('__CURSOR' not in value or (type(value['__CURSOR']) is str and len(value['__CURSOR'])<=4096),'ENVELOPE')
            need(value['_PID']==str(binding['pid']) and value['_BOOT_ID']==binding['boot'].replace('-',''),'ENVELOPE_IDENTITY')
            need(type(value['__MONOTONIC_TIMESTAMP']) is str and value['__MONOTONIC_TIMESTAMP'].isdigit()
                and type(value['__REALTIME_TIMESTAMP']) is str and value['__REALTIME_TIMESTAMP'].isdigit(),'ENVELOPE_TIME')
            mono=int(value['__MONOTONIC_TIMESTAMP'])*1000;real=int(value['__REALTIME_TIMESTAMP'])*1000
            need(integer(mono,1) and integer(real,1) and mono>=last_journal_mono,'ENVELOPE_TIME')
            last_journal_mono=mono
            need(windows['startup_start_ns']<=mono<=windows['publication_end_ns'],'QUERY_WINDOW')
            message=value['MESSAGE'];need(type(message) is str and message.count(MARKER)==1,'MESSAGE')
            row=loads(message.split(MARKER,1)[1])
            try:record_checked(row,binding)
            except Invalid as error:
                if str(error)=='ROW_FIELDS':reject('unknown_fields',raw);continue
                raise
        except (Invalid,ValueError,TypeError,KeyError,OverflowError) as error:
            code='wrong_identity' if str(error) in ('IDENTITY_BINDING','ENVELOPE_IDENTITY') else (
                'outside_query_window' if str(error)=='QUERY_WINDOW' else 'malformed_records')
            reject(code,raw);continue
        kind=row['record'];scope='startup' if kind in ('hip_identity','capture_inventory') else (
            'measurement' if windows['measurement_start_ns']<=row['host_select_monotonic_ns']<=windows['measurement_end_ns'] else 'outside_measurement')
        result['sanitized_records'].append(dict(window=scope,journal_monotonic_ns=mono,journal_realtime_ns=real,record=row))
        if kind in ('hip_identity','capture_inventory') and not windows['startup_start_ns']<=mono<=windows['startup_end_ns']:
            problem('startup_window_errors')
        if kind=='hip_identity':
            if identity is not None:problem('duplicate_identity')
            else:identity=row
            continue
        if identity is None or row['startup_identity_sha256']!=identity['startup_identity_sha256']:
            problem('binding_errors')
        if kind=='capture_inventory':
            key=key_fields(row['capture_key'])
            if key in captures:problem('duplicate_capture')
            tag=phase_tag(row['phases'][0]);tags.add(tag)
            if key not in expected_keys or row['cumulative_registry_pairs']!=len(tags):problem('capture_inventory_errors')
            captures[key]=tag
            continue
        if kind in ('sample_armed','sample_dropped'):
            if row['sampled_step']!=attempt_step+binding['sample_every']:problem('cadence_errors')
            attempt_step=row['sampled_step']
            if row['host_select_monotonic_ns']>mono+1000:problem('binding_errors')
        if kind=='sample_dropped':
            drops+=1;problem('drop_samples')
            if row['dropped_busy_slots']!=drops:problem('drop_counter_errors')
            continue
        step=row['sampled_step'];slot=row['sample_slot']
        if kind=='sample_armed':
            if slot in active_slots or step in arms or step in closed:problem('slot_reuse')
            key=key_fields({k:row[k] for k in ('captured_key_size','attention_variant','lora_variant','stream_index')})
            if key not in captures:problem('capture_inventory_errors')
            arms[step]=(row,scope);active_slots[slot]=step
        else:
            if step in closed:problem('duplicate_parts');continue
            if step not in arms:problem('unmatched_parts');continue
            arm,arm_scope=arms.pop(step)
            if active_slots.get(slot)!=step:problem('binding_errors')
            else:active_slots.pop(slot)
            closed.add(step)
            if any(row[key]!=arm[key] for key in META|{'sample_slot','sampled_step','marker_nodes'}):problem('binding_errors')
            key=key_fields({k:arm[k] for k in ('captured_key_size','attention_variant','lora_variant','stream_index')})
            if row['intervals'] and row['intervals'][0]['stream_handle']!=captures.get(key):problem('capture_inventory_errors')
            if identity is None or row['clock_khz']!=identity['clock_khz']:problem('binding_errors')
            if row['dropped_busy_slots']!=drops:problem('drop_counter_errors')
            if row['host_snapshot_submit_monotonic_ns']>mono+1000:problem('binding_errors')
            if row['status']=='INVALID_PARTIAL':problem('partial_samples')
            if arm_scope=='measurement' and row['status']=='COMPLETE':
                result.setdefault('completed_measurement_steps',[]).append(step)
    if set(captures)!=expected_keys:problem('capture_inventory_errors')
    if identity is None:problem('binding_errors')
    result['final_pending_samples']=[dict(sampled_step=step,sample_slot=arm['sample_slot'],window=scope)
        for step,(arm,scope) in sorted(arms.items())]
    result.setdefault('completed_measurement_steps',[])
    result['startup_identity_present']=identity is not None
    result['captured_key_count']=len(captures)
    result['status']=('PASS_COMPLETE_WHOLE_PHASE_TRACE' if not any(counts.values()) and not result['truncated']
        and not arms and result['completed_measurement_steps'] else 'INVALID_INCOMPLETE_OR_REJECTED_PHASE_TRACE')
    return result


def process_matches(binding):
    try:
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        fields=Path('/proc/%d/stat'%binding['pid']).read_text().rsplit(')',1)[1].split()
        return boot==binding['boot'] and int(fields[19])==binding['birth'] and fields[0]!='Z'
    except (OSError,ValueError,IndexError):
        return False


def bounded_query(command):
    """Finite pipe read; kills/reaps only this unreaped owned journalctl child."""
    child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    deadline=time.monotonic()+35
    data=bytearray();finished=False;truncated=False
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(child.stdout,selectors.EVENT_READ)
            while True:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise subprocess.TimeoutExpired('phase-journal-query',35)
                if not selector.select(remaining):raise subprocess.TimeoutExpired('phase-journal-query',35)
                block=os.read(child.stdout.fileno(),min(65536,MAX_BYTES+1-len(data)))
                if not block:break
                data.extend(block)
                if len(data)>MAX_BYTES:truncated=True;break
        if truncated:
            child.kill()  # Popen leader remains unreaped: no unrelated PID/group.
        code=child.wait(timeout=max(.001,deadline-time.monotonic()));finished=True
        if code and not truncated:raise subprocess.CalledProcessError(code,'phase-journal-query')
        return bytes(data),truncated
    finally:
        if not finished:
            child.kill()
            child.wait(timeout=3)
        child.stdout.close()


def collect_node(binding,windows,realtime_start_ns,realtime_end_ns):
    """Called only by a future root-owned node controller; no raw output returned."""
    binding_checked(binding);windows_checked(windows)
    need(integer(realtime_start_ns,1) and integer(realtime_end_ns,realtime_start_ns+1)
        and abs((realtime_end_ns-realtime_start_ns)-(windows['publication_end_ns']-windows['startup_start_ns']))<10**9,'REALTIME_WINDOW')
    if not process_matches(binding):
        return dict(schema='GLM53_WHOLE_PHASE_NODE_FAILURE_V3',status='INVALID_NODE_IDENTITY_BEFORE',
            raw_journal_persisted=False)
    command=['journalctl','_SYSTEMD_UNIT=glm53-serve.service','_PID='+str(binding['pid']),
        '_BOOT_ID='+binding['boot'].replace('-',''),'--no-pager','--all','--output=json',
        '--output-fields=MESSAGE,_PID,_BOOT_ID,__MONOTONIC_TIMESTAMP,__REALTIME_TIMESTAMP',
        '--grep='+MARKER,'--lines='+str(MAX_RECORDS+1),
        '--since=@'+format(realtime_start_ns/10**9,'.9f'),'--until=@'+format(realtime_end_ns/10**9,'.9f')]
    try:
        raw,truncated=bounded_query(command)
    except (OSError,subprocess.SubprocessError) as error:
        return dict(schema='GLM53_WHOLE_PHASE_NODE_FAILURE_V3',status='INVALID_QUERY_FAILED',
            error_type=type(error).__name__,raw_journal_persisted=False)
    truncated=truncated or len(raw)>MAX_BYTES
    # Bounds are checked before decoding; oversized raw data is hashed only.
    if truncated:
        return dict(schema='GLM53_WHOLE_PHASE_NODE_FAILURE_V3',status='INVALID_QUERY_TRUNCATED',
            input_bytes=len(raw),input_sha256=hashlib.sha256(raw).hexdigest(),
            hash_scope='BOUNDED_READ_PREFIX_ONLY',raw_journal_persisted=False)
    try:lines=raw.decode().splitlines()
    except UnicodeError:
        return dict(schema='GLM53_WHOLE_PHASE_NODE_FAILURE_V3',status='INVALID_QUERY_ENCODING',
            input_bytes=len(raw),input_sha256=hashlib.sha256(raw).hexdigest(),raw_journal_persisted=False)
    report=filter_entries(lines,binding,windows,truncated=len(lines)>MAX_RECORDS,input_bytes=len(raw))
    if not process_matches(binding):report['status']='INVALID_NODE_IDENTITY_CHANGED';report['counts']['wrong_identity']+=1
    return report
