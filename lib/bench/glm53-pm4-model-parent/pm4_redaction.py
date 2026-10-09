"""Node-side strict PM4 observer/journal output filtering; no activity callbacks."""
import hashlib,json,math,re

TIMING_INTS = {'raw_batch_size','raw_num_tokens','captured_key_size','captured_num_tokens',
    'captured_tokens_per_request','sampled_step','rank','pid','collected_on_step',
    'samples_dropped_busy_ring','host_submit_end_monotonic_ns'}

TIMING_FLOATS = {'graph_gpu_elapsed_ms','host_graph_submit_ms','host_runner_submit_ms'}

TIMING_ENUMS = {'forward_mode': {'DECODE','IDLE','EXTEND','MIXED','TARGET_VERIFY','DRAFT_EXTEND','DRAFT_EXTEND_V2'},
    'capture_size_unit': {'tokens','requests'}, 'worker': {'target','draft'},
    'attention_variant': {None,'dense','sparse','sparse16k'}, 'lora_variant': {None,'lora','nolora'},
    'diagnostic': {'full_model_graph_replay_span'},
    'gpu_interval': {'launch-stream start/end HIP event timestamps'},
    'scope': {'model graph including dependencies; excludes host metadata and post-forward sampling'}}

TIMING_KEYS = TIMING_INTS | TIMING_FLOATS | set(TIMING_ENUMS) | {
    'ragged_verify','stream_index','live_context_lengths','live_context_max'}

TIMING_COUNT_KEYS = {'non_timing_lines','invalid_records','other_target_records','unknown_field_records'}

def numeric_graph_timing(row):
    """Whitelist only the fixed emitter schema; never return an arbitrary value."""
    if not isinstance(row,dict) or not TIMING_KEYS <= row.keys():
        return None
    if any(type(row[key]) is not int or not 0 <= row[key] < 2**63 for key in TIMING_INTS):
        return None
    if row['rank'] not in range(4) or row['pid'] < 1 or row['sampled_step'] < 1:
        return None
    if row['collected_on_step'] < row['sampled_step'] or row['captured_key_size'] < 1 or row['captured_tokens_per_request'] < 1:
        return None
    if any(type(row[key]) not in (int,float) or not 0 <= row[key] <= 1e9 or not math.isfinite(row[key]) for key in TIMING_FLOATS):
        return None
    if any(not (row[key] is None or type(row[key]) is str) or row[key] not in allowed
           for key,allowed in TIMING_ENUMS.items()):
        return None
    if type(row['ragged_verify']) is not bool or (row['stream_index'] is not None and
            (type(row['stream_index']) is not int or not 0 <= row['stream_index'] < 1024)):
        return None
    lengths=row['live_context_lengths']
    if lengths is not None:
        if type(lengths) is not list or len(lengths) != row['raw_batch_size'] or any(
                type(value) is not int or not 0 <= value < 2**31 for value in lengths):
            return None
        if row['live_context_max'] != (max(lengths) if lengths else None):
            return None
    elif row['live_context_max'] is not None:
        return None
    if row['live_context_max'] is not None and type(row['live_context_max']) is not int:
        return None
    expected_tokens=row['captured_key_size']*(row['captured_tokens_per_request'] if row['capture_size_unit']=='requests' else 1)
    if row['captured_num_tokens'] != expected_tokens:
        return None
    return {key:row[key] for key in sorted(TIMING_KEYS)}

def timing_journal_snapshot(lines, target_pid, rank):
    """Runs on the target host before stdout/SSH: raw journal never leaves it."""
    assert type(target_pid) is int and target_pid > 0 and type(rank) is int and rank in range(4)
    result={'schema_version':1,'target_pid':target_pid,'rank':rank,'records':[],
        'counts':dict.fromkeys(sorted(TIMING_COUNT_KEYS),0),'unknown_fields_sha256':[],'rejected_records_sha256':[]}
    def remember(field,value):
        if len(result[field]) < 1024:
            result[field].append(hashlib.sha256(value.encode()).hexdigest())
    def no_duplicates(pairs):
        row={}
        for key,value in pairs:
            if key in row:raise ValueError('Duplicate timing key')
            row[key]=value
        return row
    for line in lines:
        marker='GLM53_GRAPH_TIMING '
        if marker not in line:
            result['counts']['non_timing_lines']+=1
            continue
        raw=line.split(marker,1)[1].strip()
        try:
            row=json.loads(raw,object_pairs_hook=no_duplicates)
        except (json.JSONDecodeError,ValueError):
            row=None
        clean=numeric_graph_timing(row)
        if clean is None:
            result['counts']['invalid_records']+=1
            remember('rejected_records_sha256',raw)
            continue
        if clean['pid'] != target_pid or clean['rank'] != rank:
            result['counts']['other_target_records']+=1
            continue
        unknown={key:value for key,value in row.items() if key not in TIMING_KEYS}
        if unknown:
            result['counts']['unknown_field_records']+=1
            remember('unknown_fields_sha256',json.dumps(unknown,sort_keys=True,separators=(',',':')))
        result['records'].append(clean)
    return result

def checked_timing_snapshot(result, target_pid, rank):
    """Revalidate the remote response before any local file or report write."""
    assert type(result) is dict and set(result)=={'schema_version','target_pid','rank','records','counts',
        'unknown_fields_sha256','rejected_records_sha256'}, 'Invalid filtered timing journal schema'
    assert type(result['schema_version']) is int and result['schema_version']==1
    assert type(result['target_pid']) is int and result['target_pid']==target_pid
    assert type(result['rank']) is int and result['rank']==rank
    assert type(result['counts']) is dict and set(result['counts'])==TIMING_COUNT_KEYS
    assert all(type(value) is int and value >= 0 for value in result['counts'].values())
    for field in ('unknown_fields_sha256','rejected_records_sha256'):
        assert type(result[field]) is list and len(result[field]) <= 1024
        assert all(type(value) is str and re.fullmatch(r'[0-9a-f]{64}',value) for value in result[field])
    assert type(result['records']) is list
    for row in result['records']:
        assert type(row) is dict and set(row)==TIMING_KEYS
        clean=numeric_graph_timing(row)
        assert clean is not None and clean['pid']==target_pid and clean['rank']==rank, 'Invalid filtered graph timing record'
    return result


MAP_WIDTHS={'phase':0,'depth':1,'graph':2,'scope_phase':2,'scope_start_ns':2,
    'model_graph_enter':2,'model_graph_return':3,'model_pm4_return':3,
    'outside_root_graph_pm4_return':2,'instrumented_graph_submit_ns_sum':2,
    'instrumented_graph_submit_ns_max':2}
ERROR_TYPES={'error','errorf','helper_error','runtime_error','lost_events'}


def hashed(line):
    return {'line_sha256':hashlib.sha256(line.encode()).hexdigest(),'bytes':len(line.encode())}


def filtered_bpf_line(line):
    """Preserve the exact seven-probe/maps/markers protocol, reject unknown output."""
    try:
        row=json.loads(line)
        assert type(row) is dict and type(row.get('type')) is str
        kind=row['type']
        if kind=='attached_probes':
            assert set(row)<= {'type','count','data'} and type(row['count']) is int and row['count']>=0
            if 'data' in row:assert row['data']=={'probes':row['count']}
            return row
        if kind=='printf':
            assert set(row)=={'type','data'} and type(row['data']) is str
            assert re.fullmatch(r'PM4_PROOF_(?:READY|DONE)\n|PM4_PROOF_PHASE [12]\n',row['data'])
            return row
        if kind=='map':
            assert set(row)=={'type','data'} and type(row['data']) is dict and row['data']
            def integer(value):
                assert type(value) is int or type(value) is str and re.fullmatch(r'\d+',value)
                assert 0<=int(value)<2**64
            for name,mapping in row['data'].items():
                assert type(name) is str and name.startswith('@') and name[1:] in MAP_WIDTHS
                width=MAP_WIDTHS[name[1:]]
                if width==0:integer(mapping)
                else:
                    assert type(mapping) is dict
                    for key,value in mapping.items():
                        assert type(key) is str
                        parts=key.split(',');assert len(parts)==width
                        for part in parts:integer(part)
                        integer(value)
            return row
        if kind in ERROR_TYPES:
            if set(row)<= {'type','line_sha256','bytes','redacted_unknown_output'} and 'line_sha256' in row:
                assert re.fullmatch('[0-9a-f]{64}',row['line_sha256'])
                assert type(row['bytes']) is int and row['bytes']>=0
                if 'redacted_unknown_output' in row:assert row['redacted_unknown_output'] is True
                return row
            return {'type':kind,**hashed(line)}
    except (ValueError,KeyError,TypeError,AssertionError):pass
    # Unknown text never becomes a false proof: the unchanged ready/validate
    # methods reject this minimal runtime_error, while raw values remain hashed.
    return {'type':'runtime_error','redacted_unknown_output':True,**hashed(line)}


def filtered_output_line(line):
    """Unknown stderr/GDB output is hashed on its node before any persistence."""
    stages=((r'Attaching\b','attaching'),(r'Codegen\b','codegen'),
            (r'Running\b','running'),(r'BTF\b','btf'),(r'LLVM\b','llvm'))
    stage=next((label for pattern,label in stages if re.search(pattern,line)),None)
    return {'kind':'redacted_observer_output','stage':stage,**hashed(line)}


def proof_snapshot(stdout,stderr):
    """Revalidate already-filtered node files before stdout/SSH and local writes."""
    rows=[]
    for line in stdout.splitlines():
        value=filtered_bpf_line(line)
        assert json.loads(line)==value
        rows.append(value)
    errors=[]
    for line in stderr.splitlines():
        row=json.loads(line)
        assert set(row)=={'kind','stage','line_sha256','bytes'} and row['kind']=='redacted_observer_output'
        assert row['stage'] in (None,'attaching','codegen','running','btf','llvm')
        assert type(row['bytes']) is int and row['bytes']>=0
        assert type(row['line_sha256']) is str and re.fullmatch('[0-9a-f]{64}',row['line_sha256'])
        errors.append(row)
    return {'schema':1,'records':rows,'stderr':errors}
