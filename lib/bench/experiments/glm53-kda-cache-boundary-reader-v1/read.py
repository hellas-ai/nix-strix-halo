#!/usr/bin/env python3
"""Bounded saved-only KDA boundary reader; default unbound, no native imports."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import uuid

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SCHEMA='GLM53_KDA_CACHE_BOUNDARY_SAVED_ANALYSIS_V1'
SIZES={'torch.bfloat16':2,'torch.float32':4,'torch.int32':4,'torch.int64':8,'torch.bool':1}
MAX_BYTES=64*1024**2
MAX_PACKET=8*1024**2
MAX_RECORDS=44
PACKED_PLAN='GLM53_KDA_CACHE_BOUNDARY_PLAN_V2'
PACKED_SCHEMA='GLM53_KDA_PACKED_RANGE_SAVED_ANALYSIS_V1'
PACKED_LIMITS=(128*1024**2,20*1024**2,32)
PACKED_STAGES=('projection','initial_indices','initial','conv_output','core','final')
POSITIVE_BYTES=56892864
RANKS={'strix-3':0,'strix-4':1,'strix-2':2,'strix-1':3}
TARGETS=('partial-fresh-a','partial-aligned-cached','partial-cached-branch','partial-packed1024-cached')
SEEDS=('partial-seed','partial-aligned-seed1024','partial-packed1024-seed')
DONORS=('partial-fresh-a',*SEEDS)
CASES=(*TARGETS,*SEEDS)
STAGES=('projection','initial','conv_output','core')
INDEX_NAMES=('query_start_loc','mamba_cache_indices','track_chunk_idx','track_ssm_h_src',
             'track_ssm_h_dst','track_conv_indices','conv_states_mask_indices')
PEER_KEYS={'rid_sha256','origin_input_ids_sha256','origin_tokens','cache_salt_sha256','prefix','extend',
           'peer','row_start','req_slot','raw_checkpoint_depth','branching_depth','case'}
_exact_stats={}


def need(value,code):
    if not value:raise ValueError(code)


def sha(raw):return hashlib.sha256(raw).hexdigest()
def digest(value):return sha(json.dumps(value,sort_keys=True,separators=(',',':')).encode())
def integer(value,low=0,high=1<<63):return type(value) is int and low<=value<high
def hex64(value):return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def plain(path):
    path=Path(path)
    need('..' not in path.parts and not any(p.is_symlink() for p in (path,*path.parents)),'PATH_SYMLINK_OR_TRAVERSAL')
    return path.resolve()


def checked_json(path,pin,limit):
    path=plain(path);need(hex64(pin) and path.is_file() and path.stat().st_size<=limit,'PINNED_JSON_BOUND')
    raw=path.read_bytes();need(sha(raw)==pin,'PINNED_JSON_HASH')
    return json.loads(raw)


def required():
    positive={(c,s) for c in TARGETS for s in STAGES}
    positive|={(c,s) for c in DONORS for s in ('tracked','donor')}
    positive|={(c,'restored') for c in TARGETS if c!='partial-fresh-a'}
    indices={(c,'initial_indices') for c in TARGETS}
    indices|={(c,s) for c in DONORS for s in ('track_indices','donor_indices')}
    indices|={(c,'restore_indices') for c in TARGETS if c!='partial-fresh-a'}
    need(len(positive)==27 and len(positive|indices)==42,'FIXED_PACKET_COUNTS')
    return positive,positive|indices


def validate_plan(plan):
    need(plan['schema']=='GLM53_KDA_CACHE_BOUNDARY_PLAN_V1','PLAN_SCHEMA')
    need((plan['max_payload_bytes'],plan['max_packet_bytes'],plan['max_blocking_D2H'])==(MAX_BYTES,MAX_PACKET,64),'PLAN_BUDGETS')
    need(plan['budgets']['required_positive_packets']==27 and plan['budgets']['expected_total_blocking_packets']==42
         and plan['budgets']['fixed_positive_payload_bytes']==POSITIVE_BYTES
         and plan['budgets']['index_metadata_upper_bytes']==65536,'FIXED_SOURCE_BUDGET')
    cases=plan['cases'];need(len(cases)==7 and {c['label'] for c in cases}==set(CASES),'SEVEN_SEMANTIC_CASES')
    need(len({c['rid_sha256'] for c in cases})==7,'UNIQUE_RIDS')
    for c in cases:
        need(set(c)=={'label','role','donor','rid_sha256','origin_input_ids_sha256','origin_tokens','cache_salt_sha256'},'CASE_SCHEMA')
        need(c['role']==('target' if c['label'] in TARGETS else 'seed') and type(c['donor']) is bool
             and c['donor']==(c['label'] in DONORS),'CASE_ROLES')
        need(all(hex64(c[k]) for k in ('rid_sha256','origin_input_ids_sha256','cache_salt_sha256')),'CASE_HASH_TYPES')
        expected=1277 if c['label'] in TARGETS else (1600 if c['label']=='partial-seed' else 1024)
        need(type(c['origin_tokens']) is int and c['origin_tokens']==expected,'CASE_TOKEN_COUNTS')
    by_case={c['label']:c for c in cases}
    for target,seed in [('partial-cached-branch','partial-seed'),('partial-aligned-cached','partial-aligned-seed1024'),
                        ('partial-packed1024-cached','partial-packed1024-seed')]:
        need(by_case[target]['cache_salt_sha256']==by_case[seed]['cache_salt_sha256'],'TARGET_SEED_SALT_JOIN')
    need(len({c['origin_input_ids_sha256'] for c in cases if c['role']=='target'})==1,'IDENTICAL_TARGET_INPUT_IDS')
    need(all(hex64(plan[k]) for k in ('suffix_input_ids_sha256','semantic_prefix1024_sha256','model_config_sha256')),'SEMANTIC_HASH_TYPES')
    need(plan['suffix_semantic_range']==[1024,1277],'FIXED_SUFFIX_RANGE')
    for collection in ('applied_source_sha256','context_source_sha256'):
        need(isinstance(plan[collection],dict) and bool(plan[collection]) and all(isinstance(n,str) and n and hex64(p) for n,p in plan[collection].items()),'SOURCE_PIN_TYPES')
    return by_case


def validate_identity(identity):
    need(set(identity)=={'pid','birth','boot'} and integer(identity['pid'],1) and integer(identity['birth'],1),'PRODUCER_PID_BIRTH')
    try:valid=isinstance(identity['boot'],str) and str(uuid.UUID(identity['boot']))==identity['boot']
    except (ValueError,AttributeError):valid=False
    need(valid,'PRODUCER_BOOT');return identity


def values(raw,dtype):
    if dtype=='torch.bfloat16':return (struct.unpack('<f',struct.pack('<I',w[0]<<16))[0] for w in struct.iter_unpack('<H',raw))
    return (v[0] for v in struct.iter_unpack({'torch.float32':'<f','torch.int32':'<i','torch.int64':'<q','torch.bool':'<?'}[dtype],raw))


def integers(field):
    need(field['meta']['dtype'] in ('torch.int32','torch.int64','torch.bool'),'ACTUAL_INDEX_DTYPE')
    return list(values(field['raw'],field['meta']['dtype']))


def validate_address(meta):
    shape,stride=meta['shape'],meta['stride'];item=SIZES[meta['dtype']]
    span=(1+sum((n-1)*s for n,s in zip(shape,stride,strict=True)))*item
    need(all(integer(meta[n],1) for n in ('data_ptr','storage_base','storage_nbytes'))
         and integer(meta['storage_offset_bytes']) and integer(meta['addressed_span_bytes'],1),'TENSOR_ADDRESS_TYPES')
    need(meta['storage_offset_bytes']%item==0 and meta['data_ptr']==meta['storage_base']+meta['storage_offset_bytes']
         and meta['addressed_span_bytes']==span and meta['storage_offset_bytes']+span<=meta['storage_nbytes'],'TENSOR_ADDRESS_EXTENT')


def decode_fields(record,packet,finite_cache,*,max_packet=MAX_PACKET,max_fields=7):
    result={};offset=0
    names={'name','dtype','shape','stride','offset','bytes','sha256','finite','data_ptr','storage_base',
           'storage_offset_bytes','storage_nbytes','addressed_span_bytes'}
    need(isinstance(record['fields'],list) and 0<len(record['fields'])<=max_fields,'FIELD_COUNT_BOUND')
    for meta in record['fields']:
        need(set(meta)==names and isinstance(meta['name'],str) and meta['name'] not in result and meta['dtype'] in SIZES,'FIELD_SCHEMA')
        need(isinstance(meta['shape'],list) and isinstance(meta['stride'],list) and 0<len(meta['shape'])==len(meta['stride'])<=4
             and all(integer(n,1,1<<20) for n in meta['shape']) and all(integer(s,0,1<<40) for s in meta['stride']),'FIELD_SHAPE_STRIDE')
        need(integer(meta['offset']) and meta['offset']==offset and integer(meta['bytes'],1,max_packet+1)
             and math.prod(meta['shape'])*SIZES[meta['dtype']]==meta['bytes'],'FIELD_PACKING_EXTENT')
        validate_address(meta)
        piece=packet[offset:offset+meta['bytes']];need(len(piece)==meta['bytes'] and hex64(meta['sha256']) and sha(piece)==meta['sha256'],'FIELD_HASH')
        if meta['dtype']=='torch.bool':need(set(piece)<={0,1},'CANONICAL_BOOL_BYTES')
        key=(meta['dtype'],meta['sha256']);finite=finite_cache.get(key)
        if finite is None:finite=all(math.isfinite(v) for v in values(piece,meta['dtype']));finite_cache[key]=finite
        need(type(meta['finite']) is bool and meta['finite']==finite,'FINITE_FLAG_RECOMPUTATION')
        result[meta['name']]={'raw':piece,'meta':meta};offset+=meta['bytes']
    need(offset==len(packet),'FULL_FIELD_PACKING');return result


def peer_binding(peer,by_case):
    need(set(peer)==PEER_KEYS,'PEER_SCHEMA')
    need(hex64(peer['rid_sha256']) and hex64(peer['origin_input_ids_sha256']) and integer(peer['origin_tokens'],1)
         and (peer['cache_salt_sha256'] is None or hex64(peer['cache_salt_sha256'])),'PEER_HASH_TYPES')
    need(all(integer(peer[n]) for n in ('prefix','peer','row_start','req_slot')) and integer(peer['extend'],1)
         and peer['prefix']+peer['extend']<=peer['origin_tokens'],'PEER_LENGTH_INDEX_TYPES')
    need(all(peer[n] is None or integer(peer[n]) for n in ('raw_checkpoint_depth','branching_depth')),'PEER_DEPTH_TYPES')
    selected=next((c for c in by_case.values() if c['rid_sha256']==peer['rid_sha256']),None)
    need(peer['case']==(selected['label'] if selected else None),'MARKED_PEER_BINDING')
    if selected:
        need(all(peer[n]==selected[n] for n in ('rid_sha256','origin_input_ids_sha256','origin_tokens','cache_salt_sha256')),'SEMANTIC_REQUEST_BINDING')


def forward_context(context,case,by_case,index):
    need(set(context)=={'plan','rank','invocation','peers','logical_tokens','physical_tokens','mode'}
         and context['plan'] is None and type(context['rank']) is int and context['rank']==index
         and integer(context['invocation'],1) and context['mode']=='EXTEND','FORWARD_CONTEXT_SCHEMA')
    peers=context['peers'];need(isinstance(peers,list) and 0<len(peers)<=4,'ALL_PEERS_REQUIRED')
    start=0
    for i,p in enumerate(peers):
        peer_binding(p,by_case);need(p['peer']==i and p['row_start']==start,'ACTUAL_ROW_START_JOIN');start+=p['extend']
    need(integer(context['logical_tokens'],1,4097) and integer(context['physical_tokens'],1,4097)
         and context['logical_tokens']==context['physical_tokens']==start,'EXECUTED_TOKEN_GEOMETRY')
    matched=[p for p in peers if p['case']==case];need(len(matched)==1,'ONE_SELECTED_PEER_PER_PACKET')
    return matched[0]


def donor_context(context,case,by_case):
    suffix={'invocation','tracked_slot','finished','raw_depth','effective_depth','key_floor','keep_index'}
    need(set(context)==PEER_KEYS|suffix and integer(context['invocation'],1)
         and integer(context['tracked_slot']) and type(context['finished']) is bool
         and type(context['keep_index']) is int and context['keep_index'] in (0,1),'DONOR_CONTEXT_SCHEMA')
    peer={k:context[k] for k in PEER_KEYS};peer_binding(peer,by_case)
    need(peer['case']==case and all(type(context[n]) is int and context[n]==1024 for n in ('raw_depth','effective_depth','key_floor')),'DONOR_DEPTH_JOIN')
    return peer


def typed(field,dtype,shape):
    need(field['meta']['dtype']==dtype and field['meta']['shape']==list(shape),'EXPECTED_FIELD_DTYPE_SHAPE')


def index_field(field,length=None,boolean=False,limit=64):
    need(field['meta']['dtype']==('torch.bool' if boolean else field['meta']['dtype'])
         and (boolean or field['meta']['dtype'] in ('torch.int32','torch.int64')),'INDEX_FIELD_DTYPE')
    result=integers(field)
    need(0<len(result)<=limit and (length is None or field['meta']['shape']==[length])
         and all((type(v) is bool if boolean else integer(v)) for v in result),'INDEX_FIELD_VALUES_SHAPE')
    return result


def state_history(fields,prefix=''):
    typed(fields[prefix+'state'],'torch.float32',(1,16,128,128))
    typed(fields[prefix+'history'],'torch.bfloat16',(1,3,6144))


def read_archive(directory,plan,index,identity,*,max_bytes=MAX_BYTES,max_records=MAX_RECORDS):
    """Shared raw/fetch/source closure, independent of numerical packet schema."""
    validate_identity(identity)
    need(type(index) is int and index in range(4),'RANK_TYPE')
    directory=plain(directory);need(directory.is_dir() and {p.name for p in directory.iterdir()}=={'samples.bin','samples.jsonl','fetch.json'},'EXACT_FETCHED_RANK_FILE_INVENTORY')
    rawpath,logpath=plain(directory/'samples.bin'),plain(directory/'samples.jsonl')
    need(rawpath.is_file() and logpath.is_file() and 0<rawpath.stat().st_size<=max_bytes and 0<logpath.stat().st_size<=2*1024**2,'RANK_ARCHIVE_BOUNDS')
    fetchpath=plain(directory/'fetch.json');need(fetchpath.is_file() and 0<fetchpath.stat().st_size<=65536,'FETCH_RECEIPT_BOUND')
    fetch=json.loads(fetchpath.read_bytes())
    need(set(fetch)=={'rank','source_stable_during_copy','files','scope'} and type(fetch['rank']) is int and fetch['rank']==index
         and fetch['source_stable_during_copy'] is True and set(fetch['files'])=={'samples.bin','samples.jsonl'}
         and fetch['scope']=='Bounded file snapshot; producer PID identity is not attested by file contents.','STABLE_FETCH_RECEIPT_SCHEMA')
    for name,path in (('samples.bin',rawpath),('samples.jsonl',logpath)):
        row=fetch['files'][name]
        need(set(row)=={'bytes','sha256','source_identity'} and type(row['bytes']) is int and row['bytes']==path.stat().st_size
             and hex64(row['sha256']) and file_sha(path)==row['sha256'],'FETCHED_FILE_HASH_AND_SIZE')
        original=row['source_identity']
        need(isinstance(original,list) and len(original)==4 and all(integer(v) for v in original)
             and original[1]>0 and original[2]==row['bytes'] and original[3]>0,'SOURCE_FILE_SNAPSHOT_IDENTITY')
    lograw=logpath.read_bytes();need(lograw.endswith(b'\n'),'FINAL_NEWLINE_NO_TRUNCATION')
    lines=lograw.splitlines();need(len(lines)==max_records and all(0<len(line)<=256*1024 for line in lines),'EXACT_RECORD_COUNT')
    records=[json.loads(line) for line in lines];source,complete=records[0],records[-1]
    need(set(source)=={'kind','rank','plan_sha256','source_sha256','producer_identity','scope'}
         and source['kind']=='source' and type(source['rank']) is int and source['rank']==index
         and source['plan_sha256']==digest(plan) and source['producer_identity']==identity
         and source['source_sha256']==plan['applied_source_sha256']|plan['context_source_sha256']
         and source['scope']=='Immediate consuming-stream D2H; timing and model quality unassessed.','INDEPENDENT_PRODUCER_SOURCE_BINDING')
    validate_identity(source['producer_identity'])
    return rawpath,fetchpath,fetch,lograw,records


def read_rank(directory,plan,index,identity):
    """Return all raw fields only after complete typed inventory and semantic joins."""
    if plan.get('schema')==PACKED_PLAN:return read_packed_rank(directory,plan,index,identity)
    by_case=validate_plan(plan);validate_identity(identity);positive,expected=required()
    rawpath,fetchpath,fetch,lograw,records=read_archive(directory,plan,index,identity)
    source,complete=records[0],records[-1]
    need(set(complete)=={'kind','rank','required_packets','payload_bytes','blocking_transfers','nonfinite_fields'}
         and complete['kind']=='capture_complete' and type(complete['rank']) is int and complete['rank']==index
         and type(complete['required_packets']) is int and complete['required_packets']==len(positive),'COMPLETE_RECORD_SCHEMA')
    packets={};offset=positive_bytes=nonfinite=0;last_clock=-1;finite_cache={};invocations={}
    with rawpath.open('rb') as stream:
        for transfer,record in enumerate(records[1:-1],1):
            need(set(record)=={'kind','rank','case','stage','context','extra','offset','bytes','sha256','fields','transfer','capture_monotonic_ns','stream_handle'},'PACKET_SCHEMA')
            key=(record['case'],record['stage'])
            need(key in expected and key not in packets and record['kind']=='packet'
                 and type(record['rank']) is int and record['rank']==index,'EXACT_PACKET_KEYS')
            need(integer(record['offset']) and record['offset']==offset and integer(record['bytes'],1,MAX_PACKET+1)
                 and type(record['transfer']) is int and record['transfer']==transfer,'CONTIGUOUS_PACKET_TRANSFER_ORDER')
            need(integer(record['capture_monotonic_ns']) and record['capture_monotonic_ns']>=last_clock
                 and integer(record['stream_handle']),'CAPTURE_CLOCK_AND_STREAM_TYPES');last_clock=record['capture_monotonic_ns']
            raw=stream.read(record['bytes']);need(len(raw)==record['bytes'] and hex64(record['sha256']) and sha(raw)==record['sha256'],'PACKET_BYTES_HASH')
            offset+=len(raw);need(offset<=MAX_BYTES,'RUNNING_PAYLOAD_BOUND')
            positive_bytes+=len(raw) if key in positive else 0
            peer=donor_context(record['context'],key[0],by_case) if key[1].startswith('donor') else forward_context(record['context'],key[0],by_case,index)
            if not key[1].startswith('donor'):
                invocation=record['context']['invocation'];value=(record['context'],record['stream_handle'])
                need(invocation not in invocations or invocations[invocation]==value,'COMPLETE_INVOCATION_CONTEXT_AND_STREAM_JOIN');invocations[invocation]=value
            fields=decode_fields(record,raw,finite_cache);nonfinite+=sum(not f['meta']['finite'] for f in fields.values())
            packets[key]={'record':record,'fields':fields,'peer':peer}
        need(stream.read(1)==b'' and offset==rawpath.stat().st_size,'NO_TRAILING_RAW_BYTES')
    need(set(packets)==expected and all(type(complete[n]) is int for n in ('payload_bytes','blocking_transfers','nonfinite_fields'))
         and complete['payload_bytes']==offset and complete['blocking_transfers']==42
         and complete['nonfinite_fields']==nonfinite,'COMPLETE_PACKET_FINITE_BUDGET_RECONCILIATION')
    need(positive_bytes==POSITIVE_BYTES and 0<offset-positive_bytes<=65536,'SOURCE_FIXED_PAYLOAD_AND_INDEX_BUDGET')
    validate_stage_joins(packets,plan,index)
    return {'rank':index,'packets':packets,'identity':identity,'source_record':source,'invocations':invocations,
            'summary':{'raw_sha256':file_sha(rawpath),'records_sha256':sha(lograw),'fetch_sha256':file_sha(fetchpath),'fetch':fetch,
                       'payload_bytes':offset,'positive_payload_bytes':positive_bytes,'index_payload_bytes':offset-positive_bytes,
                       'packet_count':42,'positive_packet_count':27,'record_count':MAX_RECORDS,'nonfinite_fields':nonfinite}}


def file_sha(path):
    digest_=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):digest_.update(block)
    return digest_.hexdigest()


def validate_stage_joins(packets,plan,index):
    """Join actual captured invocation/index metadata; do not assume value equality."""
    def chronology(*entries):
        need(all(a['record']['transfer']<b['record']['transfer'] for a,b in zip(entries,entries[1:])), 'STAGE_TRANSFER_CHRONOLOGY')
    def same_forward(*entries):
        need(all(e['record']['context']==entries[0]['record']['context'] for e in entries),'ACTUAL_FORWARD_CONTEXT_JOIN')
    def extras(entry,keys):need(isinstance(entry['record']['extra'],dict) and set(entry['record']['extra'])==set(keys),'STAGE_EXTRA_SCHEMA')
    for name in DONORS:
        ti,t,didx,d=(packets[name,stage] for stage in ('track_indices','tracked','donor_indices','donor'))
        same_forward(ti,t);chronology(ti,t,didx,d)
        peer=t['peer'];context=t['record']['context'];count=len(context['peers'])
        need(set(ti['fields'])=={'indices','mask'} and ti['record']['extra'] is None,'TRACK_INDEX_FIELDS')
        indices=index_field(ti['fields']['indices'],count);mask=index_field(ti['fields']['mask'],count,boolean=True)
        need(mask[peer['peer']] is True,'ACTUAL_TRACK_MASK')
        slot=indices[peer['peer']]
        need(set(t['fields'])==set(d['fields'])=={'state','history'},'TRACK_DONOR_FIELD_INVENTORY')
        state_history(t['fields']);state_history(d['fields'])
        extras(t,('slot','depth','boundary'));extras(d,('slot','depth'))
        need(all(type(e['record']['extra'][k]) is int for e in (t,d) for k in ('slot','depth'))
             and t['record']['extra']['slot']==d['record']['extra']['slot']==slot
             and t['record']['extra']['depth']==d['record']['extra']['depth']==1024
             and t['record']['extra']['boundary']=='after_forward_track_copy_before_return','TRACK_DONOR_SLOT_DEPTH')
        need(peer['prefix']<1024<=peer['prefix']+peer['extend'] and peer['raw_checkpoint_depth']==1024,'TRACK_CROSSED_ABSOLUTE_DEPTH')
        need(set(didx['fields'])=={'slot'} and didx['record']['extra'] is None,'DONOR_INDEX_FIELDS')
        need(index_field(didx['fields']['slot'],1)==[slot],'DONOR_ADDRESSED_SLOT')
        need(didx['record']['context']==d['record']['context'],'DONOR_METADATA_CONTEXT_JOIN')
        donor=d['record']['context']
        need({k:donor[k] for k in PEER_KEYS}==peer and donor['invocation']==context['invocation']
             and donor['tracked_slot']==slot,'IMMUTABLE_TRACKED_INVOCATION_DONOR_JOIN')
    for name in TARGETS:
        projection,ii,initial,conv,core=(packets[name,stage] for stage in ('projection','initial_indices','initial','conv_output','core'))
        same_forward(projection,ii,initial,conv,core);chronology(projection,ii,initial,conv,core)
        peer=projection['peer'];context=projection['record']['context'];count=len(context['peers'])
        need((peer['prefix'],peer['extend'])==(1024,253),'COMPLETE_SEMANTIC_SUFFIX')
        need(projection['record']['extra'] is conv['record']['extra'] is core['record']['extra'] is None,'OPERAND_EXTRA_NONE')
        need(set(projection['fields'])=={'qkv','beta','forget','norm_gate','input_ids','positions'},'SUFFIX_PROJECTION_FIELD_INVENTORY')
        for field,width in (('qkv',6144),('beta',16),('forget',2048),('norm_gate',2048)):
            typed(projection['fields'][field],'torch.bfloat16',(253,width))
        typed(projection['fields']['input_ids'],'torch.int64',(253,));typed(projection['fields']['positions'],'torch.int64',(253,))
        ids=index_field(projection['fields']['input_ids'],253,limit=253)
        positions=index_field(projection['fields']['positions'],253,limit=253)
        need(digest(ids)==plan['suffix_input_ids_sha256'] and positions==list(range(1024,1277)),'ACTUAL_COMPLETE_SUFFIX_TOKENS_AND_POSITIONS')
        need(set(initial['fields'])=={'state','history'},'INITIAL_FIELD_INVENTORY');state_history(initial['fields'])
        need(set(conv['fields'])=={'conv_output'} and set(core['fields'])=={'core'},'OUTPUT_FIELD_INVENTORY')
        typed(conv['fields']['conv_output'],'torch.bfloat16',(253,6144));typed(core['fields']['core'],'torch.bfloat16',(1,253,16,128))
        names=set(ii['fields']);need({'query_start_loc','mamba_cache_indices'}<=names<=set(INDEX_NAMES),'COMPLETE_INITIAL_INDEX_INVENTORY')
        extras(ii,('absent_or_empty',));absent=ii['record']['extra']['absent_or_empty']
        need(isinstance(absent,dict) and set(absent)==set(INDEX_NAMES)-names and all(v in ('absent','empty') for v in absent.values()),'EXPLICIT_ABSENT_EMPTY_INDEX_FIELDS')
        for field in ii['fields'].values():
            need(field['meta']['dtype'] in ('torch.int32','torch.int64','torch.bool') and math.prod(field['meta']['shape'])<=64,'BOUNDED_BACKEND_METADATA')
        slots=index_field(ii['fields']['mamba_cache_indices'],count)
        starts=index_field(ii['fields']['query_start_loc'],count+1)
        expected=[0]
        for p in context['peers']:expected.append(expected[-1]+p['extend'])
        need(starts==expected and starts[peer['peer']:peer['peer']+2]==[peer['row_start'],peer['row_start']+253],'ALL_ACTUAL_QUERY_ROW_STARTS')
        slot=slots[peer['peer']];extras(initial,('slot','raw_depth','prefix'))
        need(type(initial['record']['extra']['slot']) is int and initial['record']['extra']['slot']==slot
             and type(initial['record']['extra']['prefix']) is int and initial['record']['extra']['prefix']==1024
             and (initial['record']['extra']['raw_depth'] is None or integer(initial['record']['extra']['raw_depth']))
             and initial['record']['extra']['raw_depth']==peer['raw_checkpoint_depth'],'INITIAL_ADDRESSED_SLOT_AND_DEPTH')
        if name=='partial-fresh-a':continue
        ri,restored=(packets[name,stage] for stage in ('restore_indices','restored'))
        same_forward(ri,restored,projection);chronology(ri,restored,projection)
        need(set(ri['fields'])=={'src','dst','addressed'} and ri['record']['extra'] is None,'COMPLETE_COW_INDEX_INVENTORY')
        src=index_field(ri['fields']['src']);dst=index_field(ri['fields']['dst']);addressed=index_field(ri['fields']['addressed'],count)
        need(ri['fields']['src']['meta']['shape']==ri['fields']['dst']['meta']['shape']==[len(src)]
             and 0<len(src)==len(dst)<=4 and len(set(dst))==len(dst) and dst.count(slot)==1
             and addressed[peer['peer']]==slot,'ACTUAL_COW_MAPPING_JOIN')
        extras(restored,('source_slot','restored_slot','prefix'))
        need(all(type(restored['record']['extra'][n]) is int for n in ('source_slot','restored_slot','prefix'))
             and restored['record']['extra']['restored_slot']==slot and restored['record']['extra']['prefix']==1024
             and restored['record']['extra']['source_slot']==src[dst.index(slot)],'COW_CAPTURED_SOURCE_DESTINATION')
        need(set(restored['fields'])=={'source_state','source_history','restored_state','restored_history'},'COW_STATE_HISTORY_INVENTORY')
        state_history(restored['fields'],'source_');state_history(restored['fields'],'restored_')
        seed=next(c for c in plan['cases'] if c['donor'] and c['cache_salt_sha256']==peer['cache_salt_sha256'])
        donor=packets[seed['label'],'donor'];chronology(donor,ri)
        need(donor['record']['extra']['slot']==restored['record']['extra']['source_slot'],'DONOR_TO_RESTORED_SOURCE_SLOT')


def validate_packed_plan(plan):
    need(plan['schema']==PACKED_PLAN and plan['mode']=='packed_range','PACKED_PLAN_SCHEMA')
    need(tuple(plan[n] for n in ('max_payload_bytes','max_packet_bytes','max_blocking_D2H'))==PACKED_LIMITS
         and all(type(plan[n]) is int for n in ('max_payload_bytes','max_packet_bytes','max_blocking_D2H'))
         and type(plan['max_forward_tokens']) is int and plan['max_forward_tokens']==1024
         and type(plan['max_peers']) is int and plan['max_peers']==4,'PACKED_PLAN_BUDGETS')
    cases=plan['cases']
    need(isinstance(cases,list) and len(cases)==2 and {c['phase'] for c in cases}=={'A','B'}
         and len({c['label'] for c in cases})==len({c['rid_sha256'] for c in cases})==2,'PACKED_CASE_INVENTORY')
    for c in cases:
        need(set(c)=={'label','phase','rid_sha256','origin_input_ids_sha256','origin_tokens','cache_salt_sha256','ranges'}
             and isinstance(c['label'],str) and bool(c['label']) and type(c['origin_tokens']) is int
             and c['origin_tokens']==3869,'PACKED_CASE_SCHEMA')
        need(all(hex64(c[n]) for n in ('rid_sha256','origin_input_ids_sha256'))
             and (c['cache_salt_sha256'] is None or hex64(c['cache_salt_sha256'])),'PACKED_CASE_HASH_TYPES')
        expected=[[3072,3328],[3328,3869]] if c['phase']=='A' else [[3072,3869]]
        need(c['ranges']==expected and all(type(v) is int for r in c['ranges'] for v in r),'PACKED_SEMANTIC_RANGES')
    need(len({c['origin_input_ids_sha256'] for c in cases})==1
         and plan['suffix_semantic_range']==[3072,3869] and hex64(plan['suffix_input_ids_sha256']),'PACKED_SHARED_SEMANTIC_SUFFIX')
    pins=plan['range_input_ids_sha256']
    need(isinstance(pins,dict) and set(pins)=={'3072:3328','3328:3869','3072:3869'}
         and all(hex64(pin) for pin in pins.values()) and pins['3072:3869']==plan['suffix_input_ids_sha256'],'PACKED_RANGE_ID_PINS')
    bindings=plan['peer_bindings']
    need(isinstance(bindings,dict) and len(bindings)==8 and all(hex64(rid) for rid in bindings),'PACKED_INDEPENDENT_PEER_BINDINGS')
    for peer in bindings.values():
        need(set(peer)=={'phase','origin_input_ids_sha256','origin_tokens','cache_salt_sha256','range_input_ids_sha256'}
             and peer['phase'] in ('A','B') and hex64(peer['origin_input_ids_sha256']) and integer(peer['origin_tokens'],1)
             and (peer['cache_salt_sha256'] is None or hex64(peer['cache_salt_sha256'])),'PACKED_BOUND_PEER_SCHEMA')
        ranges=peer['range_input_ids_sha256']
        need(isinstance(ranges,dict) and 0<len(ranges)<=3,'PACKED_BOUND_PEER_RANGE_COUNT')
        for key,pin in ranges.items():
            need(isinstance(key,str) and re.fullmatch(r'[0-9]+:[0-9]+',key) is not None and hex64(pin),'PACKED_BOUND_PEER_RANGE_HASH')
            start,end=map(int,key.split(':'))
            need(key==str(start)+':'+str(end) and 0<=start<end<=peer['origin_tokens'],'PACKED_BOUND_PEER_RANGE_EXTENT')
    need(Counter(p['phase'] for p in bindings.values())=={'A':4,'B':4},'PACKED_FOUR_PEERS_PER_PHASE')
    for case in cases:
        binding=bindings[case['rid_sha256']]
        need(all(binding[n]==case[n] for n in ('phase','origin_input_ids_sha256','origin_tokens','cache_salt_sha256'))
             and all(binding['range_input_ids_sha256'].get(':'.join(map(str,r)))==pins[':'.join(map(str,r))] for r in case['ranges']),'PACKED_CASE_TO_INDEPENDENT_PEER_BINDING')
    need(hex64(plan['model_config_sha256']),'SEMANTIC_HASH_TYPES')
    for collection in ('applied_source_sha256','context_source_sha256'):
        need(isinstance(plan[collection],dict) and bool(plan[collection])
             and all(isinstance(n,str) and n and hex64(p) for n,p in plan[collection].items()),'SOURCE_PIN_TYPES')
    return {c['label']:c for c in cases}


def packed_context(context,case,range_,by_case,index,plan):
    need(set(context)=={'plan','rank','invocation','peers','logical_tokens','physical_tokens','mode','selection'}
         and context['plan'] is None and type(context['rank']) is int and context['rank']==index
         and integer(context['invocation'],1) and context['mode']=='EXTEND','PACKED_FORWARD_CONTEXT_SCHEMA')
    need(context['selection']=={'case':case,'range':list(range_)},'PACKED_SELECTED_RANGE_CONTEXT')
    peers=context['peers'];need(isinstance(peers,list) and 0<len(peers)<=4,'ALL_PEERS_REQUIRED')
    start=0
    for i,p in enumerate(peers):
        need(set(p)==PEER_KEYS|{'range','chunk_input_ids_sha256'},'PACKED_PEER_SCHEMA')
        peer_binding({n:p[n] for n in PEER_KEYS},by_case)
        need(p['peer']==i and p['row_start']==start and p['range']==[p['prefix'],p['prefix']+p['extend']]
             and all(type(v) is int for v in p['range']) and hex64(p['chunk_input_ids_sha256']),'PACKED_ACTUAL_ROW_RANGE_JOIN')
        bound=plan['peer_bindings'].get(p['rid_sha256'])
        need(bound is not None and bound['phase']==by_case[case]['phase']
             and all(p[n]==bound[n] for n in ('origin_input_ids_sha256','origin_tokens','cache_salt_sha256'))
             and bound['range_input_ids_sha256'].get(':'.join(map(str,p['range'])))==p['chunk_input_ids_sha256'],'PACKED_INDEPENDENT_PEER_RANGE_BINDING')
        start+=p['extend']
    need(len({p['rid_sha256'] for p in peers})==len(peers),'PACKED_UNIQUE_PEER_RIDS')
    need(integer(context['logical_tokens'],1,1025) and integer(context['physical_tokens'],start,4097)
         and context['logical_tokens']==start,'PACKED_EXECUTED_TOKEN_GEOMETRY')
    matched=[p for p in peers if p['case']==case]
    need(len(matched)==1 and matched[0]['range']==list(range_),'ONE_SELECTED_PEER_RANGE_PER_PACKET')
    return matched[0]


def read_packed_rank(directory,plan,index,identity):
    by_case=validate_packed_plan(plan)
    expected={(c['label'],tuple(r),stage) for c in by_case.values() for r in c['ranges'] for stage in PACKED_STAGES}
    rawpath,fetchpath,fetch,lograw,records=read_archive(directory,plan,index,identity,max_bytes=PACKED_LIMITS[0],max_records=20)
    source,complete=records[0],records[-1]
    need(set(complete)=={'kind','rank','required_packets','payload_bytes','blocking_transfers','nonfinite_fields','selected_ranges'}
         and complete['kind']=='capture_complete' and type(complete['rank']) is int and complete['rank']==index
         and type(complete['required_packets']) is int and complete['required_packets']==18
         and type(complete['selected_ranges']) is int and complete['selected_ranges']==3,'PACKED_COMPLETE_RECORD_SCHEMA')
    packets={};offset=positive_bytes=nonfinite=0;last_clock=-1;finite_cache={};invocations={};ranges={}
    with rawpath.open('rb') as stream:
        for transfer,record in enumerate(records[1:-1],1):
            need(set(record)=={'kind','rank','case','range','invocation','stage','context','extra','offset','bytes','sha256',
                              'fields','transfer','capture_monotonic_ns','stream_handle'},'PACKED_PACKET_SCHEMA')
            need(isinstance(record['range'],list) and len(record['range'])==2
                 and all(integer(n) for n in record['range']),'PACKED_RANGE_TYPE')
            key=(record['case'],tuple(record['range']),record['stage'])
            need(key in expected and key not in packets and record['kind']=='packet'
                 and type(record['rank']) is int and record['rank']==index,'EXACT_PACKED_PACKET_KEYS')
            peer=packed_context(record['context'],key[0],key[1],by_case,index,plan)
            invocation=record['context']['invocation']
            need(type(record['invocation']) is int and record['invocation']==invocation,'PACKED_INVOCATION_KEY_JOIN')
            value=(record['context'],record['stream_handle'])
            need(invocation not in invocations or invocations[invocation]==value,'COMPLETE_INVOCATION_CONTEXT_AND_STREAM_JOIN')
            invocations[invocation]=value
            selected=key[:2];need(selected not in ranges or ranges[selected]==invocation,'ONE_INVOCATION_PER_SELECTED_RANGE');ranges[selected]=invocation
            need(integer(record['offset']) and record['offset']==offset and integer(record['bytes'],1,PACKED_LIMITS[1]+1)
                 and type(record['transfer']) is int and record['transfer']==transfer,'CONTIGUOUS_PACKET_TRANSFER_ORDER')
            need(integer(record['capture_monotonic_ns']) and record['capture_monotonic_ns']>=last_clock
                 and integer(record['stream_handle']),'CAPTURE_CLOCK_AND_STREAM_TYPES');last_clock=record['capture_monotonic_ns']
            raw=stream.read(record['bytes']);need(len(raw)==record['bytes'] and hex64(record['sha256']) and sha(raw)==record['sha256'],'PACKET_BYTES_HASH')
            offset+=len(raw);need(offset<=PACKED_LIMITS[0],'RUNNING_PAYLOAD_BOUND')
            positive_bytes+=len(raw) if key[2]!='initial_indices' else 0
            fields=decode_fields(record,raw,finite_cache,max_packet=PACKED_LIMITS[1],max_fields=8)
            nonfinite+=sum(not f['meta']['finite'] for f in fields.values())
            packets[key]={'record':record,'fields':fields,'peer':peer}
        need(stream.read(1)==b'' and offset==rawpath.stat().st_size,'NO_TRAILING_RAW_BYTES')
    need(set(packets)==expected and len(invocations)==len(ranges)==3
         and all(type(complete[n]) is int for n in ('payload_bytes','blocking_transfers','nonfinite_fields'))
         and complete['payload_bytes']==offset and complete['blocking_transfers']==18
         and complete['nonfinite_fields']==nonfinite,'PACKED_COMPLETE_BUDGET_RECONCILIATION')
    validate_packed_stages(packets,plan)
    return {'rank':index,'packets':packets,'identity':identity,'source_record':source,'invocations':invocations,
            'summary':{'raw_sha256':file_sha(rawpath),'records_sha256':sha(lograw),'fetch_sha256':file_sha(fetchpath),'fetch':fetch,
                       'payload_bytes':offset,'positive_payload_bytes':positive_bytes,'index_payload_bytes':offset-positive_bytes,
                       'packet_count':18,'positive_packet_count':15,'record_count':20,'nonfinite_fields':nonfinite}}


def validate_packed_stages(packets,plan):
    for case in plan['cases']:
        selected_ids=[]
        for range_ in case['ranges']:
            entries=[packets[case['label'],tuple(range_),stage] for stage in PACKED_STAGES]
            need(all(a['record']['transfer']<b['record']['transfer'] for a,b in zip(entries,entries[1:])), 'STAGE_TRANSFER_CHRONOLOGY')
            projection,ii,initial,conv,core,final=entries
            context=projection['record']['context'];peers=context['peers'];count=len(peers);logical=context['logical_tokens']
            need(all(e['record']['context']==context for e in entries),'ACTUAL_FORWARD_CONTEXT_JOIN')
            need(projection['record']['extra'] is conv['record']['extra'] is core['record']['extra'] is None,'OPERAND_EXTRA_NONE')
            need(set(projection['fields'])=={'qkv','beta','forget','input_ids','positions'},'PACKED_PROJECTION_FIELD_INVENTORY')
            for name,width in (('qkv',6144),('beta',16),('forget',2048)):
                typed(projection['fields'][name],'torch.bfloat16',(logical,width))
            typed(projection['fields']['input_ids'],'torch.int64',(logical,));typed(projection['fields']['positions'],'torch.int64',(logical,))
            ids=index_field(projection['fields']['input_ids'],logical,limit=1024)
            positions=index_field(projection['fields']['positions'],logical,limit=1024)
            for peer in peers:
                begin=peer['row_start'];end=begin+peer['extend'];chunk=ids[begin:end]
                need(digest(chunk)==peer['chunk_input_ids_sha256']
                     and positions[begin:end]==list(range(*peer['range'])),'ALL_PACKED_PEER_TOKEN_POSITION_HASHES')
                if peer['case']==case['label']:
                    need(digest(chunk)==plan['range_input_ids_sha256'][':'.join(map(str,range_))],'PINNED_SELECTED_RANGE_INPUT_IDS')
                    selected_ids.extend(chunk)
            names=set(ii['fields']);index_names=set(INDEX_NAMES)|{'has_initial_state'}
            need({'query_start_loc','mamba_cache_indices','has_initial_state'}<=names<=index_names,'COMPLETE_PACKED_INITIAL_INDEX_INVENTORY')
            need(set(ii['record']['extra'])=={'absent_or_empty'},'STAGE_EXTRA_SCHEMA')
            absent=ii['record']['extra']['absent_or_empty']
            need(isinstance(absent,dict) and set(absent)==index_names-names
                 and all(v in ('absent','empty') for v in absent.values()),'EXPLICIT_ABSENT_EMPTY_INDEX_FIELDS')
            for field in ii['fields'].values():
                need(field['meta']['dtype'] in ('torch.int32','torch.int64','torch.bool')
                     and math.prod(field['meta']['shape'])<=64,'BOUNDED_BACKEND_METADATA')
            slots=index_field(ii['fields']['mamba_cache_indices'],count)
            need(len(set(slots))==count,'UNIQUE_PACKED_GPU_STATE_SLOTS')
            starts=index_field(ii['fields']['query_start_loc'],count+1)
            has_initial=index_field(ii['fields']['has_initial_state'],count,boolean=True)
            expected=[0]
            for peer in peers:expected.append(expected[-1]+peer['extend'])
            need(starts==expected,'ALL_ACTUAL_QUERY_ROW_STARTS')
            need(has_initial==[peer['prefix']>0 for peer in peers],'ACTUAL_INITIAL_STATE_MASK_AND_PREFIX')
            for entry in (initial,final):
                extra=entry['record']['extra']
                need(isinstance(extra,dict) and set(extra)=={'slots','ranges'} and extra['slots']==slots
                     and all(type(v) is int for v in extra['slots'])
                     and extra['ranges']==[p['range'] for p in peers],'ALL_ADDRESSED_STATE_SLOT_RANGE_JOIN')
                need(set(entry['fields'])=={n+'_'+str(i) for i in range(count) for n in ('state','history')},'ALL_PEER_STATE_HISTORY_INVENTORY')
                for i in range(count):
                    typed(entry['fields']['state_'+str(i)],'torch.float32',(1,16,128,128))
                    typed(entry['fields']['history_'+str(i)],'torch.bfloat16',(1,3,6144))
            need(set(conv['fields'])=={'conv_output'} and set(core['fields'])=={'core'},'OUTPUT_FIELD_INVENTORY')
            typed(conv['fields']['conv_output'],'torch.bfloat16',(logical,6144))
            typed(core['fields']['core'],'torch.bfloat16',(1,logical,16,128))
        need(digest(selected_ids)==plan['suffix_input_ids_sha256'],'PINNED_SELECTED_SUFFIX_INPUT_IDS')
    phase={c['phase']:c for c in plan['cases']}
    ordered=[(phase['A']['label'],tuple(r)) for r in phase['A']['ranges']]
    ordered.append((phase['B']['label'],tuple(phase['B']['ranges'][0])))
    for first,second in zip(ordered,ordered[1:]):
        need(packets[*first,'final']['record']['transfer']<packets[*second,'projection']['record']['transfer'],
             'PACKED_PHASE_FORWARD_CHRONOLOGY')
    need([packets[*key,'projection']['record']['invocation'] for key in ordered]==[1,2,3],
         'SELECTED_INVOCATION_ORDINALS')


def raw_words(raw,dtype):
    fmt={'torch.bfloat16':'<H','torch.float32':'<I','torch.int32':'<i','torch.int64':'<q','torch.bool':'<B'}[dtype]
    return (v[0] for v in struct.iter_unpack(fmt,raw))


def word_traits(word,dtype):
    if dtype not in ('torch.bfloat16','torch.float32'):return ('finite',word)
    exponent,fraction,sign=(0x7f80,0x7f,0x8000) if dtype=='torch.bfloat16' else (0x7f800000,0x7fffff,0x80000000)
    if word&exponent==exponent:
        return ('nan' if word&fraction else ('negative_infinity' if word&sign else 'positive_infinity'),None)
    number=struct.unpack('<f',struct.pack('<I',word<<16 if dtype=='torch.bfloat16' else word))[0]
    return ('negative_zero' if word==sign else ('positive_zero' if word==0 else 'finite'),number)


def coordinates(index,shape):
    result=[]
    for n in reversed(shape):result.append(index%n);index//=n
    return list(reversed(result))


def difference(reference,candidate):
    """All bits/special values retained; numeric errors use finite pairs only."""
    a,b=reference['raw'],candidate['raw'];left,right=reference['meta'],candidate['meta']
    need(left['dtype']==right['dtype'] and left['shape']==right['shape'] and len(a)==len(b),'COMPARABLE_FIELD_EXTENT')
    dtype=left['dtype'];counts=Counter();peak=squared=normal=0.;steps=Counter();first=[]
    if a==b:
        key=(dtype,sha(a));stats=_exact_stats.get(key)
        if stats is None:
            stats=Counter();histogram=Counter(raw_words(a,dtype))
            for word,n in histogram.items():
                kind,value=word_traits(word,dtype);stats[kind]+=n;stats['elements']+=n;stats['finite_pairs']+=n*(value is not None)
            _exact_stats[key]=stats
        finite=stats['finite_pairs'];counts={'elements':stats['elements'],'finite_pairs':finite,'bits_differing':0,
            'nonfinite_bits_differing':0,'nan_position_differences':0,'nan_payload_or_sign_differing':0,'signed_zero_bits_differing':0}
        for kind in ('finite','positive_zero','negative_zero','nan','positive_infinity','negative_infinity'):
            counts['reference_'+kind]=counts['candidate_'+kind]=stats[kind]
        return {'dtype':dtype,'shape':left['shape'],'bits_exact':True,'reference_sha256':sha(a),'candidate_sha256':sha(b),
            'counts':counts,'finite_max_abs_delta':0.0 if finite else None,'finite_rms_delta':0.0 if finite else None,
            'finite_relative_l2_delta':0.0 if finite else None,
            'finite_representable_steps_max':0 if finite and dtype in ('torch.bfloat16','torch.float32') else None,
            'finite_representable_steps_histogram':{label:(finite if label=='0' and dtype in ('torch.bfloat16','torch.float32') else 0)
                for label in ('0','1','2','3..7','8..31','32+')},'first_differences':[],
            'value_error_scope':'Finite pairs only; raw bit and nonfinite differences retained separately.'}
    for i,(u,v) in enumerate(zip(raw_words(a,dtype),raw_words(b,dtype),strict=True)):
        kind_a,x=word_traits(u,dtype);kind_b,y=word_traits(v,dtype)
        counts['elements']+=1;counts['bits_differing']+=u!=v
        counts['reference_'+kind_a]+=1;counts['candidate_'+kind_b]+=1
        finite=x is not None and y is not None
        if finite:
            d=float(y)-float(x);counts['finite_pairs']+=1;peak=max(peak,abs(d));squared+=d*d;normal+=float(x)**2
            if dtype in ('torch.bfloat16','torch.float32'):
                sign=0x8000 if dtype=='torch.bfloat16' else 0x80000000
                ordered=lambda w:sign-(w&(sign-1)) if w&sign else sign+w
                steps[abs(ordered(u)-ordered(v))]+=1
        else:counts['nonfinite_bits_differing']+=u!=v
        counts['nan_position_differences']+=(kind_a=='nan')!=(kind_b=='nan')
        counts['nan_payload_or_sign_differing']+=kind_a==kind_b=='nan' and u!=v
        counts['signed_zero_bits_differing']+=kind_a in ('positive_zero','negative_zero') and kind_b in ('positive_zero','negative_zero') and u!=v
        if u!=v and len(first)<8:
            first.append({'flat_index':i,'coordinates':coordinates(i,left['shape']),'reference_word':u,'candidate_word':v,
                          'reference_value':x if x is not None else kind_a,'candidate_value':y if y is not None else kind_b})
    finite=counts['finite_pairs']
    return {'dtype':dtype,'shape':left['shape'],'bits_exact':a==b,'reference_sha256':sha(a),'candidate_sha256':sha(b),
            'counts':dict(counts),'finite_max_abs_delta':peak if finite else None,
            'finite_rms_delta':math.sqrt(squared/finite) if finite else None,
            'finite_relative_l2_delta':math.sqrt(squared/normal) if normal else (0.0 if finite and not squared else None),
            'finite_representable_steps_max':max(steps,default=None),
            'finite_representable_steps_histogram':{label:sum(n for step,n in steps.items() if lo<=step<=hi) for label,lo,hi in
                [('0',0,0),('1',1,1),('2',2,2),('3..7',3,7),('8..31',8,31),('32+',32,1<<64)]},
            'first_differences':first,'value_error_scope':'Finite pairs only; raw bit and nonfinite differences retained separately.'}


def address_equal(first,second):
    names=('dtype','shape','stride','data_ptr','storage_base','storage_offset_bytes','storage_nbytes','addressed_span_bytes')
    return all(first['meta'][n]==second['meta'][n] for n in names)


def correspondence(label,first,second,*,same_address):
    difference_=difference(first,second)
    return {'label':label,'required_same_address':same_address,'address_equal':address_equal(first,second),
            'required_join_exact':difference_['bits_exact'] and (not same_address or address_equal(first,second)),
            'reference_address':{k:first['meta'][k] for k in ('data_ptr','storage_base','storage_offset_bytes','storage_nbytes','addressed_span_bytes')},
            'candidate_address':{k:second['meta'][k] for k in ('data_ptr','storage_base','storage_offset_bytes','storage_nbytes','addressed_span_bytes')},
            'difference':difference_}


def selected_rows(entry,name):
    """Contiguous packed storage bytes selected by actual semantic peer rows."""
    field=entry['fields'][name];peer=entry['peer'];meta=field['meta'];axis=1 if name=='core' else 0
    shape=list(meta['shape']);width=math.prod(shape[axis+1:])*SIZES[meta['dtype']]
    start=peer['row_start']*width;size=peer['extend']*width;shape[axis]=peer['extend']
    return {'raw':field['raw'][start:start+size],'meta':{'dtype':meta['dtype'],'shape':shape}}


def analyze_packed_rank(data,plan):
    packets=data['packets'];phase={c['phase']:c for c in plan['cases']};a,b=phase['A'],phase['B']
    first=packets[a['label'],tuple(a['ranges'][0]),'final']
    second=packets[a['label'],tuple(a['ranges'][1]),'initial']
    first_peer,second_peer=first['peer'],second['peer']
    first_slot=first['record']['extra']['slots'][first_peer['peer']]
    second_slot=second['record']['extra']['slots'][second_peer['peer']]
    identity_names=('rid_sha256','origin_input_ids_sha256','origin_tokens','cache_salt_sha256','req_slot')
    identity_equal=all(first_peer[n]==second_peer[n] for n in identity_names)
    slot_equal=first_slot==second_slot
    chains=[]
    for name in ('state','history'):
        join=correspondence('split_A:final_first_to_initial_second:'+name,
            first['fields'][name+'_'+str(first_peer['peer'])],second['fields'][name+'_'+str(second_peer['peer'])],same_address=True)
        join.update(reference_range=first_peer['range'],candidate_range=second_peer['range'],
                    reference_invocation=first['record']['invocation'],candidate_invocation=second['record']['invocation'],
                    reference_peer=first_peer,candidate_peer=second_peer,
                    reference_gpu_slot=first_slot,candidate_gpu_slot=second_slot,
                    request_identity_and_slot_equal=identity_equal,gpu_slot_equal=slot_equal)
        join['required_join_exact'] &= identity_equal and slot_equal
        chains.append(join)
    addresses=[]
    for case in plan['cases']:
        for range_ in case['ranges']:
            initial=packets[case['label'],tuple(range_),'initial'];final=packets[case['label'],tuple(range_),'final']
            for peer in initial['record']['context']['peers']:
                for name in ('state','history'):
                    key=name+'_'+str(peer['peer']);left=initial['fields'][key];right=final['fields'][key]
                    addresses.append({'case':case['label'],'range':range_,'invocation':initial['record']['invocation'],
                        'peer':peer,'gpu_slot':initial['record']['extra']['slots'][peer['peer']],
                        'field':name,'address_equal':address_equal(left,right),
                        'reference_address':left['meta'],'candidate_address':right['meta'],
                        'update_difference':difference(left,right)})
    comparisons=[]
    for stage,names in (('projection',('qkv','beta','forget','input_ids','positions')),('conv_output',('conv_output',)),('core',('core',))):
        left=[packets[a['label'],tuple(r),stage] for r in a['ranges']];right=packets[b['label'],tuple(b['ranges'][0]),stage]
        fields={}
        for name in names:
            pieces=[selected_rows(entry,name) for entry in left];shape=list(pieces[0]['meta']['shape'])
            axis=1 if name=='core' else 0;shape[axis]=sum(piece['meta']['shape'][axis] for piece in pieces)
            assembled={'raw':b''.join(piece['raw'] for piece in pieces),'meta':{'dtype':pieces[0]['meta']['dtype'],'shape':shape}}
            fields[name]=difference(assembled,selected_rows(right,name))
        comparisons.append({'reference_phase':'A','candidate_phase':'B','semantic_range':[3072,3869],
                            'stage':stage,'reference_invocations':[entry['record']['invocation'] for entry in left],
                            'candidate_invocation':right['record']['invocation'],'fields':fields})
    endpoints=[]
    for stage,arange in (('initial',a['ranges'][0]),('final',a['ranges'][-1])):
        left=packets[a['label'],tuple(arange),stage];right=packets[b['label'],tuple(b['ranges'][0]),stage]
        endpoints.append({'stage':stage,'semantic_position':3072 if stage=='initial' else 3869,
            'reference_peer':left['peer'],'candidate_peer':right['peer'],
            'fields':{name:correspondence('A_B:'+stage+':'+name,
                left['fields'][name+'_'+str(left['peer']['peer'])],right['fields'][name+'_'+str(right['peer']['peer'])],
                same_address=False) for name in ('state','history')}})
    exact=all(j['required_join_exact'] for j in chains) and all(row['address_equal'] for row in addresses)
    return {'rank':data['rank'],'producer_identity':data['identity'],'source_record':data['source_record'],'summary':data['summary'],
            'required_state_chain_joins_exact':exact,'state_chain_join_count':len(chains),'state_chain_joins':chains,
            'all_peer_initial_final_address_checks_and_updates':addresses,
            'selected_split_versus_whole_semantic_comparisons':comparisons,'selected_state_history_endpoint_comparisons':endpoints,
            'observed_invocations':[{'invocation':i,'context':v[0],'stream_handle':v[1]} for i,v in sorted(data['invocations'].items())],
            'packet_chronology':[{'case':k[0],'range':list(k[1]),'stage':k[2],'invocation':v['record']['invocation'],
                                 'transfer':v['record']['transfer'],'capture_monotonic_ns':v['record']['capture_monotonic_ns'],
                                 'stream_handle':v['record']['stream_handle'],'extra':v['record']['extra'],
                                 'fields':{n:f['meta'] for n,f in v['fields'].items()}} for k,v in packets.items()],
            'actual_gpu_indices':[{'case':k[0],'range':list(k[1]),'invocation':v['record']['invocation'],
                                  'values':{n:integers(f) for n,f in v['fields'].items()}}
                                 for k,v in packets.items() if k[2]=='initial_indices'],
            'scope':'Packed-range collection and captured state/history chain only; cross-path losses are retained, not numerical quality or performance qualification.'}


def analyze_rank(data,plan):
    if plan.get('schema')==PACKED_PLAN:return analyze_packed_rank(data,plan)
    packets=data['packets'];joins=[];comparisons=[];donor_pairs=[]
    for name in DONORS:
        for field in ('state','history'):
            joins.append(correspondence(name+':track_to_donor:'+field,packets[name,'tracked']['fields'][field],
                                        packets[name,'donor']['fields'][field],same_address=True))
    for name in TARGETS:
        if name=='partial-fresh-a':continue
        restored,initial=packets[name,'restored']['fields'],packets[name,'initial']['fields']
        peer=packets[name,'initial']['peer']
        seed=next(c for c in plan['cases'] if c['donor'] and c['cache_salt_sha256']==peer['cache_salt_sha256'])
        donor=packets[seed['label'],'donor']['fields']
        for field in ('state','history'):
            joins.extend([
                correspondence(name+':donor_to_COW_source:'+field,donor[field],restored['source_'+field],same_address=True),
                correspondence(name+':COW_source_to_destination:'+field,restored['source_'+field],restored['restored_'+field],same_address=False),
                correspondence(name+':restored_to_suffix_initial:'+field,restored['restored_'+field],initial[field],same_address=True)])
    for first,second in itertools.combinations(TARGETS,2):
        for stage in STAGES:
            a,b=packets[first,stage],packets[second,stage]
            comparisons.append({'reference_case':first,'candidate_case':second,'stage':stage,
                'reference_invocation':a['record']['context']['invocation'],'candidate_invocation':b['record']['context']['invocation'],
                'fields':{field:difference(a['fields'][field],b['fields'][field]) for field in a['fields']}})
    for first,second in itertools.combinations(DONORS,2):
        a,b=packets[first,'donor'],packets[second,'donor']
        donor_pairs.append({'reference_case':first,'candidate_case':second,'depth':1024,
                           'fields':{field:difference(a['fields'][field],b['fields'][field]) for field in ('state','history')}})
    return {'rank':data['rank'],'producer_identity':data['identity'],'source_record':data['source_record'],'summary':data['summary'],
            'lifecycle_join_count':len(joins),'lifecycle_joins_exact':all(j['required_join_exact'] for j in joins),
            'lifecycle_joins':joins,'all_pairwise_target_boundary_comparisons':comparisons,'all_pairwise_donor_comparisons':donor_pairs,
            'observed_invocations':[{'invocation':i,'context':v[0],'stream_handle':v[1]} for i,v in sorted(data['invocations'].items())],
            'packet_chronology':[{'case':k[0],'stage':k[1],'transfer':v['record']['transfer'],
                'capture_monotonic_ns':v['record']['capture_monotonic_ns'],'stream_handle':v['record']['stream_handle'],
                'context':v['record']['context'],'extra':v['record']['extra'],
                'actual_index_values':{n:integers(f) for n,f in v['fields'].items()} if k[1].endswith('_indices') else None,
                'fields':{n:f['meta'] for n,f in v['fields'].items()}} for k,v in sorted(packets.items(),key=lambda kv:kv[1]['record']['transfer'])]}


def assess(root,plan_path,plan_sha,identities_path,identities_sha):
    root=plain(root);plan=checked_json(plan_path,plan_sha,65536)
    packed=plan.get('schema')==PACKED_PLAN
    (validate_packed_plan if packed else validate_plan)(plan)
    expected=checked_json(identities_path,identities_sha,65536)
    need(set(expected)=={'schema','ranks'} and expected['schema']=='GLM53_KDA_BOUNDARY_EXPECTED_PRODUCERS_V1'
         and set(expected['ranks'])=={'0','1','2','3'},'INDEPENDENT_EXPECTED_PRODUCER_SCHEMA')
    need(root.is_dir(),'FOUR_COMPLETE_RANK_DIRECTORIES')
    children={p.name for p in root.iterdir()}
    if children==set(RANKS):directories={rank:host for host,rank in RANKS.items()};layout='EXISTING_HOST_MAPPED_FETCH'
    else:
        need(children=={'rank-'+str(i) for i in range(4)},'FOUR_COMPLETE_RANK_DIRECTORIES')
        directories={i:'rank-'+str(i) for i in range(4)};layout='EXACT_RANK_MAPPED_FETCH'
    reports=[];common_geometry=None
    for index in range(4):
        data=read_rank(root/directories[index],plan,index,expected['ranks'][str(index)])
        if packed:
            peer_fields=(PEER_KEYS|{'range','chunk_input_ids_sha256'})-{'req_slot','raw_checkpoint_depth','branching_depth'}
            geometry={key[:2]:{
                'logical_tokens':entry['record']['context']['logical_tokens'],
                'physical_tokens':entry['record']['context']['physical_tokens'],
                'mode':entry['record']['context']['mode'],
                'peers':[{name:peer[name] for name in peer_fields} for peer in entry['record']['context']['peers']]}
                for key,entry in data['packets'].items() if key[2]=='projection'}
            need(common_geometry is None or geometry==common_geometry,'COMMON_TP_CPU_PACKING_GEOMETRY')
            common_geometry=geometry
        reports.append(analyze_rank(data,plan))
    if packed:
        exact=all(r['required_state_chain_joins_exact'] for r in reports)
        return {'schema':PACKED_SCHEMA,
                'status':'COMPLETE_PACKED_RANGE_COLLECTION_AND_EXACT_STATE_CHAIN' if exact else 'INVALID_PACKED_STATE_CHAIN_WITH_DIFFERENCES_RETAINED',
                'source_sha256':file_sha(__file__),'plan_file_sha256':plan_sha,'plan_canonical_sha256':digest(plan),
                'independently_supplied_identity_file_sha256':identities_sha,'ranks':reports,'fetched_directory_layout':layout,
                'collection_complete':True,'required_state_chain_joins_exact':exact,'common_tp_cpu_packing_geometry':True,
                'model_quality':'UNASSESSED','causal_attribution':'UNASSIGNED','timing':'UNASSESSED',
                'happens_before':'Recorded immediate consuming-stream hooks; independent GPU event proof UNATTESTED',
                'parent_ownership_lease_health_terminal':'Requires separate root-owned completion evidence; this reader does not validate it',
                'native_or_network_or_lease_actions':False}
    exact=all(r['lifecycle_joins_exact'] for r in reports)
    return {'schema':SCHEMA,'status':'COMPLETE_TYPED_COLLECTION_AND_EXACT_REQUIRED_JOINS' if exact else 'INVALID_REQUIRED_LIFECYCLE_JOIN_WITH_DIFFERENCES_RETAINED',
            'source_sha256':file_sha(__file__),'plan_file_sha256':plan_sha,'plan_canonical_sha256':digest(plan),
            'independently_supplied_identity_file_sha256':identities_sha,'ranks':reports,
            'fetched_directory_layout':layout,
            'collection_complete':True,'required_lifecycle_joins_exact':exact,
            'model_quality':'UNASSESSED','causal_attribution':'UNASSIGNED','timing':'UNASSESSED',
            'happens_before':'UNPROVED_BY_SLOT_OR_ADDRESS_OR_BYTES; source-approved hook sequence is recorded, no independent GPU event proof',
            'parent_ownership_lease_health_terminal':'Requires separate root-owned completion evidence; this reader does not validate it',
            'native_or_network_or_lease_actions':False}


def write_fresh(path,value,protected):
    path=plain(path)
    need(not path.exists() and path.parent.is_dir() and not any(path==p or path.is_relative_to(p) for p in protected),'FRESH_UNPROTECTED_OUTPUT_REQUIRED')
    raw=json.dumps(value,indent=2,sort_keys=True,allow_nan=False).encode()+b'\n'
    with path.open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('plan','capture','identities','out'):parser.add_argument('--'+key,type=Path)
    parser.add_argument('--plan-sha256');parser.add_argument('--identities-sha256');args=parser.parse_args()
    if not any(vars(args).values()):
        print(json.dumps({'status':'LOCAL_SOURCE_ONLY_UNBOUND','native_or_network_or_lease_actions':False}));return
    need(all(vars(args).values()),'ALL_SAVED_INPUT_BINDINGS_REQUIRED')
    result=assess(args.capture,args.plan,args.plan_sha256,args.identities,args.identities_sha256)
    write_fresh(args.out,result,(plain(args.capture),HERE,plain(args.plan),plain(args.identities)))
    key='required_state_chain_joins_exact' if result['schema']==PACKED_SCHEMA else 'required_lifecycle_joins_exact'
    print(json.dumps({'status':result['status'],'collection_complete':True,key:result[key]}))
    return int(not result[key])


if __name__=='__main__':raise SystemExit(main())
