#!/usr/bin/env python3
"""Unbound captured KDA replay component; no native imports or controller."""
import argparse
import contextlib
from copy import deepcopy
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
TARGETS=('partial-fresh-a','partial-aligned-cached','partial-cached-branch','partial-packed1024-cached')
PREFIXES=(64,128,192,253)
SCHEMA='GLM53_KDA_BOUNDARY_REPLAY_COMPONENT_V1'
RAW_LIMIT=256*1024**2
MEMORY_LIMIT=1<<30
PACKED_REPLAY_SCHEMA='GLM53_KDA_PACKED_BOUNDARY_REPLAY_COMPONENT_V2'
PACKED_COMPLETE_STATUS='COMPLETE_PACKED_NUMERICAL_DIAGNOSTIC_WITHOUT_NUMERICAL_PASS'
PACKED_READER_SHA='52a6d7ad824e7f57c1c58cf2ab6591e2f079c24530cd56932e21ee7710b0e38b'


def need(value,code):
    if not value:raise ValueError(code)


def sha(raw):return hashlib.sha256(raw).hexdigest()
def file_sha(path):return sha(Path(path).read_bytes())


def cohorts():
    cold,packed=TARGETS[0],TARGETS[-1]
    return ([dict(label='matched-'+c,operands=c,state=c) for c in TARGETS]
            +[dict(label='cold-operands-packed-state',operands=cold,state=packed),
              dict(label='packed-operands-cold-state',operands=packed,state=cold)])


def contrasts():
    cold='matched-'+TARGETS[0];packed='matched-'+TARGETS[-1]
    pairs=list(itertools.combinations(['matched-'+c for c in TARGETS],2))
    pairs.extend((anchor,other) for anchor in (cold,packed)
                 for other in ('cold-operands-packed-state','packed-operands-cold-state'))
    return pairs


def reference():
    path=HERE/'reference.py'
    need(file_sha(path)=='37e18771f2ad7adfa7cfcbc942740ef1ba725f80dd1d784e73259e253c4d523a','EXACT_REVIEWED_REFERENCE_SOURCE')
    spec=importlib.util.spec_from_file_location('kda_boundary_fp64_reference',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def source_plan():return json.loads((HERE/'plan.json').read_bytes())


def verify_sources(plan,package):
    need(plan['schema']==SCHEMA and plan['steps']==253 and plan['repetitions']==2,'REPLAY_FIXED_SCOPE')
    need(plan['cohorts']==cohorts() and plan['prefix_states']==list(PREFIXES),'PREDECLARED_COHORTS')
    package=Path(package)
    for relative,pin in plan['arithmetic_source_sha256'].items():
        need(file_sha(package/relative)==pin,'REPLAY_ARITHMETIC_SOURCE_PIN')
    return True


def require_bindings(plan):
    expected={'capture_terminal_packet','capture_plan','capture_identities','capture_raw_inventory',
              'execution_runtime','native_provider','trained_parameters','owned_parent','private_manifest'}
    need(set(plan['bindings'])==expected and all(v is not None for v in plan['bindings'].values()),'UNBOUND_REPLAY_REFUSED')
    # These are declarations to be verified by the reused parent, not a native
    # execution authority or a fabricated completion/ownership certificate.
    return True


def parameter_bytes(plan,rank):
    """Exact original checkpoint TP slices, CPU bytes only; no toy fallback."""
    need(type(rank) is int and rank in range(4),'TP_RANK')
    records=[r for r in plan['parameter_source']['records'] if r['rank']==rank]
    need([r['suffix'] for r in records]==['A_log','dt_bias','q_conv1d.weight','k_conv1d.weight','v_conv1d.weight'],'PARAMETER_ORDER')
    result={}
    for record in records:
        path=Path(record['checkpoint_file']);need(path.is_absolute() and not path.is_symlink(),'CHECKPOINT_PATH')
        with path.open('rb') as stream:
            n=struct.unpack('<Q',stream.read(8))[0];need(0<n<=4*1024**2,'CHECKPOINT_HEADER_BOUND')
            raw=stream.read(n);need(sha(raw)==record['header_sha256'],'CHECKPOINT_HEADER_PIN')
            header=json.loads(raw)[record['key']]
            need(header==record['tensor_header'],'CHECKPOINT_TENSOR_HEADER')
            lo,hi=record['selected_byte_range'];begin,end=header['data_offsets']
            need(0<=lo<hi<=end-begin,'TP_BYTE_RANGE')
            stream.seek(8+n+begin);tensor=stream.read(end-begin)
        need(sha(tensor)==record['checkpoint_tensor_sha256'],'CHECKPOINT_TENSOR_PIN')
        selected=tensor[lo:hi];need(sha(selected)==record['selected_sha256'],'TP_SELECTED_BYTES_PIN')
        words=struct.iter_unpack('<f' if record['suffix'] in ('A_log','dt_bias') else '<H',selected)
        need(all(math.isfinite(w[0]) if record['suffix'] in ('A_log','dt_bias') else (w[0]&0x7f80)!=0x7f80 for w in words),'FINITE_OFFICIAL_TRAINED_PARAMETER')
        result[record['suffix']]=selected
    return result


def load_trained(torch,raw):
    """The same BF16→FP32 conv load and Q/K/V concatenation as safe-gate-v4."""
    need(set(raw)=={'A_log','dt_bias','q_conv1d.weight','k_conv1d.weight','v_conv1d.weight'},'COMPLETE_TRAINED_PARAMETERS')
    dtype=lambda name:torch.float32 if name in ('A_log','dt_bias') else torch.bfloat16
    values={name:torch.frombuffer(bytearray(blob),dtype=dtype(name)).clone().float() for name,blob in raw.items()}
    need(values['A_log'].numel()==16 and values['dt_bias'].numel()==2048,'TRAINED_GATE_SHAPES')
    need(all(values[n].numel()==8192 for n in ('q_conv1d.weight','k_conv1d.weight','v_conv1d.weight')),'TRAINED_CONV_SHAPES')
    return dict(A_log=values['A_log'].reshape(1,1,16,1),dt_bias=values['dt_bias'],
                conv=torch.cat([values[n].reshape(2048,4) for n in ('q_conv1d.weight','k_conv1d.weight','v_conv1d.weight')],dim=0))


def tensor(torch,field):
    dtype={'torch.bfloat16':torch.bfloat16,'torch.float32':torch.float32,
           'torch.int32':torch.int32,'torch.int64':torch.int64,'torch.bool':torch.bool}[field['meta']['dtype']]
    return torch.frombuffer(bytearray(field['raw']),dtype=dtype).clone().reshape(field['meta']['shape'])


def immutable_inputs(torch,data):
    """Reader has already validated semantic packets/addresses/independent IDs."""
    need(data['summary']['packet_count']==42 and data['summary']['positive_packet_count']==27,'COMPLETE_READER_RANK_DATA')
    result={}
    for name in TARGETS:
        packets=data['packets'];projection=packets[name,'projection']['fields'];initial=packets[name,'initial']['fields']
        result[name]=dict(raw=tensor(torch,projection['qkv']),conv=tensor(torch,packets[name,'conv_output']['fields']['conv_output']),
                          a=tensor(torch,projection['forget']).unsqueeze(0),beta=tensor(torch,projection['beta']).unsqueeze(0),
                          state=tensor(torch,initial['state']),history=tensor(torch,initial['history']),
                          core=tensor(torch,packets[name,'core']['fields']['core']))
    return result


def packed_reader(reader=None):
    """Only the reviewed stdlib saved reader; no runtime/native imports."""
    path=Path(reader.__file__) if reader is not None else HERE.parent/'glm53-kda-cache-boundary-reader-v1/read.py'
    need(file_sha(path)==PACKED_READER_SHA,'PACKED_READER_SOURCE_PIN')
    if reader is None:
        spec=importlib.util.spec_from_file_location('kda_replay_packed_saved_reader',path)
        reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    return reader


def packed_replay_inputs(rank_data,capture_plan,*,slot_maps=None,reader=None):
    """All captured peers/bytes and own initial seeds, never invented peers.

    The caller must first obtain rank_data through the pinned saved reader and
    bind its authoritative capture closure. This frontend cannot attest either
    a tool terminal or the model's loaded parameters. Returned CPU bytes are
    immutable; a later native implementation must independently clone Q/K/V,
    state and history for each repetition.
    """
    reader=packed_reader(reader);by_case=reader.validate_packed_plan(capture_plan)
    rank=rank_data['rank'];need(type(rank) is int and rank in range(4),'PACKED_REPLAY_RANK')
    reader.validate_identity(rank_data['identity'])
    source=rank_data['source_record']
    need(set(source)=={'kind','rank','plan_sha256','source_sha256','producer_identity','scope'}
         and source['kind']=='source' and type(source['rank']) is int and source['rank']==rank
         and source['producer_identity']==rank_data['identity'] and source['plan_sha256']==reader.digest(capture_plan)
         and source['source_sha256']==capture_plan['applied_source_sha256']|capture_plan['context_source_sha256']
         and source['scope']=='Immediate consuming-stream D2H; timing and model quality unassessed.',
         'PACKED_REPLAY_PRODUCER_SOURCE_BINDING')
    summary=rank_data['summary']
    need(summary['packet_count']==18 and summary['positive_packet_count']==15
         and summary['record_count']==20,'COMPLETE_PACKED_READER_RANK_DATA')
    phase={case['phase']:case for case in capture_plan['cases']}
    order=[(phase['A']['label'],tuple(r)) for r in phase['A']['ranges']]
    order.append((phase['B']['label'],tuple(phase['B']['ranges'][0])))
    packets=rank_data['packets'];expected={(*key,stage) for key in order for stage in reader.PACKED_STAGES}
    need(set(packets)==expected,'EXACT_PACKED_REPLAY_PACKET_INVENTORY')
    reader.validate_packed_stages(packets,capture_plan)
    need(slot_maps is None or type(slot_maps) is dict and set(slot_maps)==set(order),'EXACT_PRIVATE_SLOT_MAP_INVENTORY')
    result={}
    for ordinal,key in enumerate(order,1):
        stages={stage:packets[*key,stage] for stage in reader.PACKED_STAGES}
        context=stages['projection']['record']['context']
        target=reader.packed_context(context,key[0],key[1],by_case,rank,capture_plan)
        need(all(entry['peer']==target and entry['record']['invocation']==ordinal
                 and entry['record']['rank']==rank for entry in stages.values()),'PACKED_REPLAY_PACKET_IDENTITY')
        # Recheck byte extent and original view metadata without assigning a
        # floating point oracle or substituting unobserved padded operands.
        for entry in stages.values():
            for field in entry['fields'].values():
                meta=field['meta'];reader.validate_address(meta)
                need(type(field['raw']) is bytes
                     and len(field['raw'])==math.prod(meta['shape'])*reader.SIZES[meta['dtype']],
                     'PACKED_REPLAY_FIELD_BYTE_EXTENT')
        count=len(context['peers']);indices={name:reader.integers(field) for name,field in stages['initial_indices']['fields'].items()}
        original=indices['mamba_cache_indices']
        private=list(range(count)) if slot_maps is None else slot_maps[key]
        need(type(private) is list and len(private)==count and all(type(v) is int and 0<=v<64 for v in private)
             and len(set(private))==count,'DISTINCT_BOUNDED_PRIVATE_STATE_SLOTS')
        for peer in range(count):
            for name in ('state','history'):
                need(reader.address_equal(stages['initial']['fields'][name+'_'+str(peer)],
                                          stages['final']['fields'][name+'_'+str(peer)]),'PACKED_REPLAY_INITIAL_FINAL_ADDRESS')
        def fields(stage):return deepcopy(stages[stage]['fields'])
        result[key]=dict(case=key[0],range=list(key[1]),phase=by_case[key[0]]['phase'],invocation=ordinal,
            context=deepcopy(context),target=deepcopy(target),indices=indices,
            private_cache_indices=list(private),slot_mapping=[dict(peer=i,captured_slot=original[i],private_slot=private[i]) for i in range(count)],
            private_state_pool_shape=[max(private)+2,16,128,128],private_history_pool_shape=[max(private)+2,3,6144],
            operands=fields('projection'),initial=fields('initial'),final=fields('final'),
            captured_conv=fields('conv_output')['conv_output'],captured_core=fields('core')['core'],
            own_initial_for_every_repetition=True,original_view_addresses=deepcopy(stages['initial']['record']['extra']),
            padded_operand_rows_captured=False)
    first,second=result[order[0]],result[order[1]]
    a,b=first['target'],second['target']
    names=('rid_sha256','origin_input_ids_sha256','origin_tokens','cache_salt_sha256','req_slot')
    need(all(a[name]==b[name] for name in names)
         and first['indices']['mamba_cache_indices'][a['peer']]==second['indices']['mamba_cache_indices'][b['peer']],
         'SELECTED_SPLIT_TARGET_IDENTITY_AND_SLOT_CHAIN')
    for name in ('state','history'):
        left=first['final'][name+'_'+str(a['peer'])];right=second['initial'][name+'_'+str(b['peer'])]
        need(reader.address_equal(left,right) and left['raw']==right['raw'],'SELECTED_SPLIT_TARGET_EXACT_STATE_CHAIN')
    # Foreign peers are reset from their own snapshots, not chained merely
    # because a source slot number reappeared in a different invocation.
    return result


def packed_snapshot_spec(capture_plan,rank_data,*,reader=None,slot_maps=None):
    """Exact flat SnapshotWriter contract for the planned packed diagnostic."""
    inputs=packed_replay_inputs(rank_data,capture_plan,reader=reader,slot_maps=slot_maps);rows=[]
    def add(scope,cohort,case,range_,invocation,repetition,lane,field,dtype,shape):
        meta=dict(scope=scope,cohort=cohort,case=case,range=list(range_),invocation=invocation,
                  repetition=repetition,lane=lane,field=field)
        key=sha(json.dumps(meta,sort_keys=True,separators=(',',':')).encode())
        rows.append(dict(key=key,**meta,dtype=dtype,shape=list(shape),bytes=math.prod(shape)*(4 if dtype=='torch.float32' else 2)))
    for entry in inputs.values():
        tokens=entry['context']['logical_tokens'];count=len(entry['context']['peers'])
        for repetition in range(2):
            common=('captured_invocation',None,entry['case'],entry['range'],entry['invocation'],repetition)
            add(*common,'conv','output','torch.bfloat16',(tokens,6144))
            for peer in range(count):add(*common,'conv','history_'+str(peer),'torch.bfloat16',(1,3,6144))
            add(*common,'core','output','torch.bfloat16',(1,tokens,16,128))
            for peer in range(count):add(*common,'core','state_'+str(peer),'torch.float32',(1,16,128,128))
    # Two matched hypotheses, no unrequested crossed state/operand cases.
    phase={entry['phase']:entry for entry in inputs.values() if entry['range'][0]==3072}
    for p,cohort in (('A','A-concat-own-initial'),('B','B-whole-own-initial')):
        entry=phase[p]
        for repetition in range(2):
            for lane in ('whole','split'):
                common=('identical_target',cohort,entry['case'],[3072,3869],None,repetition,lane)
                for name,dtype,shape in (
                    ('conv_output','torch.bfloat16',(797,6144)),('core_output','torch.bfloat16',(1,797,16,128)),
                    ('final_state','torch.float32',(1,16,128,128)),('final_history','torch.bfloat16',(1,3,6144))):add(*common,name,dtype,shape)
                if lane=='split':
                    add(*common,'carry_state','torch.float32',(1,16,128,128))
                    add(*common,'carry_history','torch.bfloat16',(1,3,6144))
    need(len({row['key'] for row in rows})==len(rows) and sum(row['bytes'] for row in rows)<=RAW_LIMIT,'PACKED_DYNAMIC_SNAPSHOT_BOUND')
    return rows


def declared_spec(capture_plan,rank_data,*,reader=None,slot_maps=None):
    """Dynamic V2 frontend; capture/execution authority stays explicitly null."""
    inputs=packed_replay_inputs(rank_data,capture_plan,reader=reader,slot_maps=slot_maps)
    rows=packed_snapshot_spec(capture_plan,rank_data,reader=reader,slot_maps=slot_maps)
    template=source_plan()
    return dict(schema=PACKED_REPLAY_SCHEMA,status='SOURCE_SPEC_ONLY_NATIVE_UNBOUND',mode='packed_range',
        rank=rank_data['rank'],repetitions=2,semantic_range=[3072,3869],split_at=3328,
        capture_identity=deepcopy(rank_data['identity']),capture_summary=deepcopy(rank_data['summary']),
        capture_plan_sha256=packed_reader(reader).digest(capture_plan),saved_reader_sha256=PACKED_READER_SHA,
        invocations=[{name:entry[name] for name in ('case','range','phase','invocation','context','target','indices','slot_mapping',
                    'private_state_pool_shape','private_history_pool_shape','own_initial_for_every_repetition','padded_operand_rows_captured')}
                    for entry in inputs.values()],
        identical_target_cohorts=['A-concat-own-initial','B-whole-own-initial'],snapshots=rows,
        snapshot_count=len(rows),snapshot_bytes=sum(row['bytes'] for row in rows),raw_snapshot_limit=RAW_LIMIT,
        required_capture_chain='Only selected target A1 final to A2 initial, byte/address/request/slot exact',
        original_physical_padding_replayed=False,
        dispatch_observations_required=['tokens','heads','query_start_loc','chunk_indices_shape','fuse_diagonal','fuse_recompute'],
        selector_scope='Source inference is not an actual native selector observation',
        bindings={name:None for name in template['bindings']},trained_parameter_binding=None,
        arithmetic_source_sha256=deepcopy(template['arithmetic_source_sha256']),
        parameter_source=deepcopy(template['parameter_source']),source_selectors=deepcopy(template['source_selectors']),
        native_implemented=True,numerical_pass=False,model_loaded_parameter_identity='UNOBSERVED',
        scope='Captured logical rows and every addressed peer; private remaps are explicit. No capture closure, native, model or performance qualification.')


def require_packed_bindings(plan):
    need(plan.get('schema')==PACKED_REPLAY_SCHEMA,'PACKED_REPLAY_SCHEMA')
    need(set(plan['bindings'])==set(source_plan()['bindings']) and all(value is not None for value in plan['bindings'].values())
         and plan.get('trained_parameter_binding') is not None,'UNBOUND_PACKED_REPLAY_REFUSED')
    need(plan.get('native_implemented') is True,'PACKED_NATIVE_IMPLEMENTATION_REQUIRED')
    return True


@contextlib.contextmanager
def observe_packed_fusion(module,records,starts,metadata):
    """Observe actual Python arguments; forward all native objects unchanged."""
    original=module.chunk_kda_fwd_intra
    def dispatch(*args,**kwargs):
        need(not args and kwargs['safe_gate'] is True and kwargs['chunk_size']==64,'PACKED_NATIVE_SAFE_GATE')
        q=kwargs['q'];chunks=kwargs['chunk_indices'];query=kwargs['cu_seqlens']
        actual_starts=query.detach().cpu().tolist();actual_chunks=chunks.detach().cpu().tolist()
        expected=[[peer,chunk] for peer,(a,b) in enumerate(zip(starts,starts[1:])) for chunk in range((b-a+63)//64)]
        need(actual_starts==starts and actual_chunks==expected and tuple(chunks.shape)==(len(expected),2)
             and tuple(q.shape)==(1,starts[-1],16,128) and str(query.dtype) in ('torch.int32','torch.int64')
             and chunks.dtype==query.dtype,'PACKED_ACTUAL_NATIVE_QUERY_CHUNK_GEOMETRY')
        small=len(expected)*16<=256
        need(type(kwargs['fuse_diagonal']) is bool and type(kwargs['fuse_recompute']) is bool
             and kwargs['fuse_diagonal']==kwargs['fuse_recompute']==small,'PACKED_ACTUAL_NATIVE_SELECTOR')
        records.append(dict(**metadata,tokens=starts[-1],heads=16,B=1,query_start_loc=actual_starts,
            chunk_indices_shape=list(chunks.shape),chunk_indices=actual_chunks,
            query_start_loc_dtype=str(query.dtype),chunk_indices_dtype=str(chunks.dtype),
            fuse_diagonal=kwargs['fuse_diagonal'],fuse_recompute=kwargs['fuse_recompute'],
            dispatch_scope='Actual Python dispatch arguments; no measured GPU execution count'))
        return original(**kwargs)
    module.chunk_kda_fwd_intra=dispatch
    try:yield
    finally:module.chunk_kda_fwd_intra=original


def packed_native_pool(torch,seeds,name,slots):
    """Fresh active bytes, plus unaddressed layer and slot canaries."""
    dtype,shape,canary=(torch.float32,(16,128,128),17.) if name=='state' else (torch.bfloat16,(3,6144),19.)
    need(name in ('state','history') and slots and len(set(slots))==len(slots),'PACKED_POOL_KIND_SLOTS')
    backing=torch.full((3,max(slots)+2,*shape),canary,device='cuda:0',dtype=dtype)
    values=backing[1];seed_hashes={}
    for peer,slot in enumerate(slots):
        field=seeds[name+'_'+str(peer)];values[slot:slot+1].copy_(tensor(torch,field).to('cuda:0'))
        raw=raw_tensor(torch,values[slot:slot+1]);need(raw==field['raw'],'PACKED_NATIVE_SEED_READBACK')
        seed_hashes[name+'_'+str(peer)]=sha(raw)
    receipt=dict(private_slots=list(slots),shape=list(values.shape),stride=list(values.stride()),
                 source_seed_sha256=seed_hashes,
                 source_seed_views={name+'_'+str(i):deepcopy(seeds[name+'_'+str(i)]['meta']) for i in range(len(slots))},
                 private_layout='Contiguous active layer with separate unaddressed layer/slot canaries; original physical pool layout is not replicated.',
                 own_initial_readback_exact=True)
    return backing,values,receipt


def packed_native_canary(backing,values,slots,name):
    canary=17. if name=='state' else 19.
    unused=[i for i in range(values.shape[0]) if i not in slots]
    need(unused and bool((backing[[0,2]]==canary).all()) and bool((values[unused]==canary).all()),
         'PACKED_UNADDRESSED_LAYER_SLOT_CANARY')


def packed_native_conv(torch,fn,raw,histories,trained,query,indices,has_initial,lengths,deadline,check_memory):
    check_budget(deadline,check_memory)
    raw=raw.clone().to('cuda:0');before=sha(raw_tensor(torch,raw))
    slots=indices.detach().cpu().tolist()
    seed_hashes=[sha(raw_tensor(torch,histories[s:s+1])) for s in slots]
    need(tuple(raw.shape)==(sum(lengths),6144),'PACKED_NATIVE_CONV_INPUT')
    result=fn(raw.transpose(0,1),trained['conv'].clone().to('cuda:0'),None,
        conv_states=histories.transpose(-1,-2),query_start_loc=query,seq_lens_cpu=list(lengths),
        cache_indices=indices,has_initial_state=has_initial,activation='silu',validate_data=True).transpose(0,1)
    need(tuple(result.shape)==tuple(raw.shape) and result.dtype==torch.bfloat16
         and sha(raw_tensor(torch,raw))==before,'PACKED_NATIVE_CONV_OUTPUT_INPUT_INTEGRITY')
    return result,dict(input_qkv_before=before,input_qkv_after=before,
        query_start_loc=query.detach().cpu().tolist(),query_dtype=str(query.dtype),
        private_slots=slots,index_dtype=str(indices.dtype),has_initial_state=has_initial.detach().cpu().tolist(),
        mask_dtype=str(has_initial.dtype),seq_lens_cpu=list(lengths),
        initial_history_sha256=seed_hashes,final_history_sha256=[sha(raw_tensor(torch,histories[s:s+1])) for s in slots])


def packed_native_core(torch,kernel,module,mixed,forget,beta,states,trained,query,indices,starts,
                       records,metadata,deadline,check_memory):
    check_budget(deadline,check_memory)
    q,k,v=independent_qkv(mixed.clone().to('cuda:0'))
    pointers=[x.data_ptr() for x in (q,k,v)]
    need(len(set(pointers))==3,'PACKED_INDEPENDENT_MUTABLE_QKV')
    before=[sha(raw_tensor(torch,x)) for x in (q,k,v)]
    slots=indices.detach().cpu().tolist();seed_hashes=[sha(raw_tensor(torch,states[s:s+1])) for s in slots]
    g=forget.clone().to('cuda:0').unflatten(-1,(16,128)).unsqueeze(0)
    b=beta.clone().to('cuda:0').unsqueeze(0)
    with observe_packed_fusion(module,records,starts,metadata):
        # False returns a Tensor despite the backend's tuple annotation. The
        # mutable FP32 pool is the final state; per-chunk h is not final state.
        result=kernel.extend(q,k,v,g,b,ssm_states=states,cache_indices=indices,query_start_loc=query,
            A_log=trained['A_log'].clone().to('cuda:0'),dt_bias=trained['dt_bias'].clone().to('cuda:0'),
            lower_bound=-5.,beta_is_raw=True,return_intermediate_states=False)
    need(tuple(result.shape)==(1,starts[-1],16,128) and result.dtype==torch.bfloat16,'PACKED_NATIVE_CORE_OUTPUT')
    after=[sha(raw_tensor(torch,x)) for x in (q,k,v)]
    need(before[:2]==after[:2],'PACKED_NATIVE_QK_INPUT_INTEGRITY')
    return result,dict(QKV_pointers=pointers,independently_allocated=True,input_QKV_before=before,input_QKV_after=after,
        mutable_V=True,lower_bound=-5.,raw_beta=True,scale=128**-.5,uses_qk_l2norm=True,intermediate_state_returned=False,
        private_slots=slots,index_dtype=str(indices.dtype),state_pool_shape=list(states.shape),state_pool_stride=list(states.stride()),
        initial_state_sha256=seed_hashes,final_state_sha256=[sha(raw_tensor(torch,states[s:s+1])) for s in slots])


def packed_native_save(torch,writer,report,persist,spec,value):
    need(list(value.shape)==spec['shape'] and str(value.dtype)==spec['dtype'],'PACKED_SNAPSHOT_NATIVE_SHAPE_DTYPE')
    metadata={k:v for k,v in spec.items() if k not in ('shape','dtype','bytes')}
    record=writer.save(torch,value,rank=report['rank'],**metadata)
    need(all(record[k]==v for k,v in spec.items()),'PACKED_SNAPSHOT_SPEC_RECORD')
    report['snapshots']=writer.receipt();persist(report)
    return record


def native_packed_cases(torch,kernel,kda_module,conv_fn,conv_update,reader,rank_data,capture_plan,trained_raw,
                        progress,report,persist,writer,check_memory,deadline,*,replay_plan=None,slot_maps=None):
    """Optional bound V2 primitive/partition diagnostic, never a native runner.

    Caller-owned validation must authenticate the completed capture and all
    nine legacy references before importing native libraries. The same gate
    is repeated here before constructing a tensor; no default binding exists.
    """
    plan=source_plan() if replay_plan is None else replay_plan
    require_packed_bindings(plan);require_bindings(plan)
    template=source_plan()
    need(all(plan[k]==template[k] for k in ('arithmetic_source_sha256','parameter_source','source_selectors')),
         'PACKED_UNCHANGED_ARITHMETIC_PARAMETER_CONTRACT')
    need(plan['bindings']==template['bindings'] and plan['trained_parameter_binding']==template['bindings']['trained_parameters'],
         'PACKED_BOUND_LEGACY_REFERENCE_MATCH')
    package=Path(plan['bindings']['execution_runtime'])/'lib/python3.13/site-packages/sglang'
    for relative,pin in plan['arithmetic_source_sha256'].items():need(file_sha(package/relative)==pin,'REPLAY_ARITHMETIC_SOURCE_PIN')
    need(trained_raw==parameter_bytes(plan,rank_data['rank']),'EXACT_REAL_TRAINED_PARAMETER_BYTES')
    tile={k:int(os.environ.get(k,v)) for k,v in plan['source_selectors']['chunk_h_tile_defaults'].items()}
    need(tile==plan['source_selectors']['chunk_h_tile_defaults'],'UNCHANGED_NATIVE_CHUNK_H_TILE')
    inputs=packed_replay_inputs(rank_data,capture_plan,slot_maps=slot_maps,reader=reader)
    expected=declared_spec(capture_plan,rank_data,reader=reader,slot_maps=slot_maps)
    need(set(plan)==set(expected) and all(plan[k]==v for k,v in expected.items()
         if k not in ('bindings','trained_parameter_binding','status')),'PACKED_BOUND_DYNAMIC_SPEC_MATCH')
    specs=expected['snapshots'];cursor=0;trained=load_trained(torch,trained_raw)
    report.update(schema=PACKED_REPLAY_SCHEMA,status='RUNNING_PACKED_NUMERICAL_DIAGNOSTIC',rank=rank_data['rank'],
        capture_identity=rank_data['identity'],capture_summary=rank_data['summary'],numerical_pass=False,
        model_loaded_parameter_identity='UNOBSERVED',model_quality='UNASSESSED',causal_attribution='UNASSIGNED',timing='NOT_COLLECTED',
        effective_tile_environment=tile,fusion_dispatch=[],arguments=[],memory=[],
        primitive_scope='Convolution from captured raw QKV/history; core independently from CAPTURED conv_output/state.',
        controlled_scope='Each A-concat or B-whole corpus uses its own initial state/history; whole versus carried split is a matched pipeline.',
        original_physical_padding_replayed=False,cache_bookkeeping_replayed=False)
    persist(report)
    def save(value):
        nonlocal cursor
        need(cursor<len(specs),'PACKED_SNAPSHOT_NO_EXTRA')
        packed_native_save(torch,writer,report,persist,specs[cursor],value);cursor+=1
    def meta(entry,repetition,lane,scope='captured_invocation',cohort=None):
        return dict(scope=scope,cohort=cohort,case=entry['case'],range=entry['range'] if scope=='captured_invocation' else [3072,3869],
                    invocation=entry['invocation'] if scope=='captured_invocation' else None,repetition=repetition,lane=lane)
    def indices(entry,starts=None,slots=None):
        fields=rank_data['packets'][entry['case'],tuple(entry['range']),'initial_indices']['fields']
        dtype=lambda name:getattr(torch,fields[name]['meta']['dtype'].split('.')[-1])
        starts=entry['indices']['query_start_loc'] if starts is None else starts
        slots=entry['private_cache_indices'] if slots is None else slots
        mask=entry['indices']['has_initial_state'] if len(slots)>1 else [entry['indices']['has_initial_state'][entry['target']['peer']]]
        # Exact saved dtypes and query values, with explicitly mapped slots.
        return (torch.tensor(starts,device='cuda:0',dtype=dtype('query_start_loc')),
                torch.tensor(slots,device='cuda:0',dtype=dtype('mamba_cache_indices')),
                torch.tensor(mask,device='cuda:0',dtype=dtype('has_initial_state')))
    try:
        for entry in inputs.values():
            slots=entry['private_cache_indices'];starts=entry['indices']['query_start_loc'];lengths=[p['extend'] for p in entry['context']['peers']]
            raw=tensor(torch,entry['operands']['qkv']);forget=tensor(torch,entry['operands']['forget']);beta=tensor(torch,entry['operands']['beta'])
            captured_conv=tensor(torch,entry['captured_conv'])
            for repetition in range(2):
                with progress.stage('packed-invocation',case=entry['case'],range=entry['range'],repetition=repetition):
                    query,idx,mask=indices(entry)
                    backing,histories,hreceipt=packed_native_pool(torch,entry['initial'],'history',slots)
                    conv,conv_arguments=packed_native_conv(torch,conv_fn,raw,histories,trained,query,idx,mask,lengths,deadline,check_memory)
                    save(conv)
                    for slot in slots:save(histories[slot:slot+1])
                    packed_native_canary(backing,histories,slots,'history');del conv,backing,histories
                    backing,states,sreceipt=packed_native_pool(torch,entry['initial'],'state',slots)
                    core,arguments=packed_native_core(torch,kernel,kda_module,captured_conv,forget,beta,states,trained,query,idx,starts,
                        report['fusion_dispatch'],meta(entry,repetition,'core'),deadline,check_memory)
                    save(core)
                    for slot in slots:save(states[slot:slot+1])
                    packed_native_canary(backing,states,slots,'state')
                    report['arguments'].append(dict(**meta(entry,repetition,'core'),history_pool=hreceipt,state_pool=sreceipt,
                        QKV=arguments,convolution=conv_arguments,original_gpu_indices=entry['indices'],
                        private_slot_mapping=entry['slot_mapping'],canaries='UNCHANGED'))
                    report['memory'].append(check_budget(deadline,check_memory));persist(report)
                    del core,backing,states,query,idx,mask
            del raw,forget,beta,captured_conv
        ordered=list(inputs.values())
        for phase,cohort,entries in (('A','A-concat-own-initial',ordered[:2]),('B','B-whole-own-initial',ordered[2:])):
            entry=entries[0];peer=entry['target']['peer'];seeds={name+'_0':entry['initial'][name+'_'+str(peer)] for name in ('state','history')}
            operands={}
            for name in ('qkv','forget','beta'):
                parts=[tensor(torch,e['operands'][name]).narrow(0,e['target']['row_start'],e['target']['extend']).clone() for e in entries]
                operands[name]=torch.cat(parts,dim=0);need(operands[name].shape[0]==797,'PACKED_IDENTICAL_TARGET_797')
            for repetition in range(2):
                for lane,cuts in (('whole',(0,797)),('split',(0,256,797))):
                    with progress.stage('packed-identical-target',cohort=cohort,repetition=repetition,lane=lane):
                        hb,histories,hreceipt=packed_native_pool(torch,seeds,'history',[1])
                        sb,states,sreceipt=packed_native_pool(torch,seeds,'state',[1]);conv_parts=[];core_parts=[];call_arguments=[];conv_arguments=[];carry=None
                        for a,b in zip(cuts,cuts[1:]):
                            starts=[0,b-a];query,idx,mask=indices(entry,starts,[1])
                            if carry is not None:
                                need(raw_tensor(torch,states[1:2])==raw_tensor(torch,carry[0])
                                     and raw_tensor(torch,histories[1:2])==raw_tensor(torch,carry[1]),'PACKED_ACTUAL_SPLIT_CARRY_READBACK')
                            conv,conv_arg=packed_native_conv(torch,conv_fn,operands['qkv'].narrow(0,a,b-a),histories,trained,query,idx,mask,[b-a],deadline,check_memory)
                            core,arguments=packed_native_core(torch,kernel,kda_module,conv,operands['forget'].narrow(0,a,b-a),
                                operands['beta'].narrow(0,a,b-a),states,trained,query,idx,starts,report['fusion_dispatch'],
                                dict(**meta(entry,repetition,lane,'identical_target',cohort),segment=[a,b]),deadline,check_memory)
                            conv_parts.append(conv.clone().cpu());core_parts.append(core.clone().cpu());call_arguments.append(arguments);conv_arguments.append(conv_arg)
                            if lane=='split' and a==0:carry=(states[1:2].clone().cpu(),histories[1:2].clone().cpu())
                            del conv,core,query,idx,mask
                        values=dict(conv_output=torch.cat(conv_parts,dim=0),core_output=torch.cat(core_parts,dim=1),
                                    final_state=states[1:2].clone().cpu(),final_history=histories[1:2].clone().cpu())
                        if carry is not None:values.update(carry_state=carry[0],carry_history=carry[1])
                        for value in values.values():save(value)
                        packed_native_canary(hb,histories,[1],'history');packed_native_canary(sb,states,[1],'state')
                        report['arguments'].append(dict(**meta(entry,repetition,lane,'identical_target',cohort),
                            history_pool=hreceipt,state_pool=sreceipt,QKV=call_arguments,convolution=conv_arguments,segment_ranges=list(zip(cuts,cuts[1:])),
                            carry_uses_same_pools=lane=='split',carry_source='Actual first split final state/history' if carry else None,canaries='UNCHANGED'))
                        report['memory'].append(check_budget(deadline,check_memory));persist(report)
                        del hb,histories,sb,states,values,conv_parts,core_parts,carry
            del operands,seeds
        need(cursor==len(specs) and len(writer.inventory)==len(specs)
             and writer.offset==sum(s['bytes'] for s in specs) and len(report['fusion_dispatch'])==18
             and len(report['arguments'])==14,'PACKED_NATIVE_COMPLETE_COUNTS')
        report.update(status=PACKED_COMPLETE_STATUS,snapshots=writer.receipt());persist(report);return report
    except BaseException as error:
        report.update(status='FAILED_PACKED_REPLAY_WITH_PARTIAL_EVIDENCE',error_type=type(error).__name__,snapshots=writer.receipt())
        persist(report);raise


def independent_qkv(mixed):
    """Split views are cloned separately; Extend stores its output in V."""
    return tuple(x.clone().unflatten(-1,(16,128)).unsqueeze(0) for x in mixed.split(2048,dim=-1))


@contextlib.contextmanager
def observe_fusion(module,records):
    """Record and check actual host dispatch; forward every object unchanged."""
    original=module.chunk_kda_fwd_intra
    def dispatch(*args,**kwargs):
        need(not args and kwargs['safe_gate'] is True and kwargs['chunk_size']==64,'NATIVE_SAFE_GATE_CONTRACT')
        q=kwargs['q'];chunks=kwargs['chunk_indices'].shape[0]
        need(q.shape==(1,253,16,128) and chunks==4,'ISOLATED_253_SUFFIX_GEOMETRY')
        need(kwargs['fuse_diagonal'] is True and kwargs['fuse_recompute'] is True,'NATIVE_SMALL_GRID_SELECTOR')
        records.append(dict(tokens=253,chunks=4,heads=16,B=1,fuse_diagonal=True,fuse_recompute=True,
                            scope='Actual Python dispatch arguments, not a measured GPU execution count'))
        return original(**kwargs)
    module.chunk_kda_fwd_intra=dispatch
    try:yield
    finally:module.chunk_kda_fwd_intra=original


def raw_tensor(torch,value):
    return value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def metrics(torch,reference,candidate):
    """No tolerance PASS; full bits and finite-pair errors with explicit losses."""
    a=reference.detach().cpu().contiguous();b=candidate.detach().cpu().contiguous()
    need(a.shape==b.shape,'COMPARISON_SHAPE')
    ra,rb=raw_tensor(torch,a),raw_tensor(torch,b);same_dtype=a.dtype==b.dtype
    finite=torch.isfinite(a)&torch.isfinite(b);count=int(finite.sum())
    delta=b.double()[finite]-a.double()[finite];norm=a.double()[finite].square().sum()
    squared=delta.square().sum()
    zero_a=a==0;zero_b=b==0
    result=dict(shape=list(a.shape),reference_dtype=str(a.dtype),candidate_dtype=str(b.dtype),
        reference_sha256=sha(ra),candidate_sha256=sha(rb),bits_exact=same_dtype and ra==rb,
        bits_differing=None,reference_nan=int(torch.isnan(a).sum()),candidate_nan=int(torch.isnan(b).sum()),
        reference_positive_infinity=int(torch.isposinf(a).sum()),candidate_positive_infinity=int(torch.isposinf(b).sum()),
        reference_negative_infinity=int(torch.isneginf(a).sum()),candidate_negative_infinity=int(torch.isneginf(b).sum()),
        reference_negative_zero=int((zero_a&torch.signbit(a)).sum()),candidate_negative_zero=int((zero_b&torch.signbit(b)).sum()),
        reference_positive_zero=int((zero_a&~torch.signbit(a)).sum()),candidate_positive_zero=int((zero_b&~torch.signbit(b)).sum()),
        nan_position_differences=int((torch.isnan(a)^torch.isnan(b)).sum()),nan_payload_or_sign_differing=None,
        signed_zero_differences=int((zero_a&zero_b&(torch.signbit(a)^torch.signbit(b))).sum()),
        finite_pairs=count,finite_max_abs_delta=float(delta.abs().max()) if count else None,
        finite_rms_delta=float((squared/count).sqrt()) if count else None,
        finite_relative_l2_delta=float((squared/norm).sqrt()) if count and float(norm)>0 else (0. if count and not float(squared) else None),
        assessment='RAW_DIFFERENCES_REPORTED_WITHOUT_NUMERICAL_PASS')
    if same_dtype:
        itype={torch.bfloat16:torch.int16,torch.float32:torch.int32,torch.float64:torch.int64}[a.dtype]
        different=a.view(itype)!=b.view(itype);result['bits_differing']=int(different.sum())
        result['nan_payload_or_sign_differing']=int((different&torch.isnan(a)&torch.isnan(b)).sum())
    return result


def output_comparison(torch,reference,candidate):
    return dict(full=metrics(torch,reference,candidate),
                positions=[dict(position=1024+i,metrics=metrics(torch,reference[:,i],candidate[:,i])) for i in range(253)])


class SnapshotWriter:
    """Exclusive bounded raw snapshots, fsynced before later kernels can overwrite."""
    def __init__(self,path):
        self.path=Path(path);self.offset=0;self.inventory=[];self.digest=hashlib.sha256()
        need(not any(p.is_symlink() for p in (self.path,*self.path.parents)) and '..' not in self.path.parts,'SNAPSHOT_PATH')
        self.fd=os.open(self.path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    def save(self,torch,value,**metadata):
        raw=raw_tensor(torch,value);need(self.offset+len(raw)<=RAW_LIMIT,'RAW_SNAPSHOT_BOUND')
        remaining=memoryview(raw)
        while remaining:
            written=os.write(self.fd,remaining);need(written>0,'SNAPSHOT_WRITE');remaining=remaining[written:]
        record=dict(**metadata,offset=self.offset,bytes=len(raw),shape=list(value.shape),dtype=str(value.dtype),sha256=sha(raw))
        self.offset+=len(raw);self.digest.update(raw);self.inventory.append(record);os.fsync(self.fd)
        return record
    def receipt(self):return dict(file=self.path.name,bytes=self.offset,maximum_bytes=RAW_LIMIT,sha256=self.digest.hexdigest(),inventory=self.inventory)
    def close(self):os.close(self.fd)


def check_budget(deadline,check_memory):
    need(type(deadline) is float and time.monotonic()<deadline,'SHARED_REPLAY_DEADLINE')
    result=check_memory()
    keys=('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')
    need(all(type(result[k]) is int and 0<=result[k]<MEMORY_LIMIT for k in keys),'STRICT_ALLOCATED_RESERVED_MEMORY_BOUND')
    return result


def pool(torch,seed):
    """Layer-strided addressed row plus unaddressed layer/slot canaries."""
    backing=torch.full((3,3,16,128,128),17.,device='cuda:0',dtype=torch.float32)
    states=backing[:,1];states[1].copy_(seed[0]);return backing,states


def pool_canary(torch,backing,states):
    need(bool((backing[:,[0,2]]==17).all() and (states[[0,2]]==17).all()),'UNADDRESSED_STATE_CANARY')


def conv_lane(torch,fn,update,inputs,trained,mode,deadline,check_memory):
    raw=inputs['raw'].clone().to('cuda:0');weights=trained['conv'].clone().to('cuda:0')
    backing=torch.full((3,3,3,6144),19.,device='cuda:0',dtype=torch.bfloat16)
    histories=backing[:,1];histories[1].copy_(inputs['history'][0]);idx=torch.tensor([1],device='cuda:0',dtype=torch.int32)
    if mode=='whole':
        result=fn(raw.transpose(0,1),weights,None,conv_states=histories.transpose(-1,-2),
                  query_start_loc=torch.tensor([0,253],device='cuda:0',dtype=torch.int32),seq_lens_cpu=[253],
                  cache_indices=idx,has_initial_state=torch.tensor([True],device='cuda:0'),activation='silu',validate_data=True).transpose(0,1).clone().cpu()
    else:
        need(mode=='update','CONV_LANE');outputs=[]
        for i in range(253):
            check_budget(deadline,check_memory)
            out=update(raw[i:i+1].clone(),histories.transpose(-1,-2),weights,
                       conv_state_indices=idx,intermediate_state_indices=idx,activation='silu',validate_data=True)
            outputs.append(out.clone().cpu())
        result=torch.cat(outputs,dim=0)
    history=histories[1:2].clone().cpu()
    need(bool((backing[:,[0,2]]==19).all() and (histories[[0,2]]==19).all()),'UNADDRESSED_CONV_CANARY')
    return dict(output=result,history=history)


def fp64_lane(torch,inputs,state,trained,deadline):
    ref=reference();current=state[0].clone().double();outputs=[];prefixes={}
    q,k,v=independent_qkv(inputs['conv'].clone())
    for i in range(253):
        need(time.monotonic()<deadline,'SHARED_REPLAY_DEADLINE')
        current,out=ref.reference_step(torch,current,q[0,i].clone(),k[0,i].clone(),v[0,i].clone(),
             inputs['a'][0,i].reshape(16,128).clone(),inputs['beta'][0,i].clone(),trained['A_log'].clone(),trained['dt_bias'].clone())
        outputs.append(out.clone())
        if i+1 in PREFIXES:prefixes[i+1]=current.unsqueeze(0).clone()
    return dict(output=torch.stack(outputs).unsqueeze(0),state=current.unsqueeze(0).clone(),prefixes=prefixes)


def recurrent_lane(torch,kernel,inputs,state,trained,mode,deadline,check_memory):
    # Separate clones after split make q/k/v independently owned allocations.
    q,k,v=independent_qkv(inputs['conv'].clone().to('cuda:0'))
    a=inputs['a'].clone().to('cuda:0').unflatten(-1,(16,128));beta=inputs['beta'].clone().to('cuda:0')
    alog=trained['A_log'].clone().to('cuda:0');bias=trained['dt_bias'].clone().to('cuda:0')
    backing,states=pool(torch,state.clone().to('cuda:0'))
    idx=torch.tensor([1],device='cuda:0',dtype=torch.int32);prefixes={}
    pointers=[q.data_ptr(),k.data_ptr(),v.data_ptr()];need(len(set(pointers))==3,'INDEPENDENT_QKV_POINTERS')
    before=[sha(raw_tensor(torch,t)) for t in (q,k,v)]
    if mode=='extend':
        check_budget(deadline,check_memory)
        out,h=kernel.extend(q,k,v,a,beta,ssm_states=states,cache_indices=idx,
                           query_start_loc=torch.tensor([0,253],device='cuda:0',dtype=torch.int32),
                           A_log=alog,dt_bias=bias,lower_bound=-5.,beta_is_raw=True,return_intermediate_states=True)
        # h is chunk-intermediate state; never relabel it as final pool state.
        result=out.clone().cpu();hmeta=dict(shape=list(h.shape),dtype=str(h.dtype),sha256=sha(raw_tensor(torch,h)))
        del h
    else:
        need(mode=='generic','RECURRENT_LANE');outputs=[]
        for i in range(253):
            check_budget(deadline,check_memory)
            out=kernel.decode(q[:,i:i+1].clone(),k[:,i:i+1].clone(),v[:,i:i+1].clone(),
                              a[:,i:i+1].clone(),beta[:,i:i+1].clone(),A_log=alog,dt_bias=bias,
                              ssm_states=states,cache_indices=idx,
                              query_start_loc=torch.tensor([0,1],device='cuda:0',dtype=torch.int32),lower_bound=-5.)
            outputs.append(out.clone().cpu())
            if i+1 in PREFIXES:prefixes[i+1]=states[1:2].clone().cpu()
        result=torch.cat(outputs,dim=1);hmeta=None
    final=states[1:2].clone().cpu();pool_canary(torch,backing,states)
    after=[sha(raw_tensor(torch,t)) for t in (q,k,v)]
    return dict(output=result,state=final,prefixes=prefixes,
                argument_receipt=dict(QKV_pointers=pointers,independently_allocated=True,input_QKV_before=before,input_QKV_after=after,
                    intermediate_state=hmeta,lower_bound=-5.,raw_beta=True,scale=128**-.5,uses_qk_l2norm=True,
                    state_slot=1,state_pool_shape=list(states.shape),state_pool_stride=list(states.stride()),canaries='UNCHANGED'))


def native_cases(torch,kernel,kda_module,conv_fn,conv_update,reader,rank_data,capture_plan,trained_raw,
                 progress,report,persist,writer,check_memory,deadline):
    """For the later bound existing owned helper; this module never starts it."""
    plan=source_plan();require_bindings(plan)
    verify_sources(plan,Path(plan['bindings']['execution_runtime'])/'lib/python3.13/site-packages/sglang')
    need(reader.analyze_rank(rank_data,capture_plan)['lifecycle_joins_exact'],'CAPTURE_REQUIRED_JOINS')
    expected=parameter_bytes(plan,rank_data['rank'])
    need(trained_raw==expected,'EXACT_REAL_TRAINED_PARAMETER_BYTES')
    tile={k:int(os.environ.get(k,v)) for k,v in plan['source_selectors']['chunk_h_tile_defaults'].items()}
    need(tile==plan['source_selectors']['chunk_h_tile_defaults'],'UNCHANGED_NATIVE_CHUNK_H_TILE')
    inputs=immutable_inputs(torch,rank_data);trained=load_trained(torch,trained_raw)
    report.update(schema=SCHEMA,status='RUNNING_NUMERICAL_DIAGNOSTIC',rank=rank_data['rank'],
        capture_identity=rank_data['identity'],capture_summary=rank_data['summary'],cohorts=cohorts(),
        matched_conv=[],recurrence=[],fusion_dispatch=[],memory=[],
        model_loaded_parameter_identity='UNOBSERVED',model_quality='UNASSESSED',causal_attribution='UNASSIGNED',timing='NOT_COLLECTED',
        original_packed_grid='Only observed peer metadata is available; other peers QKV/state are not captured',
        reference='Exact reviewed CPU FP64 direct delta recurrence, state[V,K]; no chunk solve')
    report['effective_tile_environment']=tile
    persist(report)
    for name in TARGETS:
        previous=None
        for repetition in range(2):
            with progress.stage('conv-suffix',case=name,repetition=repetition):
                current={};snapshots={}
                for mode in ('whole','update'):
                    current[mode]=conv_lane(torch,conv_fn,conv_update,inputs[name],trained,mode,deadline,check_memory)
                    snapshots[mode]={field:writer.save(torch,value,rank=rank_data['rank'],case=name,repetition=repetition,lane='conv-'+mode,field=field)
                                     for field,value in current[mode].items()}
                    report['snapshots']=writer.receipt();persist(report)
                row=dict(case=name,repetition=repetition,snapshots=snapshots,
                    whole_vs_captured=metrics(torch,inputs[name]['conv'],current['whole']['output']),
                    update_vs_captured=metrics(torch,inputs[name]['conv'],current['update']['output']),
                    whole_vs_update={f:metrics(torch,current['whole'][f],current['update'][f]) for f in ('output','history')},
                    final_history_vs_exact_raw_window={mode:metrics(torch,inputs[name]['raw'][-3:].unsqueeze(0),values['history']) for mode,values in current.items()})
                if previous:row['repeats']={mode:{f:metrics(torch,previous[mode][f],current[mode][f]) for f in ('output','history')} for mode in current}
                report['matched_conv'].append(row);report['snapshots']=writer.receipt();persist(report);previous=current
                report['memory'].append(check_budget(deadline,check_memory))
    comparisons={}
    for cohort in cohorts():
        operand=inputs[cohort['operands']];state=inputs[cohort['state']]['state'];previous=None
        check_budget(deadline,check_memory)
        with progress.stage('FP64-reference',cohort=cohort['label']):ref=fp64_lane(torch,operand,state,trained,deadline)
        reference_snapshots={f:writer.save(torch,ref[f],rank=rank_data['rank'],cohort=cohort['label'],lane='CPU_FP64',field=f) for f in ('output','state')}
        report.setdefault('reference_snapshots',[]).append(dict(cohort=cohort['label'],snapshots=reference_snapshots))
        comparisons[cohort['label']]={'CPU_FP64':{f:ref[f].clone() for f in ('output','state')}}
        report['snapshots']=writer.receipt();persist(report)
        for repetition in range(2):
            order=('extend','generic') if repetition==0 else ('generic','extend');current={};snapshots={}
            for mode in order:
                with progress.stage('recurrent-suffix',cohort=cohort['label'],repetition=repetition,lane=mode):
                    with observe_fusion(kda_module,report['fusion_dispatch']):
                        current[mode]=recurrent_lane(torch,kernel,operand,state,trained,mode,deadline,check_memory)
                    snapshots[mode]={f:writer.save(torch,current[mode][f],rank=rank_data['rank'],cohort=cohort['label'],repetition=repetition,lane=mode,field=f) for f in ('output','state')}
                    report['snapshots']=writer.receipt();persist(report)
            row=dict(cohort=cohort,repetition=repetition,order=list(order),snapshots=snapshots,
                     arguments={m:current[m]['argument_receipt'] for m in current},
                     extend_vs_generic={f:metrics(torch,current['extend'][f],current['generic'][f]) for f in ('output','state')},
                     outputs_vs_FP64={m:output_comparison(torch,ref['output'],current[m]['output']) for m in current},
                     states_vs_FP64={m:metrics(torch,ref['state'],current[m]['state']) for m in current},
                     generic_prefix_states_vs_FP64={str(p):metrics(torch,ref['prefixes'][p],current['generic']['prefixes'][p]) for p in PREFIXES})
            if cohort['operands']==cohort['state']:
                row['output_vs_captured_core']={m:output_comparison(torch,operand['core'],current[m]['output']) for m in current}
            if previous:row['repeats']={m:{f:metrics(torch,previous[m][f],current[m][f]) for f in ('output','state')} for m in current}
            report['recurrence'].append(row);report['snapshots']=writer.receipt();report['memory'].append(check_budget(deadline,check_memory));persist(report)
            if repetition==0:
                comparisons[cohort['label']].update({mode:{f:current[mode][f].clone() for f in ('output','state')} for mode in current})
            previous=current
        # Per-cohort CPU/GPU result lifetimes end here, not after all cases.
        del ref,previous,current
    report['cross_cohort_effects']=[]
    for left,right in contrasts():
        check_budget(deadline,check_memory)
        report['cross_cohort_effects'].append(dict(reference_cohort=left,candidate_cohort=right,
            first_repetition_only=True,fields={mode:{f:metrics(torch,comparisons[left][mode][f],comparisons[right][mode][f])
                for f in ('output','state')} for mode in ('extend','generic','CPU_FP64')}))
    need(len(report['matched_conv'])==8 and len(report['recurrence'])==12 and len(report['fusion_dispatch'])==12
         and len(writer.inventory)==92 and writer.offset==137822208 and len(report['cross_cohort_effects'])==10,'FIXED_REPLAY_COUNTS')
    report.update(status='COMPLETE_DIAGNOSTIC_COLLECTION_WITHOUT_NUMERICAL_PASS',snapshots=writer.receipt())
    persist(report);return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.parse_args()
    print(json.dumps(dict(status='LOCAL_SOURCE_ONLY_UNBOUND',schema=SCHEMA,bindings=source_plan()['bindings'],
                         numerical_pass=False,native_or_network_or_lease_actions=False)))


if __name__=='__main__':main()
