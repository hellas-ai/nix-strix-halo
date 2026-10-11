#!/usr/bin/env python3
"""CPU-only binding and raw replay archive checks; no execution authority."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import struct

SCHEMA='GLM53_KDA_BOUNDARY_REPLAY_OWNED_PLAN_V1'
BOUNDS=dict(fixture_seconds=600,guardian_seconds=630,parent_seconds=660,
            max_allocated_bytes_exclusive=1<<30,max_reserved_bytes_exclusive=1<<30)
RAW_BYTES=137822208
RAW_TOTAL=4*RAW_BYTES
JSON_LIMIT=32*1024**2
HOSTS=('strix-3','strix-4','strix-2','strix-1')
BINDINGS={'completed_capture','runtime','native_provider','trained_parameters','root_completion_reference'}


def need(value,code):
    if not value:raise ValueError(code)


def plain(path):
    p=Path(path)
    need('..' not in p.parts and not any(a.is_symlink() for a in (p,*p.parents)),'PLAIN_PATH_REQUIRED')
    return p.resolve()


def sha(path):
    d=hashlib.sha256()
    with plain(path).open('rb') as f:
        for raw in iter(lambda:f.read(1024**2),b''):d.update(raw)
    return d.hexdigest()


def pin(value):return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def local(root,relative):
    need(isinstance(relative,str) and relative and not Path(relative).is_absolute(),'PRIVATE_RELATIVE_PATH')
    p=plain(Path(root)/relative);need(p.is_relative_to(plain(root)),'PRIVATE_PATH_CONFINEMENT');return p


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,plain(path))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def json_ref(root,ref,limit=JSON_LIMIT):
    need(set(ref)=={'path','sha256','original_path'} and pin(ref['sha256'])
         and isinstance(ref['original_path'],str) and Path(ref['original_path']).is_absolute(),'PRIVATE_REFERENCE_SCHEMA')
    p=local(root,ref['path']);need(0<p.stat().st_size<=limit and sha(p)==ref['sha256'],'REFERENCE_HASH_AND_BOUND')
    return json.loads(p.read_bytes())


def validate_closed(values,refs):
    """Authenticate the supplied root's completed-session evidence, not permission."""
    packet,closure,terminal=(values[k] for k in ('packet','closure','terminal'))
    checks=packet['checks'];original=packet['original_results']
    need(packet['schema']=='GLM53_KDA_CACHE_BOUNDARY_ROOT_ACTUAL_V1'
         and packet['status']=='PASS_INDEPENDENT_CAPTURE_AND_RESTORATION_AUDIT'
         and type(packet['actual_tool_session']) is int and packet['actual_tool_session']==74830
         and type(packet['actual_tool_exit']) is int and packet['actual_tool_exit']==0
         and isinstance(checks,dict) and checks and all(v is True for v in checks.values()),'ROOT_COMPLETED_CAPTURE_REQUIRED')
    need(closure['schema']=='GLM53_KDA_BOUNDARY_ROOT_INDEPENDENT_CLOSURE_V1'
         and closure['status']==packet['status'] and closure['checks']==checks
         and closure['actual_tool_session']==74830 and type(closure['actual_exit_code']) is int
         and closure['actual_exit_code']==0 and closure['original_results']==original,'INDEPENDENT_CLOSURE_MATCH')
    need(original['outer']['status']=='COMPLETE_LAYER_INPUT_CAPTURE' and original['outer']['failures']==[]
         and type(original['parent']['exit']) is int and original['parent']['exit']==0
         and original['parent']['failures']==[] and original['parent']['checks']
         and all(v is True for v in original['parent']['checks'].values()),'ORIGINAL_CAPTURE_AND_RESTORATION_SUCCESS')
    need(type(terminal['actual_tool_session']) is int and terminal['actual_tool_session']==74830
         and type(terminal['exit_code']) is int and terminal['exit_code']==0
         and json.loads(terminal['output'])==original['outer'],'ROOT_OBSERVED_ACTUAL_TERMINAL')
    same=lambda actual,ref:actual==dict(path=ref['original_path'],sha256=ref['sha256'])
    need(same(packet['closure'],refs['closure']) and same(packet['actual_terminal'],refs['terminal'])
         and same(closure['actual_terminal'],refs['terminal']) and same(closure['actual_chunks'],refs['chunks'])
         and same(packet['bound_manifest'],refs['bound_manifest'])
         and same(packet['capture_plan'],refs['capture_plan']),'CLOSED_REFERENCE_BINDING')
    evidence=closure['evidence_file_sha256']
    need(packet['evidence_file_sha256']==evidence and isinstance(evidence,dict) and evidence
         and all(isinstance(p,str) and Path(p).is_absolute() and pin(s) for p,s in evidence.items()),'CLOSED_EVIDENCE_INVENTORY')
    for name in ('bound_manifest','capture_plan','identities','reader_report'):
        ref=refs[name];need(evidence.get(ref['original_path'])==ref['sha256'],'CLOSED_SELECTED_INPUT_PIN')
    report=values['reader_report']
    need(report['schema']=='GLM53_KDA_CACHE_BOUNDARY_SAVED_ANALYSIS_V1'
         and report['status']=='COMPLETE_TYPED_COLLECTION_AND_EXACT_REQUIRED_JOINS'
         and report['collection_complete'] is True and report['required_lifecycle_joins_exact'] is True
         and len(report['ranks'])==4 and [r['rank'] for r in report['ranks']]==list(range(4))
         and all(r['lifecycle_join_count']==26 and r['lifecycle_joins_exact'] is True for r in report['ranks']),
         'COMPLETE_104_REQUIRED_CAPTURE_JOINS')
    return True


def capture_environment_off():
    names=('SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN','SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN','SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN')
    need(all(not os.environ.get(name) for name in names),'REPLAY_CAPTURE_ENVIRONMENT_MUST_BE_OFF')
    return True


def verify(root,plan,*,inputs=True):
    capture_environment_off()
    root=plain(root)
    need(plan['schema']==SCHEMA and plan['bounds']==BOUNDS,'OWNED_FIXED_BOUNDS')
    bindings=plan['bindings']
    need(set(bindings)==BINDINGS and all(v is not None for v in bindings.values()),'UNBOUND_BEFORE_OUTPUT_NATIVE_OR_LEASE')
    runtime=bindings['runtime']
    need(isinstance(runtime,str) and runtime.startswith('/nix/store/') and plan['runtime']==runtime,'EXACT_RUNTIME_BINDING')
    manifest=json.loads((root/'manifest.json').read_bytes())
    need(manifest['schema']=='GLM53_KDA_BOUNDARY_REPLAY_PRIVATE_MANIFEST_V1' and manifest['files'],'ACTUAL_PRIVATE_MANIFEST')
    for name,p in manifest['files'].items():need(pin(p) and sha(local(root,name))==p,'MANIFEST_ASSET_CHANGED')
    files=plan['files'];need(isinstance(files,dict) and files and all(pin(p) for p in files.values()),'PRIVATE_ASSET_INVENTORY')
    for name,p in files.items():need(sha(local(root,name))==p,'PRIVATE_ASSET_CHANGED')
    need(sha(root/'remote-helper.py')==plan['remote_helper_sha256'],'HELPER_PIN')
    provider=json_ref(root,bindings['native_provider'])
    need(provider['schema']=='GLM53_MOE_NATIVE_ENVIRONMENT_V1' and provider['architecture']=='gfx1151'
         and set(provider['modules'])=={'torch','triton'},'EXISTING_NATIVE_PROVIDER_SCHEMA')
    for ref in [provider['python'],*provider['modules'].values(),plan['HIP_library']]:
        need(set(ref)=={'path','sha256'} and Path(ref['path']).is_absolute() and pin(ref['sha256'])
             and sha(ref['path'])==ref['sha256'],'NATIVE_PROVIDER_FILE_PIN')
    need(plan['runtime_entry']['path']==runtime+'/bin/sglang-python' and pin(plan['runtime_entry']['sha256'])
         and sha(plan['runtime_entry']['path'])==plan['runtime_entry']['sha256'],'RUNTIME_WRAPPER_PIN')
    component=load(root/'component/component.py','kda_owned_replay_component')
    replay=component.source_plan();component.require_bindings(replay)
    component.verify_sources(replay,Path(runtime)/'lib/python3.13/site-packages/sglang')
    need(replay['bindings']['execution_runtime']==runtime and replay['bindings']['native_provider']==bindings['native_provider']
         and replay['bindings']['trained_parameters']==bindings['trained_parameters'],'COMPONENT_BINDINGS_MATCH')
    refs=bindings['completed_capture'];expected={'packet','closure','terminal','chunks','bound_manifest','capture_plan','identities','reader_report'}
    need(set(refs)==expected,'COMPLETED_CAPTURE_REFS')
    values={name:json_ref(root,ref) for name,ref in refs.items()};validate_closed(values,refs)
    need(bindings['root_completion_reference']==refs['packet'],'ROOT_PACKET_BINDING_MATCH')
    trained=bindings['trained_parameters'];need(set(trained)=={'records','source_binding'} and len(trained['records'])==20,'ALL_TRAINED_SHARDS_REQUIRED')
    need(trained['source_binding']==replay['parameter_source'],'EXACT_CHECKPOINT_MAPPING_BINDING')
    raw_parameters={i:{} for i in range(4)}
    source_records=replay['parameter_source']['records']
    for stored,original in zip(trained['records'],source_records,strict=True):
        need(set(stored)=={'rank','suffix','path','bytes','sha256'} and stored['rank']==original['rank']
             and stored['suffix']==original['suffix'] and type(stored['bytes']) is int
             and stored['bytes']==original['selected_bytes'] and stored['sha256']==original['selected_sha256'],'TRAINED_SELECTED_BYTE_BINDING')
        p=local(root,stored['path']);raw=p.read_bytes()
        need(len(raw)==stored['bytes'] and sha(p)==stored['sha256'],'TRAINED_BYTES_CHANGED')
        raw_parameters[stored['rank']][stored['suffix']]=raw
    for rank in range(4):
        need(component.parameter_bytes(replay,rank)==raw_parameters[rank],'ACTUAL_CHECKPOINT_BYTES_BEFORE_NATIVE_IMPORT')
    reader=load(root/'reader.py','kda_owned_saved_reader')
    if inputs:
        report=reader.assess(root/'capture',root/refs['capture_plan']['path'],refs['capture_plan']['sha256'],
                             root/refs['identities']['path'],refs['identities']['sha256'])
        need(report==values['reader_report'],'ACTUAL_SAVED_READER_REPORT_MATCH')
    need(plan['output']==dict(ranks=4,raw_bytes_per_rank=RAW_BYTES,raw_bytes_total=RAW_TOTAL,
                             snapshots_per_rank=92,report_max_bytes_per_rank=JSON_LIMIT), 'FIXED_OUTPUT_ENVELOPE')
    return component,reader,values,raw_parameters,provider


def snapshot_spec(component):
    rows=[]
    for case in component.TARGETS:
        for rep in range(2):
            for lane in ('conv-whole','conv-update'):
                for field,dtype,shape in [('output','torch.bfloat16',[253,6144]),('history','torch.bfloat16',[1,3,6144])]:
                    rows.append(dict(case=case,repetition=rep,lane=lane,field=field,dtype=dtype,shape=shape))
    for cohort in component.cohorts():
        for field,shape in [('output',[1,253,16,128]),('state',[1,16,128,128])]:
            rows.append(dict(cohort=cohort['label'],lane='CPU_FP64',field=field,dtype='torch.float64',shape=shape))
        for rep in range(2):
            for lane in (('extend','generic') if rep==0 else ('generic','extend')):
                for field,dtype,shape in [('output','torch.bfloat16',[1,253,16,128]),('state','torch.float32',[1,16,128,128])]:
                    rows.append(dict(cohort=cohort['label'],repetition=rep,lane=lane,field=field,dtype=dtype,shape=shape))
    need(len(rows)==92,'SOURCE_SNAPSHOT_COUNT');return rows


def validate_rank(directory,report,component,rank):
    """Complete raw bytes, source scope and canaries; numerical losses stay data."""
    directory=plain(directory);raw=directory/'replay.bin'
    need(report['schema']==component.SCHEMA and report['status']=='COMPLETE_DIAGNOSTIC_COLLECTION_WITHOUT_NUMERICAL_PASS'
         and type(report['rank']) is int and report['rank']==rank
         and report['model_loaded_parameter_identity']=='UNOBSERVED' and report['model_quality']=='UNASSESSED'
         and report['causal_attribution']=='UNASSIGNED' and report['timing']=='NOT_COLLECTED','REPLAY_NUMERICAL_SCOPE')
    receipt=report['snapshots'];need(receipt['file']=='replay.bin' and type(receipt['bytes']) is int and receipt['bytes']==RAW_BYTES
         and receipt['maximum_bytes']==component.RAW_LIMIT and raw.stat().st_size==RAW_BYTES
         and sha(raw)==receipt['sha256'],'RAW_REPLAY_HASH_AND_BOUND')
    offset=0;specs=snapshot_spec(component)
    with raw.open('rb') as f:
        for record,expected in zip(receipt['inventory'],specs,strict=True):
            need({k:record.get(k) for k in expected}==expected and type(record['rank']) is int and record['rank']==rank
                 and isinstance(record['shape'],list) and all(type(v) is int for v in record['shape'])
                 and ('repetition' not in expected or type(record['repetition']) is int),
                 'RAW_SEMANTIC_ORDER')
            size=math.prod(expected['shape'])*{'torch.bfloat16':2,'torch.float32':4,'torch.float64':8}[expected['dtype']]
            need(type(record['offset']) is int and record['offset']==offset and type(record['bytes']) is int and record['bytes']==size,
                 'RAW_CONTIGUOUS_EXTENT')
            value=f.read(size);need(len(value)==size and hashlib.sha256(value).hexdigest()==record['sha256'],'RAW_SNAPSHOT_HASH')
            offset+=size
        need(not f.read(1) and offset==RAW_BYTES,'RAW_NO_TRAILING_BYTES')
    need(len(report['matched_conv'])==8 and len(report['recurrence'])==12 and len(report['fusion_dispatch'])==12
         and len(report['reference_snapshots'])==6 and len(report['cross_cohort_effects'])==10,'COMPLETE_REPLAY_COUNTS')
    need(all(type(r['repetition']) is int for r in report['matched_conv']+report['recurrence'])
         and [(r['case'],r['repetition']) for r in report['matched_conv']]==[(c,r) for c in component.TARGETS for r in range(2)]
         and [(r['cohort'],r['repetition']) for r in report['recurrence']]==[(c,r) for c in component.cohorts() for r in range(2)],'COMPLETE_REPLAY_COHORT_ORDER')
    flat=[]
    for row in report['matched_conv']:
        for lane in ('whole','update'):
            flat.extend(row['snapshots'][lane][f] for f in ('output','history'))
    recurrent={(r['cohort']['label'],r['repetition']):r for r in report['recurrence']}
    refs={r['cohort']:r for r in report['reference_snapshots']}
    need(len(refs)==6 and len(recurrent)==12,'UNIQUE_REFERENCE_AND_RECURRENT_ROWS')
    for cohort in component.cohorts():
        name=cohort['label'];flat.extend(refs[name]['snapshots'][f] for f in ('output','state'))
        for repetition in range(2):
            row=recurrent[name,repetition];order=['extend','generic'] if repetition==0 else ['generic','extend']
            need(row['order']==order and set(row['arguments'])==set(order),'BALANCED_LANE_ORDER')
            for lane in order:
                args=row['arguments'][lane];pointers=args['QKV_pointers']
                need(len(pointers)==3 and all(type(p) is int and p>0 for p in pointers) and len(set(pointers))==3
                     and args['independently_allocated'] is True and args['canaries']=='UNCHANGED'
                     and type(args['state_slot']) is int and args['state_slot']==1 and args['lower_bound']==-5. and args['raw_beta'] is True
                     and args['uses_qk_l2norm'] is True and args['scale']==128**-.5,'INDEPENDENT_CLONES_STATE_CANARY')
                flat.extend(row['snapshots'][lane][f] for f in ('output','state'))
    need(flat==receipt['inventory'],'RAW_RECORD_REFERENCE_CLOSURE')
    need(len(report['memory'])==20,'SOURCE_MEMORY_CHECKPOINT_COUNT')
    for row in report['fusion_dispatch']:
        need(all(type(row[k]) is int for k in ('tokens','chunks','heads','B'))
             and all(type(row[k]) is bool for k in ('fuse_diagonal','fuse_recompute'))
             and row==dict(tokens=253,chunks=4,heads=16,B=1,fuse_diagonal=True,fuse_recompute=True,
                       scope='Actual Python dispatch arguments, not a measured GPU execution count'),'SOURCE_FUSION_ARGUMENTS')
    for memory in report['memory']:
        need(all(type(memory[k]) is int and 0<=memory[k]<1<<30 for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')),
             'ACTUAL_MEMORY_GATE')
    return dict(rank=rank,status='COMPLETE_RAW_COLLECTION_WITHOUT_NUMERICAL_PASS',snapshots=92,bytes=RAW_BYTES,sha256=receipt['sha256'])


def validate_output(root,component,plan,*,provider,reader_report):
    root=plain(root);report=json.loads((root/'gpu.json').read_bytes())
    need(len(report['ranks'])==4 and report['schema']=='GLM53_KDA_BOUNDARY_REPLAY_OWNED_REPORT_V1'
         and report['status']=='COMPLETE_FOUR_SHARD_DIAGNOSTIC_WITHOUT_NUMERICAL_PASS'
         and report['completed_ranks']==list(range(4)) and report['numerical_pass'] is False,'FOUR_COMPLETE_SHARDS')
    need(report['provider_environment']==provider,'EXPECTED_PROVIDER_REPORT_BINDING')
    hip={'path':str(Path(plan['HIP_library']['path']).resolve()),'sha256':plan['HIP_library']['sha256']}
    need(report['runtime']==plan['runtime'] and report['shared_fixture_seconds']==600
         and type(report['shared_fixture_seconds']) is int
         and report['capture_root_receipt_sha256']==plan['bindings']['completed_capture']['packet']['sha256']
         and report['loaded_HIP_before']==report['loaded_HIP_after']==[hip],'ACTUAL_REPLAY_RUNTIME_HIP_AND_CAPTURE_BINDING')
    for phase in ('memory_startup','memory_final'):
        need(all(type(report[phase][k]) is int and 0<=report[phase][k]<1<<30 for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')),'ACTUAL_REPLAY_MEMORY')
    rows=[]
    for rank in range(4):
        d=root/('rank-'+str(rank));p=d/'report.json';need(p.stat().st_size<=JSON_LIMIT,'RANK_REPORT_BOUND')
        value=json.loads(p.read_bytes());need(sha(p)==report['ranks'][rank]['report_sha256'],'RANK_REPORT_ROOT_BINDING')
        original=reader_report['ranks'][rank]
        need(value['capture_identity']==original['producer_identity'] and value['capture_summary']==original['summary'],'ORIGINAL_CAPTURE_RANK_INPUT_BINDING')
        rows.append(validate_rank(d,value,component,rank))
    need(report['ranks']==[dict(**r,report_sha256=sha(root/('rank-'+str(r['rank']))/'report.json')) for r in rows], 'FOUR_RAW_REPORT_BINDINGS')
    return rows
