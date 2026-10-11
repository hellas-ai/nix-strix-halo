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
PACKED_SCHEMA='GLM53_KDA_PACKED_BOUNDARY_REPLAY_OWNED_PLAN_V2'
PACKED_REPORT_SCHEMA='GLM53_KDA_PACKED_BOUNDARY_REPLAY_OWNED_REPORT_V2'
PACKED_RAW_LIMIT=256*1024**2
PACKED_BOUND_STATUS='ROOT_BOUND_SOURCE_INPUTS_ONLY_NATIVE_UNQUALIFIED'
BOUNDS=dict(fixture_seconds=600,guardian_seconds=630,parent_seconds=660,
            max_allocated_bytes_exclusive=1<<30,max_reserved_bytes_exclusive=1<<30)
RAW_BYTES=137822208
RAW_TOTAL=4*RAW_BYTES
JSON_LIMIT=32*1024**2
HOSTS=('strix-3','strix-4','strix-2','strix-1')
BINDINGS={'completed_capture','runtime','native_provider','trained_parameters','root_completion_reference'}
SERVING_PROVIDER_FILES=dict(configuration_before='original-serving-configuration-before.json',
    configuration_after='original-serving-configuration-after.json',mapper='original-serving-mapper.py',
    launcher_provenance='original-serving-launcher-provenance.json',expected_environment='original-serving-expected-environment.json')
SERVING_MAPPER_SHA='c425ae73f7d7ace735ed71707db4ac923d85009dc00c2cb476774ef7cad11382'
SERVING_MAPPING_SCOPE='Original source-pinned observation proves PM4 HIP/HSA presence, not an exclusive full mapping. Replay independently requires exclusive HIP/HSA mappings.'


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


def validate_closed(values,refs,*,packed=False):
    if packed:return validate_packed_closed(values,refs)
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


def prove_original_serving_provider(evidence,values,*,root=None):
    """Authenticate original mapped-provider presence through the closed packet."""
    need(isinstance(evidence,dict) and set(evidence)==set(SERVING_PROVIDER_FILES),'ORIGINAL_SERVING_EVIDENCE_KEYS')
    originals={};paths={}
    for name,record in evidence.items():
        fields={'path','sha256'} if root is None else {'path','sha256','original_path'}
        need(isinstance(record,dict) and set(record)==fields and pin(record['sha256']),'ORIGINAL_SERVING_EVIDENCE_REF')
        original=record['path'] if root is None else record['original_path']
        need(isinstance(original,str) and Path(original).is_absolute()
             and values['packet']['evidence_file_sha256'].get(original)==record['sha256'],'ORIGINAL_SERVING_CLOSED_EVIDENCE')
        p=plain(record['path']) if root is None else local(root,record['path'])
        need(p.is_file() and p.stat().st_size<=JSON_LIMIT and sha(p)==record['sha256'],'ORIGINAL_SERVING_EVIDENCE_PIN')
        originals[name]=Path(original);paths[name]=p
    base=Path(values['packet']['bound_manifest']['path']).parent
    for name,relative in [('mapper','src/lib/bench/glm53-numeric-control-arm.py'),('launcher_provenance','launcher-provenance.json'),('expected_environment','expected-env.json')]:
        need(originals[name]==base/relative and values['bound_manifest']['files'][relative]==evidence[name]['sha256'],'ORIGINAL_SERVING_MANIFEST_SOURCE')
    need(evidence['mapper']['sha256']==SERVING_MAPPER_SHA,'ORIGINAL_SERVING_REVIEWED_MAPPER')
    need(originals['configuration_before'].name=='configuration.json'
         and originals['configuration_after']==originals['configuration_before'].with_name('configuration-after.json'),'ORIGINAL_SERVING_CONFIGURATION_PATHS')
    configurations=[json.loads(paths[n].read_bytes()) for n in ('configuration_before','configuration_after')]
    need(configurations[0]==configurations[1],'ORIGINAL_SERVING_CONFIGURATION_STABLE')
    for configuration in configurations:
        need(set(configuration['nodes'])==set(HOSTS),'ORIGINAL_SERVING_FOUR_HOSTS')
        for row in configuration['nodes'].values():
            mapping=row['source_and_mapping']
            need(type(row['pid']) is int and row['pid']>0 and mapping['pm4']=='1'
                 and all(mapping[k] is True for k in ('private_execstart','frozen_guards_match','runtime_mapping_matches')),
                 'ORIGINAL_SERVING_OBSERVED_MAPPING_PRESENCE')
    expected=json.loads(paths['expected_environment'].read_bytes())
    need(expected['plain']['GLM_PM4']=='1','ORIGINAL_SERVING_PM4_ENABLED')
    provenance=json.loads(paths['launcher_provenance'].read_bytes());libraries={}
    for name,key in [('pm4_clr','HIP_library'),('pm4_rocr','HSA_library'),('bootstrap_source','bootstrap')]:
        record=provenance[name]
        need(set(record)=={'path','resolved_path','sha256'} and pin(record['sha256'])
             and record['path'].startswith('/nix/store/') and record['resolved_path'].startswith('/nix/store/'),
             'ORIGINAL_SERVING_PROVIDER_STORE_REF')
        p=plain(record['resolved_path'])
        need(Path(record['path']).resolve()==p and sha(p)==record['sha256'],'ORIGINAL_SERVING_PROVIDER_FILE_PIN')
        libraries[key]=dict(path=str(p),sha256=record['sha256'])
    bootstrap=Path(libraries['bootstrap']['path'])
    need(bootstrap.name=='sitecustomize.py' and str(bootstrap.parent)==provenance['bootstrap_directory'],'ORIGINAL_SERVING_BOOTSTRAP_DIRECTORY')
    launcher=provenance['launcher'];need(sha(launcher['resolved_path'])==launcher['sha256'],'ORIGINAL_SERVING_LAUNCHER_PIN')
    source=Path(launcher['resolved_path']).read_text()
    site=re.findall(r'^\s*export DS41_PM4_SITE=(/nix/store/\S+)$',source,re.MULTILINE)
    need(len(site)==1 and Path(site[0]).is_dir()
         and 'export DEBUG_HIP_GRAPH_PM4=1 DEBUG_HIP_GRAPH_PM4_UNQUALIFIED=0 DEBUG_HIP_GRAPH_PM4_SPLIT=1' in source,
         'ORIGINAL_SERVING_LAUNCHER_ENVIRONMENT')
    environment=dict(PYTHONPATH=str(bootstrap.parent),DS41_PM4_CLR=provenance['pm4_clr']['path'],
        DS41_PM4_ROCR=provenance['pm4_rocr']['path'],DS41_PM4_SITE=site[0],
        DEBUG_HIP_GRAPH_PM4='1',DEBUG_HIP_GRAPH_PM4_UNQUALIFIED='0',DEBUG_HIP_GRAPH_PM4_SPLIT='1')
    return dict(enabled=True,evidence=evidence,**libraries,launch_environment=environment,observation_scope=SERVING_MAPPING_SCOPE)


def serving_provider(root,plan,values=None):
    if 'original_serving_provider' not in plan:return None
    need(plan['schema']==PACKED_SCHEMA,'ORIGINAL_SERVING_PACKED_ONLY')
    marker=plan['original_serving_provider']
    need(isinstance(marker,dict) and set(marker)=={'enabled','evidence','bootstrap','HIP_library','HSA_library','launch_environment','observation_scope'}
         and marker['enabled'] is True,'ORIGINAL_SERVING_PROVIDER_MARKER')
    if values is None:
        values={name:json_ref(root,ref) for name,ref in plan['bindings']['completed_capture'].items()}
        validate_closed(values,plan['bindings']['completed_capture'],packed=True)
    need(marker==prove_original_serving_provider(marker['evidence'],values,root=root),'ORIGINAL_SERVING_PROVIDER_CONTRACT')
    need(plan['HIP_library']==marker['HIP_library'],'ORIGINAL_SERVING_EXPLICIT_HIP_BINDING')
    return marker


def serving_exec_environment(root,plan,ambient):
    marker=serving_provider(root,plan)
    if marker is None:return None
    environment=marker['launch_environment']
    need(all(name not in ambient or ambient[name]==value for name,value in environment.items())
         and not ambient.get('NIX_PYTHONPATH'),'ORIGINAL_SERVING_AMBIENT_BOOTSTRAP_CONFLICT')
    result=dict(ambient);result.update(environment);return result


def serving_report_expected(marker):
    return dict(bootstrap=marker['bootstrap'],launch_environment=marker['launch_environment'],
        mapped_libraries=dict(HIP=[marker['HIP_library']],HSA=[marker['HSA_library']]),observation_scope=SERVING_MAPPING_SCOPE)


def verify(root,plan,*,inputs=True):
    if plan.get('schema')==PACKED_SCHEMA:return verify_packed(root,plan,inputs=inputs)
    need('original_serving_provider' not in plan,'ORIGINAL_SERVING_PACKED_ONLY')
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


def validate_rank(directory,report,component,rank,*,packed_spec=None,rank_data=None,capture_plan=None,reader=None):
    if packed_spec is not None:
        return validate_packed_rank(directory,report,component,rank,packed_spec=packed_spec,rank_data=rank_data,capture_plan=capture_plan,reader=reader)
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
    if plan.get('schema')==PACKED_SCHEMA:
        return validate_packed_output(root,component,plan,provider=provider,reader_report=reader_report)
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


def verify_packed(root,plan,*,inputs=True):
    capture_environment_off()
    root=plain(root)
    need(plan['schema']==PACKED_SCHEMA and plan['bounds']==BOUNDS,'OWNED_FIXED_BOUNDS')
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
    values={name:json_ref(root,ref) for name,ref in refs.items()};validate_closed(values,refs,packed=True)
    serving_provider(root,plan,values)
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
    specs,output=packed_bound_specs(component,reader,values,root)
    need(plan['packed_replay']==dict(capture_schema='GLM53_KDA_CACHE_BOUNDARY_PLAN_V2',per_rank=specs)
         and plan['output']==output,'PACKED_DYNAMIC_OUTPUT_ENVELOPE')
    return component,reader,values,raw_parameters,provider



def validate_packed_closed(values,refs):
    """The new completed capture has a retained numerical exit 1, not PASS."""
    packet,closure,terminal,chunks=(values[k] for k in ('packet','closure','terminal','chunks'))
    expected_checks={
        'actual_completed_root_terminal_and_numeric_outcome','all_72_capture_packets_and_selected_state_chains',
        'all_four_C4_score_batches_and_688_positions','all_six_complete_traces_and_derived_IDs',
        'bound_sources_and_72_file_bundle','common_TP_packing_geometry','health_only_owned_cleanup_and_FD_close',
        'independent_final_production_exact42_stop_seven_zeros','independent_saved_reader_exact',
        'original_153_file_run_inventory','original_inherited_EX_source_and_supervisor_retention',
        'original_owned_cleanup_and_recorded_birth_absence','original_restore_boots_dropins_exact42_seven_zeros',
        'same_four_diagnostic_scheduler_and_producer_identities'}
    checks=packet['checks'];original=packet['original_results']
    need(packet['schema']=='GLM53_NSR2_KDA_PACKED_ROOT_ACTUAL_V1'
         and packet['status']=='COMPLETE_PACKED_CAPTURE_NUMERICAL_FAIL_RESTORATION_PASS'
         and type(packet['actual_tool_session']) is int and packet['actual_tool_session']==62592
         and type(packet['actual_tool_exit']) is int and packet['actual_tool_exit']==1
         and packet['numerical_pass'] is False and set(checks)==expected_checks
         and all(v is True for v in checks.values()),'PACKED_ROOT_CLOSED_CAPTURE_NUMERIC_FAIL_REQUIRED')
    need(closure['schema']=='GLM53_NSR2_KDA_PACKED_ROOT_CLOSURE_V1'
         and closure['status']==packet['status'] and closure['checks']==checks
         and type(closure['actual_tool_session']) is int and closure['actual_tool_session']==62592
         and type(closure['actual_exit_code']) is int and closure['actual_exit_code']==1
         and closure['original_results']==original,'PACKED_INDEPENDENT_CLOSURE_MATCH')
    outer,parent=original['outer'],original['parent']
    need(original['capture_collection_status']=='PASS' and original['numerical_status']=='FAIL_NORMAL_FORCED_BRIDGE'
         and parent['restored'] is True and parent['failure'] is None and parent['status']=='FAIL_NORMAL_FORCED_BRIDGE'
         and outer['outer_qualified'] is True and outer['qualified_control_status']==parent['status']
         and outer['failures']==[] and type(outer['inner_driver_exit']) is int and outer['inner_driver_exit']==1
         and type(outer['wrapper_exit']) is int and outer['wrapper_exit']==1
         and all(outer[k] is True for k in ('extra_owned_cleanup_zero','final_active_99_absent','same_four_boots_and_benign_dropins','strict_idle'))
         and outer['numeric_receipt']['valid_completed_control'] is True
         and outer['numeric_receipt']['restored'] is True
         and outer['numeric_receipt']['sampled_law_pass'] is False,'PACKED_ORIGINAL_RESTORED_NUMERIC_FAILURE')
    need(terminal['schema']=='GLM53_NSR2_KDA_PACKED_BRIDGE_ROOT_TERMINAL_V1'
         and terminal['caller_timed_out'] is False and type(terminal['exit']) is int and terminal['exit']==1
         and terminal['original_EX_description_retained_until_child_terminal'] is True
         and type(terminal['dedicated_outer_pid']) is int and terminal['dedicated_outer_pid']>0
         and type(terminal['wall_time']) in (int,float) and math.isfinite(terminal['wall_time']) and terminal['wall_time']>0,
         'PACKED_ACTUAL_TERMINAL_AND_RETAINED_EX')
    observation=chunks['actual_exit_observation']
    need(chunks['schema']=='GLM53_NSR2_KDA_PACKED_ROOT_TOOL_OBSERVATIONS_V1'
         and type(chunks['actual_tool_session']) is int and chunks['actual_tool_session']==62592
         and chunks['tool_terminal']==terminal and type(observation['exit_code']) is int and observation['exit_code']==1
         and isinstance(observation['chunk_id'],str) and observation['chunk_id']
         and json.loads(observation['output'])==terminal,'PACKED_ACTUAL_TOOL_OUTPUT_BINDING')
    same=lambda actual,ref:actual==dict(path=ref['original_path'],sha256=ref['sha256'])
    need(same(packet['closure'],refs['closure']),'PACKED_CLOSURE_REFERENCE')
    for key,field in [('terminal','actual_terminal'),('chunks','actual_chunks'),('bound_manifest','bound_manifest'),
                      ('capture_plan','capture_plan'),('identities','identities'),('reader_report','reader_report')]:
        need(same(packet[field],refs[key]) and same(closure[field],refs[key]),'PACKED_CLOSED_REFERENCE_BINDING')
    evidence=closure['evidence_file_sha256']
    need(isinstance(evidence,dict) and len(evidence)==302
         and all(isinstance(p,str) and Path(p).is_absolute() and pin(s) for p,s in evidence.items()),'PACKED_CLOSED_EVIDENCE_INVENTORY')
    for name in ('bound_manifest','capture_plan','identities','reader_report'):
        ref=refs[name];need(evidence.get(ref['original_path'])==ref['sha256'],'PACKED_CLOSED_SELECTED_INPUT_PIN')
    need(parent['bundle_sha256']==outer['numeric_receipt']['bundle_sha256']==refs['bound_manifest']['sha256'],
         'PACKED_ORIGINAL_MANIFEST_BINDING')
    report=values['reader_report']
    need(report['schema']=='GLM53_KDA_PACKED_RANGE_SAVED_ANALYSIS_V1'
         and report['status']=='COMPLETE_PACKED_RANGE_COLLECTION_AND_EXACT_STATE_CHAIN'
         and all(report[k] is True for k in ('collection_complete','required_state_chain_joins_exact','common_tp_cpu_packing_geometry'))
         and report['plan_file_sha256']==refs['capture_plan']['sha256']
         and report['independently_supplied_identity_file_sha256']==refs['identities']['sha256']
         and [r['rank'] for r in report['ranks']]==list(range(4))
         and all(type(r['rank']) is int and r['state_chain_join_count']==2 and r['required_state_chain_joins_exact'] is True
                 and r['summary']['packet_count']==18 and r['summary']['record_count']==20 for r in report['ranks']),
         'PACKED_COMPLETE_READER_AND_CHAIN_REQUIRED')
    need(values['capture_plan']['schema']=='GLM53_KDA_CACHE_BOUNDARY_PLAN_V2'
         and values['capture_plan']['mode']=='packed_range','PACKED_CAPTURE_PLAN_REQUIRED')
    return True


def packed_bound_specs(component,reader,values,fixture):
    """Derive exact private geometry/output bounds from authenticated raw inputs."""
    fixture=plain(fixture);template=component.source_plan();component.require_bindings(template)
    specs=[]
    for rank in range(4):
        data=reader.read_rank(fixture/'capture'/HOSTS[rank],values['capture_plan'],rank,values['identities']['ranks'][str(rank)])
        spec=component.declared_spec(values['capture_plan'],data,reader=reader)
        spec['status']=PACKED_BOUND_STATUS
        spec['bindings']=template['bindings'];spec['trained_parameter_binding']=template['bindings']['trained_parameters']
        component.require_packed_bindings(spec)
        need(type(spec['snapshot_bytes']) is int and 0<spec['snapshot_bytes']<=PACKED_RAW_LIMIT
             and type(spec['snapshot_count']) is int and spec['snapshot_count']==len(spec['snapshots'])
             and spec['snapshot_bytes']==sum(row['bytes'] for row in spec['snapshots']), 'PACKED_DERIVED_OUTPUT_LIMIT')
        specs.append(spec);del data
    output=dict(ranks=4,per_rank=[dict(rank=r,raw_bytes=s['snapshot_bytes'],snapshots=s['snapshot_count']) for r,s in enumerate(specs)],
                raw_bytes_total=sum(s['snapshot_bytes'] for s in specs),report_max_bytes_per_rank=JSON_LIMIT)
    return specs,output


def packed_pool_receipt(value,name,slots,seeds,views):
    tail=[16,128,128] if name=='state' else [3,6144]
    shape=[max(slots)+2,*tail];stride=[];step=1
    for n in reversed(shape):stride.insert(0,step);step*=n
    need(value==dict(private_slots=slots,shape=shape,stride=stride,source_seed_sha256=seeds,source_seed_views=views,
                     private_layout='Contiguous active layer with separate unaddressed layer/slot canaries; original physical pool layout is not replicated.',
                     own_initial_readback_exact=True),'PACKED_OWN_INITIAL_POOL_READBACK')


def packed_qkv_hashes(raw):
    need(len(raw)%(6144*2)==0,'PACKED_QKV_RAW_ROWS')
    return [hashlib.sha256(b''.join(raw[a+lane*4096:a+(lane+1)*4096] for a in range(0,len(raw),12288))).hexdigest()
            for lane in range(3)]


def validate_packed_rank(directory,report,component,rank,*,packed_spec,rank_data,capture_plan,reader=None):
    """Strict structural/argument/raw closure; every numerical difference survives."""
    # Validate the exact JSON wire form also when called before report reload.
    encoded=json.dumps(report,allow_nan=False,separators=(',',':')).encode()
    need(len(encoded)<=JSON_LIMIT,'PACKED_RANK_REPORT_BOUND')
    report=json.loads(encoded)
    component.require_packed_bindings(packed_spec)
    if reader is None:
        private_reader=Path(component.__file__).parent.parent/'reader.py'
        if private_reader.is_file():reader=load(private_reader,'kda_owned_rank_saved_reader')
    reader=component.packed_reader(reader)
    expected=component.declared_spec(capture_plan,rank_data,reader=reader)
    need(set(packed_spec)==set(expected) and packed_spec['status']==PACKED_BOUND_STATUS
         and all(packed_spec[k]==v for k,v in expected.items() if k not in ('status','bindings','trained_parameter_binding')),
         'PACKED_BOUND_SOURCE_SPEC')
    template=component.source_plan()
    need(packed_spec['bindings']==template['bindings']
         and packed_spec['trained_parameter_binding']==template['bindings']['trained_parameters'],'PACKED_COMPONENT_BOUND_REFERENCES')
    need(report['schema']==component.PACKED_REPLAY_SCHEMA and report['status']==component.PACKED_COMPLETE_STATUS
         and type(report['rank']) is int and report['rank']==rank==rank_data['rank']
         and report['capture_identity']==rank_data['identity'] and report['capture_summary']==rank_data['summary']
         and report['numerical_pass'] is False and report['model_loaded_parameter_identity']=='UNOBSERVED'
         and report['model_quality']=='UNASSESSED' and report['causal_attribution']=='UNASSIGNED'
         and report['timing']=='NOT_COLLECTED' and report['original_physical_padding_replayed'] is False
         and report['cache_bookkeeping_replayed'] is False
         and report['effective_tile_environment']==packed_spec['source_selectors']['chunk_h_tile_defaults'],
         'PACKED_REPLAY_NUMERICAL_SCOPE_AND_IDENTITY')
    directory=plain(directory);raw=directory/'replay.bin';receipt=report['snapshots'];total=expected['snapshot_bytes']
    need(receipt['file']=='replay.bin' and type(receipt['bytes']) is int and receipt['bytes']==total<=PACKED_RAW_LIMIT
         and receipt['maximum_bytes']==component.RAW_LIMIT and raw.stat().st_size==total
         and sha(raw)==receipt['sha256'],'PACKED_RAW_HASH_AND_BOUND')
    offset=0;records=[]
    with raw.open('rb') as f:
        for record,spec in zip(receipt['inventory'],expected['snapshots'],strict=True):
            need(all(record.get(k)==v for k,v in spec.items()) and type(record['rank']) is int and record['rank']==rank
                 and type(record['repetition']) is int and (record['invocation'] is None or type(record['invocation']) is int)
                 and all(type(v) is int for v in record['shape']+record['range'])
                 and type(record['bytes']) is int and type(record['offset']) is int and record['offset']==offset,
                 'PACKED_RAW_SEMANTIC_ORDER_EXTENT')
            value=f.read(spec['bytes']);need(len(value)==spec['bytes'] and hashlib.sha256(value).hexdigest()==record['sha256'],
                                          'PACKED_RAW_SNAPSHOT_HASH')
            offset+=spec['bytes'];records.append(record)
        need(not f.read(1) and offset==total,'PACKED_RAW_NO_TRAILING_BYTES')
    def snapshot(meta,field,lane=None):
        criteria={k:meta[k] for k in ('scope','cohort','case','range','invocation','repetition')}
        criteria.update(lane=lane or meta['lane'],field=field)
        rows=[r for r in records if all(r[k]==v for k,v in criteria.items())]
        need(len(rows)==1,'PACKED_UNIQUE_ARGUMENT_SNAPSHOT');return rows[0]
    def raw_record(record):
        with raw.open('rb') as f:f.seek(record['offset']);return f.read(record['bytes'])
    def metadata(entry,rep,lane,scope='captured_invocation',cohort=None):
        return dict(scope=scope,cohort=cohort,case=entry['case'],range=entry['range'] if scope=='captured_invocation' else [3072,3869],
                    invocation=entry['invocation'] if scope=='captured_invocation' else None,repetition=rep,lane=lane)
    inputs=list(component.packed_replay_inputs(rank_data,capture_plan,reader=reader).values())
    arg_specs=[]
    for entry in inputs:
        for rep in range(2):arg_specs.append((entry,metadata(entry,rep,'core'),None))
    for entry,cohort in ((inputs[0],'A-concat-own-initial'),(inputs[2],'B-whole-own-initial')):
        for rep in range(2):
            for lane in ('whole','split'):arg_specs.append((entry,metadata(entry,rep,lane,'identical_target',cohort),[[0,797]] if lane=='whole' else [[0,256],[256,797]]))
    need(len(report['arguments'])==len(arg_specs)==14 and len(report['memory'])==14 and len(report['fusion_dispatch'])==18,
         'PACKED_NATIVE_ARGUMENT_DISPATCH_MEMORY_COUNTS')
    dispatch_expected=[]
    for arg,(entry,meta,segments) in zip(report['arguments'],arg_specs,strict=True):
        need(all(arg.get(k)==v for k,v in meta.items()) and type(arg['repetition']) is int and arg['canaries']=='UNCHANGED',
             'PACKED_ARGUMENT_ORDER_CANARY')
        need(arg['invocation'] is None or type(arg['invocation']) is int,'PACKED_TYPED_ARGUMENT_INVOCATION')
        original=rank_data['packets'][entry['case'],tuple(entry['range']),'initial_indices']['fields']
        query_dtype=original['query_start_loc']['meta']['dtype'];index_dtype=original['mamba_cache_indices']['meta']['dtype']
        mask_dtype=original['has_initial_state']['meta']['dtype']
        if segments is None:
            slots=entry['private_cache_indices'];starts=entry['indices']['query_start_loc'];mask=entry['indices']['has_initial_state']
            seeds={name:{name+'_'+str(p):hashlib.sha256(entry['initial'][name+'_'+str(p)]['raw']).hexdigest() for p in range(len(slots))}
                   for name in ('state','history')}
            views={name:{name+'_'+str(p):entry['initial'][name+'_'+str(p)]['meta'] for p in range(len(slots))} for name in ('state','history')}
            need(arg['original_gpu_indices']==entry['indices'] and arg['private_slot_mapping']==entry['slot_mapping'],
                 'PACKED_ORIGINAL_PRIVATE_INDEX_MAPPING')
            calls=[(arg['QKV'],arg['convolution'],starts,mask,entry['operands']['qkv']['raw'],entry['captured_conv']['raw'],None)]
        else:
            slots=[1];peer=entry['target']['peer'];mask=[entry['indices']['has_initial_state'][peer]]
            seeds={name:{name+'_0':hashlib.sha256(entry['initial'][name+'_'+str(peer)]['raw']).hexdigest()} for name in ('state','history')}
            views={name:{name+'_0':entry['initial'][name+'_'+str(peer)]['meta']} for name in ('state','history')}
            need(arg['segment_ranges']==segments and arg['carry_uses_same_pools'] is (meta['lane']=='split')
                 and arg['carry_source']==('Actual first split final state/history' if meta['lane']=='split' else None),
                 'PACKED_EXPLICIT_SPLIT_CONTINUATION')
            target_entries=inputs[:2] if meta['cohort']=='A-concat-own-initial' else inputs[2:]
            operand=b''.join(e['operands']['qkv']['raw'][e['target']['row_start']*12288:(e['target']['row_start']+e['target']['extend'])*12288] for e in target_entries)
            convraw=raw_record(snapshot(meta,'conv_output'))
            need(len(arg['QKV'])==len(arg['convolution'])==len(segments),'PACKED_SEGMENT_ARGUMENTS')
            calls=[(q,c,[0,b-a],mask,operand[a*12288:b*12288],convraw[a*12288:b*12288],[a,b])
                   for q,c,(a,b) in zip(arg['QKV'],arg['convolution'],segments,strict=True)]
        for name in ('state','history'):packed_pool_receipt(arg[name+'_pool'],name,slots,seeds[name],views[name])
        for call_index,(core,conv,starts,mask,inputraw,convraw,segment) in enumerate(calls):
            lengths=[b-a for a,b in zip(starts,starts[1:])];chunks=[[p,k] for p,n in enumerate(lengths) for k in range((n+63)//64)]
            observed=dict(**meta,tokens=starts[-1],heads=16,B=1,query_start_loc=starts,chunk_indices_shape=[len(chunks),2],
                          chunk_indices=chunks,query_start_loc_dtype=query_dtype,chunk_indices_dtype=query_dtype,
                          fuse_diagonal=len(chunks)*16<=256,fuse_recompute=len(chunks)*16<=256,
                          dispatch_scope='Actual Python dispatch arguments; no measured GPU execution count')
            if segment is not None:observed['segment']=segment
            dispatch_expected.append(observed)
            initial={name:list(seeds[name].values()) for name in ('state','history')}
            if call_index:
                initial={name:[snapshot(meta,'carry_'+name)['sha256']] for name in ('state','history')}
            final={name:[snapshot(meta,name+'_'+str(p),'core' if name=='state' else 'conv')['sha256'] for p in range(len(slots))]
                   if segments is None else [snapshot(meta,('carry_' if len(calls)==2 and call_index==0 else 'final_')+name)['sha256']]
                   for name in ('state','history')}
            need(conv['input_qkv_before']==conv['input_qkv_after']==hashlib.sha256(inputraw).hexdigest()
                 and conv['query_start_loc']==starts and conv['query_dtype']==query_dtype
                 and conv['private_slots']==slots and conv['index_dtype']==index_dtype
                 and conv['has_initial_state']==mask and conv['mask_dtype']==mask_dtype and conv['seq_lens_cpu']==lengths
                 and conv['initial_history_sha256']==initial['history'] and conv['final_history_sha256']==final['history'],
                 'PACKED_CONV_REAL_ARGUMENTS_AND_HISTORY')
            need(all(type(v) is int for v in conv['query_start_loc']+conv['private_slots']+conv['seq_lens_cpu'])
                 and all(type(v) is bool for v in conv['has_initial_state']),'PACKED_TYPED_CONV_ARGUMENTS')
            pointers=core['QKV_pointers']
            need(len(pointers)==3 and all(type(v) is int and v>0 for v in pointers) and len(set(pointers))==3
                 and core['independently_allocated'] is True and core['mutable_V'] is True
                 and core['input_QKV_before']==packed_qkv_hashes(convraw)
                 and core['input_QKV_after'][:2]==core['input_QKV_before'][:2]
                 and len(core['input_QKV_after'])==3 and all(pin(v) for v in core['input_QKV_after'])
                 and core['lower_bound']==-5. and core['raw_beta'] is True and core['scale']==128**-.5
                 and core['uses_qk_l2norm'] is True and core['intermediate_state_returned'] is False
                 and core['private_slots']==slots and core['index_dtype']==index_dtype
                 and core['state_pool_shape']==arg['state_pool']['shape'] and core['state_pool_stride']==arg['state_pool']['stride']
                 and core['initial_state_sha256']==initial['state'] and core['final_state_sha256']==final['state'],
                 'PACKED_CORE_CLONES_REAL_STATE_ARGUMENTS')
    need(report['fusion_dispatch']==dispatch_expected and all(type(row[k]) is bool for row in report['fusion_dispatch']
         for k in ('fuse_diagonal','fuse_recompute')),'PACKED_ACTUAL_DISPATCH_ORDER_GEOMETRY')
    for memory in report['memory']:
        need(all(type(memory[k]) is int and 0<=memory[k]<1<<30 for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')),
             'PACKED_ACTUAL_MEMORY_GATE')
    return dict(rank=rank,status='COMPLETE_RAW_COLLECTION_WITHOUT_NUMERICAL_PASS',snapshots=expected['snapshot_count'],
                bytes=total,sha256=receipt['sha256'])


def validate_packed_output(root,component,plan,*,provider,reader_report):
    root=plain(root);report=json.loads((root/'gpu.json').read_bytes())
    need(len(report['ranks'])==4 and report['schema']==PACKED_REPORT_SCHEMA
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
    fixture=plain(Path(component.__file__).parent.parent)
    if 'original_serving_provider' in plan:
        marker=serving_provider(fixture,plan)
        expected_provider=serving_report_expected(marker)
        need(report.get('original_serving_provider_before')==report.get('original_serving_provider_after')==expected_provider,
             'ACTUAL_SERVING_PROVIDER_BEFORE_AFTER')
    refs=plan['bindings']['completed_capture'];capture_plan=json_ref(fixture,refs['capture_plan']);identities=json_ref(fixture,refs['identities'])
    reader=load(fixture/'reader.py','kda_owned_output_reader')
    rows=[]
    for rank in range(4):
        d=root/('rank-'+str(rank));p=d/'report.json';need(p.stat().st_size<=JSON_LIMIT,'RANK_REPORT_BOUND')
        value=json.loads(p.read_bytes());need(sha(p)==report['ranks'][rank]['report_sha256'],'RANK_REPORT_ROOT_BINDING')
        original=reader_report['ranks'][rank]
        need(value['capture_identity']==original['producer_identity'] and value['capture_summary']==original['summary'],'ORIGINAL_CAPTURE_RANK_INPUT_BINDING')
        data=reader.read_rank(fixture/'capture'/HOSTS[rank],capture_plan,rank,identities['ranks'][str(rank)])
        rows.append(validate_rank(d,value,component,rank,packed_spec=plan['packed_replay']['per_rank'][rank],rank_data=data,capture_plan=capture_plan,reader=reader))
        del data
    need(report['ranks']==[dict(**r,report_sha256=sha(root/('rank-'+str(r['rank']))/'report.json')) for r in rows], 'FOUR_RAW_REPORT_BINDINGS')
    return rows
