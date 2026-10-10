#!/usr/bin/env python3
"""Saved-only BF16 placement rows versus authenticated original captured QKV."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import struct
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
OWNED=HERE.parent/'bf16-projection-placement-owned-v1'
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
CAPTURE=G/'runs/codex-layer-input-capture-v4'
CAPTURE_RECEIPT=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/results/glm53-layer-input-capture-actual-v4.json')
CAPTURE_RECEIPT_SHA='fbb2b93773555b5a2ddf094e0f2e384fc323757b91c2209feafc36a8d9883fe9'
READER=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-layer-input-capture-read-v4.py')
READER_SHA='70271563b44dfe2f06ae9d518cdc2ac757df3979a383ce1a3ced4760d7e4c16d'
OWNED_RECEIPT_SHA='59e2b240452880e7c88fe40d69981fa29de21127fb3240aadb519565f8c5a7a9'
CASES={'cold':'partial-fresh-a','seed':'partial-seed','packed':'partial-packed1024-seed'}
GEOMETRY={'cold':(0,1024,1024,1023),'seed':(576,1024,1024,447),'packed':(576,448,448,447)}
SEGMENTS={'full_QKV':(0,6144),'Q':(0,2048),'K':(2048,4096),'V':(4096,6144)}


def need(value,code):
    if not value:raise ValueError(code)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1024**2),b''):result.update(part)
    return result.hexdigest()


def plain(path):
    path=Path(path)
    need('..' not in path.parts and not any(p.is_symlink() for p in (path,*path.parents)),'PATH_SYMLINK_OR_TRAVERSAL')
    return path.resolve()


def load(path,name,pin):
    need(file_sha(plain(path))==pin,'SOURCE_HASH')
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module


def sources():
    need(file_sha(OWNED/'source-cpu.json')==OWNED_RECEIPT_SHA,'OWNED_SOURCE_RECEIPT')
    pins=json.loads((OWNED/'source-cpu.json').read_bytes())['source_inventory']
    p=load(OWNED/'projection.py','placement_saved_projection',pins['projection.py'])
    s=load(OWNED/'supervisor.py','placement_saved_validator',pins['supervisor.py'])
    reader=load(READER,'placement_original_capture_reader',READER_SHA)
    return p,s,reader,pins


def captured_rows(reader):
    """Targeted extraction; whole-archive validity is bound to prior root receipt."""
    need(file_sha(CAPTURE_RECEIPT)==CAPTURE_RECEIPT_SHA,'COMPLETE_CAPTURE_RECEIPT_HASH')
    receipt=json.loads(CAPTURE_RECEIPT.read_bytes());pins=receipt['evidence_sha256']
    need(receipt['actual_terminal_exit']==0 and receipt['actual_outer_terminal_after_descriptor_close'] is True,'TERMINAL_CAPTURE')
    plan_path=CAPTURE/'capture-plan.json';need(file_sha(plan_path)==pins[str(plan_path)],'CAPTURE_PLAN_HASH')
    plan=json.loads(plan_path.read_bytes());planned={r['label']:r for r in plan['cases']}
    refs={};evidence={str(CAPTURE_RECEIPT):CAPTURE_RECEIPT_SHA,str(READER):READER_SHA,str(plan_path):pins[str(plan_path)]}
    for host,rank in reader.RANKS.items():
        directory=plain(CAPTURE/'captures'/host)
        need({p.name for p in directory.iterdir()}=={'samples.bin','samples.jsonl','fetch.json'},'CAPTURE_DIRECTORY_INVENTORY')
        for name in ('samples.bin','samples.jsonl','fetch.json'):
            path=directory/name;need(file_sha(path)==pins[str(path)],'CAPTURE_ARCHIVE_HASH');evidence[str(path)]=pins[str(path)]
        selected={};by_label={v:k for k,v in CASES.items()}
        with (directory/'samples.bin').open('rb') as stream,(directory/'samples.jsonl').open() as log:
            for line in log:
                need(len(line)<=256*1024,'CAPTURE_RECORD_BOUND')
                record=json.loads(line)
                if record['kind'] not in ('attn_input','kda_projection_rows') or record['layer']!=0:continue
                for field in record['fields']:
                    sample=field.get('sample')
                    if not sample or sample['position']!=1023 or sample['case'] not in by_label:continue
                    if (record['kind'],field['name']) not in (('attn_input','hidden'),('kda_projection_rows','qkv')):continue
                    label=by_label[sample['case']];key=(label,field['name']);need(key not in selected,'DUPLICATE_CAPTURE_ROW')
                    context=record['context'];peer=context['peers'][sample['peer']];expected=planned[sample['case']]
                    need(record['rank']==rank and context['mode']=='EXTEND'
                        and peer['rid_sha256']==expected['rid_sha256']
                        and peer['origin_sha256']==expected['origin_input_ids_sha256']
                        and (sample['prefix'],sample['extend'],context['physical_tokens'],sample['physical_row'])==GEOMETRY[label],
                        'CAPTURE_ROW_IDENTITY_GEOMETRY')
                    stream.seek(record['offset']);packet=stream.read(record['bytes'])
                    need(len(packet)==record['bytes'] and sha(packet)==record['sha256'],'CAPTURE_PACKET_HASH')
                    raw=reader.field_bytes(packet,field)
                    width=4096 if field['name']=='hidden' else 6144
                    need(field['dtype']=='torch.bfloat16' and field['selected_shape']==[1,width]
                        and field['original_shape']==[context['physical_tokens'],width] and len(raw)==width*2,
                        'CAPTURE_BF16_ROW_SHAPE')
                    selected[key]={'raw':raw,'context':context,'field':field,'sample':sample,
                                   'packet_offset':record['offset'],'packet_bytes':record['bytes'],'packet_sha256':record['sha256']}
        need(set(selected)=={(label,field) for label in CASES for field in ('hidden','qkv')},'SIX_CAPTURE_FIELDS_PER_RANK')
        for label in CASES:
            hidden,qkv=selected[(label,'hidden')],selected[(label,'qkv')]
            need(hidden['context']==qkv['context'] and sha(hidden['raw'])==json.loads((OWNED/'plan-unbound.json').read_bytes())['modules']['data/input-row-bf16.bin'],
                 'CAPTURE_INPUT_ROW_BINDING')
            refs[(rank,label)]={'raw':qkv['raw'],'metadata':dict(rank=rank,host=host,case=CASES[label],position=1023,
                prefix=qkv['sample']['prefix'],extend=qkv['sample']['extend'],physical_tokens=qkv['context']['physical_tokens'],
                physical_row=qkv['sample']['physical_row'],input_sha256=sha(hidden['raw']),QKV_sha256=sha(qkv['raw']),
                packet_offset=qkv['packet_offset'],packet_bytes=qkv['packet_bytes'],packet_sha256=qkv['packet_sha256'])}
    return refs,evidence


def distance(left,right):
    need(len(left)==len(right) and len(left)%2==0,'BF16_COMPARISON_EXTENT')
    a=[w[0] for w in struct.iter_unpack('<H',left)];b=[w[0] for w in struct.iter_unpack('<H',right)]
    is_nan=lambda w:(w&0x7f80)==0x7f80 and bool(w&0x7f)
    finite=lambda w:(w&0x7f80)!=0x7f80
    value=lambda w:struct.unpack('<f',struct.pack('<I',w<<16))[0]
    ordered=lambda w:0x8000-(w&0x7fff) if w&0x8000 else 0x8000+w
    distances=[];peak=squared=reference=0.0
    for u,v in zip(a,b,strict=True):
        if finite(u) and finite(v):
            distances.append(abs(ordered(u)-ordered(v)));d=value(v)-value(u)
            peak=max(peak,abs(d));squared+=d*d;reference+=value(v)**2
    return dict(elements=len(a),bits_differing=sum(u!=v for u,v in zip(a,b,strict=True)),bits_exact=left==right,
        first_sha256=sha(left),reference_sha256=sha(right),finite_pairs=len(distances),
        finite_max_abs_delta=peak,finite_rms_delta=math.sqrt(squared/len(distances)) if distances else None,
        finite_relative_l2=math.sqrt(squared/reference) if reference else (0.0 if not squared else None),
        finite_BF16_steps_max=max(distances,default=None),finite_BF16_steps_mean=sum(distances)/len(distances) if distances else None,
        finite_BF16_steps_histogram={name:sum(lo<=d<=hi for d in distances) for name,lo,hi in [('0',0,0),('1',1,1),('2',2,2),('3..7',3,7),('8..31',8,31),('32+',32,65535)]},
        nan_positions_exact=all(is_nan(u)==is_nan(v) for u,v in zip(a,b,strict=True)),
        nan_payload_or_sign_differing=sum(is_nan(u) and is_nan(v) and u!=v for u,v in zip(a,b,strict=True)),
        nonfinite_bits_differing=sum((not finite(u) or not finite(v)) and u!=v for u,v in zip(a,b,strict=True)),
        signed_zero_bits_differing=sum((u&0x7fff)==0 and (v&0x7fff)==0 and u!=v for u,v in zip(a,b,strict=True)))


def compare(report,raw,refs):
    results=[]
    for row in report['selected_output_rows_file']['inventory']:
        selected=raw[row['offset']:row['offset']+row['bytes']]
        comparisons={}
        for label in CASES:
            ref=refs[(row['rank'],label)]['raw']
            comparisons[label]={segment:distance(selected[begin*2:end*2],ref[begin*2:end*2]) for segment,(begin,end) in SEGMENTS.items()}
        results.append(dict(rank=row['rank'],repetition=row['repetition'],call_rows=row['call_rows'],physical_row=row['physical_row'],
            raw_offset=row['offset'],full6416_row_sha256=row['sha256'],comparisons=comparisons))
    return results


def completed(run,fixture,packet_path,packet_sha):
    """Hash-bound root observation plus actual completed saved closure/health."""
    need(isinstance(packet_sha,str) and re.fullmatch('[0-9a-f]{64}',packet_sha),'ROOT_TERMINAL_PIN_REQUIRED')
    packet_path=plain(packet_path);need(file_sha(packet_path)==packet_sha,'ROOT_TERMINAL_PACKET_HASH')
    packet=json.loads(packet_path.read_bytes())
    need(packet['schema']=='GLM53_BF16_PROJECTION_ROOT_TERMINAL_V1' and packet['status']=='ROOT_OBSERVED_COMPLETED'
         and type(packet['actual_tool_session']) is int and packet['actual_tool_session']>0
         and type(packet['actual_tool_exit']) is int and packet['actual_tool_exit']==0
         and packet['run']==str(run) and packet['fixture']==str(fixture),'ROOT_OBSERVED_TERMINAL')
    parent_path=run/'parent-result.json';outer_path=run.with_name(run.name+'-supervisor')/'result.json'
    for key,path in [('parent_result',parent_path),('supervisor_result',outer_path)]:
        need(packet[key]=={'path':str(path),'sha256':file_sha(path)},'ROOT_COMPLETION_RECEIPT_BINDING')
    parent=json.loads(parent_path.read_bytes());remote_path=run/'remote-result.json';remote=json.loads(remote_path.read_bytes())
    outer=json.loads(outer_path.read_bytes())
    zero=lambda r:r['status']=='PASS' and r['remaining_owned_descendants']==[]
    need(type(parent['exit']) is int and parent['exit']==0 and parent['failures']==[]
         and set(parent['checks'])=={'unchanged_four_pid_birth_boots','exact_chat42','owned_cleanup_zero'}
         and all(v is True for v in parent['checks'].values()) and parent['service_changed'] is False
         and parent['caller_lock_required_until_return'] is True,'PARENT_COMPLETE_HEALTH')
    need(type(remote['fixture_exit']) is int and remote['fixture_exit']==0 and remote['execution_status']=='COMPLETED'
         and zero(remote['cleanup']),'REMOTE_COMPLETE_ZERO')
    need(outer['status']=='COMPLETE_INDEPENDENT_COMPONENTS' and outer['failures']==[]
         and outer['fd_closed_after_cleanup'] is True and zero(outer['cleanup']['aggregate'])
         and outer['cleanup']['aggregate']['anchor_reservation_claim']=='NOT_ASSERTED'
         and outer['cleanup']['lease']['same_open_description_EX'] is True
         and outer['cleanup']['lease']['separate_shared_and_exclusive_opens_blocked'] is True,'OUTER_COMPLETE_RETAINED_EX_ZERO')
    result=outer['results'];need(len(result)==1,'ONE_PLACEMENT_COMPONENT')
    need(result[0]['out']==str(run) and result[0]['lane']=='projection' and type(result[0]['component_exit']) is int
         and result[0]['component_exit']==0 and result[0]['parent_result_sha256']==file_sha(parent_path)
         and result[0]['remote_result_sha256']==file_sha(remote_path)
         and result[0]['gpu_result_sha256']==file_sha(run/'gpu.json'),'OUTER_RESULT_HASH_CLOSURE')
    owned=outer_path.parent/'owned'
    owners={p.name.removesuffix('-owner.json') for p in owned.glob('*-owner.json')}
    certs={p.name.removesuffix('-cleanup.json') for p in owned.glob('*-cleanup.json')}
    need(owners==certs==set(outer['cleanup']['individual_children']) and len(owners)==2,'OUTER_OWNED_PAIR_CLOSURE')
    evidence={str(packet_path):packet_sha,str(parent_path):file_sha(parent_path),str(remote_path):file_sha(remote_path),str(outer_path):file_sha(outer_path)}
    for name in owners:
        owner_path,cert_path=owned/(name+'-owner.json'),owned/(name+'-cleanup.json')
        owner=json.loads(owner_path.read_bytes());cert=json.loads(cert_path.read_bytes())
        need(type(owner['pid']) is int and owner['pid']>1 and owner['pid']==owner['pgid']==owner['session']
             and type(owner['birth']) is int and owner['birth']>0 and re.fullmatch('[0-9a-f]{64}',owner['argv_sha256'])
             and owner['exec_gate']=='Command cannot execute before fsynced ownership receipt'
             and zero(cert) and cert['leader_reserved_until_cleanup'] is True,'OUTER_GATED_OWNED_CHILD_ZERO')
        evidence.update({str(owner_path):file_sha(owner_path),str(cert_path):file_sha(cert_path)})
    before=json.loads((run/'before.json').read_bytes())
    need(set(before)=={'strix-1','strix-2','strix-3','strix-4'},'FOUR_PRODUCTION_IDENTITIES')
    for row in before.values():
        need(type(row['pid']) is int and row['pid']>1 and type(row['birth']) is int and row['birth']>0
             and isinstance(row['boot'],str) and re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',row['boot'])
             and not any(Path(r['path']).name=='99-glm53.conf' for r in row['dropins']),'PRODUCTION_BIRTH_BOOT_DROPINS')
    for name in ('after.json','after-chat.json'):
        need(json.loads((run/name).read_bytes())==before,'FOUR_PRODUCTION_IDENTITIES_UNCHANGED')
    choices=json.loads((run/'production-chat.json').read_bytes())['choices']
    need(len(choices)==1 and choices[0]['message']['content']=='42' and choices[0]['finish_reason']=='stop','UNTRIMMED42_STOP')
    loads=json.loads((run/'idle-after-chat.json').read_bytes())['loads']
    keys=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens','num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
    need(bool(loads) and all(type(row.get(k)) is int and row[k]==0 for row in loads for k in keys),'SEVEN_INTEGER_ZERO_IDLE')
    for name in ('before.json','after.json','after-chat.json','production-chat.json','idle-after-chat.json'):
        evidence[str(run/name)]=file_sha(run/name)
    return evidence


def assess(run,fixture,completion,completion_sha):
    run,fixture=plain(run),plain(fixture);p,s,reader,pins=sources()
    completion_evidence=completed(run,fixture,completion,completion_sha)
    manifest=json.loads((fixture/'manifest.json').read_bytes())
    need(manifest['schema']=='GLM53_BF16_PROJECTION_PLACEMENT_BUNDLE_V1'
         and manifest['status']=='FROZEN_CPU_PASS_GPU_NOT_RUN','BOUND_PRIVATE_MANIFEST')
    expected=set(ast_literal_frozen_files())
    need(set(manifest['files'])==expected,'TWELVE_BOUND_FILES')
    for name,pin in manifest['files'].items():need(file_sha(plain(fixture/name))==pin,'PRIVATE_FIXTURE_FILE_HASH')
    for name in ('projection.py','projection-cpu.json','provider-evidence.json','provenance.json','data/input-row-bf16.bin','remote-helper.py'):
        need(manifest['files'][name]==pins[name],'ORIGINAL_NUMERICAL_PROVIDER_SOURCE')
    plan=json.loads((fixture/'plan.json').read_bytes());provider=json.loads((fixture/'provider-evidence.json').read_bytes())
    need(plan['runtime']==manifest['runtime'] and plan['runtime'] is not None
         and manifest['helper_sha256']==manifest['files']['remote-helper.py']==plan['remote_helper_sha256']
         and manifest['plan_sha256']==manifest['files']['plan.json'],'PRIVATE_PLAN_BINDING')
    report_path,raw_path=plain(run/'gpu.json'),plain(run/'rows.bin')
    need(report_path.stat().st_size<=8*1024**2 and raw_path.stat().st_size==615936,'OUTPUT_FILE_BOUNDS')
    report=json.loads(report_path.read_bytes());raw=raw_path.read_bytes();weights=json.loads((fixture/'projection-cpu.json').read_bytes())['checkpoint_shards']
    s.validate_report(type('Gate',(),{'need':staticmethod(need)}),report,raw=raw,projection=p,expected_weights=weights,
                      expected_provider=provider,expected_hip=plan['bindings']['HIP_library'])
    refs,evidence=captured_rows(reader)
    evidence.update(completion_evidence)
    evidence.update({str(fixture/'manifest.json'):file_sha(fixture/'manifest.json'),str(report_path):file_sha(report_path),str(raw_path):sha(raw)})
    comparisons=compare(report,raw,refs);unique={};compact=[]
    for row in comparisons:
        saved=dict(row);saved['comparisons']={}
        for label,metrics in row['comparisons'].items():
            key=sha(json.dumps(metrics,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
            unique.setdefault(key,metrics);saved['comparisons'][label]=key
        compact.append(saved)
    summary={}
    for rank in range(4):
        select=lambda m,pos:[r for r in comparisons if r['rank']==rank and r['call_rows']==m and r['physical_row']==pos]
        summary[str(rank)]={'M1024_row1023_equals_saved_cold_all4_reps':all(r['comparisons']['cold']['full_QKV']['bits_exact'] for r in select(1024,1023)),
            'M1024_row447_equals_saved_seed_all4_reps':all(r['comparisons']['seed']['full_QKV']['bits_exact'] for r in select(1024,447)),
            'M448_row447_equals_saved_seed_and_packed_all4_reps':all(r['comparisons']['seed']['full_QKV']['bits_exact'] and r['comparisons']['packed']['full_QKV']['bits_exact'] for r in select(448,447)),
            'saved_cold_vs_seed_full_QKV':distance(refs[(rank,'cold')]['raw'],refs[(rank,'seed')]['raw'])}
    return dict(schema='GLM53_BF16_PROJECTION_CAPTURE_COMPARISON_V1',status='SAVED_ROWS_COMPARED_WITHOUT_NUMERICAL_PASS',
        evidence_sha256=evidence,source_sha256=file_sha(__file__),rows=48,comparisons=144,
        reference_rows=[refs[key]['metadata'] for key in sorted(refs)],row_comparisons=compact,
        comparison_id_definition='SHA256 of canonical sorted compact JSON for all full_QKV/Q/K/V metrics; repeated metrics interned without losing row associations.',
        unique_comparisons=unique,rank_summary=summary,
        finite_BF16_step_definition='Monotone BF16 representable steps including subnormals, signed zero collapsed; NaN/Inf pairs excluded. Not relative error or hardware ULP proof.',
        remaining272_fused_output_channels='NO_EQUIVALENT_RAW_CAPTURE_REFERENCE',
        scope='Only one saved input row is identical. Other native GEMM rows repeat it; original temporal GEMM inputs and model-loaded weights/BLAS solution are not reconstructed/attested.',
        root_terminal_and_saved_completion_health_outer_owned_closure_rechecked=True,
        complete_parent_individual_query_ledger_independently_audited=False,model_loaded_weights='UNOBSERVED',model_BLAS_solution='UNOBSERVED',
        model_quality='UNASSESSED',component_cause='UNASSIGNED',timing_claim=False,GPU_or_network_action=False)


def ast_literal_frozen_files():
    import ast
    tree=ast.parse((OWNED/'parent-arm.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FROZEN_FILES' for t in n.targets))
    return ast.literal_eval(node.value)


def write_fresh(path,result,protected=()):
    path=plain(path)
    need(path.parent.is_dir() and not path.exists(),'FRESH_OUTPUT')
    roots=[HERE,OWNED,CAPTURE,Path('/nix/store'),*map(plain,protected)]
    need(not any(path==root or root in path.parents for root in roots)
         and not any((p/'manifest.json').exists() for p in path.parents),'PROTECTED_OUTPUT')
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:
        json.dump(result,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True);ap.add_argument('--fixture',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--completion',type=Path,required=True);ap.add_argument('--completion-sha256',required=True)
    args=ap.parse_args();result=assess(args.run,args.fixture,args.completion,args.completion_sha256);write_fresh(args.out,result,(args.run,args.fixture))
    print(json.dumps({'status':result['status'],'rows':result['rows'],'comparisons':result['comparisons']}))


if __name__=='__main__':main()
