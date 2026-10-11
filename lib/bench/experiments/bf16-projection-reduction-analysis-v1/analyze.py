#!/usr/bin/env python3
"""Completed saved-only projection control analysis; no native dependencies."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
OWNED=HERE.parent/'bf16-projection-reduction-owned-v1'
COMPARISON=HERE.parent/'bf16-projection-placement-binding-v1/compare-rows.py'
COMPARISON_SHA='2889f851bc1e6b81b501ba790f9f841966f04722a201754035ec463a7ff00415'
OWNED_RECEIPT_SHA='3c0a1c2f154de208d0cdeb8f2003701c977bdfb284cfcfd2c535d51bf2e18c25'
MANIFEST_SHA='2949dc1efd038499f1fd467c274287b5aa5a849d8b8667e310571d69a748cb01'
SCHEMA='GLM53_BF16_PROJECTION_REDUCTION_SAVED_ANALYSIS_V1'
LANES=('default_bf16','strict_bf16','fp32_cast_bf16')
ROLE_NAMES=('all_selected','captured_cold_seed_changed','representative_unchanged')


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def sha(raw):return hashlib.sha256(raw).hexdigest()


def sources():
    if sha(COMPARISON.read_bytes())!=COMPARISON_SHA:raise ValueError('COMPARISON_SOURCE_PIN')
    C=load(COMPARISON,'reduction_saved_completion')
    C.need(C.file_sha(OWNED/'source-cpu.json')==OWNED_RECEIPT_SHA,'OWNED_SOURCE_RECEIPT')
    inventory=json.loads((OWNED/'source-cpu.json').read_bytes())['source_inventory']
    for name in ('component.py','base-projection.py','channel-references.json','supervisor.py'):
        C.need(C.file_sha(OWNED/name)==inventory[name],'OWNED_ANALYSIS_DEPENDENCY_PIN')
    P=load(OWNED/'component.py','reduction_saved_component')
    S=load(OWNED/'supervisor.py','reduction_saved_validator')
    return C,P,S,inventory


def words(raw):return tuple(w[0] for w in struct.iter_unpack('<H',raw))


def ranges(positions):
    result=[]
    for p in positions:
        if result and result[-1][1]==p:result[-1][1]+=1
        else:result.append([p,p+1])
    return result


def row_classes(matrix):
    grouped={}
    for position,row in enumerate(matrix):grouped.setdefault(row,[]).append(position)
    result=[];boundaries=[]
    for row,positions in grouped.items():
        spans=ranges(positions)
        for start,end in spans:boundaries.extend(p for p in (start,end) if 0<p<len(matrix))
        result.append(dict(words=list(row),sha256=sha(struct.pack('<'+'H'*len(row),*row)),rows=len(positions),row_ranges=spans))
    return dict(classes=result,unique_classes=len(result),
        class_transition_boundaries=[i for i in range(1,len(matrix)) if matrix[i]!=matrix[i-1]],
        observed_boundary_gcd=math.gcd(*boundaries) if boundaries else None,
        scope='Exact classes and transition positions in the finite observed1024 rows; no kernel tile or stationary-period claim.')


def exact_error(P,matrix,references):
    count=0;nonfinite=0;square=Fraction();normal=Fraction();peak=Fraction();exact_count=0
    for column,reference in enumerate(references):
        target=Fraction(reference['exact_numerator'],reference['exact_denominator'])
        histogram=Counter(row[column] for row in matrix)
        for word,n in histogram.items():
            if word&0x7f80==0x7f80:nonfinite+=n;continue
            delta=P.bf16_fraction(word)-target;count+=n;exact_count+=n*(delta==0)
            square+=n*delta*delta;normal+=n*target*target;peak=max(peak,abs(delta))
    return dict(finite_elements=count,nonfinite_elements=nonfinite,exact_unrounded_dyadic_value_elements=exact_count,
        maximum_finite_absolute_exact_dot_error=float(peak),finite_exact_dot_rms_error=math.sqrt(float(square/count)) if count else None,
        finite_exact_dot_relative_l2_error=math.sqrt(float(square/normal)) if normal else (0.0 if not square else None))


def cohort_metrics(C,P,matrix,references):
    result={}
    for role in ROLE_NAMES:
        columns=[i for i,r in enumerate(references) if role=='all_selected' or r['role']==role]
        refs=[references[i] for i in columns];rows=[tuple(row[i] for i in columns) for row in matrix]
        raw=b''.join(struct.pack('<'+'H'*len(row),*row) for row in rows)
        rounded=tuple(r['exact_dyadic_round_BF16_word'] for r in refs)
        expected=struct.pack('<'+'H'*len(rounded),*rounded)*len(rows)
        result[role]=dict(channels=[r['channel'] for r in refs],channel_count=len(refs),positions=len(rows),
            rows_all_matching_correctly_rounded_dyadic_words=sum(row==rounded for row in rows),
            rounded_exact_dot_word_comparison=C.distance(raw,expected),
            exact_unrounded_dot_error=exact_error(P,rows,refs),row_classes=row_classes(rows))
    return result


def decode(report,raw,references):
    decoded={}
    for call in report['calls']:
        rank=call['rank'];refs=references['ranks'][rank]['channels'];width=len(refs)
        parts=[raw[r['offset']:r['offset']+r['bytes']] for r in call['snapshot_refs']]
        values=words(parts[0]);matrix=[values[i*width:(i+1)*width] for i in range(1024)]
        decoded[(rank,call['repetition'],call['lane'])]=dict(call=call,selected_raw=parts[0],matrix=matrix,rows=parts[1:])
    return decoded


def segmented(C,left,right):
    return {label:C.distance(left[a*2:b*2],right[a*2:b*2]) for label,a,b in
            [('full_fused',0,6416),('full_QKV',0,6144),('Q',0,2048),('K',2048,4096),('V',4096,6144)]}


def compare_selected(C,left,right,references):
    result={}
    for role in ROLE_NAMES:
        columns=[i for i,r in enumerate(references) if role=='all_selected' or r['role']==role]
        a=b''.join(struct.pack('<'+'H'*len(columns),*(row[i] for i in columns)) for row in left)
        b=b''.join(struct.pack('<'+'H'*len(columns),*(row[i] for i in columns)) for row in right)
        result[role]=C.distance(a,b)
    return result


def analyze_data(C,P,report,raw,references,captured):
    decoded=decode(report,raw,references);calls=[];paired=[];repeats=[];summaries={}
    for rank in range(4):
        refs=references['ranks'][rank]['channels']
        for rep in range(2):
            for lane in LANES:
                data=decoded[(rank,rep,lane)];call=data['call'];full=[]
                for position,row in zip((447,1023),data['rows'],strict=True):
                    full.append(dict(physical_row=position,full6416_sha256=sha(row),
                        captured_QKV_comparisons={label:{segment:C.distance(row[a*2:b*2],captured[(rank,label)]['raw'][a*2:b*2])
                            for segment,(a,b) in C.SEGMENTS.items()} for label in C.CASES}))
                calls.append(dict(rank=rank,repetition=rep,lane=lane,
                    full_output_sha256_producer_only=call['full_M1024_output_sha256'],
                    backend_before=call['backend_before'],backend_applied=call['backend_applied'],backend_after=call['backend_after'],
                    selected_raw_sha256=sha(data['selected_raw']),cohorts=cohort_metrics(C,P,data['matrix'],refs),
                    full_rows=full,archived_full_row447_vs1023=segmented(C,*data['rows'])))
            for first,second in [('default_bf16','strict_bf16'),('default_bf16','fp32_cast_bf16'),('strict_bf16','fp32_cast_bf16')]:
                a,b=decoded[(rank,rep,first)],decoded[(rank,rep,second)]
                paired.append(dict(rank=rank,repetition=rep,first=first,second=second,
                    selected_all_positions=compare_selected(C,a['matrix'],b['matrix'],refs),
                    full_rows={str(position):segmented(C,u,v) for position,u,v in zip((447,1023),a['rows'],b['rows'],strict=True)},
                    reported_full_output_hashes_equal=a['call']['full_M1024_output_sha256']==b['call']['full_M1024_output_sha256']))
        for lane in LANES:
            a,b=decoded[(rank,0,lane)],decoded[(rank,1,lane)]
            repeats.append(dict(rank=rank,lane=lane,selected_all_positions=compare_selected(C,a['matrix'],b['matrix'],refs),
                full_rows={str(position):segmented(C,u,v) for position,u,v in zip((447,1023),a['rows'],b['rows'],strict=True)},
                reported_full_output_hashes_equal=a['call']['full_M1024_output_sha256']==b['call']['full_M1024_output_sha256']))
        strict_pairs=[p for p in paired if p['rank']==rank and p['first']=='default_bf16' and p['second']=='strict_bf16']
        summaries[str(rank)]=dict(
            strict_equals_default_all_archived_selected_elements_and_two_full_rows_all2_reps=all(p['selected_all_positions']['all_selected']['bits_exact']
                and all(r['full_fused']['bits_exact'] for r in p['full_rows'].values()) for p in strict_pairs),
            strict_equals_default_reported_full_output_hash_all2_reps=all(p['reported_full_output_hashes_equal'] for p in strict_pairs),
            selected_all1024_positions_row_class_counts={lane:[row_classes(decoded[(rank,rep,lane)]['matrix'])['unique_classes'] for rep in range(2)] for lane in LANES},
            full_QKV_row447_vs1023_bits_differing={lane:[C.distance(*[row[:12288] for row in decoded[(rank,rep,lane)]['rows']])['bits_differing'] for rep in range(2)] for lane in LANES},
            selected_changed_channels_matching_exact_round_at_all1024_positions={lane:[sum(all(row[i]==r['exact_dyadic_round_BF16_word'] for row in decoded[(rank,rep,lane)]['matrix'])
                for i,r in enumerate(refs) if r['role']=='captured_cold_seed_changed') for rep in range(2)] for lane in LANES})
    return dict(calls=calls,paired_lane_comparisons=paired,repeat_comparisons=repeats,rank_summary=summaries)


def assess(run,fixture,packet,packet_sha):
    C,P,S,inventory=sources();run,fixture=C.plain(run),C.plain(fixture)
    # The reusable actual-terminal gate executes before any report/raw read.
    evidence=C.completed(run,fixture,packet,packet_sha)
    terminal=json.loads(Path(packet).read_bytes())
    for key in ('root_closure','root_actual_receipt'):
        ref=terminal[key];C.need(set(ref)=={'path','sha256'} and C.file_sha(C.plain(ref['path']))==ref['sha256'],'ROOT_INDEPENDENT_RECEIPT_PIN')
        evidence[ref['path']]=ref['sha256']
    manifest_path=fixture/'manifest.json';C.need(C.file_sha(manifest_path)==MANIFEST_SHA,'REVIEWED_FROZEN_MANIFEST')
    manifest=json.loads(manifest_path.read_bytes())
    C.need(manifest['schema']=='GLM53_BF16_PROJECTION_REDUCTION_BUNDLE_V1' and len(manifest['files'])==14,'FOURTEEN_BOUND_FILES')
    for name,pin in manifest['files'].items():
        C.need(C.file_sha(C.plain(fixture/name))==pin,'PRIVATE_SOURCE_HASH');evidence[str(fixture/name)]=pin
    for name in ('component.py','base-projection.py','channel-references.json','component-cpu.json','provider-evidence.json','remote-helper.py'):
        C.need(manifest['files'][name]==inventory[name],'QUALIFIED_NUMERICAL_SOURCE')
    report_path,raw_path=run/'gpu.json',run/'phase-rows.bin'
    C.need(report_path.stat().st_size<=8*1024**2 and raw_path.stat().st_size==1316352,'SAVED_NATIVE_FILE_BOUNDS')
    report=json.loads(C.plain(report_path).read_bytes());raw=C.plain(raw_path).read_bytes()
    references=json.loads((fixture/'channel-references.json').read_bytes());provider=json.loads((fixture/'provider-evidence.json').read_bytes())
    hip=json.loads((fixture/'plan.json').read_bytes())['bindings']['HIP_library']
    S.validate_report(type('Gate',(),{'need':staticmethod(C.need)}),report,raw=raw,component=P,references=references,expected_provider=provider,expected_hip=hip)
    _,_,reader,_=C.sources();captured,capture_evidence=C.captured_rows(reader);evidence.update(capture_evidence)
    data=analyze_data(C,P,report,raw,references,captured)
    evidence.update({str(manifest_path):MANIFEST_SHA,str(report_path):C.file_sha(report_path),str(raw_path):sha(raw)})
    return dict(schema=SCHEMA,status='SAVED_NUMERICAL_OBSERVATIONS_WITHOUT_PASS',source_sha256=sha(Path(__file__).read_bytes()),
        evidence_sha256=evidence,actual_tool_session=terminal['actual_tool_session'],actual_tool_exit=terminal['actual_tool_exit'],
        calls=24,snapshots=72,selected_positions_per_call=1024,raw_snapshot_bytes=len(raw),
        backend_original=report['original_backend_settings'],results=data,
        source_references=dict(channels=references['ranks'],sha256=sha((fixture/'channel-references.json').read_bytes())),
        sampled_raw_QKV_capture='All4ranks cold/seed/packed at layer0/position1023; no equivalent raw fused tail272 capture.',
        exact_dot_scope='Exact original BF16 input/checkpoint product sum, not FP32 GPU reduction emulation or model-loaded weight/BLAS proof.',
        unarchived_full_matrix='Full-output hash/special-value counts are producer evidence; archive contains selected columns and two complete rows.',
        HIP_effect_or_BLAS_algorithm_mechanism='UNASSIGNED',model_loaded_weights='UNOBSERVED',model_BLAS_solution='UNOBSERVED',
        model_quality='UNASSESSED',timing='NOT_COLLECTED',root_broader_query_ledger_scope='Bound independent root closure receipt, not re-audited here',
        native_library_GPU_network_or_lease_action=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('run','fixture','completion','out'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--completion-sha256',required=True);args=parser.parse_args()
    result=assess(args.run,args.fixture,args.completion,args.completion_sha256)
    C,_,_,_=sources();C.write_fresh(args.out,result,(args.run,args.fixture,HERE))
    print(json.dumps({'status':result['status'],'calls':result['calls'],'snapshots':result['snapshots']}))


if __name__=='__main__':main()
