#!/usr/bin/env python3
"""Read saved trained safe-gate outputs; never import Torch or run live actions."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HELPER_SHA='ab4550dd95b2d9e8f054d2574724a242f8cb7b238a98882a6da8e6f2f22a7f89'
RUNTIME='/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20'
LAYERS=(0,22,44)
RECURRENCES={(0,'torch.bfloat16'),(0,'torch.float32'),(22,'torch.bfloat16'),(44,'torch.bfloat16')}
STATE_ERRORS=('common_QKV_generic_state_vs_FP64','own_conv_generic_state_vs_common_QKV_FP64')
OUTPUT_ERRORS=('common_QKV_generic_output_vs_FP64','own_conv_generic_output_vs_common_QKV_FP64')
EXTEND_ERRORS=('state_extend_vs_generic_common_QKV','state_extend_vs_FP64',
               'output_extend_vs_generic_common_QKV','output_extend_vs_FP64')
CHECKPOINT_COMPARE=('snapshot_vs_destination','state_vs_terminated_prefix','history_vs_terminated_prefix',
                    'conv_common_prefix','suffix_state','suffix_output')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(report):
    """Completeness, reported finiteness and checkpoint bits are independent axes."""
    missing=[];nonfinite=[];checkpoint_differences=[];axes=[]
    def fail(path):missing.append(path)
    def number(value):return type(value) in (int,float) and math.isfinite(value)
    def comparison(value,path,*,exact=False,negative=False,elements=None):
        if not isinstance(value,dict):fail(path+': missing comparison');return
        if type(value.get('finite')) is not bool:fail(path+': missing finite flag')
        if value.get('finite') is not True:nonfinite.append(path+': compared values not reported finite')
        count=value.get('elements')
        if type(count) is not int or count<=0 or (elements is not None and count!=elements):fail(path+': invalid elements')
        for key in ('max_abs','rms'):
            if not number(value.get(key)) or value[key]<0:nonfinite.append(path+'.'+key+': invalid/nonfinite statistic')
        if 'different_bits' in value:
            bits=value['different_bits']
            if type(bits) is not int or bits<0 or (type(count) is int and bits>count):fail(path+': invalid bit count')
            if type(value.get('exact_bits')) is not bool:fail(path+': missing exact_bits')
            if value.get('exact_bits') is not (value.get('finite') is True and bits==0):fail(path+': inconsistent exact_bits')
            if negative and not (type(bits) is int and bits>0):fail(path+': wrong-index control did not differ')
            if exact and (bits!=0 or value.get('exact_bits') is not True):checkpoint_differences.append(path)
        else:
            for key in ('reference_max_abs',):
                if not number(value.get(key)) or value[key]<0:nonfinite.append(path+'.'+key+': invalid/nonfinite statistic')
            relative=value.get('relative_l2')
            if 'relative_l2' not in value:fail(path+': missing relative_l2')
            elif relative is None:
                if value.get('reference_max_abs')!=0:fail(path+': null relative error with nonzero reference')
            elif not number(relative) or relative<0:nonfinite.append(path+'.relative_l2: invalid/nonfinite statistic')
        if exact and 'different_bits' not in value:fail(path+': missing bit comparison')
        axes.append({'path':path,'finite':value.get('finite'),'elements':count,
                     **{key:value.get(key) for key in ('max_abs','rms','reference_max_abs','relative_l2','different_bits') if key in value}})
    if report.get('status')!='SAME_ARITHMETIC_CHECKPOINT_EXACT_REFERENCE_ERRORS_REPORTED':fail('gpu.status: incomplete/unexpected aggregate status')
    if report.get('runtime')!=RUNTIME:fail('gpu.runtime: wrong/missing pinned source')
    if report.get('lower_bound')!=-5.:fail('gpu.lower_bound')
    if not str(report.get('GPU_arch','')).startswith('gfx1151'):fail('gpu.GPU_arch')
    peak=report.get('memory',{}).get('final',{}).get('max_allocated_bytes')
    if type(peak) is not int or not 0<=peak<1<<30:fail('gpu.memory.final.max_allocated_bytes: missing/outside declared bound')
    checkpoints=report.get('same_arithmetic_checkpoints')
    if not isinstance(checkpoints,list):fail('gpu.same_arithmetic_checkpoints');checkpoints=[]
    if sorted(p.get('trained_layer',-1) for p in checkpoints)!=list(LAYERS):fail('checkpoint layer coverage')
    for block in checkpoints:
        layer=block.get('trained_layer');base=f'checkpoint.layer{layer}'
        if block.get('status')!='EXACT_CHECKPOINT_COMPARISON' or block.get('lower_bound')!=-5.:fail(base+'.status/lower_bound')
        cases=block.get('cases',[])
        expected={(p,s,r) for p in (4096,576) for s,r in ([(False,0),(True,0),(True,1)] if layer==0 else [(True,1)])}
        actual=[(c.get('prefix'),c.get('strided'),c.get('row')) for c in cases]
        if len(actual)!=len(expected) or set(actual)!=expected:fail(base+'.case geometry coverage')
        for case in cases:
            prefix=case.get('prefix');row=case.get('row');path=base+f'.p{prefix}.strided{case.get("strided")}.row{row}'
            if prefix not in (4096,576) or type(row) is not int or row not in (0,1):fail(path+': unknown geometry');continue
            length,reference,chunk,depth=(3484,3072,48,7168) if prefix==4096 else (1024,448,7,1024)
            if case.get('length')!=length or case.get('reference_length')!=reference or case.get('canaries')!='PASS':fail(path+': length/canaries')
            metadata=case.get('metadata',{})
            for name,value in [('prefixes',prefix),('lengths',length),('depths',depth),('markers',depth+1),('track_chunk_idx',chunk)]:
                values=metadata.get(name)
                if not isinstance(values,list) or len(values)<=row or values[row]!=value:fail(path+'.metadata.'+name)
            modes=case.get('arithmetic_modes',{})
            for key in ('intra_fused','NT_BUCKET'):
                if key not in modes.get('full',{}) or modes['full'].get(key)!=modes.get('reference',{}).get(key):fail(path+'.arithmetic_modes.'+key)
            counts={'snapshot_vs_destination':16*128*128,'state_vs_terminated_prefix':16*128*128,
                    'history_vs_terminated_prefix':3*6144,'conv_common_prefix':reference*6144,
                    'suffix_state':16*128*128,'suffix_output':(413 if prefix==4096 else 253)*16*128}
            for key in CHECKPOINT_COMPARE:comparison(case.get(key),path+'.'+key,exact=True,elements=counts[key])
            if prefix==576:
                static=case.get('static_existing_branch_vs_adaptive',{})
                for key in ('state','history'):comparison(static.get(key),path+'.static.'+key,exact=True,elements=16*128*128 if key=='state' else 3*6144)
            if layer==0 and row==0:
                negatives=case.get('negative_controls',[])
                if sorted(n.get('shift',0) for n in negatives)!=[-1,1]:fail(path+'.negative shift coverage')
                for control in negatives:
                    if control.get('rejected') is not True:fail(path+'.negative rejected')
                    for key in ('state','history'):comparison(control.get(key),path+f'.negative{control.get("shift")}.{key}',negative=True)
        packed=block.get('packed_first_seed',{})
        for key in ('state','history'):comparison(packed.get(key),base+'.packed_first_seed.'+key,exact=True,elements=16*128*128 if key=='state' else 3*6144)
    recurrence=report.get('generic_reference_reports')
    if not isinstance(recurrence,list):fail('gpu.generic_reference_reports');recurrence=[]
    keys=[(r.get('layer'),r.get('raw_gate_dtype')) for r in recurrence]
    if len(keys)!=len(RECURRENCES) or set(keys)!=RECURRENCES:fail('generic/extend layer and gate-dtype coverage')
    controls=[]
    for block in recurrence:
        base=f'recurrence.layer{block.get("layer")}.{block.get("raw_gate_dtype")}'
        if block.get('lower_bound')!=-5. or block.get('steps')!=192 or block.get('canaries')!='PASS':fail(base+'.lower_bound/steps/canaries')
        if block.get('raw_beta_controls')!=[-10,0,10] or block.get('QKV_input_scales')!=[.125,.5,1.,4.] or block.get('initial_state_scale')!=32.:fail(base+'.activation/control axes')
        gate=block.get('gate_controls',[])
        if [v.get('intended_sigmoid_argument') for v in gate]!=[-10,-2,0,2,10]:fail(base+'.gate control coverage')
        for value in gate:
            if not number(value.get('achieved_min')) or not number(value.get('achieved_max')) or value['achieved_min']>value['achieved_max']:nonfinite.append(base+'.achieved gate range')
        controls.append({'path':base,'gate_controls':gate,'raw_beta_controls':block.get('raw_beta_controls')})
        rows=block.get('per_prefix',[])
        if [r.get('prefix') for r in rows]!=list(range(1,193)):fail(base+'.generic prefix coverage')
        for item in rows:
            path=base+f'.prefix{item.get("prefix")}'
            for key in STATE_ERRORS:comparison(item.get(key),path+'.'+key,elements=16*128*128)
            for key in OUTPUT_ERRORS:comparison(item.get(key),path+'.'+key,elements=16*128)
            comparison(item.get('history_vs_exact_raw_window'),path+'.history',exact=False,elements=3*6144)
        extension=block.get('extend_prefixes',[])
        if [r.get('prefix') for r in extension]!=[1,64,65,192]:fail(base+'.extend prefix coverage')
        for item in extension:
            prefix=item.get('prefix');path=base+f'.extend{prefix}'
            for key in EXTEND_ERRORS:
                size=16*128*128 if key.startswith('state_') else prefix*16*128 if type(prefix) is int else None
                comparison(item.get(key),path+'.'+key,elements=size)
            comparison(item.get('conv_extend_vs_update'),path+'.conv_outputs',elements=prefix*6144 if type(prefix) is int else None)
            comparison(item.get('conv_history_extend_vs_update'),path+'.conv_history',elements=3*6144)
        comparison(block.get('conv_all_outputs_extend_vs_update'),base+'.conv_all_outputs',elements=192*6144)
        for key in ('output_generic_common_QKV_vs_FP64','output_generic_own_conv_vs_common_QKV_FP64'):
            comparison(block.get(key),base+'.'+key,elements=192*16*128)
    checkpoint_invalid=[p for p in missing if p.startswith('checkpoint')]
    checkpoint_nonfinite=[p for p in nonfinite if p.startswith('checkpoint')]
    return {'schema':1,'coverage':'COMPLETE' if not missing else 'INCOMPLETE_OR_INVALID',
            'reported_positive_and_negative_comparison_finiteness':'ALL_REPORTED_FINITE' if not nonfinite else 'NONFINITE_OR_INVALID_REPORTED',
            'same_arithmetic_checkpoint_bits':'EXACT' if not checkpoint_invalid and not checkpoint_nonfinite and not checkpoint_differences else 'UNQUALIFIED',
            'overall_interpretation_requires_review':bool(missing or nonfinite or checkpoint_differences),
            'missing_or_invalid':missing,'nonfinite':nonfinite,'checkpoint_differences':checkpoint_differences,
            'gate_controls':controls,'numerical_axes':axes,'numerical_equivalence':'UNASSESSED',
            'aggregate_runner_status_is_not_a_generic_extend_finiteness_or_equivalence_proof':True,
            'expected_nan_sentinels':'Untracked snapshot rows initializedNaN are canaries inside the runner, never compared positive tensors. No serialized nonfinite comparison statistic is exempt.',
            'scope':'Saved fixture reports only; no GPU tensor reads, model or PM4 claim; finite errors have no tolerance PASS.',
            'performance_claim':False}


def sanitize(value):
    if isinstance(value,float) and not math.isfinite(value):return str(value)
    if isinstance(value,dict):return {k:sanitize(v) for k,v in value.items()}
    if isinstance(value,list):return [sanitize(v) for v in value]
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--bundle',type=Path,default=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/safe-gate-fixture-v4'))
    args=parser.parse_args();manifest=json.loads((args.bundle/'manifest.json').read_text())
    for name,digest in manifest['files'].items():
        if sha(args.bundle/name)!=digest:raise ValueError('Frozen source inventory mismatch: '+name)
    if sha(args.bundle/'remote-helper.py')!=HELPER_SHA:raise ValueError('Unknown numerical helper')
    path=args.run/'gpu.json'
    result=inspect(json.loads(path.read_text())) if path.exists() else {'coverage':'MISSING_GPU_REPORT','numerical_equivalence':'UNASSESSED'}
    result['run']=str(args.run);result['input_sha256']={p.name:sha(p) for p in args.run.iterdir() if p.is_file() and (p.name in ('gpu.json','failure.json','progress.json','parent-result.json') or p.name.startswith(('checkpoint-layer','recurrence-layer')))}
    result['frozen_manifest_sha256']=sha(args.bundle/'manifest.json');result['interpreter_sha256']=sha(Path(__file__))
    run_fixture=args.run/'fixture'
    result['copied_run_fixture_inventory_verified']=False
    if run_fixture.is_dir():
        if sha(run_fixture/'manifest.json')!=sha(args.bundle/'manifest.json'):raise ValueError('Run copied a different fixture')
        for name,digest in manifest['files'].items():
            if sha(run_fixture/name)!=digest:raise ValueError('Copied run fixture changed: '+name)
        result['copied_run_fixture_inventory_verified']=True
    else:result['source_scope_gap']='Requested frozen inventory verified; copied-run source association not independently observed.'
    args.out.write_text(json.dumps(sanitize(result),indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('coverage','numerical_equivalence')}))
    if result.get('coverage')!='COMPLETE' or result.get('nonfinite'):raise SystemExit(3)


if __name__=='__main__':main()
