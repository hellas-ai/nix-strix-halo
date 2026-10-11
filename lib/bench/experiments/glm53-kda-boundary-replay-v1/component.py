#!/usr/bin/env python3
"""Unbound captured KDA replay component; no native imports or controller."""
import argparse
import contextlib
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
