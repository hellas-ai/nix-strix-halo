#!/usr/bin/env python3
"""Unbound numerical projection control; default execution is stdlib CPU only."""
import argparse
import contextlib
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
BASE_SHA='3fcf1e418a213d3b5f4aef94f446cb5a9eb0a0626698c6c3c348a38ffbe9cff5'
API=Path('/nix/store/78y0gd6mgfzi329mpqjm85j6qdawdal7-python3.13-therock-python-wheels-gfx1151-10.0.0/lib/python3.13/site-packages/torch/backends/cuda/__init__.py')
API_SHA='b709793d640829727d03eed570d3c59b09fa97b08595ee0def1a4fde3de83275'
SCHEMA='GLM53_BF16_PROJECTION_REDUCTION_CONTROL_V1'
ORDERS=(('default_bf16','strict_bf16','fp32_cast_bf16'),('fp32_cast_bf16','strict_bf16','default_bf16'))
M,N,K=1024,6416,4096
MAX_BYTES=1<<30
BINDINGS=dict(owned_parent_sha256=None,execution_runtime=None,loaded_HIP_identity_contract=None,
              loaded_Torch_provider=None,private_manifest_sha256=None)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def need(value,code):
    if not value:raise RuntimeError(code)


def checked(path,pin):
    raw=Path(path).read_bytes();need(sha(raw)==pin,'SOURCE_PIN');return raw


def base():
    path=HERE/'base-projection.py';checked(path,BASE_SHA)
    spec=importlib.util.spec_from_file_location('reduction_base_projection',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def bf16_fraction(word):
    need(type(word) is int and 0<=word<=65535,'BF16_WORD')
    exponent=(word>>7)&255;mantissa=word&127
    need(exponent!=255,'NONFINITE_EXACT_DOT_INPUT')
    power=-133 if exponent==0 else exponent-134
    significand=mantissa if exponent==0 else mantissa+128
    value=Fraction(significand*(1 if word<32768 else -1))
    return value*(2**power if power>=0 else Fraction(1,2**(-power)))


def exact_round_bf16(value):
    """Finite exact rational to nearest-even BF16, without FP32 dot rounding."""
    need(isinstance(value,Fraction),'EXACT_RATIONAL_REQUIRED')
    if not value:return 0
    sign=32768 if value<0 else 0;value=abs(value)
    # The checked checkpoint/input dots are finite and far below overflow.
    need(value<=bf16_fraction(0x7f7f),'EXACT_DOT_BF16_OVERFLOW_UNSUPPORTED')
    lo,hi=0,0x7f7f
    while lo<hi:
        mid=(lo+hi+1)//2
        if bf16_fraction(mid)<=value:lo=mid
        else:hi=mid-1
    candidates=(lo,min(lo+1,0x7f7f))
    word=min(candidates,key=lambda w:(abs(bf16_fraction(w)-value),w&1))
    return sign|word


def channel_selection(cold,seed):
    a=[v[0] for v in struct.iter_unpack('<H',cold)];b=[v[0] for v in struct.iter_unpack('<H',seed)]
    need(len(a)==len(b)==6144,'CAPTURE_QKV_WIDTH')
    changed={i for i,(u,v) in enumerate(zip(a,b,strict=True)) if u!=v}
    roles={i:'captured_cold_seed_changed' for i in changed}
    for segment in range(3):
        for hint in (0,1024,2047):
            local=hint
            while segment*2048+local in changed or segment*2048+local in roles:local=(local+1)%2048
            roles[segment*2048+local]='representative_unchanged'
    return [{'channel':i,'role':roles[i],'cold_word':a[i],'seed_word':b[i]} for i in sorted(roles)]


def settings(torch):
    matmul=torch.backends.cuda.matmul
    row=dict(allow_bf16_reduced_precision_reduction=matmul.allow_bf16_reduced_precision_reduction,
             allow_bf16_reduced_precision_reduction_split_k=matmul.allow_bf16_reduced_precision_reduction_split_k,
             allow_tf32=matmul.allow_tf32)
    need(all(type(v) is bool for v in row.values()),'MATMUL_GETTER_TYPES');return row


@contextlib.contextmanager
def lane_settings(torch,lane,original):
    """Strict tuple and TF32 changes restored even if call/copy/persist fails."""
    matmul=torch.backends.cuda.matmul;need(lane in ORDERS[0],'PROJECTION_LANE')
    need(settings(torch)==original,'BACKEND_SETTINGS_DRIFT_BEFORE_CALL')
    try:
        if lane=='strict_bf16':matmul.allow_bf16_reduced_precision_reduction=(False,False)
        if lane=='fp32_cast_bf16':matmul.allow_tf32=False
        current=settings(torch)
        expected=dict(original)
        if lane=='strict_bf16':
            expected.update(allow_bf16_reduced_precision_reduction=False,allow_bf16_reduced_precision_reduction_split_k=False)
        if lane=='fp32_cast_bf16':expected['allow_tf32']=False
        need(current==expected,'BACKEND_SETTING_NOT_APPLIED');yield current
    finally:
        matmul.allow_bf16_reduced_precision_reduction=(original['allow_bf16_reduced_precision_reduction'],
                                                     original['allow_bf16_reduced_precision_reduction_split_k'])
        matmul.allow_tf32=original['allow_tf32']
        need(settings(torch)==original,'BACKEND_SETTINGS_RESTORE_FAILED')


def phase_metrics(raw,channels,references):
    need(len(raw)==M*N*2,'FULL_OUTPUT_EXTENT')
    need(sys.byteorder=='little','NATIVE_WORD_ENDIAN')
    words=memoryview(raw).cast('H');results=[];selected=bytearray()
    for row in range(M):
        for channel in channels:selected.extend(struct.pack('<H',words[row*N+channel]))
    for reference in references:
        channel=reference['channel'];sequence=[words[row*N+channel] for row in range(M)]
        histogram={str(word):sequence.count(word) for word in sorted(set(sequence))}
        period=next(p for p in (1,2,4,8,16,32,64,128,256,512,1024)
                    if all(sequence[i]==sequence[i%p] for i in range(M)))
        prefix_period=next(p for p in range(1,M+1) if all(sequence[i]==sequence[i%p] for i in range(M)))
        finite=lambda w:(w&0x7f80)!=0x7f80
        expected=reference['exact_dyadic_round_BF16_word']
        errors=[float(abs(bf16_fraction(w)-Fraction(reference['exact_numerator'],reference['exact_denominator'])))
                for w in sequence if finite(w)]
        results.append(dict(channel=channel,role=reference['role'],word_histogram=histogram,
            minimum_divisor_of1024_period=period,minimum_observed_prefix_period=prefix_period,
            transitions=sum(a!=b for a,b in zip(sequence,sequence[1:])),
            word447=sequence[447],word1023=sequence[1023],exact_rounded_word=expected,
            rows_matching_exact_round=sum(w==expected for w in sequence),
            maximum_finite_exact_dot_error=max(errors,default=None),
            nonfinite_rows=sum(not finite(w) for w in sequence),
            positive_zero_rows=sequence.count(0),negative_zero_rows=sequence.count(32768),
            sequence_sha256=sha(struct.pack('<'+'H'*M,*sequence))))
    rows=[raw[row*N*2:(row+1)*N*2] for row in (447,1023)]
    return bytes(selected),rows,results


class SnapshotWriter:
    """One bounded exclusive stream; bytes and metadata before any later call."""
    def __init__(self,path,total_bytes):
        self.path=Path(path);self.limit=total_bytes;self.offset=0;self.inventory=[];self.digest=hashlib.sha256()
        self.fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    def save(self,rank,repetition,lane,channels,selected,rows):
        need(len(rows)==2 and all(len(row)==N*2 for row in rows)
             and len(selected)==M*len(channels)*2,'SNAPSHOT_EXTENTS')
        refs=[]
        for kind,raw,shape,physical_rows in [('all_positions_selected_channels',selected,[M,len(channels)],None),
                                          ('full_row447',rows[0],[1,N],[447]),('full_row1023',rows[1],[1,N],[1023])]:
            need(self.offset+len(raw)<=self.limit,'SNAPSHOT_BOUND')
            remaining=memoryview(raw)
            while remaining:
                written=os.write(self.fd,remaining);need(written>0,'SNAPSHOT_SHORT_WRITE');remaining=remaining[written:]
            ref=dict(rank=rank,repetition=repetition,lane=lane,kind=kind,offset=self.offset,bytes=len(raw),
                     dtype='BF16_LE',shape=shape,physical_rows=physical_rows,sha256=sha(raw))
            if kind=='all_positions_selected_channels':ref['channels']=channels
            else:
                ref['segment_sha256']={name:sha(raw[a*2:b*2]) for name,a,b in [('full_QKV',0,6144),('Q',0,2048),('K',2048,4096),('V',4096,6144)]}
            self.digest.update(raw);self.offset+=len(raw);self.inventory.append(ref);refs.append(ref)
        os.fsync(self.fd);return refs
    def receipt(self):
        return dict(file='phase-rows.bin',bytes=self.offset,maximum_bytes=self.limit,sha256=self.digest.hexdigest(),
                    fsynced_before_following_call=True,inventory=self.inventory)
    def close(self):os.close(self.fd)


def native_cases(torch,native,report,progress,out,persist,writer,references):
    """Called only by later root-bound existing owned runner, never by CLI."""
    projection=base();original=settings(torch);seed=torch.frombuffer(bytearray(projection.input_bytes()),dtype=torch.bfloat16).clone()
    report.update(schema=SCHEMA,status='RUNNING_NUMERICAL_CONTROL',original_backend_settings=original,
        calls=[],dispatches=[],orders=[list(order) for order in ORDERS],model_loaded_weight_identity='UNOBSERVED',
        model_BLAS_solution_identity='UNOBSERVED',timing='NOT_COLLECTED',model_quality='UNASSESSED')
    persist(out,report)
    for rank in range(4):
        with progress.stage(f'reduction-rank{rank}-load'):
            raw,weight_receipt=projection.segment_bytes(projection.MODEL,rank)
            need(weight_receipt==references['ranks'][rank]['weight_receipt'],'REFERENCE_WEIGHT_BINDING')
            weight=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(N,K).clone().to('cuda');del raw
            x=seed.repeat(M,1).to('cuda');need(weight.stride()==x.stride()==(K,1),'ORIGINAL_LAYOUT')
            need(all(row==projection.input_bytes() for row in projection.snapshot(torch,x,(447,1023))),'INPUT_PLACEMENT_BITS')
            need(sha(weight.detach().cpu().view(torch.int16).numpy().tobytes())==weight_receipt['fused_weight_sha256'],'GPU_WEIGHT_BITS')
            rank_refs=references['ranks'][rank]['channels'];channels=[r['channel'] for r in rank_refs]
            first={}
            for repetition,order in enumerate(ORDERS):
                for lane in order:
                    with progress.stage(f'reduction-rank{rank}-rep{repetition}-{lane}'):
                        before=settings(torch)
                        with lane_settings(torch,lane,original) as applied:
                            if lane=='fp32_cast_bf16':
                                xf,wf=x.to(torch.float32),weight.to(torch.float32)
                                intermediate=torch.nn.functional.linear(xf,wf)
                                need(intermediate.dtype==torch.float32 and tuple(intermediate.shape)==(M,N),'FP32_OUTPUT_TYPE_SHAPE')
                                output=intermediate.to(torch.bfloat16);del intermediate,xf,wf
                            else:output=torch.nn.functional.linear(x,weight)
                            need(tuple(output.shape)==(M,N) and output.dtype==torch.bfloat16 and output.stride()==(N,1),'OUTPUT_TYPE_SHAPE_LAYOUT')
                            cpu=output.detach().cpu().clone();raw=cpu.view(torch.int16).numpy().tobytes();del cpu,output
                            selected,rows,metrics=phase_metrics(raw,channels,rank_refs)
                            snapshots=writer.save(rank,repetition,lane,channels,selected,rows)
                            need(writer.receipt()['bytes']<=writer.limit,'OUTPUT_BOUND')
                            repeat=None if lane not in first else [projection.raw_compare(a,b) for a,b in zip(first[lane],rows,strict=True)]
                            first.setdefault(lane,rows)
                            record=dict(rank=rank,repetition=repetition,lane=lane,input_row_sha256=projection.INPUT_SHA,
                                weight_sha256=weight_receipt['fused_weight_sha256'],full_M1024_output_sha256=sha(raw),
                                full_output_dtype='BF16',output_shape=[M,N],output_stride=[N,1],
                                backend_before=before,backend_applied=dict(applied),snapshot_refs=snapshots,
                                selected_channel_phase=metrics,repeat_selected_rows_vs_first=repeat,
                                within_call=projection.raw_compare(*rows),
                                full_output_special_values=special_values(raw))
                            report['calls'].append(record);report['snapshots']=writer.receipt();persist(out,report)
                            # This record is durable even if restore/memory/next operation fails.
                            del raw,selected,rows,metrics
                        record['backend_after']=settings(torch);persist(out,report)
                        memory=projection.bounded_memory(native,torch);report.setdefault('memory',{})['current']=memory;persist(out,report)
            need(sha(weight.detach().cpu().view(torch.int16).numpy().tobytes())==weight_receipt['fused_weight_sha256'],'WEIGHT_MUTATED')
            report['dispatches'].append(dict(**weight_receipt,calls=6,input_shape=[M,K],input_stride=[K,1],
                all_input_rows='Identical captured row repeated; original temporal GEMM is not reconstructed'))
            del weight,x,first,rank_refs
            torch.cuda.empty_cache();projection.bounded_memory(native,torch);persist(out,report)
    need(len(report['calls'])==24 and len(report['dispatches'])==4 and len(writer.inventory)==72
         and writer.offset==writer.limit,'CONTROL_INVENTORY')
    need(settings(torch)==original,'FINAL_BACKEND_SETTINGS')
    report.update(status='NUMERICAL_CONTROL_COLLECTED_WITHOUT_PASS',projection_cause='UNASSIGNED')
    persist(out,report)


def special_values(raw):
    need(len(raw)%2==0,'BF16_SPECIAL_VALUE_EXTENT')
    counts=dict(nan=0,positive_infinity=0,negative_infinity=0,positive_zero=0,negative_zero=0)
    for word, in struct.iter_unpack('<H',raw):
        if word==0:counts['positive_zero']+=1
        elif word==32768:counts['negative_zero']+=1
        elif word==0x7f80:counts['positive_infinity']+=1
        elif word==0xff80:counts['negative_infinity']+=1
        elif word&0x7f80==0x7f80 and word&127:counts['nan']+=1
    return counts


def source_cpu():
    checked(API,API_SHA);projection=base();prior=projection.source_cpu()
    references=json.loads((HERE/'channel-references.json').read_bytes())
    need(references['schema']=='GLM53_BF16_PROJECTION_EXACT_CHANNELS_V1' and references['input_sha256']==projection.INPUT_SHA,'CHANNEL_REFERENCE_SCHEMA')
    for rank,row in enumerate(references['ranks']):
        raw,receipt=projection.segment_bytes(projection.MODEL,rank)
        need(row['rank']==rank and row['weight_receipt']==receipt,'SOURCE_WEIGHT_RECEIPT')
        need(len(row['channels'])==len({r['channel'] for r in row['channels']}) and all(0<=r['channel']<6144 for r in row['channels']),'CHANNEL_REFERENCE_SET')
        del raw
    total=sum(M*len(row['channels'])*2+N*2*2 for row in references['ranks'])*6
    need(total==references['planned_raw_snapshot_bytes'],'RAW_SNAPSHOT_BUDGET')
    return dict(schema=SCHEMA,status='SOURCE_CPU_ONLY_NATIVE_UNBOUND',component_sha256=sha(Path(__file__).read_bytes()),
        base_projection_sha256=BASE_SHA,backend_API=dict(path=str(API),sha256=API_SHA),input_sha256=projection.INPUT_SHA,
        channel_references_sha256=sha((HERE/'channel-references.json').read_bytes()),checkpoint_shards=prior['checkpoint_shards'],
        orders=[list(order) for order in ORDERS],calls=24,raw_snapshots=72,raw_snapshot_bytes=total,
        source_device_tensor_peak_payload_bytes=N*K*6+M*K*6+M*N*6,
        memory_each_Torch_allocated_and_reserved_exclusive=MAX_BYTES,
        unmeasured_memory='BLAS allocations outside the Torch allocator remain unmeasured',
        bindings=BINDINGS,fixture_seconds=600,guardian_seconds=630,parent_SSH_seconds=660,
        actual_HIP_effect_of_strict_BF16_control='UNOBSERVED',model_loaded_weights_and_BLAS='UNOBSERVED',
        original_temporal_GEMM_inputs='NOT_RECONSTRUCTED',timing_or_quality_qualified=False,GPU_initialized=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.run:raise RuntimeError('UNBOUND_OWNED_PARENT_PROVIDER_IDENTITY_AND_MANIFEST_BEFORE_NATIVE_IMPORT')
    print(json.dumps(source_cpu(),indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__':main()
