"""Saved-only layer0 localization and conditional checkpoint dot reference.

Stdlib only: no model, Torch, native library, GPU, network or lease execution.
This supplements, and does not rewrite, the completed capture-v4 receipt.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct

G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
RUN=G/'runs/codex-layer-input-capture-v4'
ROOT=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
MODEL=Path('/models/GLM-5.3-Flash-FP8')
SOURCE=Path('/nix/store/h6wrps3l5p3syz9jikv7v4wa6mykldcv-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
PINS={
 'srt/models/glm5_next.py':'51ad45d9fd873ea16f1d0f3f9877bfd1b5a343dce9894bc6197d7df477ba14c8',
 'srt/layers/linear.py':'4d6cda3bf7b69403c3a4d11d6884eb825e474b4bc49277cf02f42b79f0f4cc47',
 'srt/layers/quantization/fp8.py':'5fac00543fd99aad8eb001e1b77381743c2bda764bcdabf82374a0b4abf6310c',
 'srt/layers/quantization/unquant.py':'9f071f09eba9522e8d2b3e26fa0f12c0a6564da22b8062d5c8a12df9db4202bb',
 'srt/layers/attention/linear/kda_backend.py':'314aea6fa5b845db41aa91e953fc848c4d7427b3fe749083fba9a3f0a44241e6',
 'srt/layers/attention/linear/kernels/kda_triton.py':'250b1f196a24acdcdaccedad6f8c367c05f88bde2370c93e8b57810a83fd7e89',
 'kernels/ops/attention/fla/kda.py':'5d0e0922583c158634cd8093c987c4a73aa0d28fcd52fd9d244de1956b55ceeb',
 'kernels/ops/attention/fla/chunk_delta_h.py':'c78a670b0240dac410e9f045ccc39cd8a2791f9fb2d98936ac1deb478b7dfebd',
 'srt/managers/glm53_layer_input_capture.py':'f98d904d52ac8bed222bba6f865739e558c18a52917a920d78e17ba99eb82749',
}


def sha(raw):return hashlib.sha256(raw).hexdigest()
def pin(path,expected):
    raw=path.read_bytes();assert sha(raw)==expected,str(path);return raw
def bf16(word):return struct.unpack('<f',struct.pack('<I',word<<16))[0]
def words(raw):return [v[0] for v in struct.iter_unpack('<H',raw)]
def ordered(word):return 0x8000-(word&0x7fff) if word&0x8000 else 0x8000+word


def exact_round_bf16(value):
    # Use an approximate exponent only to find adjacent representable numbers;
    # choose the nearest and resolve ties with exact integer-rational arithmetic.
    high=struct.unpack('<I',struct.pack('<f',float(value)))[0]>>16
    candidates=[w for w in range(max(0,high-2),min(65536,high+3)) if math.isfinite(bf16(w))]
    return min(candidates,key=lambda w:(abs(Fraction.from_float(bf16(w))-value),w&1))


def compare(reader,a,b):
    x,y=words(a['raw']),words(b['raw']);changed=[i for i,(u,v) in enumerate(zip(x,y,strict=True)) if u!=v]
    return dict(**reader.delta(a,b),elements=len(x),different_elements=len(changed),
        ordered_BF16_step_histogram=dict(sorted(Counter(abs(ordered(x[i])-ordered(y[i])) for i in changed).items())),
        regions_2048=[sum(j<=i<j+2048 for i in changed) for j in range(0,len(x),2048)])


def selected(reader,host,rank,receipt,plan):
    directory=RUN/'captures'/host;binary=pin(directory/'samples.bin',receipt['ranks'][host]['binary_sha256'])
    records=pin(directory/'samples.jsonl',receipt['ranks'][host]['records_sha256'])
    fields={};metadata={}
    for line in records.splitlines():
        record=json.loads(line)
        if record['kind']=='source':
            assert record['rank']==rank and record['plan_sha256']==reader.digest(plan)
            assert record['applied_source_sha256']==plan['applied_source_sha256']
            continue
        if record.get('layer')!=0:continue
        packet=binary[record['offset']:record['offset']+record['bytes']]
        assert len(packet)==record['bytes'] and sha(packet)==record['sha256']
        indices={}
        for field in record['fields']:
            if field.get('absent'):continue
            raw=reader.field_bytes(packet,field,metadata=record['kind']=='kda_cache_metadata')
            sample=field['sample']
            if sample is None:indices[field['name']]=list(reader.values(raw,field['dtype']));continue
            key=(sample['case'],sample['position'],record['kind'],field['name']);assert key not in fields
            fields[key]=dict(raw=raw,field=field,context=record['context'])
        if record['kind']=='kda_cache_metadata':
            for peer in record['context']['peers']:
                for case in plan['cases']:
                    if peer['rid_sha256']!=case['rid_sha256']:continue
                    for position in case['positions']:
                        if peer['prefix']<=position<peer['prefix']+peer['extend']:
                            metadata[(case['label'],position)]=dict(gpu_indices=indices,host_flags=record['backend_host_flags'])
    return fields,metadata


def audit():
    receipt_path=ROOT/'lib/bench/results/glm53-layer-input-capture-actual-v4.json'
    receipt=json.loads(pin(receipt_path,'fbb2b93773555b5a2ddf094e0f2e384fc323757b91c2209feafc36a8d9883fe9'))
    reader_path=ROOT/'lib/bench/glm53-layer-input-capture-read-v4.py'
    pin(reader_path,'70271563b44dfe2f06ae9d518cdc2ac757df3979a383ce1a3ced4760d7e4c16d')
    spec=importlib.util.spec_from_file_location('saved_capture_reader_CPU',reader_path)
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    for name,digest in PINS.items():pin(SOURCE/name,digest)
    plan_path=RUN/'capture-plan.json';plan=json.loads(pin(plan_path,receipt['evidence_sha256'][str(plan_path)]))
    config=json.loads(pin(MODEL/'config.json',plan['model_config_sha256']))
    assert 'model.layers.0.self_attn.fused_qkvbfg_a_proj' in config['quantization_config']['modules_to_not_convert']
    index_path=MODEL/'model.safetensors.index.json'
    index=json.loads(pin(index_path,'3c3f40366a53c3fd7974b4eab7881a365a98c2a4329150befebab99fe7c18b05'))['weight_map']
    checkpoint={};headers={}
    for segment in ('q','k','v'):
        name=f'model.language_model.layers.0.self_attn.{segment}_proj.weight';path=MODEL/index[name]
        with path.open('rb') as stream:
            length=struct.unpack('<Q',stream.read(8))[0];raw=stream.read(length)
        assert sha(raw)=='4727368ca83ad19ddfea0bfcb0fbf4427087b5b0bf648968b863962454e85c15'
        tensor=json.loads(raw)[name];assert tensor['dtype']=='BF16' and tensor['shape']==[8192,4096]
        checkpoint[segment]=(path,8+length+tensor['data_offsets'][0])
        headers[segment]=dict(path=str(path),name=name,header_sha256=sha(raw),header_bytes=length,**tensor)
    ranks={}
    for host,rank in reader.RANKS.items():
        fields,metadata=selected(reader,host,rank,receipt,plan)
        def row(case,pos,stage,name):return fields[(case,pos,stage,name)]
        result={}
        for position,targets in [(1023,('partial-seed','partial-aligned-seed1024','partial-packed1024-seed')),
                                 (1276,('partial-cached-branch','partial-aligned-cached','partial-packed1024-cached'))]:
            for target in targets:
                a=row('partial-fresh-a',position,'kda_projection_rows','qkv');b=row(target,position,'kda_projection_rows','qkv')
                sample=b['field']['sample'];peer=b['context']['peers'][sample['peer']]
                result[f'{position}:{target}']=dict(geometry=dict(batch_size=b['context']['batch_size'],
                    logical_tokens=b['context']['logical_tokens'],physical_tokens=b['context']['physical_tokens'],
                    prefix=peer['prefix'],extend=peer['extend'],sample_row=sample['physical_row'],
                    original_stride=b['field']['original_stride'],original_shape=b['field']['original_shape']),
                    attn_fields_equal={name:row('partial-fresh-a',position,'attn_input',name)['raw']==row(target,position,'attn_input',name)['raw']
                        for name in ('hidden','residual','h_res','h_post')},
                    projection={name:compare(reader,row('partial-fresh-a',position,'kda_projection_rows',name),row(target,position,'kda_projection_rows',name))
                        for name in ('qkv','beta','forget','norm_gate')},
                    core=compare(reader,row('partial-fresh-a',position,'kda_core_rows','core'),row(target,position,'kda_core_rows','core')),
                    source_derived_chunk_selector=dict(chunk_size=64,chunks=math.ceil(b['context']['logical_tokens']/64),
                        B=1,heads=16,intra_small_grid=math.ceil(b['context']['logical_tokens']/64)*16<=256,
                        native_flag_observed=False),
                    metadata=metadata[(target,position)])
        result['seed_vs_packed_QKV_and_core_bitexact']=all(row('partial-seed',1023,stage,name)['raw']==row('partial-packed1024-seed',1023,stage,name)['raw']
            for stage,name in [('kda_projection_rows','qkv'),('kda_core_rows','core')])
        result['cached_vs_packed_core_bitexact']=row('partial-cached-branch',1276,'kda_core_rows','core')['raw']==row('partial-packed1024-cached',1276,'kda_core_rows','core')['raw']
        a=words(row('partial-fresh-a',1023,'kda_projection_rows','qkv')['raw']);b=words(row('partial-seed',1023,'kda_projection_rows','qkv')['raw'])
        input_row=row('partial-fresh-a',1023,'attn_input','hidden')['raw'];x=list(reader.values(input_row,'torch.bfloat16'));assert len(x)==4096
        dots=[]
        for channel,(u,v) in enumerate(zip(a,b,strict=True)):
            if u==v:continue
            segment=('q','k','v')[channel//2048];global_row=rank*2048+channel%2048
            path,offset=checkpoint[segment]
            with path.open('rb') as stream:stream.seek(offset+global_row*8192);raw=stream.read(8192)
            assert len(raw)==8192;w=list(reader.values(raw,'torch.bfloat16'));assert all(map(math.isfinite,w))
            exact=sum((Fraction.from_float(vx)*Fraction.from_float(vw) for vx,vw in zip(x,w,strict=True)),Fraction())
            rounded=exact_round_bf16(exact)
            dots.append(dict(local_QKV_channel=channel,checkpoint_segment=segment,checkpoint_global_row=global_row,
                checkpoint_row_sha256=sha(raw),captured_input_row_sha256=sha(input_row),exact_dot_float64=float(exact),
                exact_dyadic_round_BF16_word=rounded,cold_word=u,seed_and_packed_word=v,
                cold_correctly_rounded_exact_dot=u==rounded,seed_correctly_rounded_exact_dot=v==rounded,
                cold_absolute_exact_dot_error=float(abs(Fraction.from_float(bf16(u))-exact)),
                seed_absolute_exact_dot_error=float(abs(Fraction.from_float(bf16(v))-exact))))
        result['conditional_checkpoint_dot_references']=dots;ranks[host]=dict(rank=rank,**result)
    return dict(schema='GLM53_LAYER_CAPTURE_PROJECTION_SAVED_AUDIT_V4',status='SAVED_BYTES_AND_SOURCE_LOCALIZATION_ONLY',
        audit_source_sha256=sha(Path(__file__).read_bytes()),original_receipt=dict(path=str(receipt_path),sha256=sha(receipt_path.read_bytes())),
        plan=dict(path=str(plan_path),file_sha256=sha(plan_path.read_bytes()),canonical_plan_sha256=reader.digest(plan)),
        reader=dict(path=str(reader_path),sha256=sha(reader_path.read_bytes())),source_root=str(SOURCE),source_pins=PINS,
        capture_files={host:dict(binary_sha256=receipt['ranks'][host]['binary_sha256'],records_sha256=receipt['ranks'][host]['records_sha256']) for host in reader.RANKS},
        checkpoint_index_sha256=sha(index_path.read_bytes()),checkpoint_headers=headers,ranks=ranks,
        exact_dot_scope='Exact dyadic BF16 captured row times original checkpoint shard; executed weight identity/BLAS solution/pointer/complete GEMM not captured',
        full_temporal_inputs_conv_histories_initial_states_or_GPU_kernel_identifiers_captured=False,
        capture_perturbation='Blocking D2H copies,2992 per rank; no paired disabled capture numerical run',
        branch_quantization_reduction_state_capture_cause='UNASSIGNED',model_quality_or_timing_qualified=False,
        native_Torch_GPU_network_fleet_lease_execution=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    out=args.out
    assert not out.exists() and not out.is_symlink() and not any(p.is_symlink() for p in out.parents)
    assert not out.resolve().is_relative_to('/nix/store') and not out.resolve().is_relative_to(RUN)
    value=audit()
    with out.open('x') as stream:stream.write(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=value['status'],report_sha256=sha(out.read_bytes()),ranks=len(value['ranks']))))


if __name__=='__main__':main()
