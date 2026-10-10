#!/usr/bin/env python3
"""Unbound, numerical-only layer-0 BF16 projection placement component.

Default execution is stdlib CPU source inspection. The future reviewed BF16
owned runner supplies Torch/progress/persistence; this file adds no lifecycle.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
MODEL = Path('/models/GLM-5.3-Flash-FP8')
SOURCE = Path('/nix/store/h6wrps3l5p3syz9jikv7v4wa6mykldcv-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
REFERENCE = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/experiments/bf16-layout/component.py')
REFERENCE_SHA = '845fc61b2aa1c6b89daaece718540de70496f33981c21cf9e907fc33d7f1f774'
SOURCE_PINS = {
    'srt/models/glm5_next.py': '51ad45d9fd873ea16f1d0f3f9877bfd1b5a343dce9894bc6197d7df477ba14c8',
    'srt/layers/linear.py': '4d6cda3bf7b69403c3a4d11d6884eb825e474b4bc49277cf02f42b79f0f4cc47',
    'srt/layers/quantization/unquant.py': '9f071f09eba9522e8d2b3e26fa0f12c0a6564da22b8062d5c8a12df9db4202bb',
    'srt/layers/quantization/fp8.py': '5fac00543fd99aad8eb001e1b77381743c2bda764bcdabf82374a0b4abf6310c',
}
INDEX_SHA = '3c3f40366a53c3fd7974b4eab7881a365a98c2a4329150befebab99fe7c18b05'
HEADER_SHA = '4727368ca83ad19ddfea0bfcb0fbf4427087b5b0bf648968b863962454e85c15'
CONFIG_SHA = 'bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f'
INPUT_SHA = 'f28c8f14e396240e3d9beb0d8bfcaf1ca54c6a1c26630f05cb2a2ac705aced67'
PROVENANCE_SHA = 'e6083db95576900071294c8de4f04baabc2271f478fb7c6793b0afb9a3a36b8e'
PREFIX = 'model.language_model.layers.0.self_attn.'
# (checkpoint segment, global rows, local rows, column-sharded?)
SEGMENTS = (('q',8192,2048,True),('k',8192,2048,True),('v',8192,2048,True),
            ('b',64,16,True),('f_a',128,128,False),('g_a',128,128,False))
ROWS, N, K = (1024,448), 6416, 4096
ORDERS = ((1024,448),(448,1024),(448,1024),(1024,448))
MAX_BYTES = 1 << 30
SCHEMA = 'GLM53_BF16_PROJECTION_PLACEMENT_SOURCE_V1'
# Root must supply/review these before adapting the existing owned runner. A
# shell campaign-lock flag is deliberately insufficient to bind this draft.
BINDINGS = dict(owned_parent_sha256=None,execution_runtime=None,
                loaded_HIP_identity_contract=None,loaded_Torch_provider=None,
                private_manifest_sha256=None)


def sha(raw): return hashlib.sha256(raw).hexdigest()


def checked(path, digest):
    raw=Path(path).read_bytes()
    if sha(raw)!=digest: raise RuntimeError('SOURCE_PIN_MISMATCH')
    return raw


def segment_bytes(model, rank):
    if type(rank) is not int or rank not in range(4): raise RuntimeError('TP_RANK')
    index=json.loads(checked(model/'model.safetensors.index.json',INDEX_SHA))['weight_map']
    blocks=[]; receipts=[]
    for segment,global_rows,local_rows,sharded in SEGMENTS:
        name=PREFIX+segment+'_proj.weight'; path=model/index[name]
        with path.open('rb') as stream:
            length=struct.unpack('<Q',stream.read(8))[0]; header=stream.read(length)
            if length!=160856 or sha(header)!=HEADER_SHA: raise RuntimeError('CHECKPOINT_HEADER')
            tensor=json.loads(header)[name]
            if tensor['dtype']!='BF16' or tensor['shape']!=[global_rows,K]: raise RuntimeError('CHECKPOINT_TYPE_SHAPE')
            begin,end=tensor['data_offsets']
            if end-begin!=global_rows*K*2: raise RuntimeError('CHECKPOINT_EXTENT')
            start=rank*local_rows if sharded else 0
            stream.seek(8+length+begin+start*K*2); raw=stream.read(local_rows*K*2)
        if len(raw)!=local_rows*K*2: raise RuntimeError('CHECKPOINT_SHORT_READ')
        blocks.append(raw)
        receipts.append(dict(segment=segment,tensor=name,path=str(path),header_sha256=HEADER_SHA,
            dtype='BF16',global_shape=[global_rows,K],checkpoint_data_offsets=[begin,end],
            checkpoint_first_row=start,local_rows=local_rows,fused_first_row=sum(len(b)//(K*2) for b in blocks[:-1]),
            shard_sha256=sha(raw)))
    weight=b''.join(blocks)
    if len(weight)!=N*K*2: raise RuntimeError('FUSED_WEIGHT_EXTENT')
    return weight,dict(rank=rank,shape=[N,K],stride=[K,1],segments=receipts,fused_weight_sha256=sha(weight),
                       transform='Raw BF16 row concatenation; no quantization, dequantization, scale, transpose or repack')


def input_bytes():
    raw=checked(HERE/'data/input-row-bf16.bin',INPUT_SHA)
    if len(raw)!=K*2: raise RuntimeError('INPUT_ROW_EXTENT')
    return raw


def raw_compare(first, second):
    if len(first)!=len(second) or len(first)%2: raise RuntimeError('BF16_COMPARISON_EXTENT')
    a=[w[0] for w in struct.iter_unpack('<H',first)]; b=[w[0] for w in struct.iter_unpack('<H',second)]
    changed=[i for i,(u,v) in enumerate(zip(a,b,strict=True)) if u!=v]
    def value(w): return struct.unpack('<f',struct.pack('<I',w<<16))[0]
    nan=lambda w:(w&0x7f80)==0x7f80 and (w&0x7f)!=0
    finite_deltas=[abs(value(a[i])-value(b[i])) for i in changed if (a[i]&0x7f80)!=0x7f80 and (b[i]&0x7f80)!=0x7f80]
    return dict(elements=len(a),bits_differing=len(changed),bitexact=not changed,
                max_abs_finite_difference=max(finite_deltas,default=0.0),
                nan_positions_exact=all(nan(u)==nan(v) for u,v in zip(a,b,strict=True)),
                nan_payload_differing=sum(nan(u) and nan(v) and u!=v for u,v in zip(a,b,strict=True)),
                signed_zero_differing=sum((u&0x7fff)==0 and (v&0x7fff)==0 and u!=v for u,v in zip(a,b,strict=True)),
                segment_bits_differing={s:sum(first_row<=i<first_row+rows for i in changed)
                    for s,first_row,rows in [('q',0,2048),('k',2048,2048),('v',4096,2048),('b',6144,16),('f_a',6160,128),('g_a',6288,128)]},
                first_sha256=sha(first),second_sha256=sha(second),numerical_quality='UNASSESSED')


def snapshot(torch, output, rows):
    # Complete and copy immediately, before any later call/allocator reuse.
    copied=[output[row].detach().cpu().clone() for row in rows]
    return [value.view(torch.int16).numpy().tobytes() for value in copied]


def bounded_memory(native, torch):
    memory=native.check_memory(torch)
    if torch.cuda.memory_allocated()>=MAX_BYTES or torch.cuda.memory_reserved()>=MAX_BYTES:
        raise RuntimeError('PROJECTION_MEMORY_BOUND')
    return memory


def native_cases(torch, native, report, progress, out, persist, save_rows):
    """Future owned runner only; Torch/initialized device/lifecycle supplied.

    Four ranks are independent numerical shard cases on the existing single
    node, not four distributed processes. No timing or model equivalence.
    """
    report.update(schema=SCHEMA,scope='BF16 F.linear placement/repetition diagnostic, not timing or quality',
                  correctness=[],dispatches=[],source_pins=SOURCE_PINS,
                  model_loaded_weight_identity='UNOBSERVED',model_BLAS_solution_identity='UNOBSERVED',
                  loaded_Torch_version=str(torch.__version__),loaded_Torch_path=str(torch.__file__))
    seed=torch.frombuffer(bytearray(input_bytes()),dtype=torch.bfloat16).clone()
    for rank in range(4):
        with progress.stage(f'projection-rank{rank}-load'):
            raw,weight_receipt=segment_bytes(MODEL,rank)
            weight=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(N,K).clone().to('cuda')
            del raw
            inputs={m:seed.repeat(m,1).to('cuda') for m in ROWS}
            if weight.stride()!=(K,1) or any(x.stride()!=(K,1) for x in inputs.values()): raise RuntimeError('ORIGINAL_LAYOUT')
            for m,rows in ((1024,(447,1023)),(448,(447,))):
                if any(v!=input_bytes() for v in snapshot(torch,inputs[m],rows)): raise RuntimeError('INPUT_PLACEMENT_BITS')
            if sha(weight.detach().cpu().view(torch.int16).numpy().tobytes())!=weight_receipt['fused_weight_sha256']:
                raise RuntimeError('GPU_WEIGHT_BITS')
            first={}; rank_cases=[]
            for repetition,order in enumerate(ORDERS):
                pair={}
                for m in order:
                    with progress.stage(f'projection-rank{rank}-rep{repetition}-M{m}'):
                        output=torch.nn.functional.linear(inputs[m],weight)
                        if tuple(output.shape)!=(m,N) or output.dtype!=torch.bfloat16 or output.stride()!=(N,1):
                            raise RuntimeError('FUSED_OUTPUT_SHAPE_DTYPE_STRIDE')
                        selected=snapshot(torch,output,(447,1023) if m==1024 else (447,))
                        del output
                        # Durable raw evidence precedes later calls and buffer reuse.
                        stored=save_rows(rank,repetition,m,(447,1023) if m==1024 else (447,),selected)
                        pair[m]=selected
                        same_geometry=None if m not in first else [raw_compare(a,b) for a,b in zip(first[m],selected,strict=True)]
                        first.setdefault(m,selected)
                        record=dict(rank=rank,repetition=repetition,call_rows=m,physical_rows=[447,1023] if m==1024 else [447],
                            input_row_sha256=INPUT_SHA,weight_sha256=weight_receipt['fused_weight_sha256'],
                            output_rows_sha256=[sha(v) for v in selected],repeat_vs_first=same_geometry,
                            saved_output_rows=stored,
                            within_call=raw_compare(*selected) if m==1024 else None)
                        rank_cases.append(record);report['correctness'].append(record)
                        # Save bytes, offsets and hashes before memory checks or
                        # a following native call can interrupt collection.
                        persist(out,report)
                        report.setdefault('memory',{})['current']=bounded_memory(native,torch);persist(out,report)
                comparison=dict(rank=rank,repetition=repetition,order=list(order),
                    M1024_row447_vs_M448_row447=raw_compare(pair[1024][0],pair[448][0]),
                    M1024_row1023_vs_M448_row447=raw_compare(pair[1024][1],pair[448][0]))
                report.setdefault('shape_comparisons',[]).append(comparison);persist(out,report)
            if sha(weight.detach().cpu().view(torch.int16).numpy().tobytes())!=weight_receipt['fused_weight_sha256']:
                raise RuntimeError('WEIGHT_MUTATED')
            report['dispatches'].append(dict(**weight_receipt,input_shapes=[[m,K] for m in ROWS],
                input_strides=[[K,1] for _ in ROWS],output_shape_columns=N,output_stride=[N,1],
                operation='torch.nn.functional.linear(x,weight), bias=None',calls=8,
                selected_output_rows_cloned_before_following_calls=True,
                all_other_input_rows='Identical captured row repeated; original full temporal GEMM inputs are not reconstructed'))
            del weight,inputs,first,pair,selected,rank_cases
            torch.cuda.empty_cache();bounded_memory(native,torch);persist(out,report)
    if len(report['correctness'])!=32 or len(report['shape_comparisons'])!=16 or len(report['dispatches'])!=4:
        raise RuntimeError('PLACEMENT_CASE_INVENTORY')
    report.update(status='NUMERICAL_COMPONENT_COLLECTED',timing='NOT_COLLECTED',model_quality='UNASSESSED',
                  projection_cause='UNASSIGNED',original_capture_mutated=False)
    persist(out,report)


def source_cpu():
    checked(REFERENCE,REFERENCE_SHA)
    for name,pin in SOURCE_PINS.items(): checked(SOURCE/name,pin)
    config=json.loads(checked(MODEL/'config.json',CONFIG_SHA))
    if 'model.layers.0.self_attn.fused_qkvbfg_a_proj' not in config['quantization_config']['modules_to_not_convert']:
        raise RuntimeError('BF16_CHECKPOINT_EXCLUSION')
    input_bytes()
    provenance=json.loads(checked(HERE/'provenance.json',PROVENANCE_SHA))
    if provenance['input_sha256']!=INPUT_SHA or sorted(row['rank'] for row in provenance['captured_ranks'].values())!=[0,1,2,3]:
        raise RuntimeError('CAPTURE_PROVENANCE')
    inventories=[segment_bytes(MODEL,rank)[1] for rank in range(4)]
    return dict(schema=SCHEMA,status='SOURCE_CPU_ONLY_NATIVE_UNBOUND',component_sha256=sha(Path(__file__).read_bytes()),
        input_row_sha256=INPUT_SHA,input_bytes=K*2,checkpoint_index_sha256=INDEX_SHA,checkpoint_header_sha256=HEADER_SHA,
        provenance_sha256=PROVENANCE_SHA,
        config_sha256=CONFIG_SHA,source_root=str(SOURCE),source_pins=SOURCE_PINS,checkpoint_shards=inventories,
        bindings=BINDINGS,orders=[list(order) for order in ORDERS],calls=32,shape_comparisons=16,
        referenced_owned_component=dict(path=str(REFERENCE),sha256=REFERENCE_SHA),
        exact_device_tensor_payload_bytes=N*K*2+(1024+448)*K*2+1024*N*2,
        allocation_workspace_caveat='Payload excludes BLAS workspaces/allocator reserve; actual allocated and reserved each must remain below1GiB',
        GPU_initialized=False,native_run=False,model_loaded_weights_and_BLAS_identity='UNOBSERVED',
        timing_or_quality_qualified=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',help='Refused: unbound prospective native component')
    args=parser.parse_args()
    if args.run: raise RuntimeError('UNBOUND_OWNED_PARENT_PROVIDER_AND_IDENTITY_BEFORE_NATIVE_IMPORT')
    print(json.dumps(source_cpu(),indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__': main()
