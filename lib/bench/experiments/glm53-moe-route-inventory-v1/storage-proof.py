#!/usr/bin/env python3
"""Reproduce a conditional TP4 storage contract from source and header bytes, CPU only."""
import ast
import copy
from compression import zstd
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SOURCE = Path('/nix/store/h6wrps3l5p3syz9jikv7v4wa6mykldcv-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
HEADERS = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/roofline-audit/checkpoint-headers.json.zst')
HEADER_SHA = 'b12b9a105aedf2a4454ab8768fb7b69bea74b3cbec76254000ceb3da36562b08'
PINS = {
    'srt/layers/quantization/fp8.py': '5fac00543fd99aad8eb001e1b77381743c2bda764bcdabf82374a0b4abf6310c',
    'srt/layers/moe/fused_moe_triton/layer.py': '77db84d73ba480a48701db635e61ce3425143146b6bc9239b0fbfaf566d93932',
}

def sha(raw): return hashlib.sha256(raw).hexdigest()
def encoded(value): return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def allocation(source=SOURCE):
    """Execute the actual allocation method with shape-only objects; never import Torch."""
    raw = {p:(source/p).read_bytes() for p in (*PINS, 'srt/layers/moe/utils.py')}
    assert all(sha(raw[p]) == h for p,h in PINS.items())
    utils = ast.parse(raw['srt/layers/moe/utils.py'])
    size = copy.deepcopy(next(n for n in utils.body if isinstance(n, ast.FunctionDef) and n.name == 'get_moe_weight_sizes'))
    tree = ast.parse(raw['srt/layers/quantization/fp8.py'])
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Fp8MoEMethod')
    method = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'create_fp8_moe_weight_'))
    method.decorator_list = []
    removed = [n for n in method.body if isinstance(n, ast.ImportFrom)]
    assert len(removed) == 1 and removed[0].module == 'sglang.srt.layers.moe.fused_moe_triton'
    method.body = [n for n in method.body if n not in removed]
    def empty(*shape, dtype): return NS(shape=list(shape), dtype=dtype)
    torch = NS(float8_e4m3fn='F8_E4M3', float32='F32', uint8='U8', uint32='U32',
               empty=empty, ones=empty, zeros=empty, nn=NS(Parameter=lambda x,requires_grad:x))
    layer = NS(moe_runner_config=NS(is_gated=True))
    allocated = {}
    layer.register_parameter = lambda name,value:allocated.__setitem__(name,value)
    ns = dict(torch=torch, _use_hip_int4=False, _use_aiter=False, _is_hip=True,
              get_parallel=lambda:NS(tp_size=4), get_moe_padding_size=lambda unused:0,
              set_weight_attrs=lambda *args:None,
              FusedMoeWeightScaleSupported=NS(BLOCK=NS(value='block'), TENSOR=NS(value='tensor')))
    module = ast.Module(body=ast.parse('from __future__ import annotations').body+[size,method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), '<pinned-FP8-allocation-shape-only>', 'exec'), ns)
    quant = NS(weight_block_size=[128,128], activation_scheme='dynamic', is_checkpoint_fp8_serialized=True)
    ns['create_fp8_moe_weight_'](layer,288,4096,512,True,quant,False,True,False,'unused')
    actual = {k:dict(shape=v.shape,dtype=v.dtype) for k,v in allocated.items()}
    expected = dict(w13_weight=dict(shape=[288,1024,4096],dtype='F8_E4M3'),
                    w2_weight=dict(shape=[288,4096,512],dtype='F8_E4M3'),
                    w13_weight_scale_inv=dict(shape=[288,8,32],dtype='F32'),
                    w2_weight_scale_inv=dict(shape=[288,32,4],dtype='F32'))
    assert actual == expected
    # An actual method guard, rather than a second formula accepting any local size.
    try: ns['create_fp8_moe_weight_'](layer,288,4096,513,True,quant,False,True,False,'unused')
    except ValueError: pass
    else: raise AssertionError('Nonaligned local intermediate unexpectedly accepted')
    layer_tree = ast.parse(raw['srt/layers/moe/fused_moe_triton/layer.py'])
    partition = next(n for n in ast.walk(layer_tree) if isinstance(n, ast.Assign)
        and any(isinstance(t,ast.Attribute) and t.attr == 'intermediate_size_per_partition' for t in n.targets))
    assert ast.dump(partition.value) == ast.dump(ast.parse('intermediate_size // self.moe_tp_size',mode='eval').body)
    return dict(shapes=actual,source_sha256={p:sha(v) for p,v in raw.items()},
        source_sites=dict(allocation=[method.lineno,method.end_lineno],weight_sizes=[size.lineno,size.end_lineno],
                          intermediate_partition=partition.lineno),
        execution_scope='Actual source allocation method, one import removed, shape-only allocation/registration surrogates; no tensor allocation or Torch import')

def build():
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    proof = allocation()
    compressed = HEADERS.read_bytes(); assert sha(compressed) == HEADER_SHA
    raw = zstd.decompress(compressed); archive = json.loads(raw)
    assert archive['revision'] == 'eb9eb208eb0d988989d07a6a12d0fdeb5f52574a'
    config = archive['config']['text_config']; q = archive['config']['quantization_config']
    assert (config['hidden_size'],config['moe_intermediate_size'],config['n_routed_experts'],config['num_experts_per_tok']) == (4096,2048,288,8)
    assert q['weight_block_size'] == [128,128] and q['quant_method'] == 'fp8' and q['fmt'] == 'e4m3'
    header_layout = {
        'gate_proj.weight':('F8_E4M3',[2048,4096]), 'up_proj.weight':('F8_E4M3',[2048,4096]),
        'down_proj.weight':('F8_E4M3',[4096,2048]),
        'gate_proj.weight_scale_inv':('F32',[16,32]), 'up_proj.weight_scale_inv':('F32',[16,32]),
        'down_proj.weight_scale_inv':('F32',[32,16])}
    checked = []; samples = {}
    for layer in range(3,45):
        for expert in range(288):
            for suffix,(dtype,shape) in header_layout.items():
                key = f'model.language_model.layers.{layer}.mlp.experts.{expert}.{suffix}'
                header = archive['headers'][key]
                assert header['dtype'] == dtype and header['shape'] == shape
                checked.append([key,header])
                if layer in (3,24,44) and expert == 0: samples[key] = header
    matrices = {}
    for name,field,scale in (('gate_up','w13_weight','w13_weight_scale_inv'),('down','w2_weight','w2_weight_scale_inv')):
        weight_shape = proof['shapes'][field]['shape']; scale_shape = proof['shapes'][scale]['shape']
        matrices[name] = dict(weight_shape=weight_shape,scale_shape=scale_shape,
            weight_dtype='F8_E4M3',scale_dtype='F32',weight_bytes_per_expert=weight_shape[1]*weight_shape[2],
            scale_bytes_per_expert=scale_shape[1]*scale_shape[2]*4)
    weight = sum(m['weight_bytes_per_expert'] for m in matrices.values())
    scales = sum(m['scale_bytes_per_expert'] for m in matrices.values())
    assert (weight,scales,weight+scales) == (6291456,1536,6292992)
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    return dict(schema='GLM53_MOE_ROUTE_STORAGE_CONTRACT_V1',status='CPU_SOURCE_AND_HEADER_STORAGE_PROOF',
        source_proof=proof,checkpoint=dict(header_archive=dict(path=str(HEADERS),sha256=sha(compressed),
            decoded_sha256=sha(raw),decoded_bytes=len(raw)),revision=archive['revision'],
            checked_header_count=len(checked),checked_headers_canonical_sha256=sha(encoded(checked)),selected_headers=samples),
        matrices=matrices,per_expert=dict(FP8_weight_bytes=weight,FP32_scale_bytes=scales,total_bytes=weight+scales),
        conditions=['TP4, EP1, standard serialized FN/FP32 block128 layout, gated, no packing, no AITER padding, no EPLB/offload',
                    'Gate/up dimensions are checked by the captured dispatch; down dimensions are source/header-derived, not captured down tensors',
                    'Live loaded-weight identity and cache residency/transactions are not attested'],
        evidence_scope='Conditional logical expert-storage/reference inventory only; no physical traffic, bandwidth, roofline, or speed claim',
        GPU_or_network_or_native_execution=False)

if __name__ == '__main__':
    print(json.dumps(build(),sort_keys=True,indent=2))
