#!/usr/bin/env python3
"""Local historical source/CPU reproductions; never infer live enablement or grouping."""
from array import array
import argparse
import ast
import copy
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import types
from types import SimpleNamespace as NS

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ASSETS=HERE.parent/'glm53-moe-decode-operands-v2'
SITE=Path('/nix/store/9dwlgp9bzb16p1xz0jp3bw3x59ya1v8z-sglang-rocm-gfx1151-moe-operands-0.5.20/lib/python3.13/site-packages/sglang')
SAVED=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-moe-operand-capture-v1')
SURROGATE_SHA='3385a7dadf80300099473548c65686bf09f41b7b14e84a5d652027996a7be693'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module

def sealed():
    assert sha(ASSETS/'test-producer.py')==SURROGATE_SHA
    t=load(ASSETS/'test-producer.py','actual_cpu_packet_surrogates')
    original_plan=json.loads((SAVED/'operand-plan.json').read_bytes())
    fixture=json.loads((SAVED/'src/requests.json').read_bytes())
    assert original_plan['cohorts']==fixture['collector_cohorts']
    assert {n:sha(SITE/n) for n in original_plan['source_sha256']}==original_plan['source_sha256']
    mod=load(SITE/'srt/managers/glm53_moe_decode_operands.py','actual_installed_moe_observer');mod.ENABLED=True
    rows=[]
    with tempfile.TemporaryDirectory() as directory:
        plan=copy.deepcopy(original_plan);plan['capture_root']=directory;mod._plan=plan
        runner=NS(server_args=NS(disable_cuda_graph=True),is_draft_worker=False,
            ps=NS(tp_rank=0,tp_size=4,attn_tp_size=4,pp_size=1,dp_size=1,attn_dp_size=1,attn_dcp_size=1,moe_ep_size=1,moe_dp_size=1,attn_cp_size=1),
            model_config=NS(dtype='torch.bfloat16',hf_text_config=NS(mhc=True,hidden_size=4096,num_hidden_layers=45,hc_mult=4)))
        sys.modules['torch']=t.TORCH
        try:
            prepare,run,calls=t.hook_surfaces(SITE,mod)
            for case in fixture['cohorts']:
                native=case['native_batch'];m=case['actual_M'];peers=[]
                for row,rid in enumerate(native['rid']):
                    peers.append(NS(rid=rid,cache_salt=native['cache_salt'][row],origin_input_ids=array('i',native['input_ids'][row]),
                        kv=NS(req_pool_idx=row+1,mamba_last_track_idx=None,mamba_last_track_seqlen=0)))
                batch=NS(reqs=peers,spec_algorithm=NS(is_none=lambda:True))
                bound=next(c for c in plan['cohorts'] if c['label']==case['label'])
                warm=copy.deepcopy(batch);warm.reqs[0].rid=case['warmups'][0]['rid']
                def forward(step,decode=True):
                    return NS(batch_size=m,seq_lens_cpu=t.integers([len(req.origin_input_ids)+1+step for req in peers],device='cpu'),
                        input_ids=t.integers([100+row+step for row in range(m)]),positions=t.integers([len(req.origin_input_ids)+step for req in peers]),
                        req_pool_indices=t.integers(list(range(1,m+1))),spec_info=None,forward_mode=NS(is_decode=lambda:decode),can_run_tbo=False,attn_tp_sequence_sharded=False)
                assert prepare(warm,forward(0),runner) is None
                assert prepare(batch,forward(0,False),runner) is None
                for step in range(4):
                    fwd=forward(step);packet=prepare(batch,fwd,runner)
                    assert packet is not None and packet['step']==step and packet['M']==m
                    assert {p['rid_sha256'] for p in packet['peers']}=={p['rid_sha256'] for p in bound['peers']}
                    for layer in range(3,45):
                        ids=t.integers(list(range(256,256+m*8)),'torch.int32');ids.shape=(m,8);ids.ndim=2;ids.strides=(8,1)
                        weights=t.Tensor((m,8),'torch.float32',struct.pack('<f',.125)*(m*8))
                        run(layer,fwd,t.zeros((m,4096),'torch.bfloat16'),ids,weights)
                assert prepare(batch,forward(4),runner) is None
                rows.append(dict(cohort=case['label'],actual_M=m,exact_sealed_RID_origin_salt_binding=True,selected_decode_steps=4))
            assert mod._writer.complete and mod._writer.transfers==784 and mod._writer.bytes==3564480
            assert calls==['original_quantizer_call','unchanged_GEMV_launch']*672
            return dict(schema='GLM53_MOE_CALLBACK_SEALED_FIXTURE_CPU_DIAGNOSIS_V1',status='PASS_CALLBACKS_ON_ELIGIBLE_CPU_SURROGATE_FORWARDS',cohorts=rows,
                actual_installed_sources_match_plan=True,temporary_complete_writer_created=True,route_dispatches=672,transfers=784,payload_bytes=3564480,
                selected_functions='Installed full prepare; actual ForwardBatch attachment if-block; actual GLM layer with-context; actual fused sequence prefix and invoke body',
                assumptions='ENABLED explicitly true; injected validated plan with fresh temporary capture_root; CPU-simulated DECODE grouping, position/seq_len and topology; quantizer/kernel surrogates',
                live_callback_execution_and_grouping='NOT_ATTESTED',GPU_or_network_or_native_execution=False,
                original_plan_sha256=sha(SAVED/'operand-plan.json'),session_sha256=sha(SAVED/'session-long.json'))
        finally:del sys.modules['torch']

def eager():
    paths={k:SITE/'srt/model_executor'/v for k,v in {'forward':'forward_batch_info.py','eager':'runner/eager_runner.py','registry':'cuda_graph_buffer_registry.py'}.items()}
    pins={'forward':'931883a01b778f15ceacab1a5f453308c49a2f9f5bc8336ae2b47081b92468a8',
          'eager':'9868a79ab6c7f637a88659caa6beba50006dba557ce916e65b940b13daf37683',
          'registry':'585bdcbff8153ea7d48650843095fdfa3f8c9a57d9e933001240302763a58995'}
    assert all(sha(p)==pins[k] for k,p in paths.items())
    trees={k:ast.parse(p.read_bytes()) for k,p in paths.items()}
    fb=next(n for n in trees['forward'].body if isinstance(n,ast.ClassDef) and n.name=='ForwardBatch')
    fields=[copy.deepcopy(n) for n in fb.body if isinstance(n,ast.AnnAssign)]
    assert not any(n.target.id=='glm53_moe_decode_operands' for n in fields)
    module=types.ModuleType('CPU_forward_dataclass');module.__dict__['dataclass']=dataclasses.dataclass;sys.modules[module.__name__]=module
    c=ast.ClassDef(name='ForwardBatch',bases=[],keywords=[],body=fields,decorator_list=[ast.Name(id='dataclass',ctx=ast.Load())])
    def compile_fields():
        exec(compile(ast.fix_missing_locations(ast.Module(body=ast.parse('from __future__ import annotations').body+[c],type_ignores=[])),
            '<actual-ForwardBatch-fields-CPU>','exec'),module.__dict__)
    compile_fields();FB=module.ForwardBatch
    load_method=next(n for n in ast.walk(trees['eager']) if isinstance(n,ast.FunctionDef) and n.name=='load_batch')
    extract=next(n for n in ast.walk(trees['registry']) if isinstance(n,ast.FunctionDef) and n.name=='extract_buffer')
    scope={'replace':dataclasses.replace,'envs':NS(SGLANG_EAGER_INPUT_NO_COPY=NS(get=lambda:False))}
    exec(compile(ast.fix_missing_locations(ast.Module(body=ast.parse('from __future__ import annotations').body+[copy.deepcopy(load_method),copy.deepcopy(extract)],type_ignores=[])),
        '<actual-eager-and-registry-methods-CPU>','exec'),scope)
    metadata=object();packet={'CPU_fixture_packet':True}
    def instance(cls):return cls(forward_mode=NS(is_decode=lambda:True),batch_size=1,input_ids=NS(shape=(1,)),req_pool_indices=metadata,seq_lens=metadata,out_cache_loc=metadata,seq_lens_sum=14501)
    fwd=instance(FB);fwd.glm53_moe_decode_operands=packet;fwd.glm53_layer_input_capture=metadata
    calls=[];registry=NS(_slots={},fill_from=lambda *a,**k:calls.append(k))
    registry.extract_buffer=lambda **kwargs:scope['extract_buffer'](registry,**kwargs)
    runner=NS(_eager_registry=registry)
    normal=scope['load_batch'](runner,fwd)
    assert calls and normal is not fwd and getattr(normal,'glm53_moe_decode_operands',None) is None
    assert normal.glm53_layer_input_capture is metadata
    scope['envs'].SGLANG_EAGER_INPUT_NO_COPY.get=lambda:True
    no_copy=scope['load_batch'](runner,fwd)
    assert no_copy is not fwd and getattr(no_copy,'glm53_moe_decode_operands',None) is None
    fields.append(ast.parse('glm53_moe_decode_operands: object = None').body[0]);c.body=fields;compile_fields()
    fixed=instance(module.ForwardBatch);fixed.glm53_moe_decode_operands=packet
    assert scope['load_batch'](runner,fixed).glm53_moe_decode_operands is packet
    scope['envs'].SGLANG_EAGER_INPUT_NO_COPY.get=lambda:False
    assert scope['load_batch'](runner,fixed).glm53_moe_decode_operands is packet
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    return dict(schema='GLM53_MOE_EAGER_PACKET_COPY_CPU_DIAGNOSIS_V1',status='PROVED_SOURCE_PACKET_LOSS_IN_EAGER_FB_COPY',actual_declared_fields=len(fields)-1,
        default_registry_extract_drops_dynamic_packet=True,no_copy_replace_drops_dynamic_packet=True,existing_declared_layer_capture_survives=True,
        prospective_one_declared_field_preserves_same_packet_object_both_paths=True,source_sha256={str(p.relative_to(SITE)):sha(p) for p in paths.values()},
        source_lines=dict(field_declarations=[fb.lineno,fb.end_lineno],eager_load_batch=[load_method.lineno,load_method.end_lineno],registry_extract_buffer=[extract.lineno,extract.end_lineno]),
        assumptions='Actual declared field AST compiled as field-only standard dataclass; mixin/methods not imported; actual full load_batch/extract_buffer bodies; CPU shape-only inputs and empty slot registry, no GPU tensor copies',
        actual_failed_run_callback_execution='NOT_OBSERVED',causal_scope='Source defect sufficient to discard packet on normal eager decode; not proof that live ENABLED was true or this was the only cause',
        GPU_or_network_or_native_execution=False)

def main():
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group()
    group.add_argument('--sealed',action='store_true');group.add_argument('--eager',action='store_true');args=parser.parse_args()
    if args.sealed:result=sealed()
    elif args.eager:result=eager()
    else:result=dict(status='LOCAL_SOURCE_PLAN_ONLY',CPU_reproductions=['--sealed','--eager'],GPU_or_network_or_native_execution=False)
    print(json.dumps(result,sort_keys=True,indent=2))

if __name__=='__main__':main()
