#!/usr/bin/env python3
"""Focused CPU contracts; no native capture/equality claim."""
import ast
import builtins
import copy
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

sys.dont_write_bytecode = True
HERE=Path(__file__).resolve().parent


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec); spec.loader.exec_module(obj); return obj


P=load('capture_source_plan',HERE/'glm53-layer-input-capture-plan.py')


class CaptureContracts(unittest.TestCase):
    def test_prepare_with_installed_parallelstate_and_exact_selected_request_metadata(self):
        path=P.PACKAGE/'srt/distributed/parallel_state_wrapper.py'
        self.assertEqual(P.sha(path.read_bytes()),P.TOPOLOGY_PINS['srt/distributed/parallel_state_wrapper.py'])
        ps_module=load('capture_actual_parallelstate',path)
        ps=ps_module.ParallelState.trivial(tp_size=4,attn_tp_size=4)
        self.assertFalse(hasattr(ps,'moe_tp_size'))
        runtime_path=P.PACKAGE/'srt/runtime_context.py'
        self.assertEqual(P.sha(runtime_path.read_bytes()),P.TOPOLOGY_PINS['srt/runtime_context.py'])
        # Execute only these pure actual-source width functions, not the
        # runtime's imported dependency graph or any distributed initialization.
        source=runtime_path.read_text();tree=ast.parse(source);namespace={}
        for name in ('derive_attention_widths','derive_parallel_widths'):
            node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
            exec(compile(ast.get_source_segment(source,node),'<pinned-topology-widths>','exec'),namespace)
        widths=namespace['derive_parallel_widths'](tp_size=ps.tp_size,attn_cp_size=ps.attn_cp_size,
            attn_dp_size=ps.attn_dp_size,moe_ep_size=ps.moe_ep_size,moe_dp_size=ps.moe_dp_size,
            dcp_size=ps.attn_dcp_size,dcp_enabled=False)
        self.assertEqual(widths['moe_tp_size'],4)
        value,_=P.plan(Path('/tmp/capture-topology-source-cpu-only'))
        obj=load('capture_prepare_actual_shape',P.HELPER);obj.ENABLED=True;obj._plan=value
        request_helper=P.load('capture_prepare_real_requests',P.REQUEST_HELPER,P.REQUEST_SHA)
        fixture=request_helper.plan();seal=request_helper.sealed()
        parser=request_helper.load('capture_prepare_parser',request_helper.PARSER,request_helper.M.PARSER_SHA)
        requests={row['label']:request_helper.body(row,'scores','A','0',seal,parser)[1] for row in fixture['requests']}
        runner=NS(ps=ps,model_config=NS(hf_text_config=NS(mhc=True,hidden_size=4096,num_hidden_layers=45,hc_mult=4),dtype='torch.bfloat16'))
        mode=NS(is_decode=lambda:False,is_extend=lambda:True,is_target_verify=lambda:False)
        def inputs(label,start,end):
            body=requests[label]
            req=NS(rid=body['rid'],origin_input_ids=body['input_ids'],cache_salt=body['cache_salt'],
                kv=NS(req_pool_idx=1,mamba_last_track_seqlen=1024 if start else None,mamba_last_track_idx=0),
                mamba_branching_seqlen=None)
            batch=NS(reqs=[req],decoding_reqs=[],spec_algorithm=NS(is_none=lambda:True))
            forward=NS(forward_mode=mode,spec_info=None,can_run_tbo=False,extend_prefix_lens_cpu=[start],
                extend_seq_lens_cpu=[end-start],extend_num_tokens=end-start,input_ids=body['input_ids'][start:end])
            return batch,forward
        windows={'partial-fresh-a':[(0,1024),(1024,1277)],'partial-seed':[(576,1600)],
            'partial-aligned-seed1024':[(0,1024)],'partial-packed1024-seed':[(576,1024)],
            'partial-cached-branch':[(1024,1277)],'partial-aligned-cached':[(1024,1277)],
            'partial-packed1024-cached':[(1024,1277)]}
        count=0
        for label,ranges in windows.items():
            for start,end in ranges:
                batch,forward=inputs(label,start,end)
                packet=obj.prepare(batch,forward,runner)
                self.assertEqual(packet['logical_tokens'],end-start)
                self.assertEqual(packet['samples'][0]['physical_row'],packet['samples'][0]['position']-start)
                self.assertEqual(packet['peers'][0]['origin_sha256'],P.digest(requests[label]['input_ids']))
                count+=len(packet['samples'])
        self.assertEqual(count,8);self.assertIsNone(obj._writer)
        batch,forward=inputs('partial-packed1024-seed',576,1024)
        old=load('capture_failed_installed_prepare',Path('/nix/store/0qbajpwva5yjqrbxw0gbcsds10zwnn8d-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang/srt/managers/glm53_layer_input_capture.py'))
        self.assertEqual(P.sha(Path(old.__file__).read_bytes()),'d617ca7e8f3daabfca0ef5782de6cf427e9936bdfa0a63d01df07679071de177')
        old.ENABLED=True;old._plan=value
        with self.assertRaisesRegex(AttributeError,'moe_tp_size'):old.prepare(batch,forward,runner)
        for altered in (replace(ps,moe_ep_size=2),replace(ps,moe_dp_size=2),replace(ps,attn_cp_size=2),replace(ps,tp_size=2)):
            runner.ps=altered
            with self.assertRaises(AssertionError):obj.prepare(batch,forward,runner)
        runner.ps=ps;bad=copy.deepcopy(batch);bad.reqs[0].origin_input_ids[0]+=1
        with self.assertRaises(AssertionError):obj.prepare(bad,forward,runner)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_disabled_import_and_call_never_import_torch(self):
        original=builtins.__import__
        def forbidden(name,*args,**kwargs):
            if name.split('.')[0] in ('torch','triton'):
                raise AssertionError('CPU/default path attempted GPU package import')
            return original(name,*args,**kwargs)
        with patch.dict(os.environ,{},clear=True), patch('builtins.__import__',side_effect=forbidden):
            obj=load('capture_disabled',P.HELPER)
            self.assertFalse(obj.ENABLED)
            self.assertIsNone(obj.prepare(None,None,None))
            obj.record(None,None,None,None); obj.cache_metadata(None,None,None)
        self.assertIsNone(obj._writer)

    def test_real_packed_and_tail_row_mapping_and_shapes(self):
        obj=load('capture_mapping',P.HELPER)
        seed=dict(label='packed-seed',positions=[1023])
        rows,total=obj.positions([0,0],[448,576],[None,seed])
        self.assertEqual((rows,total),([],1024))
        rows,total=obj.positions([576],[1024],[seed])
        self.assertEqual((rows[0]['physical_row'],rows[0]['position'],total),(447,1023,1024))
        rows,total=obj.positions([576],[448],[seed])
        self.assertEqual((rows[0]['physical_row'],total),(447,448))
        rows,total=obj.positions([1024],[253],[dict(label='tail',positions=[1276])])
        self.assertEqual((rows[0]['physical_row'],total),(252,253))
        obj.validate_shape('layer_entry','hidden',(1024,4,4096),0)
        obj.validate_shape('attn_input','hidden',(256,4096),0)
        obj.validate_shape('kda_projection_rows','qkv',(1024,6144),0)
        obj.validate_shape('kda_core_rows','core',(1,1024,16,128),1)
        obj.validate_dtype('attn_input','h_res','torch.float32')
        obj.validate_dtype('kda_projection_rows','forget','torch.bfloat16')
        with self.assertRaises(AssertionError):obj.validate_dtype('attn_input','h_post','torch.bfloat16')
        with self.assertRaises(AssertionError):obj.validate_dtype('kda_projection_rows','forget','torch.float32')
        with self.assertRaises(AssertionError):obj.validate_shape('attn_input','hidden',(1024,6144),0)
        with self.assertRaises(AssertionError):obj.validate_shape('layer_entry','hidden',(1024,3,4096),0)
        with self.assertRaises(AssertionError):obj.positions([576],[448],[dict(label='bad',positions=[1024])])

    def test_exact_requests_source_additions_and_patch_application(self):
        value,diff=P.plan(Path('/tmp/glm53-layer-input-capture-cpu-only'))
        self.assertEqual(len(value['cases']),7)
        self.assertEqual(sum(len(c['positions']) for c in value['cases']),8)
        self.assertEqual(value['semantic_prefix1024_sha256'],'a20175b9ce4a8d3efdc0ee13feddd948d75de638385d83957b41b8a0146ad05a')
        self.assertEqual(value['sealed_output_ids_sha256'],'3604f9da8192d140aeb88dc16e7bf1717a1191d486e51bbcd1bd3009b9a16b0b')
        original,patched=P.patched_sources()
        for name,text in original.items():
            self.assertEqual(ast.dump(P.StripDiagnostic().visit(ast.parse(patched[name])),include_attributes=False),
                             ast.dump(ast.parse(text),include_attributes=False))
        changed=patched['srt/models/glm5_next.py'].replace('beta = beta.unsqueeze(0)','beta = beta.unsqueeze(0) + 0')
        self.assertNotEqual(ast.dump(P.StripDiagnostic().visit(ast.parse(changed)),include_attributes=False),
                            ast.dump(ast.parse(original['srt/models/glm5_next.py']),include_attributes=False))
        with tempfile.TemporaryDirectory(prefix='glm53-capture-source-cpu-') as directory:
            root=Path(directory)
            for name,text in original.items():
                path=root/'sglang'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
            result=subprocess.run(['patch','--batch','--fuzz=0','-p1'],input=diff,text=True,cwd=root,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertNotIn('offset',result.stdout);self.assertNotIn('fuzz',result.stdout)
            self.assertEqual({n:P.sha((root/'sglang'/n).read_bytes()) for n in patched},value['applied_source_sha256'])
        # Exact bounded hook order, including after the native KDA call and
        # before normalization; strip proof alone would not prove placement.
        model=patched['srt/models/glm5_next.py']
        self.assertLess(model.index("'kda_projection_rows'"),model.index('forget_gate = forget_gate.unsqueeze(0)'))
        self.assertLess(model.index('core_attn_out = self.attn('),model.index("'kda_core_rows'"))
        self.assertLess(model.index("'kda_core_rows'"),model.index('norm_gate = g_proj_states.unflatten'))
        backend=patched['srt/layers/attention/linear/kda_backend.py']
        start=backend.index('    def forward_extend(')
        self.assertLess(backend.index('_glm53_capture.cache_metadata',start),backend.index('conv_states = mamba_cache_params.conv',start))


if __name__=='__main__':unittest.main()
