#!/usr/bin/env python3
"""Focused CPU contracts; no native capture/equality claim."""
import ast
import builtins
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE=Path(__file__).resolve().parent


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec); spec.loader.exec_module(obj); return obj


P=load('capture_source_plan',HERE/'glm53-layer-input-capture-plan.py')


class CaptureContracts(unittest.TestCase):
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
