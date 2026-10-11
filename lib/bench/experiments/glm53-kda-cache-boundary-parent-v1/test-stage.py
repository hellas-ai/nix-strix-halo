#!/usr/bin/env python3
"""Only new stage bindings/refusal/schema checks, no actual lease or children."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def load():
    p=Path(__file__).resolve().parent/'stage.py'
    s=importlib.util.spec_from_file_location('focused_stage_test',p)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


class Stage(unittest.TestCase):
    def test_actual_build_plan_and_unchanged_run(self):
        a=load();m=a.controller();p=m.plan()
        self.assertEqual(len(p['file_pins']),30)
        self.assertEqual(p['runtime'],'/nix/store/9ffm10babqis2nc1kiazn7yql7126jvr-sglang-rocm-gfx1151-kda-cache-boundary-0.5.20')
        self.assertFalse(p['GPU_or_RDMA_initialization']);self.assertFalse(p['serving_mutations'])
        revised=m.reused_run_source
        for old,new in {'GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V2':a.SCHEMA+'_RESULT_V1',
          'PINNED_LAYER_CAPTURE_RUNTIME_STAGED':'PINNED_KDA_BOUNDARY_RUNTIME_STAGED',
          'FAILED_LAYER_CAPTURE_RUNTIME_STAGE':'FAILED_KDA_BOUNDARY_RUNTIME_STAGE'}.items():
            revised=revised.replace(new,old)
        self.assertEqual(ast.dump(ast.parse(revised)),ast.dump(ast.parse(m.reused_run_original)))
        row=dict(schema=a.SCHEMA+'_VERIFY_V1',files={n:True for n in p['file_pins']},
            GPU_or_RDMA_initialization=False,serving_mutations=False)
        m.verified(row,p)
        row['files'][next(iter(row['files']))]=1
        with self.assertRaises(AssertionError):m.verified(row,p)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'CPU-only-idle.json'
            values={n:0 for n in m.IDLE_KEYS}
            path.write_text(json.dumps(dict(loads=[values])))
            m.strict_idle(path)
            values[m.IDLE_KEYS[0]]=False
            path.write_text(json.dumps(dict(loads=[values])))
            with self.assertRaises(AssertionError):m.strict_idle(path)

    def test_unbound_wrong_hash_and_true_exit_refuse_before_ops(self):
        a=load()
        with patch.object(a,'BUILD_SHA',None):
            m=a.controller();self.assertTrue(m.plan()['binding_pending'])
            with patch.object(m,'load',side_effect=AssertionError('MUST_NOT_LOAD_OWNED_OR_LEASE')):
                with self.assertRaisesRegex(AssertionError,'ACTUAL_FOCUSED_BUILD_NOT_BOUND'):m.run()
        with patch.object(a,'BUILD_SHA','0'*64):
            with self.assertRaises(AssertionError):a.controller().plan()
        receipt=json.loads(a.BUILD.read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bad.json';receipt['actual_build_exit']=False;p.write_text(json.dumps(receipt))
            with patch.object(a,'BUILD',p),patch.object(a,'BUILD_SHA',a.sha(p)):
                with self.assertRaises(AssertionError):a.controller().plan()


if __name__=='__main__':unittest.main()
