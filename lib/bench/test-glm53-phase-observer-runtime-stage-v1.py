#!/usr/bin/env python3
"""Focused CPU checks, no child/lease, network or GPU initialization."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
PATH=Path(__file__).with_name('glm53-phase-observer-runtime-stage-v1.py')
spec=importlib.util.spec_from_file_location('phase_package_stage',PATH)
stage=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage)

def forbid(event,args):
    if event in ('subprocess.Popen','socket.connect','ctypes.dlopen','os.system'):
        raise AssertionError('Owned/live/native operation forbidden in source CPU checks')
    if event=='import' and args[0].split('.')[0] in ('torch','triton'):
        raise AssertionError('GPU library import forbidden')

sys.addaudithook(forbid)

class StageTests(unittest.TestCase):
    def test_unbound_or_wrong_build_refuses_before_owned_operations(self):
        with patch.object(stage,'BUILD_SHA',None):
            module=stage.controller();value=module.plan()
            self.assertTrue(value['binding_pending']);self.assertFalse(value['lease_or_child_opened'])
            with patch.object(module,'load',side_effect=AssertionError('No live loader permitted')) as loader:
                with self.assertRaisesRegex(AssertionError,'ACTUAL_PHASE_OBSERVER_BUILD_NOT_BOUND'):module.run()
                loader.assert_not_called()
        with patch.object(stage,'BUILD_SHA','0'*64):
            module=stage.controller()
            with patch.object(module,'load',side_effect=AssertionError('No live loader permitted')) as loader:
                with self.assertRaises(AssertionError):module.run()
                loader.assert_not_called()
        module=stage.controller();actual_read=module.read;original=actual_read(stage.BUILD)
        for field,value in (('schema','GLM53_MOE_DECODE_OBSERVER_BUILD_V1'),
                            ('actual_build_exit',False),('actual_build_exit',1),
                            ('phase_observer_enabled_by_default',0),('phase_observer_enabled_by_default',True),
                            ('fleet_staging_or_activation_performed',0),('phase_marker_ELF_built_by_this_runtime',True)):
            bad=copy.deepcopy(original);bad[field]=value
            with patch.object(module,'read',side_effect=lambda p,b=bad:b if Path(p)==stage.BUILD else actual_read(p)):
                with patch.object(module,'load',side_effect=AssertionError('No live loader permitted')) as loader:
                    with self.assertRaises(AssertionError):module.run()
                    loader.assert_not_called()

    def test_exact_reused_owned_run_body(self):
        module=stage.controller();restored=module.reused_run_source
        for after,before in {stage.SCHEMA+'_RESULT_V1':'GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V2',
                            'PINNED_PHASE_OBSERVER_RUNTIME_STAGED':'PINNED_LAYER_CAPTURE_RUNTIME_STAGED',
                            'FAILED_PHASE_OBSERVER_RUNTIME_STAGE':'FAILED_LAYER_CAPTURE_RUNTIME_STAGE'}.items():
            restored=restored.replace(after,before)
        self.assertEqual(restored,module.reused_run_original)
        self.assertEqual(stage.sha(stage.BASE),stage.BASE_SHA)
        self.assertIn("owners==certs",restored);self.assertIn("ops.h.zero(closure['cleanup'])",restored)
        self.assertIn("same_open_description_EX",restored);self.assertIn("op.close()",restored)

    def test_actual_24_plus_4_pins_and_package_only_scope(self):
        module=stage.controller();value=module.plan()
        self.assertEqual(value['status'],'LOCAL_PLAN_ONLY')
        self.assertEqual(value['compile_receipt_sha256'],'0607e15804a0df266b63f17556103a9b745596bb050ae899895324c1be43a09b')
        self.assertEqual(len(value['file_pins']),28)
        build=module.read(stage.BUILD);site=Path(build['runtime'])/'lib/python3.13/site-packages/sglang'
        sources=build['source_correspondence']['installed_source_pins']
        self.assertEqual({n:value['file_pins'][str(site/n)] for n in sources},sources)
        self.assertEqual(value['copy_store_path'],build['launcher'])
        self.assertEqual(value['external_marker_ELF_HIP_output_identity_live_qualification'],'UNBOUND')
        self.assertIs(value['lease_or_child_opened'],False);self.assertIs(value['serving_mutations'],False)
        self.assertIs(value['GPU_or_RDMA_initialization'],False)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_remote_true_booleans_and_strict_integer_zero_loads(self):
        module=stage.controller();value={'file_pins':{'/CPU/a':'0'*64,'/CPU/b':'1'*64}}
        row=dict(schema=stage.SCHEMA+'_VERIFY_V1',files={n:True for n in value['file_pins']},
                 GPU_or_RDMA_initialization=False,serving_mutations=False)
        self.assertIs(module.verified(row,value),row)
        for field,replacement in (('files',{'/CPU/a':True}),('files',dict(row['files'],extra=True)),
             ('files',{'/CPU/a':1,'/CPU/b':True}),('files',{'/CPU/a':False,'/CPU/b':True}),
             ('serving_mutations',0),('GPU_or_RDMA_initialization',0),('schema','GLM53_MOE_OBSERVER_RUNTIME_STAGE_VERIFY_V1')):
            bad=copy.deepcopy(row);bad[field]=replacement
            with self.assertRaises(AssertionError):module.verified(bad,value)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'idle.json';loads=[{k:0 for k in module.IDLE_KEYS}]
            path.write_text(json.dumps(dict(loads=loads)));module.strict_idle(path)
            for value in (False,0.0,1,-1,'0',None):
                bad=copy.deepcopy(loads);bad[0][module.IDLE_KEYS[0]]=value
                path.write_text(json.dumps(dict(loads=bad)))
                with self.assertRaises(AssertionError):module.strict_idle(path)
            path.write_text(json.dumps(dict(loads=[])))
            with self.assertRaises(AssertionError):module.strict_idle(path)

if __name__=='__main__':unittest.main()
