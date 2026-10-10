"""New v3 bindings and refusal only; no package, stage, lease or GPU proof."""
import hashlib
import importlib.util
from contextlib import contextmanager
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
UNBOUND={n:None for n in ('RUNTIME','SERVE','SERVE_BIN_SHA','PLAN_SHA','BUILD_SHA','STAGE_SHA')}


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


@contextmanager
def stage_fixture(source):
    """Actual controller with an explicitly unbound in-memory parent fixture.

    ARM may be the frozen build-bound stage asset; it is distinct from the
    mutable root capture parent. Its actual bytes must match its own pin.
    """
    assert hashlib.sha256(source.ARM.read_bytes()).hexdigest()==source.ARM_SHA
    parent=load('capture_v3_stage_unbound_fixture',source.ARM)
    original=source.load
    def fixture_loader(name,path):
        return parent if Path(path)==source.ARM else original(name,path)
    with patch.multiple(parent,**UNBOUND),patch.object(source,'load',side_effect=fixture_loader):
        yield source.controller()


class Bindings(unittest.TestCase):
    def test_three_local_plans_and_refusal_before_owned_operations(self):
        parent=load('capture_v3_unbound',HERE/'glm53-layer-input-capture-arm-v3.py')
        with patch.multiple(parent,**UNBOUND):
            value=parent.local_plan()
            self.assertTrue(value['binding_pending']);self.assertEqual(len(value['unbound_fields']),6)
            self.assertEqual(value['stage_files_per_rank'],22);self.assertFalse(value['lease_network_model_service_actions'])
            self.assertEqual((value['capture_rows'],value['required_fields_per_rank']),(8,3536))
            with self.assertRaisesRegex(AssertionError,'BINDINGS_NOT_BOUND'):parent.arm('codex-layer-input-capture-v3')
        stage_source=load('capture_v3_stage',HERE/'glm53-layer-input-runtime-stage-v3.py')
        self.assertEqual(stage_source.ARM_SHA,hashlib.sha256(stage_source.ARM.read_bytes()).hexdigest())
        with stage_fixture(stage_source) as stage:
            plan=stage.plan()
            self.assertTrue(plan['binding_pending']);self.assertEqual(len(plan['unbound_fields']),5)
            self.assertFalse(plan['lease_or_child_opened']);self.assertEqual(plan['whole_root_outer_bound_seconds'],1000)
            self.assertEqual(stage.reused_run_source.replace('GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V3',
                'GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V2'),stage.reused_run_original)
            with self.assertRaisesRegex(AssertionError,'BINDINGS_NOT_BOUND'):stage.run()
        outer_source=load('capture_v3_outer',HERE/'glm53-layer-input-capture-supervisor-v3.py')
        outer=outer_source.supervisor()
        with patch.multiple(outer.stage_parent,**UNBOUND):
            plan=outer.plan(outer.helper())
            self.assertTrue(plan['binding_pending']);self.assertFalse(plan['lease_or_child_opened'])
            with self.assertRaisesRegex(AssertionError,'BINDINGS_NOT_BOUND'):outer.run(None)
        self.assertEqual(outer.SECONDS,3600)
        self.assertEqual(outer.LANES,(('0','codex-layer-input-capture-v3'),))
        self.assertEqual(outer.argv('0','codex-layer-input-capture-v3')[2:],
            [str(HERE/'glm53-layer-input-capture-arm-v3.py'),'--campaign-lock-held','--adaptive','0',
             '--label','codex-layer-input-capture-v3','--run'])
        pin=hashlib.sha256(Path(parent.__file__).read_bytes()).hexdigest()
        self.assertEqual(outer.PARENT_SHA,pin)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_fresh_stage_row_schema_and_exact_file_set(self):
        source=load('capture_v3_stage_rows',HERE/'glm53-layer-input-runtime-stage-v3.py')
        with stage_fixture(source) as stage:
            self.check_stage_rows(stage)

    def check_stage_rows(self,stage):
        files={str(i):True for i in range(22)};plan={'file_pins':dict(files)}
        row=dict(schema='GLM53_LAYER_CAPTURE_STAGE_VERIFY_V3',files=files,
            GPU_or_RDMA_initialization=False,serving_mutations=False)
        self.assertIs(stage.verified(row,plan),row)
        bad=dict(row,schema='GLM53_LAYER_CAPTURE_STAGE_VERIFY_V2')
        with self.assertRaises(AssertionError):stage.verified(bad,plan)
        bad=dict(row,files=dict(files));bad['files'].pop('21')
        with self.assertRaises(AssertionError):stage.verified(bad,plan)
        bad=dict(row,files=dict(files));bad['files']['21']=False
        with self.assertRaises(AssertionError):stage.verified(bad,plan)


if __name__=='__main__':unittest.main()
