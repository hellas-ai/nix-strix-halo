#!/usr/bin/env python3
"""CPU checks for pre-lease refusal and exact reused stage/remote contracts."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
PATH = Path(__file__).with_name('glm53-moe-observer-runtime-stage-v1.py')
spec = importlib.util.spec_from_file_location('moe_observer_stage', PATH)
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


class StageTests(unittest.TestCase):
    def test_unbound_run_refuses_before_any_owned_or_network_action(self):
        with patch.object(stage, 'BUILD_SHA', None):
            module = stage.controller()
            value = module.plan()
            self.assertTrue(value['binding_pending'])
            self.assertFalse(value['lease_or_child_opened'])
            self.assertEqual(value['whole_root_outer_bound_seconds'], 1000)
            with patch.object(module, 'load', side_effect=AssertionError('No child or lease is permitted')) as loader:
                with self.assertRaisesRegex(AssertionError, 'ACTUAL_MOE_OBSERVER_BUILD_NOT_BOUND'):
                    module.run()
                loader.assert_not_called()
        with patch.object(stage, 'BUILD_SHA', '0' * 64):
            module = stage.controller()
            with patch.object(stage, 'sha', side_effect=lambda p: '1' * 64):
                with self.assertRaises(AssertionError):
                    module.plan(require_frozen=True)

    def test_reused_owned_lifecycle_changes_only_result_labels(self):
        module = stage.controller()
        restored = module.reused_run_source
        for after, before in {
            stage.SCHEMA + '_RESULT_V1': 'GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V2',
            'PINNED_MOE_OBSERVER_RUNTIME_STAGED': 'PINNED_LAYER_CAPTURE_RUNTIME_STAGED',
            'FAILED_MOE_OBSERVER_RUNTIME_STAGE': 'FAILED_LAYER_CAPTURE_RUNTIME_STAGE',
        }.items():
            restored = restored.replace(after, before)
        self.assertEqual(restored, module.reused_run_original)
        self.assertIn("same_open_description_EX", restored)
        self.assertIn("ops.h.zero(closure['cleanup'])", restored)
        self.assertIn("owners==certs", restored)
        self.assertIn("op.close()", restored)

    def test_exact_remote_file_set_and_boolean_domains(self):
        module = stage.controller()
        value = {'file_pins': {'/cpu-fixture/a': '0' * 64, '/cpu-fixture/b': '1' * 64}}
        row = dict(schema=stage.SCHEMA + '_VERIFY_V1', files={n: True for n in value['file_pins']},
                   GPU_or_RDMA_initialization=False, serving_mutations=False)
        self.assertIs(module.verified(row, value), row)
        for field, replacement in (
            ('files', {'/cpu-fixture/a': True}),
            ('files', dict(row['files'], extra=True)),
            ('files', {'/cpu-fixture/a': 1, '/cpu-fixture/b': True}),
            ('files', {'/cpu-fixture/a': False, '/cpu-fixture/b': True}),
            ('serving_mutations', 0), ('GPU_or_RDMA_initialization', 0),
            ('schema', 'GLM53_LAYER_CAPTURE_STAGE_VERIFY_V2')):
            bad = copy.deepcopy(row)
            bad[field] = replacement
            with self.assertRaises(AssertionError):
                module.verified(bad, value)
        bad = dict(row, unknown=True)
        with self.assertRaises(AssertionError):
            module.verified(bad, value)


if __name__ == '__main__':
    unittest.main()
