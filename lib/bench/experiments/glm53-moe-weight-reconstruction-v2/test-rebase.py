#!/usr/bin/env python3
"""Focused v3 source/template and pre-source refusal checks, no payload reads."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch
import unittest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('v3_weight_source_rebase', HERE/'rebase-observer-plan.py')
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)

class SourceRebase(unittest.TestCase):
    def test_only_runtime_source_provenance_changes(self):
        old = R.parse_json((HERE.parent/'glm53-moe-weight-reconstruction-v1/observer-plan.json').read_bytes())
        new = R.parse_json((HERE/'observer-plan.json').read_bytes())
        self.assertEqual({k:v for k,v in old.items() if k not in ('runtime','observer_rebase')},
                         {k:v for k,v in new.items() if k not in ('runtime','observer_rebase')})
        self.assertEqual(new['runtime'], R.RUNTIME)
        self.assertEqual(new['observer_rebase']['build_receipt_sha256'], R.BUILD_SHA)
        self.assertEqual(new['source_pins'], R.source_pins(R.RUNTIME))
        template = R.parse_json((R.ASSETS/'runtime-plan-unbound.json').read_bytes())
        self.assertEqual(new['observer_rebase']['expected_observer_source_sha256'], template['source_sha256'])
        self.assertEqual(len(template['source_sha256']),24)
        self.assertEqual((HERE/'reconstruct.py').read_bytes(),
                         (HERE.parent/'glm53-moe-weight-reconstruction-v1/reconstruct.py').read_bytes())

    def test_unbound_and_wrong_build_before_source_inventory(self):
        before = R.parse_json(R.BASELINE.read_bytes())
        build = dict(schema=R.BUILD_SCHEMA,runtime=R.RUNTIME,status='PASS_CPU_PACKAGE_BUILD_AND_SOURCE_PINS',
                     actual_build_exit=0,capture_enabled_by_default=False,fleet_staging_or_activation_performed=False)
        with patch.object(R,'inventory',side_effect=AssertionError('INVENTORY_SHOULD_NOT_RUN')):
            with patch.object(R,'BUILD_SHA',None), self.assertRaisesRegex(AssertionError,'UNBOUND_SUCCESSFUL_BUILD'):
                R.rebase(before,build,R.ASSETS/'producer.patch')
            with patch.object(R,'RUNTIME',None), self.assertRaisesRegex(AssertionError,'UNBOUND_OBSERVER_RUNTIME'):
                R.rebase(before,build,R.ASSETS/'producer.patch')
            for bad in (dict(build,actual_build_exit=False),dict(build,capture_enabled_by_default=True),
                        dict(build,runtime=before['runtime']),dict(build,status='FAILED')):
                with self.assertRaises(AssertionError) as error:
                    R.rebase(before,bad,R.ASSETS/'producer.patch')
                self.assertNotIn('INVENTORY_SHOULD_NOT_RUN',str(error.exception))
            wrong=copy.deepcopy(build);wrong['source_correspondence']={'installed_source_pins':{}}
            with self.assertRaises(AssertionError) as error:
                R.rebase(before,wrong,R.ASSETS/'producer.patch')
            self.assertNotIn('INVENTORY_SHOULD_NOT_RUN',str(error.exception))

    def test_no_capture_or_native_bindings_claimed(self):
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)
        template=R.parse_json((HERE/'observer-plan-unbound.json').read_bytes())
        self.assertIsNone(template['runtime'])
        self.assertIsNone(template['observer_rebase']['build_receipt_sha256'])
        receipt=R.parse_json((HERE/'source-rebase.json').read_bytes())
        self.assertEqual(receipt['observer_source_pin_count'],24)
        self.assertFalse(receipt['live_weight_attested'])
        self.assertFalse(receipt['numerical_equivalence_attested'])

if __name__=='__main__':unittest.main()
