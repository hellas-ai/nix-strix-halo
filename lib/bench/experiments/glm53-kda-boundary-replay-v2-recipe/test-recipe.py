#!/usr/bin/env python3
"""Pure CPU rebind of reviewed source; no fixture creation or parent execution."""
import ast
import importlib.util
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('kda_v2_recipe',HERE/'recipe.py')
R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)


class Recipe(unittest.TestCase):
    def test_actual_original_and_prepared_v2_inventory_no_magic_count(self):
        original=json.loads(R.OLD_MANIFEST.read_bytes())
        current=json.loads((R.FIXTURE/'manifest.json').read_bytes())
        self.assertEqual(R.validate_inventory(current),len(original['files']))
        self.assertEqual(len(original['files']),53)
        self.assertEqual(set(current['files']),R.expected_inventory())
        self.assertEqual(sum(k.startswith('capture/') for k in current['files']),12)
        self.assertEqual(sum(k.startswith('closed/') for k in current['files']),8)
        self.assertEqual(sum(k.startswith('component/') for k in current['files']),3)
        self.assertEqual(sum(k.startswith('trained/') for k in current['files']),20)
        self.assertEqual(sum('/' not in k for k in current['files']),10)
        bad=copy.deepcopy(current);bad['files'].pop('cpu.json')
        with self.assertRaisesRegex(ValueError,'COMPLETE_PRIVATE_INVENTORY'):R.validate_inventory(bad)
        bad=copy.deepcopy(current);bad['files']['extra.py']='a'*64
        with self.assertRaisesRegex(ValueError,'COMPLETE_PRIVATE_INVENTORY'):R.validate_inventory(bad)
        bad=copy.deepcopy(current);bad['files'].pop('cpu.json');bad['files']['extra.py']='a'*64
        with self.assertRaisesRegex(ValueError,'COMPLETE_PRIVATE_INVENTORY'):R.validate_inventory(bad)

    def test_actual_supervisor_pin_only_delta_and_no_stale_session(self):
        self.assertEqual(R.sha(R.OLD),R.OLD_SHA)
        constants=dict(FIXTURE=str(R.FIXTURE),MANIFEST_SHA='a'*64,PARENT_SHA='b'*64,PLAN_SHA='c'*64,
            LABEL=R.LABEL,ROOT_PREPARATION=str(R.PREPARATION),ROOT_PREPARATION_SHA='d'*64)
        text=R.rebind(R.OLD.read_text(),constants,99999)
        compile(text,'source_only_v2_test','exec')
        self.assertIn("prepared['launch']['session_id'] == 99999",text)
        self.assertNotIn(' == 12080',text)
        self.assertNotIn('kda-boundary-replay-root-fixture-v1',text)
        self.assertNotIn("LABEL = 'codex-kda-boundary-replay-v1'",text)
        before={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(R.OLD.read_text()).body if isinstance(n,ast.FunctionDef)}
        after={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
        self.assertEqual(before.keys(),after.keys())
        for name in before.keys()-{'verify_sources'}:self.assertEqual(before[name],after[name])
        self.assertEqual(len(constants),7)
        python=next(ast.literal_eval(n.value) for n in ast.parse(R.OLD.read_text()).body if isinstance(n,ast.Assign)
            and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='PYTHON')
        self.assertEqual(R.source_recipe()['root_owned_live_argv'][0],python)
        for session in (12080,0,True):
            with self.assertRaises(ValueError):R.rebind(R.OLD.read_text(),constants,session)
        with self.assertRaises(ValueError):R.rebind(R.OLD.read_text().replace(' == 12080',' == 12081'),constants,99999)

    def test_prepare_dynamic_component_hashes_and_unbound_default(self):
        source=R.EXPERIMENTS/'glm53-kda-boundary-replay-owned-v1/prepare.py'
        self.assertEqual(R.sha(source),R.PREPARE_SHA)
        text=source.read_text()
        self.assertNotIn('9d4b045a2313d7a7',text)
        self.assertIn("for name in ('component.py','reference.py')",text)
        self.assertIn("shutil.copyfile(COMPONENT/name,out/'component'/name)",text)
        self.assertIn("plan['files']",text)
        component=R.EXPERIMENTS/'glm53-kda-boundary-replay-v1/component.py'
        self.assertEqual(R.sha(component),R.NEW_COMPONENT_SHA)
        plan=component.with_name('plan.json')
        self.assertEqual(R.sha(plan),R.source_recipe()['invariant_pins']['source_component_plan_sha256'])
        receipt=R.source_recipe()
        self.assertIsNone(receipt['preparation_receipt_sha256']);self.assertIsNone(receipt['preparation_actual_session'])
        self.assertTrue(receipt['no_fixture_copy_or_native_or_network_or_lease_actions'])
        with patch.object(R,'sha',side_effect=AssertionError('READ_BEFORE_BINDING')):
            with self.assertRaises(ValueError):R.emit(None,R.SUPERVISOR)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)


if __name__=='__main__':unittest.main(verbosity=2)
