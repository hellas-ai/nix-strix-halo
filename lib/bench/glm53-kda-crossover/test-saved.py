#!/usr/bin/env python3
"""Saved-data checks only; no Torch, runtime execution, network or children."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('saved', HERE / 'audit-saved.py')
saved = importlib.util.module_from_spec(spec)
spec.loader.exec_module(saved)


class SavedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = saved.read(saved.RUN / 'gpu.json')
        cls.plan = saved.read(saved.FROZEN / 'plan.json')

    def changed_gpu(self, mutate, code):
        gpu = copy.deepcopy(self.gpu)
        mutate(gpu)
        with self.assertRaisesRegex(ValueError, '^' + code + '$'):
            saved.saved_numerics(gpu, self.plan)

    def test_complete_saved_receipt_reproduces_archive(self):
        report = saved.audit()
        self.assertEqual(report, saved.read(HERE / 'results/completed-v3.json'))
        self.assertEqual(len(report['saved_file_inventory']), 125)
        self.assertEqual(report['saved_numerical_findings']['valid_Extend_layouts'], 5)
        self.assertFalse(report['limits']['full_GPU_arrays_archived'])
        self.assertEqual(report['limits']['model_cause'], 'UNASSESSED')

    def test_root_pin_is_checked_before_run_read(self):
        with tempfile.TemporaryDirectory() as t:
            receipt = Path(t) / 'root.json'
            receipt.write_text('{}')
            with patch.object(saved, 'read', side_effect=AssertionError('must not read')):
                with self.assertRaisesRegex(ValueError, '^ROOT_RECEIPT_PIN$'):
                    saved.audit(root_receipt=receipt)

    def test_inventory_tamper_extra_and_link_fail(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            p = root / 'a'
            p.write_text('original')
            pins = {'a': saved.sha(p)}
            saved.verify_inventory(root, pins)
            p.write_text('changed')
            with self.assertRaisesRegex(ValueError, '^INVENTORY_CHANGED$'):
                saved.verify_inventory(root, pins)
            p.write_text('original')
            (root / 'extra').write_text('extra')
            with self.assertRaisesRegex(ValueError, '^INVENTORY_CHANGED$'):
                saved.verify_inventory(root, pins)
            (root / 'extra').unlink()
            (root / 'link').symlink_to(p)
            with self.assertRaisesRegex(ValueError, '^INVENTORY_LINK$'):
                saved.verify_inventory(root, pins)

    def test_inventory_parent_path_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaisesRegex(ValueError, '^INVENTORY_PATH$'):
                saved.verify_inventory(Path(t), {'../a': 'a' * 64})

    def test_observed_fusion_crossover_required(self):
        self.changed_gpu(lambda g: g['cases'][3]['observer'].update(observed_fuse_diagonal=True),
                         'SELECTOR_OBSERVATION')

    def test_boolean_selector_cannot_be_integer(self):
        self.changed_gpu(lambda g: g['cases'][0]['observer'].update(observed_fuse_diagonal=1),
                         'SELECTOR_OBSERVATION')

    def test_equal_metrics_do_not_override_different_hashes(self):
        self.changed_gpu(lambda g: g['cases'][3]['target_output_hash'].update(sha256='a' * 64),
                         'VALID_HASHES_DIFFER')

    def test_equal_hashes_do_not_override_nonzero_comparison(self):
        self.changed_gpu(lambda g: g['comparisons']['crossover_peer897_vs896']['output'].update(max_abs=0.1),
                         'VALID_COMPARISON_DIFFERS')

    def test_nonfinite_or_coerced_metric_refused(self):
        for value in (float('nan'), float('inf'), '0.0', False):
            self.changed_gpu(lambda g: g['cases'][0]['target_vs_FP64']['state'].update(max_abs=value),
                             'METRIC_NUMBER')

    def test_reference_prefix_coverage_required(self):
        self.changed_gpu(lambda g: g['generic_vs_FP64']['prefix_states'].pop('64'), 'REFERENCE_PREFIXES')

    def test_wrong_slot_convergence_accepted_with_early_and_storage_controls(self):
        report = saved.saved_numerics(self.gpu, self.plan)
        self.assertTrue(report['wrong_slot_addressed_final_state_matches_after72'])
        self.assertTrue(report['wrong_slot_early_output_detected'])
        self.assertTrue(report['wrong_slot_intended_slot_unchanged'])

    def test_wrong_slot_requires_independent_storage_control(self):
        self.changed_gpu(lambda g: g['cases'][-1].update(intended_target_slot_unchanged=False), 'WRONG_SLOT_GUARD')

    def test_wrong_slot_cannot_claim_final_state_difference(self):
        self.changed_gpu(lambda g: g['cases'][-1]['target_state_hash'].update(sha256='a' * 64),
                         'WRONG_SLOT_CONVERGENCE')

    def test_same_input_and_canaries_required(self):
        self.changed_gpu(lambda g: g['cases'][1]['target_input_hashes']['state'].update(sha256='a' * 64),
                         'INPUT_HASHES')
        self.changed_gpu(lambda g: g['cases'][1].update(unaddressed_slot_and_layer_canaries_exact=False),
                         'CASE_GUARDS')

    def test_health_rejects_trimmed_answer_or_boolean_idle(self):
        original_read = saved.read
        parent = original_read(saved.RUN / 'parent-result.json')
        remote = original_read(saved.RUN / 'remote-result.json')
        root = original_read(saved.ROOT_RECEIPT)
        for filename, mutate, code in (
            ('production-chat.json', lambda d: d['choices'][0]['message'].update(content=' 42'), 'EXACT_CHAT'),
            ('idle-after-chat.json', lambda d: d['loads'][0].update(num_running_reqs=False), 'STRICT_IDLE'),
            ('after-chat.json', lambda d: d['strix-1'].update(birth=1), 'IDENTITIES_CHANGED')):
            def changed_read(path):
                d = original_read(path)
                if Path(path).name == filename:
                    mutate(d)
                return d
            with patch.object(saved, 'read', side_effect=changed_read):
                with self.assertRaisesRegex(ValueError, '^' + code + '$'):
                    saved.health(saved.RUN, parent, remote, root)

    def test_existing_and_protected_output_refused(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            p = root / 'out.json'
            saved.write_fresh(p, {'ok': True}, ())
            with self.assertRaisesRegex(ValueError, '^OUTPUT_EXISTS$'):
                saved.write_fresh(p, {'ok': False}, ())
            self.assertEqual(json.loads(p.read_text()), {'ok': True})
            for protected in (saved.RUN, saved.FROZEN, Path(saved.RUNTIME)):
                with self.assertRaisesRegex(ValueError, '^OUTPUT_PROTECTED$'):
                    saved.write_fresh(protected / 'never-written.json', {}, (protected,))
            link = root / 'link'
            link.symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, '^OUTPUT_LINK$'):
                saved.write_fresh(link / 'new.json', {}, ())

    def test_module_imports_are_stdlib_and_no_execution_facilities(self):
        tree = ast.parse((HERE / 'audit-saved.py').read_text())
        imports = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        imports |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertEqual(imports, {'argparse', 'hashlib', 'json', 'math', 'pathlib', 're'})


if __name__ == '__main__':
    unittest.main()
