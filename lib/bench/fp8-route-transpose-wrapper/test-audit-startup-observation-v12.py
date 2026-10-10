"""Completed diagnostic failure controls; no collector import or live calls."""
import copy, importlib.util, json, sys, unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode = True
s = importlib.util.spec_from_file_location('v12_saved_followup', Path(__file__).with_name('audit-startup-observation-v12.py'))
f = importlib.util.module_from_spec(s); s.loader.exec_module(f)

class FailureProof(unittest.TestCase):
    def test_actual_four_query_failures_and_unchanged_source(self):
        result = f.audit(42456, 0)
        self.assertEqual(result['inventory_files'], 22)
        self.assertTrue(result['source_query_AST_equal_v11'])
        self.assertEqual(len(result['query_failure_proofs']), 4)
        self.assertEqual(len(result['local_owner_cleanup_pairs']), 4)
        self.assertFalse(result['production_health_PASS'])
        self.assertFalse(result['empty_wchan_observed_from_saved_evidence'])
        self.assertFalse(result['fd_cap_pass_proven'])
        self.assertEqual(result['observation']['exported_remote_cleanup_certificates'], 0)

    def test_wrong_location_class_missing_or_raw_content_refuses(self):
        path = f.R/'owned/strix-3-output.jsonl'
        positive = [json.loads(line) for line in path.read_bytes().splitlines()]
        f.failure_envelopes(positive)
        for mutation in ('line', 'class', 'missing', 'raw'):
            rows = copy.deepcopy(positive)
            if mutation == 'line': rows[0]['diagnostic_failure']['own_source_locations'][-1]['line'] = 61
            elif mutation == 'class': rows[0]['diagnostic_failure']['type'] = 'RuntimeError'
            elif mutation == 'missing': rows.pop()
            else: rows[0]['raw_error'] = 'unapproved'
            with self.assertRaises(ValueError): f.failure_envelopes(rows)

    def test_no_premature_or_wrong_completion_reads(self):
        with patch.object(f.F, 'sha', side_effect=AssertionError('No source reads')) as checked:
            for session, code in [(None, None), (42456, None), (42456, False), (42456, 1), (38531, 0)]:
                with self.assertRaises(ValueError): f.audit(session, code)
            checked.assert_not_called()

if __name__ == '__main__': unittest.main(verbosity=2)
