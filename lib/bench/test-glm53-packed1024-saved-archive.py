#!/usr/bin/env python3
"""Two focused local controls for the separate post-hoc observer correction."""
import importlib.util
from pathlib import Path
import unittest


PATH = Path(__file__).with_name('glm53-packed1024-construction-saved-archive-v1.py')
SPEC = importlib.util.spec_from_file_location('saved_packed1024_audit', PATH)
A = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(A)


class Correction(unittest.TestCase):
    def test_actual_installed_zero_depth_calls_and_finished_refusal(self):
        proof = A.source_zero_depth_control()
        self.assertEqual(proof['cases']['cache_finished_req']['actual_zero_depth_call']['stage'], 'before_insert')
        self.assertEqual(proof['cases']['cache_unfinished_req']['actual_zero_depth_call']['stage'], 'skip_insert')
        self.assertEqual(A.required_terminal({'label': 'partial-filler', 'finished': True}, None),
                         ('before_insert', None, 0, 0))
        self.assertEqual(A.required_terminal({'label': 'partial-seed', 'finished': False}, None),
                         ('skip_insert', None, 0, 0))
        for label, finished in (('partial-filler', False), ('partial-seed', True)):
            with self.assertRaises(AssertionError):
                A.required_terminal({'label': label, 'finished': finished}, None)

    def test_native_saved_geometry_preserves_original_failure(self):
        path = A.R / 'src/numeric-check.py'
        self.assertEqual(A.sha(path), A.SOURCE_PINS['packed1024-construction-check-v1.py'])
        spec = importlib.util.spec_from_file_location('saved_geometry_fixture', path)
        helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
        paths = {f'strix-{i}': A.R / f'depth-records-strix-{i}.jsonl' for i in range(1, 5)}
        old = helper.geometry(paths)
        corrected = A.corrected_geometry(helper, paths)
        self.assertEqual((old['status'], len(old['failures'])), ('FAIL', 32))
        self.assertEqual((corrected['status'], corrected['failures']), ('PASS', []))
        # The prospective analyzer must not mutate the sealed collector function.
        self.assertEqual(helper.geometry(paths), old)
        self.assertEqual(corrected['observed'], old['observed'])


if __name__ == '__main__':
    unittest.main()
