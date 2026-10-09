#!/usr/bin/env python3
"""CPU checks of audit output guards; never imports a serving/GPU module."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('kda_partition_audit', Path(__file__).with_name('audit.py'))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class OutputGuard(unittest.TestCase):
    def test_existing_output_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'report.json'
            output.write_text('existing')
            with self.assertRaises(FileExistsError):
                audit.create_output(output, {'replacement': True})
            self.assertEqual(output.read_text(), 'existing')

    def test_installed_tree_rejected_without_write(self):
        with self.assertRaises(ValueError):
            audit.fresh_output(audit.R / '__partition_audit_prohibited_output__.json')

    def test_frozen_tree_rejected_without_write(self):
        with self.assertRaises(ValueError):
            audit.fresh_output(audit.F / '__partition_audit_prohibited_output__.json')

    def test_dangling_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'report.json'
            output.symlink_to('absent.json')
            with self.assertRaises(ValueError):
                audit.fresh_output(output)
            self.assertFalse((Path(directory) / 'absent.json').exists())

    def test_symlink_ancestor_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / 'real').mkdir()
            (base / 'alias').symlink_to(base / 'real', target_is_directory=True)
            with self.assertRaises(ValueError):
                audit.create_output(base / 'alias' / 'report.json', {})
            self.assertEqual(list((base / 'real').iterdir()), [])

    def test_fresh_file_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'nested' / 'report.json'
            audit.create_output(output, {'fresh': True})
            self.assertIn('"fresh": true', output.read_text())
            with self.assertRaises(FileExistsError):
                audit.create_output(output, {})


if __name__ == '__main__':
    unittest.main()
