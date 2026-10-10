#!/usr/bin/env python3
"""Prospective call-order/restoration tests with fake owned adapters only."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


parent = load(HERE / 'parent.py', 'serial_source_parent')
tests = load(HERE / 'test-driver.py', 'serial_source_driver_fixture')
driver = tests.driver


class Adapter:
    def __init__(self): self.calls = []; self.fail = set(); self.gpu_calls = 0
    def hit(self, name):
        self.calls.append(name)
        if name in self.fail: raise RuntimeError('hidden-secret-marker')
    def assert_reviewed_exclusive_binding(self, digest): self.hit('lease-and-binding')
    def source_attestation(self): self.hit('source'); return {'SHA': 'a' * 64}
    def strict_idle(self, timeout): self.hit('idle')
    def snapshot_all(self, timeout):
        self.hit('snapshot')
        return {h: {'active': True, 'pid': 3, 'birth': 1, 'boot': 'a' * 36,
                    'dropins': [{'path': '/run/systemd/system/glm53-serve.service.d/50-path.conf', 'sha256': 'b' * 64}]}
                for h in parent.HOSTS}
    def install_and_start(self, timeout): self.hit('install-and-start')
    def matched_configuration(self, timeout): self.hit('configuration'); return {'loaded_same_package': True}
    def collect_under_owned600(self, plan, out, timeout):
        self.hit('owned-collect600'); self.gpu_calls += 1
        clock = tests.Clock()
        return driver.collect(plan, tests.Adapter(clock), out, clock)
    def collect_filtered_trace_records(self, timeout): self.hit('filtered-trace'); return {}
    def assess_under_owned180(self, out, numeric, timeout): self.hit('owned-assess180'); return numeric(out, tests.quality.vector_metrics)
    def remove(self, timeout): self.hit('remove')
    def ready(self, timeout): self.hit('ready')
    def production_chat(self, timeout): self.hit('chat'); return '42'
    def owned_cleanup_zero(self): self.hit('cleanup'); return True


class ParentTests(unittest.TestCase):
    def run_parent(self, adapter, out, geometry=None):
        with patch.object(driver, 'VOCAB_SIZE', 8):
            return parent.run(tests.plan(), adapter, out, driver, driver.assess_numeric,
                geometry or (lambda *_: {'status': 'PASS_STRICT_SERIAL_GEOMETRY_COHORT'}))

    def test_success_attempts_all_typed_final_gates(self):
        with tempfile.TemporaryDirectory() as t:
            adapter = Adapter(); out = Path(t) / 'fresh'
            result = self.run_parent(adapter, out)
            self.assertTrue(result['qualified_completed_control'])
            self.assertTrue(result['numeric_cohort_pass'])
            self.assertEqual(adapter.calls[-7:], ['remove', 'ready', 'chat', 'idle', 'snapshot', 'source', 'cleanup'])
            self.assertFalse(result['sampling_law_pass']); self.assertFalse(result['fleet_exclusive'])

    def test_partial_install_failure_still_removes_and_restores(self):
        with tempfile.TemporaryDirectory() as t:
            adapter = Adapter(); adapter.fail = {'install-and-start'}
            result = self.run_parent(adapter, Path(t) / 'fresh')
            self.assertFalse(result['qualified_completed_control'])
            self.assertTrue(result['launch_attempted']); self.assertEqual(adapter.gpu_calls, 0)
            self.assertEqual(adapter.calls[-7:], ['remove', 'ready', 'chat', 'idle', 'snapshot', 'source', 'cleanup'])
            self.assertNotIn('hidden-secret-marker', str(result))

    def test_remove_and_ready_failures_do_not_skip_chat_idle_snapshots(self):
        with tempfile.TemporaryDirectory() as t:
            adapter = Adapter(); adapter.fail = {'install-and-start', 'remove', 'ready'}
            result = self.run_parent(adapter, Path(t) / 'fresh')
            self.assertEqual(adapter.calls[-7:], ['remove', 'ready', 'chat', 'idle', 'snapshot', 'source', 'cleanup'])
            self.assertFalse(result['qualified_completed_control'])
            self.assertEqual({f['phase'] for f in result['failures']}, {'collection-or-assessment', 'remove', 'ready'})

    def test_invalid_schema_geometry_is_invalid_control_not_numeric_failure(self):
        with tempfile.TemporaryDirectory() as t:
            adapter = Adapter()
            def invalid(*_): raise ValueError('MISSING_GEOMETRY_FIELD')
            result = self.run_parent(adapter, Path(t) / 'fresh', invalid)
            self.assertEqual(result['status'], 'INVALID_SERIAL_CONTROL')
            self.assertIsNone(result['numeric_cohort_status'])
            self.assertNotIn('owned-assess180', adapter.calls)
            self.assertIn('chat', adapter.calls)

    def test_missing_foreign_lease_rejected_before_output_or_transport(self):
        with tempfile.TemporaryDirectory() as t:
            adapter = Adapter(); adapter.fail = {'lease-and-binding'}; out = Path(t) / 'fresh'
            with self.assertRaises(RuntimeError): self.run_parent(adapter, out)
            self.assertFalse(out.exists()); self.assertEqual(adapter.calls, ['lease-and-binding'])

    def test_source_after_failure_does_not_skip_owned_cleanup(self):
        with tempfile.TemporaryDirectory() as t:
            adapter = Adapter(); original = adapter.source_attestation
            def changed():
                value = original()
                if adapter.calls.count('source') > 1: value['SHA'] = 'b' * 64
                return value
            adapter.source_attestation = changed
            result = self.run_parent(adapter, Path(t) / 'fresh')
            self.assertFalse(result['qualified_completed_control']); self.assertEqual(adapter.calls[-1], 'cleanup')
            self.assertIn('source-after', {r['phase'] for r in result['failures']})


if __name__ == '__main__': unittest.main()
