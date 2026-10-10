#!/usr/bin/env python3
import copy
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load(HERE / 'driver.py', 'serial_cpu_driver')
QUALITY = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/normal-forced-bridge-arm-v1/src/lib/bench/glm53-generated-prefix-check.py')
quality = load(QUALITY, 'serial_cpu_immutable_quality')


def plan():
    return {'inputs': [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]],
            'phases': [list(p) for p in driver.PHASES], 'limits': driver.LIMITS, 'collection_seconds': 600}


class Clock:
    def __init__(self): self.now = 0
    def __call__(self): return self.now


class Adapter:
    def __init__(self, clock):
        self.clock, self.bodies, self.resets = clock, [], 0
        self.hook = lambda body: None
    def assert_reviewed_exclusive_binding(self, digest):
        self.bound_plan = digest
    def idle(self, timeout):
        assert timeout > 0
        self.clock.now += .01
    def reset(self, timeout):
        assert timeout > 0
        self.resets += 1
        return {'acknowledged': True, 'response_sha256': 'a' * 64, 'unknown_secret': 'must-not-persist'}
    def generate(self, body, timeout):
        assert timeout > 0
        self.clock.now += .01
        self.bodies.append(copy.deepcopy(body))
        self.hook(body)
        count = body['sampling_params']['max_new_tokens']
        ids = body['sampling_params'].get('custom_params', {}).get('glm53_forced_decode_ids', [1] * count)
        lp = -math.log(driver.VOCAB_SIZE)
        meta = {'id': body['rid'], 'prompt_tokens': len(body['input_ids']), 'completion_tokens': count,
            'output_token_logprobs': [[lp, i] for i in ids],
            'output_top_logprobs': [[[lp, i] for i in range(3)] for _ in ids], 'cached_tokens': 0,
            'unknown_secret': 'must-not-persist'}
        vocab = driver.VOCAB_SIZE if 'token_ids_logprob' in body else 0
        if vocab:
            meta['output_token_ids_logprobs'] = [[[lp, i] for i in range(vocab)] for _ in ids]
        case = dict(body['sampling_params'], label='temporary-label', input_ids=body['input_ids'])
        return quality.parse_generation({'output_ids': ids, 'meta_info': meta}, case, vocab, False)


class DriverTests(unittest.TestCase):
    def collect(self, out, hook=None):
        clock = Clock(); adapter = Adapter(clock)
        if hook: adapter.hook = hook
        with patch.object(driver, 'VOCAB_SIZE', 8):
            result = driver.collect(plan(), adapter, out, clock)
        return result, adapter

    def test_actual_sealed_three_prefixes_and_four_warm_inputs(self):
        origin = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-normal-forced-bridge-v1/plain/NORMAL')
        value = driver.source_plan(origin)
        self.assertEqual([len(x) for x in value['inputs']], [3869, 3788, 4708, 4168])
        self.assertEqual(len(value['expected_rids']), 42)
        self.assertEqual(len(set(value['expected_rids'])), 42)
        self.assertIsNone(value['runtime'])
        self.assertIsNone(value['trace_schema_binding'])

    def test_phase_order_seal_warms_and_42_unique_rids(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'fresh'
            def hook(body):
                if '-NORMAL-' not in body['rid']:
                    seal = driver.read(out / 'ordinary-ID-seal.json')
                    self.assertEqual(set(seal['ordinary_ids']), {'scores', 'full'})
                    self.assertEqual(len(seal['ordinary_ids']['scores']), 7)
                    self.assertEqual(len(seal['ordinary_ids']['full']), 7)
            result, adapter = self.collect(out, hook)
            self.assertEqual(result['requests'], 42)
            self.assertEqual(adapter.resets, 7)
            self.assertEqual([b['rid'].split('-v1-')[1].rsplit('-', 2)[0] for b in adapter.bodies[::7]],
                             ['scores-NORMAL', 'full-NORMAL', 'scores-A', 'scores-B', 'full-A', 'full-B'])
            self.assertEqual(len({b['rid'] for b in adapter.bodies}), 42)
            self.assertNotIn('must-not-persist', ''.join(p.read_text() for p in out.glob('*.json')))
            for body in adapter.bodies:
                self.assertNotIn('sampling_seed', body['sampling_params'])
                if '-NORMAL-' in body['rid']:
                    self.assertNotIn('custom_params', body['sampling_params'])
                else:
                    self.assertEqual(set(body['sampling_params']['custom_params']), {'glm53_forced_decode_ids'})
            with patch.object(driver, 'VOCAB_SIZE', 8):
                assessment = driver.assess_numeric(out, quality.vector_metrics)
            self.assertEqual(assessment['status'], 'PASS_SERIAL_NUMERIC_COHORT')
            for kind, count, points in [('scores', 93, 0), ('full', 9, 6)]:
                for row in assessment['comparisons'][kind].values():
                    self.assertEqual(row['outputs_after_prefill'], count)
                    self.assertEqual(len(row['full_points']), points)
            self.assertFalse(assessment['fixed_geometry_qualified'])
            self.assertFalse(assessment['sampling_law_pass'])

    def test_one_shared_deadline_no_replacement_or_extension(self):
        with tempfile.TemporaryDirectory() as t:
            clock = Clock(); adapter = Adapter(clock)
            adapter.hook = lambda _: setattr(clock, 'now', 601)
            out = Path(t) / 'fresh'
            with patch.object(driver, 'VOCAB_SIZE', 8):
                with self.assertRaisesRegex(ValueError, '^SERIAL_COLLECTION_FAILED$'):
                    driver.collect(plan(), adapter, out, clock)
            self.assertEqual(len(adapter.bodies), 1)
            self.assertFalse((out / 'collection.json').exists())
            self.assertEqual(driver.read(out / 'collection-failure.json')['status'], 'FAILED_NO_REPLACEMENT_OR_EXTENSION')

    def test_phase_deadline_cannot_consume_whole600_seconds(self):
        clock = Clock(); budget = driver.Budget(clock)
        phase = budget.phase(60)
        clock.now = 61
        with self.assertRaisesRegex(ValueError, '^FIXED_COLLECTION_DEADLINE$'):
            budget.remaining(phase)
        self.assertEqual(budget.end, 600)

    def test_lease_or_binding_rejection_before_output_or_calls(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / 'fresh'; adapter = Adapter(Clock())
            adapter.assert_reviewed_exclusive_binding = lambda _: (_ for _ in ()).throw(ValueError('FOREIGN_LEASE'))
            with self.assertRaisesRegex(ValueError, '^FOREIGN_LEASE$'):
                driver.collect(plan(), adapter, out)
            self.assertFalse(out.exists()); self.assertEqual(adapter.bodies, [])

    def test_warm_preparation_mismatch_stops_before_measured_pass(self):
        with tempfile.TemporaryDirectory() as t:
            clock = Clock(); adapter = Adapter(clock); original = adapter.generate
            def generate(body, timeout):
                row = original(body, timeout)
                if '-scores-A-warm-0' in body['rid']:
                    row['output_logprobs'][0] -= .01
                return row
            adapter.generate = generate; out = Path(t) / 'fresh'
            with patch.object(driver, 'VOCAB_SIZE', 8):
                with self.assertRaisesRegex(ValueError, '^SERIAL_COLLECTION_FAILED$'):
                    driver.collect(plan(), adapter, out, clock)
            self.assertEqual(len(adapter.bodies), 15)
            self.assertFalse((out / 'scores-A-measure-1.json').exists())

    def test_failure_message_hashed_not_persisted(self):
        with tempfile.TemporaryDirectory() as t:
            clock = Clock(); adapter = Adapter(clock)
            adapter.hook = lambda _: (_ for _ in ()).throw(RuntimeError('private-api-secret=NEVER_STORE'))
            out = Path(t) / 'fresh'
            with patch.object(driver, 'VOCAB_SIZE', 8):
                with self.assertRaisesRegex(ValueError, '^SERIAL_COLLECTION_FAILED$'):
                    driver.collect(plan(), adapter, out, clock)
            self.assertNotIn('NEVER_STORE', ''.join(p.read_text() for p in out.glob('*.json')))
            self.assertEqual(driver.read(out / 'collection-failure.json')['error_type'], 'RuntimeError')

    def test_original_limits_not_recalibrated_on_failed_A_B(self):
        def trace(lp):
            return {'measured': [{'role': f'measure-{i}', 'input_ids': [1], 'output_ids': [1] * 32,
                'output_logprobs': [lp] * 32} for i in range(1, 4)]}
        result = driver.paired(trace(-1), trace(-1.01), 'scores', lambda *_: {})
        self.assertFalse(result['within_unchanged_limits'])
        self.assertEqual(driver.LIMITS, {'max_abs_logprob': .002, 'abs_mean_nll': .0005,
                                       'absolute_cap': .02, 'mean_cap': .005})

    def test_position0_excluded_but_not_discarded(self):
        def trace(first):
            return {'measured': [{'role': f'measure-{i}', 'input_ids': [1], 'output_ids': [1] * 32,
                'output_logprobs': [first] + [-1] * 31} for i in range(1, 4)]}
        result = driver.paired(trace(-1), trace(-2), 'scores', lambda *_: {})
        self.assertEqual(result['max_abs_delta'], 0)
        self.assertEqual(result['position0_diagnostic_deltas'], [1, 1, 1])

    def test_existing_output_and_invalid_phase_plan_refused(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); p = root / 'output.json'; p.write_text('original')
            with self.assertRaises(FileExistsError): driver.fresh(p, {})
            self.assertEqual(p.read_text(), 'original')
            bad = plan(); bad['phases'][0], bad['phases'][1] = bad['phases'][1], bad['phases'][0]
            with self.assertRaisesRegex(ValueError, '^PROSPECTIVE_POLICY_CHANGED$'):
                driver.collect(bad, Adapter(Clock()), root / 'fresh')


if __name__ == '__main__':
    unittest.main()
