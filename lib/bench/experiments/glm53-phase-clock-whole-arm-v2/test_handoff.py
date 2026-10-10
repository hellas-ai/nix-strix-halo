"""Finite local-source tests; no transport, lease, native loading or requests."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


h = load('whole_phase_handoff_CPU', HERE / 'handoff.py')


def identity_fixture():
    # Reuse the actual v3 factory/persistence/emitter CPU fixture unchanged.
    with patch.object(sys, 'argv', ['CPU_SOURCE_ONLY']):
        context = load('v3_cohort_context_CPU', h.OBSERVER / 'test_cohorts.py')
    return context.extra.fixture()


class Tests(unittest.TestCase):
    def test_exact_ID_derivative_fresh80_RIDs_and_fixed256_bounds(self):
        original = h.original_requests(); before = h.digest(original)
        all_rids, all_salts = [], set()
        expected_bounds = (14784, 38400, 115264, 138880)
        for phase in range(4):
            plan = h.derive_requests('1' * 32, phase)
            self.assertEqual(plan['mode'], h.ORDER[phase])
            self.assertEqual([c['active_tokens_64_page_bound'] for c in plan['cohorts']], list(expected_bounds))
            for baseline, case in zip(original['cohorts'], plan['cohorts'], strict=True):
                batch = case['measured_batch']
                self.assertEqual(batch['input_ids'], baseline['native_batch']['input_ids'])
                self.assertEqual(batch['sampling_params'], dict(temperature=1.0, top_p=.95, max_new_tokens=256))
                self.assertNotIn('ignore_eos', batch['sampling_params'])
                for row, warm in enumerate(case['warmups']):
                    self.assertEqual(warm['input_ids'], batch['input_ids'][row])
                    self.assertEqual(warm['cache_salt'], batch['cache_salt'][row])
                    self.assertNotEqual(warm['rid'], batch['rid'][row])
                    self.assertEqual(warm['sampling_params']['max_new_tokens'], 1)
                    all_rids.extend((warm['rid'], batch['rid'][row]))
                    all_salts.add(batch['cache_salt'][row])
            self.assertEqual(plan['cohorts'][0]['measured_batch']['input_ids'][0], plan['cohorts'][1]['measured_batch']['input_ids'][0])
        self.assertEqual(len(all_rids), 80); self.assertEqual(len(set(all_rids)), 80)
        self.assertEqual(len(all_salts), 40)
        self.assertEqual(h.digest(h.original_requests()), before)
        for namespace, phase in (('not_fresh', 0), ('1' * 32, True), ('1' * 32, 4)):
            with self.assertRaises(ValueError): h.derive_requests(namespace, phase)

    def test_unbound_execution_refuses_before_file_or_live_work(self):
        with patch.object(h, 'source_contract', side_effect=AssertionError('IO before refusal')), \
             patch.object(h.os, 'open', side_effect=AssertionError('file or lease opened')), \
             patch.object(sys, 'argv', ['handoff', '--execute']):
            with self.assertRaisesRegex(ValueError, '^UNBOUND:'): h.main()
            with self.assertRaisesRegex(ValueError, '^UNBOUND:'):
                h.launch_argv(h.BINDINGS, Path('/UNBOUND'), '/UNBOUND', 'ON')
        self.assertEqual(len(h.pending_bindings()), len(h.BINDINGS))
        self.assertTrue(all(v is None for v in h.BINDINGS.values()))

    def test_fixed_mode_only_difference_and_complete_deadline(self):
        off, on = h.environment_proposal('OFF'), h.environment_proposal('ON')
        self.assertEqual([k for k in off if off[k] != on[k]], ['SGLANG_GLM53_PHASE_CLOCK'])
        self.assertEqual(on['SGLANG_GLM53_PHASE_CLOCK_EVERY'], '4')
        self.assertEqual(on['SGLANG_GLM53_PHASE_CLOCK_COHORT'], 'whole')
        self.assertEqual(on['GLM_EXTRA_ARGS'], '--prefill-decode-interval 4 --cuda-graph-bs-decode 1 2 3 4')
        for key in ('SGLANG_GLM53_ADAPTIVE_PREFILL', 'SGLANG_GLM53_FORCE_DECODE_REFERENCE',
                    'SGLANG_GLM53_PREFILL_GEOMETRY_TRACE', 'SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC',
                    'SGLANG_GLM53_LAYER_INPUT_CAPTURE'):
            self.assertEqual(on[key], '0')
        self.assertFalse(any('SPECULATIVE' in k for k in on))
        plan = h.local_plan()
        self.assertEqual(plan['outer_seconds'], sum(h.DEADLINE.values()) + 120)
        self.assertEqual(h.DEADLINE['four_startups'], 2880)
        self.assertEqual((h.DEADLINE['four_independent_removals'], h.DEADLINE['four_independent_readiness_attempts'],
                          h.DEADLINE['four_independent_chat_checks'], h.DEADLINE['four_strict_idle_checks']), (1440, 2400, 240, 120))
        self.assertEqual(plan['status'], 'UNBOUND_SOURCE_HANDOFF_NOT_RUNNABLE')
        self.assertFalse(plan['quality']['old_protocol_cadence1_is_current_policy'])

    def test_actual_factory_accepts_four_and_unchanged_begin_samples_4_8_12(self):
        # Execute the real v3 factory/begin/end/poll under its existing CPU native
        # stubs. The observer/native/ring files themselves remain unchanged.
        with patch.dict(os.environ, {'SGLANG_GLM53_PHASE_CLOCK_EVERY': '4'}):
            x = identity_fixture()
        self.addCleanup(x.temporary.cleanup)
        self.assertEqual(x.clock.every, 4)
        self.assertEqual(len(x.clock.slots), 4)
        x.binding['sample_every'] = 4
        # The old fixture deliberately jumps to 64/128. Keep identity/captures
        # and produce a contiguous actual cadence-four publication sequence.
        x.rows[:] = [row for row in x.rows if row['record'] in ('hip_identity', 'capture_inventory')]
        x.clock.step = 0; sampled = []
        key = next(key for key in x.clock.captures if key[0] == 1)
        metadata = dict(forward_mode='DECODE', raw_batch_size=1, raw_num_tokens=1,
            captured_key_size=1, capture_size_unit='requests', captured_num_tokens=1,
            captured_tokens_per_request=1, ragged_verify=False, attention_variant=None,
            lora_variant=None, stream_index=None, live_context_lengths=[14000], live_context_max=14000)
        for step in range(1, 13):
            with patch.object(x.module.time, 'monotonic_ns', return_value=5_000_000+step*50_000):
                slot = x.clock.begin(key, lambda: metadata)
            if slot is not None:
                sampled.append(slot['step'])
                with patch.object(x.module.time, 'monotonic_ns', return_value=5_010_000+step*50_000):
                    x.clock.end(slot)
                x.native.data[slot['index']] = [1000, 5000] + [0]*4094
                slot['event'].complete = True; x.clock.poll()
        self.assertEqual(sampled, [4, 8, 12])
        self.assertEqual(len(x.clock.captures[key]), 1)  # one whole interval/two nodes
        report=x.filter.filter_entries([x.envelope(row) for row in x.rows], x.binding, x.windows)
        self.assertEqual(report['status'], 'PASS_COMPLETE_WHOLE_PHASE_TRACE')
        self.assertEqual(report['completed_measurement_steps'], [4, 8, 12])

    def test_actual_existing_quality_CLI_parses_all_recipes_without_handler_calls(self):
        refs = h.source_contract()
        q = load('actual_quality_cli_CPU', refs['quality_collect_replay_compare_draws']['path'])
        f = load('actual_laws_cli_CPU', refs['quality_selection_and_laws']['path'])
        commands = h.quality_argv('/PINNED/python', Path('/frozen-src'), Path('/new-cadence4-dataset'),
                                  Path('/phase-1'), Path('/phase-0'))
        for name, argv in commands.items():
            module = f if argv[2].endswith('glm53-quality-fixtures.py') else q
            command = argv[3]
            with patch.object(sys, 'argv', [argv[2], *argv[3:]]), \
                 patch.object(module, command, return_value={'status': 'CPU_HANDLER_NOT_EXECUTED'}) as handler, \
                 patch.object(Path, 'write_text'), patch('builtins.print'):
                module.main()
                handler.assert_called_once()
                args = handler.call_args.args[0]
                if command == 'draws':
                    self.assertEqual(args.rounds, 1024); self.assertFalse(args.expect_spec)
                if command in ('collect', 'replay'): self.assertFalse(getattr(args, 'expect_spec', False))
        # Actual helper uses ignore_eos for diagnostic exact counts only; timing does not.
        self.assertTrue(q.sampling({'temperature': 1.0})['ignore_eos'])
        self.assertEqual(commands['exact_reference_full'][-4:-2], ['--point-budget', '12'])

    def test_actual_durable_identity_file_binds_node_filter_and_invalid_is_preserved(self):
        x = identity_fixture(); self.addCleanup(x.temporary.cleanup)
        report = x.filter.filter_entries(x.entries, x.binding, x.windows)
        with patch.object(x.filter, 'collect_node', return_value=report) as collect:
            envelope = h.collect_with_identity_file(x.filter, x.binding, x.windows, 10**18, 10**18 + 10**9,
                                                   x.output, os.geteuid())
        self.assertTrue(envelope['journal_identity_matches_independent_file'])
        self.assertEqual(envelope['identity_file_sha256'], hashlib.sha256(x.output.read_bytes()).hexdigest())
        self.assertIs(envelope['filtered_report'], report); collect.assert_called_once()
        invalid = dict(report, status='INVALID_INCOMPLETE_OR_REJECTED_PHASE_TRACE', sanitized_records=[])
        with patch.object(x.filter, 'collect_node', return_value=invalid):
            retained = h.collect_with_identity_file(x.filter, x.binding, x.windows, 10**18, 10**18 + 10**9,
                                                   x.output, os.geteuid())
        self.assertIs(retained['filtered_report'], invalid)
        self.assertFalse(retained['journal_identity_matches_independent_file'])
        original = x.output.read_bytes()
        row = json.loads(original); row['secret'] = 'PRIVATE_SENTINEL'
        x.output.write_text(json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n')
        with patch.object(x.filter, 'collect_node', side_effect=AssertionError('query on invalid identity')):
            with self.assertRaises(ValueError):
                h.collect_with_identity_file(x.filter, x.binding, x.windows, 10**18, 10**18 + 10**9,
                                             x.output, os.geteuid())
        x.output.write_bytes(original)
        link = x.output.parent / 'alias'; link.symlink_to(x.output.parent, target_is_directory=True)
        with self.assertRaises(OSError):
            h.collect_with_identity_file(x.filter, x.binding, x.windows, 10**18, 10**18 + 10**9,
                                         link / x.output.name, os.geteuid())

    def test_context_coverage_refuses_missing_padded_or_partial_samples(self):
        cases = h.derive_requests('2' * 32, 1)['cohorts']
        windows = {label: (1000 + i * 1000, 1900 + i * 1000) for i, label in enumerate(h.LABELS)}
        records = []
        for i, case in enumerate(cases):
            for j in range(2):
                records.append(dict(record=dict(record='sample_part', status='COMPLETE', sampled_step=(2*i+j+1)*64,
                    host_select_monotonic_ns=1100+i*1000+j*100, raw_batch_size=case['actual_M'],
                    captured_key_size=case['actual_M'], live_context_lengths=[p['prompt_tokens']+5 for p in case['peers']])))
        envelope = dict(journal_identity_matches_independent_file=True,
                        filtered_report=dict(status='PASS_COMPLETE_WHOLE_PHASE_TRACE', sanitized_records=records))
        result = h.context_compatible_sample_coverage(envelope, cases, windows)
        self.assertEqual(result['status'], 'OBSERVED_CONTEXT_COMPATIBLE_COHORT_SAMPLES')
        self.assertFalse(result['RID_state_physical_mapping_attested'])
        for edit in ('missing', 'padding', 'invalid', 'identity'):
            changed = copy.deepcopy(envelope)
            if edit == 'missing': changed['filtered_report']['sanitized_records'].pop()
            if edit == 'padding': changed['filtered_report']['sanitized_records'][2]['record']['raw_batch_size'] = 3
            if edit == 'invalid': changed['filtered_report']['status'] = 'INVALID_INCOMPLETE_OR_REJECTED_PHASE_TRACE'
            if edit == 'identity': changed['journal_identity_matches_independent_file'] = False
            self.assertEqual(h.context_compatible_sample_coverage(changed, cases, windows)['status'], 'INVALID_COHORT_SAMPLE_COVERAGE')


if __name__ == '__main__':
    unittest.main()
