#!/usr/bin/env python3
"""CPU tests with synthetic saved data; no child processes or live operations."""
import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('saved_spans', HERE / 'extract.py')
x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x)


def row(step=32, stamp=200, **extra):
    result = {'forward_mode': 'DECODE', 'raw_batch_size': 4, 'raw_num_tokens': 4, 'captured_key_size': 4,
        'capture_size_unit': 'requests', 'captured_num_tokens': 4, 'captured_tokens_per_request': 1,
        'ragged_verify': False, 'attention_variant': 'sparse', 'lora_variant': None, 'stream_index': None,
        'live_context_lengths': [4000, 4001, 4002, 4003], 'live_context_max': 4003, 'sampled_step': step,
        'rank': 0, 'worker': 'target', 'pid': 2000, 'diagnostic': 'full_model_graph_replay_span',
        'gpu_interval': 'launch-stream start/end HIP event timestamps',
        'scope': 'model graph including dependencies; excludes host metadata and post-forward sampling',
        'host_graph_submit_ms': .04, 'host_runner_submit_ms': .7, 'host_submit_end_monotonic_ns': stamp,
        'graph_gpu_elapsed_ms': 80.0, 'collected_on_step': step + 2, 'samples_dropped_busy_ring': 0}
    result.update(extra)
    return result


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + '\n')


class Tests(unittest.TestCase):
    identity = {'rank': 0, 'pid': 2000, 'birth': 1000}

    def spans(self, rows, low=100, high=300):
        return x.rank_spans(rows, self.identity, low, high, 32)

    def test_per_rank_filter_bracket_and_geometry(self):
        rows = [row(32, 100), row(64, 300, graph_gpu_elapsed_ms=100), row(96, 301),
                row(128, 200, pid=3000), row(160, 200, raw_batch_size=1, raw_num_tokens=1,
                    captured_key_size=1, captured_num_tokens=1, live_context_lengths=[4000], live_context_max=4000),
                row(192, 200, rank=1)]
        r = self.spans(rows)
        self.assertEqual(r['samples'], 2)
        self.assertEqual(r['milliseconds']['graph_gpu_elapsed_ms']['median'], 90)
        self.assertEqual(r['outside_bracket_matching_samples'], 1)
        self.assertEqual(r['saved_samples_other_pid_rank_worker'], 2)
        self.assertEqual(r['excluded_in_bracket_non_c4_decode'], 1)

    def test_delayed_collection_keeps_original_submit_bracket(self):
        r = self.spans([row(collected_on_step=320, samples_dropped_busy_ring=7)])
        self.assertEqual(r['samples'], 1)
        self.assertEqual(r['collection_delay_steps']['median'], 288)
        self.assertEqual(r['observed_cumulative_busy_ring_drops']['max'], 7)

    def test_duplicate_and_cadence_refused(self):
        for rows in ([row(), row()], [row(sampled_step=33)]):
            with self.assertRaises(ValueError): self.spans(rows)

    def test_geometry_and_rank_negative_controls(self):
        for kwargs in ({'captured_tokens_per_request': 2}, {'raw_num_tokens': 8}, {'rank': 3}, {'pid': 3000}):
            with self.assertRaises(ValueError): self.spans([row(**kwargs)])

    def test_nonfinite_negative_bool_refused(self):
        for kwargs in ({'graph_gpu_elapsed_ms': float('nan')}, {'host_graph_submit_ms': -.1},
                       {'pid': True}, {'live_context_max': True}, {'samples_dropped_busy_ring': -1}):
            with self.assertRaises(ValueError): self.spans([row(**kwargs)])

    def test_unknown_or_secret_fields_never_echoed(self):
        for kwargs in ({'secret': 'secret-do-not-echo'}, {'scope': 'secret-do-not-echo'}):
            with self.assertRaises(ValueError) as e: self.spans([row(**kwargs)])
            self.assertNotIn('secret-do-not-echo', str(e.exception))

    def test_missing_fields_and_invalid_context(self):
        r = row(); del r['host_graph_submit_ms']
        with self.assertRaises(ValueError): self.spans([r])
        with self.assertRaises(ValueError): self.spans([row(live_context_lengths=[4003])])
        with self.assertRaises(ValueError): self.spans([row(live_context_max=9999)])

    def test_unsampled_gaps_are_not_inferred_as_drops(self):
        r = self.spans([row(32, 150), row(160, 250)])
        self.assertEqual(r['selected_sample_step_gaps'], {128: 1})
        self.assertEqual(r['observed_cumulative_busy_ring_drops']['max'], 0)

    def test_percentiles_and_no_cross_rank_sum(self):
        d = x.distribution([10, 20, 100])
        self.assertEqual(d['median'], 20)
        self.assertAlmostEqual(d['p95'], 92)
        self.assertEqual(set(d), {'n', 'min', 'p05', 'median', 'p95', 'max', 'mean', 'quantile_method'})
        self.assertNotIn('sum', self.spans([row()]))

    def test_not_restored_gate_reads_only_receipt(self):
        calls = []
        def fake_read(path):
            calls.append(path.name)
            return {'restored': False, 'failure': None}
        with patch.object(x, 'read', fake_read), self.assertRaises(ValueError):
            x.restored_gate(Path('/inactive'), Path('/inactive-checks'))
        self.assertEqual(calls, ['normal-forced-bridge-receipt.json'])

    def test_inventory_extra_file_and_symlink_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp); (p / 'a').write_text('a'); wanted = x.inventory(p)
            x.verify_inventory(p, wanted)
            (p / 'b').write_text('b')
            with self.assertRaises(ValueError): x.verify_inventory(p, wanted)
            (p / 'b').unlink(); (p / 'a').rename(p / 'orig'); (p / 'a').symlink_to(p / 'orig')
            with self.assertRaises(ValueError): x.verify_inventory(p, {'a': x.sha(p / 'a'), 'orig': x.sha(p / 'orig')})

    def test_output_cannot_mutate_inputs_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp); source = p / 'input'; source.mkdir()
            with self.assertRaises(ValueError): x.output_gate(source / 'report.json', (source,))
            report = p / 'report.json'; report.write_text('existing')
            with self.assertRaises(ValueError): x.output_gate(report, (source,))
            x.output_gate(p / 'fresh.json', (source,))

    def test_completed_numerical_fail_is_not_quality_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            r, c = Path(tmp) / 'run', Path(tmp) / 'checks'
            boots = {h: str(i) for i, h in enumerate(x.HOST_RANKS)}
            for side in ('before', 'after'): write(r / 'plain-arm' / ('boots-' + side + '.json'), boots)
            write(r / 'plain-arm/production-chat.json', {'status': 'PASS', 'answer': '42'})
            for root in (r / 'plain-arm', c):
                write(root / 'phase.owner.json', {'pid': 3000})
                write(root / 'phase.cleanup.json', {'status': 'PASS', 'remaining_owned_descendants': []})
            receipt = {'restored': True, 'failure': None, 'status': 'FAIL_NORMAL_FORCED_BRIDGE',
                       'bundle_sha256': x.BUNDLE_SHA, 'files': x.inventory(r)}
            write(r / 'normal-forced-bridge-receipt.json', receipt)
            flags = {k: True for k in ('same_four_boots_and_benign_dropins', 'final_active_99_absent',
                     'strict_idle', 'extra_owned_cleanup_zero', 'outer_qualified')}
            write(c / 'result.json', dict(flags, wrapper_exit=1, inner_driver_exit=1,
                  qualified_control_status=receipt['status'], numeric_receipt={'receipt_sha256': x.sha(r / 'normal-forced-bridge-receipt.json')}))
            write(c / 'source.json', {'parent_sha256': x.PARENT_SHA, 'bridge_bundle_sha256': x.BUNDLE_SHA})
            snapshots = {'failures': [], 'nodes': {h: {'boot': boots[h], 'dropins': []} for h in x.HOST_RANKS}}
            for side in ('before', 'after'): write(c / (side + '.json'), snapshots)
            write(c / 'idle-after.json', {'loads': [{k: 0 for k in ('num_running_reqs', 'num_waiting_reqs',
                  'num_waiting_uncached_tokens', 'num_active_tokens')}]})
            value, proof = x.restored_gate(r, c)
            self.assertEqual(value['status'], 'FAIL_NORMAL_FORCED_BRIDGE')
            self.assertEqual(proof['inner_cleanup_pairs'], 1)
            snapshots['nodes']['strix-1']['boot'] = 'changed'
            write(c / 'after.json', snapshots)
            with self.assertRaises(ValueError): x.restored_gate(r, c)

    def test_source_is_saved_data_only_and_fields_match_frozen_source(self):
        tree = ast.parse((HERE / 'extract.py').read_text())
        modules = {n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)}
        self.assertFalse(modules & {'subprocess', 'urllib', 'socket', 'torch', 'requests', 'os', 'signal'})
        source = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/normal-forced-bridge-arm-v1/src/lib/bench/glm53-quality-arm.py')
        parsed = ast.parse(source.read_text())
        assignment = next(n for n in parsed.body if isinstance(n, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == 'TIMING_FIELDS' for t in n.targets))
        self.assertEqual(x.FIELDS, set(ast.literal_eval(assignment.value)))


if __name__ == '__main__': unittest.main()
