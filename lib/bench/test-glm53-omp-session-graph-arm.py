#!/usr/bin/env python3
"""Focused source/producer controls; no HTTP, SSH, lease, GPU or service use."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


arm = load('omp_arm_cpu', HERE / 'glm53-omp-session-graph-arm.py')
graph = load('omp_graph_cpu', HERE / 'glm53-omp-graph-journal.py')
START = dict(pid=303, birth=31, boot='01234567-89ab-cdef-0123-456789abcdef', rank=0,
             cgroup_sha256='1' * 64, expected_flags_match=True, runtime_environment_match=True,
             monotonic_ns=1000, realtime_ns=10**12)
END = dict(START, monotonic_ns=2000, realtime_ns=10**12 + 1000)


def record(submit=1500, **updates):
    value = dict(diagnostic='full_model_graph_replay_span', pid=303, sampled_step=32,
                 collected_on_step=33, rank=0, worker='target', samples_dropped_busy_ring=0,
                 raw_batch_size=4, raw_num_tokens=4, captured_key_size=4,
                 captured_num_tokens=4, captured_tokens_per_request=1, ragged_verify=False,
                 capture_size_unit='requests', forward_mode='DECODE', attention_variant='dense',
                 lora_variant='nolora', stream_index=0, live_context_lengths=[115000] * 4,
                 live_context_max=115000, graph_gpu_elapsed_ms=61.5, host_graph_submit_ms=.07,
                 host_runner_submit_ms=.4, host_submit_end_monotonic_ns=submit,
                 gpu_interval='launch-stream start/end HIP event timestamps',
                 scope='model graph including dependencies; excludes host metadata and post-forward sampling')
    value.update(updates)
    return value


def envelope(row, **changes):
    value = {'MESSAGE': 'GLM53_GRAPH_TIMING ' + json.dumps(row), '_PID': '303',
             '_BOOT_ID': START['boot'].replace('-', ''), '__MONOTONIC_TIMESTAMP': '2',
             '__REALTIME_TIMESTAMP': str(END['realtime_ns'] // 1000)}
    value.update(changes)
    return json.dumps(value)


def execute_journal(path, lines, identity=None, limit=None):
    source = graph.journal_source(0, path, arm.candidate_env('0'), START, END)
    tree = ast.parse(source)
    # Substitute only /proc/systemctl identity reads. The entire actual journal
    # command, pinned filter, window selection and exclusive write body execute.
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'identity')
    fn.body = [ast.Return(value=ast.parse(repr(identity or graph.identity_fields(START)), mode='eval').body)]
    if limit is not None:
        node = next(n for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'MAX_RECORDS')
        node.value = ast.Constant(limit)
    raw = ('\n'.join(lines) + '\n').encode()
    with patch.object(subprocess, 'check_output', return_value=raw) as process:
        exec(compile(ast.fix_missing_locations(tree), '<actual-node-journal-body>', 'exec'), {})
        command = process.call_args.args[0]
    return json.loads(path.read_text()), command


class OMPGraphSourceTests(unittest.TestCase):
    def test_exact_measurement_and_static_env(self):
        retained = arm.G / 'codex/adaptive-session-arm-v1.py'
        assert arm.sha(retained) == '401c0a2d7c255ccb71b3ce1ee5cad66e393e4f8a656097fa451d4813a96f2c16'
        old = ast.parse(retained.read_text())
        new = ast.parse((HERE / 'glm53-omp-session-graph-arm.py').read_text())
        def method(tree, name):
            return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        self.assertEqual(ast.dump(method(old, 'measurement_argv'), include_attributes=False),
                         ast.dump(method(new, 'measurement_argv'), include_attributes=False))
        env = arm.candidate_env('0')
        for key in ('SGLANG_GLM53_ADAPTIVE_PREFILL', 'SGLANG_GLM53_FORCE_DECODE_REFERENCE',
                    'SGLANG_GLM53_PREFILL_GEOMETRY_TRACE', 'SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'):
            self.assertEqual(env[key], '0')
        self.assertEqual(env['GLM_SERVE_BIN'], arm.SERVE + '/bin/glm53-serve')
        self.assertEqual(env['SGLANG_GLM53_GRAPH_TIMING'], '1')
        self.assertEqual(env['GLM_EXTRA_ARGS'], '--prefill-decode-interval 4 --cuda-graph-bs-decode 1 2 3 4')
        with self.assertRaises(AssertionError): arm.candidate_env('1')

    def test_actual_node_filter_window_and_boot_format(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'filtered.json'
            value, command = execute_journal(out, [envelope(record()), envelope(record(submit=2500, sampled_step=64, collected_on_step=65))])
            journal = graph.validate_journal(value, 0, START, END)
        self.assertEqual(len(journal['records']), 1)
        self.assertEqual(value['excluded_outside_submit_window'], 1)
        self.assertIn('_PID=303', command)
        self.assertIn('_BOOT_ID=0123456789abcdef0123456789abcdef', command)
        self.assertIn('--lines=10001', command)
        self.assertFalse(value['raw_journal_persisted'])

    def test_fixed_identity_bounds_and_unknown_fields_refuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, rows, identity, limit in (
                ('wrong-boot', [envelope(record(), _BOOT_ID='f' * 32)], None, None),
                ('wrong-pid', [envelope(record(), _PID='304')], None, None),
                ('changed-birth', [envelope(record())], dict(graph.identity_fields(START), birth=32), None),
                ('record-limit', [envelope(record()), envelope(record(sampled_step=64))], None, 1),
            ):
                with self.subTest(name=name), self.assertRaises(AssertionError):
                    execute_journal(root / (name + '.json'), rows, identity, limit)
                self.assertFalse((root / (name + '.json')).exists())
            out = root / 'unknown.json'
            value, _ = execute_journal(out, [envelope(record(secret='RAW_CANARY_MUST_NOT_LEAVE_NODE'))])
            self.assertNotIn('RAW_CANARY_MUST_NOT_LEAVE_NODE', out.read_text())
            with self.assertRaises(AssertionError): graph.validate_journal(value, 0, START, END)
            with self.assertRaises(AssertionError):
                graph.journal_source(0, root / 'step.json', {}, START, dict(END, realtime_ns=10**12 + 2 * 10**9))

    def test_all_harvests_precede_remove_and_restoration_is_independent(self):
        tree = ast.parse((HERE / 'glm53-omp-session-graph-arm.py').read_text())
        execute = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'execute')
        trial = next(n for n in execute.body if isinstance(n, ast.Try))
        final = ast.unparse(ast.Module(body=trial.finalbody, type_ignores=[]))
        self.assertLess(final.index('harvest(graph_start, graph_end)'), final.index("'--remove'"))
        self.assertIn("phase='graph-harvest'", final)
        self.assertIn("phase='remove'", final)
        self.assertIn("phase='final-snapshot'", final)
        self.assertIn("phase='final-idle'", final)
        for path in (HERE / 'glm53-omp-graph-journal.py', HERE / 'glm53-omp-session-graph-arm.py'):
            compile(path.read_text(), str(path), 'exec')
        compile(graph.clock_source(0, Path('/tmp/not-created-clock.json'), arm.candidate_env('0')),
                '<node-clock-source>', 'exec')


if __name__ == '__main__': unittest.main()
