#!/usr/bin/env python3
"""Focused frozen OMP/default/hook source controls; no network or GPU imports."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F = G / 'codex/omp-static-graph-fixture-v2'
R = Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20')
SOURCE = R / 'lib/python3.13/site-packages/sglang'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec); spec.loader.exec_module(obj)
    return obj


def functions(path):
    return {n.name: n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)}


def dump(node): return ast.dump(node, include_attributes=False)


class FrozenOMPTests(unittest.TestCase):
    def test_actual_default_plan_and_refusals_without_child_or_lease(self):
        outer = load('omp_frozen_outer_test', HERE / 'glm53-omp-static-graph-supervisor.py')
        h = outer.helper()
        with patch('os.open', side_effect=AssertionError('LEASE_OR_CHILD_FORBIDDEN')), \
             patch('fcntl.flock', side_effect=AssertionError('LEASE_FORBIDDEN')), \
             patch.object(subprocess, 'Popen', side_effect=AssertionError('CHILD_FORBIDDEN')):
            plan = outer.plan(h)
        self.assertFalse(plan['lease_or_child_opened'])
        self.assertEqual(len(plan['lanes']), 1)
        self.assertEqual(plan['lanes'][0]['seconds'], 3300)
        self.assertEqual(plan['lanes'][0]['adaptive'], '0')
        self.assertEqual(len(plan['files']), 9)
        with tempfile.TemporaryDirectory() as directory:
            other = Path(directory)
            for p in F.iterdir(): (other / p.name).write_bytes(p.read_bytes())
            with patch.object(outer, 'FIXTURE', other), patch.object(outer, 'PARENT', other / 'parent-arm.py'):
                outer.plan(h)
                (other / 'unlisted').write_text('unexpected')
                with self.assertRaisesRegex(ValueError, 'EXACT_INVENTORY'): outer.plan(h)
                (other / 'unlisted').unlink()
                (other / 'code115k.txt').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'FROZEN_SOURCE_PIN'): outer.plan(h)
        real_sha = h.sha
        def changed(path):
            return '0' * 64 if Path(path) == SOURCE / 'srt/model_executor/runner/glm53_graph_timing.py' else real_sha(path)
        with patch.object(h, 'sha', changed), self.assertRaisesRegex(ValueError, 'REUSED_DEPENDENCY_PIN'):
            outer.plan(h)

    def test_parent_input_bindings_only_and_original_owned_supervisor_body(self):
        old = (HERE / 'glm53-omp-session-graph-arm.py').read_text()
        expected = old.replace("W = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')", 'W = Path(__file__).resolve().parent')
        expected = expected.replace("ENV_SOURCE = G / 'codex/adaptive-numeric-env-v1.json'", "ENV_SOURCE = W / 'expected-env.json'")
        expected = expected.replace("W / 'lib/bench' / name", 'W / name')
        expected = expected.replace("G / 'codex/code115k.txt'", "W / 'code115k.txt'")
        old_hash = hashlib.sha256((HERE / 'glm53-omp-graph-journal.py').read_bytes()).hexdigest()
        new_hash = hashlib.sha256((F / 'glm53-omp-graph-journal.py').read_bytes()).hexdigest()
        expected = expected.replace(old_hash, new_hash)
        self.assertEqual(expected, (F / 'parent-arm.py').read_text())
        original = functions(G / 'codex/adaptive-session-supervisor-v1.py')
        current = functions(HERE / 'glm53-omp-static-graph-supervisor.py')
        for name in ('helper', 'argv', 'main'): self.assertEqual(dump(original[name]), dump(current[name]))
        old_run = ast.unparse(original['run'])
        old_run = old_run.replace('SESSION_PARENT_3000_SECOND_DEADLINE', 'SESSION_PARENT_3300_SECOND_DEADLINE')
        old_run = old_run.replace('COMPLETE_OFF_ON_SESSION', 'COMPLETE_STATIC_OMP_GRAPH_SESSION')
        old_run = old_run.replace('FAILED_OFF_ON_SESSION', 'FAILED_STATIC_OMP_GRAPH_SESSION')
        old_run = old_run.replace('len(completed) == 2', 'len(completed) == 1')
        self.assertEqual(dump(ast.parse(old_run).body[0]), dump(current['run']))
        parent = load('omp_frozen_parent_test', F / 'parent-arm.py')
        env = parent.candidate_env('0')
        self.assertEqual(parent.W, F)
        self.assertEqual(parent.ENV_SOURCE, F / 'expected-env.json')
        for key in ('SGLANG_GLM53_ADAPTIVE_PREFILL', 'SGLANG_GLM53_FORCE_DECODE_REFERENCE',
                    'SGLANG_GLM53_PREFILL_GEOMETRY_TRACE', 'SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'):
            self.assertEqual(env[key], '0')
        argv = parent.launch_argv(Path('/tmp/CPU_SOURCE_ONLY'), env)
        for key, value in (('SGLANG_GLM53_GRAPH_TIMING', '1'), ('SGLANG_GLM53_GRAPH_TIMING_EVERY', '32'),
                           ('SGLANG_GLM53_GRAPH_TIMING_SLOTS', '8')):
            self.assertIn(key + '=' + value, argv)

    def test_actual_installed_default_off_and_enabled_sampled_hook(self):
        hook = load('omp_installed_hook_test', SOURCE / 'srt/model_executor/runner/glm53_graph_timing.py')
        with patch.dict(os.environ, {}, clear=True): self.assertIsNone(hook.make_graph_timing(object()))
        class Full: pass
        class Event:
            def __init__(self, **kw): self.kw = kw; self.records = []
            def record(self, stream): self.records.append(stream)
            def query(self): return True
            def elapsed_time(self, other): return .5
        events = []
        def event(**kw):
            e = Event(**kw); events.append(e); return e
        device = SimpleNamespace(current_stream=lambda: 'fake-stream', is_current_stream_capturing=lambda: False,
                                 Event=event)
        runner = SimpleNamespace(model_runner=SimpleNamespace(model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type='glm5_next_text')), ps=SimpleNamespace(tp_rank=3),
            is_draft_worker=False), backend=Full(), enable_two_batch_overlap=False, enable_pdmux=False,
            device_module=device)
        backend_name = 'sglang.srt.model_executor.runner_backend.full_cuda_graph_backend'
        fake_modules = {'torch': SimpleNamespace(version=SimpleNamespace(hip='CPU_FAKE_HIP')),
                        backend_name: SimpleNamespace(FullCudaGraphBackend=Full)}
        with patch.dict(sys.modules, fake_modules), patch.dict(os.environ, {'SGLANG_GLM53_GRAPH_TIMING': '1'}, clear=True):
            timing = hook.make_graph_timing(runner)
        self.assertEqual((timing.every, len(timing.ring), timing.rank, timing.worker), (32, 8, 3, 'target'))
        self.assertEqual(len(events), 16)
        self.assertTrue(all(e.kw == {'enable_timing': True} and len(e.records) == 1 for e in events))
        emitted = []; timing.emit = emitted.append
        for step in range(1, 33):
            slot = timing.begin(lambda: {'forward_mode': 'DECODE'}, timing.clock())
            self.assertEqual(slot is not None, step == 32)
            timing.end(slot); timing.host_done(slot)
        timing.begin(lambda: {}, timing.clock())
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0]['collected_on_step'], 33)
        self.assertEqual(emitted[0]['graph_gpu_elapsed_ms'], .5)
        self.assertEqual(timing.dropped, 0)
        tree = ast.parse((SOURCE / 'srt/model_executor/runner/decode_cuda_graph_runner.py').read_text())
        run = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'execute')
        text = ast.unparse(run)
        ordered = [text.index(s) for s in ('timing_slot = graph_timing.begin(',
                  'output = self.backend.replay(', 'graph_timing.end(timing_slot)', 'graph_timing.host_done(timing_slot)')]
        self.assertEqual(ordered, sorted(ordered))

    def test_actual_bootstrap_id_transform_and_rank_env_transport(self):
        bootstrap = Path('/nix/store/f7in8lnqwa9rp4xm33gryfplljkgghws-pm4-bootstrap/sitecustomize.py')
        nodes = ast.parse(bootstrap.read_text())
        assign = next(n for n in ast.walk(nodes) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == '_id')
        guard = next(n for n in ast.walk(nodes) if isinstance(n, ast.If) and ast.unparse(n.test) == "_id and (not _id.endswith('-pm4'))")
        block = ast.Module(body=[assign, guard], type_ignores=[])
        cache_id = str(R)
        with patch.dict(os.environ, {'SGLANG_CACHE_NUMERICS_ID': cache_id}, clear=True):
            exec(compile(block, '<actual-CPU-only-bootstrap-id-block>', 'exec'), {'os': os})
            self.assertEqual(os.environ['SGLANG_CACHE_NUMERICS_ID'], cache_id + '-pm4')
            exec(compile(block, '<actual-CPU-only-bootstrap-id-block>', 'exec'), {'os': os})
            self.assertEqual(os.environ['SGLANG_CACHE_NUMERICS_ID'], cache_id + '-pm4')
        graph = load('omp_frozen_graph_test', F / 'glm53-omp-graph-journal.py')
        identity = next(n for n in ast.parse(graph.IDENTITY_SOURCE).body if isinstance(n, ast.FunctionDef) and n.name == 'identity')
        cache = next(n for n in ast.walk(identity) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'cache_id')
        check = next(n for n in ast.walk(identity) if isinstance(n, ast.Assert) and 'SGLANG_CACHE_NUMERICS_ID' in ast.unparse(n))
        subset = ast.Module(body=[cache, check], type_ignores=[])
        for pm4, suffix in (('1', '-pm4'), ('0', '')):
            ns = dict(RUNTIME=cache_id, EXPECTED={'GLM_PM4': pm4}, env={'SGLANG_CACHE_NUMERICS_ID': cache_id + suffix})
            exec(compile(subset, '<actual-node-identity-id-gate>', 'exec'), ns)
            ns['env']['SGLANG_CACHE_NUMERICS_ID'] = cache_id + ('-other' if pm4 == '0' else '')
            with self.assertRaises(AssertionError): exec(compile(subset, '<actual-node-identity-id-gate>', 'exec'), ns)
        engine = (SOURCE / 'srt/entrypoints/engine.py').read_text()
        self.assertIn('mp.set_start_method("spawn", force=True)', engine)
        base = G / 'codex/corrected-cache-tail-frozen-v5/src'
        rank = (base / 'glm_rank.sh').read_text()
        arm = (base / 'glm_arm.sh').read_text()
        self.assertIn('keep+="${e%%=*} "', arm)
        self.assertIn('case " ${GLM_KEEP_ENV:-} " in *" $v "*) continue ;; esac', rank)
        launcher = Path('/nix/store/jf8bjmfcrhx743nf38cphzl0ady67cm7-glm53-serve/bin/glm53-serve').read_text()
        self.assertNotIn('SGLANG_GLM53_GRAPH_TIMING', launcher)  # inherited setting is preserved


if __name__ == '__main__': unittest.main()
