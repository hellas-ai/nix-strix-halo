#!/usr/bin/env python3
"""CPU source/ownership controls only; no HIP/Torch/server imports."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

spec = importlib.util.spec_from_file_location('kda_cross', Path(__file__).with_name('remote-helper.py'))
helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)


class FakeTensor:
    def __init__(self, values): self.values = list(values)
    def clone(self): return FakeTensor(self.values)
    def contiguous(self): return self


class FixtureCPU(unittest.TestCase):
    def test_matrix_budget_and_distinct_fusion_controls(self):
        rows = helper.matrix()
        self.assertEqual(len(rows), 6)
        chunks = {r['label']: sum((n + 63) // 64 for n in r['lengths']) for r in rows}
        self.assertEqual(chunks, dict(alone72=2, peer895=16, peer896=16, peer897=17,
                                    permuted896=16, wrong_slot896=16))
        self.assertTrue(all(sum(r['lengths']) <= 1024 for r in rows))
        self.assertEqual([r['label'] for r in rows if r['negative']], ['wrong_slot896'])

    def test_clone_all_three_inputs_prevents_V_alias_mutation(self):
        originals = [FakeTensor([n]) for n in range(3)]
        copies = helper.fresh_qkv(originals)
        for a, b in zip(originals, copies): self.assertIsNot(a, b)
        copies[2].values[0] = 900
        self.assertEqual(originals[2].values, [2])

    def observer_case(self, rows=16, flag=True, fail=False):
        called = []
        def original(**kwargs):
            called.append(kwargs)
            if fail: raise RuntimeError('CPU injection')
            return 123
        module = NS(chunk_kda_fwd_intra=original); observed = []
        with helper.observe_intra(module, observed):
            result = module.chunk_kda_fwd_intra(q=NS(shape=(1, 968, 16, 128)),
                chunk_indices=NS(shape=(rows, 2)), fuse_diagonal=flag, fuse_recompute=flag)
        self.assertIs(module.chunk_kda_fwd_intra, original)
        self.assertEqual(result, 123); self.assertEqual(len(called), 1)
        return observed[0]

    def test_observe_actual_flag_and_shape_small(self):
        self.assertEqual(self.observer_case()['selector_CTAs'], 256)

    def test_observe_actual_flag_and_shape_large(self):
        row = self.observer_case(17, False)
        self.assertEqual(row['selector_CTAs'], 272)
        self.assertIs(row['observed_fuse_recompute'], False)

    def test_restore_observer_on_kernel_exception(self):
        def original(**kwargs): raise RuntimeError('CPU injection')
        module = NS(chunk_kda_fwd_intra=original)
        with self.assertRaises(RuntimeError):
            with helper.observe_intra(module, []):
                module.chunk_kda_fwd_intra(q=NS(shape=(1, 968, 16, 128)),
                    chunk_indices=NS(shape=(16, 2)), fuse_diagonal=True, fuse_recompute=True)
        self.assertIs(module.chunk_kda_fwd_intra, original)

    def test_mismatched_selector_refused_before_kernel(self):
        called = []
        module = NS(chunk_kda_fwd_intra=lambda **kw: called.append(kw))
        with self.assertRaises(RuntimeError):
            with helper.observe_intra(module, []):
                module.chunk_kda_fwd_intra(q=NS(shape=(1, 968, 16, 128)),
                    chunk_indices=NS(shape=(16, 2)), fuse_diagonal=False, fuse_recompute=False)
        self.assertEqual(called, [])

    def test_integer_not_boolean_selector_refused(self):
        module = NS(chunk_kda_fwd_intra=lambda **kw: None)
        with self.assertRaises(RuntimeError):
            with helper.observe_intra(module, []):
                module.chunk_kda_fwd_intra(q=NS(shape=(1, 968, 16, 128)),
                    chunk_indices=NS(shape=(16, 2)), fuse_diagonal=1, fuse_recompute=1)

    def test_actual_installed_extend_and_generic_forwarding_contract(self):
        source = helper.PACKAGE / 'srt/layers/attention/linear/kernels/kda_triton.py'
        tree = ast.parse(source.read_text()); cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TritonKDAKernel')
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('extend', 'decode')]
        calls = []
        capture = lambda **kw: calls.append(kw)
        namespace = dict(chunk_kda=capture, fused_sigmoid_gating_delta_rule_update=capture)
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *methods], type_ignores=[])), str(source), 'exec'), namespace)
        q, k, v, g, b, pool, idx, loc, alog, bias = [object() for _ in range(10)]
        namespace['extend'](None, q, k, v, g, b, ssm_states=pool, cache_indices=idx,
             query_start_loc=loc, A_log=alog, dt_bias=bias, lower_bound=-5., beta_is_raw=True, return_intermediate_states=True)
        self.assertIs(calls[-1]['initial_state'], pool); self.assertIs(calls[-1]['initial_state_indices'], idx)
        self.assertIs(calls[-1]['cu_seqlens'], loc)
        self.assertTrue(calls[-1]['use_qk_l2norm_in_kernel']); self.assertTrue(calls[-1]['beta_is_raw'])
        self.assertTrue(calls[-1]['output_intermediate_states']); self.assertEqual(calls[-1]['lower_bound'], -5.)
        namespace['decode'](None, q, k, v, g, b, ssm_states=pool, cache_indices=idx,
             query_start_loc=loc, A_log=alog, dt_bias=bias, lower_bound=-5.)
        self.assertIs(calls[-1]['initial_state_source'], pool); self.assertTrue(calls[-1]['is_kda'])
        self.assertEqual(calls[-1]['lower_bound'], -5.); self.assertIs(calls[-1]['cu_seqlens'], loc)

    def test_protected_trees_and_existing_output_refused(self):
        for tree in (helper.ORIGIN, helper.WRAPPER_ORIGIN, Path(helper.RUNTIME)):
            with self.assertRaises(ValueError): helper.fresh_directory(tree / '__prohibited_cross_output__')
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError): helper.fresh_directory(Path(directory))
            alias = Path(directory) / 'alias'; alias.symlink_to('absent')
            with self.assertRaises(ValueError): helper.fresh_directory(alias)

    def test_own_bundle_result_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError): helper.fresh_result(Path(directory) / 'new.json', Path(directory))

    def test_progress_never_persists_exception_text(self):
        with tempfile.TemporaryDirectory() as directory:
            progress = helper.Progress(Path(directory) / 'gpu.json')
            with self.assertRaises(RuntimeError):
                with progress.stage('CPU-negative'):
                    raise RuntimeError('SECRET_CPU_RAW_EXCEPTION')
            text = (Path(directory) / 'progress.jsonl').read_text()
            self.assertNotIn('SECRET_CPU_RAW_EXCEPTION', text)
            row = json.loads((Path(directory) / 'progress.json').read_text())
            self.assertEqual(row['error_type'], 'RuntimeError'); self.assertEqual(len(row['error_sha256']), 64)

    def test_tampered_reference_refused_before_import(self):
        with tempfile.TemporaryDirectory() as directory:
            plan, bundle = helper.prepare(Path(directory) / 'fixture')
            (bundle / 'safe-v4-helper.py').write_text('raise RuntimeError("SHOULD_NOT_EXECUTE")\n')
            with self.assertRaisesRegex(RuntimeError, 'Immutable reference changed'):
                helper.cpu(plan, bundle)

    def test_tampered_parameter_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            plan, bundle = helper.prepare(Path(directory) / 'fixture')
            name = plan['parameters'][0]['file']
            (bundle / name).write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'Trained bytes changed'):
                helper.verify(plan, bundle)

    def test_unreviewed_geometry_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            plan, bundle = helper.prepare(Path(directory) / 'fixture')
            plan['target_tokens'] = 73
            with self.assertRaisesRegex(RuntimeError, 'target_tokens'):
                helper.verify(plan, bundle)


if __name__ == '__main__': unittest.main()
