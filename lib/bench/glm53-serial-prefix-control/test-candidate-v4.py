#!/usr/bin/env python3
"""Local-only 0064 candidate migration checks against actual saved bindings."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import urllib.request

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('serial_candidate_v4', HERE / 'prepare-candidate-v4.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def proof(key): return json.loads((m.G / m.PROOFS[key][0]).read_bytes())


class CandidateCPU(unittest.TestCase):
    def test_actual_package_candidate_preserves_core_and_is_unlaunchable(self):
        old = json.loads((m.BASE / 'manifest.json').read_bytes())
        before = {k: m.sha(m.BASE / k) for k in (*old['files'], 'manifest.json')}
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(subprocess, 'Popen', side_effect=AssertionError('NO_SUBPROCESS')), \
                patch.object(urllib.request, 'urlopen', side_effect=AssertionError('NO_HTTP')), \
                patch.object(socket, 'create_connection', side_effect=AssertionError('NO_NETWORK')):
            out = Path(temp) / 'candidate'; result = m.prepare(out)
            current = json.loads((out / 'manifest.json').read_bytes())
            self.assertEqual(result['listed_files'], 49)
            self.assertEqual(result['runtime_source_pins'], 21)
            self.assertEqual(current['status'], m.UNSEALED)
            self.assertIsNone(current['binding']['root_review_receipt'])
            self.assertIsNone(current['binding']['revision'])
            self.assertEqual(current['bounds'], old['bounds'])
            self.assertEqual(current['interpreters'], old['interpreters'])
            old_plan = json.loads((m.BASE / 'plan.json').read_bytes())
            new_plan = json.loads((out / 'plan.json').read_bytes())
            new_plan['runtime'] = old_plan['runtime']; self.assertEqual(new_plan, old_plan)
            old_env = json.loads((m.BASE / 'expected-env.json').read_bytes())
            new_env = json.loads((out / 'expected-env.json').read_bytes())
            new_env['plain'].update({k: old_env['plain'][k] for k in ('GLM_RUNTIME', 'GLM_SERVE_BIN')})
            self.assertEqual(new_env, old_env)
            changed = {name for name, pin in old['files'].items() if current['files'][name] != pin}
            self.assertEqual(changed, {'guards/glm_arm.sh', 'expected-env.json', 'plan.json',
                'launcher-provenance.json', 'installed_cpu_receipt.json', 'source_binary_correspondence.json'})
            actual = {str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()}
            self.assertEqual(actual, set(current['files']) | {'manifest.json'})
            self.assertFalse(any(p.is_symlink() or p.suffix == '.pyc' for p in out.rglob('*')))
            # Execute the exact frozen transport.verify function, with no
            # adapter/controller/module import or live callback.
            source = (m.BASE / 'src/transport.py').read_text(); tree = ast.parse(source)
            node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'verify')
            namespace = {'Path': Path, 'json': json, 'sha': m.sha, 'check': m.check}
            exec(compile(ast.Module(body=[node], type_ignores=[]), 'frozen-transport.verify', 'exec'), namespace)
            with self.assertRaisesRegex(ValueError, 'LIVE_BINDING_DISABLED'):
                namespace['verify'](out, result['manifest_sha256'])
            with self.assertRaisesRegex(ValueError, 'FRESH_UNSEALED_NAMESPACE_REQUIRED'):
                m.prepare(out)
        self.assertEqual(before, {k: m.sha(m.BASE / k) for k in before})

    def test_installed_actual_method_scope_is_required(self):
        value = proof('installed_cpu'); m.validate_cpu(value)
        for field in ('source_mode', 'actual_method', 'GPU', 'pins'):
            bad = deepcopy(value)
            if field == 'source_mode': bad['source_mode'] = 'baseline_forward_patch'
            elif field == 'actual_method': bad['installed_binding']['actual_candidate_method_bodies_executed'] = False
            elif field == 'GPU': bad['GPU_qualified'] = True
            else: bad['proposed_pins'][m.UNIFIED] = '0' * 64
            with self.subTest(field=field), self.assertRaises(ValueError): m.validate_cpu(bad)

    def test_incremental_scope_rejects_other_changes_or_full_elf_identity(self):
        cpu = proof('installed_cpu'); value = proof('correspondence')
        m.validate_correspondence(value, cpu)
        for field in ('delta', 'runtime', 'patch', 'numerical', 'ELF', 'text', 'wrapper'):
            bad = deepcopy(value)
            if field == 'delta': bad['source_delta']['changed'].append('srt/layers/sampler.py')
            elif field == 'runtime': bad['candidate_runtime'] = m.OLD_RUNTIME
            elif field == 'patch': bad['reviewed_inputs']['patch_sha256'] = '0' * 64
            elif field == 'numerical': bad['numerical_control_pass'] = True
            elif field == 'ELF': bad['shared_objects']['all_elf_bytes_identical'] = True
            elif field == 'text': bad['shared_objects']['libraries'][0]['levels'][0]['text_and_rodata_identical'] = False
            else: bad['runtime_entrypoints'][0]['runtime_path_only_change'] = False
            with self.subTest(field=field), self.assertRaises(ValueError): m.validate_correspondence(bad, cpu)

    def test_old_observation_does_not_attest_new_class_or_allow_identity_drift(self):
        value = proof('historical_cache_class'); rows = m.validate_observation(value)
        self.assertEqual({r['rank'] for r in rows}, {0, 1, 2, 3})
        self.assertEqual({r['impl'] for r in rows}, {'UnifiedRadixCache'})
        for field in ('pid', 'boot', 'class', 'duplicate', 'qualification'):
            bad = deepcopy(value); node = bad['nodes']['strix-3'][0]['node_diagnostic']
            if field == 'pid': node['journal']['candidate_cache_startup'][0]['pid'] += 1
            elif field == 'boot': node['current_boot'] = 'different-boot'
            elif field == 'class': node['journal']['candidate_cache_startup'][0]['impl'] = 'MambaRadixCache'
            elif field == 'duplicate': node['journal']['candidate_cache_startup'] *= 2
            else: bad['numerical_control_qualified'] = True
            with self.subTest(field=field), self.assertRaises(ValueError): m.validate_observation(bad)

    def test_old_manifest_and_exact_inventory_required(self):
        old = json.loads((m.BASE / 'manifest.json').read_bytes())
        bad = deepcopy(old); bad['status'] = m.UNSEALED
        with self.assertRaisesRegex(ValueError, 'ORIGINAL_B3_BINDING'): m.closure(m.BASE, bad)
        bad = deepcopy(old); bad['files']['unexpected.pyc'] = '0' * 64
        with self.assertRaises(ValueError): m.closure(m.BASE, bad)
        bad = deepcopy(old); bad['files']['src/transport.py'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'BASE_FILE_PIN'): m.closure(m.BASE, bad)


if __name__ == '__main__': unittest.main()
