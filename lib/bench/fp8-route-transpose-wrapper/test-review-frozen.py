"""Saved/source CPU negatives; no kernels, preparation or fleet operations."""
import copy, importlib.util, json, sys, unittest
from pathlib import Path
sys.dont_write_bytecode=True
path=Path(__file__).with_name('review-frozen.py')
s=importlib.util.spec_from_file_location('transpose_saved_review_tests',path);f=importlib.util.module_from_spec(s);s.loader.exec_module(f)

class SavedOnly(unittest.TestCase):
    def test_actual_saved_frozen_review(self):
        result=f.review();self.assertEqual(result['actual_CPU_tests'],52);self.assertEqual(len(result['files']),23)
        self.assertEqual(len(result['unchanged_boundaries']),21);self.assertTrue(result['root_audit_byte_reproduced'])
        self.assertEqual(result['native_equality'],'UNMEASURED');self.assertEqual(result['production_health'],'UNASSESSED')
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_timing_before_gate_rejected_by_actual_source_order(self):
        source=(f.F/'remote-helper.py').read_text()
        bad=source.replace('require_exactness(report);', '',1).replace('graph.graph_timings(torch,native,modules,launch,plan,report,progress,out)',
            'graph.graph_timings(torch,native,modules,launch,plan,report,progress,out);require_exactness(report)',1)
        with self.assertRaisesRegex(ValueError,'precede timing'):f.ordering(bad)

    def test_wrong_actual_module_or_axis_rejected(self):
        source=(f.F/'remote-helper.py').read_text()
        for before,after in [("bundle/'transposed.py','transpose_candidate_axes'","bundle/'candidate.py','transpose_candidate_axes'"),
                             ('Lane(transposed,0)','Lane(transposed,1)')]:
            with self.assertRaises(ValueError):f.ordering(source.replace(before,after,1))

    def test_cpu_false_native_claims_source_corruption_counts_and_bool_rejected(self):
        files=json.loads((f.F/'manifest.json').read_text())['files']
        original=json.loads((f.G/'codex/fp8-route-transpose-prefill-frozen-cpu-v1.json').read_text())
        for key in ('GPU_initialized','live_actions','native_bit_pass','performance_gain_claim'):
            bad=copy.deepcopy(original);bad[key]=True
            with self.assertRaises(ValueError):f.cpu_contract(bad,files)
        for key,value in [('tests',True),('tests',15),('source_sha256','0'*64),('returncode',False)]:
            bad=copy.deepcopy(original);bad['suites']['test-transpose.py'][key]=value
            with self.assertRaises(ValueError):f.cpu_contract(bad,files)
        bad=copy.deepcopy(original);bad['tests']=True
        with self.assertRaises(ValueError):f.cpu_contract(bad,files)

    def test_only_transient_cpu_log_hashes_ignored(self):
        original=json.loads((f.G/'codex/fp8-route-transpose-prefill-frozen-cpu-v1.json').read_text());other=copy.deepcopy(original)
        other['suites']['test-transpose.py']['stderr_sha256']='0'*64
        self.assertEqual(f.comparable_cpu(original),f.comparable_cpu(other))
        other['CPU_runner_sha256']='0'*64
        self.assertNotEqual(f.comparable_cpu(original),f.comparable_cpu(other))

if __name__=='__main__':unittest.main(verbosity=2)
