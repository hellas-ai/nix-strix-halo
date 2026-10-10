#!/usr/bin/env python3
"""CPU arithmetic checks for the saved extractor; no active run reads."""
import importlib.util
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('saved_native',HERE/'glm53-msar-native-b61p-saved-v1.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)

class Pairing(unittest.TestCase):
    def rows(self):
        rows=[dict(phase='affinity',point='setup',baseline_cpu=3,candidate_cpu=5,
                   package0=0,package1=0,core0=1,core1=2)]
        # The matching core pairs are baseline100/candidate60 on CPU3 and
        # baseline90/candidate70 on CPU5; matching same samples would be wrong.
        for step,(name,value) in enumerate((('two-shot',100),('one-shot',70),('one-shot',60),('two-shot',90))):
            assignment=step//2
            rows.append(dict(phase='affinity',point='timing',bytes=12288,assignment=assignment,sample=step,
                             baseline_cpu=5 if assignment else 3,candidate_cpu=3 if assignment else 5))
            rows.append(dict(phase='timing',algorithm=name,dtype='bf16',bytes=12288,sample=assignment,
                             core_assignment=assignment,**{key:value for key in M.METRICS}))
        return rows

    def test_pairs_use_actual_cpu_and_opposite_samples(self):
        pairs=M.core_pairs(self.rows())
        self.assertEqual([(v['logical_cpu'],v['physical_core'],v['baseline_sample'],v['candidate_sample']) for v in pairs],
                         [(3,1,0,1),(5,2,1,0)])
        for metric in M.METRICS:
            self.assertEqual([v['metrics'][metric]['gain_us'] for v in pairs],[40,20])
            self.assertAlmostEqual(pairs[0]['metrics'][metric]['relative_gain'],.4)
        rows=self.rows();rows.pop(1)
        with self.assertRaises(AssertionError):M.core_pairs(rows)

    def test_bad_duplicate_same_sample_or_missing_lane_refused(self):
        rows=self.rows();rows[-1]['algorithm']='one-shot'
        with self.assertRaises(AssertionError):M.core_pairs(rows)
        rows=self.rows();rows[6]['sample']=0
        with self.assertRaises(AssertionError):M.core_pairs(rows)
        rows=self.rows()[:-2]
        with self.assertRaises(AssertionError):M.core_pairs(rows)

if __name__=='__main__':unittest.main()
