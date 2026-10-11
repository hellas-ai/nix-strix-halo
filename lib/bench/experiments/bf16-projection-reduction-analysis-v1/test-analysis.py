#!/usr/bin/env python3
"""Small CPU controls of saved-only arithmetic, completion and corruption guards."""
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('reduction_saved_analysis',HERE/'analyze.py')
A=importlib.util.module_from_spec(spec);spec.loader.exec_module(A)
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
RUN=G/'runs/codex-bf16-projection-reduction-v1'
FIXTURE=G/'codex/bf16-projection-reduction-owned-fixture-v1'
PACKET=G/'codex/bf16-projection-reduction-root-terminal-packet-v1.json'


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.C,cls.P,cls.S,cls.inventory=A.sources()

    def test_exact_classes_and_unrounded_error_keep_distinct_questions(self):
        rows=[(0x3f80,0)]*2+[(0x3f81,0x8000)]*2+[(0x3f80,0)]*2
        classes=A.row_classes(rows)
        self.assertEqual(classes['unique_classes'],2)
        self.assertEqual([r['row_ranges'] for r in classes['classes']],[[[0,2],[4,6]],[[2,4]]])
        self.assertEqual(classes['class_transition_boundaries'],[2,4])
        self.assertEqual(classes['observed_boundary_gcd'],2)
        self.assertIsNone(A.row_classes([(0,)]*8)['observed_boundary_gcd'])
        self.assertEqual(A.row_classes([(0,),(0x8000,)])['unique_classes'],2)
        target=(self.P.bf16_fraction(0x3f80)+self.P.bf16_fraction(0x3f81))/2
        ref=dict(exact_numerator=target.numerator,exact_denominator=target.denominator)
        result=A.exact_error(self.P,[(0x3f80,),(0x3f81,),(0x7fc1,),(0x7f80,)],[ref])
        self.assertEqual(result['finite_elements'],2)
        self.assertEqual(result['nonfinite_elements'],2)
        self.assertEqual(result['exact_unrounded_dyadic_value_elements'],0)
        self.assertEqual(result['maximum_finite_absolute_exact_dot_error'],1/256)
        self.assertEqual(result['finite_exact_dot_rms_error'],1/256)
        zero=A.exact_error(self.P,[(0,),(0x8000,)],[dict(exact_numerator=0,exact_denominator=1)])
        self.assertEqual(zero['exact_unrounded_dyadic_value_elements'],2)
        self.assertEqual(zero['maximum_finite_absolute_exact_dot_error'],0)

    def test_bad_root_packet_refuses_before_numerical_archive_read(self):
        original=Path.read_bytes;accessed=[]
        def read(path):
            accessed.append(path)
            if path in (RUN/'gpu.json',RUN/'phase-rows.bin'):raise AssertionError('NUMERICAL_READ_BEFORE_TERMINAL_GUARD')
            return original(path)
        with mock.patch.object(A,'sources',return_value=(self.C,self.P,self.S,self.inventory)),mock.patch.object(Path,'read_bytes',read):
            with self.assertRaisesRegex(ValueError,'ROOT_TERMINAL_PACKET_HASH'):
                A.assess(RUN,FIXTURE,PACKET,'0'*64)
        self.assertNotIn(RUN/'phase-rows.bin',accessed)
        self.assertNotIn(RUN/'gpu.json',accessed)

    def test_existing_actual_validator_refuses_raw_and_backend_corruption(self):
        report=json.loads((RUN/'gpu.json').read_bytes());raw=(RUN/'phase-rows.bin').read_bytes()
        references=json.loads((FIXTURE/'channel-references.json').read_bytes())
        provider=json.loads((FIXTURE/'provider-evidence.json').read_bytes())
        hip=json.loads((FIXTURE/'plan.json').read_bytes())['bindings']['HIP_library']
        gate=type('Gate',(),{'need':staticmethod(self.C.need)})
        def validate(value,packet):
            self.S.validate_report(gate,value,raw=packet,component=self.P,references=references,
                                   expected_provider=provider,expected_hip=hip)
        validate(report,raw)
        damaged=bytearray(raw);damaged[0]^=1
        with self.assertRaisesRegex(ValueError,'RAW_PHASE_INVENTORY'):validate(report,bytes(damaged))
        # Preserve the original immutable source/data and exercise its real typed gate.
        damaged_report=json.loads(json.dumps(report))
        strict=next(c for c in damaged_report['calls'] if c['lane']=='strict_bf16')
        strict['backend_applied']['allow_bf16_reduced_precision_reduction_split_k']=True
        with self.assertRaisesRegex(ValueError,'BACKEND_MODE_AND_RESTORATION'):validate(damaged_report,raw)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)


if __name__=='__main__':unittest.main()
