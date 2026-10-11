#!/usr/bin/env python3
"""CPU controls of exact references, actual installed getters, and persistence."""
import ast
import builtins
import contextlib
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
from typing import Any
import unittest
from unittest import mock

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('projection_reduction_cpu',HERE/'component.py')
P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)


def installed_backend():
    """Execute exact pure getter/setter class against a stateful CPU _C stub."""
    state={'reduction':(True,True),'tf32':True}
    hooks=NS(_get_cublas_allow_bf16_reduced_precision_reduction=lambda:state['reduction'],
        _set_cublas_allow_bf16_reduced_precision_reduction=lambda a,b:state.__setitem__('reduction',(a,b)),
        _get_cublas_allow_tf32=lambda:state['tf32'],_set_cublas_allow_tf32=lambda v:state.__setitem__('tf32',v))
    tree=ast.parse(P.checked(P.API,P.API_SHA));node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='cuBLASModule')
    scope={'Any':Any,'torch':NS(_C=hooks)};exec(compile(ast.Module(body=[node],type_ignores=[]),str(P.API),'exec'),scope)
    return NS(backends=NS(cuda=NS(matmul=scope['cuBLASModule']()))),state


class ByteTensor:
    def __init__(self,raw,shape=None,repeat_row=None):self.raw=bytes(raw);self.shape=shape or (len(raw)//2,);self.repeat_row=repeat_row;self.dtype='BF16'
    def clone(self):return ByteTensor(self.raw,self.shape,self.repeat_row)
    def reshape(self,*shape):self.shape=shape;return self
    def to(self,dtype):return self
    def repeat(self,m,n):return ByteTensor(b'',(m,P.K),self.raw)
    def stride(self):return (self.shape[1],1)
    def __getitem__(self,row):return ByteTensor(self.repeat_row)
    def detach(self):return self
    def cpu(self):return self
    def view(self,dtype):return self
    def numpy(self):return self
    def tobytes(self):return self.raw


class Tests(unittest.TestCase):
    def test_actual_installed_tuple_getters_and_restore_on_error(self):
        torch,state=installed_backend();original=P.settings(torch)
        cls=type(torch.backends.cuda.matmul)
        self.assertEqual(cls._parse_reduction_setting(False,'BF16'),(False,True))
        self.assertEqual(cls._parse_reduction_setting((False,False),'BF16'),(False,False))
        with P.lane_settings(torch,'strict_bf16',original) as actual:
            self.assertEqual((actual['allow_bf16_reduced_precision_reduction'],actual['allow_bf16_reduced_precision_reduction_split_k']),(False,False))
        self.assertEqual(P.settings(torch),original)
        with self.assertRaisesRegex(RuntimeError,'INJECTED'):
            with P.lane_settings(torch,'fp32_cast_bf16',original) as actual:
                self.assertFalse(actual['allow_tf32']);raise RuntimeError('INJECTED')
        self.assertEqual(P.settings(torch),original)
        state['reduction']=(False,False)
        with self.assertRaisesRegex(RuntimeError,'DRIFT'): 
            with P.lane_settings(torch,'default_bf16',original):pass

    def test_exact_nearest_even_reference_sign_subnormals_and_special_values(self):
        self.assertEqual(P.exact_round_bf16(Fraction()),0)
        self.assertEqual(P.exact_round_bf16((P.bf16_fraction(0x3f80)+P.bf16_fraction(0x3f81))/2),0x3f80)
        self.assertEqual(P.exact_round_bf16((P.bf16_fraction(0x3f81)+P.bf16_fraction(0x3f82))/2),0x3f82)
        self.assertEqual(P.exact_round_bf16(-(P.bf16_fraction(0x3f80)+P.bf16_fraction(0x3f81))/2),0xbf80)
        self.assertEqual(P.exact_round_bf16(P.bf16_fraction(1)/2),0)
        self.assertEqual(P.exact_round_bf16(-P.bf16_fraction(1)/2),32768)
        self.assertEqual(P.exact_round_bf16(P.bf16_fraction(1)*Fraction(3,2)),2)
        with self.assertRaisesRegex(RuntimeError,'NONFINITE'):P.bf16_fraction(0x7fc1)
        self.assertEqual(P.special_values(struct.pack('<6H',0,32768,0x7f80,0xff80,0x7fc1,0xffc2)),
                         dict(nan=2,positive_infinity=1,negative_infinity=1,positive_zero=1,negative_zero=1))

    def test_source_references_and_balanced_calls_are_predeclared(self):
        refs=json.loads((HERE/'channel-references.json').read_bytes())
        self.assertEqual([len(r['channels']) for r in refs['ranks']],[12,18,14,13])
        self.assertEqual([sum(c['role']=='captured_cold_seed_changed' for c in r['channels']) for r in refs['ranks']],[3,9,5,4])
        self.assertEqual(P.ORDERS[0],tuple(reversed(P.ORDERS[1])))
        for row in refs['ranks']:
            for c in row['channels']:
                self.assertEqual(P.exact_round_bf16(Fraction(c['exact_numerator'],c['exact_denominator'])),c['exact_dyadic_round_BF16_word'])
                self.assertEqual(c['cold_word']==c['seed_word'],c['role']=='representative_unchanged')
        old=HERE.parent/'bf16-projection-placement-owned-v1'
        self.assertEqual((HERE/'base-projection.py').read_bytes(),(old/'projection.py').read_bytes())
        self.assertEqual((HERE/'data/input-row-bf16.bin').read_bytes(),(old/'data/input-row-bf16.bin').read_bytes())

    def test_phase_periods_nan_zeros_and_full_row_copy(self):
        row0=bytearray(P.N*2);row1=bytearray(P.N*2)
        struct.pack_into('<H',row0,0,0x3f80);struct.pack_into('<H',row1,0,0x3f81)
        struct.pack_into('<H',row0,2,0);struct.pack_into('<H',row1,2,32768)
        raw=bytes(row0+row1)*(P.M//2)
        refs=[dict(channel=i,role='CPU_CONTROL',exact_numerator=1 if i==0 else 0,exact_denominator=1,exact_dyadic_round_BF16_word=0x3f80 if i==0 else 0) for i in (0,1)]
        selected,rows,metrics=P.phase_metrics(raw,[0,1],refs)
        self.assertEqual(len(selected),P.M*4)
        self.assertEqual([r['minimum_divisor_of1024_period'] for r in metrics],[2,2])
        self.assertEqual(metrics[0]['rows_matching_exact_round'],512)
        self.assertEqual(metrics[1]['negative_zero_rows'],512)
        self.assertEqual(rows,[bytes(row1),bytes(row1)])
        self.assertEqual(metrics[0]['word447'],metrics[0]['word1023'])

    def test_exclusive_writer_and_actual_call_failure_preserve_first_raw_evidence(self):
        torch,state=installed_backend();original=P.settings(torch);calls=[]
        seed=b'\x00\x00'*P.K;weight=b'CPU_PROTOCOL_WEIGHT'
        def linear(x,w):
            calls.append(P.settings(torch))
            if not state['reduction'][0]:raise RuntimeError('INJECTED_STRICT_GEMM_FAILURE')
            return ByteTensor(b'\x80\x3f'*(P.M*P.N),(P.M,P.N))
        torch.frombuffer=lambda v,dtype:ByteTensor(v);torch.bfloat16='BF16';torch.float32='FP32';torch.int16='INT16'
        torch.nn=NS(functional=NS(linear=linear));torch.cuda=NS(empty_cache=lambda:None)
        base=P.base();receipt=dict(rank=0,fused_weight_sha256=P.sha(weight))
        ref=dict(channel=0,role='CPU_PROTOCOL',exact_numerator=1,exact_denominator=1,exact_dyadic_round_BF16_word=0x3f80)
        reference=dict(ranks=[dict(weight_receipt=receipt,channels=[ref])]*4)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'phase-rows.bin';writer=P.SnapshotWriter(path,1<<20);report={};saved=[]
            with self.assertRaises(FileExistsError):P.SnapshotWriter(path,1<<20)
            def persist(out,row):saved.append(json.loads(json.dumps(row)))
            try:
                with mock.patch.object(P,'base',return_value=base),mock.patch.object(base,'segment_bytes',return_value=(weight,receipt)), \
                     mock.patch.object(base,'input_bytes',return_value=seed),mock.patch.object(base,'bounded_memory',return_value={}):
                    with self.assertRaisesRegex(RuntimeError,'INJECTED_STRICT_GEMM_FAILURE'):
                        P.native_cases(torch,NS(),report,NS(stage=lambda _:contextlib.nullcontext()),Path(directory)/'gpu.json',persist,writer,reference)
                self.assertEqual(P.settings(torch),original)
                self.assertEqual(len(calls),2)
                self.assertEqual(len(report['calls']),1)
                self.assertEqual(len(report['calls'][0]['snapshot_refs']),3)
                self.assertEqual(path.stat().st_size,P.M*2+P.N*4)
                self.assertEqual(report['snapshots']['sha256'],P.sha(path.read_bytes()))
                self.assertTrue(any(r.get('calls') and 'backend_after' not in r['calls'][0] for r in saved))
                self.assertEqual(report['calls'][0]['backend_after'],original)
            finally:writer.close()

    def test_unbound_CLI_refuses_before_dependency_or_native_import(self):
        with mock.patch.object(sys,'argv',['component','--run']),mock.patch.object(P,'base',side_effect=AssertionError('UNEXPECTED_LOAD')):
            with self.assertRaisesRegex(RuntimeError,'UNBOUND_OWNED_PARENT'):P.main()
        self.assertTrue(all(v is None for v in P.BINDINGS.values()))
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)


if __name__=='__main__':unittest.main()
