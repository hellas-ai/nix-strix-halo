#!/usr/bin/env python3
"""Actual helper→collector→validator CPU protocol, without GEMM/native imports."""
import ast
import builtins
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest import mock

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'bf16-projection-placement-owned-v1'
SOURCE=HERE.parent/'bf16-projection-reduction-control-v1'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


P=load(HERE/'component.py','owned_reduction_cpu_component')
R=load(HERE/'remote-helper.py','owned_reduction_cpu_runner')
S=load(HERE/'supervisor.py','owned_reduction_cpu_outer')
Parent=load(HERE/'parent-arm.py','owned_reduction_cpu_parent')
Reference=load(HERE/'bf16-reference.py','owned_reduction_cpu_reference')
Native=load(HERE/'native-v5-helper.py','owned_reduction_cpu_progress')
Control=load(SOURCE/'test-control.py','owned_reduction_cpu_api')
ENV=json.loads((HERE/'provider-evidence.json').read_bytes())
HIP=dict(path=str(Path(ENV['modules']['torch']['path']).parent.parent/'_rocm_sdk_core/lib/libamdhip64.so.7'),
         sha256='1a8bcd00d05cce36bebcf4acf30289f36f6562ec532e9c618c42e9bd2d90ed05')
MEMORY=dict(allocated_bytes=222265344,reserved_bytes=230000000,max_allocated_bytes=222265344,max_reserved_bytes=230000000)
REFS=json.loads((HERE/'channel-references.json').read_bytes())


class Gate:
    @staticmethod
    def need(value,code):
        if not value:raise AssertionError(code)


def bound_plan():
    value=json.loads((HERE/'plan-unbound.json').read_bytes());value['runtime']=value['candidate_runtime_source_only']
    value['bindings']=dict(native_environment=dict(path='provider-evidence.json',sha256=R.sha(HERE/'provider-evidence.json')),HIP_library=HIP)
    return value


class Tensor:
    def __init__(self,raw,shape=None,dtype='BF16',repeat_row=None):self.raw=bytes(raw);self.shape=shape or (len(raw)//2,);self.dtype=dtype;self.repeat_row=repeat_row
    def clone(self):return Tensor(self.raw,self.shape,self.dtype,self.repeat_row)
    def reshape(self,*shape):self.shape=shape;return self
    def to(self,target):return Tensor(self.raw,self.shape,self.dtype if target=='cuda' else target,self.repeat_row)
    def repeat(self,m,n):return Tensor(b'',(m,P.K),self.dtype,self.raw)
    def stride(self):return (self.shape[1],1)
    def __getitem__(self,row):return Tensor(self.repeat_row)
    def detach(self):return self
    def cpu(self):return self
    def view(self,dtype):return self
    def numpy(self):return self
    def tobytes(self):return self.raw


def protocol_torch():
    torch,state=Control.installed_backend();calls=[]
    def linear(x,w):
        calls.append(dict(dtype=x.dtype,settings=P.settings(torch)))
        raw=bytearray(b'\x80\x3f'*(P.M*P.N))
        if x.dtype=='BF16' and state['reduction'][0]:
            for row in range(P.M):
                if row%128>=64:struct.pack_into('<H',raw,row*P.N*2,0x3f81)
        return Tensor(raw,(P.M,P.N),x.dtype)
    torch.bfloat16='BF16';torch.float32='FP32';torch.int16='INT16';torch.__file__=ENV['modules']['torch']['path'];torch.__version__='CPU_PROTOCOL_NO_GEMM'
    torch.frombuffer=lambda raw,dtype:Tensor(raw,dtype=dtype);torch.nn=NS(functional=NS(linear=linear))
    torch.cuda=NS(memory_allocated=lambda:MEMORY['allocated_bytes'],memory_reserved=lambda:MEMORY['reserved_bytes'],
                  empty_cache=lambda:None,is_initialized=lambda:True)
    return torch,calls


def cpu_collect(directory):
    torch,calls=protocol_torch();original_import=builtins.__import__
    def controlled(name,*args,**kwargs):
        if name=='torch':return torch
        if name.split('.')[0] in ('triton','numpy'):raise AssertionError('NATIVE_IMPORT_FORBIDDEN')
        return original_import(name,*args,**kwargs)
    modules={'component':P,'bf16-reference':Reference,'native-v5-helper':NS(Progress=Native.Progress,initialize=lambda _: 'gfx1151',
        check_memory=lambda _:dict(MEMORY),memory=lambda _:dict(MEMORY))}
    original=P.settings(torch)
    with mock.patch.object(R,'load',side_effect=lambda name:modules[name]), \
         mock.patch.object(R,'mapped_libraries',return_value=[dict(path=str(Path(HIP['path']).resolve()),sha256=HIP['sha256'])]), \
         mock.patch('builtins.__import__',side_effect=controlled), \
         mock.patch.object(P,'special_values',return_value=dict(nan=0,positive_infinity=0,negative_infinity=0,positive_zero=0,negative_zero=0)), \
         contextlib.redirect_stdout(io.StringIO()):
        code=R.run(bound_plan(),directory/'gpu.json')
    assert code==0 and P.settings(torch)==original
    return json.loads((directory/'gpu.json').read_bytes()),(directory/'phase-rows.bin').read_bytes(),calls


def ast_items(path):
    return {node.name:ast.dump(node,include_attributes=False) for node in ast.parse(path.read_bytes()).body if isinstance(node,(ast.FunctionDef,ast.ClassDef))}


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.directory=Path(cls.tmp.name)
        cls.report,cls.raw,cls.calls=cpu_collect(cls.directory)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def validate(self,report=None,raw=None):
        S.validate_report(Gate,self.report if report is None else report,raw=self.raw if raw is None else raw,component=P,references=REFS,
                          expected_provider=ENV,expected_hip=HIP)

    def test_lifecycle_provider_and_numerical_sources_preserved(self):
        for name,changed in [('parent-arm.py',{'verify_manifest','main'}),('supervisor.py',{'validate_report'})]:
            before,after=ast_items(OLD/name),ast_items(HERE/name)
            self.assertEqual(set(before),set(after))
            self.assertEqual({k:v for k,v in before.items() if k not in changed},{k:v for k,v in after.items() if k not in changed})
        for name in ('remote-guardian.py','bf16-reference.py','native-v5-helper.py','provider-evidence.json'):
            self.assertEqual((HERE/name).read_bytes(),(OLD/name).read_bytes())
        self.assertEqual(ast_items(OLD/'remote-helper.py')['mapped_libraries'],ast_items(HERE/'remote-helper.py')['mapped_libraries'])
        for name in ('component.py','base-projection.py','channel-references.json','provenance.json','data/input-row-bf16.bin'):
            self.assertEqual((HERE/name).read_bytes(),(SOURCE/name).read_bytes())
        self.assertEqual((HERE/'component-cpu.json').read_bytes(),(SOURCE/'source-cpu.json').read_bytes())

    def test_actual_helper_collection_and_validator_without_GEMM(self):
        self.validate();self.assertEqual(len(self.calls),24)
        self.assertEqual(len(self.report['snapshots']['inventory']),72);self.assertEqual(len(self.raw),1316352)
        self.assertEqual([r['lane'] for r in self.report['calls'][:6]],['default_bf16','strict_bf16','fp32_cast_bf16','fp32_cast_bf16','strict_bf16','default_bf16'])
        self.assertEqual(self.report['status'],'NUMERICAL_CONTROL_COLLECTED_WITHOUT_PASS')
        self.assertEqual(self.report['original_backend_settings']['allow_tf32'],True)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_raw_counts_hash_and_column_full_row_corruptions(self):
        for change in [lambda r:r['snapshots']['inventory'].pop(),lambda r:r['calls'].pop(),
                       lambda r:r['snapshots'].__setitem__('bytes',True),lambda r:r['calls'][0]['snapshot_refs'][0].__setitem__('channels',[1]),
                       lambda r:r['calls'][0]['snapshot_refs'][0].__setitem__('offset',2)]:
            value=copy.deepcopy(self.report);change(value)
            with self.assertRaises(AssertionError):self.validate(value)
        changed=bytearray(self.raw);changed[0]^=1
        with self.assertRaisesRegex(AssertionError,'RAW_PHASE_INVENTORY'):self.validate(raw=changed)

    def test_actual_metric_flag_and_partial_records_cannot_qualify(self):
        for change in [lambda r:r['calls'][1]['backend_applied'].__setitem__('allow_bf16_reduced_precision_reduction_split_k',True),
                       lambda r:r['calls'][2]['backend_applied'].__setitem__('allow_tf32',True),
                       lambda r:r['calls'][0]['backend_after'].__setitem__('allow_tf32',False),
                       lambda r:r['calls'][0]['selected_channel_phase'][0].__setitem__('minimum_observed_prefix_period',True),
                       lambda r:r.__setitem__('status','FAILED_PROJECTION_REDUCTION')]:
            value=copy.deepcopy(self.report);change(value)
            with self.assertRaises(AssertionError):self.validate(value)
        self.assertNotEqual(self.report['calls'][0]['within_call']['bits_differing'],0)
        self.assertEqual(self.report['model_quality'],'UNASSESSED')

    def test_actual_unbound_and_bound_provider_contract_before_any_lease(self):
        value=json.loads((HERE/'plan-unbound.json').read_bytes())
        with mock.patch.object(R,'load',side_effect=AssertionError('UNEXPECTED_LOAD')):
            with self.assertRaisesRegex(AssertionError,'UNBOUND_PLACEMENT_RUNTIME'):R.run(value,self.directory/'must-not-exist.json')
        self.assertFalse((self.directory/'must-not-exist.json').exists())
        component,refs,env=R.verify(bound_plan());self.assertEqual(refs,REFS);self.assertEqual(env,ENV)
        with mock.patch.object(sys,'argv',['parent','--campaign-lock-held','--label','codex-unbound-reduction']), \
             mock.patch.object(Parent,'lock_attested',side_effect=AssertionError('UNEXPECTED_LEASE')):
            with self.assertRaisesRegex(AssertionError,'UNBOUND_PLACEMENT_PARENT'):Parent.main()
        with self.assertRaisesRegex(AssertionError,'UNBOUND_PLACEMENT_OUTER'):S.run(NS(need=Gate.need))


if __name__=='__main__':unittest.main()
