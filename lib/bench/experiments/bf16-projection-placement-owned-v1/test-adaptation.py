#!/usr/bin/env python3
"""Actual adapter/projection protocols with CPU byte tensors; no GEMM/native work."""
import ast
import builtins
import contextlib
import copy
import hashlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest import mock

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
ORIGINAL=HERE.parent/'bf16-projection-placement-v1'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def forbidden_import(name,*args,**kwargs):
    if name=='ctypes':
        # The unchanged guardian/reference import ctypes but do not use it in
        # these paths. Supply only a load-refusing stub, not the native module.
        return NS(CDLL=lambda *a,**k:(_ for _ in ()).throw(AssertionError('NATIVE_LIBRARY_LOAD_FORBIDDEN')))
    if name.split('.')[0] in {'torch','triton','numpy'}:
        raise AssertionError('NATIVE_IMPORT_FORBIDDEN_IN_CPU_CHECK')
    return ORIGINAL_IMPORT(name,*args,**kwargs)


ORIGINAL_IMPORT=builtins.__import__
with mock.patch('builtins.__import__',side_effect=forbidden_import):
    P=load(HERE/'projection.py','placement_projection_cpu')
    R=load(HERE/'remote-helper.py','placement_adapter_cpu')
    S=load(HERE/'supervisor.py','placement_outer_cpu')
    Parent=load(HERE/'parent-arm.py','placement_parent_cpu')
    Guardian=load(HERE/'remote-guardian.py','placement_guardian_cpu')
    Reference=load(HERE/'bf16-reference.py','placement_reference_cpu')

CPU=json.loads((HERE/'projection-cpu.json').read_text())
PROVIDER=json.loads((HERE/'provider-evidence.json').read_text())
HIP={'path':str(Path(PROVIDER['modules']['torch']['path']).parent.parent/'_rocm_sdk_core/lib/libamdhip64.so.7'),
     'sha256':'1a8bcd00d05cce36bebcf4acf30289f36f6562ec532e9c618c42e9bd2d90ed05'}
MEMORY=dict(allocated_bytes=77_758_464,reserved_bytes=80_000_000,
            max_allocated_bytes=77_758_464,max_reserved_bytes=80_000_000)


class Gate:
    @staticmethod
    def need(value,label):
        if not value:raise AssertionError(label)


class ByteTensor:
    """Records source operations only. It neither performs GEMM nor uses Torch."""
    def __init__(self,raw,shape=None,repeat_row=None):
        self.raw=raw;self.shape=shape or (len(raw)//2,);self.repeat_row=repeat_row;self.dtype='BF16'
    def clone(self):return ByteTensor(bytes(self.raw),self.shape,self.repeat_row)
    def reshape(self,*shape):self.shape=shape;return self
    def to(self,device):
        assert device=='cuda';return self
    def repeat(self,m,n):
        assert n==1;return ByteTensor(b'',(m,P.K),bytes(self.raw))
    def stride(self):return (self.shape[1],1)
    def __getitem__(self,row):
        assert 0<=row<self.shape[0]
        return ByteTensor(self.repeat_row if self.repeat_row is not None else self.raw[row*self.shape[1]*2:(row+1)*self.shape[1]*2])
    def detach(self):return self
    def cpu(self):return self
    def view(self,kind):assert kind=='int16';return self
    def numpy(self):return self
    def tobytes(self):return bytes(self.raw)


class Output:
    dtype='BF16'
    def __init__(self,m,serial):self.shape=(m,P.N);self.serial=serial
    def stride(self):return (P.N,1)
    def __getitem__(self,row):
        assert row in (447,1023) and row<self.shape[0]
        # Deliberate shape/placement/repetition differences must be retained.
        raw=struct.pack('<H',0x3f00+(self.serial%32))*P.N
        raw=bytearray(raw);struct.pack_into('<H',raw,row%P.N*2,0x3e80+self.shape[0]%128)
        return ByteTensor(raw)


def tensors():
    calls=[]
    def linear(x,w):
        assert x.shape[1]==P.K and w.shape==(P.N,P.K)
        calls.append((x.shape[0],hashlib.sha256(w.raw).hexdigest()))
        return Output(x.shape[0],len(calls))
    torch=NS(bfloat16='BF16',int16='int16',__version__='CPU_PROTOCOL_STUB',
        __file__=PROVIDER['modules']['torch']['path'],
        frombuffer=lambda value,dtype:ByteTensor(bytes(value)),
        cuda=NS(memory_allocated=lambda:MEMORY['allocated_bytes'],memory_reserved=lambda:MEMORY['reserved_bytes'],empty_cache=lambda:None),
        nn=NS(functional=NS(linear=linear)))
    native=NS(check_memory=lambda value:dict(MEMORY))
    progress=NS(stage=lambda name:contextlib.nullcontext())
    return torch,native,progress,calls


def cpu_collection(out,*,fail_memory=False):
    torch,native,progress,calls=tensors()
    report={'memory':{'startup':dict(MEMORY)},'gpu_arch':'gfx1151','provider_environment':PROVIDER,
        'loaded_provider_libraries_before':[{'path':str(Path(HIP['path']).resolve()),'sha256':HIP['sha256']}],
        'loaded_provider_libraries_after':[{'path':str(Path(HIP['path']).resolve()),'sha256':HIP['sha256']}]}
    writer=R.RowWriter(out.parent/'rows.bin')
    def persist(path,value):
        value['selected_output_rows_file']=writer.receipt();Reference.atom(path,value)
    try:
        if fail_memory:
            native.check_memory=lambda value:(_ for _ in ()).throw(RuntimeError('INJECTED_POST_SNAPSHOT_MEMORY_FAILURE'))
        P.native_cases(torch,native,report,progress,out,persist,writer.save)
        report['memory']['final']=dict(MEMORY);persist(out,report)
        return report,(out.parent/'rows.bin').read_bytes(),calls
    finally:writer.close()


def ast_items(path):
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(Path(path).read_text()).body
            if isinstance(n,(ast.FunctionDef,ast.ClassDef))}


class Tests(unittest.TestCase):
    def setUp(self):self.trap=mock.patch('builtins.__import__',side_effect=forbidden_import);self.trap.start()
    def tearDown(self):self.trap.stop()

    def test_unchanged_lifecycle_and_provider_files(self):
        for fresh,old,changed in [
            ('parent-arm.py',ROOT/'lib/bench/experiments/bf16-layout/parent-arm.py',{'verify_manifest','stage_manifest','main'}),
            ('remote-guardian.py',ROOT/'lib/bench/experiments/bf16-layout/remote-guardian.py',{'main'}),
            ('supervisor.py',ROOT/'lib/bench/glm53-bf16-layout-supervisor.py',{'plan','validate_report'}),
            ('projection.py',ORIGINAL/'component.py',{'native_cases'})]:
            a,b=ast_items(HERE/fresh),ast_items(old)
            self.assertEqual(set(a),set(b))
            self.assertEqual({k:v for k,v in a.items() if k not in changed},{k:v for k,v in b.items() if k not in changed})
        for name,old in [('bf16-reference.py',ROOT/'lib/bench/experiments/bf16-layout/component.py'),
                         ('native-v5-helper.py',Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/bf16-layout-fixture-v1/native-v5-helper.py')),
                         ('provider-evidence.json',Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/moe-observer-build-v2/native-environment.json'))]:
            self.assertEqual((HERE/name).read_bytes(),old.read_bytes())
        self.assertEqual((HERE/'projection-cpu.json').read_bytes(),(ORIGINAL/'cpu.json').read_bytes())
        self.assertEqual((HERE/'provenance.json').read_bytes(),(ORIGINAL/'provenance.json').read_bytes())
        self.assertEqual((HERE/'data/input-row-bf16.bin').read_bytes(),(ORIGINAL/'data/input-row-bf16.bin').read_bytes())

    def test_projection_delta_restores_original_ast(self):
        fresh=ast.parse((HERE/'projection.py').read_text())
        method=next(n for n in fresh.body if isinstance(n,ast.FunctionDef) and n.name=='native_cases')
        self.assertEqual(method.args.args.pop().arg,'save_rows')
        removed={'callback':0,'checkpoint':0,'memory':0,'field':0}
        class Reverse(ast.NodeTransformer):
            def visit_Assign(self,node):
                if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='save_rows':
                    removed['callback']+=1;return None
                if ast.unparse(node.targets[0])=="report.setdefault('memory', {})['current']":
                    node.targets[0]=ast.parse("report['memory'] = None").body[0].targets[0];removed['memory']+=1
                return self.generic_visit(node)
            def visit_Call(self,node):
                if isinstance(node.func,ast.Name) and node.func.id=='dict':
                    if any(k.arg=='saved_output_rows' for k in node.keywords):
                        node.keywords=[k for k in node.keywords if k.arg!='saved_output_rows'];removed['field']+=1
                return self.generic_visit(node)
            def generic_visit(self,node):
                if hasattr(node,'body') and isinstance(node.body,list):
                    for i,row in enumerate(node.body[:-1]):
                        if isinstance(row,ast.Expr) and ast.unparse(row)=='persist(out, report)' and isinstance(node.body[i+1],ast.Assign) and ast.unparse(node.body[i+1].targets[0])=="report.setdefault('memory', {})['current']":
                            node.body.pop(i);removed['checkpoint']+=1;break
                return super().generic_visit(node)
        restored=Reverse().visit(method)
        old=next(n for n in ast.parse((ORIGINAL/'component.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='native_cases')
        self.assertEqual(removed,dict(callback=1,checkpoint=1,memory=1,field=1))
        self.assertEqual(ast.dump(restored,include_attributes=False),ast.dump(old,include_attributes=False))

    def test_actual_unbound_entrypoints_before_io_or_children(self):
        plan=json.loads((HERE/'plan-unbound.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'gpu.json'
            with mock.patch.object(R,'load',side_effect=AssertionError('UNEXPECTED_LOAD')):
                with self.assertRaisesRegex(AssertionError,'UNBOUND_PLACEMENT_RUNTIME'):R.run(plan,out)
            self.assertEqual(list(Path(directory).iterdir()),[])
        with mock.patch.object(sys,'argv',['parent','--campaign-lock-held','--label','codex-unbound-placement']):
            with mock.patch.object(Parent,'lock_attested',side_effect=AssertionError('UNEXPECTED_LEASE')):
                with self.assertRaisesRegex(AssertionError,'UNBOUND_PLACEMENT_PARENT'):Parent.main()
        with mock.patch.object(sys,'argv',['guardian','launch','--out','/missing/glm53-fp8-scale-unbound']):
            with self.assertRaisesRegex(AssertionError,'UNBOUND_PLACEMENT_GUARDIAN'):Guardian.main()
        h=NS(need=Gate.need,support=lambda:(_ for _ in ()).throw(AssertionError('UNEXPECTED_SUPPORT')))
        with self.assertRaisesRegex(AssertionError,'UNBOUND_PLACEMENT_OUTER'):S.run(h)
        self.assertTrue(all(v is None for v in P.BINDINGS.values()))
        self.assertEqual(plan['bindings'],dict(HIP_library=None,native_environment=None))

    def test_provider_source_and_dependency_pins_without_imports(self):
        plan=json.loads((HERE/'plan-unbound.json').read_text())
        self.assertEqual(plan['remote_helper_sha256'],digest(HERE/'remote-helper.py'))
        self.assertEqual(set(plan['modules']),R.MODULES)
        for name,pin in plan['modules'].items():self.assertEqual(digest(HERE/name),pin)
        for ref in [PROVIDER['python'],*PROVIDER['modules'].values(),HIP]:self.assertEqual(digest(ref['path']),ref['sha256'])
        runtime=Path(plan['candidate_runtime_source_only'])
        wrappers=''.join(p.read_text() for p in (runtime/'bin').glob('*sglang-python*'))
        self.assertTrue(str(Path(PROVIDER['modules']['torch']['path']).parent.parent) in wrappers,'WHEEL_PROVIDER_NOT_IN_WRAPPER_CHAIN')
        self.assertTrue(str(Path(PROVIDER['python']['path']).parent.parent) in wrappers,'PYTHON_PROVIDER_NOT_IN_WRAPPER_CHAIN')
        found=importlib.machinery.PathFinder.find_spec('torch',[str(Path(PROVIDER['modules']['torch']['path']).parent.parent)])
        self.assertEqual(Path(found.origin),Path(PROVIDER['modules']['torch']['path']))
        resolution=json.loads(Path(plan['source_provider_evidence']['resolution_receipt_path']).read_text())
        self.assertEqual(digest(plan['source_provider_evidence']['resolution_receipt_path']),plan['source_provider_evidence']['resolution_receipt_sha256'])
        self.assertEqual(resolution['status'],'PASS_ALL_FOUR_SCRIPT_RESOLUTION_WITHOUT_TORCH_TRITON_IMPORT')
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_exclusive_bounded_row_writer_and_segment_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'rows.bin';writer=R.RowWriter(path)
            try:
                with self.assertRaises(FileExistsError):R.RowWriter(path)
                row=b'\x00\x80'+b'\xc1\x7f'+b'\x02\x3f'*(P.N-2)
                real_fsync=os.fsync
                with mock.patch.object(R.os,'fsync',wraps=real_fsync) as sync:
                    refs=writer.save(0,0,448,(447,),(row,));sync.assert_called_once_with(writer.fd)
                self.assertEqual(path.read_bytes(),row)
                self.assertEqual(refs[0]['QKV_sha256'],hashlib.sha256(row[:12288]).hexdigest())
                self.assertEqual(refs[0]['V_sha256'],hashlib.sha256(row[8192:12288]).hexdigest())
                with self.assertRaises(AssertionError):writer.save(0,0,448,(447,),(row[:-2],))
                for _ in range(47):writer.save(0,0,448,(447,),(row,))
                self.assertEqual(writer.receipt()['bytes'],615936)
                with self.assertRaises(AssertionError):writer.save(0,0,448,(447,),(row,))
            finally:writer.close()
            link=Path(directory)/'link';link.symlink_to(path)
            with self.assertRaises(FileExistsError):R.RowWriter(link)

    def test_actual_cpu_provider_binding_verifier_and_refusals(self):
        plan=json.loads((HERE/'plan-unbound.json').read_text())
        # In-memory CPU verification only; no bound/frozen runnable files.
        plan['runtime']=plan['candidate_runtime_source_only']
        plan['bindings']={'native_environment':{'path':'provider-evidence.json','sha256':plan['modules']['provider-evidence.json']},
                          'HIP_library':HIP}
        projection,provider=R.verify(plan)
        self.assertEqual(projection.INPUT_SHA,P.INPUT_SHA);self.assertEqual(provider,PROVIDER)
        for modify in [lambda p:p['modules'].__setitem__('data/input-row-bf16.bin','0'*64),
                       lambda p:p['bindings'].__setitem__('native_environment',None),
                       lambda p:p['bindings']['HIP_library'].__setitem__('sha256','0'*64),
                       lambda p:p['bounds'].__setitem__('fixture_seconds',601)]:
            changed=copy.deepcopy(plan);modify(changed)
            with self.assertRaises(AssertionError):R.verify(changed)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_actual_producer_outer_contract_retains_differences(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'gpu.json'
            report,raw,calls=cpu_collection(out)
            self.assertEqual(len(calls),32);self.assertEqual(len(raw),615936)
            S.validate_report(Gate,report,raw=raw,projection=P,expected_weights=CPU['checkpoint_shards'],expected_provider=PROVIDER,expected_hip=HIP)
            self.assertGreater(sum(c['M1024_row447_vs_M448_row447']['bits_differing'] for c in report['shape_comparisons']),0)
            self.assertEqual(report['model_quality'],'UNASSESSED')
            self.assertEqual(json.loads(out.read_text()),report)
            for mutate in [lambda r:r['correctness'].pop(),
                           lambda r:r['correctness'].__setitem__(1,copy.deepcopy(r['correctness'][0])),
                           lambda r:r['correctness'][0].__setitem__('rank',False),
                           lambda r:r['correctness'][0]['saved_output_rows'][0].__setitem__('offset',False),
                           lambda r:r['shape_comparisons'][0]['M1024_row447_vs_M448_row447'].__setitem__('bits_differing',0),
                           lambda r:r['dispatches'][0].__setitem__('fused_weight_sha256','0'*64),
                           lambda r:r['memory']['final'].__setitem__('reserved_bytes',1<<30),
                           lambda r:r.__setitem__('model_quality','PASS'),
                           lambda r:r['loaded_provider_libraries_after'][0].__setitem__('sha256','0'*64)]:
                changed=copy.deepcopy(report);mutate(changed)
                with self.assertRaises((AssertionError,ValueError)):
                    S.validate_report(Gate,changed,raw=raw,projection=P,expected_weights=CPU['checkpoint_shards'],expected_provider=PROVIDER,expected_hip=HIP)
            with self.assertRaisesRegex(AssertionError,'RAW_ROW_INVENTORY'):
                S.validate_report(Gate,report,raw=bytes([raw[0]^1])+raw[1:],projection=P,expected_weights=CPU['checkpoint_shards'],expected_provider=PROVIDER,expected_hip=HIP)

    def test_first_snapshot_checkpoint_survives_later_memory_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)/'gpu.json'
            with self.assertRaisesRegex(RuntimeError,'INJECTED_POST_SNAPSHOT_MEMORY_FAILURE'):cpu_collection(out,fail_memory=True)
            saved=json.loads(out.read_text());receipt=saved['selected_output_rows_file']
            self.assertEqual(receipt['rows'],2);self.assertEqual(receipt['bytes'],25664)
            self.assertEqual(len(saved['correctness']),1)
            self.assertEqual(receipt['sha256'],digest(out.parent/'rows.bin'))
            self.assertEqual(receipt['inventory'],saved['correctness'][0]['saved_output_rows'])
            self.assertTrue(receipt['fsynced_before_following_call'])

    def test_existing_output_and_protected_paths_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'gpu.json';path.write_bytes(b'OLD')
            with self.assertRaises(RuntimeError):Reference.run_outputs(path,HERE)
            self.assertEqual(path.read_bytes(),b'OLD')
            link=Path(directory)/'linked';link.symlink_to(Path(directory),target_is_directory=True)
            with self.assertRaises(RuntimeError):Reference.run_outputs(link/'fresh.json',HERE)
        with self.assertRaises(RuntimeError):Reference.run_outputs(HERE/'fresh.json',HERE)


if __name__=='__main__':unittest.main()
