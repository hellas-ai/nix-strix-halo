#!/usr/bin/env python3
"""Small actual-loader/snapshot/refusal controls; stdlib only."""
import ast
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('placement_source_component',HERE/'component.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)


class Tests(unittest.TestCase):
    def test_actual_loader_all_four_shards(self):
        tree=ast.parse((C.SOURCE/'srt/layers/linear.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MergedColumnParallelRepeatedLinear')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='weight_loader')
        method.decorator_list=[];method.returns=None
        for arg in method.args.args: arg.annotation=None
        ns={};exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),'actual-weight-loader','exec'),ns)
        for rank in range(4):
            records=[]
            class Tensor:
                def __init__(self,origin,start=0,size=None): self.origin,self.start,self.size=origin,start,size
                def narrow(self,dim,start,size):
                    self_test.assertEqual(dim,0)
                    return Tensor(self.origin,self.start+start,size)
                def copy_(self,source): records.append((self.start,self.size,source.origin,source.start,source.size))
            self_test=self
            sizes=[2048,2048,2048,16,128,128]
            runner=SimpleNamespace(tp_rank=rank,num_column_parallel=4,output_partition_sizes=sizes)
            param=SimpleNamespace(output_dim=0,data=Tensor('fused'))
            for shard,(segment,global_rows,local_rows,sharded) in enumerate(C.SEGMENTS):
                ns['weight_loader'](runner,param,Tensor(segment,0,global_rows),shard)
            _,assembled=C.segment_bytes(C.MODEL,rank)
            expected=[(r['fused_first_row'],r['local_rows'],r['segment'],r['checkpoint_first_row'],r['local_rows'])
                      for r in assembled['segments']]
            self.assertEqual(records,expected)

    def test_snapshot_copies_before_later_overwrite(self):
        storage=[bytearray(b'\x01\x3f'*6416),bytearray(b'\x02\x3f'*6416)]
        class Tensor:
            def __init__(self,raw): self.raw=raw
            def detach(self): return self
            def cpu(self): return self
            def clone(self): return Tensor(bytearray(self.raw))
            def view(self,kind): return self
            def numpy(self): return self
            def tobytes(self): return bytes(self.raw)
        class Output:
            def __getitem__(self,row): return Tensor(storage[0 if row==447 else 1])
        saved=C.snapshot(SimpleNamespace(int16='int16'),Output(),(447,1023))
        storage[0][:]=b'\xff\xff'*6416;storage[1][:]=b'\x00\x00'*6416
        self.assertEqual(saved,[b'\x01\x3f'*6416,b'\x02\x3f'*6416])

    def test_bit_comparison_nan_zero_and_segments(self):
        base=bytearray(6416*2);changed=bytearray(base)
        changed[4096*2:4096*2+2]=b'\x00\x80'
        report=C.raw_compare(base,changed)
        self.assertEqual(report['bits_differing'],1);self.assertEqual(report['signed_zero_differing'],1)
        self.assertEqual(report['segment_bits_differing']['v'],1)
        self.assertFalse(report['bitexact'])
        self.assertEqual(C.raw_compare(b'\xc1\x7f',b'\xc2\x7f')['nan_payload_differing'],1)

    def test_unbound_actual_cli_before_native_import(self):
        self.assertTrue(all(v is None for v in C.BINDINGS.values()))
        result=subprocess.run([sys.executable,'-B',str(HERE/'component.py'),'--run'],capture_output=True,timeout=10)
        self.assertNotEqual(result.returncode,0)
        self.assertIn(b'UNBOUND_OWNED_PARENT_PROVIDER_AND_IDENTITY_BEFORE_NATIVE_IMPORT',result.stderr)
        self.assertEqual(result.stdout,b'')
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)
        # Actual future body preserves the existing F.linear operation. No
        # column-layout transform, quantizer, model or timing call is introduced.
        body=ast.parse((HERE/'component.py').read_text())
        calls=[ast.unparse(n.func) for n in ast.walk(body) if isinstance(n,ast.Call)]
        self.assertEqual(calls.count('torch.nn.functional.linear'),1)
        self.assertFalse(any('ctypes' in name or 'quant' in name or 'elapsed_time' in name for name in calls))


if __name__=='__main__': unittest.main()
