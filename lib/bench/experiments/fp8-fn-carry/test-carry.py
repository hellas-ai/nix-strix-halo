"""Only the new decoder gate, unchanged launch contract and source reuse."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE=Path(__file__).parent
OLD=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/fp8-route-transpose-graph-fixture-v1')


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


f=load(HERE/'component.py','carry_component_test')
cpu=load(HERE/'offline.py','carry_cpu_test')


def functions(path):
    return {n.name:ast.dump(n) for n in ast.parse(path.read_text()).body
            if isinstance(n,(ast.FunctionDef,ast.ClassDef))}


class Carry(unittest.TestCase):
    def test_actual_decoder_bodies_all256_and_only_decoder_changes(self):
        receipt=cpu.proof()
        self.assertEqual(receipt['codes'],256);self.assertEqual(receipt['mismatches'],0)
        self.assertEqual(receipt['signed_zero_bits'],[0,0x80000000])
        self.assertEqual(receipt['signed_nan_bits'],[0x7fc00000,0xffc00000])
        self.assertTrue(receipt['other_module_AST_identical'])

    def test_native_bit_gate_rejects_signed_zero_half_subnormal_and_nan_payload_errors(self):
        reference=json.loads((HERE/'expected-bits.json').read_text())
        bits=reference['bits']
        self.assertEqual(f.decoder_bit_gate([bits,bits],reference)['status'],'PASS_NATIVE_ALL256_FP32_BITS')
        for code in (0,128,1,7,129,135,127,255):
            wrong=bits.copy();wrong[code]^=1
            with self.assertRaises(RuntimeError):f.decoder_bit_gate([bits,wrong],reference)
        with self.assertRaises(RuntimeError):f.decoder_bit_gate([bits,bits[:-1]],reference)

    def test_actual_launch_preserves_all16_arguments_options_and_grid(self):
        calls=[]
        class Kernel:
            def __getitem__(self,grid):
                def call(*args,**opts):
                    calls.append((grid,args,opts));return NS(metadata=NS(shared=128))
                return call
        ids=NS(numel=lambda:8)
        args=(object(),object(),object(),object(),object(),ids,object(),1024,4096,32,1,8,False,2,16,False)
        for _ in range(2):f.KernelLane(Kernel(),1)[(512,8)](*args,num_warps=4,num_stages=1)
        self.assertEqual(calls,[( (512,8),args,dict(num_warps=4,num_stages=1))]*2)
        self.assertEqual(f.AXES,dict(route=[1,1],N=[0,0]))

    def test_all95_case_and_gate_functions_and_ownership_bodies_are_unchanged(self):
        before=functions(OLD/'remote-helper.py');after=functions(HERE/'component.py')
        for name in ('ScaleLane','Lane','direct_checks','gate_up_checks','case_identity','require_exactness',
                     'plain_path','fresh_output','fresh_json','run_outputs','atom','load'):
            self.assertEqual(before[name],after[name],name)
        before=functions(OLD/'parent-arm.py');after=functions(HERE/'parent-arm.py')
        self.assertEqual(set(before),set(after))
        for name in before.keys()-{'verify_manifest'}:self.assertEqual(before[name],after[name],name)
        self.assertEqual(functions(OLD/'remote-guardian.py'),functions(HERE/'remote-guardian.py'))

    def test_native_decoder_check_precedes_all95_and_captured_timing(self):
        node=next(n for n in ast.parse((HERE/'component.py').read_text()).body
                  if isinstance(n,ast.FunctionDef) and n.name=='run')
        lines={name:next(n.lineno for n in ast.walk(node) if isinstance(n,ast.Call)
               and ((isinstance(n.func,ast.Name) and n.func.id==name)
                    or (isinstance(n.func,ast.Attribute) and n.func.attr==name)))
               for name in ('decoder_bits_check','correctness','direct_checks','gate_up_checks','require_exactness','graph_timings')}
        self.assertEqual(list(lines.values()),sorted(lines.values()))

    def test_actual_prepare_is_cpu_only_and_preserves_captured_contract(self):
        import builtins
        original=builtins.__import__
        def guarded(name,*args,**kwargs):
            if name.split('.')[0] in ('torch','triton'):raise AssertionError('GPU package import during prepare')
            return original(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory,patch('builtins.__import__',side_effect=guarded):
            out=Path(directory)/'fixture';plan=f.prepare(out)
            self.assertEqual(plan['numerics']['total_cases'],95)
            self.assertEqual(plan['numerics']['BLOCK_N'],[2,2]);self.assertEqual(plan['program_ID_axes'],f.AXES)
            self.assertEqual(plan['timing']['repetitions'],16)
            self.assertEqual(json.loads((out/'cpu.json').read_text())['native_decoder_bit_codes_required'],256)
            old=json.loads((OLD/'plan.json').read_text())
            for key in ('bounds','timing','events','numerics'):self.assertEqual(plan[key],old[key])
            for name in ('graph-v1-helper.py','native-v5-helper.py'):
                self.assertEqual((out/name).read_bytes(),(OLD/name).read_bytes())


if __name__=='__main__':unittest.main(verbosity=2)
