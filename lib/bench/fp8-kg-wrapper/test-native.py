"""Offline checks: installed sources and CPU/fake entrypoints only; no live calls."""
import builtins
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import os

sys.dont_write_bytecode=True
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import tempfile
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

HELPER=Path(__file__).with_name('glm53-fp8-scale-native.py')
if not HELPER.exists():HELPER=Path(__file__).with_name('native-v5-helper.py')
spec=importlib.util.spec_from_file_location('fp8_native',HELPER)
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)


class Offline(unittest.TestCase):
    def test_prepare_and_import_are_torch_free_with_bound_and_immutable_sources(self):
        self.assertNotIn('torch',fixture.__dict__)
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/'fixture';fixture.prepare(bundle)
            plan=json.loads((bundle/'plan.json').read_text())
            self.assertEqual(plan['memory']['weight_bytes']+plan['memory']['flush_bytes'],536870912)
            self.assertEqual(plan['timing']['rows'],[1,2,4,8])
            self.assertFalse(plan['hardware_counters']);self.assertFalse(plan['model_requests'])
            self.assertTrue(fixture.cpu_check(plan,bundle)['original_candidate_one_expression_difference'])
            self.assertNotIn('torch',fixture.__dict__)
            with self.assertRaises(AssertionError):fixture.prepare(bundle)
            (bundle/'candidate.py').write_text('CPU tampered module')
            with self.assertRaisesRegex(RuntimeError,'module checksum'):fixture.verify(plan,bundle)

    def test_source_and_memory_plan_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/'fixture';fixture.prepare(bundle);plan=json.loads((bundle/'plan.json').read_text())
            plan['source_inventory'][0]['sha256']='changed'
            with self.assertRaisesRegex(RuntimeError,'source checksum'):fixture.verify(plan,bundle)
            plan=json.loads((bundle/'plan.json').read_text());plan['memory']['max_allocated_bytes']*=2
            with self.assertRaisesRegex(RuntimeError,'memory bounds'):fixture.verify(plan,bundle)

    def test_no_gpu_import_before_integrity_gate_with_durable_progress(self):
        original=builtins.__import__;seen=[]
        def imported(name,*args,**kwargs):
            seen.append(name)
            if name=='torch':raise AssertionError('GPU import occurred before source gate')
            return original(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,patch('builtins.__import__',side_effect=imported),\
             patch.object(fixture.faulthandler,'dump_traceback_later'),patch.object(fixture.faulthandler,'cancel_dump_traceback_later'),\
             contextlib.redirect_stdout(io.StringIO()):
            path=Path(tmp)/'gpu.json'
            with self.assertRaises(KeyError):fixture.gpu_run({},Path(tmp),path)
            self.assertNotIn('torch',seen)
            self.assertEqual(json.loads(path.read_text())['status'],'ERROR')
            rows=[json.loads(x) for x in (Path(tmp)/'progress.jsonl').read_text().splitlines()]
            self.assertEqual([x['sequence'] for x in rows],[1,2,3])
            self.assertEqual(rows[-1]['stage'],'source-verification');self.assertEqual(rows[-1]['event'],'ERROR')

    def test_actual_pinned_torch_entrypoint_initialization_order(self):
        p=Path(__file__).with_name('pinned-torch-order-test-source.py')
        if not p.exists():p=HELPER.with_name('test-glm53-safe-gate-check.py')
        # Reuse the reviewed exact function without importing its fixture/tests.
        tree=ast.parse(p.read_text());body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='pinned_cuda_with_cpu_backend']
        self.assertEqual(len(body),1)
        namespace=dict(NS=NS,ast=ast,threading=threading,TORCH=Path('/nix/store/78y0gd6mgfzi329mpqjm85j6qdawdal7-python3.13-therock-python-wheels-gfx1151-10.0.0/lib/python3.13/site-packages/torch'))
        exec(compile(ast.Module(body=body,type_ignores=[]),str(p),'exec'),namespace)
        torch,events=namespace['pinned_cuda_with_cpu_backend']();torch.cuda.device_count=lambda:1
        self.assertEqual(fixture.initialize(torch),'gfx1151')
        self.assertEqual(events,['backend-init',('reset-peak',0)])

    def test_wrong_arch_and_measured_reserved_memory_fail_closed(self):
        cuda=NS(init=lambda:None,get_device_properties=lambda d:NS(gcnArchName='gfx1100'),device_count=lambda:1)
        with self.assertRaisesRegex(RuntimeError,'gfx1151'):fixture.initialize(NS(cuda=cuda,set_num_threads=lambda n:None))
        cuda=NS(memory_allocated=lambda d:1,memory_reserved=lambda d:1,
                max_memory_allocated=lambda d:10,max_memory_reserved=lambda d:1<<30)
        with self.assertRaisesRegex(RuntimeError,'reservation bound'):fixture.check_memory(NS(cuda=cuda))

    def test_native_compare_policy_and_known_rounding_tie_on_pinned_CPU_torch(self):
        program='''
import importlib.util,sys,torch
def forbidden(*args,**kwargs):raise AssertionError('GPU initialization forbidden in CPU policy test')
assert not torch.cuda.is_initialized()
torch.cuda.init=forbidden;torch.cuda._lazy_init=forbidden;torch.cuda.set_device=forbidden
torch.cuda.is_available=forbidden
spec=importlib.util.spec_from_file_location('native_cpu_policy',sys.argv[1]);f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
for dtype,bits_dtype,raw,nan_payload in (
    (torch.bfloat16,torch.int16,[0,-32768,16256,32640,-128,32705],32706),
    (torch.float32,torch.int32,[0,-2147483648,1065353216,2139095040,-8388608,2143289345],2143289346)):
    a=torch.tensor(raw,dtype=bits_dtype,device='cpu').view(dtype);b=a.clone()
    assert f.compare(torch,a,b)['accepted']
    b.view(bits_dtype)[-1]=nan_payload
    r=f.compare(torch,a,b);assert r['accepted'] and r['nan_payload_differing_elements']==1
    b=a.clone();b.view(bits_dtype)[1]=0
    r=f.compare(torch,a,b);assert not r['accepted'] and r['non_nan_differing_elements']==1
    b=a.clone();b.view(bits_dtype)[-1]=0
    assert not f.compare(torch,a,b)['nan_positions_exact']
    b=a.clone();b.view(bits_dtype)[3]=raw[4]
    assert not f.compare(torch,a,b)['accepted']
try:f.compare(torch,torch.ones(2),torch.ones(2,dtype=torch.bfloat16))
except ValueError:pass
else:raise AssertionError('dtype mismatch accepted')
try:f.compare(torch,torch.ones(2),torch.ones(1))
except ValueError:pass
else:raise AssertionError('shape mismatch accepted')
# Independent midpoint: nearest-even BF16 must choose 0.125, not its successor.
midpoint=torch.tensor(0.125*1.00390625,dtype=torch.float64,device='cpu')
assert midpoint.item()==0.12548828125 and midpoint.bfloat16().item()==0.125
assert not torch.cuda.is_initialized()
print('CPU_NATIVE_COMPARISON_POLICY_AND_TIE_PASS')
'''
        executable=Path(fixture.RUNTIME)/'bin/sglang-python'
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/'cpu-policy.py';script.write_text(program)
            r=subprocess.run([str(executable),str(script),str(HELPER)],capture_output=True,text=True,timeout=30)
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertIn('CPU_NATIVE_COMPARISON_POLICY_AND_TIE_PASS',r.stdout)

    def test_run_requires_lock_marker_and_no_tolerance_option(self):
        for args in [('run','--plan','none','--out','none'),
                     ('run','--campaign-lock-held','--plan','none','--out','none','--atol','1')]:
            r=subprocess.run([sys.executable,str(HELPER),*args],capture_output=True,text=True)
            self.assertEqual(r.returncode,2)


if __name__=='__main__':unittest.main(verbosity=2)
