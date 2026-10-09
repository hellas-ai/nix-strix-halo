"""Offline contracts and failure evidence; no GPU/API/SSH operations."""
import builtins
import contextlib
import importlib.util
import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HELPER=Path(__file__).with_name('glm53-safe-gate-check.py')
spec=importlib.util.spec_from_file_location('safe_gate_fixture',HELPER)
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)


class OfflineFixture(unittest.TestCase):
    def cli(self,*args):return subprocess.run([sys.executable,str(HELPER),*args],text=True,capture_output=True)

    def test_import_and_freeze_do_not_import_torch_and_preserve_exact_training_shards(self):
        self.assertNotIn('torch',fixture.__dict__)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'bundle';result=self.cli('prepare','--out',str(out));self.assertEqual(result.returncode,0,result.stderr)
            plan=json.loads((out/'plan.json').read_text());manifest=json.loads((out/'manifest.json').read_text())
            self.assertEqual(plan['runtime'],fixture.RUNTIME);self.assertEqual(plan['lower_bound'],-5.)
            self.assertEqual(plan['layers'],[0,22,44]);self.assertEqual(len(plan['parameters']),15)
            self.assertEqual(sum(r['selected_bytes'] for r in plan['parameters']),172224)
            self.assertEqual(fixture.digest(out/'plan.json'),manifest['plan_sha256'])
            plan['_bundle']=str(out);fixture.parameter_verify(plan)
            for r in plan['parameters']:
                self.assertEqual(r['TP_rank'],0);self.assertEqual(r['TP_size'],4)
                if r['suffix'].endswith('.weight'):self.assertEqual(r['selected_dtype'],'BF16')
            self.assertNotEqual(self.cli('prepare','--out',str(out)).returncode,0)

    def test_frozen_parameter_tamper_fails_before_torch_or_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'bundle';fixture.prepare(out);plan=json.loads((out/'plan.json').read_text());plan['_bundle']=str(out)
            (out/plan['parameters'][0]['file']).write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError,'parameter checksum mismatch'):fixture.parameter_verify(plan)

    def test_integrity_failure_precedes_gpu_import_and_has_typed_ordered_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'plan.json';p.write_text(json.dumps({'remote_helper_sha256':'wrong'}))
            result=self.cli('run','--campaign-lock-held','--plan',str(p),'--out',str(Path(tmp)/'gpu.json'))
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Frozen helper checksum mismatch',result.stderr)
            records=[json.loads(row) for row in (Path(tmp)/'progress.jsonl').read_text().splitlines()]
            self.assertEqual([r['sequence'] for r in records],list(range(1,len(records)+1)))
            self.assertEqual([(r['event'],r['stage']) for r in records],[('START','runner'),('CONFIGURED','bounds'),('BEGIN','source-and-parameter-verification'),('ERROR','source-and-parameter-verification')])
            self.assertTrue(all(r['schema']=='GLM53_SAFE_GATE_PROGRESS_V1' and type(r['wall_time_ns']) is int and r['utc'].endswith('+00:00') for r in records))
            self.assertEqual(sorted(r['host_elapsed_seconds'] for r in records),[r['host_elapsed_seconds'] for r in records])
            self.assertFalse((Path(tmp)/'gpu.json').exists())

    def test_blocked_import_retains_progress_and_cancels_stack_diagnostic(self):
        original=builtins.__import__
        def blocked(name,*args,**kwargs):
            if name=='torch':raise ImportError('CPU fake prevents Torch import')
            return original(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,patch.object(fixture,'verify'),patch.object(fixture,'parameter_verify'),patch('builtins.__import__',side_effect=blocked),contextlib.redirect_stdout(io.StringIO()),patch.object(fixture.faulthandler,'dump_traceback_later') as arm,patch.object(fixture.faulthandler,'cancel_dump_traceback_later') as cancel:
            with self.assertRaisesRegex(ImportError,'CPU fake'):fixture.gpu_run({},Path(tmp)/'gpu.json')
            record=json.loads((Path(tmp)/'progress.json').read_text());self.assertEqual((record['event'],record['stage']),('ERROR','torch-import'))
            arm.assert_called_once_with(60,repeat=True);cancel.assert_called_once_with()

    def test_run_requires_external_lock_and_exposes_no_tolerance_pass_switch(self):
        r=self.cli('run','--plan','missing','--out','missing');self.assertEqual(r.returncode,2);self.assertIn('--campaign-lock-held',r.stderr)
        r=self.cli('run','--campaign-lock-held','--plan','missing','--out','missing','--state-atol','1');self.assertEqual(r.returncode,2)

    def test_independent_reference_non_square_one_hot_and_decay_only(self):
        h,o=fixture.fp64_delta_step([[0.,0.],[0.,0.],[0.,0.]],[1.,0.],[1.,0.],[2.,4.,6.],[0.,0.],0.,0.,[0.,0.])
        n=math.sqrt(1+1e-6)
        for i in range(3):self.assertAlmostEqual(h[i][0],(i+1)/n,places=14);self.assertEqual(h[i][1],0.);self.assertAlmostEqual(o[i],(i+1)/(n*n)*2**-.5,places=14)
        h,o=fixture.fp64_delta_step([[1.,2.],[3.,4.],[5.,6.]],[0.,0.],[0.,0.],[0.,0.,0.],[0.,0.],0.,0.,[0.,0.])
        self.assertEqual(o,[0.,0.,0.])
        for row,old in zip(h,[[1.,2.],[3.,4.],[5.,6.]]):
            for v,expected in zip(row,old):self.assertAlmostEqual(v,expected*math.exp(-2.5),places=14)

    def test_source_guard_rejects_changed_file_before_cpu_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'bundle';fixture.prepare(out);plan=json.loads((out/'plan.json').read_text())
            first=next(iter(plan['source_inventory']));plan['source_inventory'][first]['sha256']='wrong'
            with self.assertRaisesRegex(RuntimeError,'Installed source checksum mismatch'):fixture.verify(plan)


if __name__=='__main__':unittest.main(verbosity=2)
