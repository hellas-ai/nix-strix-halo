"""Offline CLI/integrity tests; GPU execution is never invoked."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
import contextlib
import io
from pathlib import Path
from unittest.mock import patch

HELPER=Path(__file__).with_name("glm53-kda-checkpoint-check.py")
spec=importlib.util.spec_from_file_location("checkpoint_fixture",HELPER)
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)


class OfflineInvocation(unittest.TestCase):
    def cli(self,*args):
        return subprocess.run([sys.executable,str(HELPER),*args],capture_output=True,text=True)

    def test_prepare_freezes_actual_runtime_sources_without_torch_import(self):
        self.assertNotIn("torch",fixture.__dict__)
        with tempfile.TemporaryDirectory() as parent:
            out=Path(parent)/"bundle"
            result=self.cli("prepare","--out",str(out))
            self.assertEqual(result.returncode,0,result.stderr)
            plan=json.loads((out/"plan.json").read_text());manifest=json.loads((out/"manifest.json").read_text())
            self.assertEqual(fixture.digest(out/"remote-helper.py"),plan["remote_helper_sha256"])
            self.assertEqual(fixture.digest(out/"plan.json"),manifest["plan_sha256"])
            self.assertEqual(plan["runtime"],fixture.RUNTIME)
            self.assertGreaterEqual(len(plan["source_inventory"]),13)
            self.assertEqual(manifest["numerical_status"],"GPU_NOT_RUN")
            self.assertNotEqual(self.cli("prepare","--out",str(out)).returncode,0)

    def test_cpu_rejects_wrong_helper_before_torch_or_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan=Path(tmp)/"plan.json";plan.write_text(json.dumps({"remote_helper_sha256":"incorrect"}))
            result=self.cli("cpu","--plan",str(plan),"--out",str(Path(tmp)/"cpu.json"))
            self.assertNotEqual(result.returncode,0)
            self.assertIn("Frozen helper checksum mismatch",result.stderr)
            self.assertNotIn("No module named 'torch'",result.stderr)

    def test_verify_rejects_changed_installed_source(self):
        plan=json.loads(fixture.SOURCE_PLAN.read_text());plan["remote_helper_sha256"]=fixture.digest(HELPER)
        relative=next(iter(plan["source_inventory"]));plan["source_inventory"][relative]["sha256"]="incorrect"
        with self.assertRaisesRegex(RuntimeError,"Installed source checksum mismatch"):
            fixture.verify(plan)

    def test_run_requires_explicit_external_lock_attestation(self):
        result=self.cli("run","--plan","missing","--out","missing")
        self.assertEqual(result.returncode,2)
        self.assertIn("--campaign-lock-held",result.stderr)

    def test_invalid_numerical_tolerance_rejected_before_gpu_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan=Path(tmp)/"plan.json";plan.write_text("{}")
            for value in ("nan","inf","-1"):
                result=self.cli("run","--campaign-lock-held","--plan",str(plan),"--out",str(Path(tmp)/"gpu.json"),"--state-atol",value)
                self.assertEqual(result.returncode,2)
                self.assertIn("Tolerances must be finite and nonnegative",result.stderr)
                self.assertNotIn("No module named 'torch'",result.stderr)

    def test_run_persists_integrity_failure_before_any_gpu_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"gpu.json";plan=Path(tmp)/"plan.json"
            plan.write_text(json.dumps({"remote_helper_sha256":"incorrect"}))
            result=self.cli("run","--campaign-lock-held","--plan",str(plan),"--out",str(out))
            self.assertNotEqual(result.returncode,0)
            records=[json.loads(line) for line in (out.parent/"progress.jsonl").read_text().splitlines()]
            self.assertEqual([(r["event"],r["stage"]) for r in records],
                             [("START","runner"),("CONFIGURED","python-stack-diagnostic"),("BEGIN","source-verification"),("ERROR","source-verification")])
            self.assertEqual(json.loads((out.parent/"progress.json").read_text()),records[-1])
            self.assertIn("Frozen helper checksum mismatch",records[-1]["error"])

    def test_run_persists_blocked_import_stage_without_initializing_gpu(self):
        import builtins
        original=builtins.__import__
        def blocked(name,*args,**kwargs):
            if name=="torch":raise ImportError("CPU fake blocks torch import")
            return original(name,*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,patch.object(fixture,"verify"),\
             patch("builtins.__import__",side_effect=blocked),contextlib.redirect_stdout(io.StringIO()),\
             patch.object(fixture.faulthandler,"dump_traceback_later") as armed,\
             patch.object(fixture.faulthandler,"cancel_dump_traceback_later") as canceled:
            with self.assertRaisesRegex(ImportError,"CPU fake blocks torch"):
                fixture.gpu_run({},Path(tmp)/"gpu.json",0,0)
            record=json.loads((Path(tmp)/"progress.json").read_text())
            self.assertEqual((record["event"],record["stage"]),("ERROR","torch-import"))
            self.assertFalse((Path(tmp)/"gpu.json").exists())
            armed.assert_called_once_with(60,repeat=True)
            canceled.assert_called_once_with()


if __name__=="__main__":unittest.main(verbosity=2)
