"""Offline CLI/integrity tests; GPU execution is never invoked."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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


if __name__=="__main__":unittest.main(verbosity=2)
