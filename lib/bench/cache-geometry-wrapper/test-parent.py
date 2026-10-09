"""Offline ownership, source freezing and restoration tests; no live operations."""
import fcntl
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

arm=load('corrected_parent',Path(__file__).with_name('parent-arm.py'))
owner=load('corrected_owner',arm.G/'codex/corrected-cache-frozen-v4/src/owned-process.py')
BUNDLE=arm.G/'codex/corrected-cache-tail-frozen-v5'
REFERENCE=arm.G/'runs/codex-plain-adaptive-cache-v1'


class ParentCPU(unittest.TestCase):
    def test_prepare_keeps_exact_requests_and_suppresses_raw_copy_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'bundle'
            arm.prepare(NS(out=out,runtime=arm.RUNTIME,serve=arm.SERVE,revision=arm.REVISION,reference_run=REFERENCE))
            old=json.loads((REFERENCE/'cache-plan.json').read_text());new=json.loads((out/'cache-plan-original.json').read_text())
            self.assertEqual(old['requests'],new['requests']);self.assertEqual(old['execution_groups'],new['execution_groups'])
            manifest=json.loads((out/'manifest.json').read_text())
            self.assertFalse(manifest['executed'])
            for name,digest in manifest['files'].items():self.assertEqual(arm.sha(out/name),digest)
            self.assertNotIn('copy-$1.log',(out/'src/glm_arm.sh').read_text())
            self.assertEqual(json.loads((out/'base-env.json').read_text())['SGLANG_GLM53_CACHE_DEPTH_DIAGNOSTIC'],'1')

    def test_failure_exit_owns_and_reaps_child_and_never_persists_raw_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/'fake.log';secret='CANARY_SECRET_NOT_TO_PERSIST'
            code='import sys;print('+repr(secret)+');raise SystemExit(3)'
            with self.assertRaises(arm.subprocess.CalledProcessError):arm.run_owned([sys.executable,'-c',code],log,3,owner)
            self.assertFalse(any(secret in p.read_text() for p in Path(tmp).glob("*")))
            receipt=json.loads(log.with_suffix('.log.cleanup.json').read_text());self.assertEqual(receipt['remaining_owned_descendants'],[])
            ownership=json.loads(log.with_suffix('.log.owner.json').read_text());self.assertIn('fsynced',ownership['exec_gate'])
            self.assertIsNone(owner.process(ownership['pid']))

    def test_timeout_terminates_reserved_owned_leader(self):
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/'timeout.log'
            with self.assertRaises(arm.subprocess.TimeoutExpired):arm.run_owned([sys.executable,'-c','import time;time.sleep(100)'],log,.15,owner)
            receipt=json.loads(log.with_suffix('.log.cleanup.json').read_text());self.assertEqual(receipt['status'],'PASS')
            ownership=json.loads(log.with_suffix('.log.owner.json').read_text());self.assertIsNone(owner.process(ownership['pid']))

    def test_actual_lock_attestation_rejects_unheld_and_accepts_held_lock(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(arm,'G',Path(tmp)):
            lock=arm.G/'cluster.lock';lock.touch()
            with self.assertRaises(RuntimeError):arm.caller_lock_attested()
            with lock.open('r') as stream:
                fcntl.flock(stream,fcntl.LOCK_EX)
                receipt=arm.caller_lock_attested()
                self.assertEqual(receipt['inherited_fd'],stream.fileno())
                fcntl.flock(stream,fcntl.LOCK_UN)
            # Actual util-linux flock inheritance, without API/SSH/GPU activity.
            source='import importlib.util,json;from pathlib import Path;p='+repr(str(Path(arm.__file__)))+';s=importlib.util.spec_from_file_location("arm",p);a=importlib.util.module_from_spec(s);s.loader.exec_module(a);a.G=Path('+repr(tmp)+');print(json.dumps(a.caller_lock_attested()))'
            result=arm.subprocess.run(['flock',str(lock),sys.executable,'-c',source],capture_output=True,text=True,check=True)
            self.assertTrue(json.loads(result.stdout)['same_open_description_exclusive'])

    def test_other_process_lock_does_not_attest_our_unowned_descriptor(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(arm,'G',Path(tmp)):
            lock=arm.G/'cluster.lock';lock.touch()
            code='import fcntl,sys;f=open(sys.argv[1]);fcntl.flock(f,fcntl.LOCK_EX);print("READY",flush=True);sys.stdin.read()'
            child=arm.subprocess.Popen([sys.executable,'-c',code,str(lock)],stdin=arm.subprocess.PIPE,stdout=arm.subprocess.PIPE,text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(),'READY')
                with lock.open('r'):
                    with self.assertRaisesRegex(RuntimeError,'another process'):arm.caller_lock_attested()
            finally:
                child.communicate(timeout=3)

    def test_failed_launch_still_removes_arm_and_checks_exact42_and_boots(self):
        with tempfile.TemporaryDirectory() as tmp:
            g=Path(tmp);(g/'runs').mkdir();calls=[]
            support=NS(lock_attested=lambda:None,chat42=lambda *a,**k:None,SNAPSHOT='CPU_SNAPSHOT',
                       idle=lambda *a,**k:None,wait_idle=lambda *a,**k:None)
            original=arm.module
            def modules(name,path):
                if name=='corrected_checkpoint_support':return support
                return original(name,path)
            def fake_run(argv,log,*a,**kw):
                calls.append(argv);log.write_text('{}\n')
                arm.atom(log.with_suffix(log.suffix+'.owner.json'),{'pid':1,'birth':1})
                arm.atom(log.with_suffix(log.suffix+'.cleanup.json'),{'status':'PASS','remaining_owned_descendants':[]})
                if len(a)>=3 and a[2]=='snapshot':
                    return [{'pid':1,'birth':1,'boot':'00000000-0000-0000-0000-000000000000','dropins':[]}]
                if 'bash' in argv and '--remove' not in argv:raise arm.subprocess.CalledProcessError(3,'CPU_LAUNCH')
                return []
            with patch.object(arm,'G',g),patch.object(arm,'caller_lock_attested',return_value={'cpu_fixture':True}),patch.object(arm,'module',side_effect=modules),patch.object(arm,'run_owned',side_effect=fake_run):
                result=arm.execute(NS(bundle=BUNDLE,adaptive='0',label='codex-cpu-launch-fail'))
            self.assertEqual(result,1)
            self.assertTrue(any('--remove' in argv for argv in calls))
            checks=json.loads((g/'runs/codex-cpu-launch-fail/parent-result.json').read_text())['checks']
            self.assertTrue(all(checks.values()),checks)

    def test_initial_failure_attempts_chat_and_snapshot_without_starting_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            g=Path(tmp);(g/'runs').mkdir();calls=[]
            support=NS(lock_attested=lambda:None,chat42=lambda *a,**k:None,SNAPSHOT='CPU_SNAPSHOT')
            def busy(*a,**k):raise RuntimeError('CPU_BUSY')
            support.idle=busy;support.wait_idle=lambda *a,**k:None
            original=arm.module
            def modules(name,path):
                if name=='corrected_checkpoint_support':return support
                return original(name,path)
            def fake_run(argv,log,*a,**kw):
                calls.append(argv);log.write_text('{}\n')
                if kw.get('record_mode')=='snapshot' or (len(a)>=3 and a[2]=='snapshot'):
                    return [{'pid':1,'birth':1,'boot':'00000000-0000-0000-0000-000000000000','dropins':[]}]
                return []
            with patch.object(arm,'G',g),patch.object(arm,'caller_lock_attested',return_value={'cpu_fixture':True}),patch.object(arm,'module',side_effect=modules),patch.object(arm,'run_owned',side_effect=fake_run):
                result=arm.execute(NS(bundle=BUNDLE,adaptive='1',label='codex-cpu-busy'))
            self.assertEqual(result,1)
            self.assertFalse(any('bash' in argv for argv in calls))
            output=json.loads((g/'runs/codex-cpu-busy/parent-result.json').read_text())
            self.assertTrue(output['checks']['restored_exact42'])
            self.assertEqual(output['failures'][0]['phase'],'candidate')


if __name__=='__main__':unittest.main(verbosity=2)
