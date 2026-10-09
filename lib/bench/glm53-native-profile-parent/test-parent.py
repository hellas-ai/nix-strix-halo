#!/usr/bin/env python3
"""Actual frozen-source and local owned-process controls; no cluster/API/GPU actions."""
import fcntl
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


SOURCE=Path(__file__).with_name('native_parent_v2.py')
if not SOURCE.exists():SOURCE=Path(__file__).with_name('parent-arm.py')
arm=load('native_parent_actual',SOURCE)


class NativeParentCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if SOURCE.parent.name=='src' and (SOURCE.parent.parent/'manifest.json').exists():
            cls.temp=None;cls.bundle=SOURCE.parent.parent
        else:
            cls.temp=tempfile.TemporaryDirectory();cls.bundle=Path(cls.temp.name)/'bundle'
            arm.prepare(NS(out=cls.bundle,reference=arm.REFERENCE,reviewed=arm.REVIEWED))
        cls.owner=load('native_owner_actual',cls.bundle/'src/owned-process.py')
        cls.guards=load('native_guards_actual',cls.bundle/'src/guards.py')

    @classmethod
    def tearDownClass(cls):
        if cls.temp is not None:cls.temp.cleanup()

    def test_freeze_pins_plan_inventory_runtime_and_package_sources(self):
        manifest=arm.verify_bundle(self.bundle)
        self.assertFalse(manifest['executed']);self.assertEqual(manifest['revision'],arm.REVISION)
        self.assertEqual(manifest['original_native_plan_sha256'],arm.PLAN_SHA)
        self.assertEqual(manifest['original_native_inventory_sha256'],arm.INVENTORY_SHA)
        proof=json.loads((self.bundle/'package-source-proof.json').read_text())
        self.assertEqual(proof['runtime'],arm.RUNTIME);self.assertFalse(proof['GPU_initialized'])
        self.assertEqual(set(proof['patches']),{'0039-glm53-absolute-checkpoint-grid.patch','0060-glm53-cache-depth-diagnostic.patch'})
        for kind in ('grid','diagnostic'):
            data=json.loads((self.bundle/f'package-{kind}-cpu.json').read_text())
            self.assertEqual(data['status'],'PASS');self.assertIs(data['GPU'],False)
        expected=json.loads((self.bundle/'native/expected-env.json').read_text())
        self.assertEqual(expected['SGLANG_GLM53_ADAPTIVE_PREFILL'],'1')
        self.assertEqual(expected['SGLANG_GLM53_INDEXER_16K_GRAPH'],'1')
        self.assertNotIn('copy-$1.log',(self.bundle/'src/glm_arm.sh').read_text())
        for name in ('glm_arm.sh','glm_rank.sh'):
            subprocess.run(['bash','-n',str(self.bundle/'src'/name)],check=True)

    def test_rebind_plan_uses_all_private_transitive_paths_and_exact_closures(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);(out/'bundle').mkdir()
            plan=arm.execution_plan(self.bundle,out)
            self.assertEqual(plan['actual_closure_copy_paths'],[arm.RUNTIME,arm.SERVE,plan['sdk']])
            self.assertEqual(plan['bounds_seconds'],arm.BOUNDS)
            for field in ('private_installer_argv','private_launch_argv','private_collector_argv'):
                text=' '.join(plan[field]);self.assertNotIn('/codex/',text)
                self.assertIn(str(out/'bundle'),text)
            collector=plan['private_collector_argv']
            self.assertEqual(collector[0],arm.PYTHON)
            self.assertEqual(collector[collector.index('--prompt-file')+1],str(out/'bundle/inputs/code16k.txt'))
            self.assertEqual(collector[collector.index('--out')+1],str(out/'capture'))
            self.assertIsNone(plan['optional_cache_helper'])

    def test_actual_install_cli_copies_four_plan_closures_before_private_installer(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);(out/'bundle').mkdir();plan=arm.execution_plan(self.bundle,out)
            calls=[]
            def fake(argv,**kwargs):calls.append(argv);self.assertIs(kwargs['stdout'],subprocess.DEVNULL);self.assertIs(kwargs['stderr'],subprocess.DEVNULL)
            with patch.object(arm.subprocess,'run',side_effect=fake),patch.object(arm.os,'execv') as execute:
                arm.install(out/'execution-plan.json')
            self.assertEqual({argv[3] for argv in calls},{'ssh://root@'+host for host in arm.HOSTS})
            self.assertTrue(all(argv[:3]==['nix','copy','--to'] and argv[4:]==plan['actual_closure_copy_paths'] for argv in calls))
            execute.assert_called_once_with(arm.PYTHON,plan['private_installer_argv'])

    def test_no_fd_unheld_and_shared_leases_rejected_actual_flock_accepted(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(arm,'G',Path(tmp)):
            lock=arm.G/'cluster.lock';lock.touch()
            with self.assertRaises(RuntimeError):arm.caller_lock_attested()
            with lock.open() as fd:
                with self.assertRaises(RuntimeError):arm.caller_lock_attested()
                fcntl.flock(fd,fcntl.LOCK_SH)
                with self.assertRaisesRegex(RuntimeError,'shared'):arm.caller_lock_attested()
                fcntl.flock(fd,fcntl.LOCK_EX)
                self.assertEqual(arm.caller_lock_attested()['inherited_fd'],fd.fileno())
                fcntl.flock(fd,fcntl.LOCK_UN)
            source='import importlib.util,json;from pathlib import Path;s=importlib.util.spec_from_file_location("a",'+repr(str(SOURCE))+');a=importlib.util.module_from_spec(s);s.loader.exec_module(a);a.G=Path('+repr(tmp)+');print(json.dumps(a.caller_lock_attested()))'
            data=subprocess.run(['flock',str(lock),sys.executable,'-c',source],capture_output=True,text=True,check=True)
            self.assertTrue(json.loads(data.stdout)['same_open_description_exclusive'])

    def test_foreign_lease_does_not_attest_our_unowned_descriptor(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(arm,'G',Path(tmp)):
            lock=arm.G/'cluster.lock';lock.touch()
            code='import fcntl,sys;fd=open(sys.argv[1]);fcntl.flock(fd,fcntl.LOCK_EX);print("READY",flush=True);sys.stdin.read()'
            child=subprocess.Popen([sys.executable,'-c',code,str(lock)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(),'READY')
                with lock.open():
                    with self.assertRaisesRegex(RuntimeError,'another process'):arm.caller_lock_attested()
            finally:child.communicate(timeout=3)

    def test_gate_receipt_exists_before_exec_and_raw_canary_never_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/'gate.jsonl';secret='NATIVE_PARENT_CANARY_SECRET'
            receipt=log.with_suffix('.jsonl.owner.json')
            source='import os,json;from pathlib import Path;p=Path('+repr(str(receipt))+');d=json.loads(p.read_text());assert d["pid"]==os.getpid();print('+repr(secret)+',flush=True)'
            arm.run_owned([sys.executable,'-c',source],log,3,self.owner)
            for path in Path(tmp).glob('*'):self.assertNotIn(secret,path.read_text())
            data=json.loads(log.with_suffix('.jsonl.cleanup.json').read_text())
            self.assertTrue(data['leader_reserved_until_cleanup']);self.assertEqual(data['remaining_owned_descendants'],[])

    def test_successful_leader_exit_still_kills_reaps_escaped_fork_survivor(self):
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/'fork.jsonl';marker=Path(tmp)/'child.json'
            source='''import json,os,signal,time
from pathlib import Path
pid=os.fork()
if pid==0:
    os.setsid();signal.signal(signal.SIGTERM,signal.SIG_IGN)
    Path(MARKER).write_text(json.dumps({'pid':os.getpid(),'birth':int(Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')',1)[1].split()[19])}))
    time.sleep(100);os._exit(0)
end=time.monotonic()+2
while not Path(MARKER).exists() and time.monotonic()<end:time.sleep(.005)
assert Path(MARKER).exists()
os._exit(0)
'''.replace('MARKER',repr(str(marker)))
            arm.run_owned([sys.executable,'-c',source],log,3,self.owner)
            child=json.loads(marker.read_text());self.assertIsNone(self.owner.process(child['pid']))
            leader=json.loads(log.with_suffix('.jsonl.owner.json').read_text())
            self.assertIsNone(self.owner.process(leader['pid']))
            self.assertEqual(json.loads(log.with_suffix('.jsonl.cleanup.json').read_text())['remaining_owned_descendants'],[])

    def test_failure_and_timeout_clean_reserved_owned_leader(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name,source,exception,timeout in (
                ('failure','print("HIDDEN_ERROR");raise SystemExit(3)',subprocess.CalledProcessError,3),
                ('timeout','import time;time.sleep(100)',subprocess.TimeoutExpired,.15)):
                log=Path(tmp)/(name+'.jsonl')
                with self.assertRaises(exception):arm.run_owned([sys.executable,'-c',source],log,timeout,self.owner)
                own=json.loads(log.with_suffix('.jsonl.owner.json').read_text())
                self.assertIsNone(self.owner.process(own['pid']))
                self.assertEqual(json.loads(log.with_suffix('.jsonl.cleanup.json').read_text())['status'],'PASS')
                self.assertNotIn('HIDDEN_ERROR',log.read_text())

    def test_remote_cleanup_projects_only_numeric_identity_and_hashes_command(self):
        raw={'owner':{'pid':12,'pgid':12,'birth':123,'state':'Z','command':'secret launcher args'},'remaining':[]}
        result=arm.cleanup_record([raw]);self.assertNotIn('secret',json.dumps(result))
        self.assertEqual(result[0]['owner']['pid'],12)
        with self.assertRaises(AssertionError):arm.cleanup_record([{**raw,'unknown_secret':'secret'}])

    def test_actual_collector_remote_owner_log_hashes_before_write(self):
        folder=self.bundle/'native/src';sys.path.insert(0,str(folder))
        try:capture=load('native_capture_private_actual',folder/'profile_native_capture.py')
        finally:sys.path.pop(0)
        class Fake:
            stdout=io.StringIO('REMOTE_OWNER_CANARY_SECRET\n')
            def poll(self):return 0
        with tempfile.TemporaryDirectory() as tmp:
            remote=capture.Remote.__new__(capture.Remote);remote.host='strix-1';remote.rank=3
            remote.args=NS(out=Path(tmp));remote.command=lambda *a:['sudo','-n','--','fixed-command']
            remote.ssh=lambda *a,**k:'[]'
            with patch.object(capture.subprocess,'Popen',return_value=Fake()):remote.start();remote.cleanup()
            text=(Path(tmp)/'strix-1-owner.log').read_text()
            self.assertNotIn('CANARY_SECRET',text);self.assertIn('redacted_line_sha256',text)

    def test_guard_checks_all_four_authoritative_idle_keys(self):
        keys=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_active_tokens')
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'idle.json'
            valid={'loads':[{k:0 for k in keys}]}
            for data,passes in ((valid,True),({'loads':[{k:0 for k in keys[:-1]}]},False),({'loads':[{**valid['loads'][0],'num_active_tokens':1}]},False),({'loads':[]},False)):
                with patch.object(self.guards.urllib.request,'urlopen',return_value=io.StringIO(json.dumps(data))):
                    if passes:self.guards.idle(output)
                    else:
                        with self.assertRaises(AssertionError):self.guards.idle(output)

    def fake_execute(self,failed_phase,remove_fails=False,snapshot_fail_host=None):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);g=Path(tmp.name);(g/'runs').mkdir();calls=[];events=[]
        support=NS(SNAPSHOT='CPU_SNAPSHOT',idle=lambda *a,**k:events.append('idle-before'),
            wait_idle=lambda *a,**k:events.append('idle-final' if 'restored' in a[0].name else 'idle-candidate'),
            chat42=lambda *a,**k:events.append('chat42'))
        original_module=arm.module
        def modules(name,path):return support if name=='native_parent_guards' else original_module(name,path)
        def fake_run(argv,log,timeout,ownership,record_mode=None,depth=None):
            calls.append((argv,log.name,timeout));log.write_text('{}\n')
            arm.atom(log.with_suffix(log.suffix+'.owner.json'),{'pid':1,'birth':1})
            arm.atom(log.with_suffix(log.suffix+'.cleanup.json'),{'status':'PASS','remaining_owned_descendants':[],'leader_reserved_until_cleanup':True})
            if record_mode=='snapshot':
                if snapshot_fail_host and log.name=='after-'+snapshot_fail_host+'.jsonl':raise RuntimeError('CPU snapshot failure')
                return [{'pid':1,'birth':1,'boot':'00000000-0000-0000-0000-000000000000','dropins':[]}]
            if log.name=='capture.jsonl':
                capture=log.parent/'capture';capture.mkdir()
                owners={h:{'rank':{'strix-3':0,'strix-4':1,'strix-2':2,'strix-1':3}[h],
                    'out':'/mnt/Home/services/glm53-campaign/'+h+'/prof/native-graph-'+'a'*32,
                    'python':arm.RUNTIME+'/bin/sglang-python','privileged_attach_owner':True} for h in arm.HOSTS}
                arm.atom(capture/'capture.json',{'complete':failed_phase!='capture','remote_owners':owners,
                    'remote_code_root':json.loads((log.parent/'execution-plan.json').read_text())['remote_code_root']})
            if record_mode=='cleanup':return [[]]
            if log.name==failed_phase+'.jsonl' or (remove_fails and log.name=='remove.jsonl'):raise subprocess.CalledProcessError(3,'CPU failure')
            return []
        with patch.object(arm,'G',g),patch.object(arm,'caller_lock_attested',return_value={'CPU_fixture':True}),patch.object(arm,'module',side_effect=modules),patch.object(arm,'run_owned',side_effect=fake_run):
            result=arm.execute(NS(bundle=self.bundle,label='codex-cpu-'+failed_phase))
        return result,json.loads((g/'runs'/('codex-cpu-'+failed_phase)/'parent-result.json').read_text()),calls,events

    def test_partial_install_and_start_and_capture_failures_all_restore(self):
        for phase in ('install','launch','capture'):
            with self.subTest(phase=phase):
                result,report,calls,events=self.fake_execute(phase)
                self.assertEqual(result,1);self.assertTrue(all(report['checks'].values()),report)
                names=[row[1] for row in calls]
                self.assertIn('remove.jsonl',names);self.assertIn('chat42',events);self.assertIn('idle-final',events)
                self.assertEqual(sum(name.startswith('after-') for name in names),4)
                self.assertEqual(dict((name,timeout) for argv,name,timeout in calls)['install.jsonl'],180)
                if phase=='capture':self.assertEqual(sum(name.startswith('remote-cleanup-') for name in names),4)

    def test_failed_remove_does_not_skip_exact42_snapshot_or_four_key_idle(self):
        result,report,calls,events=self.fake_execute('launch',remove_fails=True)
        self.assertEqual(result,1);self.assertTrue(all(report['checks'].values()))
        self.assertIn('chat42',events);self.assertIn('idle-final',events)
        self.assertIn({'phase':'remove','error_type':'CalledProcessError'},report['failures'])

    def test_one_failed_final_snapshot_still_attempts_other_three_and_idle(self):
        result,report,calls,events=self.fake_execute('launch',snapshot_fail_host='strix-1')
        self.assertEqual(result,1);self.assertIn('idle-final',events)
        self.assertEqual(sum(name.startswith('after-') for argv,name,timeout in calls),4)
        self.assertFalse(report['checks']['experimental99_absent_four_nodes'])

    def test_original_v10_bundle_remains_byte_pinned(self):
        self.assertEqual(arm.sha(arm.REFERENCE/'plan.json'),arm.PLAN_SHA)
        self.assertEqual(arm.sha(arm.REFERENCE/'source-inventory.json'),arm.INVENTORY_SHA)
        original=json.loads((arm.REFERENCE/'source-inventory.json').read_text())
        for name,row in original.items():self.assertEqual(arm.sha(arm.REFERENCE/'src'/name),row['sha256'])


if __name__=='__main__':unittest.main(verbosity=2)
