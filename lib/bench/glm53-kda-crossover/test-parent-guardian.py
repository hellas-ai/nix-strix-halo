"""Offline tests only: all API/SSH operations are mocked; guardian uses a fake CPU binary."""
import importlib.util
import fcntl
import contextlib
import io
import json
import os
import signal
import sys
import tempfile
import unittest
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch


def load(name):
    path=Path(__file__).with_name(name+'.py');spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

arm=load('parent-arm');remote=load('remote-guardian')


class Response:
    def __init__(self,value):self.value=value
    def read(self,*args):return json.dumps(self.value).encode()
    def __enter__(self):return self
    def __exit__(self,*args):pass


class ArmOffline(unittest.TestCase):
    def test_partial_copy_failure_still_attempts_all_production_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            g=Path(tmp);(g/'runs').mkdir();(g/'cluster.lock').touch();label='codex-cpu-partial-copy'
            calls=[];snapshots=[]
            def fake_run(argv,log,timeout,allow_nonzero=False):
                calls.append(log.name)
                if log.name=='copy-fixture.log':raise RuntimeError('SECRET_UNTRUSTED_COPY_ERROR')
                return 0
            def snap(out,label):snapshots.append(label);return {'strix-3':{'pid':1,'birth':2,'boot':'cpu'}}
            def chat(path):path.write_text('{"content":"42"}')
            with patch.object(arm,'G',g),patch.object(arm,'lock_attested',return_value={}),patch.object(arm,'run',side_effect=fake_run),\
                 patch.object(arm,'idle'),patch.object(arm,'wait_idle'),patch.object(arm,'snapshot',side_effect=snap),\
                 patch.object(arm,'chat42',side_effect=chat),patch.object(sys,'argv',['parent-arm.py','--campaign-lock-held','--label',label]):
                self.assertEqual(arm.main(),1)
            self.assertEqual(snapshots,['before','after','after-chat'])
            self.assertIn('copy-evidence.log',calls);self.assertNotIn('remote-launch.log',calls)
            text=(g/'runs'/label/'parent-result.json').read_text()
            self.assertNotIn('SECRET_UNTRUSTED_COPY_ERROR',text)
            self.assertTrue(json.loads(text)['checks']['exact_chat42'])

    def test_node_output_filter_hashes_unknown_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            read,write=os.pipe();raw=b'SECRET_UNKNOWN_CHILD_TEXT\n'
            os.write(write,raw);os.close(write);errors=[];path=Path(tmp)/'fixture.log'
            remote.hash_output(read,path,errors)
            text=path.read_text();self.assertNotIn(raw.decode().strip(),text);self.assertEqual(errors,[])
            last=json.loads(text.splitlines()[-1]);self.assertFalse(last['raw_text_persisted'])
            self.assertEqual(last['raw_stream_sha256'],arm.hashlib.sha256(raw).hexdigest())

    def test_node_output_filter_reports_failure_without_raw_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            read,write=os.pipe();os.close(write);errors=[]
            remote.hash_output(read,Path(tmp)/'absent'/'log',errors)
            self.assertEqual(errors[0]['error_type'],'FileNotFoundError')
            self.assertEqual(len(errors[0]['error_sha256']),64)

    def test_boot_mismatch_never_signals_stale_PID_receipt(self):
        row={'pid':999999,'birth':1,'boot':'old'}
        with patch.object(remote.os,'pidfd_open',return_value=400),patch.object(remote.os,'close'),\
             patch.object(remote,'process',return_value=dict(row,boot='new')),patch.object(remote.signal,'pidfd_send_signal') as send:
            remote.signal_exact(row,signal.SIGTERM)
            send.assert_not_called()

    def test_snapshot_preserves_benign50_dropin_hash_and_rejects99_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);drop=root/'dropins';drop.mkdir();proc=root/'proc'
            (proc/'123').mkdir(parents=True);(proc/'sys/kernel/random').mkdir(parents=True)
            (proc/'sys/kernel/random/boot_id').write_text('cpu-boot\n')
            fields=['R']+['0']*19;fields[19]='53';(proc/'123/stat').write_text('123 (cpu) '+' '.join(fields))
            benign=drop/'50-path.conf';benign.write_text('[Service]\nEnvironment=PATH=cpu\n')
            source=arm.SNAPSHOT.replace('/run/systemd/system/glm53-serve.service.d',str(drop)).replace('/proc/',str(proc)+'/')
            output=io.StringIO()
            with patch.object(arm.subprocess,'run'),patch.object(arm.subprocess,'check_output',return_value='123\n'),contextlib.redirect_stdout(output):
                exec(source,{})
                snapshot=json.loads(output.getvalue());self.assertEqual(snapshot['dropins'],[{'path':str(benign),'sha256':arm.sha(benign)}])
                (drop/'99-glm53.conf').write_text('CPU forbidden experiment\n')
                with self.assertRaises(AssertionError):exec(source,{})

    def test_authoritative_idle_fail_closed(self):
        zero=dict(num_running_reqs=0,num_waiting_reqs=0,num_waiting_uncached_tokens=0,num_used_tokens=0,num_total_tokens=0,num_active_tokens=0,num_prealloc_ready_tokens=0)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'idle.json'
            cases=[([zero],True),([],False),([dict(zero,num_running_reqs=False)],False),([{}],False)]
            cases += [([dict(zero,**{key:1})],False) for key in zero]
            cases += [([{k:v for k,v in zero.items() if k!=key}],False) for key in zero]
            for rows,success in cases:
                with patch.object(arm.urllib.request,'urlopen',return_value=Response({'loads':rows})):
                    if success:arm.idle(path)
                    else:
                        with self.assertRaises(AssertionError):arm.idle(path)

    def test_chat42_requires_exact_untrimmed_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'production-chat.json'
            for content in ('42',' 42','42\n','forty-two',None):
                response=Response({'choices':[{'message':{'content':content}}]})
                with patch.object(arm.urllib.request,'urlopen',return_value=response):
                    if content=='42':arm.chat42(out)
                    else:
                        with self.assertRaises(AssertionError):arm.chat42(out)

    def test_exit3_keeps_gpu_evidence_and_final_checks(self):self.parent_case(False)

    def test_failed_final_idle_does_not_skip_chat42_or_snapshots(self):self.parent_case(True)

    def parent_case(self,fail_final_idle):
        with tempfile.TemporaryDirectory() as tmp:
            g=Path(tmp);(g/'runs').mkdir();(g/'cluster.lock').touch()
            label='codex-cpu-fixture';out=g/'runs'/label
            def fake_run(argv,log,timeout,allow_nonzero=False):
                log.write_text('mocked offline\n')
                if log.name=='copy-evidence.log':
                    evidence=out/'remote-evidence';evidence.mkdir()
                    (evidence/'remote-result.json').write_text(json.dumps({'fixture_exit':3,'cleanup':{'status':'PASS','remaining_owned_descendants':[]}}))
                    (evidence/'gpu.json').write_text('{"status":"NUMERICAL_DIFFERENCE_REQUIRES_REVIEW"}')
                return 3 if log.name=='remote-launch.log' else 0
            def fake_idle(path,timeout=5):
                if fail_final_idle and path.name=='idle-after.json':raise RuntimeError('CPU injected final idle failure')
                path.write_text('{}')
            snapshots=[]
            def fake_snapshot(output,label):snapshots.append(label);return {'strix-3':{'pid':1,'birth':2,'boot':'cpu'}}
            def fake_chat(path):path.write_text('{"content":"42"}')
            with patch.object(arm,'G',g),patch.object(arm,'lock_attested',return_value={}),patch.object(arm,'run',side_effect=fake_run),\
                 patch.object(arm,'idle',side_effect=fake_idle),patch.object(arm,'snapshot',side_effect=fake_snapshot),\
                 patch.object(arm,'chat42',side_effect=fake_chat),patch.object(sys,'argv',['checkpoint-arm.py','--campaign-lock-held','--label',label]):
                self.assertEqual(arm.main(),1 if fail_final_idle else 3)
            self.assertTrue((out/'gpu.json').exists());self.assertTrue((out/'production-chat.json').exists())
            self.assertEqual(snapshots,['before','after','after-chat'])
            result=json.loads((out/'parent-result.json').read_text())
            self.assertEqual(len(result['failures']),int(fail_final_idle))
            self.assertTrue(result['checks']['exact_chat42']);self.assertTrue(result['checks']['owned_cleanup_zero'])

    def test_remote_group_reserves_leader_through_cleanup_for_exit3(self):self.guardian_case(False)

    def test_remote_pre_setsid_failure_cleans_child_without_foreign_group_kill(self):self.guardian_case(True)

    def test_idle_wait_saves_busy_rows_then_requires_strict_zero(self):
        zero=dict(num_running_reqs=0,num_waiting_reqs=0,num_waiting_uncached_tokens=0,num_used_tokens=0,num_total_tokens=0,num_active_tokens=0,num_prealloc_ready_tokens=0)
        responses=[Response({'loads':[dict(zero,num_active_tokens=1)]}),Response({'loads':[zero]})]
        with tempfile.TemporaryDirectory() as tmp,patch.object(arm.urllib.request,'urlopen',side_effect=responses),patch.object(arm.time,'sleep'):
            out=Path(tmp)/'idle-after-chat.json';arm.wait_idle(out)
            samples=[json.loads(line) for line in out.with_suffix('.samples.jsonl').read_text().splitlines()]
            self.assertEqual([row['passed'] for row in samples],[False,True])
            self.assertEqual(json.loads((Path(tmp)/samples[0]['raw_file']).read_text())['loads'][0]['num_active_tokens'],1)
            self.assertEqual(json.loads(out.read_text())['loads'],[zero])

    def test_idle_wait_remains_bounded_and_rejects_persistent_real_work(self):
        busy=dict(num_running_reqs=1,num_waiting_reqs=0,num_waiting_uncached_tokens=0,num_used_tokens=0,num_total_tokens=0,num_active_tokens=53,num_prealloc_ready_tokens=0)
        clock=[100.0]
        def sleep(seconds):clock[0]+=seconds
        with tempfile.TemporaryDirectory() as tmp,patch.object(arm.urllib.request,'urlopen',return_value=Response({'loads':[busy]})),\
             patch.object(arm.time,'monotonic',side_effect=lambda:clock[0]),patch.object(arm.time,'sleep',side_effect=sleep):
            out=Path(tmp)/'idle-after-chat.json'
            with self.assertRaisesRegex(RuntimeError,'within15s'):arm.wait_idle(out)
            self.assertLessEqual(clock[0],115)
            self.assertEqual(json.loads(out.read_text())['loads'],[busy])
            self.assertTrue(all(not json.loads(line)['passed'] for line in out.with_suffix('.samples.jsonl').read_text().splitlines()))

    def test_guardian_timeout_keeps_durable_last_progress_and_cleans_cpu_child(self):
        self.guardian_case(False,timeout_child=True)

    def test_actual_lock_attestation_rejects_unheld_and_accepts_held_lock(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(arm,'G',Path(tmp)):
            lock=arm.G/'cluster.lock';lock.touch()
            with self.assertRaises(RuntimeError):arm.lock_attested()
            with lock.open('r') as stream:
                fcntl.flock(stream,fcntl.LOCK_EX)
                receipt=arm.lock_attested()
                self.assertEqual(receipt['inherited_fd'],stream.fileno())
                self.assertTrue(receipt['separate_shared_open_blocked'])
                fcntl.flock(stream,fcntl.LOCK_UN)
            # Actual util-linux flock inheritance, without API/SSH/GPU activity.
            source='import importlib.util,json;from pathlib import Path;p='+repr(str(Path(arm.__file__)))+';s=importlib.util.spec_from_file_location("arm",p);a=importlib.util.module_from_spec(s);s.loader.exec_module(a);a.G=Path('+repr(tmp)+');print(json.dumps(a.lock_attested()))'
            result=arm.subprocess.run(['flock',str(lock),sys.executable,'-B','-c',source],capture_output=True,text=True,check=True)
            self.assertTrue(json.loads(result.stdout)['same_open_description_exclusive'])

    def test_inherited_shared_lock_rejected_without_upgrade(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(arm,'G',Path(tmp)):
            lock=arm.G/'cluster.lock';lock.touch()
            with lock.open('r') as inherited:
                fcntl.flock(inherited,fcntl.LOCK_SH)
                with self.assertRaisesRegex(RuntimeError,'preexisting exclusive'):arm.lock_attested()
                # A new SH description must still succeed and EX must fail.
                # This distinguishes rejection from silently upgrading SH.
                with lock.open('r') as shared:
                    fcntl.flock(shared,fcntl.LOCK_SH|fcntl.LOCK_NB)
                    fcntl.flock(shared,fcntl.LOCK_UN)
                with lock.open('r') as exclusive:
                    with self.assertRaises(BlockingIOError):fcntl.flock(exclusive,fcntl.LOCK_EX|fcntl.LOCK_NB)
                fcntl.flock(inherited,fcntl.LOCK_UN)

    def test_inherited_unlocked_descriptor_rejected_without_acquiring_lock(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(arm,'G',Path(tmp)):
            lock=arm.G/'cluster.lock';lock.touch()
            with lock.open('r'):
                with self.assertRaisesRegex(RuntimeError,'preexisting exclusive'):arm.lock_attested()
                with lock.open('r') as exclusive:
                    fcntl.flock(exclusive,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    fcntl.flock(exclusive,fcntl.LOCK_UN)
    def test_other_process_lock_does_not_attest_our_unowned_descriptor(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(arm,'G',Path(tmp)):
            lock=arm.G/'cluster.lock';lock.touch()
            code='import fcntl,sys;f=open(sys.argv[1]);fcntl.flock(f,fcntl.LOCK_EX);print("READY",flush=True);sys.stdin.read()'
            child=arm.subprocess.Popen([sys.executable,'-c',code,str(lock)],stdin=arm.subprocess.PIPE,stdout=arm.subprocess.PIPE,text=True)
            try:
                self.assertEqual(child.stdout.readline().strip(),'READY')
                with lock.open('r'):
                    with self.assertRaisesRegex(RuntimeError,'another process'):arm.lock_attested()
            finally:
                child.communicate(timeout=3)

    def guardian_case(self,fail_child_session,timeout_child=False):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'glm53-kda-crossover-cpu';(out/'fixture').mkdir(parents=True)
            runtime=root/'fake-runtime';(runtime/'bin').mkdir(parents=True)
            binary=runtime/'bin/sglang-python'
            binary.write_text('#!'+sys.executable+'\nimport json,sys,time\nfrom pathlib import Path\nPath(sys.argv[sys.argv.index("--out")+1]).write_text("{\\\"status\\\":\\\"CPU_FAKE_ONLY\\\"}")\ntime.sleep(.15)\nraise SystemExit(3)\n');binary.chmod(0o700)
            if timeout_child:
                helper_path=Path(__file__).parents[1]/'glm53-kda-crossover-native.py'
                if not helper_path.exists():helper_path=Path(__file__).with_name('remote-helper.py')
                binary.write_text('#!'+sys.executable+'\nimport importlib.util,sys,time\nfrom pathlib import Path\nsys.dont_write_bytecode=True\n'
                                  'spec=importlib.util.spec_from_file_location("progress_fixture",'+repr(str(helper_path))+')\n'
                                  'module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)\n'
                                  'progress=module.Progress(Path(sys.argv[sys.argv.index("--out")+1]))\n'
                                  'with progress.stage("CPU_FAKE_BLOCKED_OPERATION"):\n time.sleep(100)\n')
                binary.chmod(0o700)
            helper=out/'fixture/remote-helper.py';helper.write_text('CPU FAKE, never executes GPU helper\n')
            helper_sha=arm.sha(helper);plan=out/'fixture/plan.json'
            plan.write_text(json.dumps({'runtime':str(runtime),'remote_helper_sha256':helper_sha}));plan_sha=arm.sha(plan)
            pid=os.fork()
            if pid==0:
                try:
                    os.setsid();remote.RUNTIME=str(runtime)
                    if timeout_child:remote.FIXTURE_SECONDS=.3
                    if fail_child_session:
                        def failed_session():raise OSError('CPU injected child setsid failure')
                        remote.os.setsid=failed_session
                    zero=dict(num_running_reqs=0,num_waiting_reqs=0,num_waiting_uncached_tokens=0,num_used_tokens=0,num_total_tokens=0,num_active_tokens=0,num_prealloc_ready_tokens=0)
                    remote.urllib.request.urlopen=lambda *a,**k:Response({'loads':[zero]})
                    code=remote.guard(NS(out=out,helper_sha=helper_sha,plan_sha=plan_sha))
                except BaseException:os._exit(99)
                os._exit(code)
            started=time.monotonic()
            end=os.waitpid(pid,0)[1];self.assertEqual(os.waitstatus_to_exitcode(end),1 if fail_child_session or timeout_child else 3)
            result=json.loads((out/'remote-result.json').read_text())
            if fail_child_session:
                self.assertFalse((out/'fixture-owner.json').exists());self.assertEqual(result['cleanup']['status'],'PASS')
                error=json.loads((out/'guardian-error.json').read_text())
                self.assertEqual(error['error_type'],'RuntimeError')
                self.assertEqual(error['error_sha256'],arm.hashlib.sha256(b'Fixture child session handshake failed').hexdigest());return
            owner=json.loads((out/'fixture-owner.json').read_text())
            self.assertEqual(owner['pid'],owner['pgid']);self.assertEqual(owner['pid'],owner['session'])
            self.assertIn('fsynced',owner['gate']);self.assertEqual(result['fixture_exit'],1 if timeout_child else 3)
            self.assertEqual(result['cleanup']['status'],'PASS');self.assertIsNone(remote.process(owner['pid']))
            if timeout_child:
                self.assertLess(time.monotonic()-started,5)
                self.assertEqual(result['execution_status'],'TIMED_OUT')
                last=json.loads((out/'progress.json').read_text())
                self.assertEqual((last['event'],last['stage']),('BEGIN','CPU_FAKE_BLOCKED_OPERATION'))
                self.assertFalse((out/'gpu.json').exists())
            self.assertEqual(remote.stop_owned(NS(out=out)),0)




class EscapedChildOwnership(unittest.TestCase):
    def test_local_owned_success_fork_survivor_and_preexec_receipt_with_hashed_bounded_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);log=out/'owned.jsonl';escaped=out/'escaped.json';result=out/'supervisor.json'
            # The exec child checks durable ownership before any user command
            # work, then exits success while its setsid fork ignores TERM.
            code='''import json,os,signal,time
from pathlib import Path
owner=json.loads(Path(OWNER).read_text())
assert owner['pid']==os.getpid() and 'fsynced' in owner['exec_gate']
row=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
assert owner['birth']==int(row[19])
pid=os.fork()
if pid==0:
 os.setsid();signal.signal(signal.SIGTERM,signal.SIG_IGN)
 row=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
 Path(ESCAPED).write_text(json.dumps({'pid':os.getpid(),'birth':int(row[19]),'pgid':os.getpgrp()}))
 while True:time.sleep(1)
while not Path(ESCAPED).exists():time.sleep(.001)
for i in range(10000):print('CPU_TEST_SECRET_NEVER_PERSIST_THIS_4ef217',flush=True)
'''
            code=code.replace('OWNER',repr(str(log.with_suffix(log.suffix+'.owner.json')))).replace('ESCAPED',repr(str(escaped)))
            pid=os.fork()
            if pid==0:
                try:
                    os.setsid();owner=arm.local_ownership()
                    records=arm.run_owned([sys.executable,'-c',code],arm.BoundedLog(log),15,owner)
                    result.write_text(json.dumps({'status':'PASS','records':records,'reaped':owner.REAPED}))
                    os._exit(0)
                except BaseException:os._exit(99)
            status=os.waitpid(pid,0)[1];self.assertEqual(os.waitstatus_to_exitcode(status),0)
            child=json.loads(escaped.read_text());self.assertIsNone(remote.process(child['pid']))
            self.assertNotEqual(child['pgid'],json.loads(log.with_suffix(log.suffix+'.owner.json').read_text())['pgid'])
            text=log.read_text();self.assertNotIn('CPU_TEST_SECRET',text)
            self.assertLess(log.stat().st_size,arm.MAX_LOG_BYTES+1024)
            summary=json.loads(text.splitlines()[-1]);self.assertTrue(summary['truncated'])
            self.assertGreater(summary['processed_redacted_bytes'],arm.MAX_LOG_BYTES)
            self.assertTrue(any(r['pid']==child['pid'] for r in json.loads(result.read_text())['reaped']))
            cleanup=json.loads(log.with_suffix(log.suffix+'.cleanup.json').read_text())
            self.assertEqual(cleanup['remaining_owned_descendants'],[]);self.assertTrue(cleanup['leader_reserved_until_cleanup'])

    def test_remote_guardian_success_fork_survivor_is_adopted_killed_and_reaped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'glm53-kda-crossover-fork-success';(out/'fixture').mkdir(parents=True)
            runtime=root/'runtime';(runtime/'bin').mkdir(parents=True);escaped=out/'escaped.json'
            binary=runtime/'bin/sglang-python'
            binary.write_text('#!'+sys.executable+'\nimport json,os,signal,time\nfrom pathlib import Path\n'
                'pid=os.fork()\nif pid==0:\n os.setsid();signal.signal(signal.SIGTERM,signal.SIG_IGN)\n'
                ' row=Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()\n'
                ' Path('+repr(str(escaped))+').write_text(json.dumps({"pid":os.getpid(),"birth":int(row[19]),"pgid":os.getpgrp()}))\n'
                ' while True:time.sleep(1)\nwhile not Path('+repr(str(escaped))+').exists():time.sleep(.001)\nraise SystemExit(0)\n')
            binary.chmod(0o700);helper=out/'fixture/remote-helper.py';helper.write_text('CPU fake only\n')
            helper_sha=arm.sha(helper);plan=out/'fixture/plan.json';plan.write_text(json.dumps({'runtime':str(runtime),'remote_helper_sha256':helper_sha}))
            pid=os.fork()
            if pid==0:
                try:
                    os.setsid();remote.RUNTIME=str(runtime)
                    zero=dict(num_running_reqs=0,num_waiting_reqs=0,num_waiting_uncached_tokens=0,num_used_tokens=0,num_total_tokens=0,num_active_tokens=0,num_prealloc_ready_tokens=0)
                    remote.urllib.request.urlopen=lambda *a,**k:Response({'loads':[zero]})
                    code=remote.guard(NS(out=out,helper_sha=helper_sha,plan_sha=arm.sha(plan)))
                    os._exit(code)
                except BaseException:os._exit(99)
            self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid,0)[1]),0)
            child=json.loads(escaped.read_text());owner=json.loads((out/'fixture-owner.json').read_text())
            receipt=json.loads((out/'remote-result.json').read_text())
            self.assertNotEqual(child['pgid'],owner['pgid']);self.assertIsNone(remote.process(child['pid']))
            self.assertEqual(receipt['execution_status'],'COMPLETED');self.assertEqual(receipt['fixture_exit'],0)
            self.assertTrue(receipt['subreaper']);self.assertEqual(receipt['cleanup']['remaining_owned_descendants'],[])
            self.assertTrue(any(r['pid']==child['pid'] for r in receipt['reaped_owned_descendants']))
            self.assertEqual(remote.stop_owned(NS(out=out)),0)


if __name__=='__main__':unittest.main(verbosity=2)
