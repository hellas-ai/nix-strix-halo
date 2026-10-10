"""CPU-only actual parent→guardian→helper CLI bridge; fleet and tensor work mocked."""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
sys.dont_write_bytecode=True


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

HERE=Path(__file__).parent
arm=load(HERE/'parent-arm.py','transpose_draft_parent')
remote=load(HERE/'remote-guardian.py','transpose_draft_guardian')
helper=load(HERE.parent/'glm53-fp8-route-transpose-graph.py','transpose_draft_helper')
checks=load(HERE.parent/'test-glm53-fp8-route-transpose-graph.py','transpose_draft_adapter_checks')
zero=dict(num_running_reqs=0,num_waiting_reqs=0,num_waiting_uncached_tokens=0,num_used_tokens=0,
          num_total_tokens=0,num_active_tokens=0,num_prealloc_ready_tokens=0)


class Response:
    def __init__(self,value):self.value=value
    def read(self,*args):return json.dumps(self.value).encode()
    def __enter__(self):return self
    def __exit__(self,*args):pass


class Bridge(unittest.TestCase):
    def test_unsealed_source_parent_refuses_before_lock_or_fleet_work(self):
        self.assertIn('UNSEALED',arm.HELPER_SHA);self.assertIn('UNSEALED',arm.PLAN_SHA)
        with patch.object(arm,'lock_attested',side_effect=AssertionError('Lease must not be touched')) as lock,\
             patch.object(arm,'run',side_effect=AssertionError('No fleet operation')) as run,\
             patch.object(sys,'argv',['parent-arm.py','--campaign-lock-held','--label','codex-cpu-unsealed']):
            with self.assertRaises((OSError,AssertionError)):arm.main()
            lock.assert_not_called();run.assert_not_called()

    def bridge_case(self,mutate=False):
        remotes=[];launches=[]
        with tempfile.TemporaryDirectory() as tmp:
            g=Path(tmp);(g/'runs').mkdir();bundle=g/'CPU-ONLY-unsealed-source';plan=helper.prepare(bundle)
            if mutate:
                plan['program_ID_axes']['route']=[0,1]
                (bundle/'plan.json').write_text(json.dumps(plan)+'\n')
            shutil.copyfile(HERE/'parent-arm.py',bundle/'parent-arm.py')
            shutil.copyfile(HERE/'remote-guardian.py',bundle/'remote-guardian.py')
            files={p.name:arm.sha(p) for p in bundle.iterdir() if p.is_file()}
            helper_sha=arm.sha(bundle/'remote-helper.py');plan_sha=arm.sha(bundle/'plan.json')
            # Ephemeral CPU manifest, with patched draft pins/inventory; never
            # frozen in the campaign or submitted to any host.
            manifest=dict(schema='GLM53_FP8_ROUTE_TRANSPOSE_CAPTURED_EVENTS_BUNDLE_V1',status='FROZEN_CPU_PASS_GPU_NOT_RUN',
                runtime=helper.RUNTIME,helper_sha256=helper_sha,plan_sha256=plan_sha,files=files,no_live_actions=True)
            (bundle/'manifest.json').write_text(json.dumps(manifest))
            label='codex-cpu-transpose-cli-bridge';out=g/'runs'/label
            def response(request,*args,**kwargs):
                url=request.full_url if hasattr(request,'full_url') else request
                return Response({'choices':[{'message':{'content':'42'}}]}) if '/chat/completions' in url else Response({'loads':[zero]})
            def cpu_exec(binary,argv):
                # Called only in the guardian's owned CPU fork, after its
                # fsynced PID/birth exec gate and authoritative fake-zero gate.
                remote_out=Path(argv[argv.index('--out')+1]).parent
                owner=json.loads((remote_out/'fixture-owner.json').read_text())
                assert owner['pid']==os.getpid() and 'fsynced' in owner['gate']
                assert binary==helper.RUNTIME+'/bin/sglang-python'
                assert os.environ['PYTHONDONTWRITEBYTECODE']=='1'
                assert Path(argv[1])==remote_out/'fixture/remote-helper.py'
                assert helper.sha(Path(argv[1]))==helper_sha
                launch=checks.original_launch();source=checks.RecordingKernel()
                original=NS(_gfx1151_fp8_moe_gemv=source,scale_probe=checks.RecordingKernel())
                progress_source=helper.load(helper.ORIGIN/'native-v5-helper.py','transpose_bridge_progress')
                def correctness(torch,modules,report,progress,output):
                    report.update(checks.evidence())
                    for module in modules:
                        for k in (128,512,4096):
                            launch(module,object(),checks.Tensor((2,128,k)),object(),checks.Tensor((2,k//128),(k//64,2)),object(),checks.Tensor((2,2)),object(),2)
                        for m in (1,2,4,8):
                            launch(module,object(),checks.Tensor((64,1024,4096)),object(),checks.Tensor((m,32),(64,2)),object(),checks.Tensor((m,8)),object(),8)
                    return launch
                native=NS(atom=None,Progress=progress_source.Progress,initialize=lambda torch:'gfx1151',check_memory=lambda torch:{},
                    load=lambda *args:original,correctness=correctness)
                graph=NS(atom=None,graph_timings=lambda *a,**k:None,error_receipt=lambda error:dict(status='ERROR'),
                         Unsupported=type('Unsupported',(Exception,),{}))
                torch=NS(manual_seed=lambda seed:None,cuda=NS(is_initialized=lambda:False))
                real_load=helper.load
                def run_load(path,name):
                    return graph if name=='transpose_graph_run' else native if name=='transpose_native_run' else real_load(path,name)
                try:
                    with patch.object(sys,'argv',argv[1:]),patch.object(helper,'load',side_effect=run_load),\
                         patch.object(helper,'direct_checks'),patch.object(helper,'gate_up_checks'),patch.dict(sys.modules,torch=torch),\
                         patch.object(helper.faulthandler,'dump_traceback_later'),patch.object(helper.faulthandler,'cancel_dump_traceback_later'):
                        # Actual helper.main→run constructs the lanes and
                        # dispatches through actual reused native launch.
                        code=helper.main()
                    data=json.loads((remote_out/'gpu.json').read_text())
                    helper.atom(remote_out/'gpu.json',dict(status='CPU_CLI_CONTRACT_ONLY_NO_GPU',GPU_run=False,
                        dispatched=data['actual_dispatches'],numerical_evidence='FAKE CPU comparison rows; not native qualification'))
                    os._exit(code)
                except BaseException as error:
                    helper.fresh_json(remote_out/'cpu-helper-rejection.json',dict(error_type=type(error).__name__,GPU_run=False))
                    os._exit(23)
            def fleet(argv,log,timeout,allow_nonzero=False,record_mode=None):
                log.write_text('CPU-only fleet stub\n')
                if record_mode=='snapshot':
                    rank=int(log.stem[-1]);return [dict(pid=100+rank,birth=200+rank,boot=(str(rank)*8+'-'+str(rank)*4+'-'+str(rank)*4+'-'+str(rank)*4+'-'+str(rank)*12),
                        dropins=[dict(path='/run/systemd/system/glm53-serve.service.d/50-path.conf',sha256='004b712a80eaee4b45ea92e07ad6a7e441444599faaf87c11ffd02db99ae009a')])]
                command=shlex.split(argv[-1]) if argv[0]=='ssh' else []
                if log.name=='remote-mkdir.log':
                    path=Path(command[-1]);assert path.parent==Path('/tmp') and not path.exists();path.mkdir(mode=0o700);remotes.append(path)
                elif log.name=='copy-fixture.log':shutil.copytree(Path(argv[-2]),Path(argv[-1].split(':',1)[1]))
                elif log.name=='copy-guardian.log':shutil.copyfile(Path(argv[-2]),Path(argv[-1].split(':',1)[1]))
                elif log.name=='remote-guardian-hash.log':self.assertEqual(arm.sha(remotes[-1]/'remote-guardian.py'),arm.sha(HERE/'remote-guardian.py'))
                elif log.name=='remote-launch.log':
                    launches.append(command);pid=os.fork()
                    if pid==0:
                        try:
                            os.setsid()
                            with patch.object(sys,'argv',command[1:]),patch.object(remote,'launch',side_effect=remote.guard),\
                                 patch.object(remote.urllib.request,'urlopen',side_effect=response),patch.object(remote.os,'execv',side_effect=cpu_exec):
                                code=remote.main()
                            os._exit(code)
                        except BaseException:os._exit(99)
                    return os.waitstatus_to_exitcode(os.waitpid(pid,0)[1])
                elif log.name=='remote-cleanup.log':
                    with contextlib.redirect_stdout(io.StringIO()):return remote.stop_owned(NS(out=remotes[-1]))
                elif log.name=='copy-evidence.log':shutil.copytree(remotes[-1],out/'remote-evidence')
                return 0
            try:
                with patch.object(arm,'G',g),patch.object(arm,'BUNDLE',bundle),patch.object(arm,'HELPER_SHA',helper_sha),patch.object(arm,'PLAN_SHA',plan_sha),\
                     patch.object(arm,'FROZEN_FILES',set(files)),patch.object(arm,'lock_attested',return_value={'CPU_FAKE_EX_ONLY':True}),\
                     patch.object(arm,'run',side_effect=fleet),patch.object(arm.urllib.request,'urlopen',side_effect=response),\
                     patch.object(sys,'argv',['parent-arm.py','--campaign-lock-held','--label',label]),contextlib.redirect_stdout(io.StringIO()):
                    code=arm.main()
                self.assertEqual(code,23 if mutate else 0)
                self.assertEqual(len(launches),1)
                self.assertEqual(launches[0][launches[0].index('--helper-sha')+1],helper_sha)
                self.assertEqual(launches[0][launches[0].index('--plan-sha')+1],plan_sha)
                self.assertTrue(Path(launches[0][launches[0].index('--out')+1]).name.startswith('glm53-fp8-scale-'))
                parent=json.loads((out/'parent-result.json').read_text());self.assertEqual(parent['failures'],[])
                self.assertTrue(all(parent['checks'].values()))
                result=json.loads((out/'remote-result.json').read_text());self.assertEqual(result['cleanup']['remaining_owned_descendants'],[])
                self.assertEqual(result['cleanup']['status'],'PASS')
                if mutate:
                    self.assertFalse((out/'gpu.json').exists());self.assertTrue((out/'remote-evidence/cpu-helper-rejection.json').is_file())
                else:
                    data=json.loads((out/'gpu.json').read_text());self.assertEqual(data['status'],'CPU_CLI_CONTRACT_ONLY_NO_GPU');self.assertFalse(data['GPU_run'])
                    full=[r for r in data['dispatched'][1] if r['n']==1024]
                    self.assertEqual({r['routes'] for r in full},{8,16,32,64})
                    self.assertTrue(all(r['BLOCK_N']==2 and r['route_axis']==0 and r['N_axis']==1 and r['KG']==16 and r['compiled_shared_bytes']==128 and r['dispatched_grid']==[r['routes'],512] and r['caller_grid']==[512,r['routes']] for r in full))
            finally:
                for path in remotes:shutil.rmtree(path)

    def test_actual_parent_guardian_helper_CLI_exec_contract_selects_actual_transposed_grid(self):self.bridge_case(False)
    def test_changed_axis_plan_is_rejected_by_actual_helper_and_cleanup_health_remain_attempted(self):self.bridge_case(True)

    def test_namespace_rejection_does_not_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('glm53-fp8-kg-old-rejected','glm53-fp8-transpose-unsupported','unrelated'):
                out=Path(tmp)/name;out.mkdir()
                with patch.object(sys,'argv',['remote-guardian.py','launch','--out',str(out),'--helper-sha','cpu','--plan-sha','cpu']),\
                     patch.object(remote,'launch',side_effect=AssertionError('Rejected namespace launched')) as launch:
                    with self.assertRaises(AssertionError):remote.main()
                    launch.assert_not_called()


if __name__=='__main__':unittest.main(verbosity=2)
