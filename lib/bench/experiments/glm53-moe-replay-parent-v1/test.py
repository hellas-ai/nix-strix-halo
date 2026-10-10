#!/usr/bin/env python3
"""Focused source/CPU guards; temporary synthetic rows are never live receipts."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


P=load(HERE/'parent.py','parent_test')


class Tests(unittest.TestCase):
    def test_unbound_refuses_before_owned_or_native(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            args=NS(plan=P.COMPONENT.with_name('plan-unbound.json'),plan_sha256=P.sha(P.COMPONENT.with_name('plan-unbound.json')),label='codex-cpu-unbound',campaign_lock_held=True)
            original_load=P.load;loads=[]
            def guarded(path,name):
                loads.append(str(path));assert path!=P.OPS;return original_load(path,name)
            with patch.object(P,'G',root),patch.object(P,'load',guarded):
                with self.assertRaisesRegex(AssertionError,'UNBOUND_capture_plan'):P.execute(args)
                args.plan=None
                with self.assertRaisesRegex(AssertionError,'UNBOUND_PARENT_INPUT_OUTPUT'):P.execute(args)
            self.assertFalse((root/'runs').exists());self.assertNotIn(str(P.OPS),loads)
            self.assertFalse(any(n=='torch' or n=='triton' for n in sys.modules))

    def test_guardian_exact_functions_and_real_cli(self):
        old=ast.parse(P.OPS.with_name('remote-guardian.py').read_text());new=ast.parse((HERE/'remote-guardian.py').read_text())
        changed={'RUNTIME','FIXTURE_SECONDS','GUARDIAN_BOUND_SECONDS','LAUNCH_WAIT_SECONDS'}
        def normal(tree):
            return [ast.dump(n,include_attributes=False) for n in tree.body if not(isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in changed)]
        self.assertEqual(normal(old),normal(new))
        G=load(HERE/'remote-guardian.py','guardian_cpu')
        self.assertEqual((G.FIXTURE_SECONDS,G.GUARDIAN_BOUND_SECONDS,G.LAUNCH_WAIT_SECONDS),(450,480,485))
        with tempfile.TemporaryDirectory(prefix='glm53-fp8-scale-cpu-') as directory:
            args=['guardian','launch','--out',directory,'--helper-sha','a'*64,'--plan-sha','b'*64]
            with patch.object(sys,'argv',args),patch.object(G,'launch',return_value=0) as launch:
                self.assertEqual(G.main(),0);self.assertEqual(launch.call_args.args[0].out,Path(directory))
            bad=Path(directory)/'wrong-namespace';bad.mkdir();args[3]=str(bad)
            with patch.object(sys,'argv',args),patch.object(G,'launch') as launch:
                with self.assertRaises(AssertionError):G.main()
                launch.assert_not_called()

    def test_adapter_actual_component_unbound_before_native(self):
        H=load(HERE/'remote-helper.py','helper_cpu')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);plan=P.COMPONENT.with_name('plan-unbound.json')
            wrapper=dict(schema='GLM53_MOE_REPLAY_GUARDIAN_PLAN_V1',runtime=P.RUNTIME,remote_helper_sha256=P.sha(HERE/'remote-helper.py'),component_source=P.ref(P.COMPONENT),component_plan=P.ref(plan),rank=0,mode='baseline',input_id='unbound-cpu-only')
            path=root/'wrapper.json';P.write(path,wrapper)
            with self.assertRaisesRegex(AssertionError,'UNBOUND_capture_plan'):H.run(NS(plan=path,out=root/'gpu.json'))
            self.assertFalse((root/'gpu.json').exists());self.assertFalse((root/'native-output').exists())
            wrapper['component_source']['sha256']='0'*64;path.write_text(json.dumps(wrapper))
            with self.assertRaises(AssertionError):H.run(NS(plan=path,out=root/'gpu.json'))

    def test_actual_parent_abort_before_candidate_and_final_health(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'run';plan_path=root/'plan.json';plan_path.write_text('{}')
            state={'pid':1,'birth':2,'boot':'00000000-0000-4000-8000-000000000000','dropins':[]}
            snapshot={h:state for h in P.RANK_HOST.values()};calls=[]
            def chat(path):path.write_text(json.dumps({'choices':[{'message':{'content':'42'},'finish_reason':'stop'}]}))
            ops=NS(lock_attested=lambda:{'cpu_only_mock':True},local_ownership=lambda:NS(process=lambda pid:dict(pid=pid,birth=1)),
                idle=lambda p:None,wait_idle=lambda p:None,snapshot=lambda o,n:(calls.append(n) or snapshot),chat42=chat)
            def bad_lane(ops,out,plan,input_id,rank,mode):
                calls.append((mode,rank));raise AssertionError('CPU_CONTROL_BASELINE_FAILURE')
            handlers={s:signal.getsignal(s) for s in (signal.SIGTERM,signal.SIGINT)}
            try:
                with patch.object(P,'bound',return_value=(NS(),{}, {'input_id':'cpu'},out)),patch.object(P,'load',return_value=ops),patch.object(P,'lane',side_effect=bad_lane),patch.object(P,'aggregate',return_value=True):
                    self.assertEqual(P.execute(NS(campaign_lock_held=True,plan=plan_path)),1)
            finally:
                for s,h in handlers.items():signal.signal(s,h)
            self.assertEqual([c for c in calls if isinstance(c,tuple)],[('baseline',0)])
            self.assertFalse((out/'all-rank-baseline.json').exists());self.assertFalse((out/'candidate-plan.json').exists())
            result=json.loads((out/'parent-result.json').read_text())
            self.assertFalse(result['checks']['all_four_baselines']);self.assertTrue(result['checks']['exact42_stop'])
            self.assertIn('after-chat',calls)

    def test_raw_timing_domains_and_complete_case_gate(self):
        keys=[[c,s,l] for c in ('a','b','c','d') for s in range(4) for l in (3,24,44)]
        raw=b'\x80\x3f';digest=hashlib.sha256(raw).hexdigest()
        equality=dict(bitwise_equal=True,mismatched_elements=0,nonfinite_elements=0,first_differences=[],captured_sha256=digest,actual_sha256=digest)
        prepared=dict(input_id='CPU_ONLY',packets=[[dict(key=k,fields={'baseline_gate_up':{'raw':raw}}) for k in keys] for _ in range(4)])
        report=dict(schema='GLM53_MOE_CAPTURED_ROUTE_AXIS_REPLAY_V1',status='PASS_EAGER_CAPTURED_ROUTE_AXIS_COMPONENT',rank=0,input_id='CPU_ONLY',torch_peak_allocated_bytes=10,
            packets=[dict(key=k,**equality) for k in keys],candidate_packets=[dict(key=k,**equality) for k in keys],timings=[])
        for k in keys:
            for condition in ('warm','flush256MiB'):
                samples=[dict(label='ABBA'[i%4],quartet=i//4,order=i%4,microseconds=0.,**equality) for i in range(32)]
                controls=[dict(kind='AA',pair=i,samples=[dict(label='A',microseconds=0.,**equality) for _ in range(2)]) for i in range(4)]
                controls += [dict(kind='empty',pair=i,samples=[dict(label='empty',microseconds=0.)]) for i in range(4)]
                report['timings'].append(dict(key=k,condition=condition,samples=samples,controls=controls))
        plan=dict(device_working_bytes_limit=2147483648,timing=dict(conditions=['warm','flush256MiB']))
        P.validate_candidate(report,0,prepared,plan)
        for mutate in (lambda r:r['candidate_packets'].pop(),lambda r:r['timings'][0]['samples'].pop(),lambda r:r['timings'][0]['samples'][0].update(label='B'),lambda r:r['timings'][0]['samples'][0].update(microseconds=float('nan')),lambda r:r['timings'][0]['controls'].pop(),lambda r:r['packets'][0].update(nonfinite_elements=1)):
            bad=copy.deepcopy(report);mutate(bad)
            with self.assertRaises(AssertionError):P.validate_candidate(bad,0,prepared,plan)

    def test_nested_cleanup_ledger_and_actual_scan(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ('baseline-rank-0','candidate-rank-0'):
                d=root/name;d.mkdir();P.write(d/'launch.log.owner.json',{'cpu_fixture':True})
                P.write(d/'launch.log.cleanup.json',dict(status='PASS',remaining_owned_descendants=[]))
            owner=NS(scan=lambda leader,known:{},cleanup=lambda leader,known:None)
            ops=NS(local_ownership=lambda:owner)
            self.assertTrue(P.aggregate(ops,root));result=json.loads((root/'aggregate-cleanup.json').read_text())
            self.assertEqual(result['owner_count'],2);self.assertEqual(result['cleanup_count'],2)
            (root/'aggregate-cleanup.json').unlink();(root/'candidate-rank-0/launch.log.cleanup.json').unlink()
            self.assertFalse(P.aggregate(ops,root));result=json.loads((root/'aggregate-cleanup.json').read_text())
            self.assertFalse(result['ledger_bijection'])


if __name__=='__main__':unittest.main()
