#!/usr/bin/env python3
"""New outer and finite aggregate checks; all synthetic files are CPU controls."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


S=load(HERE/'supervisor.py','supervisor_cpu')
P=load(HERE/'parent.py','parent_cpu_v2')


class Tests(unittest.TestCase):
    def test_default_and_unbound_before_lease(self):
        args=NS(plan=None,plan_sha256=None,label=None)
        outer=S.supervisor(args);h=outer.helper()
        with patch.object(outer.os,'open',side_effect=AssertionError('CPU_CONTROL_NO_LEASE')):
            plan=outer.plan(h)
            self.assertEqual(plan['status'],'LOCAL_UNBOUND_PLAN_ONLY');self.assertIsNone(plan['out'])
            self.assertIsNone(plan['original_plan']);self.assertEqual(plan['lanes'],[])
            with self.assertRaisesRegex(AssertionError,'UNBOUND_PARENT_INPUT_OUTPUT'):outer.run(h)
        args=NS(plan=P.COMPONENT.with_name('plan-unbound.json'),plan_sha256=P.sha(P.COMPONENT.with_name('plan-unbound.json')),label='codex-cpu-source-unbound')
        outer=S.supervisor(args)
        with patch.object(outer.os,'open',side_effect=AssertionError('CPU_CONTROL_NO_LEASE')):
            with self.assertRaisesRegex(AssertionError,'UNBOUND_capture_plan'):outer.run(h)
        args.plan_sha256='0'*64;outer=S.supervisor(args)
        with self.assertRaisesRegex(AssertionError,'BOUND_PLAN_HASH'):outer.run(h)
        self.assertFalse(any(n=='torch' or n=='triton' for n in sys.modules))

    def test_explicit_argv_and_reused_owned_ex_lifecycle(self):
        args=NS(plan=Path('/absolute/cpu-control-plan.json'),plan_sha256='1'*64,label='codex-cpu-component')
        outer=S.supervisor(args)
        expected=[outer.PYTHON,'-B',str(S.PARENT),'--run','--campaign-lock-held','--plan',str(args.plan),'--plan-sha256',args.plan_sha256,'--label',args.label]
        self.assertEqual(outer.argv('component',args.label),expected)
        source=outer.reused_run_source
        for unchanged in ("os.open(lock, os.O_RDWR | os.O_NOFOLLOW)","h.fcntl.flock(fd, h.fcntl.LOCK_EX | h.fcntl.LOCK_NB)","inherited_fds=(fd,)","closing.close()","S.aggregate_cleanup(O)","os.close(fd)"):
            self.assertIn(unchanged,source)
        tree=ast.parse(source)
        self.assertEqual(len([n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='Owned']),1)
        self.assertLess(source.index("controller-owner.json"),source.index('child = S.Owned'))
        self.assertLess(source.index('S.aggregate_cleanup(O)'),source.index('os.close(fd)',source.index('S.aggregate_cleanup(O)')))
        self.assertIn('ACTUAL_REPLAY_PARENT_IDENTITY',source)
        self.assertIn('all_four_baselines',source);self.assertIn('all_four_candidates',source)
        self.assertEqual(outer.SECONDS,10165)

    def test_complete_envelope_from_actual_timeout_calls(self):
        value=S.envelope()
        tree=ast.parse((HERE/'parent.py').read_text());functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        # Inspect real lane call arguments, not a second hand-ordered command list.
        seconds=[]
        for call in ast.walk(functions['lane']):
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='ssh':
                seconds.append(call.args[2].value)
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='run' and isinstance(call.args[2],ast.Constant):
                seconds.append(call.args[2].value)
        self.assertEqual(sorted(seconds),sorted(value['lane_owned_commands'].values()))
        self.assertEqual(len(seconds),7)
        self.assertEqual(value['owned_command_count'],132)
        self.assertEqual(value['all_primary_seconds'],6364)
        self.assertEqual(value['primary_and_command_cleanup_seconds'],8872)
        self.assertEqual(value['declared_finite_subtotal_seconds'],8920)
        self.assertEqual(value['headroom_seconds'],1280)
        self.assertEqual(value['owned_parent_deadline_seconds']+value['outer_cleanup_reserved_seconds'],10200)
        self.assertFalse(value['old_6600_sufficient'])

    def test_one_aggregate_call_covers_actual_all_owned_set(self):
        rows={10:dict(pid=10,birth=100),11:dict(pid=11,birth=101)};calls=[];scans=[]
        def scan(leader,known):
            scans.append(leader)
            if len(scans)==1:known.update({pid:r['birth'] for pid,r in rows.items()});return rows
            return {}
        def cleanup(leader,known):
            calls.append((leader,known.copy()));return dict(status='PASS',remaining_owned_descendants=[],leader_reserved_until_cleanup=True)
        ops=NS(local_ownership=lambda:NS(scan=scan,cleanup=cleanup))
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder);self.assertTrue(P.aggregate(ops,out));result=json.loads((out/'aggregate-cleanup.json').read_text())
            self.assertEqual(calls,[(10,{10:100,11:101})]);self.assertEqual(scans,[0,0])
            self.assertEqual(result['attempts'][0]['anchor_reservation_claim'],'NOT_ASSERTED')
            self.assertNotIn('leader_reserved_until_cleanup',result['attempts'][0]['receipt'])


if __name__=='__main__':unittest.main()
