#!/usr/bin/env python3
"""Focused source reuse, unbound refusal and actual setup-prefix CPU controls."""
import ast
import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import sys

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


P=load('prefill_parent_tested',HERE/'parent.py')
S=load('prefill_supervisor_tested',HERE/'supervisor.py')
ORIGINAL_PARENT=G/'codex/omp-static-graph-fixture-v2/parent-arm.py'
ORIGINAL_OUTER=G/'codex/omp-static-graph-supervisor-v2.py'


def function(path,name):
    matches=[n for n in ast.walk(ast.parse(path.read_bytes())) if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(matches)==1
    return matches[0]


def same(a,b):
    return ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)


class Controls(unittest.TestCase):
    def test_unbound_before_lock_or_owned_work(self):
        p=P.local_plan()
        self.assertTrue(p['binding_pending'])
        self.assertEqual(p['root_bindings'],dict.fromkeys(('runtime','serve','scope_attestation','scope_sha256')))
        with patch.object(P,'module',side_effect=AssertionError('no lock/dependency load')):
            with self.assertRaisesRegex(AssertionError,'PREFILL_ROOT_SCOPE_UNBOUND'):
                P.execute(NS(label=P.LABEL,adaptive='0'))
        def need(ok,code):
            if not ok:raise ValueError(code)
        with patch.object(S.os,'open',side_effect=AssertionError('no lease open')):
            with self.assertRaisesRegex(ValueError,'PREFILL_ROOT_PARENT_PIN_UNBOUND'):
                S.run(NS(need=need))
        helper=load('prefill_source_helper',P.MEASURE)
        with patch.object(P,'RUNTIME',helper.NSR2),patch.object(P,'SERVE',helper.PRODUCTION_SERVE):
            env=P.candidate_env('0')
            self.assertEqual(env['SGLANG_ENABLE_METRICS_DEVICE_TIMER'],'1')
            self.assertEqual(env['SPT_NOENV'],'1')
            self.assertEqual(env['GLM_MAX_TOTAL_TOKENS'],'131072')
            self.assertEqual(env['GLM_MEMORY_FRACTION'],'0.75')
            self.assertEqual(set(k for k in env if k.startswith('SGLANG_')),{'SGLANG_ENABLE_METRICS_DEVICE_TIMER'})
            self.assertTrue(all(flag in env['GLM_EXTRA_ARGS'].split() for flag in helper.FLAGS))
            self.assertIn('--prefill-decode-interval 0',env['GLM_EXTRA_ARGS'])
            self.assertNotIn('GLM_PM4',env)  # y217 selects its own original bootstrap/default.
            argv=P.launch_argv(Path('/source-only'),env)
            self.assertIn('SGLANG_ENABLE_METRICS_DEVICE_TIMER=1',argv)
            self.assertIn('SPT_NOENV=1',argv)

    def test_actual_scheduler_title_proc_environment(self):
        runtime=Path('/nix/store/nsr2b0ff9ddc2zsgkgj0pyrf8i4jmz68-sglang-rocm-gfx1151-0.5.20')
        scheduler=runtime/'lib/python3.13/site-packages/sglang/srt/managers/scheduler.py'
        statements=[n for n in ast.walk(ast.parse(scheduler.read_bytes())) if isinstance(n,ast.Expr)
                    and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='setproctitle.setproctitle']
        self.assertEqual(len(statements),1)
        statement=ast.unparse(statements[0])
        old_parent=G/'codex/prefill-current-nsr2-source-v1/parent.py'
        self.assertEqual(P.sha(old_parent),'ebfb7c241a1226687b6dada9178858e554b574066446105cd730a501e9437591')
        title_site='/nix/store/vmx4r7fhxxffw7iixr85s13rvvh1zabs-python3.13-setproctitle-1.3.7/lib/python3.13/site-packages'
        py='/nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15/bin/python3.13'
        with tempfile.TemporaryDirectory() as prom:
            expected={'GLM_RUNTIME':str(runtime),'SGLANG_ENABLE_METRICS_DEVICE_TIMER':'1','SPT_NOENV':'1'}
            # Restricted child environment contains only these controlled values.
            # The real installed C extension changes only this harmless child.
            code='''import sys,os,json,importlib.util
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0, TITLE_SITE)
import setproctitle
before=Path('/proc/self/environ').read_bytes()
prefix=' TP0'
STATEMENT
after=Path('/proc/self/environ').read_bytes()
protected=os.environ.get('SPT_NOENV')=='1'
spec=importlib.util.spec_from_file_location('actual_source_guard', PARENT if protected else OLD_PARENT)
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
expected=EXPECTED
if not protected:expected.pop('SPT_NOENV')
def matches(raw,key,value):return (key+'='+value).encode() in raw.split(b'\\0')
try:
 p.selected_environment(after,expected);guard='PASS'
except AssertionError as error:
 guard=str(error)
print(json.dumps(dict(before_fixed=all(matches(before,k,v) for k,v in expected.items() if k!='SPT_NOENV'),
 python_fixed=all(os.environ.get(k)==v for k,v in expected.items() if k!='SPT_NOENV'),
 proc_fixed=all(matches(after,k,v) for k,v in expected.items() if k!='SPT_NOENV'),
 guard=guard,title=Path('/proc/self/cmdline').read_bytes().split(b'\\0')[0].decode(),
 torch_or_triton_loaded='torch' in sys.modules or 'triton' in sys.modules)))
'''.replace('TITLE_SITE',repr(title_site)).replace('STATEMENT',statement).replace('OLD_PARENT',repr(str(old_parent))).replace('PARENT',repr(str(HERE/'parent.py'))).replace('EXPECTED',repr(expected))
            results=[]
            for protect in (False,True):
                env={'GLM_RUNTIME':str(runtime),'SGLANG_ENABLE_METRICS_DEVICE_TIMER':'1',
                     'PROMETHEUS_MULTIPROC_DIR':prom}
                if protect:env['SPT_NOENV']='1'
                r=subprocess.run([py,'-B','-S','-c',code],env=env,text=True,capture_output=True,timeout=15,check=True)
                results.append(json.loads(r.stdout))
            bad,good=results
            self.assertTrue(all(r['before_fixed'] and r['python_fixed'] for r in results))
            self.assertFalse(bad['proc_fixed']);self.assertEqual(bad['guard'],'FIXED_METRIC_ENVIRONMENT')
            self.assertTrue(good['proc_fixed']);self.assertEqual(good['guard'],'PASS')
            self.assertTrue(all(r['title']=='sglang::scheduler_TP0' and not r['torch_or_triton_loaded'] for r in results))
            global TITLE_REPRODUCTION
            TITLE_REPRODUCTION=results

    def test_original_restoration_and_outer_cleanup_ast(self):
        self.assertEqual(P.sha(ORIGINAL_PARENT),'0f8e5ebaf6c7a2ca33287a909f744fc764fc5bd8487e6fea6b172218a6e2398c')
        self.assertEqual(P.sha(ORIGINAL_OUTER),'5086976ff77f2c30d4f04b32b026ff1a443b50087b113f4c5c2ccff2c2d9579f')
        for name in ('sha','module','launch_argv','run','snapshot','chat42','interrupted'):
            self.assertTrue(same(function(ORIGINAL_PARENT,name),function(HERE/'parent.py',name)),name)
        old=function(ORIGINAL_PARENT,'execute')
        new=function(HERE/'parent.py','execute')
        old_final=copy.deepcopy(next(n for n in old.body if isinstance(n,ast.Try)).finalbody)
        # Sole removed original finally branch is historical DECODE journal harvest.
        removed=[n for n in old_final if isinstance(n,ast.If) and 'graph_start' in ast.dump(n.test)]
        self.assertEqual(len(removed),1)
        old_final.remove(removed[0])
        new_final=copy.deepcopy(next(n for n in new.body if isinstance(n,ast.Try)).finalbody)
        for n in ast.walk(ast.Module(new_final,type_ignores=[])):
            if isinstance(n,ast.Call):n.keywords=[k for k in n.keywords if k.arg!='measurement_scope']
        self.assertTrue(same(ast.Module(old_final,type_ignores=[]),ast.Module(new_final,type_ignores=[])))
        old_outer=function(ORIGINAL_OUTER,'run')
        new_outer=function(HERE/'supervisor.py','run')
        self.assertTrue(same(function(ORIGINAL_OUTER,'helper'),function(HERE/'supervisor.py','helper')))
        self.assertTrue(same(ast.Module(next(n for n in old_outer.body if isinstance(n,ast.Try) and n.finalbody).finalbody,type_ignores=[]),
                             ast.Module(next(n for n in new_outer.body if isinstance(n,ast.Try) and n.finalbody).finalbody,type_ignores=[])))
        self.assertNotIn('graph-window', (HERE/'parent.py').read_text())
        self.assertNotIn('harvest(', (HERE/'parent.py').read_text())

    def test_actual_setup_prefix_and_bound_helper(self):
        node=copy.deepcopy(function(HERE/'parent.py','execute'))
        stop=next(i for i,n in enumerate(node.body) if isinstance(n,ast.FunctionDef) and n.name=='run')
        node.body=node.body[:stop]
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'runs').mkdir()
            helper=load('prefill_test_helper',P.MEASURE)
            original_module=P.module
            def module(name,path):
                if name=='adaptive_session_lock':
                    return NS(lock_attested=lambda:dict(scope='CPU fake inherited descriptor'),idle=lambda *_:None)
                return original_module(name,path)
            with patch.object(P,'G',root),patch.object(P,'RUNTIME',helper.NSR2),patch.object(P,'SERVE',helper.PRODUCTION_SERVE),\
                 patch.object(P,'STAGE','/source-only-unbound-native-proof'),patch.object(P,'STAGE_SHA','0'*64),\
                 patch.object(P,'binding',lambda:None),patch.object(P,'module',module):
                ns=dict(P.__dict__)
                exec(compile(ast.Module([node],type_ignores=[]),'actual-prefill-execute-setup-prefix','exec'),ns)
                ns['execute'](NS(label=P.LABEL,adaptive='0'))
                src=root/'runs'/P.LABEL/'src'
                copied=load('prefill_actual_copied_helper',src/'measure.py')
                self.assertEqual(copied.RUNTIME,helper.NSR2)
                self.assertEqual(copied.LABEL,P.LABEL)
                self.assertEqual(copied.plan()['bindings']['STAGE'],'/source-only-unbound-native-proof')
                self.assertEqual(P.sha(src/'source-plan.json'),P.SOURCE_PLAN_SHA)
                before=ast.parse(P.MEASURE.read_bytes());after=ast.parse((src/'measure.py').read_bytes())
                funcs=lambda t:{n.name:ast.dump(n,include_attributes=False) for n in t.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
                self.assertEqual(funcs(before),funcs(after))
                code=P.identity_code(src/'not-executed-identity.json',0)
                ast.parse(code)
                self.assertIn('NO_INHERITED_SHARED_PROMETHEUS_DIRECTORY',code)
                self.assertEqual(code.count('identity_query('),2)  # definition and one invocation
                self.assertFalse((src/'not-executed-identity.json').exists())


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    print(json.dumps(dict(status='PASS_SOURCE_CPU_ONLY' if result.wasSuccessful() else 'FAIL',groups=result.testsRun,
        source_pins={n:P.sha(HERE/n) for n in ('parent.py','supervisor.py','test.py')},
        original_parent_sha256=P.sha(ORIGINAL_PARENT),original_outer_sha256=P.sha(ORIGINAL_OUTER),
        actual_setup_prefix_exercised=True,
        actual_CPU_setproctitle_reproduction=globals().get('TITLE_REPRODUCTION'),
        CPU_setproctitle_extension_loaded=True,
        lease_http_GPU_native_model_or_service_actions=False),sort_keys=True))
    raise SystemExit(not result.wasSuccessful())
