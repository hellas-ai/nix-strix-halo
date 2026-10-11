#!/usr/bin/env python3
"""Focused source/setup checks; no live calls, lease, Torch or GPU imports."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent


def module():
    spec=importlib.util.spec_from_file_location('focused_parent_test',HERE/'parent.py')
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


class Guards(unittest.TestCase):
    def test_unbound_before_operations(self):
        p=module();plan=p.local_plan()
        self.assertTrue(plan['binding_pending']);self.assertFalse(plan['lease_network_model_service_actions'])
        with patch.object(p,'RUNTIME',None),patch.object(p,'load',side_effect=AssertionError('MUST_NOT_LOAD_LIVE_PATH')):
            with self.assertRaisesRegex(AssertionError,'FOCUSED_BUILD_STAGE_READER_NAMESPACE_UNBOUND'):
                p.arm(p.LABEL)
        with patch.object(p,'PLAN_SHA','0'*64):
            with self.assertRaises(AssertionError):p.source_plan()

    def test_actual_assembled_setup_and_environment(self):
        p=module();plan=p.source_plan()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'runs').mkdir()
            reader=root/'reader.py';reader.write_text('# CPU setup asset only\n')
            stage=root/'stage.json';stage.write_text('{}\n')
            build=root/'build.json';build.write_text('{}\n')
            values=dict(G=root,RUNTIME=plan['source_package'].split('/lib/')[0],
                SERVE='/nix/store/i0dwk6x0lpyiw9qfkclqw9scz004ph16-glm53-serve',
                SERVE_BIN_SHA='e432fdbddbaabb007328b3ec02e795d82c9914296ff7ff475472a012bd0e7d18',
                READER=str(reader),READER_SHA=p.sha(reader),STAGE=str(stage),STAGE_SHA=p.sha(stage),
                BUILD=str(build),BUILD_SHA=p.sha(build),CAPTURE_ROOT=str(root/'runs'/p.LABEL/'raw-capture'))
            with patch.multiple(p,**values),patch.object(p,'local_contract',return_value=plan):
                actual=p.arm(p.LABEL)
                body=ast.parse(actual.focused_execute_source).body[0]
                setup=[]
                for node in body.body:
                    if isinstance(node,ast.FunctionDef):break
                    setup.append(node)
                # Run the actual assembled setup statements. Only inherited-lock
                # attestation is stubbed; original helper.plan/source copies run.
                original=actual.module
                def scoped_module(name,path):
                    if name=='adaptive_session_lock':
                        return SimpleNamespace(lock_attested=lambda:dict(CPU_ONLY=True),idle=lambda *_:None)
                    return original(name,path)
                namespace=dict(actual.__dict__,args=SimpleNamespace(label=p.LABEL,adaptive='0'))
                namespace['module']=scoped_module
                exec(compile(ast.fix_missing_locations(ast.Module(body=setup,type_ignores=[])),
                    '<actual-focused-setup-prefix>','exec'),namespace)
                out=root/'runs'/p.LABEL
                capture=json.loads((out/'capture-plan.json').read_bytes())
                self.assertEqual(capture['capture_root'],values['CAPTURE_ROOT'])
                self.assertEqual(capture['applied_source_sha256'],plan['applied_source_sha256'])
                expected=json.loads((out/'expected-env.json').read_bytes())
                self.assertEqual(expected[p.ENV],str(out/'capture-plan.json'))
                self.assertNotIn('SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN',expected)
                self.assertNotIn('SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN',expected)
                self.assertEqual(expected['SGLANG_GLM53_FORCE_DECODE_REFERENCE'],'1')
                helper=namespace['helper'];self.assertEqual(helper.plan()['sealed_ids_sha256'],plan['sealed_output_ids_sha256'])
                # Compare the actual reused lifecycle AST after removing only the
                # one new independent-before-request identity call.
                revised=copy.deepcopy(body)
                for node in ast.walk(revised):
                    for field in ('body','orelse','finalbody'):
                        rows=getattr(node,field,None)
                        if isinstance(rows,list):
                            setattr(node,field,[r for r in rows if not (isinstance(r,ast.Expr)
                              and isinstance(r.value,ast.Call) and isinstance(r.value.func,ast.Name)
                              and r.value.func.id=='before_capture')])
                original_body=ast.parse(actual.capture_execute_source).body[0]
                self.assertEqual(ast.dump(revised),ast.dump(original_body))

    def test_expected_identities_and_absence(self):
        p=module();expected={'GLM_RUNTIME':'/nix/store/example',p.ENV:'/fresh/plan.json',
            'SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN':None,'SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN':None}
        raw=b'GLM_RUNTIME=/nix/store/example\0SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN=/fresh/plan.json\0'
        fields=p.selected_environment(raw,expected)
        rows={host:dict(schema='GLM53_MOE_CANDIDATE_IDENTITY_V2',rank=rank,
            boot='00000000-0000-0000-0000-000000000001',main_pid=20+rank,main_birth=30+rank,
            scheduler=dict(pid=40+rank,birth=50+rank),dropins=[],cgroup='/system.slice/glm53-serve.service',
            scheduler_configuration=fields) for host,rank in p.RANKS.items()}
        proof=p.identities(rows,expected)
        self.assertEqual(proof['schema'],'GLM53_KDA_BOUNDARY_EXPECTED_PRODUCERS_V1')
        self.assertEqual(set(proof['ranks']),{'0','1','2','3'})
        bad=copy.deepcopy(rows);bad['strix-3']['scheduler']['birth']=True
        with self.assertRaises(AssertionError):p.identities(bad,expected)
        bad=copy.deepcopy(rows);bad['strix-4']['scheduler_configuration'][p.ENV]['matches_expected']=False
        with self.assertRaises(AssertionError):p.identities(bad,expected)
        both=p.selected_environment(raw+b'SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN=/old.json\0',expected)
        self.assertFalse(both['SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN']['matches_expected'])

    def test_actual_outer_refuses_before_owned_support(self):
        spec=importlib.util.spec_from_file_location('focused_outer_test',HERE/'supervisor.py')
        value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
        outer=value.supervisor();helper=outer.helper()
        plan=outer.plan(helper)
        self.assertTrue(plan['binding_pending']);self.assertEqual(plan['lanes'][0]['seconds'],4800)
        with patch.object(outer.stage_parent,'RUNTIME',None),patch.object(helper,'support',side_effect=AssertionError('MUST_NOT_OPEN_OWNED_OR_LEASE')):
            with self.assertRaisesRegex(AssertionError,'FOCUSED_BUILD_STAGE_READER_NAMESPACE_UNBOUND'):
                outer.run(helper)


if __name__=='__main__':unittest.main()
