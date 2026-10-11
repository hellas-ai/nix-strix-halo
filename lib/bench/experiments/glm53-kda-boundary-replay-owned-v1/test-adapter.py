#!/usr/bin/env python3
"""Focused stdlib controls; no native import, subprocess, SSH or lease."""
import ast
import copy
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
import types
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
BASE=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/kda-recompute-fixture-v1')


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


O=load('owned_test_adapter',HERE/'owned.py');F=load('fetch_test_adapter',HERE/'fetch.py')
P=load('prepare_test_adapter',HERE/'prepare.py');H=load('remote_helper_test_adapter',HERE/'remote-helper.py')
C=load('component_test_adapter',HERE.parent/'glm53-kda-boundary-replay-v1/component.py')


class WithoutServingProvider(ast.NodeTransformer):
    """Specialize only the explicit optional marker to its absent/default path."""
    def visit_If(self,node):
        condition=ast.unparse(node.test)
        if condition in ("'original_serving_provider' in plan","original_serving_environment is not None"):return []
        if condition=='original_serving_environment is None':return [self.visit(n) for n in node.body]
        return self.generic_visit(node)

    def visit_Assign(self,node):
        if any(isinstance(n,ast.Name) and n.id=='original_serving_environment' for n in node.targets):return None
        return self.generic_visit(node)

    def visit_Expr(self,node):
        if isinstance(node.value,ast.Call):
            call=node.value
            if isinstance(call.func,ast.Name) and call.func.id=='serving_provider':return None
            if isinstance(call.func,ast.Name) and call.func.id=='need' and len(call.args)==2 and isinstance(call.args[1],ast.Constant) and call.args[1].value=='ORIGINAL_SERVING_PACKED_ONLY':return None
        return self.generic_visit(node)


COMPONENT_GUARDIAN_DEFAULT_AST = frozenset({
    '3ea3cd9bba03b1e7a76e66a593a03f1dd60040165177a921a9e377426f4a451b',
    '72e7e6084252ba47908ea88a2627d132326da85244980790ced53da1dd641d39',
    'c58bde5cb7e0421c23700400ca235740bb30d1656d967d89634acc43a77e3d10',
})


class WithoutComponentChecks(ast.NodeTransformer):
    """Specialize only the three exact reviewed absent-component branches."""
    def visit_If(self, node):
        condition = ast.unparse(node.test)
        if condition in ("plan.get('component_checks') is not None",
                         "original_serving_environment is not None and plan.get('component_checks') is None"):
            pin = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
            assert pin in COMPONENT_GUARDIAN_DEFAULT_AST, 'UNREVIEWED_COMPONENT_GUARDIAN_AST_DELTA'
            if condition == "plan.get('component_checks') is not None":
                return [self.visit(n) for n in node.orelse]
            node.test = ast.parse('original_serving_environment is not None', mode='eval').body
        return self.generic_visit(node)


def guardian_default(node):
    return WithoutServingProvider().visit(WithoutComponentChecks().visit(copy.deepcopy(node)))


def closed_fixture():
    refs={name:dict(path='closed/'+name+'.json',original_path='/test/'+name+'.json',sha256='a'*64)
          for name in ('packet','closure','terminal','chunks','bound_manifest','capture_plan','identities','reader_report')}
    reference=lambda n:dict(path=refs[n]['original_path'],sha256=refs[n]['sha256'])
    checks={'original_success':True,'actual_terminal':True,'strict_104_joins':True}
    original=dict(outer=dict(status='COMPLETE_LAYER_INPUT_CAPTURE',failures=[]),parent=dict(exit=0,failures=[],checks={'restored':True}))
    evidence={refs[n]['original_path']:'a'*64 for n in ('bound_manifest','capture_plan','identities','reader_report')}
    packet=dict(schema='GLM53_KDA_CACHE_BOUNDARY_ROOT_ACTUAL_V1',status='PASS_INDEPENDENT_CAPTURE_AND_RESTORATION_AUDIT',
                actual_tool_session=74830,actual_tool_exit=0,checks=checks,original_results=original,
                closure=reference('closure'),actual_terminal=reference('terminal'),bound_manifest=reference('bound_manifest'),
                capture_plan=reference('capture_plan'),evidence_file_sha256=evidence)
    closure=dict(schema='GLM53_KDA_BOUNDARY_ROOT_INDEPENDENT_CLOSURE_V1',status=packet['status'],checks=checks,
                 actual_tool_session=74830,actual_exit_code=0,original_results=original,actual_terminal=reference('terminal'),
                 actual_chunks=reference('chunks'),evidence_file_sha256=evidence)
    terminal=dict(actual_tool_session=74830,exit_code=0,output=json.dumps(original['outer']))
    reader=dict(schema='GLM53_KDA_CACHE_BOUNDARY_SAVED_ANALYSIS_V1',status='COMPLETE_TYPED_COLLECTION_AND_EXACT_REQUIRED_JOINS',
                collection_complete=True,required_lifecycle_joins_exact=True,
                ranks=[dict(rank=r,lifecycle_join_count=26,lifecycle_joins_exact=True) for r in range(4)])
    return dict(packet=packet,closure=closure,terminal=terminal,reader_report=reader),refs


def numerical_report(directory):
    inventory=[];offset=0
    with (directory/'replay.bin').open('wb') as f:
        for spec in O.snapshot_spec(C):
            n=math.prod(spec['shape'])*{'torch.bfloat16':2,'torch.float32':4,'torch.float64':8}[spec['dtype']]
            raw=b'\0'*n;f.write(raw);inventory.append(dict(**spec,rank=0,offset=offset,bytes=n,sha256=hashlib.sha256(raw).hexdigest()));offset+=n
    if offset!=O.RAW_BYTES:raise AssertionError('SOURCE_SHAPES_DISAGREE')
    receipt=dict(file='replay.bin',bytes=offset,maximum_bytes=C.RAW_LIMIT,sha256=O.sha(directory/'replay.bin'),inventory=inventory)
    iterator=iter(inventory);conv=[];recurrent=[];references=[]
    for case in C.TARGETS:
        for repetition in range(2):
            row=dict(case=case,repetition=repetition,snapshots={})
            for lane in ('whole','update'):row['snapshots'][lane]={f:next(iterator) for f in ('output','history')}
            conv.append(row)
    for cohort in C.cohorts():
        references.append(dict(cohort=cohort['label'],snapshots={f:next(iterator) for f in ('output','state')}))
        for repetition in range(2):
            order=['extend','generic'] if repetition==0 else ['generic','extend']
            row=dict(cohort=cohort,repetition=repetition,order=order,snapshots={},arguments={})
            for lane in order:
                row['snapshots'][lane]={f:next(iterator) for f in ('output','state')}
                row['arguments'][lane]=dict(QKV_pointers=[100,200,300],independently_allocated=True,canaries='UNCHANGED',
                    state_slot=1,lower_bound=-5.,raw_beta=True,uses_qk_l2norm=True,scale=128**-.5)
            recurrent.append(row)
    try:next(iterator);raise AssertionError('EXTRA_SOURCE_SNAPSHOT')
    except StopIteration:pass
    return dict(schema=C.SCHEMA,status='COMPLETE_DIAGNOSTIC_COLLECTION_WITHOUT_NUMERICAL_PASS',rank=0,
         model_loaded_parameter_identity='UNOBSERVED',model_quality='UNASSESSED',causal_attribution='UNASSIGNED',timing='NOT_COLLECTED',
         matched_conv=conv,recurrence=recurrent,reference_snapshots=references,cross_cohort_effects=[{}]*10,snapshots=receipt,
         fusion_dispatch=[dict(tokens=253,chunks=4,heads=16,B=1,fuse_diagonal=True,fuse_recompute=True,
                         scope='Actual Python dispatch arguments, not a measured GPU execution count') for _ in range(12)],
         memory=[{k:0 for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')} for _ in range(20)])


class Adapter(unittest.TestCase):
    def test_default_and_run_refuse_before_actions(self):
        unbound=json.loads((HERE/'plan-unbound.json').read_bytes())
        binding=json.loads((HERE/'binding-unbound.json').read_bytes())
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'absent'
            with patch.object(O,'load',side_effect=AssertionError('IMPORT_BEFORE_BINDING')):
                with self.assertRaisesRegex(ValueError,'UNBOUND'):O.verify(HERE,unbound)
            with patch.object(P,'checked',side_effect=AssertionError('READ_BEFORE_BINDING')):
                with self.assertRaisesRegex(ValueError,'UNBOUND'):P.prepare(binding,out)
            self.assertFalse(out.exists())
            with patch.object(H,'support',return_value=O):
                with self.assertRaisesRegex(ValueError,'UNBOUND'):H.run(unbound,out)
            self.assertFalse(out.exists())
            parent=load('kda_parent_refusal_test',HERE/'parent-template.py')
            with patch.object(sys,'argv',['parent','--run','--campaign-lock-held','--label','codex-kda-unbound-test']),\
                 patch.object(parent,'lock_attested',side_effect=AssertionError('LEASE_BEFORE_BINDING')),\
                 patch.object(parent,'run',side_effect=AssertionError('CHILD_BEFORE_BINDING')):
                with self.assertRaisesRegex(AssertionError,'UNBOUND'):parent.main()
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)
        for name in ('SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN','SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN','SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN'):
            with patch.dict(os.environ,{name:'/private/forbidden-plan'}):
                with self.assertRaisesRegex(ValueError,'CAPTURE_ENVIRONMENT'):O.verify(HERE,unbound)

    def test_actual_closed_gate_corruptions(self):
        values,refs=closed_fixture();self.assertTrue(O.validate_closed(values,refs))
        for mutate in [lambda x:x['packet'].__setitem__('actual_tool_exit',True),
                       lambda x:x['closure']['checks'].__setitem__('actual_terminal',False),
                       lambda x:x['packet']['original_results']['parent'].__setitem__('exit',1),
                       lambda x:x['terminal'].__setitem__('output','{}'),
                       lambda x:x['reader_report']['ranks'][3].__setitem__('lifecycle_join_count',25),
                       lambda x:x['closure']['evidence_file_sha256'].__setitem__('/test/identities.json','b'*64)]:
            changed=copy.deepcopy(values);mutate(changed)
            with self.assertRaises(ValueError):O.validate_closed(changed,refs)

    def test_lifecycle_and_default_native_import_source(self):
        def nodes(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        old,new=nodes(BASE/'parent-arm.py'),nodes(HERE/'parent-template.py')
        self.assertEqual(set(old)-{'main'},set(new)-{'main','fetch_evidence','load_adapter'})
        for name in old.keys()-{'main'}:self.assertEqual(old[name],new[name],name)
        before=nodes(BASE/'remote-guardian.py')
        after={n.name:ast.dump(guardian_default(n),include_attributes=False) for n in ast.parse((HERE/'remote-guardian.py').read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name!='serving_environment'}
        self.assertEqual(before,after)
        self.assertEqual(nodes(BASE/'trained-base.py')['Progress'],nodes(HERE/'progress.py')['Progress'])
        tree=ast.parse((HERE/'remote-helper.py').read_text());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        verify=next(n.lineno for n in ast.walk(run) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='verify')
        native=next(n.lineno for n in ast.walk(run) if isinstance(n,ast.Import) and any(a.name=='torch' for a in n.names))
        self.assertLess(verify,native)
        guardian=ast.parse((HERE/'remote-guardian.py').read_text())
        constants={n.targets[0].id:ast.literal_eval(n.value) for n in guardian.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('FIXTURE_SECONDS','GUARDIAN_BOUND_SECONDS','LAUNCH_WAIT_SECONDS')}
        self.assertEqual(constants,dict(FIXTURE_SECONDS=600,GUARDIAN_BOUND_SECONDS=630,LAUNCH_WAIT_SECONDS=635))
        self.assertEqual((4*3036,4*2024,4*12,4*6),(12144,8096,48,24))

    def test_component_guardian_default_projection_rejects_branch_and_keeps_cleanup_mutations(self):
        tree = ast.parse((HERE/'remote-guardian.py').read_text())
        guard = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'guard')
        baseline = next(n for n in ast.parse((BASE/'remote-guardian.py').read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'guard')
        dump = lambda n: ast.dump(n, include_attributes=False)
        self.assertEqual(dump(guardian_default(guard)), dump(baseline))
        branches = [n for n in ast.walk(guard) if isinstance(n, ast.If) and ast.unparse(n.test) in
                    ("plan.get('component_checks') is not None",
                     "original_serving_environment is not None and plan.get('component_checks') is None")]
        self.assertEqual(len(branches), 3)
        changed = copy.deepcopy(guard)
        branch = next(n for n in ast.walk(changed) if isinstance(n, ast.If)
                      and ast.unparse(n.test) == "plan.get('component_checks') is not None")
        branch.body.append(ast.Expr(value=ast.Call(func=ast.Name(id='unreviewed_effect', ctx=ast.Load()),
                                                  args=[], keywords=[])))
        with self.assertRaisesRegex(AssertionError, 'UNREVIEWED_COMPONENT_GUARDIAN_AST_DELTA'):
            guardian_default(changed)
        changed = copy.deepcopy(guard)
        cleanup = next(n for n in ast.walk(changed) if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Name) and n.func.id == 'cleanup')
        cleanup.args[1] = ast.Dict(keys=[], values=[])
        self.assertNotEqual(dump(guardian_default(changed)), dump(baseline))

    def test_snapshot_fetch_partial_paths_hashes_and_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'rank-0').mkdir();(root/'rank-0/replay.bin').write_bytes(b'partial\0bytes')
            (root/'failure.json').write_text('{"error_type":"TimeoutError"}')
            (root/'fixture.log').write_text('PRIVATE_CONTENT_NEVER_TRANSFERRED\n')
            F.snapshot(root);target=root/'saved-fetch';manifest=json.loads((target/'fetch-manifest.json').read_bytes())
            self.assertTrue(F.checked_local(target,manifest));self.assertNotIn('PRIVATE_CONTENT', (target/'fixture.log').read_text())
            self.assertEqual((root/'fixture.log').read_text(),'PRIVATE_CONTENT_NEVER_TRANSFERRED\n')
            self.assertEqual((target/'rank-0/replay.bin').read_bytes(),b'partial\0bytes')
            for name in ('../escape','rank-4/replay.bin','fixture/plan.json'):
                bad=copy.deepcopy(manifest);bad['files'][name]=next(iter(bad['files'].values()))
                with self.assertRaisesRegex(ValueError,'WHITELISTED'):F.validate(bad)
            (target/'rank-0/replay.bin').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError,'HASH_SIZE'):F.checked_local(target,manifest)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'gpu.json').write_text('{}');actual=F.identity;calls=0
            def changing(path):
                nonlocal calls
                calls+=1;row=actual(path)
                return [*row[:3],row[3]+1] if calls==2 else row
            with patch.object(F,'identity',side_effect=changing):
                with self.assertRaisesRegex(ValueError,'SOURCE_CHANGED'):F.snapshot(root)
            self.assertFalse((root/'saved-fetch/fetch-manifest.json').exists())
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'fixture.log').write_bytes(b'short\n')
            with patch.object(F,'REPORT_MAX',32):
                with self.assertRaisesRegex(ValueError,'REDACTION_OUTPUT_BOUND'):F.snapshot(root)
            self.assertLessEqual((root/'saved-fetch/fixture.log').stat().st_size,32)

    def test_complete_raw_source_inventory_and_corruptions(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);report=numerical_report(root)
            self.assertEqual(O.validate_rank(root,report,C,0)['snapshots'],92)
            for mutate in [lambda r:r['snapshots']['inventory'][0].__setitem__('offset',1),
                           lambda r:r['snapshots']['inventory'][1].__setitem__('case','wrong'),
                           lambda r:r['snapshots']['inventory'][0].__setitem__('repetition',False),
                           lambda r:r['fusion_dispatch'][0].__setitem__('B',True),
                           lambda r:r['recurrence'][0].__setitem__('order',['generic','extend']),
                           lambda r:r['recurrence'][0]['arguments']['extend'].__setitem__('QKV_pointers',[100,100,300]),
                           lambda r:r['memory'][0].__setitem__('memory_reserved',1<<30),
                           lambda r:r['reference_snapshots'].pop()]:
                changed=copy.deepcopy(report);mutate(changed)
                with self.assertRaises((ValueError,KeyError)):O.validate_rank(root,changed,C,0)
            with (root/'replay.bin').open('r+b') as f:f.write(b'X')
            with self.assertRaisesRegex(ValueError,'RAW_REPLAY_HASH'):O.validate_rank(root,report,C,0)


    def test_actual_four_rank_output_contract(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);first=root/'rank-0';first.mkdir();base=numerical_report(first)
            rows=[];readers=[]
            for rank in range(4):
                target=root/('rank-'+str(rank));target.mkdir(exist_ok=True)
                if rank:os.link(first/'replay.bin',target/'replay.bin')
                value=copy.deepcopy(base);value['rank']=rank
                for item in value['snapshots']['inventory']:item['rank']=rank
                value['capture_identity']={'pid':100+rank,'birth':200+rank,'boot':'unit-test-only'}
                value['capture_summary']={'raw_sha256':'a'*64,'packet_count':42}
                readers.append({'producer_identity':value['capture_identity'],'summary':value['capture_summary']})
                path=target/'report.json';path.write_text(json.dumps(value))
                rows.append(dict(rank=rank,status='COMPLETE_RAW_COLLECTION_WITHOUT_NUMERICAL_PASS',snapshots=92,bytes=O.RAW_BYTES,
                                 sha256=base['snapshots']['sha256'],report_sha256=O.sha(path)))
            plan=dict(runtime='/unit-test/runtime',HIP_library=dict(path='/unit-test/hip.so',sha256='b'*64),
                      bindings=dict(completed_capture=dict(packet=dict(sha256='c'*64))))
            mem={k:0 for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}
            report=dict(schema='GLM53_KDA_BOUNDARY_REPLAY_OWNED_REPORT_V1',status='COMPLETE_FOUR_SHARD_DIAGNOSTIC_WITHOUT_NUMERICAL_PASS',
                       completed_ranks=list(range(4)),numerical_pass=False,ranks=rows,provider_environment={'unit_test':True},
                       runtime=plan['runtime'],shared_fixture_seconds=600,capture_root_receipt_sha256='c'*64,
                       loaded_HIP_before=[plan['HIP_library']],loaded_HIP_after=[plan['HIP_library']],memory_startup=mem,memory_final=mem)
            path=root/'gpu.json';path.write_text(json.dumps(report));expected=dict(ranks=readers)
            self.assertEqual(len(O.validate_output(root,C,plan,provider={'unit_test':True},reader_report=expected)),4)
            for mutate in (lambda v:v['completed_ranks'].pop(),lambda v:v.__setitem__('runtime','/wrong/runtime'),
                           lambda v:v['loaded_HIP_after'][0].__setitem__('sha256','d'*64),
                           lambda v:v['provider_environment'].__setitem__('unit_test',False),
                           lambda v:v['memory_final'].__setitem__('memory_reserved',1<<30)):
                value=copy.deepcopy(report);mutate(value);path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):O.validate_output(root,C,plan,provider={'unit_test':True},reader_report=expected)
            path.write_text(json.dumps(report));expected['ranks'][2]['summary']['packet_count']=41
            with self.assertRaisesRegex(ValueError,'INPUT_BINDING'):O.validate_output(root,C,plan,provider={'unit_test':True},reader_report=expected)





class PackedAdapter(unittest.TestCase):
    def test_actual_packed_closed_packet_and_corruptions(self):
        packet_path=HERE.parents[1]/'results/glm53-nsr2-kda-packed-bridge-actual-v1.json'
        packet=json.loads(packet_path.read_bytes())
        refs={'packet':dict(path='closed/packet.json',original_path=str(packet_path),sha256=O.sha(packet_path))}
        values={'packet':packet}
        for name,key in [('closure','closure'),('terminal','actual_terminal'),('chunks','actual_chunks'),('bound_manifest','bound_manifest'),
                         ('capture_plan','capture_plan'),('identities','identities'),('reader_report','reader_report')]:
            ref=packet[key];self.assertEqual(O.sha(ref['path']),ref['sha256'])
            refs[name]=dict(path='closed/'+name+'.json',original_path=ref['path'],sha256=ref['sha256'])
            values[name]=json.loads(Path(ref['path']).read_bytes())
        self.assertTrue(O.validate_closed(values,refs,packed=True))
        self.assertEqual(values['packet']['actual_tool_exit'],1)
        for mutate in [lambda v:v['packet'].__setitem__('actual_tool_exit',0),
                       lambda v:v['packet'].__setitem__('numerical_pass',True),
                       lambda v:v['terminal'].__setitem__('caller_timed_out',True),
                       lambda v:v['chunks']['actual_exit_observation'].__setitem__('output','{}'),
                       lambda v:v['closure']['checks'].__setitem__('original_inherited_EX_source_and_supervisor_retention',False),
                       lambda v:v['reader_report'].__setitem__('common_tp_cpu_packing_geometry',False),
                       lambda v:v['reader_report']['ranks'][2].__setitem__('state_chain_join_count',1)]:
            value=copy.deepcopy(values);mutate(value)
            with self.assertRaises(ValueError):O.validate_closed(value,refs,packed=True)
        with self.assertRaises(ValueError):O.validate_closed(values,refs)

    def test_packed_unbound_refuses_before_native_or_output(self):
        plan=json.loads((HERE/'plan-unbound.json').read_bytes());plan['schema']=O.PACKED_SCHEMA
        with patch.object(O,'load',side_effect=AssertionError('NATIVE_BEFORE_BINDING')):
            with self.assertRaisesRegex(ValueError,'UNBOUND'):O.verify(HERE,plan)
        with tempfile.TemporaryDirectory() as d,patch.object(H,'support',return_value=O):
            out=Path(d)/'gpu.json'
            with self.assertRaisesRegex(ValueError,'UNBOUND'):H.run(plan,out)
            self.assertFalse(out.exists())
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_actual_packed_native_metadata_body_raw_and_argument_closure(self):
        module=load('kda_owned_native_cpu_fixture',HERE.parent/'glm53-kda-boundary-replay-v1/test-component.py')
        module.PackedNative.setUpClass()
        try:
            case=module.PackedNative();legacy,spec=case.prepared();spec['status']=O.PACKED_BOUND_STATUS
            report,writer,_,_,_,error=case.run_metadata_body();self.assertIsNone(error)
            with tempfile.TemporaryDirectory() as d:
                directory=Path(d)
                with (directory/'replay.bin').open('wb') as f:
                    for record in report['snapshots']['inventory']:
                        raw=bytes(record['bytes']);f.write(raw);record['sha256']=hashlib.sha256(raw).hexdigest()
                report['snapshots'].update(file='replay.bin',sha256=O.sha(directory/'replay.bin'))
                with patch.object(module.C,'source_plan',return_value=legacy):
                    result=O.validate_rank(directory,report,module.C,0,packed_spec=spec,rank_data=case.data,capture_plan=case.plan)
                    self.assertEqual(result['snapshots'],spec['snapshot_count']);self.assertEqual(result['bytes'],spec['snapshot_bytes'])
                    # Load the actual private component/reader locations, not a
                    # module with source-tree HERE accidentally retained.
                    private=directory/'private';(private/'component').mkdir(parents=True)
                    (private/'component/component.py').write_bytes(Path(module.C.__file__).read_bytes())
                    (private/'component/plan.json').write_text(json.dumps(legacy))
                    (private/'reader.py').write_bytes(Path(case.reader.__file__).read_bytes())
                    copied=load('kda_owned_actual_private_component',private/'component/component.py')
                    selected=O.validate_rank(directory,report,copied,0,packed_spec=spec,rank_data=case.data,capture_plan=case.plan)
                    self.assertEqual(selected,result)
                    copied_reader=load('kda_owned_actual_private_reader',private/'reader.py')
                    explicit=O.validate_rank(directory,report,copied,0,packed_spec=spec,rank_data=case.data,capture_plan=case.plan,reader=copied_reader)
                    self.assertEqual(explicit,result)
                    (private/'reader.py').write_text('# CORRUPTED PRIVATE READER\n')
                    with self.assertRaisesRegex(ValueError,'READER_SOURCE_PIN'):
                        O.validate_rank(directory,report,copied,0,packed_spec=spec,rank_data=case.data,capture_plan=case.plan)

                    for mutate in [lambda v:v['snapshots']['inventory'][0].__setitem__('offset',1),
                                   lambda v:v['arguments'][0]['history_pool']['source_seed_sha256'].__setitem__('history_0','f'*64),
                                   lambda v:v['arguments'][0]['state_pool']['source_seed_views']['state_0'].__setitem__('data_ptr',1),
                                   lambda v:v['arguments'][0]['QKV'].__setitem__('QKV_pointers',[1,1,3]),
                                   lambda v:v['arguments'][7]['QKV'][1]['initial_state_sha256'].__setitem__(0,'f'*64),
                                   lambda v:v['arguments'][0]['convolution'].__setitem__('query_dtype','torch.int64'),
                                   lambda v:v['fusion_dispatch'][0].__setitem__('chunk_indices_dtype','torch.int64'),
                                   lambda v:v['fusion_dispatch'][0].__setitem__('fuse_diagonal',not v['fusion_dispatch'][0]['fuse_diagonal']),
                                   lambda v:v['arguments'][0].__setitem__('canaries','CHANGED'),
                                   lambda v:v['memory'][0].__setitem__('memory_reserved',1<<30)]:
                        changed=copy.deepcopy(report);mutate(changed)
                        with self.assertRaises(ValueError):O.validate_rank(directory,changed,module.C,0,packed_spec=spec,rank_data=case.data,capture_plan=case.plan)
                    with (directory/'replay.bin').open('r+b') as f:f.write(b'\x01')
                    with self.assertRaisesRegex(ValueError,'RAW_HASH'):O.validate_rank(directory,report,module.C,0,packed_spec=spec,rank_data=case.data,capture_plan=case.plan)
        finally:module.PackedNative.tearDownClass()

    def test_packed_specs_and_four_rank_output_actual_validator(self):
        module=load('kda_owned_full_output_cpu_fixture',HERE.parent/'glm53-kda-boundary-replay-v1/test-component.py')
        module.PackedNative.setUpClass()
        try:
            case=module.PackedNative();legacy,_=case.prepared()
            report,writer,_,_,_,error=case.run_metadata_body();self.assertIsNone(error)
            datas=[]
            for rank in range(4):
                data=copy.deepcopy(case.data);data['rank']=rank;data['identity']['pid']+=rank
                data['source_record']['rank']=rank;data['source_record']['producer_identity']=data['identity']
                for packet in data['packets'].values():
                    packet['record']['rank']=rank;packet['record']['context']['rank']=rank
                datas.append(data)
            reads=[]
            def read(directory,plan,rank,identity):
                self.assertEqual(identity,datas[rank]['identity']);reads.append(rank);return datas[rank]
            reader=case.reader
            values=dict(capture_plan=case.plan,identities=dict(ranks={str(r):d['identity'] for r,d in enumerate(datas)}))
            with tempfile.TemporaryDirectory() as d,patch.object(module.C,'source_plan',return_value=legacy),patch.object(reader,'read_rank',side_effect=read):
                root=Path(d);fixture=root/'fixture';fixture.mkdir();(fixture/'component').mkdir()
                specs,output=O.packed_bound_specs(module.C,reader,values,fixture)
                self.assertEqual(reads,list(range(4)));self.assertEqual(output['raw_bytes_total'],sum(s['snapshot_bytes'] for s in specs))
                # Explicit fixture-only reader substitution; component data guards still run.
                refs={}
                for key in ('capture_plan','identities'):
                    path=fixture/(key+'.json');path.write_text(json.dumps(values[key]))
                    refs[key]=dict(path=path.name,original_path=str(path),sha256=O.sha(path))
                refs['packet']=dict(sha256='a'*64)
                plan=dict(schema=O.PACKED_SCHEMA,runtime=legacy['bindings']['execution_runtime'],
                    bindings=dict(completed_capture=refs),HIP_library=dict(path=str(HERE/'owned.py'),sha256=O.sha(HERE/'owned.py')),
                    packed_replay=dict(capture_schema='GLM53_KDA_CACHE_BOUNDARY_PLAN_V2',per_rank=specs),output=output)
                rows=[];expected=dict(ranks=[]);zero={k:0 for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}
                for rank in range(4):
                    directory=root/('rank-'+str(rank));directory.mkdir()
                    if rank==0:
                        with (directory/'replay.bin').open('wb') as f:
                            for record in report['snapshots']['inventory']:f.write(bytes(record['bytes']))
                    else:os.link(root/'rank-0/replay.bin',directory/'replay.bin')
                    value=copy.deepcopy(report);value['rank']=rank;value['capture_identity']=datas[rank]['identity']
                    for record in value['snapshots']['inventory']:
                        record['rank']=rank;record['sha256']=hashlib.sha256(bytes(record['bytes'])).hexdigest()
                    value['snapshots'].update(file='replay.bin',sha256=O.sha(directory/'replay.bin'))
                    (directory/'report.json').write_text(json.dumps(value))
                    row=O.validate_rank(directory,value,module.C,rank,packed_spec=specs[rank],rank_data=datas[rank],capture_plan=case.plan)
                    rows.append(dict(**row,report_sha256=O.sha(directory/'report.json')))
                    expected['ranks'].append(dict(producer_identity=value['capture_identity'],summary=value['capture_summary']))
                hip=dict(path=str(Path(plan['HIP_library']['path']).resolve()),sha256=plan['HIP_library']['sha256'])
                summary=dict(schema=O.PACKED_REPORT_SCHEMA,status='COMPLETE_FOUR_SHARD_DIAGNOSTIC_WITHOUT_NUMERICAL_PASS',completed_ranks=list(range(4)),
                    ranks=rows,numerical_pass=False,provider_environment={'CPU_FIXTURE':True},runtime=plan['runtime'],shared_fixture_seconds=600,
                    capture_root_receipt_sha256='a'*64,loaded_HIP_before=[hip],loaded_HIP_after=[hip],memory_startup=zero,memory_final=zero)
                (root/'gpu.json').write_text(json.dumps(summary));reads.clear()
                with patch.object(module.C,'__file__',str(fixture/'component/component.py')),patch.object(O,'load',return_value=reader):
                    result=O.validate_output(root,module.C,plan,provider={'CPU_FIXTURE':True},reader_report=expected)
                    self.assertEqual(len(result),4);self.assertEqual(reads,list(range(4)))
                    for mutate in [lambda v:v.__setitem__('completed_ranks',[0,1,2]),lambda v:v.__setitem__('loaded_HIP_after',[]),
                                   lambda v:v['ranks'][1].__setitem__('bytes',0),lambda v:v['memory_final'].__setitem__('memory_reserved',1<<30)]:
                        value=copy.deepcopy(summary);mutate(value);(root/'gpu.json').write_text(json.dumps(value))
                        with self.assertRaises(ValueError):O.validate_output(root,module.C,plan,provider={'CPU_FIXTURE':True},reader_report=expected)
        finally:module.PackedNative.tearDownClass()

    def test_v1_bodies_and_remote_lifetime_preserved(self):
        frozen=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/kda-boundary-replay-root-fixture-v2')
        def functions(path):return {n.name:n for n in ast.parse(path.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        old,new=functions(frozen/'owned.py'),functions(HERE/'owned.py')
        for name in old:
            node=WithoutServingProvider().visit(copy.deepcopy(new[name]))
            if name in ('validate_closed','verify','validate_rank','validate_output'):
                node.body=node.body[1:];node.args=old[name].args
            self.assertEqual(ast.dump(node),ast.dump(old[name]),name)
        class Default(ast.NodeTransformer):
            def visit_If(self,node):
                if isinstance(node.test,ast.Name) and node.test.id=='packed':
                    return [self.visit(n) for n in node.orelse]
                return self.generic_visit(node)
            def visit_Assign(self,node):
                if any(isinstance(n,ast.Name) and n.id=='packed' for n in node.targets):return None
                return self.generic_visit(node)
        before=functions(frozen/'remote-helper.py');after=functions(HERE/'remote-helper.py')
        for name in before:
            node=Default().visit(WithoutServingProvider().visit(copy.deepcopy(after[name])))
            self.assertEqual(ast.dump(node),ast.dump(before[name]),name)
        self.assertEqual(O.BOUNDS,dict(fixture_seconds=600,guardian_seconds=630,parent_seconds=660,max_allocated_bytes_exclusive=1<<30,max_reserved_bytes_exclusive=1<<30))


class OriginalServingProvider(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/nsr2-kda-packed-replay-root-fixture-v1')
        cls.values={n:json.loads((cls.fixture/'closed'/(n+'.json')).read_bytes()) for n in ('packet','closure','terminal','chunks','bound_manifest','capture_plan','identities','reader_report')}
        cls.old_plan=json.loads((cls.fixture/'plan.json').read_bytes())
        base=Path(cls.values['packet']['bound_manifest']['path']).parent
        configuration=next(Path(p) for p in cls.values['packet']['evidence_file_sha256'] if p.endswith('/plain-arm/configuration.json'))
        paths=dict(configuration_before=configuration,configuration_after=configuration.with_name('configuration-after.json'),
            mapper=base/'src/lib/bench/glm53-numeric-control-arm.py',launcher_provenance=base/'launcher-provenance.json',expected_environment=base/'expected-env.json')
        cls.evidence={n:dict(path=str(p),sha256=O.sha(p)) for n,p in paths.items()}
        cls.guardian=load('original_serving_guardian_test',HERE/'remote-guardian.py')

    def private_metadata(self,root):
        marker=P.original_serving_assets({'original_serving_provider':self.evidence},self.values,root)
        plan=copy.deepcopy(self.old_plan);plan.update(original_serving_provider=marker,HIP_library=marker['HIP_library'])
        (root/'closed').mkdir()
        for name in self.values:
            (root/'closed'/(name+'.json')).write_bytes((self.fixture/'closed'/(name+'.json')).read_bytes())
        (root/'owned.py').write_bytes((HERE/'owned.py').read_bytes());plan['files']['owned.py']=O.sha(root/'owned.py')
        return plan

    def test_actual_closed_provider_chain_and_asset_assembly(self):
        marker=O.prove_original_serving_provider(self.evidence,self.values)
        self.assertNotEqual(marker['HIP_library'],self.old_plan['HIP_library'])
        self.assertIn('presence, not an exclusive',marker['observation_scope'])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=self.private_metadata(root)
            self.assertEqual(O.serving_provider(root,plan,self.values),plan['original_serving_provider'])
            self.assertEqual({p.name for p in root.glob('original-serving-*')},set(O.SERVING_PROVIDER_FILES.values()))
            changed=copy.deepcopy(plan);changed['HIP_library']=self.old_plan['HIP_library']
            with self.assertRaisesRegex(ValueError,'EXPLICIT_HIP'):O.serving_provider(root,changed,self.values)
            changed['schema']=O.SCHEMA
            with self.assertRaisesRegex(ValueError,'PACKED_ONLY'):O.serving_provider(root,changed,self.values)

    def test_closed_reference_and_observed_mapping_refusals(self):
        for mutate in [lambda e,v:e['mapper'].__setitem__('sha256','0'*64),
                       lambda e,v:v['packet']['evidence_file_sha256'].pop(e['configuration_after']['path']),
                       lambda e,v:v['bound_manifest']['files'].__setitem__('launcher-provenance.json','0'*64)]:
            evidence=copy.deepcopy(self.evidence);values=copy.deepcopy(self.values);mutate(evidence,values)
            with self.assertRaises(ValueError):O.prove_original_serving_provider(evidence,values)
        # Real copied source/config fixtures, with hashes rebound only inside a
        # synthetic closed-packet fixture to exercise the semantic refusals.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=self.private_metadata(root)
            for mutation in [lambda v:v['nodes']['strix-3']['source_and_mapping'].__setitem__('runtime_mapping_matches',False),
                             lambda v:v['nodes']['strix-4'].__setitem__('pid',True)]:
                values=copy.deepcopy(self.values);marker=copy.deepcopy(plan['original_serving_provider'])
                for name in ('configuration_before','configuration_after'):
                    r=marker['evidence'][name];v=json.loads((Path(r['original_path'])).read_bytes());mutation(v)
                    p=root/r['path'];p.write_text(json.dumps(v));r['sha256']=O.sha(p);values['packet']['evidence_file_sha256'][r['original_path']]=r['sha256']
                with self.assertRaisesRegex(ValueError,'OBSERVED_MAPPING'):O.prove_original_serving_provider(marker['evidence'],values,root=root)

    def test_guardian_environment_actual_contract_no_ambient_inheritance(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=self.private_metadata(root);env=plan['original_serving_provider']['launch_environment']
            with patch.dict(os.environ,{'LANG':'C'},clear=True):actual=self.guardian.serving_environment(root,plan)
            self.assertEqual(actual,dict(LANG='C',**env));self.assertFalse((root/'__pycache__').exists())
            for ambient in ({'PYTHONPATH':'/wrong'},{'DS41_PM4_CLR':'/wrong'},{'DEBUG_HIP_GRAPH_PM4':'0'},{'NIX_PYTHONPATH':'/shadow'}):
                with self.assertRaisesRegex(ValueError,'AMBIENT_BOOTSTRAP'):O.serving_exec_environment(root,plan,ambient)
            self.assertIsNone(self.guardian.serving_environment(root,{}))
            self.assertIsNone(O.serving_exec_environment(root,{},dict(PYTHONPATH='/unchanged')))

    def test_actual_helper_body_wrong_provider_refuses_before_cuda_init(self):
        marker=O.prove_original_serving_provider(self.evidence,self.values)
        provider=json.loads((self.fixture/'provider.json').read_bytes());provider['python']=dict(path=str(Path(sys.executable).resolve()),sha256=O.sha(Path(sys.executable).resolve()))
        torch=types.ModuleType('torch');torch.__file__=provider['modules']['torch']['path'];torch.set_num_threads=lambda n:None
        triton=types.ModuleType('triton');triton.__file__=provider['modules']['triton']['path']
        bootstrap=types.ModuleType('sitecustomize');bootstrap.__file__=marker['bootstrap']['path']
        class ReachedInit(Exception):pass
        called=[]
        def init():called.append('cuda.init');raise ReachedInit()
        torch.cuda=types.SimpleNamespace(init=init)
        progress=types.SimpleNamespace(Progress=lambda p:types.SimpleNamespace(stage=lambda *a,**kw:contextlib.nullcontext()))
        values=dict(capture_plan={'runtime':str(P.COMPONENT)},identities={'ranks':{}},packet={},reader_report={})
        fake_owned=types.SimpleNamespace(verify=lambda *a:(C,None,values,{},provider),need=O.need,sha=O.sha,
            load=lambda *a:progress,PACKED_SCHEMA=O.PACKED_SCHEMA,PACKED_REPORT_SCHEMA=O.PACKED_REPORT_SCHEMA,
            SERVING_MAPPING_SCOPE=O.SERVING_MAPPING_SCOPE,serving_report_expected=O.serving_report_expected)
        good=dict(HIP=[marker['HIP_library']],HSA=[marker['HSA_library']])
        for mappings,expected in [(dict(HIP=[self.old_plan['HIP_library']],HSA=good['HSA']),ValueError),
                                  (dict(HIP=good['HIP'],HSA=[]),ValueError),
                                  (dict(HIP=good['HIP'],HSA=good['HSA']*2),ValueError),(good,ReachedInit)]:
            with self.subTest(mappings=mappings),tempfile.TemporaryDirectory() as d:
                called.clear();plan=dict(schema=O.PACKED_SCHEMA,runtime='CPU_FIXTURE',HIP_library=marker['HIP_library'],original_serving_provider=marker,
                    bindings={'completed_capture':{'packet':{'sha256':'a'*64}}})
                with patch.object(H,'support',return_value=fake_owned),patch.object(H,'mapped_providers',return_value=mappings),\
                     patch.object(sys,'executable',provider['python']['path']),\
                     patch.dict(sys.modules,{'torch':torch,'triton':triton,'sitecustomize':bootstrap}),patch.dict(os.environ,marker['launch_environment'],clear=True),\
                     patch.object(H.faulthandler,'dump_traceback_later'),patch.object(H.faulthandler,'cancel_dump_traceback_later'):
                    with self.assertRaises(expected):H.run(plan,Path(d)/'gpu.json')
                self.assertEqual(called,['cuda.init'] if expected is ReachedInit else [])
                self.assertEqual(json.loads((Path(d)/'gpu.json').read_bytes())['status'],'FAILED_REPLAY_WITH_PARTIAL_EVIDENCE')

    def test_actual_final_report_gate_requires_both_complete_mapping_readbacks(self):
        function=next(n for n in ast.parse((HERE/'owned.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='validate_packed_output')
        gate=next(n for n in function.body if isinstance(n,ast.If) and ast.unparse(n.test)=="'original_serving_provider' in plan")
        code=compile(ast.Module(body=[copy.deepcopy(gate)],type_ignores=[]),'actual_final_provider_gate','exec')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);plan=self.private_metadata(root);expected=O.serving_report_expected(plan['original_serving_provider'])
            good=dict(original_serving_provider_before=expected,original_serving_provider_after=expected)
            scope=dict(serving_provider=O.serving_provider,serving_report_expected=O.serving_report_expected,need=O.need,fixture=root,plan=plan,report=good)
            exec(code,scope)
            for mutate in [lambda r:r.pop('original_serving_provider_before'),lambda r:r.pop('original_serving_provider_after'),
                           lambda r:r['original_serving_provider_after']['mapped_libraries'].__setitem__('HSA',[])]:
                bad=copy.deepcopy(good);mutate(bad)
                with self.assertRaisesRegex(ValueError,'BEFORE_AFTER'):exec(code,dict(scope,report=bad))

    def test_maps_parser_and_bootstrap_pin_refusals(self):
        lines='\n'.join('1000-2000 r-xp 00000000 00:00 1 '+p for p in [self.old_plan['HIP_library']['path'],self.old_plan['HIP_library']['path']])
        with patch.object(H.Path,'read_text',return_value=lines):
            parsed=H.mapped_providers(O)
        self.assertEqual(parsed,dict(HIP=[self.old_plan['HIP_library']],HSA=[]))
        marker=O.prove_original_serving_provider(self.evidence,self.values)
        with patch.dict(sys.modules,{'sitecustomize':types.SimpleNamespace(__file__=str(HERE/'remote-helper.py'))}):
            with self.assertRaisesRegex(ValueError,'LOADED_SERVING_BOOTSTRAP'):H.check_serving_provider(O,marker)

    def test_wheel_default_AST_and_existing_lifetime(self):
        def functions(p):return {n.name:n for n in ast.parse(p.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        for name in ('owned.py','remote-helper.py','remote-guardian.py'):
            old=functions(self.fixture/name);new=functions(HERE/name)
            for key in old:
                node=guardian_default(new[key]) if name=='remote-guardian.py' else WithoutServingProvider().visit(copy.deepcopy(new[key]))
                self.assertEqual(ast.dump(node,include_attributes=False),ast.dump(old[key],include_attributes=False),(name,key))
        for name in ('parent-template.py','fetch.py','progress.py'):
            original='parent-arm.py' if name=='parent-template.py' else name
            self.assertEqual(functions(HERE/name).keys(),functions(self.fixture/original).keys())
            for key,node in functions(HERE/name).items():
                self.assertEqual(ast.dump(node,include_attributes=False),ast.dump(functions(self.fixture/original)[key],include_attributes=False),(name,key))
        self.assertEqual(O.BOUNDS,self.old_plan['bounds'])


if __name__=='__main__':unittest.main()
