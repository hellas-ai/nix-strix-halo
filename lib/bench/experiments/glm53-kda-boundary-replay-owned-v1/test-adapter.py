#!/usr/bin/env python3
"""Focused stdlib controls; no native import, subprocess, SSH or lease."""
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
BASE=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/kda-recompute-fixture-v1')


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


O=load('owned_test_adapter',HERE/'owned.py');F=load('fetch_test_adapter',HERE/'fetch.py')
P=load('prepare_test_adapter',HERE/'prepare.py');H=load('remote_helper_test_adapter',HERE/'remote-helper.py')
C=load('component_test_adapter',HERE.parent/'glm53-kda-boundary-replay-v1/component.py')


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
        self.assertEqual(nodes(BASE/'remote-guardian.py'),nodes(HERE/'remote-guardian.py'))
        self.assertEqual(nodes(BASE/'trained-base.py')['Progress'],nodes(HERE/'progress.py')['Progress'])
        tree=ast.parse((HERE/'remote-helper.py').read_text());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        verify=next(n.lineno for n in ast.walk(run) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='verify')
        native=next(n.lineno for n in ast.walk(run) if isinstance(n,ast.Import) and any(a.name=='torch' for a in n.names))
        self.assertLess(verify,native)
        guardian=ast.parse((HERE/'remote-guardian.py').read_text())
        constants={n.targets[0].id:ast.literal_eval(n.value) for n in guardian.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('FIXTURE_SECONDS','GUARDIAN_BOUND_SECONDS','LAUNCH_WAIT_SECONDS')}
        self.assertEqual(constants,dict(FIXTURE_SECONDS=600,GUARDIAN_BOUND_SECONDS=630,LAUNCH_WAIT_SECONDS=635))
        self.assertEqual((4*3036,4*2024,4*12,4*6),(12144,8096,48,24))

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


if __name__=='__main__':unittest.main()
