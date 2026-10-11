#!/usr/bin/env python3
"""Stdlib saved numerical/refusal controls; no native imports or network."""
import copy
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


A=load('saved_kda_analysis_test',HERE/'analyze.py')


def bf16(words,shape):
    return A.blob(struct.pack('<'+'H'*len(words),*words),'torch.bfloat16',shape)


def floats(values,dtype,shape):
    return A.blob(struct.pack('<'+('f' if dtype=='torch.float32' else 'd')*len(values),*values),dtype,shape)


def completion_fixture(root):
    fixture=root/'fixture';fixture.mkdir();run=root/'run';run.mkdir()
    data=run/'remote-evidence';data.mkdir();outerdir=root/'run-supervisor';outerdir.mkdir()
    def write(path,value):path.write_text(json.dumps(value));return dict(path=str(path),sha256=A.file_sha(path))
    manifest=write(fixture/'manifest.json',{'schema':'GLM53_KDA_BOUNDARY_REPLAY_PRIVATE_MANIFEST_V1','files':{'owned.py':A.OWNED_SHA}})
    before={f'strix-{i}':dict(pid=100+i,birth=200+i,boot='00000000-0000-0000-0000-000000000001',dropins=[]) for i in range(1,5)}
    for n in ('before.json','after.json','after-chat.json'):write(run/n,before)
    write(run/'production-chat.json',{'choices':[{'message':{'content':'42'},'finish_reason':'stop'}]})
    keys=('num_running_reqs','num_waiting_reqs','num_waiting_uncached_tokens','num_used_tokens','num_total_tokens','num_active_tokens','num_prealloc_ready_tokens')
    write(run/'idle-after-chat.json',{'loads':[{k:0 for k in keys}]})
    checks={k:True for k in ('unchanged_four_pid_birth_boots','exact_chat42','owned_cleanup_zero','complete_raw_collection_without_numerical_pass')}
    parent=write(run/'parent-result.json',dict(exit=0,failures=[],checks=checks,service_changed=False,caller_lock_required_until_return=True))
    zero={'status':'PASS','remaining_owned_descendants':[]}
    remote=write(run/'remote-result.json',dict(fixture_exit=0,execution_status='COMPLETED',cleanup=zero))
    gpu=write(data/'gpu.json',{})
    write(data/'fetch-manifest.json',{})
    for r in range(4):
        d=data/f'rank-{r}';d.mkdir();write(d/'report.json',{});(d/'replay.bin').write_bytes(b'only gate test, no numerical collection claim')
    outer=dict(status='COMPLETE_INDEPENDENT_COMPONENTS',failures=[],fd_closed_after_cleanup=True,
        results=[dict(out=str(run),component_exit=0,parent_result_sha256=parent['sha256'],remote_result_sha256=remote['sha256'],gpu_result_sha256=gpu['sha256'])],
        cleanup=dict(aggregate=dict(**zero,anchor_reservation_claim='NOT_ASSERTED'),individual_children=['boundary-replay'],
            lease=dict(same_open_description_EX=True,separate_shared_and_exclusive_opens_blocked=True)))
    outerref=write(outerdir/'result.json',outer)
    output=json.dumps(outer)+'\n'
    observed=dict(exit_code=0,chunk_id='exit',output=output)
    terminal=write(root/'terminal.json',dict(actual_tool_session=42,actual_exit_observation=observed))
    chunks=write(root/'chunks.json',[dict(chunk_id='launch',session_id=42,output=''),observed])
    evidence={str(p):A.file_sha(p) for d in (run,fixture,outerdir) for p in d.rglob('*') if p.is_file()}
    closure=write(root/'closure.json',dict(actual_tool_session=42,actual_exit_code=0,checks={'all_saved_checks':True},evidence_file_sha256=evidence))
    packet=dict(schema='GLM53_KDA_BOUNDARY_REPLAY_ROOT_ACTUAL_V1',actual_tool_session=42,actual_tool_exit=0,
        checks={'all_saved_checks':True},bound_manifest=manifest,parent_result=parent,outer_result=outerref,
        independent_closure=closure,actual_tool_terminal=terminal,actual_tool_chunks=chunks)
    packetref=write(root/'packet.json',packet)
    return fixture,run,manifest['sha256'],packetref,packet,closure


class SavedAnalysis(unittest.TestCase):
    def test_actual_assess_uses_wrapped_producer_identities(self):
        # Actual assess path: the strict capture reader's identities JSON is
        # {schema,ranks}, rather than an unwrapped numeric-key dictionary.
        with tempfile.TemporaryDirectory() as d:
            def write(path,value):
                raw=json.dumps(value).encode();path.write_bytes(raw)
                return {'path':str(path),'sha256':A.sha(raw)}
            root=Path(d);fixture=root/'fixture';fixture.mkdir();run=root/'run';run.mkdir()
            manifest=write(fixture/'manifest.json',{'files':{'owned.py':A.OWNED_SHA,'fetch.py':'1'*64}})
            write(fixture/'plan.json',{'runtime':'/source-only-runtime','bindings':{'completed_capture':{}}})
            data=run/'remote-evidence';data.mkdir();write(data/'fetch-manifest.json',{})
            for rank in range(4):
                directory=data/f'rank-{rank}';directory.mkdir();write(directory/'report.json',{'rank':rank})
                (directory/'replay.bin').write_bytes(b'')
            ids={'schema':'GLM53_KDA_BOUNDARY_EXPECTED_PRODUCERS_V1',
                 'ranks':{str(i):{'pid':100+i,'birth':200+i,'boot':'unit-test-only'} for i in range(4)}}
            values={'identities':ids,'capture_plan':{},'reader_report':{}}
            component=SimpleNamespace(source_plan=lambda:{'parameter_source':{},'arithmetic_source_sha256':{}})
            hosts=('strix-3','strix-4','strix-2','strix-1');seen=[]
            def read_rank(directory,plan,rank,identity):
                self.assertEqual(directory,fixture/'capture'/hosts[rank])
                self.assertIs(identity,ids['ranks'][str(rank)]);seen.append(rank);return {}
            reader=SimpleNamespace(read_rank=read_rank,analyze_rank=lambda *_:{'lifecycle_joins_exact':True})
            owned=SimpleNamespace(verify=lambda *_:(component,reader,values,{},{}),
                validate_output=lambda *_args,**_kwargs:{},HOSTS=hosts,RAW_TOTAL=551288832)
            fetch=SimpleNamespace(checked_local=lambda *_:None)
            with patch.object(A,'complete',return_value={}),patch.object(A,'load',side_effect=[owned,fetch]),\
                 patch.object(A,'rank_analysis',side_effect=lambda _raw,report,*_:report):
                result=A.assess(fixture,manifest['sha256'],run,{'source_only_test':True})
            self.assertEqual(seen,list(range(4)))
            self.assertEqual([r['rank'] for r in result['ranks']],list(range(4)))
            output=root/'compact.json'
            argv=['analyze.py','--fixture',str(fixture),'--manifest-sha256',manifest['sha256'],
                  '--run',str(run),'--root-receipt',str(root/'source-only.json'),
                  '--root-receipt-sha256','2'*64,'--out',str(output)]
            with patch.object(sys,'argv',argv),patch.object(A,'assess',return_value=result),redirect_stdout(io.StringIO()):
                self.assertEqual(A.main(),0)
            raw=output.read_bytes()
            self.assertEqual(json.loads(raw),result)
            self.assertEqual(raw.count(b'\n'),1)
            self.assertEqual(A.OUTPUT_LIMIT,128*1024**2)

    def test_hand_computed_bits_nonfinite_and_cross_dtype(self):
        a=bf16([0x3f80,0x4000,0,0x7fc1,0x7f80,0xff80],[6])
        b=bf16([0x3f81,0x3f80,0x8000,0xffc2,0xff80,0xff80],[6])
        r=A.compare(a,b)
        self.assertEqual(r['bits_differing'],5)
        self.assertEqual(r['finite_pairs'],3)
        self.assertEqual(r['finite_max_abs_delta'],1.)
        self.assertAlmostEqual(r['finite_rms_delta'],((1.+1/16384)/3.)**.5)
        self.assertEqual(r['signed_zero_differences'],1)
        self.assertEqual(r['nan_payload_or_sign_differing'],1)
        self.assertEqual(r['nonfinite_bits_differing'],2)
        self.assertEqual(r['nonfinite_class_differences'],1)
        self.assertEqual(r['reference_nan'],1)
        self.assertEqual(r['candidate_negative_infinity'],2)
        self.assertEqual(r['finite_steps_max'],128)
        self.assertEqual(r['first_bits_difference']['flat_index'],0)
        c=floats([1.,2.,0.,float('nan'),float('inf'),-float('inf')],'torch.float64',[6])
        cross=A.compare(c,a)
        self.assertIsNone(cross['bits_exact']);self.assertIsNone(cross['bits_differing'])
        self.assertIsNone(cross['nan_payload_or_sign_differing'])
        self.assertEqual(cross['finite_max_abs_delta'],0.)
        self.assertTrue(cross['numeric_equal_ignoring_both_nan_payloads_and_zero_sign'])
        self.assertEqual(A.number(float('nan')),'NaN')
        self.assertEqual(A.number(float('inf')),'+Infinity')
        json.dumps(r,allow_nan=False)

    def test_first_divergence_complete_253_positions_and_state(self):
        a=bf16([0x3f80]*(253*2),[1,253,1,2]);b=bf16([0x3f80]*(253*2),[1,253,1,2])
        raw=bytearray(b['raw']);struct.pack_into('<H',raw,2*(64*2+1),0x4000)
        b=A.blob(bytes(raw),b['dtype'],b['shape']);r=A.compare(a,b,positions=True)
        self.assertEqual(len(r['positions']),253)
        self.assertEqual(r['full']['bits_differing'],1)
        self.assertEqual(r['full']['first_bits_difference'],dict(flat_index=129,suffix_row=64,position=1088,element_in_row=1))
        self.assertEqual(r['positions'][64]['bits_differing'],1)
        self.assertEqual(r['positions'][-1]['position'],1276)
        x=floats([1.,-2.,3.,4.],'torch.float32',[1,1,2,2]);y=floats([1.,-1.,3.,4.],'torch.float64',[1,1,2,2])
        state=A.compare(x,y)
        self.assertEqual(state['finite_max_abs_delta'],1.)
        self.assertAlmostEqual(state['finite_relative_l2_delta'],(1/30)**.5)
        self.assertIsNone(state['first_numeric_difference']['position'])

    def test_raw_snapshot_dtype_shape_offset_hash_corruptions(self):
        raw=struct.pack('<4f',1.,2.,3.,4.)
        record=dict(offset=0,bytes=16,shape=[2,2],dtype='torch.float32',sha256=A.sha(raw))
        self.assertEqual(A.snapshot(raw,record)['raw'],raw)
        for mutate in (lambda r:r.__setitem__('offset',1),lambda r:r.__setitem__('bytes',15),
                       lambda r:r.__setitem__('shape',[2,3]),lambda r:r.__setitem__('dtype','torch.bfloat16'),
                       lambda r:r.__setitem__('sha256','0'*64),lambda r:r.__setitem__('offset',False)):
            changed=copy.deepcopy(record);mutate(changed)
            with self.assertRaises(ValueError):A.snapshot(raw,changed)
        with self.assertRaisesRegex(ValueError,'COMPARISON_SHAPE'):A.compare(bf16([0],[1]),bf16([0],[1,1]))

    def test_actual_terminal_chunks_and_completed_health_corruptions(self):
        with tempfile.TemporaryDirectory() as d:
            fixture,run,manifest,pin,packet,closure=completion_fixture(Path(d))
            result=A.complete(pin,fixture,run,manifest)
            self.assertEqual(result['actual_observation']['session'],42)
            sequence=0
            def changed(value):
                nonlocal sequence
                sequence+=1
                p=Path(d)/f'changed-{sequence}.json';p.write_text(json.dumps(value));return dict(path=str(p),sha256=A.file_sha(p))
            for mutate in (lambda p:p.__setitem__('actual_tool_exit',True),lambda p:p['checks'].__setitem__('all_saved_checks',False),
                           lambda p:p.__setitem__('bound_manifest',dict(path=str(fixture/'manifest.json'),sha256='0'*64))):
                bad=copy.deepcopy(packet);mutate(bad)
                with self.assertRaises(ValueError):A.complete(changed(bad),fixture,run,manifest)
            bad=json.loads(Path(packet['actual_tool_chunks']['path']).read_bytes());bad[-1]['output']='{}'
            cp=copy.deepcopy(packet);cp['actual_tool_chunks']=changed(bad)
            with self.assertRaisesRegex(ValueError,'FINAL_CHUNK'):A.complete(changed(cp),fixture,run,manifest)
            bad=json.loads(Path(packet['actual_tool_chunks']['path']).read_bytes());bad[0]['chunk_id']=bad[-1]['chunk_id']
            cp=copy.deepcopy(packet);cp['actual_tool_chunks']=changed(bad)
            with self.assertRaisesRegex(ValueError,'CHUNK_INVENTORY'):A.complete(changed(cp),fixture,run,manifest)
            bad=json.loads(Path(closure['path']).read_bytes());bad['evidence_file_sha256'].pop(str(run/'remote-evidence/rank-3/replay.bin'))
            cp=copy.deepcopy(packet);cp['independent_closure']=changed(bad)
            with self.assertRaisesRegex(ValueError,'INVENTORY_COVERAGE'):A.complete(changed(cp),fixture,run,manifest)
            (run/'remote-evidence/rank-0/replay.bin').write_bytes(b'corrupted bytes')
            with self.assertRaisesRegex(ValueError,'EVIDENCE_CHANGED'):A.complete(pin,fixture,run,manifest)

    def test_unbound_refusal_and_protected_output(self):
        with patch.object(A,'complete',side_effect=AssertionError('COMPLETION_READ_BEFORE_BINDING')):
            with self.assertRaisesRegex(ValueError,'UNBOUND'):A.assess(HERE,None,HERE,None)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'existing').write_bytes(b'keep')
            source=root/'protected';source.mkdir();(root/'alias').symlink_to(source,target_is_directory=True)
            for path in (root/'existing',source/'new',root/'alias/new',root/'../escape'):
                with self.assertRaises(ValueError):A.fresh_output(path,[source])
            self.assertEqual(A.fresh_output(root/'new',[source]),root/'new')
            self.assertEqual((root/'existing').read_bytes(),b'keep')
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_source_92_snapshot_joins_swaps_and_prefix_scope(self):
        # Existing adapter source fixture, not a new mirrored snapshot schema.
        base=HERE.parent/'glm53-kda-boundary-replay-owned-v1'
        T=load('existing_kda_92_fixture',base/'test-adapter.py')
        with tempfile.TemporaryDirectory() as d:
            directory=Path(d);report=T.numerical_report(directory)
            T.O.validate_rank(directory,report,T.C,0)
            report['capture_identity']={'unit_test_only':True}
            for row in report['recurrence']:
                row['generic_prefix_states_vs_FP64']={str(p):{'producer_only_example':p} for p in (64,128,192,253)}
            packets={}
            field=lambda raw,dtype,shape:dict(raw=raw,meta=dict(dtype=dtype,shape=shape))
            for i,case in enumerate(T.C.TARGETS):
                conv=field(struct.pack('<H',0x3f80+i)*(253*6144),'torch.bfloat16',[253,6144])
                core=field(struct.pack('<H',0x3f80+i)*(253*2048),'torch.bfloat16',[253,2048])
                state=field(struct.pack('<f',float(i))*(16*128*128),'torch.float32',[1,16,128,128])
                history=field(struct.pack('<H',0x3f80+i)*(3*6144),'torch.bfloat16',[1,3,6144])
                packets[case,'projection']=dict(fields={'qkv':conv})
                packets[case,'conv_output']=dict(fields={'conv_output':conv})
                packets[case,'core']=dict(fields={'core':core})
                packets[case,'initial']=dict(fields={'state':state,'history':history})
            data={'packets':packets}
            calls=[]
            def join_only(a,b,positions=False):
                calls.append((a['shape'],b['shape'],positions))
                self.assertEqual(a['shape'],b['shape'])
                return dict(reference_sha256=a['sha256'],candidate_sha256=b['sha256'],positions_requested=positions)
            with patch.object(A,'compare',side_effect=join_only):
                result=A.rank_analysis((directory/'replay.bin').read_bytes(),report,data,T.C)
            self.assertEqual((len(result['matched_conv']),len(result['recurrence']),len(result['cross_cohort_effects'])),(8,12,10))
            self.assertEqual(len(result['swap_interpretation']['state_change']),2)
            self.assertEqual(len(result['swap_interpretation']['operand_change']),2)
            self.assertEqual(sum('repeats' in r for r in result['recurrence']),6)
            self.assertEqual(sum('repeats' in r for r in result['matched_conv']),4)
            self.assertTrue(all('PRODUCER_METRICS_ONLY' in r['generic_prefix_states_vs_FP64']['scope'] for r in result['recurrence']))
            self.assertEqual(result['recurrence'][0]['generic_prefix_states_vs_FP64']['observations'],report['recurrence'][0]['generic_prefix_states_vs_FP64'])
            self.assertTrue(result['original_final_state'].startswith('NOT_CAPTURED'))
            self.assertFalse(result['numerical_pass'])
            self.assertGreater(sum(position for _,_,position in calls),100)
            self.assertEqual(result['matched_conv'][0]['whole_vs_captured']['reference_sha256'],A.sha(packets[T.C.TARGETS[0],'conv_output']['fields']['conv_output']['raw']))


if __name__=='__main__':unittest.main(verbosity=2)
