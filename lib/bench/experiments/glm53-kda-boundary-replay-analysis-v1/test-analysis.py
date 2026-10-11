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
    def test_packed_semantic_positions_preserve_special_value_and_bit_losses(self):
        peers=[dict(peer=0,rid_sha256='a'*64,row_start=0,extend=1,range=[3072,3073]),
               dict(peer=1,rid_sha256='b'*64,row_start=1,extend=2,range=[4096,4098])]
        a=bf16([0,0x7fc1,0x3f80,0x7f80,0x4000,0xff80],[3,2])
        b=bf16([0x8000,0xffc2,0x3f81,0xff80,0x4000,0xff80],[3,2])
        result=A.packed_compare(a,b,peers,axis=0)
        self.assertEqual(result['full'],A.compare(a,b))
        self.assertEqual([r['position'] for r in result['positions']],[3072,4096,4097])
        self.assertEqual([r['rid_sha256'] for r in result['positions']],['a'*64,'b'*64,'b'*64])
        self.assertEqual(result['positions'][0]['signed_zero_differences'],1)
        self.assertEqual(result['positions'][0]['nan_payload_or_sign_differing'],1)
        self.assertEqual(result['positions'][1]['nonfinite_class_differences'],1)
        self.assertEqual(result['positions'][1]['finite_max_abs_delta'],1/128)
        core=A.packed_compare(A.reshape(a,[1,3,1,2]),A.reshape(b,[1,3,1,2]),peers,axis=1)
        self.assertEqual(core['positions'],result['positions'])
        for mutate in (lambda p:p[1].__setitem__('row_start',0),lambda p:p[0].__setitem__('extend',2),
                       lambda p:p.pop(),lambda p:p[0].__setitem__('range',[3072,3072])):
            bad=copy.deepcopy(peers);mutate(bad)
            with self.assertRaises(ValueError):A.packed_compare(a,b,bad,axis=0)
        with self.assertRaises(ValueError):A.packed_compare(A.reshape(a,[3,1,2]),A.reshape(b,[3,1,2]),peers,axis=1)
        json.dumps(result,allow_nan=False)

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

    def test_packed_frontend_requires_explicit_source_complete_capture_and_wrapped_ids(self):
        with patch.object(A,'complete',side_effect=AssertionError('COMPLETION_BEFORE_EXPLICIT_PIN')):
            with self.assertRaisesRegex(ValueError,'EXPLICIT_OWNED'):
                A.assess(HERE,'1'*64,HERE,{},packed_owned_sha256='unbound')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture=root/'fixture';fixture.mkdir();run=root/'run';run.mkdir()
            owned_pin='2'*64
            (fixture/'manifest.json').write_text(json.dumps({'files':{'owned.py':owned_pin,'fetch.py':'3'*64}}))
            (fixture/'plan.json').write_text(json.dumps({'runtime':'/source-only','bindings':{'completed_capture':{}}}))
            data_root=run/'remote-evidence';data_root.mkdir();(data_root/'fetch-manifest.json').write_text('{}')
            for rank in range(4):
                directory=data_root/f'rank-{rank}';directory.mkdir()
                (directory/'report.json').write_text(json.dumps({'rank':rank}));(directory/'replay.bin').write_bytes(b'')
            ids={'schema':'GLM53_KDA_BOUNDARY_EXPECTED_PRODUCERS_V1','ranks':{str(r):{'source_only_identity':r} for r in range(4)}}
            qualified={'schema':'GLM53_KDA_PACKED_RANGE_SAVED_ANALYSIS_V1','status':'COMPLETE_PACKED_RANGE_COLLECTION_AND_EXACT_STATE_CHAIN',
                'collection_complete':True,'required_state_chain_joins_exact':True,'common_tp_cpu_packing_geometry':True}
            capture_plan={'schema':A.PACKED_CAPTURE_SCHEMA};values={'identities':ids,'capture_plan':capture_plan,'reader_report':qualified}
            seen=[];hosts=('strix-3','strix-4','strix-2','strix-1')
            def read_rank(path,plan,rank,identity):
                self.assertEqual(path,fixture/'capture'/hosts[rank]);self.assertIs(plan,capture_plan)
                self.assertIs(identity,ids['ranks'][str(rank)]);seen.append(rank);return {'rank':rank}
            reader=SimpleNamespace(read_rank=read_rank,analyze_rank=lambda *_:{'required_state_chain_joins_exact':True})
            component=SimpleNamespace(source_plan=lambda:{'parameter_source':{},'arithmetic_source_sha256':{}})
            owned=SimpleNamespace(verify=lambda *_:(component,reader,values,{},{}),HOSTS=hosts,validate_output=lambda *_args,**_kw:{})
            def checked_fetch(path,manifest,*,raw_max):
                self.assertEqual(path,data_root);self.assertEqual(manifest,{})
                self.assertEqual(raw_max,256*1024**2)
            fetch=SimpleNamespace(PACKED_RAW_MAX=256*1024**2,checked_local=checked_fetch)
            def analyze(_raw,report,data,_component,plan,*,reader):
                self.assertIs(plan,capture_plan);self.assertEqual(report['rank'],data['rank'])
                self.assertIs(reader,owned_reader)
                return {'rank':data['rank'],'snapshots':{'inventory':[],'bytes':0}}
            owned_reader=reader
            def invoke():
                with patch.object(A,'complete',return_value={}),patch.object(A,'load',side_effect=[owned,fetch]),\
                     patch.object(A,'packed_rank_analysis',side_effect=analyze):
                    return A.assess(fixture,A.file_sha(fixture/'manifest.json'),run,{},packed_owned_sha256=owned_pin)
            result=invoke()
            self.assertEqual(seen,list(range(4)));self.assertEqual(result['schema'],A.PACKED_SCHEMA)
            self.assertFalse(result['numerical_pass']);self.assertIs(result['captured_range_analysis'],qualified)
            for name in ('collection_complete','required_state_chain_joins_exact','common_tp_cpu_packing_geometry'):
                old=qualified[name];qualified[name]=False
                with self.assertRaisesRegex(ValueError,'COMPLETE_CAPTURE'):invoke()
                qualified[name]=old
            qualified['schema']='GLM53_KDA_CACHE_BOUNDARY_SAVED_ANALYSIS_V1'
            with self.assertRaisesRegex(ValueError,'COMPLETE_CAPTURE'):invoke()
        with patch.object(sys,'argv',['analyze.py','--packed-owned-sha256','2'*64]),redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError,'UNBOUND'):A.main()
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_private_copied_component_uses_explicit_authenticated_reader(self):
        # Exercise the actual private component's metadata frontend and spec,
        # without constructing any numerical replay output or native provider.
        original=HERE.parent/'glm53-kda-boundary-replay-v1'
        metadata=load('private_packed_analysis_metadata_fixture',original/'test-component.py')
        metadata.PackedFrontend.setUpClass()
        try:
            data=metadata.PackedFrontend.data;plan=metadata.PackedFrontend.plan
            with tempfile.TemporaryDirectory() as d:
                fixture=Path(d)/'fixture';component_dir=fixture/'component';component_dir.mkdir(parents=True)
                for name in ('component.py','plan.json'):
                    (component_dir/name).write_bytes((original/name).read_bytes())
                reader_path=fixture/'reader.py'
                reader_path.write_bytes((HERE.parent/'glm53-kda-cache-boundary-reader-v1/read.py').read_bytes())
                component=load('private_packed_analysis_actual_component',component_dir/'component.py')
                reader=load('private_packed_analysis_actual_reader',reader_path)
                self.assertEqual(A.file_sha(reader_path),component.PACKED_READER_SHA)
                self.assertFalse((fixture/'glm53-kda-cache-boundary-reader-v1/read.py').exists())
                with self.assertRaises(FileNotFoundError):component.packed_replay_inputs(data,plan)
                report=dict(schema=component.PACKED_REPLAY_SCHEMA,status='RUNNING_NOT_COMPLETED',rank=0,
                            capture_identity=data['identity'],capture_summary=data['summary'])
                with patch.object(component,'packed_replay_inputs',wraps=component.packed_replay_inputs) as inputs,\
                     patch.object(component,'packed_snapshot_spec',wraps=component.packed_snapshot_spec) as specs:
                    with self.assertRaisesRegex(ValueError,'PACKED_COMPLETE_BOUND_RANK_REPORT'):
                        A.packed_rank_analysis(b'',report,data,component,plan,reader=reader)
                    self.assertEqual(specs.call_count,1)
                    self.assertTrue(inputs.call_args_list)
                    self.assertTrue(all(call.kwargs['reader'] is reader for call in inputs.call_args_list))
                    self.assertIs(specs.call_args.kwargs['reader'],reader)
        finally:metadata.PackedFrontend.tearDownClass()
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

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


class PackedAnalysis(unittest.TestCase):
    """Actual CPU Writer/reader/spec packets; snapshot outputs are test data only."""
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory();root=Path(cls.temporary.name)
        T=load('existing_packed_writer_analysis_fixture',HERE.parent/'glm53-kda-cache-boundary-reader-v1/test-reader.py')
        T.PACKED_PRODUCER=HERE.parent/'glm53-kda-cache-boundary-v1/producer.py'
        T.PACKED_PRODUCER_SHA='0aaa32c30937bfac0296c1a7d823aa03772dd9d99efd8f905cb2c4531254c9c6'
        if A.file_sha(T.PACKED_PRODUCER)!=T.PACKED_PRODUCER_SHA:raise AssertionError('PINNED_CPU_WRITER_CHANGED')
        directory,cls.plan,identity=T.generate_packed(root)
        cls.R=T.R;cls.data=T.R.read_rank(directory,cls.plan,0,identity)
        cls.C=load('actual_optional_packed_component',HERE.parent/'glm53-kda-boundary-replay-v1/component.py')
        cls.raw,cls.specs,cls.report=cls.snapshots(cls.data,cls.plan)

    @classmethod
    def snapshots(cls,data,plan):
        specs=cls.C.packed_snapshot_spec(plan,data)
        packets=data['packets'];phase={c['phase']:c for c in plan['cases']}
        chunks=[];inventory=[];offset=0
        for spec in specs:
            if spec['scope']=='captured_invocation':
                key=(spec['case'],tuple(spec['range']))
                if spec['field']=='output':
                    stage='conv_output' if spec['lane']=='conv' else 'core'
                    field=packets[*key,stage]['fields'][stage]
                else:field=packets[*key,'final']['fields'][spec['field']]
            else:
                case=phase[spec['cohort'][0]];name=spec['field']
                if name in ('conv_output','core_output'):
                    stage='conv_output' if name=='conv_output' else 'core'
                    pieces=[cls.R.selected_rows(packets[case['label'],tuple(r),stage],stage) for r in case['ranges']]
                    field=dict(raw=b''.join(p['raw'] for p in pieces),meta=dict(dtype=spec['dtype'],shape=spec['shape']))
                else:
                    stage='initial' if name.startswith('carry_') and case['phase']=='B' else 'final'
                    range_=case['ranges'][0] if name.startswith('carry_') else case['ranges'][-1]
                    packet=packets[case['label'],tuple(range_),stage]
                    field=packet['fields'][name.split('_',1)[1]+'_'+str(packet['peer']['peer'])]
            if field['meta']['dtype']!=spec['dtype'] or list(field['meta']['shape'])!=spec['shape']:raise AssertionError('ACTUAL_SPEC_FIELD_JOIN')
            raw=field['raw']
            if spec['scope']=='identical_target' and spec['field']=='carry_state' and spec['repetition']==1:
                # Deliberate synthetic output loss: metadata/repeat analysis
                # must retain this changed carry rather than self-compare it.
                raw=struct.pack('<f',2.)+raw[4:]
            chunks.append(raw)
            inventory.append(dict(spec,rank=0,offset=offset,sha256=A.sha(raw)));offset+=len(raw)
        raw=b''.join(chunks)
        report=dict(schema=cls.C.PACKED_REPLAY_SCHEMA,status=cls.C.PACKED_COMPLETE_STATUS,rank=0,
            capture_identity=data['identity'],capture_summary=data['summary'],snapshots=dict(file='replay.bin',bytes=offset,
            maximum_bytes=cls.C.RAW_LIMIT,sha256=A.sha(raw),inventory=inventory))
        return raw,specs,report

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup();del cls.raw,cls.data

    @staticmethod
    def joined(a,b,*_args,**_kwargs):
        if a['shape']!=b['shape']:raise AssertionError('REAL_SPEC_SHAPE_JOIN')
        return dict(reference_sha256=a['sha256'],candidate_sha256=b['sha256'],shape=a['shape'],bits_exact=a['raw']==b['raw'])

    def test_actual_writer_dynamic_spec_allpeer_and_matched_control_references(self):
        with patch.object(A,'compare',side_effect=self.joined),patch.object(A,'packed_compare',side_effect=self.joined):
            result=A.packed_rank_analysis(self.raw,self.report,self.data,self.C,self.plan)
        self.assertEqual(len(self.specs),100);self.assertEqual(len(self.raw),244203520)
        self.assertEqual(len(result['captured_invocations']),6)
        self.assertEqual([r['invocation'] for r in result['captured_invocations']],[1,1,2,2,3,3])
        self.assertTrue(all(len(r['all_peer_final'])==4 for r in result['captured_invocations']))
        self.assertEqual(sum('repeats' in r for r in result['captured_invocations']),3)
        for row in result['captured_invocations']:
            key=(row['case'],tuple(row['range']))
            initial=self.data['packets'][*key,'initial']['fields']
            self.assertEqual(row['own_initial']['state_0']['sha256'],A.sha(initial['state_0']['raw']))
            self.assertEqual(row['conv_vs_captured']['reference_sha256'],A.sha(self.data['packets'][*key,'conv_output']['fields']['conv_output']['raw']))
            self.assertEqual(row['core_vs_captured']['reference_sha256'],A.sha(self.data['packets'][*key,'core']['fields']['core']['raw']))
        controls=result['identical_target_controls']
        self.assertEqual([r['cohort'] for r in controls],['A-concat-own-initial']*2+['B-whole-own-initial']*2)
        self.assertTrue(all(set(r['whole_vs_split'])=={'conv_output','core_output','final_state','final_history'} for r in controls))
        self.assertEqual(sum('repeats' in r for r in controls),2)
        self.assertEqual(sum('isolated_carry_vs_captured_packed_A1_final' in r for r in controls),2)
        self.assertTrue(all(set(r['carried_target'])=={'state','history'} for r in controls))
        self.assertTrue(all(set(value)=={'dtype','shape','bytes','sha256'} for r in controls for value in r['carried_target'].values()))
        for first,second in (controls[:2],controls[2:]):
            self.assertNotEqual(first['carried_target']['state']['sha256'],second['carried_target']['state']['sha256'])
            self.assertFalse(second['repeats']['split']['carry_state']['bits_exact'])
            self.assertEqual(second['repeats']['split']['carry_state']['candidate_sha256'],second['carried_target']['state']['sha256'])
        self.assertFalse(result['numerical_pass']);self.assertEqual(result['model_quality'],'UNASSESSED')

    def test_packed_partial_wrong_mapping_hash_and_identity_refused(self):
        changes=(lambda r:r.__setitem__('status','RUNNING'),lambda r:r.__setitem__('rank',True),
            lambda r:r.__setitem__('capture_identity',{}),lambda r:r['snapshots']['inventory'].pop(),
            lambda r:r['snapshots']['inventory'][0].__setitem__('offset',1),
            lambda r:r['snapshots']['inventory'][0].__setitem__('range',[3328,3869]),
            lambda r:r['snapshots']['inventory'][0].__setitem__('sha256','0'*64))
        for change in changes:
            report=copy.deepcopy(self.report);change(report)
            with self.assertRaises(ValueError):A.packed_rank_analysis(self.raw,report,self.data,self.C,self.plan)
        data=copy.deepcopy(self.data)
        case=self.plan['cases'][0];key=(case['label'],tuple(case['ranges'][1]),'initial')
        field=data['packets'][key]['fields']['state_'+str(data['packets'][key]['peer']['peer'])]
        field['raw']=struct.pack('<f',2.)+field['raw'][4:]
        with self.assertRaisesRegex(ValueError,'EXACT_STATE_CHAIN'):A.packed_rank_analysis(self.raw,self.report,data,self.C,self.plan)

    def test_actual_writer_two_peers_varying_rows_membership_and_order(self):
        # Restrict the existing actual-Writer protocol fixture to two registered
        # peers per invocation. This is CPU test geometry, not an observed run.
        T=load('two_peer_packed_writer_fixture',HERE.parent/'glm53-kda-cache-boundary-reader-v1/test-reader.py')
        T.PACKED_PRODUCER=HERE.parent/'glm53-kda-cache-boundary-v1/producer.py'
        T.PACKED_PRODUCER_SHA='0aaa32c30937bfac0296c1a7d823aa03772dd9d99efd8f905cb2c4531254c9c6'
        original_context,original_plan,original_tensor,original_indices=T.packed_context,T.make_packed_plan,T.tensor,T.index_tensor
        logical=[None]
        def registered_plan(*args):
            with patch.object(T,'packed_context',original_context):return original_plan(*args)
        def two_peers(*args):
            context,ids,positions,slots=original_context(*args)
            order={1:[0,1],2:[2,0],3:[0,2]}[context['invocation']]
            original=context['peers'];ids=[v for i in order for v in ids[original[i]['row_start']:original[i]['row_start']+original[i]['extend']]]
            positions=[v for i in order for v in positions[original[i]['row_start']:original[i]['row_start']+original[i]['extend']]]
            slots=[slots[i] for i in order];context['peers']=[original[i] for i in order];start=0
            for i,peer in enumerate(context['peers']):peer['peer']=i;peer['row_start']=start;start+=peer['extend']
            logical[0]=start;context['logical_tokens']=context['physical_tokens']=start
            return context,ids,positions,slots
        def sized_tensor(shape,dtype='torch.bfloat16',**kwargs):
            if kwargs.get('raw') is not None and dtype=='torch.bfloat16' and 1024 in shape:
                shape=tuple(logical[0] if n==1024 else n for n in shape)
            return original_tensor(shape,dtype,**kwargs)
        def sized_indices(values,dtype='torch.int64'):
            if dtype=='torch.int32' and values[-1]==1024:values=[*values[:-1],logical[0]]
            return original_indices(values,dtype)
        with tempfile.TemporaryDirectory() as d,patch.object(T,'make_packed_plan',registered_plan),\
             patch.object(T,'packed_context',two_peers),patch.object(T,'tensor',sized_tensor),patch.object(T,'index_tensor',sized_indices):
            directory,plan,identity=T.generate_packed(Path(d),peer_order=[0,1])
            data=T.R.read_rank(directory,plan,0,identity);raw,specs,report=self.snapshots(data,plan)
            with patch.object(A,'compare',side_effect=self.joined),patch.object(A,'packed_compare',side_effect=self.joined):
                result=A.packed_rank_analysis(raw,report,data,self.C,plan)
        self.assertEqual(len(specs),76);self.assertEqual(len(raw),198868992)
        firsts=result['captured_invocations'][::2]
        self.assertEqual([r['context']['logical_tokens'] for r in firsts],[512,702,872])
        self.assertEqual([r['context']['peers'][0]['case'] for r in firsts],[None,'forced-A','forced-B'])
        self.assertTrue(all(len(r['all_peer_final'])==2 for r in result['captured_invocations']))
        self.assertEqual(len(result['identical_target_controls']),4)


if __name__=='__main__':unittest.main(verbosity=2)
