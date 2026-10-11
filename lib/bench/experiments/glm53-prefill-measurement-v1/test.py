#!/usr/bin/env python3
"""Pinned actual-source CPU controls; no Torch/GPU imports or HTTP requests."""
import ast
from collections import deque
from contextlib import contextmanager, nullcontext
import copy
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import typing
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('measurement_tested',HERE/'measure.py')
M=importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
ROOT=Path(M.NSR2)/'lib/python3.13/site-packages/sglang'


def source(relative):
    path=ROOT/relative
    assert M.sha(path)==M.plan()['source_pins'][str(path)]
    return ast.parse(path.read_bytes())


def actual_method(relative,name,namespace):
    matches=[n for n in ast.walk(source(relative)) if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(matches)==1
    node=copy.deepcopy(matches[0])
    for arg in (*node.args.posonlyargs,*node.args.args,*node.args.kwonlyargs):
        arg.annotation=None
    node.returns=None
    node.decorator_list=[]
    exec(compile(ast.Module([node],type_ignores=[]),relative,'exec'),namespace)
    return namespace[name]


class Controls(unittest.TestCase):
    def test_native_first_output_actual_transport_and_parser(self):
        inputs=M.G/'codex/nsr2-cache-depth-bridge-root/nsr2-cold114990-input-ids-v1.json'
        pin='cd0083e2271cfddb868fd0ce06376194ccdd13c346dff76eb3ff67241c77ca8c'
        self.assertEqual(M.sha(inputs),pin)
        ids=json.loads(inputs.read_bytes())['input_ids']
        lp=-__import__('math').log(M.VOCAB_SIZE)
        info=dict(tp_size=4,pp_size=1,dp_size=1,enable_metrics=True,enable_metrics_for_all_schedulers=True,
            enable_cache_report=True,context_length=131072,mem_fraction_static=.75,chunked_prefill_size=1024,
            max_running_requests=4,prefill_decode_interval=0,enable_mixed_chunk=False,disable_overlap_schedule=False,
            disable_radix_cache=False,page_size=64,speculative_algorithm=None,max_total_tokens=131072,
            cuda_graph_config={'prefill':{'backend':'disabled'},'decode':{'backend':'full','bs':[1,2,4]}})
        real_load=M.load;observed=[];locks=[];matched_reports=[];matched_bodies=[]
        def load(name,path):
            if name=='prefill_existing_lock':return NS(lock_attested=lambda:locks.append('same inherited EX stub'))
            return real_load(name,path)
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(M,'NATIVE_FIRST_OUTPUT',True),patch.object(M,'FIRST_OUTPUT_INPUTS',str(inputs)), \
             patch.object(M,'FIRST_OUTPUT_INPUTS_SHA',pin),patch.object(M,'LABEL','codex-prefill-native-cpu'), \
             patch.object(M,'SEMANTIC_NONCE','codex-prefill-native-shared-cpu'), \
             patch.object(M,'RUNTIME',M.NSR2),patch.object(M,'SERVE',M.PRODUCTION_SERVE), \
             patch.object(M,'STAGE',str(M.G/'runs/codex-nsr2-diagnostic-runtime-stage-v1/result.json')), \
             patch.object(M,'STAGE_SHA','cfc49703f9a4bfe0d09cf9bc25d4b1e570875c6762c76576bdbe28d83bc55c5f'), \
             patch.object(M,'load',load):
            for case in ('ok','eos','chunk4096','cached','boolean_cache','count','missing_vector','duplicate_id','nan','unnormalized',
                         'selected_misaligned','top_misaligned','abort','wrong_config','boolean_graph_bucket'):
                output=Path(temporary)/(case+'.json');posts=[]
                def transport(request,timeout):
                    url=request.full_url if hasattr(request,'full_url') else request
                    if url.endswith('/server_info'):
                        self.assertEqual(timeout,10);value=copy.deepcopy(info)
                        if case=='wrong_config':value['prefill_decode_interval']=4
                        if case=='chunk4096':value['chunked_prefill_size']=4096
                        if case=='boolean_graph_bucket':value['cuda_graph_config']['decode']['bs'][0]=True
                    elif url.endswith('/v1/loads?include=core,spec'):
                        self.assertEqual(timeout,5);value={'loads':[dict.fromkeys(M.IDLE_KEYS,0)]}
                    else:
                        self.assertEqual(url,'http://192.168.23.25:31041/generate');self.assertEqual(timeout,600)
                        self.assertEqual(request.get_method(),'POST');body=json.loads(request.data);posts.append(body)
                        self.assertEqual(body['input_ids'],ids)
                        self.assertEqual(body['rid'],'codex-prefill-native-shared-cpu-native-first-output')
                        self.assertEqual(body['cache_salt'],'codex-prefill-native-shared-cpu-native-first-output-cache')
                        self.assertEqual(body['sampling_params'],dict(max_new_tokens=1,temperature=1.,top_p=.95,
                            top_k=-1,min_p=0.,frequency_penalty=0.,presence_penalty=0.,repetition_penalty=1.,ignore_eos=False))
                        self.assertEqual(set(body),{'input_ids','rid','cache_salt','stream','sampling_params','return_logprob',
                            'logprob_start_len','top_logprobs_num','token_ids_logprob','return_text_in_logprobs'})
                        self.assertIs(body['stream'],False);self.assertIs(body['return_logprob'],True)
                        self.assertEqual((body['logprob_start_len'],body['top_logprobs_num']),(-1,3))
                        self.assertIs(body['return_text_in_logprobs'],False)
                        self.assertEqual(body['token_ids_logprob'],list(range(M.VOCAB_SIZE)))
                        meta={'prompt_tokens':114990,'completion_tokens':1,'cached_tokens':0,
                            'finish_reason':{'type':'stop' if case=='eos' else 'length'},
                            'output_token_logprobs':[[lp,7]],'output_top_logprobs':[[[lp,0],[lp,1],[lp,2]]],
                            'output_token_ids_logprobs':[[[lp,i] for i in range(M.VOCAB_SIZE)]]}
                        if case=='cached':meta['cached_tokens']=1024
                        if case=='boolean_cache':meta['cached_tokens']=False
                        if case=='count':meta['completion_tokens']=2
                        if case=='missing_vector':meta['output_token_ids_logprobs'][0].pop()
                        if case=='duplicate_id':meta['output_token_ids_logprobs'][0][-1][1]=0
                        if case=='nan':meta['output_token_ids_logprobs'][0][0][0]=float('nan')
                        if case=='unnormalized':meta['output_token_ids_logprobs'][0][0][0]=0.
                        if case=='selected_misaligned':meta['output_token_logprobs'][0][0]-=1.
                        if case=='top_misaligned':meta['output_top_logprobs'][0][2][0]-=1.
                        if case=='abort':meta['finish_reason']={'type':'abort'}
                        value={'output_ids':[7],'meta_info':meta}
                    observed.append(url)
                    return io.BytesIO(json.dumps(value).encode())
                with patch.object(M.urllib.request,'urlopen',transport), \
                     patch.object(M,'PREFILL_CHUNK',4096 if case=='chunk4096' else None):
                    if case in ('ok','eos','chunk4096'):
                        with patch.object(M,'LABEL','codex-prefill-native-fresh-'+case):result=M.native_first_output(output)
                        matched_reports.append(result);matched_bodies.append(posts[0])
                        self.assertEqual(json.loads(output.read_bytes()),result)
                        self.assertEqual(result['prompt_tokens'],114990)
                        self.assertEqual(result['input_ids_sha256'],M.FIRST_OUTPUT_ID_SHA)
                        self.assertEqual(len(result['output_vocab_logprobs'][0]),154880)
                        self.assertIs(result['timing_qualification'],False)
                        self.assertEqual(result['model_quality'],'UNASSESSED')
                        self.assertEqual(result['server_scope']['chunked_prefill_size'],4096 if case=='chunk4096' else 1024)
                        self.assertFalse(any(k in result for k in ('ttft_s','request_wall_s','input_tok_per_ttft_s')))
                    else:
                        with self.assertRaises((AssertionError,ValueError)):M.native_first_output(output)
                        self.assertFalse(output.exists())
                self.assertEqual(len(posts),0 if case in ('wrong_config','boolean_graph_bucket') else 1)
        self.assertEqual(len(locks),15)
        self.assertEqual(sum(url.endswith('/generate') for url in observed),13)
        self.assertEqual(matched_bodies[0],matched_bodies[1])
        self.assertEqual(matched_bodies[0],matched_bodies[2])
        for field in ('rid_sha256','cache_salt_sha256','request_body_sha256'):
            self.assertEqual(matched_reports[0][field],matched_reports[1][field])
            self.assertEqual(matched_reports[0][field],matched_reports[2][field])

    def test_native_first_output_preaction_refusals(self):
        inputs=M.G/'codex/nsr2-cache-depth-bridge-root/nsr2-cold114990-input-ids-v1.json'
        pin='cd0083e2271cfddb868fd0ce06376194ccdd13c346dff76eb3ff67241c77ca8c'
        with tempfile.TemporaryDirectory() as temporary,patch.object(M,'load',side_effect=AssertionError('NO_LOCK_OR_HTTP_IMPORT')):
            out=Path(temporary)/'not-created.json'
            for flag in (1,0,'1',None):
                with patch.object(M,'NATIVE_FIRST_OUTPUT',flag):
                    with self.assertRaisesRegex(ValueError,'NATIVE_FIRST_OUTPUT_BOOLEAN'):M.native_first_output(out)
            with patch.object(M,'NATIVE_FIRST_OUTPUT',True):
                with self.assertRaisesRegex(ValueError,'FIRST_OUTPUT_INPUTS_UNBOUND'):M.native_first_output(out)
                with patch.object(M,'FIRST_OUTPUT_INPUTS',str(inputs)):
                    with self.assertRaisesRegex(ValueError,'FIRST_OUTPUT_INPUTS_ALL_OR_NONE'):M.native_first_output(out)
                with patch.object(M,'FIRST_OUTPUT_INPUTS',str(inputs)),patch.object(M,'FIRST_OUTPUT_INPUTS_SHA','0'*64):
                    with self.assertRaisesRegex(ValueError,'FIRST_OUTPUT_INPUTS_PIN'):M.native_first_output(out)
                bad=Path(temporary)/'bad.json';bad.write_text(json.dumps({'input_ids':[0]*114990}))
                with patch.object(M,'FIRST_OUTPUT_INPUTS',str(bad)),patch.object(M,'FIRST_OUTPUT_INPUTS_SHA',M.sha(bad)):
                    with self.assertRaisesRegex(ValueError,'FIRST_OUTPUT_EXACT_OMP_IDS'):M.native_first_output(out)
                with patch.object(M,'FIRST_OUTPUT_INPUTS',str(inputs)),patch.object(M,'FIRST_OUTPUT_INPUTS_SHA',pin):
                    with self.assertRaisesRegex(ValueError,'ROOT_BINDINGS_UNBOUND'):M.native_first_output(out)
            self.assertFalse(out.exists())

    def test_native_first_output_counter_completion_has_no_timing(self):
        inputs=M.G/'codex/nsr2-cache-depth-bridge-root/nsr2-cold114990-input-ids-v1.json'
        pin='cd0083e2271cfddb868fd0ce06376194ccdd13c346dff76eb3ff67241c77ca8c'
        lp=-__import__('math').log(154880)
        with patch.object(M,'NATIVE_FIRST_OUTPUT',True),patch.object(M,'FIRST_OUTPUT_INPUTS',str(inputs)), \
             patch.object(M,'FIRST_OUTPUT_INPUTS_SHA',pin),patch.object(M,'SEMANTIC_NONCE','codex-prefill-native-shared-cpu'):
            spec=M.first_output_plan(require_bound=True)
            request=dict(schema='GLM53_PREFILL_NATIVE_FIRST_OUTPUT_V1',cached_tokens=0,uncached_tokens=114990,
                input_ids_sha256=M.FIRST_OUTPUT_ID_SHA,prompt_tokens=114990,completion_tokens=1,
                input_ids_source=spec['input_ids'],sampling_params=spec['sampling_params'],timing_qualification=False,
                rid_sha256=hashlib.sha256((spec['request_identity_base']+'-native-first-output').encode()).hexdigest(),
                cache_salt_sha256=hashlib.sha256((spec['request_identity_base']+'-native-first-output-cache').encode()).hexdigest(),
                output_ids=[7],output_logprobs=[lp],output_top_logprobs=[[[lp,0],[lp,1],[lp,2]]],
                output_vocab_logprobs=[[lp]*154880])
            before={};after={};repeat={}
            for host,(rank,_) in M.HOSTS.items():
                values={f'sglang:prefill_effective_tokens_total|{tag}':0 for tag in ('input','device_hit','host_hit','storage_hit')}
                before[host]=dict(schema='GLM53_PREFILL_NODE_METRICS_V1',host=host,rank=rank,node_local_exporter=True,
                                  captured_epoch_s=1.,values=values)
                after[host]=copy.deepcopy(before[host]);after[host]['captured_epoch_s']=2.
                after[host]['values'].update({'sglang:prefill_effective_tokens_total|input':114990,
                    'sglang:per_stage_req_latency_seconds_count|prefill_forward':1,
                    'sglang:cuda_graph_passes_total|prefill_none':113})
                repeat[host]=copy.deepcopy(after[host]);repeat[host]['captured_epoch_s']=3.
            result=M.first_output_completion(before,after,repeat,request)
            self.assertEqual(len(result['ranks']),4);self.assertIs(result['timing_qualification'],False)
            self.assertEqual(result['diagnostic_kind'],'native-cold-prefix-first-distribution')
            self.assertFalse(any('seconds' in k or 'ttft' in k for k in result))
            for field,wrong in (('sglang:prefill_effective_tokens_total|input',114989),
                                ('sglang:cuda_graph_passes_total|prefill_none',112),
                                ('sglang:prefill_effective_tokens_total|device_hit',1)):
                a=copy.deepcopy(after);r=copy.deepcopy(repeat)
                for packet in (a['strix-3'],r['strix-3']):packet['values'][field]=wrong
                with self.assertRaises(ValueError):M.first_output_completion(before,a,r,request)
            with patch.object(M,'PREFILL_CHUNK',4096):
                selected=dict(request,server_scope={'chunked_prefill_size':4096})
                a=copy.deepcopy(after);r=copy.deepcopy(repeat)
                for host in M.HOSTS:
                    for packet in (a[host],r[host]):packet['values']['sglang:cuda_graph_passes_total|prefill_none']=29
                completed=M.first_output_completion(before,a,r,selected)
                self.assertEqual([row['eager_prefill_batches'] for row in completed['ranks']],[29]*4)
                self.assertIs(completed['timing_qualification'],False)
                with self.assertRaisesRegex(ValueError,'ONE_ISOLATED_COLD_NATIVE_PREFILL'):
                    M.first_output_completion(before,after,repeat,selected)
                for wrong in (None,True,'4096',1024):
                    invalid=dict(selected,server_scope={'chunked_prefill_size':wrong})
                    with self.assertRaisesRegex(ValueError,'SAVED_PREFILL_CHUNK_MISMATCH'):
                        M.first_output_completion(before,a,r,invalid)
            bad=copy.deepcopy(request);bad['output_logprobs'][0]-=1.
            with self.assertRaisesRegex(ValueError,'NATIVE_SAVED_SELECTED_ALIGNMENT'):
                M.first_output_completion(before,after,repeat,bad)
            bad=copy.deepcopy(request);bad['output_top_logprobs'][0][2][0]-=1.
            with self.assertRaisesRegex(ValueError,'NATIVE_SAVED_TOP_ALIGNMENT'):
                M.first_output_completion(before,after,repeat,bad)
            for key in ('rid_sha256','cache_salt_sha256'):
                bad=copy.deepcopy(request);bad[key]='0'*64
                with self.assertRaisesRegex(ValueError,'NATIVE_FIRST_OUTPUT_REPORT'):
                    M.first_output_completion(before,after,repeat,bad)

    def test_actual_timer_fifo_drain_without_synchronize(self):
        events=[]
        class Event:
            def __init__(self,**kwargs):
                self.ready=False
                self.kwargs=kwargs
                events.append(self)
            def record(self): pass
            def query(self): return self.ready
            def elapsed_time(self,end):
                self.assert_ready=end.ready
                assert self.assert_ready
                return 70.
            def synchronize(self): raise AssertionError('new synchronize forbidden')
        ns=dict(torch=NS(cuda=NS(Event=Event)),deque=deque,contextmanager=contextmanager,
                nullcontext=nullcontext,dataclass=dataclass,**vars(typing))
        tree=source('srt/utils/device_timer.py')
        tree.body=[n for n in tree.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
        exec(compile(tree,'pinned-device-timer','exec'),ns)
        records=[]
        timer=ns['DeviceTimer'](lambda **kw:records.append(kw))
        with timer.wrap(dict(category='extend')): pass
        with timer.wrap(dict(category='extend')): pass
        events[3].ready=True
        timer._report()
        self.assertEqual(records,[])  # FIFO head blocks a later completed event.
        self.assertEqual(len(timer._intervals),2)
        events[1].ready=True
        timer._report()
        self.assertEqual(records,[dict(t=.07,category='extend')]*2)
        self.assertEqual(len(timer._intervals),0)

    def test_actual_step_filter_is_not_a_work_counter(self):
        fn=actual_method('srt/managers/scheduler.py','_record_step_counters',
                         dict(STEP_MAX_US=2_000_000,is_health_check_generate_req=lambda _:False))
        mode=NS(is_extend_without_speculative=lambda:True,is_decode=lambda:False,is_target_verify=lambda:False)
        obj=NS(_prev_step=None,total_prefill_busy_us=0,total_prefill_uncached_tokens=0)
        def call(index,ts,tokens=1024,gap=False):
            fn(obj,NS(forward_mode=mode,reqs=[object()],forward_iter=index,launch_ts=ts,
                      extend_num_tokens=tokens,after_idle_gap=gap),None)
        call(1,1.)
        call(2,1.25,gap=True)
        call(3,3.25)  # Exactly 2s is rejected even though current tokens exist.
        self.assertEqual((obj.total_prefill_busy_us,obj.total_prefill_uncached_tokens),(0,0))
        call(4,3.5,tokens=77)
        self.assertEqual((obj.total_prefill_busy_us,obj.total_prefill_uncached_tokens),(250000,77))
        # The first, idle-separated and >=2s forwards all did uncounted work.

    def test_actual_whole_prefill_window_keeps_first_admission(self):
        tree=source('srt/observability/req_time_stats.py')
        classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('RequestStageConfig','RequestStage')]
        ns=dict(dataclass=dataclass,time=NS(perf_counter=lambda:99.),
                DisaggregationMode=NS(NULL='null',DECODE='decode'),convert_time_to_realtime_ns=lambda t:int(t*1e9))
        exec(compile(ast.Module(classes,type_ignores=[]),'pinned-request-stage','exec'),ns)
        entry=actual_method('srt/observability/req_time_stats.py','set_forward_entry_time',ns)
        chunk=actual_method('srt/observability/req_time_stats.py','set_last_chunked_prefill_finish_time',ns)
        finish=actual_method('srt/observability/req_time_stats.py','set_prefill_finished_time',ns)
        observed=[]
        obj=NS(forward_entry_time=0.,last_forward_entry_time=0.,prefill_finished_time=0.,
               last_prefill_finished_time=0.,last_chunked_prefill_finish_time=0.,last_decode_scheduled_time=0.,
               wait_queue_entry_time=.5,enable_metrics=True,disagg_mode='null',
               metrics_collector=NS(observe_queue_time=lambda _:None),get_queueing_time=lambda:.5,
               trace_ctx=NS(tracing_enable=False,trace_slice_start=lambda *_:None),
               observe_per_stage_req_latency=lambda stage,t:observed.append((stage.stage_name,t)),
               trace_slice=lambda *_:None)
        entry(obj,1.)
        chunk(obj,2.)
        entry(obj,3.)
        finish(obj,5.)
        finish(obj,8.)
        self.assertEqual(obj.last_forward_entry_time,1.)
        self.assertEqual([t for name,t in observed if name=='prefill_forward'],[4.])
        self.assertEqual([t for name,t in observed if name=='chunked_prefill'],[1.])

    def test_actual_usage_and_four_exporter_refusals(self):
        tree=source('srt/entrypoints/openai/usage_processor.py')
        tree.body=[n for n in tree.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
        ns=dict(PromptTokensDetails=NS,UsageInfo=NS,**vars(typing))
        exec(compile(tree,'pinned-stream-usage','exec'),ns)
        U=ns['UsageProcessor']
        zero=U.calculate_streaming_usage({0:1024},{0:0},{0:1},{0:0},1,True)
        hit=U.calculate_streaming_usage({0:1024},{0:0},{0:1},{0:576},1,True)
        disabled=U.calculate_streaming_usage({0:1024},{0:0},{0:1},{0:576},1,False)
        self.assertIsNone(zero.prompt_tokens_details)
        self.assertEqual(hit.prompt_tokens_details.cached_tokens,576)
        self.assertIsNone(disabled.prompt_tokens_details)  # Null without observed flag proves nothing.
        b,a,c={},{},{}
        for host,(rank,_) in M.HOSTS.items():
            labels=f'model_name="glm-5.3-flash",engine_type="unified",tp_rank="{rank}",pp_rank="0",moe_ep_rank="0"'
            text='\n'.join(f'sglang:prefill_effective_tokens_total{{{labels},mode="{mode}"}} 0'
                           for mode in ('input','device_hit','host_hit','storage_hit'))
            values=M.samples(text,rank)
            b[host]=dict(schema='GLM53_PREFILL_NODE_METRICS_V1',host=host,rank=rank,
                         node_local_exporter=True,captured_epoch_s=1.,values=values)
            a[host]=copy.deepcopy(b[host]);a[host]['captured_epoch_s']=3.
            a[host]['values'].update({'sglang:prefill_effective_tokens_total|input':1024,
                                     'sglang:forward_execution_seconds_total|extend':1.,
                                     'sglang:per_stage_req_latency_seconds_sum|prefill_forward':1.2,
                                     'sglang:per_stage_req_latency_seconds_count|prefill_forward':1.,
                                     'sglang:cuda_graph_passes_total|prefill_none':1.})
            c[host]=copy.deepcopy(a[host]);c[host]['captured_epoch_s']=4.
        request=dict(schema='GLM53_PREFILL_COLD_REQUEST_V1',cached_tokens=0,uncached_tokens=1024,
                     prompt_tokens=1024,ttft_s=1.5)
        good=M.assess(b,a,c,request)
        self.assertEqual(len(good['ranks']),4)
        self.assertFalse(good['event_queue_empty_observed'])
        self.assertFalse(good['ranks'][0]['retraction_series_observed'])
        for mutate in ('missing_rank','wrong_rank','reset','unstable','wrong_tokens'):
            changed=copy.deepcopy(a)
            if mutate=='missing_rank':changed.pop('strix-2')
            elif mutate=='wrong_rank':changed['strix-4']['rank']=0
            elif mutate=='reset':changed['strix-4']['values']['sglang:forward_execution_seconds_total|extend']=-1.
            elif mutate=='unstable':changed['strix-4']['values']['sglang:forward_execution_seconds_total|extend']=2.
            else:changed['strix-4']['values']['sglang:prefill_effective_tokens_total|input']=1023
            with self.assertRaises(ValueError):M.assess(b,changed,c,request)
        with self.assertRaises(ValueError):M.samples(text,0)  # text is native TP3, not central TP0.
        with self.assertRaises(ValueError):M.samples(text.replace(' 0',' NaN'),3)

    def test_optional_wmma_exact_source_and_closed_stage_gate(self):
        assets=HERE.parent/'glm53-nsr2-forced-reference-v2'
        auditor=M.load('wmma_measurement_source_CPU',assets/'package-source.py')
        profile=json.loads((assets/'profile.json').read_bytes())
        source_proof=M.plan()['optional_moe_wmma']['source_proof']
        self.assertEqual(source_proof,{'enabled':True,**{k:profile['moe_wmma'][k] for k in
            ('patch_sha256','baseline_sources_sha256','patched_sources_sha256')}})
        with tempfile.TemporaryDirectory(prefix='wmma-measurement-CPU-') as tmp:
            root=Path(tmp);runtime=root/'runtime';serve=root/'serve';stage_path=root/'stage/result.json'
            site='lib/python3.13/site-packages/'
            for name in auditor.WMMA_SOURCES:
                destination=runtime/site/name;destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_bytes((Path(M.NSR2)/site/name).read_bytes())
            patch_path=assets.parents[3]/'pkgs/sglang/glm53/patches/0016-glm53-moe-wmma-prefill.patch'
            auditor.exact_wmma_patch(runtime,patch_path,profile)
            launcher=serve/'bin/glm53-serve';launcher.parent.mkdir(parents=True)
            launcher.write_bytes(Path(M.PRODUCTION_SERVE+'/bin/glm53-serve').read_bytes().replace(
                M.NSR2.encode(),str(runtime).encode()))
            package=runtime/'share/nsr2-forced-reference';package.mkdir(parents=True)
            changed={site+n for n in auditor.CHANGED+auditor.WMMA_SOURCES}
            proof=dict(schema='GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1',
                status='PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE',baseline_runtime=M.NSR2,
                candidate_runtime=str(runtime),moe_wmma=source_proof,changed_python_files=sorted(changed),
                added_python_files=[site+auditor.ADDED,site+auditor.WMMA_ADDED],
                library_bytes_identical={})  # Deliberately CPU fixture; no package/build attestation.
            cpu=dict(schema='GLM53_NSR2_FORCED_REFERENCE_INSTALLED_CPU_V1',
                status='PASS_INSTALLED_ACTUAL_METHOD_AND_EXACT_NSR2_SOURCE_CPU',runtime=str(runtime),
                baseline=M.NSR2,correspondence=proof,GPU_initialization_selection_sync_forbidden=True,
                moe_wmma={'status':'PASS_ACTUAL_SOURCE_DISPATCH_CPU_STUBS_ONLY'})
            proof_path=package/'correspondence.json';cpu_path=package/'installed-cpu.json'
            proof_path.write_text(json.dumps(proof));cpu_path.write_text(json.dumps(cpu))
            pins={str(runtime/site/n):p for n,p in source_proof['patched_sources_sha256'].items()}
            pins.update({str(p):M.sha(p) for p in (proof_path,cpu_path,launcher)})
            source=dict(runtime=str(runtime),copy_store_path=str(serve),binding_plan_sha256='1'*64,file_pins=pins)
            lease=dict(device=41,inode=123,inherited_fd=4,same_open_description_EX=True,
                       separate_shared_and_exclusive_opens_blocked=True)
            stage=dict(schema='GLM53_NSR2_DIAGNOSTIC_RUNTIME_STAGE_RESULT_V1',
                status='PINNED_NSR2_DIAGNOSTIC_RUNTIME_STAGED',failures=[],same_four_production_identities=True,
                changes_to_serving=False,GPU_or_RDMA_initialization=False,copy_store_path=str(serve),
                binding_plan_sha256='1'*64,verified_hosts={h:{'files':{p:True for p in pins}} for h in M.HOSTS},
                owned_closure={'cleanup':{'status':'PASS','remaining_owned_descendants':[]},'lease':lease})
            stage_path.parent.mkdir();(stage_path.parent/'source-plan.json').write_text(json.dumps(source))
            (stage_path.parent/'lease-acquired.json').write_text(json.dumps(lease))
            def save():stage_path.write_text(json.dumps(stage))
            save()
            for flag in ('0','1'):
                with patch.object(M,'MOE_WMMA',flag):
                    self.assertEqual(M.plan()['bindings']['MOE_WMMA'],flag)
                    self.assertEqual(M.wmma_scope(runtime,serve,stage_path)['flag'],flag)
            for mutate,code in (
                (lambda:stage['verified_hosts'].pop('strix-4'),'MOE_WMMA_STAGE_HOSTS'),
                (lambda:stage['owned_closure']['cleanup'].update(remaining_owned_descendants=[123]),'MOE_WMMA_STAGE_CLEANUP'),
                (lambda:stage['owned_closure']['lease'].update(same_open_description_EX=False),'MOE_WMMA_STAGE_EX_CLOSURE')):
                original=copy.deepcopy(stage);mutate();save()
                with self.assertRaisesRegex(ValueError,code):M.wmma_scope(runtime,serve,stage_path)
                stage.clear();stage.update(original);save()
            module_path=runtime/site/auditor.WMMA_ADDED
            module_path.write_bytes(module_path.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError,'MOE_WMMA_STAGE_SOURCE_PINS'):M.wmma_scope(runtime,serve,stage_path)
        for flag in (False,0,1,'true','2'):
            with patch.object(M,'MOE_WMMA',flag),patch.object(M,'load',side_effect=AssertionError('no lock import')):
                with self.assertRaisesRegex(ValueError,'INVALID_MOE_WMMA_FLAG'):M.cold_request(HERE/'not-created.json')
        self.assertNotIn('MOE_WMMA',M.plan()['bindings'])

    def test_optional_mhc_exact_source_CPU_and_stage_gate(self):
        runtime=Path('/nix/store/8j7hmswnk40m27lgc05cx4n92ffr6yz6-sglang-rocm-gfx1151-nsr2-forced-reference-admission-moe-wmma-mhc-prefill-0.5.20')
        package=runtime/'share/nsr2-forced-reference'
        self.assertEqual(M.sha(package/'correspondence.json'),'83a0f18aa0451525b34d66848df58615c62976c6a0b78fbd59a474fd0fa4631c')
        self.assertEqual(M.sha(package/'installed-cpu.json'),'b28b9b2142bdc033711d8a9ed7d02739f7c09c83556f6010a7bf229f72cce5b3')
        with patch.object(M,'MOE_WMMA','1'),patch.object(M,'MHC_PREFILL','0'):
            mhc=M.plan()['optional_mhc_prefill']
        proof=json.loads((package/'correspondence.json').read_bytes())
        self.assertEqual(proof['mhc_prefill'],mhc['source_proof'])
        self.assertEqual(len(mhc['library_bytes_identical']),5)
        with tempfile.TemporaryDirectory(prefix='mhc-measurement-source-CPU-') as tmp:
            root=Path(tmp);serve=root/'serve';launcher=serve/'bin/glm53-serve'
            launcher.parent.mkdir(parents=True)
            launcher.write_bytes(Path(M.PRODUCTION_SERVE+'/bin/glm53-serve').read_bytes().replace(
                M.NSR2.encode(),str(runtime).encode()))
            site='lib/python3.13/site-packages/'
            expected=M.plan()['optional_moe_wmma']['source_proof']
            pins={str(runtime/site/n):pin for n,pin in expected['patched_sources_sha256'].items()}
            pins[str(runtime/site/mhc['source_proof']['source'])]=mhc['source_proof']['patched_source_sha256']
            pins.update({str(q):M.sha(q) for q in (package/'correspondence.json',package/'installed-cpu.json',launcher)})
            source=dict(runtime=str(runtime),copy_store_path=str(serve),binding_plan_sha256='1'*64,file_pins=pins)
            lease=dict(device=41,inode=123,inherited_fd=4,same_open_description_EX=True,
                       separate_shared_and_exclusive_opens_blocked=True)
            # Synthetic saved stage metadata exercises the existing gate only;
            # this is not an actual staged/owned/loaded/model qualification.
            stage=dict(schema='GLM53_NSR2_DIAGNOSTIC_RUNTIME_STAGE_RESULT_V1',
                status='PINNED_NSR2_DIAGNOSTIC_RUNTIME_STAGED',failures=[],same_four_production_identities=True,
                changes_to_serving=False,GPU_or_RDMA_initialization=False,copy_store_path=str(serve),
                binding_plan_sha256='1'*64,verified_hosts={host:{'files':{q:True for q in pins}} for host in M.HOSTS},
                owned_closure={'cleanup':{'status':'PASS','remaining_owned_descendants':[]},'lease':lease})
            stage_path=root/'stage/result.json';stage_path.parent.mkdir()
            (stage_path.parent/'source-plan.json').write_text(json.dumps(source))
            (stage_path.parent/'lease-acquired.json').write_text(json.dumps(lease))
            stage_path.write_text(json.dumps(stage))
            for flag in ('0','1'):
                with patch.object(M,'MOE_WMMA','1'),patch.object(M,'MHC_PREFILL',flag):
                    result=M.wmma_scope(runtime,serve,stage_path)
                    self.assertEqual(result['mhc_prefill']['flag'],flag)
                    self.assertEqual(result['mhc_prefill']['tiles'],'32,32,64,4')
                    self.assertIs(result['mhc_prefill']['native_invocation_observed'],False)
            real_loads=json.loads
            for target,mutate,code in (
                ('proof',lambda value:value['mhc_prefill'].update(patch_sha256='0'*64),'MHC_PREFILL_SOURCE_PROOF'),
                ('proof',lambda value:value['changed_python_files'].append(site+'unexpected.py'),'MOE_WMMA_OTHER_SOURCE_CHANGES'),
                ('proof',lambda value:value['removed_stale_hook_bytecode'].pop(),'MHC_PREFILL_STALE_BYTECODE'),
                ('proof',lambda value:value['library_bytes_identical'].pop(next(iter(value['library_bytes_identical']))),'MHC_PREFILL_FIVE_LIBRARY_CLOSURE'),
                ('cpu',lambda value:value['mhc_prefill'].update(default_disabled=False),'MHC_PREFILL_INSTALLED_CPU'),
                ('cpu',lambda value:value['source_sha256'].update(mhc_prefill_patch='0'*64),'MHC_PREFILL_INSTALLED_CPU')):
                def modified_loads(raw,*args,**kwargs):
                    value=real_loads(raw,*args,**kwargs)
                    if value.get('schema')==('GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1' if target=='proof'
                        else 'GLM53_NSR2_FORCED_REFERENCE_INSTALLED_CPU_V1'):mutate(value)
                    return value
                with patch.object(M,'MOE_WMMA','1'),patch.object(M,'MHC_PREFILL','0'),patch.object(M.json,'loads',modified_loads):
                    with self.assertRaisesRegex(ValueError,code):M.wmma_scope(runtime,serve,stage_path)
            source['file_pins'].pop(str(runtime/site/mhc['source_proof']['source']))
            (stage_path.parent/'source-plan.json').write_text(json.dumps(source))
            with patch.object(M,'MOE_WMMA','1'),patch.object(M,'MHC_PREFILL','0'):
                with self.assertRaisesRegex(ValueError,'MOE_WMMA_STAGE_SOURCE_PINS'):M.wmma_scope(runtime,serve,stage_path)
            with patch.object(M,'MOE_WMMA','1'),patch.object(M,'MHC_PREFILL',None):
                with self.assertRaisesRegex(ValueError,'MOE_WMMA_OTHER_SOURCE_CHANGES'):M.wmma_scope(runtime,serve,stage_path)

    def test_optional_mhc_preaction_selection_refusals(self):
        for wmma,flag,code in ((None,'0','MHC_PREFILL_REQUIRES_MOE_WMMA1'),('0','1','MHC_PREFILL_REQUIRES_MOE_WMMA1'),
                               ('1',False,'INVALID_MHC_PREFILL_FLAG'),('1',0,'INVALID_MHC_PREFILL_FLAG'),
                               ('1','true','INVALID_MHC_PREFILL_FLAG'),('1','2','INVALID_MHC_PREFILL_FLAG')):
            with patch.object(M,'MOE_WMMA',wmma),patch.object(M,'MHC_PREFILL',flag), \
                 patch.object(M,'sha',side_effect=AssertionError('NO_SOURCE_LOCK_OR_HTTP_WORK')), \
                 patch.object(M,'load',side_effect=AssertionError('NO_SOURCE_LOCK_OR_HTTP_WORK')):
                with self.assertRaisesRegex(ValueError,code):M.cold_request(HERE/'not-created.json')
        self.assertNotIn('MHC_PREFILL',M.plan()['bindings'])
        self.assertNotIn('optional_mhc_prefill',M.plan())

    def test_static_prefill_chunk_default_plan_and_preaction_refusals(self):
        self.assertIsNone(M.PREFILL_CHUNK)
        self.assertEqual(M.effective_prefill_chunk(),1024)
        default=M.plan()
        self.assertNotIn('PREFILL_CHUNK',default['bindings'])
        for chunk in (1024,4096):
            with patch.object(M,'PREFILL_CHUNK',chunk):
                value=M.plan()
                self.assertEqual(value['bindings']['PREFILL_CHUNK'],chunk)
                self.assertEqual(value['eligibility']['chunk'],chunk)
                self.assertIn('ceil(N/'+str(chunk)+')',value['observed_scope_predicate']['executed_eager_batches'])
                self.assertEqual(value['source_pins'],default['source_pins'])
        with patch.object(M,'sha',side_effect=AssertionError('NO_SOURCE_OR_LOCK_WORK')), \
             patch.object(M,'load',side_effect=AssertionError('NO_IMPORT_OR_HTTP')):
            for chunk in (True,False,0,1024.,4096.,'1024','4096',2048):
                with patch.object(M,'PREFILL_CHUNK',chunk):
                    for invoke in (lambda:M.plan(),lambda:M.cold_request(HERE/'not-created.json'),
                                   lambda:M.native_first_output(HERE/'not-created.json')):
                        with self.assertRaisesRegex(ValueError,'INVALID_PREFILL_CHUNK'):invoke()
            with patch.object(M,'PREFILL_CHUNK',4096),patch.object(M,'COMPONENT_CHECKS',True):
                with self.assertRaisesRegex(ValueError,'COMPONENT_CHECKS_FIXED_CHUNK'):M.plan()

    def test_static_prefill_chunk_cold_saved_counter_and_scope(self):
        before={};after={};repeat={}
        for host,(rank,_) in M.HOSTS.items():
            values={f'sglang:prefill_effective_tokens_total|{tag}':0 for tag in ('input','device_hit','host_hit','storage_hit')}
            before[host]=dict(schema='GLM53_PREFILL_NODE_METRICS_V1',host=host,rank=rank,
                node_local_exporter=True,captured_epoch_s=1.,values=values)
            after[host]=copy.deepcopy(before[host]);after[host]['captured_epoch_s']=2.
            after[host]['values'].update({'sglang:prefill_effective_tokens_total|input':114990,
                'sglang:forward_execution_seconds_total|extend':2.,
                'sglang:per_stage_req_latency_seconds_sum|prefill_forward':3.,
                'sglang:per_stage_req_latency_seconds_count|prefill_forward':1.})
            repeat[host]=copy.deepcopy(after[host]);repeat[host]['captured_epoch_s']=3.
        for chunk,count in ((1024,113),(4096,29)):
            with patch.object(M,'PREFILL_CHUNK',chunk):
                for host in M.HOSTS:
                    for packet in (after[host],repeat[host]):packet['values']['sglang:cuda_graph_passes_total|prefill_none']=count
                request=dict(schema='GLM53_PREFILL_COLD_REQUEST_V1',cached_tokens=0,uncached_tokens=114990,
                    prompt_tokens=114990,ttft_s=4.,server_scope={'chunked_prefill_size':chunk})
                result=M.assess(before,after,repeat,request)
                self.assertEqual([row['eager_prefill_batches'] for row in result['ranks']],[count]*4)
                for wrong in (None,True,str(chunk),8192):
                    invalid=dict(request,server_scope={'chunked_prefill_size':wrong})
                    with self.assertRaisesRegex(ValueError,'SAVED_PREFILL_CHUNK_MISMATCH'):
                        M.assess(before,after,repeat,invalid)
                bad=copy.deepcopy(after);r=copy.deepcopy(repeat)
                for packet in (bad['strix-3'],r['strix-3']):packet['values']['sglang:cuda_graph_passes_total|prefill_none']=count-1
                with self.assertRaisesRegex(ValueError,'ALL_EAGER_COLD_CHUNKS_REQUIRED'):M.assess(before,bad,r,request)

    def test_default_unbound_and_original_messages(self):
        self.assertEqual(M.plan()['bindings'],dict.fromkeys(('RUNTIME','SERVE','STAGE','STAGE_SHA','LABEL','SEMANTIC_NONCE')))
        self.assertIsNone(M.plan()['effective_semantic_nonce'])
        with patch.object(M,'load',side_effect=AssertionError('no dynamic lock/runtime import')):
            with self.assertRaisesRegex(ValueError,'ROOT_BINDINGS_UNBOUND'):
                M.cold_request(HERE/'not-created.json')
        messages=M.original_messages('exact-context','test-nonce')
        self.assertEqual([r['role'] for r in messages],['system','user'])
        self.assertIn('exact-context',messages[1]['content'])
        self.assertIn('test-nonce',messages[1]['content'])
        self.assertEqual(M.instrumentation(False),({},[]))
        self.assertEqual(M.instrumentation(True)[0],{'SGLANG_ENABLE_METRICS_DEVICE_TIMER':'1'})
        with self.assertRaises(ValueError):M.instrumentation(1)




class RealOmpControls(unittest.TestCase):
    def test_explicit_test_class_selection_and_default_complete_inventory(self):
        for names in (None,['Controls'],['RealOmpControls']):
            suite,selected=selected_cpu_tests(names)
            expected=['Controls','RealOmpControls','ComponentControls','DirectPackageControls'] if names is None else names
            self.assertEqual(selected,expected)
            self.assertEqual(suite.countTestCases(),sum(len(unittest.defaultTestLoader.getTestCaseNames(globals()[n])) for n in expected))
        for names in (['unknown'],['Controls','Controls']):
            with self.assertRaisesRegex(ValueError,'EXPLICIT_CPU_TEST_CLASS_REQUIRED'):selected_cpu_tests(names)

    def test_closed_environment_restores_even_on_start_failure(self):
        import os
        before=dict(os.environ)
        with self.assertRaisesRegex(ValueError,'CPU_START_FAILURE'):
            with M.omp_closed_environment({'HOME':'/cpu-owned-home','PATH':'/cpu-pinned-bin'}):
                self.assertEqual(dict(os.environ),{'HOME':'/cpu-owned-home','PATH':'/cpu-pinned-bin'})
                raise ValueError('CPU_START_FAILURE')
        self.assertEqual(dict(os.environ),before)

    def test_session_artifacts_removed_after_normal_and_failed_client_scope(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'tmp').mkdir()
            for fail in (False,True):
                try:
                    with M.omp_session_artifacts(root) as owned:
                        self.assertEqual(owned.parent,root/'tmp')
                        self.assertEqual(owned.stat().st_mode & 0o777,0o700)
                        (owned/'child').mkdir()
                        (owned/'child/review.md').write_text('CPU_PRIVATE')
                        (owned/'session.jsonl').write_text('CPU_PRIVATE')
                        if fail:raise ValueError('CPU_START_FAILURE')
                except ValueError as error:
                    self.assertTrue(fail);self.assertEqual(str(error),'CPU_START_FAILURE')
                self.assertFalse(owned.exists())
                self.assertEqual(list((root/'tmp').iterdir()),[])
            invalid=root/'invalid';invalid.mkdir();(invalid/'tmp').symlink_to(root/'tmp')
            with self.assertRaisesRegex(ValueError,'REAL_OMP_SESSION_ARTIFACT_PARENT'):
                with M.omp_session_artifacts(invalid):self.fail('symlink accepted')

    def test_source_shaped_task_identity_selector_and_fallback_scope(self):
        # SDK executor.ts3864 initial selection and2046 servingModel publication;
        # model-resolver.ts201 /model-selector.ts81 exact formatter contracts.
        profile=dict(provider='glm53-local',model='glm-5.3-flash')
        identity='glm53-local/glm-5.3-flash'
        initial=dict(resolvedModelIdentity=identity,resolvedModel=identity)
        result=M.omp_task_model(initial,profile)
        self.assertFalse(result['fallback_field_observed']);self.assertIsNone(result['fallback'])
        for level in ('inherit','off','minimal','low','medium','high','xhigh','max','auto'):
            selector=identity if level=='inherit' else identity+':'+level
            actual=dict(resolvedModelIdentity=identity,resolvedModel=selector,
                        resolvedThinkingLevel=level,resolvedModelIsFallback=False)
            self.assertEqual(M.omp_task_model(actual,profile)['thinking_level'],level)
        for mutation in (
            {'resolvedModel':'glm-5.3-flash'},
            {'resolvedModelIdentity':'foreign/glm-5.3-flash'},
            {'resolvedModelIdentity':identity+'@foreign'},
            {'resolvedModel':identity+':high','resolvedThinkingLevel':'low'},
            {'resolvedThinkingLevel':'unknown'},
            {'resolvedModelIsFallback':True},
            {'resolvedModelIsFallback':None},
            {'resolvedModelIsFallback':0}):
            with self.subTest(fields=sorted(mutation)):
                with self.assertRaises(ValueError):M.omp_task_model(dict(initial,**mutation),profile)

    def test_oracle_requires_all_eleven_executed_cases(self):
        complete=dict(tests=11,successful=True,failures=0,errors=0,skipped=0)
        self.assertTrue(M.omp_oracle_pass(complete))
        # unittest wasSuccessful() can remain True for a skipped test.
        for key,value in (('skipped',1),('tests',10),('failures',1),('errors',1),
                          ('successful',False),('skipped',False)):
            self.assertFalse(M.omp_oracle_pass(dict(complete,**{key:value})))
        absent=dict(complete);absent.pop('skipped');self.assertFalse(M.omp_oracle_pass(absent))

    def test_actual_session_body_settled_tools_tasks_and_usage(self):
        edit_errors={
            'edit_validation':('Validation failed for tool "edit":\nNOT_RETAINED No hashline sections found in input.','EDIT_ARGUMENT_VALIDATION'),
            'edit_grammar':('Error: line 3: NOT_RETAINED','HASHLINE_GRAMMAR'),
            'edit_missing_tag':('Missing hashline snapshot tag for NOT_RETAINED','HASHLINE_MISSING_TAG'),
            'edit_snapshot':('Edit rejected NOT_RETAINED: hash #abcd is not from this session.','HASHLINE_SNAPSHOT_MISMATCH'),
            'edit_unseen':('This edit anchors to lines NOT_RETAINED','HASHLINE_UNSEEN_ANCHORS'),
            'edit_other':('NOT_RETAINED\nMissing hashline snapshot tag for something','OTHER_TOOL_ERROR')}
        class FakeClient:
            def __init__(self,case):
                self.case=case;self.listeners={};self.protocol_errors=[];self.listener_errors=[];self.n=0
                if case=='listener_failure':
                    self.listener_errors=[NS(error=ValueError('REAL_OMP_REQUEST_USAGE_INPUT_JOIN'),
                                             source_type='message_end',listener_kind='message_end')]
            def listen(self,name,fn):self.listeners[name]=fn;return lambda:self.listeners.pop(name,None)
            def on_tool_execution_start(self,fn):return self.listen('start',fn)
            def on_tool_execution_end(self,fn):return self.listen('end',fn)
            def on_prompt_result(self,fn):return self.listen('result',fn)
            def on_message_update(self,fn):return self.listen('update',fn)
            def on_message_end(self,fn):return self.listen('message',fn)
            def on_unknown_notification(self,fn):return self.listen('unknown',fn)
            def on_ui_request(self,fn):return self.listen('ui',fn)
            def install_headless_ui(self):pass
            def request_raw(self,name,**kw):assert (name,kw)==('set_subagent_subscription',{'level':'events'})
            def model(self,scope):
                value=NS(provider='glm53-local',id='glm-5.3-flash',api='openai-completions',
                    base_url='http://192.168.23.25:31041/v1',context_window=131072,max_tokens=4096)
                if self.case=='available_context_bool' and scope=='available':value.context_window=True
                if self.case=='available_max_float' and scope=='available':value.max_tokens=4096.
                if self.case=='state_context_float' and scope=='state':value.context_window=131072.
                if self.case=='state_max_1024' and scope=='state':value.max_tokens=1024
                return value
            def get_available_models(self):return [self.model('available')]
            def get_state(self):return NS(model=self.model('state'),is_settled=self.case!='unsettled',is_streaming=False,is_compacting=False,has_pending_async_work=False,queued_message_count=0,
                auto_compaction_enabled=True if self.case=='state_compaction_enabled' else
                    (0 if self.case=='state_compaction_false_alias' else False))
            def wait_for_idle(self,timeout):assert timeout>0
            def wait_for_settled(self,timeout):assert timeout>0
            def get_session_stats(self):return NS(tokens=NS(input=40,output=5,cache_read=10,cache_write=0,total=55))
            def prompt(self,prompt):
                self.n+=1;i=str(self.n)
                names=(() if self.case=='length_no_tools' else
                       ('read','task','edit') if self.n==1 else
                       ('read','edit') if self.n==2 else ('read',))
                if self.n==1 and self.case=='edit_before_child':names=('read','edit','task')
                if self.n==1 and self.case=='no_first_turn_edit':names=('read','task')
                if self.n==2 and self.case=='second_task':names+=('task',)
                if self.n==3 and self.case=='third_turn_edit':names+=('edit',)
                for name in names:
                    args={'private':'NOT_RETAINED'}
                    if name=='edit':args={'input':'NOT_RETAINED'}
                    if name=='read' and self.case=='selector_telemetry':args['path']='update-python-wheels.py:50-200:raw'
                    if name=='read' and self.case=='proc_telemetry':args['path']='proc://NOT_RETAINED/live'
                    if name=='read' and self.case=='invalid_selector_telemetry':args['path']='update-python-wheels.py:NOT_RETAINED'
                    key=i+name;self.listeners['start'](NS(tool_call_id=key,tool_name=name,args=args))
                    result={'private':'NOT_RETAINED'}
                    if name=='task':
                        child_result=dict(id='foreign' if self.case=='task_foreign_child' else 'child',
                            exitCode=1 if self.case=='task_result_failed' else 0,aborted=False,
                            output='NOT_RETAINED')
                        result['details']={'results':[] if self.case=='task_empty_result' else [child_result]}
                        if ((self.n==1 and self.case not in ('no_task','late_task')) or
                            (self.n==2 and self.case=='late_task')):
                            parent={} if self.case=='task_unassociated_child' else {'parentToolCallId':key}
                            self.listeners['unknown'](NS(payload={'type':'subagent_lifecycle','payload':{'id':'child','status':'started','description':'NOT_RETAINED',**parent}},parse_error=None))
                            self.listeners['unknown'](NS(payload={'type':'subagent_progress','payload':{'progress':{'id':'child','resolvedModel':'glm53-local/glm-5.3-flash:low','resolvedModelIdentity':'glm53-local/glm-5.3-flash','resolvedThinkingLevel':'low','resolvedModelIsFallback':False,'recentOutput':['NOT_RETAINED']}}},parse_error=None))
                            if self.case=='task_conflicting_parent':parent={'parentToolCallId':'NOT_RETAINED'}
                            self.listeners['unknown'](NS(payload={'type':'subagent_lifecycle','payload':{'id':'child','status':'completed',**parent}},parse_error=None))
                    if name=='edit' and self.case in edit_errors:
                        result={'content':[{'type':'text','text':edit_errors[self.case][0]}]}
                    self.listeners['end'](NS(tool_call_id=key,tool_name=name,result=result,
                        is_error=self.case=='tool_error' or (name=='edit' and self.case in edit_errors)))
                self.listeners['update'](NS(assistant_message_event={'type':'text_delta','delta':'NOT_RETAINED'}))
                usage={'input':20,'output':1,'cacheRead':0,'cacheWrite':0,'totalTokens':21}
                if self.case=='boundary_uncached':usage.update(input=126848,totalTokens=126849)
                if self.case=='boundary_cached':usage.update(cacheRead=126772,cacheWrite=56,totalTokens=126849)
                if self.case=='cached_overflow':usage.update(cacheRead=130932,cacheWrite=56,totalTokens=131009)
                if self.case in ('fitted_output','fitted_output_overflow'):usage.update(input=130944,totalTokens=130945)
                if self.case=='fitted_output_overflow':usage.update(output=64,totalTokens=131008)
                if self.case=='output_overflow':usage.update(output=4097,totalTokens=4117)
                if self.case=='length_no_tools':usage.update(input=119206,output=1024,totalTokens=120230)
                full=usage['input']+usage['cacheRead']+usage['cacheWrite']
                if self.case=='wrong_budget_count':full+=1
                cap=min(4096,131072-((full+63)//64)*64-64-1)
                reserved=((full+63)//64)*64+cap+64
                row=dict(schema='GLM53_REAL_OMP_REQUEST_BUDGET_V1',status='VALIDATED_PRE_DISPATCH',
                    agent_kind='main',exact_input_tokens=full,input_ids_sha256='a'*64,
                    original_fitted_cap=1024,applied_cap=cap,page_reserved_tokens=reserved,
                    headroom_tokens=131072-reserved,tokenizer_max_model_len=262144,context_limit=131072)
                if self.case=='budget_refused':
                    row=dict(schema='GLM53_REAL_OMP_REQUEST_BUDGET_V1',status='REFUSED',agent_kind='main',
                        reason='REAL_OMP_BUDGET_TOKENIZE',original_fitted_cap=1024,
                        failure_stage='tokenize_fetch',failure_kind='timeout_or_abort',
                        tokenize_http_status=None,exact_input_tokens=None,tokenize_elapsed_ms=30000)
                if self.case!='missing_budget' and self.case not in ('cached_overflow','output_overflow'):
                    self.listeners['ui'](NS(method='notify',message='GLM53_REAL_OMP_BUDGET '+json.dumps(row)))
                content=[dict(type='toolCall',name='read',arguments={'path':'NOT_RETAINED/é.py'}),
                         dict(type='thinking',thinking='NOT_RETAINED'),dict(type='text',text='é')]
                self.listeners['message'](NS(message={'role':'assistant','provider':'glm53-local','model':'glm-5.3-flash','usage':usage,'stopReason':'length' if self.case=='length_no_tools' else 'stop','content':content}))
                self.listeners['result'](NS(id=i,agent_invoked=True,status='error' if self.case=='prompt_error' else 'completed',error=None))
                return i
        profile=dict(maximum_session_seconds=1500,max_tool_calls=96,turns=3,provider='glm53-local',model='glm-5.3-flash',api='openai-completions',base_url='http://192.168.23.25:31041/v1',max_output_tokens=4096,context_limit=131072)
        successes=('ok','boundary_uncached','boundary_cached','fitted_output',
                   'selector_telemetry','proc_telemetry','invalid_selector_telemetry')
        limit_errors={'task_conflicting_parent':'REAL_OMP_TASK_PARENT_CONFLICT',
                      'available_context_bool':'REAL_OMP_AVAILABLE_MODEL_LIMITS',
                      'available_max_float':'REAL_OMP_AVAILABLE_MODEL_LIMITS',
                      'state_context_float':'REAL_OMP_MODEL_LIMIT_READBACK',
                      'state_max_1024':'REAL_OMP_MODEL_LIMIT_READBACK',
                      'state_compaction_enabled':'REAL_OMP_COMPACTION_READBACK',
                      'state_compaction_false_alias':'REAL_OMP_COMPACTION_READBACK',
                      'cached_overflow':'REAL_OMP_OBSERVED_CONTEXT_BOUND',
                      'output_overflow':'REAL_OMP_OBSERVED_OUTPUT_BOUND',
                      'fitted_output_overflow':'REAL_OMP_OBSERVED_OUTPUT_BOUND',
                      'length_no_tools':'REAL_OMP_FIRST_TURN_TASK_REQUIRED',
                      'missing_budget':'REAL_OMP_REQUEST_USAGE_INPUT_JOIN',
                      'wrong_budget_count':'REAL_OMP_REQUEST_USAGE_INPUT_JOIN',
                      'budget_refused':'REAL_OMP_REQUEST_USAGE_INPUT_JOIN'}
        procedure_errors=('task_empty_result','task_foreign_child','task_unassociated_child',
                          'task_result_failed','edit_before_child','no_first_turn_edit',
                          'second_task','third_turn_edit')
        for case in (*successes,'unsettled','no_task','late_task','tool_error','prompt_error','listener_failure',*limit_errors,*edit_errors,*procedure_errors):
            client=FakeClient(case);result=M.omp_session(client,profile,['CPU_PRIVATE']*3)
            self.assertEqual(result['completed'],case in successes);self.assertEqual(client.listeners,{})
            self.assertNotIn('NOT_RETAINED',json.dumps(result));self.assertNotIn('CPU_PRIVATE',json.dumps(result))
            if case in successes:
                self.assertEqual(result['usage']['total'],55) # Includes task once: never add child diagnostics.
                self.assertFalse(result['task_usage_added_again']);self.assertEqual(len(result['turns']),3)
                self.assertGreater(result['turns'][0]['tool_counts']['task'],0)
                self.assertTrue(result['turns'][0]['task_completed_at_first_yield'])
                self.assertTrue(result['procedure']['passed'])
                observed=[row['observed_s'] for row in result['request_budget_observations']]
                self.assertTrue(all(type(value) is float and 0<=value<=result['wall_s'] for value in observed))
                self.assertEqual(observed,sorted(observed))
                sizes=result['main_messages'][0]['response_content_sizes']
                self.assertEqual(sizes['toolCall'],{'blocks':1,'arguments_json_utf8_bytes':29})
                self.assertEqual(sizes['text'],{'blocks':1,'utf8_bytes':2})
                self.assertEqual(sizes['thinking'],{'blocks':1,'utf8_bytes':12})
                self.assertTrue(all(t['argument_shape']=='HASHLINE_INPUT_STRING' and t['path_class']=='UNOBSERVED'
                                    for t in result['tool_calls'] if t['name']=='edit'))
            if case in ('late_task','no_task','length_no_tools'):
                self.assertEqual(client.n,1);self.assertEqual(result['turns'],[])
            if case=='listener_failure':
                self.assertEqual(result['error']['code'],'REAL_OMP_PROTOCOL_ERRORS')
                self.assertEqual(result['listener_errors'][0]['code'],'REAL_OMP_REQUEST_USAGE_INPUT_JOIN')
                self.assertEqual(result['listener_errors'][0]['event'],'message_end')
            if case in procedure_errors:
                self.assertEqual(result['error']['code'],'REAL_OMP_TASK_PROCEDURE')
                self.assertFalse(result['procedure']['passed'])
            if case in limit_errors:
                self.assertEqual(result['error']['message_sha256'],hashlib.sha256(limit_errors[case].encode()).hexdigest())
                if case.startswith(('available_','state_')):self.assertEqual(client.n,0)
            if case.startswith('boundary_'):
                self.assertTrue(all(m['observed_full_input_tokens']==126848 and
                    m['page_reserved_tokens']==131008 and m['headroom_tokens']==64 for m in result['main_messages']))
            if case=='length_no_tools':
                self.assertEqual(result['main_messages'][0]['page_reserved_tokens'],123392)
                self.assertEqual(result['main_messages'][0]['headroom_tokens'],7680)
            if case=='fitted_output':
                self.assertTrue(all(m['applied_output_cap']==63 and m['page_reserved_tokens']==131071
                    and m['headroom_tokens']==1 for m in result['main_messages']))
            if case.endswith('_telemetry'):
                expected={'selector_telemetry':'TARGET_BASENAME','proc_telemetry':'PROC_URI',
                          'invalid_selector_telemetry':'UNPARSED_SELECTOR'}[case]
                self.assertTrue(all(t['path_class']==expected for t in result['tool_calls'] if t['name']=='read'))
            if case in edit_errors:
                text,category=edit_errors[case]
                for tool in result['tool_calls']:
                    if tool['name']=='edit':
                        self.assertEqual(tool['error_diagnostic'],dict(category=category,text_utf8_bytes=len(text.encode()),
                            text_sha256=hashlib.sha256(text.encode()).hexdigest()))
            self.assertEqual(result['configured_output_budget'],4096)
            self.assertEqual(result['context_guard_scope'],
                             'TOKENIZE_PRE_DISPATCH_AND_MAIN_USAGE_JOIN; FREE_POOL_AND_CHILD_COMPLETENESS_UNATTESTED')
        for key,value in (('max_output_tokens',1024),('max_output_tokens',4096.),
                          ('max_output_tokens',True),('context_limit',131072.)):
            client=FakeClient('ok');result=M.omp_session(client,dict(profile,**{key:value}),['CPU_PRIVATE']*3)
            self.assertFalse(result['completed']);self.assertEqual(client.n,0);self.assertEqual(client.listeners,{})
            self.assertEqual(result['error']['message_sha256'],hashlib.sha256(b'REAL_OMP_SESSION_LIMITS').hexdigest())


    def test_real_output_budget_profile_and_actual_private_configuration(self):
        profile=json.loads((HERE/'source-plan.json').read_bytes())['optional_real_omp']
        self.assertEqual(profile['max_output_tokens'],4096)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'agent').mkdir()
            env,receipt=M.omp_configuration(profile,root)
            models=json.loads((root/'agent/models.yml').read_bytes())
            model=models['providers'][profile['provider']]['models'][0]
            self.assertEqual(list(models['providers']),[profile['provider']])
            self.assertEqual((model['contextWindow'],model['maxTokens']),(131072,4096))
            self.assertEqual(model['compat']['maxTokensField'],'max_tokens')
            config=json.loads((root/'agent/config.yml').read_bytes())
            self.assertFalse(any('.' in key for key in config))
            self.assertEqual(config['modelRoles'],{key:profile['provider']+'/'+profile['model']+':low'
                for key in ('default','task','smol','slow','advisor')})
            self.assertEqual(config['enabledModels'],[profile['provider']+'/'+profile['model']])
            self.assertEqual(config['disabledProviders'],profile['disabled_providers'])
            self.assertEqual(config['task'],{'batch':False,'maxConcurrency':1,'maxRecursionDepth':1,
                'maxRuntimeMs':600000,'maxEffort':'low','enableLsp':False,'prewalk':False,'agentModelOverrides':{}})
            self.assertEqual((config['temperature'],config['topP']),(1.,.95))
            self.assertEqual(config['providers'],{'cacheWarming':'off'})
            self.assertEqual(config['retry'],{'enabled':False,'modelFallback':False,'fallbackChains':{}})
            self.assertEqual(config['compaction'],{'enabled':False})
            self.assertEqual(config['async'],{'enabled':False})
            self.assertEqual(config['marketplace'],{'autoUpdate':'off'})
            self.assertEqual(config['telemetry'],{'otlpExportEnabled':False})
            self.assertEqual(config['startup'],{'checkUpdate':False})
            self.assertEqual(config['power'],{'sleepPrevention':'off'})
            self.assertEqual(config['mcp'],{'enableProjectConfig':False})
            self.assertTrue(receipt['closed_environment'])
            self.assertEqual((root/'agent/request-budget.mjs').read_text(),M.REAL_OMP_BUDGET_HOOK)
            self.assertEqual(receipt['budget_hook_sha256'],profile['request_budget_hook']['sha256'])
            self.assertEqual(env['PI_CODING_AGENT_DIR'],str(root/'agent'))
            mutations=(('max_output_tokens',1024),('max_output_tokens',4096.),
                       ('max_output_tokens',True),('max_output_tokens','4096'),
                       ('context_limit',131072.),('context_limit',True),('context_limit','131072'))
            for index,(key,value) in enumerate(mutations):
                bad=dict(profile,**{key:value});target=root/str(index);(target/'agent').mkdir(parents=True)
                with self.assertRaisesRegex(ValueError,'REAL_OMP_CONFIGURED_LIMITS'):
                    M.omp_configuration(bad,target)
                self.assertEqual(list((target/'agent').iterdir()),[])
                with patch.object(M,'REAL_OMP',True),patch.object(M,'NATIVE_FIRST_OUTPUT',False), \
                     patch.object(M,'sha',side_effect=AssertionError('NO_SOURCE_WORK')):
                    with self.assertRaisesRegex(ValueError,'REAL_OMP_CLUSTER_SCOPE'):
                        M.real_omp_plan(bad,source_scope='node_metrics')
            bad=copy.deepcopy(profile);bad['request_budget_hook']['sha256']='0'*64
            target=root/'wrong-hook';(target/'agent').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'REAL_OMP_BUDGET_HOOK_PIN'):
                M.omp_configuration(bad,target)
            self.assertEqual(list((target/'agent').iterdir()),[])

    def test_actual_trusted_budget_hook_fake_fetch_and_fail_closed(self):
        import subprocess,shutil
        node=shutil.which('node');self.assertIsNotNone(node,'EXPLICIT_NODE_CPU_INTERPRETER_REQUIRED')
        javascript=r"""
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';
const hook=(await import(pathToFileURL(process.argv[1]))).default;
const payload={model:'glm-5.3-flash',messages:[{role:'user',content:'CPU_PRIVATE'}],
  tools:[{type:'function',function:{name:'read'}}],tool_choice:'auto',reasoning_effort:'low',
  temperature:1,top_p:.95,max_tokens:1024,stream:true,n:1};
const model={provider:'glm53-local',id:'glm-5.3-flash',api:'openai-completions',
  baseUrl:'http://192.168.23.25:31041/v1',contextWindow:131072,maxTokens:4096};
let tested=0;
for(const name of ['ok','metadata_minus1','at_boundary','over_boundary','last_page','no_output_room','bad_count','bad_token',
                  'bad_metadata','http400','transport_error','timeout_error','oversize','kwargs_null','media',
                  'session','session_id','nested_reasoning','competing_cap','n2','wrong_model','invalid_fitted','not_low']){
  let callback,aborted=false,calls=0;const notifications=[];
  hook({on:(event,fn)=>{assert.equal(event,'before_provider_request');callback=fn;}});
  const p=structuredClone(payload),m=structuredClone(model);
  if(name==='kwargs_null')p.chat_template_kwargs={reasoning_effort:null};
  if(name==='media')p.messages[0].content=[{type:'image_url',image_url:{url:'CPU_PRIVATE'}}];
  if(name==='session')p.session_params={id:'CPU_PRIVATE'};
  if(name==='session_id')p.session_id='CPU_PRIVATE';
  if(name==='nested_reasoning')p.reasoning={effort:'high'};
  if(name==='competing_cap')p.max_completion_tokens=1024;
  if(name==='n2')p.n=2;
  if(name==='wrong_model')m.baseUrl='http://CPU_FORBIDDEN';
  if(name==='invalid_fitted')p.max_tokens='CPU_PRIVATE';
  if(name==='not_low')p.reasoning_effort='high';
  const original=JSON.stringify(p);
  globalThis.fetch=async(url,options)=>{
    calls++;assert.equal(url,'http://192.168.23.25:31041/v1/tokenize');
    assert.equal(options.method,'POST');assert.equal(options.redirect,'error');
    assert.ok(options.signal instanceof AbortSignal);
    const expected=structuredClone(p);expected.max_tokens=4096;expected.stream=false;
    assert.deepEqual(JSON.parse(options.body),expected);
    if(name==='transport_error')throw new Error('CPU_PRIVATE');
    if(name==='timeout_error')throw new DOMException('CPU_PRIVATE','TimeoutError');
    if(name==='http400')return new Response('CPU_PRIVATE',{status:400});
    if(name==='oversize')return new Response('x'.repeat(2097153));
    const count=name==='at_boundary'?126848:name==='over_boundary'?126849:
      name==='last_page'?130944:name==='no_output_room'?130945:119206;
    const value={tokens:Array(count).fill(3),count,max_model_len:name==='metadata_minus1'?-1:262144};
    if(name==='bad_count')value.count++;
    if(name==='bad_token')value.tokens[0]=154880;
    if(name==='bad_metadata')value.max_model_len='CPU_PRIVATE';
    return new Response(JSON.stringify(value));
  };
  const ctx={model:m,agent:{kind:'main'},abort:()=>{aborted=true;},
    ui:{notify:message=>{assert.ok(message.startsWith('GLM53_REAL_OMP_BUDGET '));
      assert.ok(!message.includes('CPU_PRIVATE'));notifications.push(JSON.parse(message.slice(22)));}}};
  const success=['ok','metadata_minus1','at_boundary','over_boundary','last_page'].includes(name);
  let replacement;
  try{replacement=await callback({payload:p},ctx);assert.ok(success);}
  catch(error){assert.ok(!success);assert.ok(aborted);assert.ok(!String(error).includes('CPU_PRIVATE'));}
  assert.equal(JSON.stringify(p),original);
  if(success){
    const cap=name==='over_boundary'?4095:name==='last_page'?63:4096;
    assert.ok(!aborted);const expected=structuredClone(p);expected.max_tokens=cap;
    assert.deepEqual(replacement,expected);assert.equal(replacement.stream,true);
    assert.equal(notifications[0].status,'VALIDATED_PRE_DISPATCH');
    assert.equal(notifications[0].applied_cap,cap);assert.equal(notifications[0].original_fitted_cap,1024);
    assert.ok(notifications[0].page_reserved_tokens<131072);
    assert.match(notifications[0].input_ids_sha256,/^[0-9a-f]{64}$/);
  }else assert.equal(notifications[0].status,'REFUSED');
  if(name==='timeout_error'){
    assert.equal(notifications[0].failure_kind,'timeout_or_abort');
    assert.equal(notifications[0].failure_stage,'tokenize_fetch');
    assert.equal(notifications[0].tokenize_http_status,null);
  }
  if(name==='http400')assert.equal(notifications[0].tokenize_http_status,400);
  if(name==='no_output_room'){
    assert.equal(notifications[0].failure_stage,'context');
    assert.equal(notifications[0].tokenize_http_status,200);
    assert.equal(notifications[0].exact_input_tokens,130945);
  }
  if(['kwargs_null','media','session','session_id','nested_reasoning','competing_cap','n2','wrong_model','invalid_fitted','not_low'].includes(name))
    assert.equal(calls,0);
  tested++;
}
console.log(JSON.stringify({status:'PASS_ACTUAL_HOOK_FAKE_TRANSPORT_ONLY',cases:tested}));
"""
        with tempfile.TemporaryDirectory() as temporary:
            source=Path(temporary)/'request-budget.mjs';source.write_text(M.REAL_OMP_BUDGET_HOOK)
            with patch.object(M.urllib.request,'urlopen',side_effect=AssertionError('NO_PYTHON_HTTP')):
                result=subprocess.run([node,'--input-type=module','-e',javascript,str(source)],
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30,check=False)
            self.assertEqual(result.returncode,0,result.stderr.decode())
            self.assertEqual(json.loads(result.stdout),dict(status='PASS_ACTUAL_HOOK_FAKE_TRANSPORT_ONLY',cases=23))

    def test_static_chunk_real_omp_is_not_a_single_cold_counter_ceiling(self):
        before={};after={};repeat={}
        for host,(rank,_) in M.HOSTS.items():
            base=dict(schema='GLM53_PREFILL_NODE_METRICS_V1',host=host,rank=rank,node_local_exporter=True)
            before[host]=dict(base,captured_epoch_s=1.,values={'sglang:cuda_graph_passes_total|prefill_none':1.})
            after[host]=dict(base,captured_epoch_s=2.,values={'sglang:cuda_graph_passes_total|prefill_none':517.})
            repeat[host]=dict(base,captured_epoch_s=3.,values={'sglang:cuda_graph_passes_total|prefill_none':517.})
        request=dict(schema='GLM53_REAL_OMP_TASK_RESULT_V1',status='COMPLETE_REAL_OMP_TASK',
            task_oracle_pass=True,session={},server_scope={'envelope':{'chunked_prefill_size':4096}})
        with patch.object(M,'REAL_OMP',True),patch.object(M,'PREFILL_CHUNK',4096):
            result=M.real_omp_completion(before,after,repeat,request)
            self.assertFalse(result['single_cold_prefill_assessor_applied'])
            self.assertFalse(result['performance_qualification'])
            bad=copy.deepcopy(request);bad['server_scope']['envelope']['chunked_prefill_size']=True
            with self.assertRaisesRegex(ValueError,'SAVED_PREFILL_CHUNK_MISMATCH'):M.real_omp_completion(before,after,repeat,bad)
        # Execute the real envelope function with only fake HTTP transport.
        info=dict(tp_size=4,pp_size=1,dp_size=1,enable_metrics=True,enable_metrics_for_all_schedulers=True,
            enable_cache_report=True,context_length=131072,mem_fraction_static=.75,chunked_prefill_size=4096,
            max_running_requests=4,prefill_decode_interval=0,enable_mixed_chunk=False,
            disable_overlap_schedule=False,disable_radix_cache=False,page_size=64,speculative_algorithm=None,
            max_total_tokens=131072,cuda_graph_config={'prefill':{'backend':'disabled'},'decode':{'backend':'full','bs':[1,2,4]}})
        def get_json(url,timeout):
            return info if url.endswith('/server_info') else {'loads':[dict.fromkeys(M.IDLE_KEYS,0)]}
        with patch.object(M,'PREFILL_CHUNK',4096),patch.object(M,'load',return_value=NS(get_json=get_json)):
            result=M.real_omp_server_scope({'base_url':'http://CPU-only/v1'})
            self.assertEqual(result['envelope']['chunked_prefill_size'],4096)
            info['chunked_prefill_size']=1024
            with self.assertRaisesRegex(ValueError,'OBSERVED_SERVER_ENVELOPE'):
                M.real_omp_server_scope({'base_url':'http://CPU-only/v1'})

    def test_completion_matches_values_not_snapshot_timestamps(self):
        before={};after={};repeat={}
        for host,(rank,_) in M.HOSTS.items():
            base=dict(schema='GLM53_PREFILL_NODE_METRICS_V1',host=host,rank=rank,node_local_exporter=True)
            before[host]=dict(base,captured_epoch_s=1.,values={'x':1.})
            after[host]=dict(base,captured_epoch_s=2.,values={'x':2.})
            repeat[host]=dict(base,captured_epoch_s=3.,values={'x':2.})
        request=dict(schema='GLM53_REAL_OMP_TASK_RESULT_V1',status='COMPLETE_REAL_OMP_TASK',task_oracle_pass=True,session={})
        with patch.object(M,'REAL_OMP',True):
            self.assertFalse(M.real_omp_completion(before,after,repeat,request)['performance_qualification'])
            repeat[next(iter(repeat))]['values']['x']=3.
            with self.assertRaisesRegex(ValueError,'REAL_OMP_FINAL_METRICS_STABILITY'):
                M.real_omp_completion(before,after,repeat,request)


    def test_node_metrics_keeps_runtime_rank_and_task_semantics_without_client_sources(self):
        # Simulate the exact missing local SDK source on a node. Runtime/source
        # pins and the existing parser execute; only the HTTP transport is fake.
        profile=json.loads((HERE/'source-plan.json').read_bytes())['optional_real_omp']
        missing=next(p for p in profile['source_pins'] if p.endswith('/packages/agent/src/thinking.ts'))
        source_plan=json.loads((HERE/'source-plan.json').read_bytes())
        runtime_pin=next(p for p in source_plan['source_pins'] if p!=missing)
        original_sha=M.sha
        calls=[];client_pin_attempts=[];bad_rank=False;bad_base=False
        def available_sha(path):
            name=str(path)
            if name==missing:
                client_pin_attempts.append(name)
                raise FileNotFoundError('CPU_LOCAL_CLIENT_SOURCE_UNAVAILABLE')
            if bad_base and name==runtime_pin:return '0'*64
            return original_sha(path)
        def transport(url,timeout):
            self.assertEqual(url,'http://192.168.23.25:31041/metrics')
            self.assertEqual(timeout,5);calls.append('metrics')
            rank='1' if bad_rank else '0'
            labels='model_name="glm-5.3-flash",engine_type="unified",tp_rank="'+rank+'",pp_rank="0",moe_ep_rank="0",dp_rank="0"'
            raw=''.join('sglang:prefill_effective_tokens_total{'+labels+',mode="'+mode+'"} '+str(value)+'\n'
                        for mode,value in (('input',200),('device_hit',100),('host_hit',0),('storage_hit',0)))
            return io.BytesIO(raw.encode())
        stage=M.G/'codex/nsr2-cache-depth-bridge-root/nsr2-native-first-output-original-lifecycle-closure-v1.json'
        # Original runtime lifecycle fixture; CPU transport stubs do not
        # qualify a live provider.
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(M,'REAL_OMP',True),patch.object(M,'NATIVE_FIRST_OUTPUT',False), \
             patch.object(M,'MOE_WMMA',None),patch.object(M,'MHC_PREFILL',None), \
             patch.object(M,'RUNTIME',M.NSR2),patch.object(M,'SERVE',M.PRODUCTION_SERVE), \
             patch.object(M,'STAGE',str(stage)),patch.object(M,'STAGE_SHA',original_sha(stage)), \
             patch.object(M,'LABEL','codex-prefill-real-omp-node-source-cpu'), \
             patch.object(M,'SEMANTIC_NONCE','codex-prefill-real-omp-node-source-cpu'), \
             patch.object(M,'sha',side_effect=available_sha), \
             patch.object(M.os,'uname',return_value=NS(nodename='strix-3')), \
             patch.object(M.urllib.request,'urlopen',side_effect=transport):
            for local in (M.plan,M.real_omp_plan,lambda:M.real_omp_request(Path(temporary)/'not-created.json')):
                with self.assertRaisesRegex(FileNotFoundError,'CPU_LOCAL_CLIENT_SOURCE_UNAVAILABLE'):local()
            self.assertEqual(calls,[])
            self.assertFalse((Path(temporary)/'not-created.json').exists())
            self.assertEqual(len(client_pin_attempts),3)
            packet=M.query('strix-3')
            self.assertEqual(calls,['metrics']);self.assertEqual(len(client_pin_attempts),3)
            self.assertEqual(packet['schema'],'GLM53_PREFILL_NODE_METRICS_V1')
            self.assertEqual((packet['host'],packet['rank'],packet['node_local_exporter']),('strix-3',0,True))
            self.assertEqual(packet['values']['sglang:prefill_effective_tokens_total|input'],200.)
            self.assertEqual(packet['values']['sglang:prefill_effective_tokens_total|device_hit'],100.)
            bad_rank=True
            with self.assertRaisesRegex(ValueError,'EXPORTER_NATIVE_RANK_SCOPE'):M.query('strix-3')
            bad_rank=False;bad_base=True
            with self.assertRaisesRegex(ValueError,'SOURCE_PIN'):M.query('strix-3')
            self.assertEqual(len(calls),2)  # The corrupt runtime pin fails before HTTP.
            bad_base=False
            invalid=copy.deepcopy(profile);invalid['provider']='foreign'
            with self.assertRaisesRegex(ValueError,'REAL_OMP_CLUSTER_SCOPE'):
                M.real_omp_plan(invalid,source_scope='node_metrics')
            invalid=copy.deepcopy(profile);invalid['context']['sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'REAL_OMP_LONG_CONTEXT_PIN'):
                M.real_omp_plan(invalid,source_scope='node_metrics')
            self.assertEqual(len(client_pin_attempts),3)
            self.assertEqual(len(calls),2)

    def test_source_scope_is_typed_and_default_local_qualification_is_explicit(self):
        with patch.object(M,'sha',side_effect=AssertionError('NO_SOURCE_READ')), \
             patch.object(M.urllib.request,'urlopen',side_effect=AssertionError('NO_HTTP')):
            for scope in (None,True,False,0,1,'remote',''):
                for invoke in (lambda:M.plan(source_scope=scope),
                               lambda:M.bound(source_scope=scope),
                               lambda:M.real_omp_plan(source_scope=scope),
                               lambda:M.wmma_scope(Path('/nix/store/cpu-runtime'),Path('/nix/store/cpu-serve'),
                                                   Path('/cpu-stage.json'),source_scope=scope)):
                    with self.assertRaisesRegex(ValueError,'SOURCE_QUALIFICATION_SCOPE'):invoke()
        tree=ast.parse((HERE/'measure.py').read_bytes())
        functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        for name in ('plan','bound','wmma_scope','real_omp_plan'):
            node=functions[name]
            args=dict(zip((a.arg for a in node.args.kwonlyargs),node.args.kw_defaults))
            self.assertEqual(ast.literal_eval(args['source_scope']),'local_client')
        call=next(n for n in ast.walk(functions['query']) if isinstance(n,ast.Call)
                  and isinstance(n.func,ast.Name) and n.func.id=='bound')
        self.assertEqual({k.arg:ast.literal_eval(k.value) for k in call.keywords},{'source_scope':'node_metrics'})
        for name in ('bound','wmma_scope'):
            for call in ast.walk(functions[name]):
                if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id in ('plan','wmma_scope'):
                    self.assertEqual(next(k.value.id for k in call.keywords if k.arg=='source_scope'),'source_scope')

    def test_real_plan_unbound_defaults_and_typed_refusal(self):
        with patch.object(M,'REAL_OMP',False):self.assertIsNone(M.real_omp_plan())
        for flag in (None,1,'1'):
            with patch.object(M,'REAL_OMP',flag):
                with self.assertRaisesRegex(ValueError,'REAL_OMP_BOOLEAN'):M.real_omp_plan()
        with patch.object(M,'REAL_OMP',True),patch.object(M,'load',side_effect=AssertionError('NO_LEASE_OR_SDK')):
            with self.assertRaisesRegex(ValueError,'ROOT_BINDINGS_UNBOUND'):
                M.real_omp_request(Path('/cpu-uncreated.json'))


class ComponentControls(unittest.TestCase):
    def complete_commands(self):
        reference=[dict(tokens=t,base_scale=b,relative_l2=[0.,0.,0.])
                   for t in (1,17,32,33,1024) for b in (1,10)]
        reference += [dict(projection=True,tokens=t,input_magnitude=m,max_abs_double=0.,graph_repeat_exact=True)
                      for t in (1,4,32) for m in (0,1e-5,1,100)]
        post=[dict(tokens=t,hidden=h,strided=s,dtype=d,relative_l2=0.)
              for t,h,s in ((0,4096,False),(1,4096,False),(17,4096,False),(1024,4096,False),(7,257,False),(17,4096,True))
              for d in ('torch.bfloat16','torch.float32')]
        prefill=[f'rows {t:5d}: torch {1.0:6.3f} ms, fused {1.0:6.3f} ms (x{1.0:4.1f}); max |d post| 0.00e+00 |d comb| 0.00e+00; layer input differs in 0/{t*4096} values (max 0.0e+00 of row max) ok'
                 for t in (32,33,63,65,302,1023,1024,1025)]
        output={}
        commands=[]
        for name,script,flag,_ in M.COMPONENT_COMMANDS:
            family='reference' if name.startswith('reference-') else name
            lines=prefill if family=='prefill' else [json.dumps(r) for r in (reference if family=='reference' else post)]
            raw=('\n'.join([*lines,*sorted(M.COMPONENT_MARKERS[family])])+'\n').encode()
            output[name]=raw
            commands.append(dict(name=name,script=script,mhc_prefill=flag,**M.component_output(name,raw,0)))
        return commands,output

    def test_complete_script_output_requires_all_rows_and_late_markers(self):
        commands,output=self.complete_commands()
        self.assertTrue(all(c['numerical_complete'] is True for c in commands))
        for kind,raw in output.items():
            lines=raw.splitlines()
            for changed in (lines[:-1],lines[1:]):
                self.assertFalse(M.component_output(kind,b'\n'.join(changed)+b'\n',0)['numerical_complete'])

    def test_complete_numerics_refuses_incomplete_or_failed_remote_cleanup(self):
        commands,_=self.complete_commands()
        profile={'CPU_output_contract_fixture':True}
        numerics=dict(schema='GLM53_MHC_COMPONENT_NUMERICS_V1',profile=profile,
                      status='NUMERICS_PASSED_PENDING_GUARDIAN_CLEANUP',commands=commands)
        remote=dict(fixture_exit=0,execution_status='COMPLETED',subreaper=True,
                    cleanup=dict(status='PASS',remaining_owned_descendants=[]))
        with patch.object(M,'component_checks_profile',return_value=profile):
            self.assertEqual(M.component_completion(numerics,remote,{})['status'],
                             'COMPLETE_SYNTHETIC_MHC_NUMERICS_AND_REMOTE_CLEANUP')
            for mutate in (lambda r:r.pop('cleanup'),lambda r:r['cleanup'].__setitem__('status','FAIL'),
                           lambda r:r['cleanup'].__setitem__('remaining_owned_descendants',[17]),
                           lambda r:r.__setitem__('fixture_exit',1),lambda r:r.__setitem__('fixture_exit',False),
                           lambda r:r.__setitem__('subreaper',False)):
                changed=copy.deepcopy(remote);mutate(changed)
                with self.assertRaises((ValueError,KeyError)):M.component_completion(numerics,changed,{})
            changed=copy.deepcopy(numerics);changed['commands'][0]['exit_code']=False
            with self.assertRaisesRegex(ValueError,'COMPONENT_COMMAND_COMPLETION'):
                M.component_completion(changed,remote,{})

    def test_late_reference_markers_rows_and_nonzero_are_required(self):
        rows=[dict(tokens=t,base_scale=b,relative_l2=[0.,0.,0.]) for t in (1,17,32,33,1024) for b in (1,10)]
        rows += [dict(projection=True,tokens=t,input_magnitude=m,max_abs_double=0.,graph_repeat_exact=True)
                 for t in (1,4,32) for m in (0,1e-5,1,100)]
        markers=list(M.COMPONENT_MARKERS['reference'])
        M.component_rows('reference-on',rows,markers)  # Structural synthetic source fixture, not native proof.
        for badrows,badmarkers in ((rows,markers[:-1]),(rows[:-1],markers),
                ([dict(rows[0],relative_l2=[float('nan'),0.,0.]),*rows[1:]],markers)):
            with self.assertRaises(ValueError):M.component_rows('reference-on',badrows,badmarkers)
        self.assertFalse(M.component_output('reference-on',b'PASS mHC CPU double reference\n',0)['numerical_complete'])
        self.assertFalse(M.component_output('reference-on',b'',1)['numerical_complete'])

    def test_failure_or_timeout_stops_later_commands_and_cannot_claim_cleanup(self):
        for error in (None,TimeoutError('CPU injected timeout')):
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);output=root/'gpu.json';seen=[];bounds=[]
                def spawn(argv,**kwargs):
                    seen.append((argv,kwargs));return NS(stdout=io.BytesIO())
                def capture(proc,seconds):
                    bounds.append(seconds)
                    if error is not None:raise error
                    return b'',1
                with patch.object(M,'COMPONENT_CHECKS',True),patch.object(M,'HERE',root), \
                     patch.object(M,'component_checks_profile',return_value={'runtime':M.COMPONENT_RUNTIME}), \
                     patch.object(M,'sha',side_effect=lambda p:M.COMPONENT_SCRIPTS[p.name]), \
                     patch.object(M.subprocess,'Popen',spawn),patch.object(M,'component_capture',capture):
                    self.assertFalse(M.component_run(output))
                result=json.loads(output.read_bytes())
                self.assertEqual(len(seen),1);self.assertEqual(bounds,[300]);self.assertEqual(len(result['commands']),1)
                self.assertEqual(result['status'],'FAILED_OR_INCOMPLETE')
                self.assertEqual(Path(seen[0][0][1]).name,'glm53-mhc-prefill-check.py')
                self.assertNotIn('-B',seen[0][0]);self.assertEqual(seen[0][1]['env']['TILES'],'')
                self.assertNotIn('remote_cleanup',result)

    def test_stopped_gate_rejects_active_unit_and_nonempty_cgroup(self):
        import os,subprocess
        for active,pid,group in (('active','17',''),('inactive','0','/system.slice/glm53-serve.service')):
            raw=('ActiveState='+active+'\nSubState=dead\nMainPID='+pid+'\nControlGroup='+group+'\n').encode()
            def read(path,*args,**kwargs):return 'cpu-boot' if str(path).endswith('boot_id') else '17'
            with patch.object(os,'uname',return_value=NS(nodename='strix-3')), \
                 patch.object(subprocess,'check_output',return_value=raw), \
                 patch.object(Path,'read_text',read), \
                 patch.object(Path,'rglob',return_value=iter([Path('/cpu/cgroup.procs')])):
                with self.assertRaises(AssertionError):M.component_stopped('strix-3','cpu-boot')


    def test_copied_component_helper_keeps_read_only_query_mode(self):
        with patch.object(M,'COMPONENT_CHECKS',True),patch.object(M,'query',return_value={'CPU_query_stub':True}) as query, \
             patch.object(sys,'argv',['measure.py','--query-host','strix-3','--campaign-lock-held']), \
             __import__('contextlib').redirect_stdout(io.StringIO()) as output:
            M.main()
        query.assert_called_once_with('strix-3')
        self.assertEqual(json.loads(output.getvalue()),{'CPU_query_stub':True})


class DirectPackageControls(unittest.TestCase):
    """Actual canonical source bytes; stage records here are CPU fixtures only."""
    def descriptor(self):
        direct=json.loads((HERE/'source-plan.json').read_bytes())['optional_direct_package']
        pins=direct['source_pins']
        return direct,dict(schema='GLM53_PREFILL_DIRECT_RUNTIME_STAGE_V1',status='STAGED_SOURCE_PINS',
            runtime=direct['runtime'],serve=direct['serve'],file_pins=pins,failures=[],
            verified_hosts={h:{'files':dict.fromkeys(pins,True)} for h in M.HOSTS})

    def test_actual_direct_sources_and_stage_refusals(self):
        direct,stage=self.descriptor()
        self.assertFalse((Path(direct['runtime'])/'share/nsr2-forced-reference/correspondence.json').exists())
        self.assertEqual(len(direct['source_pins']),29)
        self.assertIn(direct['runtime']+'/bin/sglang',Path(direct['serve']+'/bin/glm53-serve').read_text())
        for path,pin in direct['source_pins'].items():self.assertEqual(M.sha(path),pin)
        with tempfile.TemporaryDirectory() as temporary,patch.object(M,'RUNTIME',direct['runtime']), \
             patch.object(M,'SERVE',direct['serve']),patch.object(M,'LABEL','codex-prefill-canonical-cpu'), \
             patch.object(M,'MOE_WMMA','0'),patch.object(M,'load',side_effect=AssertionError('NO_LOCK_OR_NATIVE')), \
             patch.object(M.urllib.request,'urlopen',side_effect=AssertionError('NO_HTTP')):
            path=Path(temporary)/'stage.json'
            def save():path.write_text(json.dumps(stage))
            save()
            with patch.object(M,'STAGE',str(path)),patch.object(M,'STAGE_SHA',M.sha(path)):
                for flag in ('0','1'):
                    with patch.object(M,'MOE_WMMA',flag):
                        M.bound();result=M.wmma_scope(Path(direct['runtime']),Path(direct['serve']),path)
                        self.assertEqual(result['flag'],flag)
                        self.assertIs(result['native_dispatch_numerics_or_performance_qualified'],False)
                        self.assertEqual(result['source_pins'],direct['source_pins'])
                with patch.object(M,'STAGE_SHA','0'*64):
                    with self.assertRaisesRegex(ValueError,'ROOT_RUNTIME_ATTESTATION_PIN'):M.bound()
            original=copy.deepcopy(stage)
            mutations=[(lambda:stage.update(runtime=M.NSR2),'DIRECT_PACKAGE_STAGE'),
                (lambda:stage.update(serve=M.PRODUCTION_SERVE),'DIRECT_PACKAGE_STAGE'),
                (lambda:stage.update(status='PLANNED_ONLY'),'DIRECT_PACKAGE_STAGE'),
                (lambda:stage.update(failures=['copy']),'DIRECT_PACKAGE_STAGE'),
                (lambda:stage['file_pins'].update({next(iter(stage['file_pins'])):'0'*64}),'DIRECT_PACKAGE_STAGE'),
                (lambda:stage['verified_hosts'].pop('strix-4'),'DIRECT_PACKAGE_STAGE_HOSTS'),
                (lambda:stage['verified_hosts'].update(other=stage['verified_hosts']['strix-3']),'DIRECT_PACKAGE_STAGE_HOSTS'),
                (lambda:stage['verified_hosts']['strix-3']['files'].pop(next(iter(stage['file_pins']))),'DIRECT_PACKAGE_STAGE_HOSTS')]
            for wrong in (False,1,None):
                mutations.append((lambda wrong=wrong:stage['verified_hosts']['strix-3']['files'].update(
                    {next(iter(stage['file_pins'])):wrong}),'DIRECT_PACKAGE_STAGE_HOSTS'))
            for mutate,code in mutations:
                stage=copy.deepcopy(original);mutate();save()
                with self.assertRaisesRegex(ValueError,code):
                    M.wmma_scope(Path(direct['runtime']),Path(direct['serve']),path)
            with patch.object(M,'SERVE',M.PRODUCTION_SERVE):
                with self.assertRaisesRegex(ValueError,'DIRECT_PACKAGE_BINDING'):M.plan()
            with patch.object(M,'MHC_PREFILL','0'),patch.object(M,'MOE_WMMA','1'):
                with self.assertRaisesRegex(ValueError,'DIRECT_PACKAGE_BINDING'):M.plan()
            for wrong in (None,False,0,1,'2'):
                with patch.object(M,'MOE_WMMA',wrong):
                    with self.assertRaisesRegex(ValueError,'INVALID_MOE_WMMA_FLAG|DIRECT_PACKAGE_BINDING'):M.plan()

    def test_chosen_source_and_tokenizer_paths_not_old_runtime(self):
        direct,_=self.descriptor();baseline=M.plan()
        self.assertNotIn('direct_package',baseline)
        raw=json.loads((HERE/'source-plan.json').read_bytes())
        self.assertEqual(baseline['source_pins'],raw['source_pins'])
        real_sha=M.sha
        def chosen_sha(path):
            self.assertFalse(str(path).startswith(M.NSR2+'/'),'OLD_RUNTIME_SOURCE_OPENED')
            self.assertNotEqual(str(path),M.PRODUCTION_SERVE+'/bin/glm53-serve')
            return real_sha(path)
        with patch.object(M,'RUNTIME',direct['runtime']),patch.object(M,'SERVE',direct['serve']), \
             patch.object(M,'MOE_WMMA','0'),patch.object(M,'REAL_OMP',True),patch.object(M,'sha',chosen_sha):
            value=M.plan()
            self.assertEqual(value['direct_package'],direct)
            self.assertTrue(all(not p.startswith(M.NSR2+'/') for p in value['source_pins']))
            self.assertEqual(M.real_omp_plan()['tokenize_source_pins'],direct['tokenize_source_pins'])
            self.assertEqual(value['optional_real_omp']['tokenize_source_pins'],direct['tokenize_source_pins'])
            self.assertEqual(value['optional_real_omp']['source_pins'],raw['optional_real_omp']['source_pins'])
            self.assertEqual(value['optional_real_omp']['oracle'],raw['optional_real_omp']['oracle'])
            for flag in ('0','1'):
                with patch.object(M,'MOE_WMMA',flag):
                    changed=M.plan();self.assertEqual(changed['source_pins'],value['source_pins'])
            missing=next(iter(direct['tokenize_source_pins']))
            with patch.object(M,'sha',side_effect=lambda p:'0'*64 if str(p)==missing else chosen_sha(p)):
                with self.assertRaisesRegex(ValueError,'REAL_OMP_TOKENIZE_SOURCE_PIN'):M.real_omp_plan()
            missing=next(p for p in direct['source_pins'] if p.endswith('/scheduler.py'))
            with patch.object(M,'sha',side_effect=lambda p:'0'*64 if str(p)==missing else chosen_sha(p)):
                with self.assertRaisesRegex(ValueError,'SOURCE_PIN'):M.plan()
        with patch.object(M,'RUNTIME',direct['runtime']),patch.object(M,'NATIVE_FIRST_OUTPUT',True):
            self.assertEqual(M.first_output_plan()['native_api_sources'],direct['native_api_pins'])

    def test_parent_actual_binding_local_view_and_copied_helper(self):
        parent=M.load('canonical_parent_CPU',HERE.parent/'glm53-prefill-measurement-parent-v1/parent.py')
        direct,stage=self.descriptor()
        with tempfile.TemporaryDirectory() as temporary,patch.object(parent,'RUNTIME',direct['runtime']), \
             patch.object(parent,'SERVE',direct['serve']),patch.object(parent,'REAL_OMP',True), \
             patch.object(parent,'MOE_WMMA','0'),patch.object(parent,'LABEL','codex-prefill-canonical-parent-cpu'):
            root=Path(temporary);path=root/'stage.json';path.write_text(json.dumps(stage))
            with patch.object(parent,'STAGE',str(path)),patch.object(parent,'STAGE_SHA',M.sha(path)):
                for flag in ('0','1'):
                    with patch.object(parent,'MOE_WMMA',flag):
                        local=parent.local_plan();bound=parent.binding()
                        self.assertEqual(local['source_plan']['direct_package'],direct)
                        self.assertEqual(local['primary_bounds_seconds']['request'],1560)
                        self.assertEqual(bound.plan()['source_pins'],local['source_plan']['source_pins'])
                        out=root/flag;out.mkdir();parent.bind_helper(out/'measure.py')
                        copied=M.load('canonical_copy_'+flag,out/'measure.py');copied.bound(source_scope='node_metrics')
                        self.assertEqual(copied.plan()['direct_package'],direct)


def selected_cpu_tests(selectors=None):
    """No silent selector omission; default executes every maintained class."""
    available={'Controls':Controls,'RealOmpControls':RealOmpControls,'ComponentControls':ComponentControls,
               'DirectPackageControls':DirectPackageControls}
    selected=list(selectors) if selectors else list(available)
    if len(selected)!=len(set(selected)) or any(n not in available for n in selected):
        raise ValueError('EXPLICIT_CPU_TEST_CLASS_REQUIRED')
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(available[n]) for n in selected)
    assert suite.countTestCases()>0, 'EMPTY_CPU_TEST_SUITE'
    return suite,selected


if __name__=='__main__':
    suite,selected=selected_cpu_tests(sys.argv[1:])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    print(json.dumps(dict(schema='GLM53_PREFILL_MEASUREMENT_CPU_V1',status='PASS_SOURCE_CPU_ONLY' if result.wasSuccessful() else 'FAIL',
                          groups=result.testsRun,test_classes=selected,helper_sha256=M.sha(HERE/'measure.py'),
                          test_sha256=M.sha(__file__),plan_sha256=M.sha(HERE/'source-plan.json'),
                          source_pins=M.plan()['source_pins'],gpu_imported_or_initialized=False,
                          http_or_owned_child_or_lease_opened=False,native_result_generated=False),sort_keys=True))
    raise SystemExit(not result.wasSuccessful())
