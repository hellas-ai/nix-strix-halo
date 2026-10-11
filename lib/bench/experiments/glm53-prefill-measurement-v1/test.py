#!/usr/bin/env python3
"""Pinned actual-source CPU controls; no Torch/GPU imports or HTTP requests."""
import ast
from collections import deque
from contextlib import contextmanager, nullcontext
import copy
from dataclasses import dataclass
import hashlib
import importlib.util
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


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    print(json.dumps(dict(schema='GLM53_PREFILL_MEASUREMENT_CPU_V1',status='PASS_SOURCE_CPU_ONLY' if result.wasSuccessful() else 'FAIL',
                          groups=result.testsRun,helper_sha256=M.sha(HERE/'measure.py'),
                          test_sha256=M.sha(__file__),plan_sha256=M.sha(HERE/'source-plan.json'),
                          source_pins=M.plan()['source_pins'],gpu_imported_or_initialized=False,
                          http_or_owned_child_or_lease_opened=False,native_result_generated=False),sort_keys=True))
    raise SystemExit(not result.wasSuccessful())
