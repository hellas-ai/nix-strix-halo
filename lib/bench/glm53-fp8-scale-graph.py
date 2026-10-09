#!/usr/bin/env python3
"""Source-only preparation or bounded captured-event FP8 component measurement."""
from __future__ import annotations
import argparse
import collections
import ctypes
import faulthandler
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys

sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ORIGIN=G/'prefill/codex/fp8-scale-native-fixture-v5'
ORIGIN_SHA='06812b6437367cab7dafc5d6a4494746167b57ae2b54cf3121848b7d11ccf554'
WHEEL=Path('/nix/store/78y0gd6mgfzi329mpqjm85j6qdawdal7-python3.13-therock-python-wheels-gfx1151-10.0.0/lib/python3.13/site-packages')
HIPLIB=WHEEL/'_rocm_sdk_core/lib/libamdhip64.so.7'
API_SOURCES=[WHEEL/'torch/cuda/streams.py',WHEEL/'torch/cuda/graphs.py',WHEEL/'torch/include/c10/hip/HIPEvent.h',WHEEL/'_rocm_sdk_core/include/hip/hip_runtime_api.h',HIPLIB]
RUNTIME='/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atom(p,value):
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

def prepare(out):
    assert not out.exists(),'Never overwrite a frozen bundle'
    assert sha(ORIGIN/'manifest.json')==ORIGIN_SHA
    original=json.loads((ORIGIN/'manifest.json').read_text())
    for name,pin in original['files'].items():assert sha(ORIGIN/name)==pin
    out.mkdir(parents=True)
    for source,name in [('remote-helper.py','native-v5-helper.py'),('plan.json','native-v5-plan.json'),('baseline.py','baseline.py'),('candidate.py','candidate.py')]:shutil.copyfile(ORIGIN/source,out/name)
    shutil.copyfile(__file__,out/'remote-helper.py')
    plan=dict(schema='GLM53_FP8_CAPTURED_EVENTS_V1',runtime=RUNTIME,remote_helper_sha256=sha(out/'remote-helper.py'),origin_manifest_sha256=ORIGIN_SHA,
              modules={name:sha(out/name) for name in ('native-v5-helper.py','native-v5-plan.json','baseline.py','candidate.py')},
              API_sources=[dict(path=str(p),sha256=sha(p)) for p in API_SOURCES],
              bounds=dict(fixture_seconds=600,guardian_seconds=630,parent_seconds=660,max_allocated_bytes_exclusive=1<<30,max_reserved_bytes_exclusive=1<<30),
              timing=dict(rows=[1,2,4,8],experts=64,n=1024,k=4096,topk=8,repetitions=16,duplicate_pairs=4,empty_controls=4,patterns=['uniform64','shared8'],cache_modes=['warm','flushed256MiB']),
              events=dict(external=True,enable_timing=True,keep_graph=True,read_each_replay_before_reuse=True,node_types=dict(kernel=0,event_record=7),empty_graph_nodes=2,single_graph_nodes=3,four_launch_graph_nodes=6),
              numerical_cases='Unmodified v5 correctness function and original/candidate module bytes',model_requests=False,hardware_counters=False,
              scope='Elapsed between captured external event nodes; graph/event scheduling overhead remains. Not isolated kernel busy time, model or physical roofline.',status='GPU_NOT_RUN')
    atom(out/'plan.json',plan);atom(out/'cpu.json',cpu(plan,out))
    return plan

def verify(plan,bundle):
    if sha(__file__)!=plan['remote_helper_sha256']:raise RuntimeError('Frozen graph helper mismatch')
    if plan['schema']!='GLM53_FP8_CAPTURED_EVENTS_V1' or plan['runtime']!=RUNTIME or plan['origin_manifest_sha256']!=ORIGIN_SHA:raise RuntimeError('Unsupported graph plan')
    if plan['bounds']!=dict(fixture_seconds=600,guardian_seconds=630,parent_seconds=660,max_allocated_bytes_exclusive=1<<30,max_reserved_bytes_exclusive=1<<30):raise RuntimeError('Unsupported memory/deadline bounds')
    if plan['timing']!=dict(rows=[1,2,4,8],experts=64,n=1024,k=4096,topk=8,repetitions=16,duplicate_pairs=4,empty_controls=4,patterns=['uniform64','shared8'],cache_modes=['warm','flushed256MiB']):raise RuntimeError('Unsupported geometry')
    if plan['events']!=dict(external=True,enable_timing=True,keep_graph=True,read_each_replay_before_reuse=True,node_types=dict(kernel=0,event_record=7),empty_graph_nodes=2,single_graph_nodes=3,four_launch_graph_nodes=6):raise RuntimeError('Unsupported event contract')
    if set(plan['modules'])!={'native-v5-helper.py','native-v5-plan.json','baseline.py','candidate.py'}:raise RuntimeError('Incomplete source inventory')
    for name,pin in plan['modules'].items():
        if sha(bundle/name)!=pin:raise RuntimeError('Frozen numerical source mismatch')
    if {r['path'] for r in plan['API_sources']}!={str(p) for p in API_SOURCES}:raise RuntimeError('Incomplete API inventory')
    for row in plan['API_sources']:
        if sha(row['path'])!=row['sha256']:raise RuntimeError('Pinned HIP/Torch API source mismatch')
    if plan['model_requests'] is not False or plan['hardware_counters'] is not False:raise RuntimeError('Unsupported experiment scope')

def cpu(plan,bundle):
    verify(plan,bundle)
    native=load(bundle/'native-v5-helper.py','fp8_graph_native_cpu')
    old=json.loads((bundle/'native-v5-plan.json').read_text());native.verify(old,bundle)
    text=(WHEEL/'torch/include/c10/hip/HIPEvent.h').read_text();header=API_SOURCES[3].read_text()
    assert 'ROCM_VERSION >= 70000' in text and 'hipEventRecordWithFlags' in text and 'hipEventRecordExternal' in text
    assert 'hipGraphNodeTypeEventRecord = 7' in header and 'hipGraphNodeTypeKernel = 0' in header
    for name in ('hipGraphGetNodes','hipGraphGetEdges','hipGraphNodeGetType','hipGraphEventRecordNodeGetEvent'):assert name in header
    return dict(status='CPU_SOURCE_AND_REFERENCE_PASS',GPU_initialized=False,GPU_run=False,numerical_helper_sha256=sha(bundle/'native-v5-helper.py'),numerical_cases_unchanged=True,API_source_support=True,runtime_graph_support='UNMEASURED',limits=['Source support is conditional; actual timestamp/node/replay checks may reject.','Local CLR source correspondence to the loaded binary is not attested.'])

class Unsupported(RuntimeError):pass

def error_receipt(error):
    result=dict(status='CAPTURED_EVENTS_UNSUPPORTED' if isinstance(error,Unsupported) else 'ERROR',error_type=type(error).__name__,timing_status='NOT_QUALIFIED')
    # Unsupported messages are constructed by this fixture; arbitrary external
    # exception contents are never persisted in this field.
    if isinstance(error,Unsupported):result['support_rejection']=str(error)[:256]
    return result

def validate_chain(nodes,edges,start_handle,end_handle,kernels):
    """Validate actual HIP topology and event-object identity, not capture intent."""
    expected={7:2,0:kernels} if kernels else {7:2}
    if collections.Counter(t for t,h in nodes.values())!=expected:
        raise Unsupported('Unexpected captured node types')
    starts=[n for n,(t,h) in nodes.items() if t==7 and h==start_handle];ends=[n for n,(t,h) in nodes.items() if t==7 and h==end_handle]
    if len(starts)!=1 or len(ends)!=1 or starts==ends:raise Unsupported('Captured event handles do not match retained pair')
    if len(edges)!=len(nodes)-1 or any(a not in nodes or b not in nodes for a,b in edges):raise Unsupported('Unexpected captured edges')
    next_nodes=collections.defaultdict(list);incoming=collections.Counter()
    for a,b in edges:next_nodes[a].append(b);incoming[b]+=1
    path=[starts[0]]
    while path[-1]!=ends[0]:
        children=next_nodes[path[-1]]
        if len(children)!=1 or children[0] in path:raise Unsupported('Captured event/kernel chain is not linear')
        path.append(children[0])
    if len(path)!=len(nodes) or incoming[starts[0]]!=0 or next_nodes[ends[0]] or any(incoming[n]!=1 for n in path[1:]):raise Unsupported('Captured event/kernel dependency mismatch')
    if [nodes[n][0] for n in path]!=[7]+[0]*kernels+[7]:raise Unsupported('Events do not bracket exact kernel count')
    return dict(node_count=len(nodes),event_record_nodes=2,kernel_nodes=kernels,edges=len(edges),retained_event_handles_match=True,linear_event_kernel_event_chain=True)

class HIPGraphAPI:
    def __init__(self):
        # Refuse a second/different runtime; this exact library must already be
        # mapped by initialized Torch. No API call is made during prepare/import.
        try:self.lib=ctypes.CDLL(str(HIPLIB),mode=os.RTLD_LOCAL|os.RTLD_NOLOAD)
        except OSError as error:raise Unsupported('Pinned HIP runtime is not already loaded') from error
        signatures={'hipGraphGetNodes':[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_size_t)],
                    'hipGraphGetEdges':[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_size_t)],
                    'hipGraphNodeGetType':[ctypes.c_void_p,ctypes.POINTER(ctypes.c_int)],
                    'hipGraphEventRecordNodeGetEvent':[ctypes.c_void_p,ctypes.POINTER(ctypes.c_void_p)]}
        try:
            for name,args in signatures.items():f=getattr(self.lib,name);f.argtypes=args;f.restype=ctypes.c_int
        except AttributeError as error:raise Unsupported('Pinned HIP graph inspection API unavailable') from error
    def call(self,name,*args):
        code=getattr(self.lib,name)(*args)
        if code!=0:raise Unsupported('HIP graph API status '+name+'='+str(code))
    def inspect(self,graph,start,end,kernels):
        handle=graph.raw_cuda_graph();count=ctypes.c_size_t();self.call('hipGraphGetNodes',handle,None,ctypes.byref(count))
        if count.value!=kernels+2 or count.value>6:raise Unsupported('Unexpected graph node count')
        array=(ctypes.c_void_p*count.value)();self.call('hipGraphGetNodes',handle,array,ctypes.byref(count));nodes={}
        for node in array:
            kind=ctypes.c_int();self.call('hipGraphNodeGetType',node,ctypes.byref(kind));event=ctypes.c_void_p()
            if kind.value==7:self.call('hipGraphEventRecordNodeGetEvent',node,ctypes.byref(event))
            nodes[node]=(kind.value,event.value)
        n=ctypes.c_size_t();self.call('hipGraphGetEdges',handle,None,None,ctypes.byref(n))
        if n.value!=len(nodes)-1:raise Unsupported('Unexpected graph edge count')
        a=(ctypes.c_void_p*n.value)();b=(ctypes.c_void_p*n.value)();self.call('hipGraphGetEdges',handle,a,b,ctypes.byref(n))
        return validate_chain(nodes,list(zip(a,b)),int(start.cuda_event),int(end.cuda_event),kernels)

class CapturedTimer:
    def __init__(self,torch,api,job,pressure,kernels):
        self.torch=torch;self.start=torch.cuda.Event(enable_timing=True,external=True);self.end=torch.cuda.Event(enable_timing=True,external=True)
        # Initialize both event handles with a nonempty prior timestamp window.
        self.start.record();pressure();self.end.record();self.end.synchronize()
        self.pre_capture_elapsed_us=self.start.elapsed_time(self.end)*1000
        if not math.isfinite(self.pre_capture_elapsed_us) or self.pre_capture_elapsed_us<=0:raise Unsupported('Invalid pre-capture event interval')
        self.graph=torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(self.graph):
            self.start.record()
            for _ in range(kernels):job()
            self.end.record()
        self.topology=api.inspect(self.graph,self.start,self.end,kernels);self.graph.instantiate();self.kernels=kernels
        self.first_replay_elapsed_us=self.sample()
        if self.first_replay_elapsed_us==self.pre_capture_elapsed_us:raise Unsupported('Captured event timestamp still equals its prior window')
    def sample(self):
        self.graph.replay();self.end.synchronize()
        if not self.start.query() or not self.end.query():raise Unsupported('Captured events not complete after replay')
        value=self.start.elapsed_time(self.end)*1000
        if not math.isfinite(value) or value<0 or (self.kernels and value<=0):raise Unsupported('Invalid captured elapsed interval')
        return value
    def reset(self):self.graph.reset()

def check_output_freshness(torch,native,timer,output,expected):
    # A replay must overwrite a new sentinel, not merely leave a correct output
    # from capture/warmup. This check is outside the timed pair measurements.
    output.fill_(float('nan'));elapsed=timer.sample()
    comparison=native.compare(torch,output,expected)
    if not comparison['accepted']:raise Unsupported('Captured replay did not produce fresh exact output')
    return dict(output_sentinel_overwritten=True,output_bits_exact=True,elapsed_us=elapsed)

def graph_timings(torch,native,modules,launch,plan,report,progress,out):
    with progress.stage('graph-timing-allocation-and-API'):
        w=torch.randint(0,127,(64,1024,4096),dtype=torch.uint8,device='cuda').view(torch.float8_e4m3fn)
        ws=torch.full((64,8,32),0.001,device='cuda');flush=torch.ones(256*1024*1024//4,device='cuda',dtype=torch.float32)
        native.check_memory(torch);api=HIPGraphAPI();report['HIP_runtime_library_sha256']=sha(HIPLIB)
    for m in plan['timing']['rows']:
        for pattern in plan['timing']['patterns']:
            with progress.stage('capture-M'+str(m)+'-'+pattern):
                a=torch.full((m,4096),32,dtype=torch.uint8,device='cuda').view(torch.float8_e4m3fn);asc=torch.full((m,32),0.01,device='cuda');routes=torch.full((m,8),0.125,device='cuda')
                selected=torch.randperm(64,generator=torch.Generator(device='cpu').manual_seed(573+m));ids=(selected[:m*8].reshape(m,8) if pattern=='uniform64' else selected[:8].repeat(m,1)).to('cuda',dtype=torch.int32)
                outs=[torch.empty(m*8,1024,dtype=torch.bfloat16,device='cuda') for _ in modules]
                jobs=[lambda i=i:launch(modules[i],a,w,outs[i],asc,ws,ids,routes,8) for i in range(2)]
                for job in jobs:
                    for _ in range(3):job()
                torch.cuda.synchronize();assert native.compare(torch,*outs)['accepted'];expected=[o.clone() for o in outs]
                timers=[CapturedTimer(torch,api,job,lambda:flush.sum(),1) for job in jobs]
                empty=CapturedTimer(torch,api,lambda:None,lambda:flush.sum(),0)
                four=CapturedTimer(torch,api,jobs[0],lambda:flush.sum(),4)
                freshness=[check_output_freshness(torch,native,timers[i],outs[i],expected[i]) for i in range(2)]
                freshness.append(check_output_freshness(torch,native,four,outs[0],expected[0]))
                # A workload-response/freshness check, not a speedup threshold.
                warm=[[t.sample() for _ in range(3)] for t in (timers[0],empty,four)]
                if not statistics.median(warm[2])>statistics.median(warm[0])>statistics.median(warm[1]):raise Unsupported('Captured intervals do not respond to zero/one/four kernel controls')
                assert native.compare(torch,*outs)['accepted']
                report['graph_controls'].append(dict(rows=m,routing=pattern,node_receipts=[t.topology for t in (*timers,empty,four)],pre_capture_us=[t.pre_capture_elapsed_us for t in (*timers,empty,four)],first_replay_us=[t.first_replay_elapsed_us for t in (*timers,empty,four)],zero_one_four_control_us=dict(single=warm[0],empty=warm[1],four=warm[2]),output_freshness=freshness,output_bits_exact=True))
                native.check_memory(torch);atom(out,report)
            for mode in plan['timing']['cache_modes']:
                with progress.stage('captured-'+mode+'-M'+str(m)+'-'+pattern):
                    def measured(timer):
                        if mode=='flushed256MiB':flush.sum()
                        return timer.sample()
                    pairs=[]
                    for rep in range(16):
                        pair={i:measured(timers[i]) for i in ((0,1) if rep%2==0 else (1,0))};pairs.append([pair[0],pair[1]])
                    duplicate=[[measured(timers[0]),measured(timers[0])] for _ in range(4)];empty_samples=[measured(empty) for _ in range(4)]
                    report['timings'].append(dict(rows=m,routing=pattern,cache_mode=mode,unique_experts=m*8 if pattern=='uniform64' else 8,baseline_candidate_pairs_us=pairs,baseline_duplicate_pairs_us=duplicate,empty_event_control_us=empty_samples,median_paired_delta_us=statistics.median(b-a for a,b in pairs),scope=plan['scope'],empty_control_subtracted=False,per_replay_read_before_reuse=True))
                    report['memory']['current']=native.check_memory(torch);atom(out,report)
            for timer in (*timers,empty,four):timer.reset()

def run(plan,bundle,out):
    # The auxiliary numerical module must not execute before its source pin.
    verify(plan,bundle)
    native=load(bundle/'native-v5-helper.py','fp8_graph_native_run');progress=native.Progress(out);progress.emit('START','captured-runner');faulthandler.dump_traceback_later(60,repeat=True)
    report=dict(status='RUNNING',correctness=[],timings=[],graph_controls=[],wrong_index_rejected=False,memory={},scope=plan['scope'],model_requests=False,hardware_counters=False)
    try:
        with progress.stage('graph-source-verification'):verify(plan,bundle);native.verify(json.loads((bundle/'native-v5-plan.json').read_text()),bundle)
        with progress.stage('torch-import'):
            import torch
        with progress.stage('cuda-initialization'):report['gpu_arch']=native.initialize(torch);torch.manual_seed(573);report['memory']['startup']=native.check_memory(torch)
        with progress.stage('module-load'):modules=[native.load(bundle/name,'captured_scale_'+name[:-3]) for name in ('baseline.py','candidate.py')]
        launch=native.correctness(torch,modules,report,progress,out)
        if not report['wrong_index_rejected'] or len(report['correctness'])!=47 or not all(r['accepted'] for r in report['correctness']):raise RuntimeError('Native correctness gate failed')
        report['native_exactness_status']='PASS';graph_timings(torch,native,modules,launch,plan,report,progress,out)
        report.update(status='CAPTURED_EVENT_COMPONENT_COMPLETE',timing_status='CAPTURED_EXTERNAL_EVENTS_SUPPORTED',model_numerical_quality='UNASSESSED');report['memory']['final']=native.check_memory(torch);atom(out,report);progress.emit('COMPLETE','captured-runner');return 0
    except BaseException as error:
        report.update(error_receipt(error))
        if 'torch' in locals() and torch.cuda.is_initialized():report['memory']['failed']=native.memory(torch)
        atom(out,report);atom(out.parent/'failure.json',dict(error_type=type(error).__name__,last_progress=json.loads(progress.output.read_text())))
        if isinstance(error,Unsupported):return 3
        raise
    finally:faulthandler.cancel_dump_traceback_later()

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--out',type=Path,required=True)
    for name in ('cpu','run'):
        p=sub.add_parser(name);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
        if name=='run':p.add_argument('--campaign-lock-held',action='store_true',required=True)
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.out);return 0
    plan=json.loads(args.plan.read_text())
    if args.action=='cpu':atom(args.out,cpu(plan,args.plan.parent));return 0
    return run(plan,args.plan.parent,args.out)
if __name__=='__main__':raise SystemExit(main())
