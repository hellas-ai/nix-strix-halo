#!/usr/bin/env python3
"""Unsealed standalone dense quantize→FP16/256 versus FP8 component. CPU checks by default."""
from __future__ import annotations
import argparse
import ast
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
import uuid

sys.dont_write_bytecode=True
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ORIGIN=G/'codex/fp8-fn-carry-fixture-v1'
ORIGIN_SHA='297a02751a509e0b60f0c7f39118dc665f3969c5cc6467ce464eae0d48ef81cd'
RUNTIME='/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'
INSTALLED=Path(RUNTIME)/'lib/python3.13/site-packages/sglang'
SOURCE_PINS={'kernels/ops/gemm/glm53_wmma_gemv.py':'baa815b16f91578f376214fccae196dadeff74d097ce5e7636d2b7c1d968fa33','kernels/ops/quantization/fp8_kernel.py':'c200f1c6d5e9d2568cff1329cb5f70a46ca6b6ff17ebf9b9ec62f8860dc97152'}
LOCAL_PINS={'quant-original.py':'cfa52b3c3c53bfc43b74b97c929225d6d644775d9d057d1dedcd9ac92e7231ad','quant-candidate.py':'b20fb652d9f090bad373c1410444689e234a47e9b2402211850e63f310fea599','dense-wmma.py':SOURCE_PINS['kernels/ops/gemm/glm53_wmma_gemv.py']}
COPIES=('graph-v1-helper.py','graph-v1-plan.json','native-v5-helper.py','native-v5-plan.json','baseline.py','candidate.py')
MODULES=set(COPIES)|set(LOCAL_PINS)
SHAPES=((1024,4096),(2048,4096),(4096,512),(4096,1536),(4096,3072),(4096,4096),(6144,4096))
ROWS=(1,4,16,32)
PATTERNS=('random','all_finite_codes','nonfinite','cancellation')
BOUNDS=dict(fixture_seconds=600,guardian_seconds=630,parent_seconds=660,max_allocated_bytes_exclusive=1<<30,max_reserved_bytes_exclusive=1<<30)
TIMING=dict(rows=list(ROWS),shapes=[list(s) for s in SHAPES],repetitions=16,duplicate_pairs=4,empty_controls=4,cache_modes=['warm','flushed256MiB'])
NUMERICS=dict(rows=list(ROWS),shapes=[list(s) for s in SHAPES],patterns=list(PATTERNS),comparisons=112,half_bits_codes=256,policy='Every original/candidate quantizer half bit, FP32 scale bit and BF16 output bit including signed zero and NaN payload/sign must match before timing')
SCOPE='Captured complete quantizer+unchanged dense WMMA (+fixed split sum where applicable). Graph/event scheduling remains; no empty subtraction, physical DRAM, model speed or roofline claim. M16/32 directly exercise FP8 graph projection path, not eager BF16 shadows.'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def plain_path(path):
    path=Path(path)
    if '..' in path.parts: raise RuntimeError('Parent traversal in output path is unsupported')
    absolute=Path(os.path.abspath(path))
    for part in (absolute,*absolute.parents):
        if part.is_symlink(): raise RuntimeError('Output path or ancestor is a symlink')
    return absolute


def fresh_output(path,bundle=None):
    path=plain_path(path)
    if path.exists(): raise RuntimeError('Fresh output path required')
    if not path.parent.is_dir(): raise RuntimeError('Existing output parent directory required')
    protected=[ORIGIN,ORIGIN.with_name('fp8-scale-graph-fixture-v1'),ORIGIN.with_name('fp8-scale-native-fixture-v5'),OFFLINE,
               ORIGIN.with_name('fp8-blockn-offline-v2'),Path('/nix/store')]
    if bundle is not None: protected.append(Path(os.path.abspath(bundle)))
    if any(path==root or root in path.parents for root in protected):
        raise RuntimeError('Protected source or frozen bundle output path')
    if any((part/'manifest.json').is_file() for part in path.parents):
        raise RuntimeError('Output beneath a sealed manifest is forbidden')
    return path


def fresh_json(path,value):
    path=plain_path(path)
    flags=os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW
    fd=os.open(path,flags,0o600)
    with os.fdopen(fd,'w') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())


def run_outputs(out,bundle):
    out=fresh_output(out,bundle)
    reserved={'progress.json','progress.jsonl','failure.json'}
    if out.name in reserved: raise RuntimeError('GPU output collides with a diagnostic sidecar')
    paths=[out,out.with_suffix(out.suffix+'.tmp')]
    paths += [out.parent/name for name in reserved]
    paths += [out.parent/name for name in ('progress.json.tmp','failure.json.tmp')]
    for path in paths: fresh_output(path,bundle)
    return out


def atom(path, value):
    path=plain_path(path)
    temporary=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        fresh_json(temporary,value)
        plain_path(path);os.replace(temporary,path)
    finally:
        if temporary.exists(): temporary.unlink()


def source_cpu(directory=None):
    directory=Path(directory) if directory is not None else Path(__file__).parent
    for name,pin in LOCAL_PINS.items():
        if sha(directory/name)!=pin:raise RuntimeError('Dense candidate source mismatch')
    for name,pin in SOURCE_PINS.items():
        if sha(INSTALLED/name)!=pin:raise RuntimeError('Installed dense source mismatch')
    def function(text,name):
        return next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    original=(directory/'quant-original.py').read_text();candidate=(directory/'quant-candidate.py').read_text()
    q=function((INSTALLED/'kernels/ops/quantization/fp8_kernel.py').read_text(),'_per_token_group_quant_8bit')
    if ast.dump(q)!=ast.dump(function(original,q.name)):raise RuntimeError('Original quantizer differs from installed body')
    old='.to(y_q_ptr.dtype.element_ty)'
    new='.to(tl.float8e4nv)\n    y_q = _e4m3_to_f16_scaled(y_q.to(tl.int8, bitcast=True))'
    if ast.dump(function(original.replace(old,new),q.name))!=ast.dump(function(candidate,q.name)):
        raise RuntimeError('Unexpected quantizer arithmetic/launch change')
    d=(directory/'dense-wmma.py').read_text()
    if ast.dump(function(candidate,'_e4m3_to_f16_scaled'))!=ast.dump(function(d,'_e4m3_to_f16_scaled')):
        raise RuntimeError('Dense half converter differs')
    bits=[]
    for u in range(256):
        s=u if u<128 else u-256;bits.append(((s^((s+1)&0x80))<<7)&0xffff)
    if bits[0]!=0 or bits[128]!=0x8000 or [bits[127],bits[255]]!=[0x7f80,0xff80]:raise RuntimeError('Half reference invalid')
    for p in directory.glob('*.py'):compile(p.read_text(),str(p),'exec')
    return dict(status='CPU_SOURCE_AND_REFERENCE_PASS',GPU_initialized=False,GPU_run=False,source_pins=SOURCE_PINS,local_pins=LOCAL_PINS,original_quantizer_AST_equals_installed=True,candidate_changes_only_FP8_round_then_half_bit_store=True,dense_module_byte_identical=True,reference_half_bits=bits,native_comparisons_required=112,captured_pipeline_kernels=[2,3],largest_weight_bytes=6144*4096,pressure_bytes=256*1024*1024,max_live_large_payload_model_bytes=4*6144*4352+256*1024*1024,native_status='NOT_RUN',scope=SCOPE)


def prepare(out):
    # Root may stage these source files after review. This function does not seal a manifest.
    out=fresh_output(out)
    if sha(ORIGIN/'manifest.json')!=ORIGIN_SHA:raise RuntimeError('Original reusable fixture changed')
    for name,pin in json.loads((ORIGIN/'manifest.json').read_text())['files'].items():
        if sha(ORIGIN/name)!=pin:raise RuntimeError('Original reusable source changed')
    source_cpu();out.mkdir(mode=0o700)
    for name in COPIES:shutil.copyfile(ORIGIN/name,out/name)
    for name in LOCAL_PINS:shutil.copyfile(Path(__file__).parent/name,out/name)
    shutil.copyfile(__file__,out/'remote-helper.py')
    graph_plan=json.loads((out/'graph-v1-plan.json').read_text())
    plan=dict(schema='GLM53_DENSE_QUANT_WIDEN_CAPTURED_V1',runtime=RUNTIME,remote_helper_sha256=sha(out/'remote-helper.py'),origin_manifest_sha256=ORIGIN_SHA,modules={name:sha(out/name) for name in sorted(MODULES)},installed_source_pins=SOURCE_PINS,API_sources=graph_plan['API_sources'],bounds=BOUNDS,timing=TIMING,numerics=NUMERICS,model_requests=False,hardware_counters=False,status='GPU_NOT_RUN',scope=SCOPE)
    fresh_json(out/'plan.json',plan);fresh_json(out/'cpu.json',cpu(plan,out));return plan


def verify(plan,bundle):
    if sha(__file__)!=plan['remote_helper_sha256'] or plan['schema']!='GLM53_DENSE_QUANT_WIDEN_CAPTURED_V1' or plan['runtime']!=RUNTIME:raise RuntimeError('Bound dense source/plan mismatch')
    for key,value in [('origin_manifest_sha256',ORIGIN_SHA),('bounds',BOUNDS),('timing',TIMING),('numerics',NUMERICS),('installed_source_pins',SOURCE_PINS)]:
        if plan[key]!=value:raise RuntimeError('Changed dense contract '+key)
    if set(plan['modules'])!=MODULES:raise RuntimeError('Dense dependency inventory incomplete')
    for name,pin in plan['modules'].items():
        if sha(bundle/name)!=pin:raise RuntimeError('Dense dependency changed')
    if plan['hardware_counters'] is not False or plan['model_requests'] is not False:raise RuntimeError('Unsupported dense scope')
    source_cpu(bundle)
    graph=load(bundle/'graph-v1-helper.py','dense_original_event_verify');old=json.loads((bundle/'graph-v1-plan.json').read_text());graph.verify(old,bundle)
    if plan['API_sources']!=old['API_sources']:raise RuntimeError('Event API pins changed')


def cpu(plan,bundle):
    verify(plan,bundle)
    graph=load(bundle/'graph-v1-helper.py','dense_original_event_cpu');graph.cpu(json.loads((bundle/'graph-v1-plan.json').read_text()),bundle)
    return source_cpu(bundle)


def compare_bits(torch,first,second):
    if first.shape!=second.shape or first.dtype!=second.dtype:raise RuntimeError('Exact comparison shape/dtype')
    a,b=first.detach().cpu(),second.detach().cpu()
    kind={torch.float16:torch.int16,torch.bfloat16:torch.int16,torch.float32:torch.int32}[a.dtype]
    ab,bb=a.view(kind),b.view(kind);an,bn=torch.isnan(a.float()),torch.isnan(b.float())
    differing=int((ab!=bb).sum());payload=int((ab[an&bn]!=bb[an&bn]).sum())
    return dict(accepted=differing==0,bits_differing=differing,nan_positions_exact=torch.equal(an,bn),nan_payload_differing=payload,nan_count=int(an.sum()),signed_zeros_exact=torch.equal(ab[a==0],bb[a==0]),original_bits_sha256=hashlib.sha256(ab.numpy().tobytes()).hexdigest(),candidate_bits_sha256=hashlib.sha256(bb.numpy().tobytes()).hexdigest())


def require_bits(row):
    if row['accepted'] is not True or row['bits_differing']!=0 or row['nan_payload_differing']!=0 or row['nan_positions_exact'] is not True or row['signed_zeros_exact'] is not True:raise RuntimeError('Dense exact native bit gate failed')


class DenseLane:
    def __init__(self,torch,dense,quant,x,w,ws,half):
        self.torch,self.dense,self.quant,self.x,self.ws,self.half=torch,dense,quant,x,ws,half
        self.m,self.k=x.shape;self.n=w.shape[0];self.config=dense.POLICY[self.n,self.k]
        self.bn,self.splits,self.ksub,self.warps,self.stages=self.config;self.bm=16 if self.m<=16 else 32
        self.w=dense.prepare_padded_weight(w);self.q=torch.empty_like(x,dtype=torch.float16 if half else torch.float8_e4m3fn)
        self.scales=torch.empty((self.m,self.k//128),device='cuda',dtype=torch.float32)
        self.buffer=torch.full((self.m*self.n+32,),-123,device='cuda',dtype=torch.bfloat16);self.out=self.buffer[16:-16].view(self.m,self.n)
        self.partial=None if self.splits==1 else torch.empty((self.splits,self.bm,self.n),device='cuda',dtype=torch.float32)
        self.submissions=0;self.returned_shared={}
    def __call__(self):
        self.quant._per_token_group_quant_8bit[(self.m*self.k//128,)](self.x,self.q,self.scales,128,128,1e-10,-448.0,448.0,BLOCK=128,num_warps=1,num_stages=1)
        x=self.q if self.half else self.q.view(self.torch.int8)
        dest=self.out if self.splits==1 else self.partial
        result=self.dense._wmma_fp8_gemv_partial[(self.n//self.bn,self.splits)](x,self.scales,self.w.view(self.torch.int8),self.ws,dest,self.m,self.w.stride(0),self.n,self.k,self.k//self.splits,self.bm,self.bn,self.ksub,self.half,True,num_warps=self.warps,num_stages=self.stages)
        shared=result.metadata.shared
        if type(shared) is not int or shared<0:raise RuntimeError('Missing actual WMMA shared allocation')
        self.returned_shared[shared]=self.returned_shared.get(shared,0)+1
        if self.splits>1:self.dense._sum_partials[((self.out.numel()+1023)//1024,)](self.partial,self.out,self.m,self.n,self.splits,self.bm,1024,num_warps=4)
        self.submissions+=1
    def canaries(self):return bool((self.buffer[:16]==-123).all()) and bool((self.buffer[-16:]==-123).all())
    def receipt(self):
        return dict(rows=self.m,n=self.n,k=self.k,A_F16=self.half,quant_grid=[self.m*self.k//128],quant_warps=1,quant_stages=1,wmma_grid=[self.n//self.bn,self.splits],config=list(self.config),W_stride=self.w.stride(0),partial_shape=None if self.partial is None else list(self.partial.shape),pipeline_kernel_nodes=2+(self.splits>1),returned_shared_bytes=sorted(self.returned_shared),submissions=self.submissions,count_scope='Host submissions/capture calls; not replay counts',partial_store_unmodified=True)


def decoder_gate(torch,dense,candidate,progress):
    with progress.stage('native-all256-half-bits'):
        codes=torch.arange(256,dtype=torch.int16).to(torch.uint8).to('cuda').view(torch.float8_e4m3fn)
        ref=dense.widen(codes);got=torch.empty_like(ref);candidate.half_probe[(1,)](codes.view(torch.int8),got,num_warps=4)
        row=compare_bits(torch,ref,got);require_bits(row)
        expected=source_cpu()['reference_half_bits'];actual=[int(x)&65535 for x in got.cpu().view(torch.int16).tolist()]
        if actual!=expected:raise RuntimeError('All256 half bit reference mismatch')
        wrong=got*256
        if compare_bits(torch,ref,wrong)['accepted']:raise RuntimeError('Wrong ×256 input representation negative not rejected')
        return dict(status='PASS_NATIVE_ALL256_HALF_BITS',codes=256,signed_zero_codes=[0,128],half_subnormal_codes=list(range(1,8))+list(range(129,136)),signed_nan_codes=[127,255],wrong_times256_rejected=True,comparison=row)


def native_cases(torch,dense,quants,native,report,progress,out):
    generator=torch.Generator(device='cpu').manual_seed(573)
    for n,k in SHAPES:
        for m in ROWS:
            for pattern in PATTERNS:
                with progress.stage(f'native-N{n}-K{k}-M{m}-{pattern}'):
                    x=(torch.randn(m,k,generator=generator)*2).bfloat16()
                    w=(torch.randn(n,k,generator=generator)*.25).to(torch.float8_e4m3fn)
                    if pattern=='all_finite_codes':
                        codes=torch.arange(256,dtype=torch.uint8);codes=codes[(codes!=127)&(codes!=255)]
                        x=codes.repeat((m*k+253)//254)[:m*k].view(torch.float8_e4m3fn).reshape(m,k).bfloat16()
                        w=codes.flip(0).repeat((n*k+253)//254)[:n*k].view(torch.float8_e4m3fn).reshape(n,k)
                    elif pattern=='nonfinite':
                        x[0,17]=float('nan');x[-1,-1]=float('inf');w.view(torch.uint8)[9,27]=255
                    elif pattern=='cancellation':
                        x.fill_(1);w.fill_(1);x[:,::128]=-0.0
                    x=x.to('cuda');w=w.to('cuda');ws=torch.full((n//128,k//128),.01,device='cuda')
                    if pattern=='cancellation':
                        ws.zero_();ws[:,0]=2**17;ws[:,1]=-(2**17);ws[:,2]=1/128 if k>=384 else 0
                    lanes=[DenseLane(torch,dense,q,x,w,ws,i==1) for i,q in enumerate(quants)]
                    for lane in lanes:lane()
                    del lane
                    widened=dense.widen(lanes[0].q)
                    comparisons=dict(quant=compare_bits(torch,widened,lanes[1].q),scales=compare_bits(torch,lanes[0].scales,lanes[1].scales),output=compare_bits(torch,lanes[0].out,lanes[1].out))
                    for row in comparisons.values():require_bits(row)
                    if not all(l.canaries() for l in lanes):raise RuntimeError('Output canary changed')
                    if pattern!='nonfinite' and not all(bool(torch.isfinite(l.out).all()) for l in lanes):raise RuntimeError('Finite projection became nonfinite')
                    report['correctness'].append(dict(n=n,k=k,rows=m,pattern=pattern,comparisons=comparisons,canaries_exact=True,dispatch=[l.receipt() for l in lanes]))
                    report['memory']['current']=native.check_memory(torch);atom(out,report)
                    del lanes,widened,x,w,ws
    if len(report['correctness'])!=112 or {(r['n'],r['k'],r['rows'],r['pattern']) for r in report['correctness']}!={(n,k,m,p) for n,k in SHAPES for m in ROWS for p in PATTERNS}:raise RuntimeError('Incomplete dense native identities')
    report['native_exactness_status']='PASS_ALL112_QUANT_SCALE_OUTPUT_COMPARISONS'


def dense_event_classes(graph):
    # Reuse actual API signatures, topology validation, replay/query/elapsed/reset.
    # One job now contains2/3 kernels; four-job control contains8/12 kernels.
    class DenseAPI(graph.HIPGraphAPI):
        def inspect(self,handle_graph,start,end,kernels):
            handle=handle_graph.raw_cuda_graph();count=ctypes.c_size_t();self.call('hipGraphGetNodes',handle,None,ctypes.byref(count))
            if count.value!=kernels+2 or count.value>14:raise graph.Unsupported('Unexpected complete-pipeline graph node count')
            array=(ctypes.c_void_p*count.value)();self.call('hipGraphGetNodes',handle,array,ctypes.byref(count));nodes={}
            for node in array:
                kind=ctypes.c_int();self.call('hipGraphNodeGetType',node,ctypes.byref(kind));event=ctypes.c_void_p()
                if kind.value==7:self.call('hipGraphEventRecordNodeGetEvent',node,ctypes.byref(event))
                nodes[node]=(kind.value,event.value)
            n=ctypes.c_size_t();self.call('hipGraphGetEdges',handle,None,None,ctypes.byref(n))
            if n.value!=len(nodes)-1:raise graph.Unsupported('Unexpected complete-pipeline graph edge count')
            a=(ctypes.c_void_p*n.value)();b=(ctypes.c_void_p*n.value)();self.call('hipGraphGetEdges',handle,a,b,ctypes.byref(n))
            return graph.validate_chain(nodes,list(zip(a,b)),int(start.cuda_event),int(end.cuda_event),kernels)
    class DenseTimer(graph.CapturedTimer):
        def __init__(self,torch,api,job,pressure,job_calls,kernels_per_job):
            self.torch=torch;self.start=torch.cuda.Event(enable_timing=True,external=True);self.end=torch.cuda.Event(enable_timing=True,external=True)
            self.start.record();pressure();self.end.record();self.end.synchronize()
            self.pre_capture_elapsed_us=self.start.elapsed_time(self.end)*1000
            if not math.isfinite(self.pre_capture_elapsed_us) or self.pre_capture_elapsed_us<=0:raise graph.Unsupported('Invalid pre-capture event interval')
            self.graph=torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(self.graph):
                self.start.record()
                for _ in range(job_calls):job()
                self.end.record()
            self.kernels=job_calls*kernels_per_job
            self.topology=api.inspect(self.graph,self.start,self.end,self.kernels);self.graph.instantiate()
            self.first_replay_elapsed_us=self.sample()
            if self.first_replay_elapsed_us==self.pre_capture_elapsed_us:raise graph.Unsupported('Captured event timestamp still equals its prior window')
    return DenseAPI,DenseTimer


def complete_timings(torch,dense,quants,native,graph,report,progress,out):
    with progress.stage('complete-pipeline-event-API-and-pressure'):
        flush=torch.ones(256*1024*1024//4,device='cuda',dtype=torch.float32)
        API,Timer=dense_event_classes(graph);api=API();native.check_memory(torch)
        report['HIP_runtime_library_sha256']=graph.sha(graph.HIPLIB)
    generator=torch.Generator(device='cpu').manual_seed(574)
    for n,k in SHAPES:
        w=(torch.randn(n,k,generator=generator)*.25).to(torch.float8_e4m3fn).to('cuda')
        ws=torch.full((n//128,k//128),.01,device='cuda')
        for m in ROWS:
            timers=[]
            with progress.stage(f'capture-complete-N{n}-K{k}-M{m}'):
                x=(torch.randn(m,k,generator=generator)*2).bfloat16().to('cuda')
                lanes=[DenseLane(torch,dense,q,x,w,ws,i==1) for i,q in enumerate(quants)]
                for lane in lanes:
                    for _ in range(3):lane()
                del lane
                torch.cuda.synchronize();match=compare_bits(torch,lanes[0].out,lanes[1].out);require_bits(match)
                expected=[l.out.clone() for l in lanes];kernel_count=lanes[0].receipt()['pipeline_kernel_nodes']
                try:
                    for lane in lanes:timers.append(Timer(torch,api,lane,lambda:flush.sum(),1,kernel_count))
                    timers.append(Timer(torch,api,lambda:None,lambda:flush.sum(),0,kernel_count))
                    timers.append(Timer(torch,api,lanes[0],lambda:flush.sum(),4,kernel_count))
                    first,second,empty,four=timers
                    freshness=[graph.check_output_freshness(torch,native,timers[i],lanes[i].out,expected[i]) for i in range(2)]
                    freshness.append(graph.check_output_freshness(torch,native,four,lanes[0].out,expected[0]))
                    saved_input=x.clone();x[:,0]=7.0
                    if torch.equal(x,saved_input):raise RuntimeError('Changed-input replay control did not change input')
                    for lane in lanes:lane()
                    changed_output=[lane.out.clone() for lane in lanes]
                    changed_quant=[lane.q.clone() for lane in lanes]
                    changed_scales=[lane.scales.clone() for lane in lanes]
                    captured_quant=[]
                    for i,lane in enumerate(lanes):
                        lane.q.fill_(float('nan'));lane.scales.fill_(float('nan'));lane.out.fill_(float('nan'))
                        timers[i].sample()
                        got=lane.q if lane.half else dense.widen(lane.q)
                        ref=changed_quant[i] if lane.half else dense.widen(changed_quant[i])
                        checks=dict(quant=compare_bits(torch,ref,got),scales=compare_bits(torch,changed_scales[i],lane.scales),output=compare_bits(torch,changed_output[i],lane.out))
                        for check in checks.values():require_bits(check)
                        if not lane.canaries():raise RuntimeError('Captured output canary changed')
                        captured_quant.append(checks)
                    x.copy_(saved_input)
                    for lane in lanes:lane()
                    del lane,saved_input,changed_output,changed_quant,changed_scales,got,ref
                    warm=[[t.sample() for _ in range(3)] for t in (first,empty,four)]
                    if not statistics.median(warm[2])>statistics.median(warm[0])>statistics.median(warm[1]):raise graph.Unsupported('Complete-pipeline zero/one/four-job intervals do not respond')
                    for l,e in zip(lanes,expected):require_bits(compare_bits(torch,e,l.out))
                    report['graph_controls'].append(dict(n=n,k=k,rows=m,kernels_per_job=kernel_count,node_receipts=[t.topology for t in timers],pre_capture_us=[t.pre_capture_elapsed_us for t in timers],first_replay_us=[t.first_replay_elapsed_us for t in timers],zero_one_four_job_control_us=dict(single=warm[0],empty=warm[1],four=warm[2]),output_freshness=freshness,output_bits_exact=True,changed_BF16_input_replay_exact=True,quant_and_scale_sentinels_overwritten=True,changed_input_quant_scale_output_checks=captured_quant))
                    for mode in TIMING['cache_modes']:
                        with progress.stage(f'complete-{mode}-N{n}-K{k}-M{m}'):
                            def measured(timer):
                                if mode=='flushed256MiB':flush.sum()
                                return timer.sample()
                            pairs=[]
                            for rep in range(16):
                                pair={i:measured(timers[i]) for i in ((0,1) if rep%2==0 else (1,0))};pairs.append([pair[0],pair[1]])
                            duplicate=[[measured(first),measured(first)] for _ in range(4)];empty_samples=[measured(empty) for _ in range(4)]
                            report['timings'].append(dict(n=n,k=k,rows=m,cache_mode=mode,baseline_candidate_pairs_us=pairs,baseline_duplicate_pairs_us=duplicate,empty_event_control_us=empty_samples,median_paired_delta_us=statistics.median(b-a for a,b in pairs),scope=SCOPE,empty_control_subtracted=False,per_replay_read_before_reuse=True,kernels_per_job=kernel_count))
                            report['memory']['current']=native.check_memory(torch);atom(out,report)
                    report['actual_dispatches'].append(dict(n=n,k=k,rows=m,lanes=[l.receipt() for l in lanes]))
                finally:
                    for timer in timers:timer.reset()
                del timers,first,second,empty,four,lanes,expected,x
        del w,ws
    if len(report['graph_controls'])!=28 or len(report['timings'])!=56:raise RuntimeError('Missing dense complete timing groups')


def run(plan,bundle,out):
    out=run_outputs(out,bundle);verify(plan,bundle);fresh_json(out,dict(status='OWNED_DENSE_OUTPUT_GPU_NOT_INITIALIZED'))
    graph=load(bundle/'graph-v1-helper.py','dense_event_run');native=load(bundle/'native-v5-helper.py','dense_native_run')
    graph.atom=atom;native.atom=atom
    fd=os.open(out.parent/'progress.jsonl',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600);os.close(fd)
    progress=native.Progress(out);progress.emit('START','dense-quant-widen');faulthandler.dump_traceback_later(60,repeat=True)
    report=dict(status='RUNNING',correctness=[],timings=[],graph_controls=[],actual_dispatches=[],memory={},scope=SCOPE,model_requests=False,hardware_counters=False)
    try:
        with progress.stage('torch-import'):
            import torch
        with progress.stage('GPU-initialization'):
            report['gpu_arch']=native.initialize(torch);torch.manual_seed(573);report['memory']['startup']=native.check_memory(torch)
        with progress.stage('original-dense-and-quantizer-module-load'):
            os.environ['SGLANG_GLM53_WMMA_GEMV_TUNED']='1';os.environ['SGLANG_GLM53_WMMA_PAD_WEIGHTS']='1'
            dense=load(bundle/'dense-wmma.py','dense_byte_identical_wmma')
            quants=[load(bundle/name,'dense_quant_'+str(i)) for i,name in enumerate(('quant-original.py','quant-candidate.py'))]
        report['decoder_bits']=decoder_gate(torch,dense,quants[1],progress)
        native_cases(torch,dense,quants,native,report,progress,out)
        complete_timings(torch,dense,quants,native,graph,report,progress,out)
        report.update(status='DENSE_QUANT_WIDEN_COMPLETE',timing_status='CAPTURED_COMPLETE_PIPELINE_EVENTS_SUPPORTED',model_numerical_quality='UNASSESSED');report['memory']['final']=native.check_memory(torch);atom(out,report);progress.emit('COMPLETE','dense-quant-widen');return 0
    except BaseException as error:
        report.update(graph.error_receipt(error))
        if 'torch' in locals() and torch.cuda.is_initialized():report['memory']['failed']=native.memory(torch)
        atom(out,report);atom(out.parent/'failure.json',dict(error_type=type(error).__name__,last_progress=json.loads(progress.output.read_text())))
        if isinstance(error,graph.Unsupported):return 3
        raise
    finally:faulthandler.cancel_dump_traceback_later()


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action')
    p=sub.add_parser('prepare');p.add_argument('--out',type=Path,required=True)
    for name in ('cpu','run'):
        p=sub.add_parser(name);p.add_argument('--plan',type=Path);p.add_argument('--out',type=Path)
        if name=='run':p.add_argument('--campaign-lock-held',action='store_true',required=True)
    args=parser.parse_args()
    if args.action is None:print(json.dumps(source_cpu(),indent=2));return 0
    if args.action=='prepare':prepare(args.out);return 0
    if args.action=='cpu':
        value=source_cpu() if args.plan is None else cpu(json.loads(args.plan.read_text()),args.plan.parent)
        if args.out is None:print(json.dumps(value,indent=2))
        else:fresh_json(fresh_output(args.out),value)
        return 0
    if args.plan is None or args.out is None:parser.error('Run requires bound plan and fresh output')
    return run(json.loads(args.plan.read_text()),args.plan.parent,args.out)
if __name__=='__main__':raise SystemExit(main())
