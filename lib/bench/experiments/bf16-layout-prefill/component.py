#!/usr/bin/env python3
"""Unsealed BF16 Torch layout control; source CPU checks by default."""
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
OFFLINE=Path(__file__).resolve().parent
RUNTIME='/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'
INSTALLED=Path(RUNTIME)/'lib/python3.13/site-packages/sglang'
SOURCE_PINS={'srt/models/glm5_next.py':'afe5b646d915a3705e251ea6c9e73dfab55b8ded560b2117388e16fcefaeeb4c','srt/layers/linear.py':'4d6cda3bf7b69403c3a4d11d6884eb825e474b4bc49277cf02f42b79f0f4cc47','srt/layers/quantization/unquant.py':'9f071f09eba9522e8d2b3e26fa0f12c0a6564da22b8062d5c8a12df9db4202bb'}
COPIES=('graph-v1-helper.py','graph-v1-plan.json','native-v5-helper.py','native-v5-plan.json','baseline.py','candidate.py')
MODULES=set(COPIES)
SHAPES=((6416,4096),)
ROWS=(32,128,512,1024)
PATTERNS=('random','cancellation','signedzero_nonfinite')
BOUNDS=dict(fixture_seconds=600,guardian_seconds=630,parent_seconds=660,max_allocated_bytes_exclusive=1<<30,max_reserved_bytes_exclusive=1<<30)
TIMING=dict(rows=list(ROWS),shapes=[list(s) for s in SHAPES],repetitions=16,duplicate_pairs=4,empty_controls=4,cache_modes=['warm','flushed256MiB'],call_controls=[1,4],groups=16,max_kernel_nodes_per_call=8)
NUMERICS=dict(rows=list(ROWS),shapes=[list(s) for s in SHAPES],patterns=list(PATTERNS),cases=12,reference='FP32 Torch mm of identical BF16 input/weight values, not FP64 or independent arithmetic',policy='Inputs/weights exact raw bits; report F.linear cross-layout and mm-out/F.linear output bit/error differences without tolerance-based or arithmetic-identity PASS')
SCOPE='TORCH_MM_LAYOUT_CONTROL: preallocated biasfree 2D torch.mm, row-contiguous versus column-contiguous weight. Captured complete call intervals retain graph/event overhead; no empty subtraction, F.linear/model speed/quality, physical traffic or roofline claim.'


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

def compare_bits(torch,first,second):
    if first.shape!=second.shape or first.dtype!=second.dtype:raise RuntimeError('Exact comparison shape/dtype')
    a,b=first.detach().cpu(),second.detach().cpu()
    kind={torch.float16:torch.int16,torch.bfloat16:torch.int16,torch.float32:torch.int32}[a.dtype]
    ab,bb=a.view(kind),b.view(kind);an,bn=torch.isnan(a.float()),torch.isnan(b.float())
    differing=int((ab!=bb).sum());payload=int((ab[an&bn]!=bb[an&bn]).sum())
    return dict(accepted=differing==0,bits_differing=differing,nan_positions_exact=torch.equal(an,bn),nan_payload_differing=payload,nan_count=int(an.sum()),signed_zeros_exact=torch.equal(ab[a==0],bb[a==0]),original_bits_sha256=hashlib.sha256(ab.numpy().tobytes()).hexdigest(),candidate_bits_sha256=hashlib.sha256(bb.numpy().tobytes()).hexdigest())


def source_cpu():
    for name,pin in SOURCE_PINS.items():
        if sha(INSTALLED/name)!=pin:raise RuntimeError('Installed projection source changed')
    for path in Path(__file__).parent.glob('*.py'):compile(path.read_text(),str(path),'exec')
    source=ast.parse(Path(__file__).read_text())
    lane=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='LayoutLane')
    call=next(n for n in lane.body if isinstance(n,ast.FunctionDef) and n.name=='__call__')
    calls=[n for n in ast.walk(call) if isinstance(n,ast.Call)]
    if not any(ast.unparse(n.func)=='self.torch.mm' and [k.arg for k in n.keywords]==['out'] for n in calls):
        raise RuntimeError('Timing must use preallocated torch.mm out')
    native=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='native_cases')
    if 'w.t().contiguous().t()' not in ast.unparse(native):raise RuntimeError('Column-contiguous layout operation changed')
    # Exercise the actual protected-output guard without creating anything.
    probe=Path('/tmp')/('glm53-layout-source-'+uuid.uuid4().hex+'.json')
    fresh_output(probe)
    for path in (Path(__file__),Path('/nix/store')/'forbidden-layout.json'):
        try:fresh_output(path)
        except RuntimeError:pass
        else:raise RuntimeError('Source output guard failed')
    return dict(status='CPU_SOURCE_AND_REFERENCE_PASS',GPU_initialized=False,GPU_run=False,source_pins=SOURCE_PINS,
                native_cases_required=NUMERICS['cases'],timing_groups_required=TIMING['groups'],timed_operation='TORCH_MM_LAYOUT_CONTROL',
                layout_transform='w.t().contiguous().t()',raw_weight_values_must_match=True,
                numerical_identity_is_not_asserted=True,reference=NUMERICS['reference'],
                largest_two_BF16_weights_bytes=2*6416*4096*2,largest_FP32_weight_reference_bytes=6416*4096*4,
                pressure_bytes=256*1024*1024,native_status='NOT_RUN',scope=SCOPE)


def prepare(out):
    # Only the parent may stage/seal after review. This action never seals a manifest.
    out=fresh_output(out)
    if sha(ORIGIN/'manifest.json')!=ORIGIN_SHA:raise RuntimeError('Original reusable fixture changed')
    for name,pin in json.loads((ORIGIN/'manifest.json').read_text())['files'].items():
        if sha(ORIGIN/name)!=pin:raise RuntimeError('Original reusable source changed')
    source_cpu();out.mkdir(mode=0o700)
    for name in COPIES:shutil.copyfile(ORIGIN/name,out/name)
    shutil.copyfile(__file__,out/'remote-helper.py')
    old=json.loads((out/'graph-v1-plan.json').read_text())
    plan=dict(schema='GLM53_BF16_LAYOUT_PREFILL_CAPTURED_V1',runtime=RUNTIME,remote_helper_sha256=sha(out/'remote-helper.py'),
              origin_manifest_sha256=ORIGIN_SHA,modules={name:sha(out/name) for name in sorted(MODULES)},
              installed_source_pins=SOURCE_PINS,API_sources=old['API_sources'],bounds=BOUNDS,timing=TIMING,numerics=NUMERICS,
              model_requests=False,hardware_counters=False,status='GPU_NOT_RUN',scope=SCOPE)
    fresh_json(out/'plan.json',plan);fresh_json(out/'cpu.json',cpu(plan,out));return plan


def verify(plan,bundle):
    if sha(__file__)!=plan['remote_helper_sha256'] or plan['schema']!='GLM53_BF16_LAYOUT_PREFILL_CAPTURED_V1' or plan['runtime']!=RUNTIME:
        raise RuntimeError('Bound layout source/plan mismatch')
    for key,value in [('origin_manifest_sha256',ORIGIN_SHA),('bounds',BOUNDS),('timing',TIMING),('numerics',NUMERICS),('installed_source_pins',SOURCE_PINS),('scope',SCOPE)]:
        if plan[key]!=value:raise RuntimeError('Changed layout contract '+key)
    if set(plan['modules'])!=MODULES:raise RuntimeError('Layout dependency inventory incomplete')
    for name,pin in plan['modules'].items():
        if sha(bundle/name)!=pin:raise RuntimeError('Layout dependency changed')
    if plan['hardware_counters'] is not False or plan['model_requests'] is not False:raise RuntimeError('Unsupported layout scope')
    source_cpu()
    graph=load(bundle/'graph-v1-helper.py','layout_original_event_verify');old=json.loads((bundle/'graph-v1-plan.json').read_text());graph.verify(old,bundle)
    if plan['API_sources']!=old['API_sources']:raise RuntimeError('Event API pins changed')


def cpu(plan,bundle):
    verify(plan,bundle)
    graph=load(bundle/'graph-v1-helper.py','layout_original_event_cpu');graph.cpu(json.loads((bundle/'graph-v1-plan.json').read_text()),bundle)
    return source_cpu()


def errors(torch,output,reference):
    a,b=output.detach().float().cpu().double(),reference.detach().float().cpu().double()
    common=torch.isfinite(a)&torch.isfinite(b);av,bv=a[common],b[common]
    denominator=float(torch.linalg.vector_norm(bv));norm=float(torch.linalg.vector_norm(av-bv))
    return dict(common_finite_elements=int(common.sum()),elements=a.numel(),
                max_abs_finite_error=float((av-bv).abs().max()) if av.numel() else None,
                finite_relative_L2=norm/denominator if denominator else None,finite_reference_L2=denominator,
                nan_positions_exact=torch.equal(torch.isnan(a),torch.isnan(b)),
                positive_inf_positions_exact=torch.equal(torch.isposinf(a),torch.isposinf(b)),
                negative_inf_positions_exact=torch.equal(torch.isneginf(a),torch.isneginf(b)),
                finite_only_metrics=True,reference_scope=NUMERICS['reference'])


class LayoutLane:
    def __init__(self,torch,x,w,label):
        self.torch,self.x,self.w,self.label=torch,x,w,label;self.submissions=0
        m,k=x.shape;n=w.shape[0]
        expected=(k,1) if label=='row_contiguous' else (1,n)
        if label not in ('row_contiguous','column_contiguous') or w.stride()!=expected or x.stride()!=(k,1):
            raise RuntimeError('Actual Torch layout differs from fixed component contract')
        self.buffer=torch.full((x.shape[0]*w.shape[0]+32,),-123,device='cuda',dtype=torch.bfloat16)
        self.out=self.buffer[16:-16].view(x.shape[0],w.shape[0]);self.pointer=self.out.data_ptr()
    def __call__(self):
        self.torch.mm(self.x,self.w.t(),out=self.out)
        self.submissions+=1
    def canaries(self):
        return self.out.data_ptr()==self.pointer and bool((self.buffer[:16]==-123).all()) and bool((self.buffer[-16:]==-123).all())
    def receipt(self):
        return dict(layout=self.label,x_shape=list(self.x.shape),w_shape=list(self.w.shape),x_stride=list(self.x.stride()),
                    w_stride=list(self.w.stride()),transposed_mm_weight_stride=list(self.w.t().stride()),
                    output_stride=list(self.out.stride()),fixed_output_pointer=True,output_canaries=True,
                    submissions=self.submissions,count_scope='Host eager/capture submissions, not graph replay counts',
                    operation='torch.mm(x,w.t(),out=out)',dtype='BF16',bias=False)


def native_cases(torch,native,report,progress,out):
    generator=torch.Generator(device='cpu').manual_seed(573)
    for n,k in SHAPES:
        for m in ROWS:
            for pattern in PATTERNS:
                with progress.stage(f'native-layout-N{n}-K{k}-M{m}-{pattern}'):
                    x=torch.randn(m,k,generator=generator).bfloat16();w=(torch.randn(n,k,generator=generator)*.02).bfloat16()
                    if pattern=='cancellation':
                        x.fill_(1);w[:,1::2]=-w[:,::2];x[:,0]=-0.0;w[::128,0]=-0.0
                    elif pattern=='signedzero_nonfinite':
                        x[:,::128]=-0.0;w[:,::128]=-0.0;x[0,1]=float('inf');x[-1,2]=-float('inf')
                        x.view(torch.int16)[0,3]=-63  # 0xffc1: signed BF16 NaN payload
                        w.view(torch.int16)[0,4]=32705  # 0x7fc1: positive BF16 NaN payload
                    x=x.to('cuda');w=w.to('cuda');column=w.t().contiguous().t();input_snapshot=x.clone()
                    weight_bits=compare_bits(torch,w,column);input_bits=compare_bits(torch,x,input_snapshot)
                    if not weight_bits['accepted'] or not input_bits['accepted']:raise RuntimeError('Layout raw input/weight identity failed')
                    expected=[torch.nn.functional.linear(x,weight).clone() for weight in (w,column)]
                    reference=torch.mm(x.float(),w.float().t())
                    lanes=[LayoutLane(torch,x,weight,label) for weight,label in ((w,'row_contiguous'),(column,'column_contiguous'))]
                    for lane in lanes:lane()
                    comparisons=dict(F_linear_cross_layout=compare_bits(torch,*expected),mm_out_cross_layout=compare_bits(torch,lanes[0].out,lanes[1].out),
                                     mm_out_vs_F_linear=[compare_bits(torch,lane.out,value) for lane,value in zip(lanes,expected)])
                    if not all(lane.canaries() for lane in lanes):raise RuntimeError('Native layout output canary or pointer changed')
                    if pattern!='signedzero_nonfinite' and not all(bool(torch.isfinite(value).all()) for value in [*expected,reference,*[l.out for l in lanes]]):
                        raise RuntimeError('Finite native input produced nonfinite output')
                    final_weights=compare_bits(torch,w,column);final_input=compare_bits(torch,x,input_snapshot)
                    if not final_weights['accepted'] or not final_input['accepted'] or any(final_weights[key]!=weight_bits[key] for key in ('original_bits_sha256','candidate_bits_sha256')):
                        raise RuntimeError('Input or weight changed during native calls')
                    report['correctness'].append(dict(n=n,k=k,rows=m,pattern=pattern,raw_weight_bits=weight_bits,raw_input_bits=input_bits,
                        output_comparisons=comparisons,FP32_reference_errors=dict(F_linear=[errors(torch,value,reference) for value in expected],
                        mm_out=[errors(torch,lane.out,reference) for lane in lanes]),canaries_exact=True,input_weight_bits_unchanged_after_calls=True,
                        numerical_policy='OUTPUT_DIFFERENCES_REPORTED_NO_TOLERANCE_PASS',dispatch=[l.receipt() for l in lanes]))
                    report['memory']['current']=native.check_memory(torch);atom(out,report)
                    del lane,lanes,x,w,column,expected,reference,input_snapshot
    if len(report['correctness'])!=NUMERICS['cases'] or {(r['n'],r['k'],r['rows'],r['pattern']) for r in report['correctness']}!={(n,k,m,p) for n,k in SHAPES for m in ROWS for p in PATTERNS}:
        raise RuntimeError('Incomplete layout native coverage')
    report['native_status']='COMPLETE12_RAW_IDENTITIES_CANARIES_NUMERICAL_DIFFERENCES_REPORTED'
    torch.cuda.empty_cache()


def event_classes(graph):
    # Existing typed API/linear-chain validator and replay/query/read/reset machinery.
    # BLAS may have several kernel nodes per complete call; record actual count.
    class LayoutAPI(graph.HIPGraphAPI):
        def inspect(self,handle_graph,start,end,calls,kernels_per_call=None):
            handle=handle_graph.raw_cuda_graph();count=ctypes.c_size_t();self.call('hipGraphGetNodes',handle,None,ctypes.byref(count))
            kernels=count.value-2
            if count.value<2 or count.value>34:raise graph.Unsupported('Unexpected complete BLAS graph node count')
            if (calls==0 and kernels!=0) or (calls>0 and kernels<1):raise graph.Unsupported('Missing complete BLAS graph kernels')
            if calls==1 and kernels>TIMING['max_kernel_nodes_per_call']:raise graph.Unsupported('Complete BLAS call exceeds bounded kernel count')
            if kernels_per_call is not None and kernels!=calls*kernels_per_call:raise graph.Unsupported('Four-call BLAS graph count differs from single-call control')
            array=(ctypes.c_void_p*count.value)();self.call('hipGraphGetNodes',handle,array,ctypes.byref(count));nodes={}
            for node in array:
                kind=ctypes.c_int();self.call('hipGraphNodeGetType',node,ctypes.byref(kind));event=ctypes.c_void_p()
                if kind.value==7:self.call('hipGraphEventRecordNodeGetEvent',node,ctypes.byref(event))
                nodes[node]=(kind.value,event.value)
            size=ctypes.c_size_t();self.call('hipGraphGetEdges',handle,None,None,ctypes.byref(size))
            if size.value!=len(nodes)-1:raise graph.Unsupported('Unexpected complete BLAS graph edge count')
            a=(ctypes.c_void_p*size.value)();b=(ctypes.c_void_p*size.value)();self.call('hipGraphGetEdges',handle,a,b,ctypes.byref(size))
            return graph.validate_chain(nodes,list(zip(a,b)),int(start.cuda_event),int(end.cuda_event),kernels)
    class LayoutTimer(graph.CapturedTimer):
        def __init__(self,torch,api,job,pressure,calls,kernels_per_call=None):
            self.torch=torch;self.calls=calls;self.start=torch.cuda.Event(enable_timing=True,external=True);self.end=torch.cuda.Event(enable_timing=True,external=True)
            self.start.record();pressure();self.end.record();self.end.synchronize()
            self.pre_capture_elapsed_us=self.start.elapsed_time(self.end)*1000
            if not math.isfinite(self.pre_capture_elapsed_us) or self.pre_capture_elapsed_us<=0:raise graph.Unsupported('Invalid pre-capture event interval')
            self.graph=torch.cuda.CUDAGraph(keep_graph=True)
            try:
                with torch.cuda.graph(self.graph):
                    self.start.record()
                    for _ in range(calls):job()
                    self.end.record()
                self.topology=api.inspect(self.graph,self.start,self.end,calls,kernels_per_call);self.kernels=self.topology['kernel_nodes']
                self.graph.instantiate();self.first_replay_elapsed_us=self.sample()
                if self.first_replay_elapsed_us==self.pre_capture_elapsed_us:raise graph.Unsupported('Captured event timestamp still equals its prior window')
            except BaseException:
                self.graph.reset();raise
    return LayoutAPI,LayoutTimer


def captured_shape(torch,native,graph,api,Timer,n,k,m,flush,report,progress,out):
    generator=torch.Generator(device='cpu').manual_seed(573+n+k+m)
    x=torch.randn(m,k,generator=generator).bfloat16().to('cuda');w=(torch.randn(n,k,generator=generator)*.02).bfloat16().to('cuda')
    column=w.t().contiguous().t();lanes=[LayoutLane(torch,x,weight,label) for weight,label in ((w,'row_contiguous'),(column,'column_contiguous'))];timers=[]
    if not compare_bits(torch,w,column)['accepted']:raise RuntimeError('Captured weight layout identity failed')
    try:
        with progress.stage(f'capture-layout-N{n}-K{k}-M{m}'):
            for lane in lanes:
                for _ in range(3):lane()
            expected=[l.out.clone() for l in lanes];torch.cuda.synchronize()
            for lane in lanes:timers.append(Timer(torch,api,lane,lambda:flush.sum(),1))
            timers.append(Timer(torch,api,lambda:None,lambda:flush.sum(),0))
            for i,lane in enumerate(lanes):timers.append(Timer(torch,api,lane,lambda:flush.sum(),4,timers[i].kernels))
            first,second,empty,four,four_column=timers
            freshness=[graph.check_output_freshness(torch,native,timers[i],lanes[i].out,expected[i]) for i in range(2)]
            freshness += [graph.check_output_freshness(torch,native,timers[3+i],lanes[i].out,expected[i]) for i in range(2)]
            saved=x.clone();x[:,0]+=7
            for lane in lanes:lane()
            changed=[l.out.clone() for l in lanes]
            if all(compare_bits(torch,a,b)['accepted'] for a,b in zip(expected,changed)):raise graph.Unsupported('Changed-input control did not change either output')
            changed_checks=[]
            for i in (0,1,3,4):
                lane_index=i if i<2 else i-3;lane=lanes[lane_index];lane.out.fill_(float('nan'));timers[i].sample()
                check=compare_bits(torch,lane.out,changed[lane_index])
                if not check['accepted'] or not lane.canaries():raise graph.Unsupported('Captured BLAS changed-input replay failed')
                changed_checks.append(check)
            x.copy_(saved)
            for lane in lanes:lane()
            controls=[[t.sample() for _ in range(3)] for t in (first,empty,four)]
            if not statistics.median(controls[2])>statistics.median(controls[0])>statistics.median(controls[1]):raise graph.Unsupported('Complete BLAS zero/one/four-call intervals do not respond')
            for lane,value in zip(lanes,expected):
                if not compare_bits(torch,lane.out,value)['accepted'] or not lane.canaries():raise graph.Unsupported('Restored captured input output differs')
            report['graph_controls'].append(dict(n=n,k=k,rows=m,node_receipts=[t.topology for t in timers],call_counts=[t.calls for t in timers],
                pre_capture_us=[t.pre_capture_elapsed_us for t in timers],first_replay_us=[t.first_replay_elapsed_us for t in timers],
                zero_one_four_call_control_us=dict(single=controls[0],empty=controls[1],four=controls[2]),output_freshness=freshness,
                changed_input_replay_checks=changed_checks,output_snapshots_cloned_before_following_calls=True,
                cross_layout_output_bits=compare_bits(torch,*expected),fixed_output_pointers_canaries_exact=True))
        for mode in TIMING['cache_modes']:
            for calls,indices in ((1,(0,1)),(4,(3,4))):
                with progress.stage(f'layout-{mode}-{calls}call-N{n}-K{k}-M{m}'):
                    def measured(timer):
                        if mode=='flushed256MiB':flush.sum()
                        return timer.sample()
                    pairs=[]
                    for rep in range(16):
                        order=indices if rep%2==0 else tuple(reversed(indices));values={i:measured(timers[i]) for i in order}
                        pairs.append([values[indices[0]],values[indices[1]]])
                    duplicate=[[measured(timers[indices[0]]),measured(timers[indices[0]])] for _ in range(4)]
                    empty_samples=[measured(empty) for _ in range(4)]
                    report['timings'].append(dict(n=n,k=k,rows=m,call_count=calls,cache_mode=mode,baseline_candidate_pairs_us=pairs,
                        baseline_duplicate_pairs_us=duplicate,empty_event_control_us=empty_samples,
                        median_paired_delta_us=statistics.median(b-a for a,b in pairs),scope=SCOPE,empty_control_subtracted=False,
                        per_replay_read_before_reuse=True,kernel_nodes=[timers[i].kernels for i in indices],numerical_identity_is_not_asserted=True))
                    if not all(l.canaries() for l in lanes):raise RuntimeError('Timed output canary or pointer changed')
                    report['memory']['current']=native.check_memory(torch);atom(out,report)
        report['actual_dispatches'].append(dict(n=n,k=k,rows=m,lanes=[l.receipt() for l in lanes]))
    finally:
        for timer in timers:timer.reset()


def complete_timings(torch,native,graph,report,progress,out):
    with progress.stage('layout-timing-allocation-and-API'):
        flush=torch.ones(256*1024*1024//4,device='cuda',dtype=torch.float32)
        native.check_memory(torch);API,Timer=event_classes(graph);api=API();report['HIP_runtime_library_sha256']=sha(graph.HIPLIB)
    for n,k in SHAPES:
        for m in ROWS:captured_shape(torch,native,graph,api,Timer,n,k,m,flush,report,progress,out)
    if len(report['graph_controls'])!=len(SHAPES)*len(ROWS) or len(report['timings'])!=TIMING['groups']:raise RuntimeError('Missing layout timing groups')


def run(plan,bundle,out):
    out=run_outputs(out,bundle);verify(plan,bundle);fresh_json(out,dict(status='OWNED_LAYOUT_OUTPUT_GPU_NOT_INITIALIZED'))
    graph=load(bundle/'graph-v1-helper.py','layout_event_run');native=load(bundle/'native-v5-helper.py','layout_native_run');graph.atom=atom;native.atom=atom
    fd=os.open(out.parent/'progress.jsonl',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600);os.close(fd)
    progress=native.Progress(out);progress.emit('START','bf16-layout-prefill');faulthandler.dump_traceback_later(60,repeat=True)
    report=dict(status='RUNNING',correctness=[],timings=[],graph_controls=[],actual_dispatches=[],memory={},scope=SCOPE,model_requests=False,hardware_counters=False)
    try:
        with progress.stage('torch-import'):
            import torch
        with progress.stage('GPU-initialization'):
            report['gpu_arch']=native.initialize(torch);torch.backends.cuda.matmul.allow_tf32=False
            report['Torch_version']=torch.__version__;report['FP32_reference_allow_tf32']=torch.backends.cuda.matmul.allow_tf32
            report['memory']['startup']=native.check_memory(torch)
        native_cases(torch,native,report,progress,out)
        complete_timings(torch,native,graph,report,progress,out)
        report.update(status='BF16_LAYOUT_PREFILL_COMPLETE',timing_status='TORCH_MM_LAYOUT_CONTROL_CAPTURED_EVENTS_SUPPORTED',model_numerical_quality='UNASSESSED',arithmetic_identity='REPORTED_NOT_ASSERTED')
        report['memory']['final']=native.check_memory(torch);atom(out,report);progress.emit('COMPLETE','bf16-layout-prefill');return 0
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
