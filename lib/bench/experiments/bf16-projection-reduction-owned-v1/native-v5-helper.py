#!/usr/bin/env python3
"""Bounded synthetic FP8 component fixture. Import/prepare/cpu never initialize a GPU."""
from __future__ import annotations

import argparse
import contextlib
import datetime
import faulthandler
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import statistics
import time

G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ORIGIN = G/'prefill/codex/fp8-scale-gather-plan-v2'
ORIGIN_SHA = 'd1563b35503182ad190062bb2415f138d90788944eae64b4b1db321dfa7a8c47'
RUNTIME = '/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20'
MAX_MEMORY = 1 << 30
NAN_POLICY = 'Require matching NaN positions and exact non-NaN bits; record payload/sign differences separately. No finite mismatch accepted.'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atom(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


class Progress:
    def __init__(self, output):
        self.output = output.parent/'progress.json'
        self.log = output.parent/'progress.jsonl'
        self.start = time.monotonic(); self.sequence = 0

    def emit(self, event, stage):
        self.sequence += 1
        row = dict(schema='GLM53_FP8_SCALE_PROGRESS_V1', sequence=self.sequence,
                   event=event, stage=stage, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   wall_time_ns=time.time_ns(), host_elapsed_seconds=time.monotonic()-self.start)
        atom(self.output, row)
        with self.log.open('a') as stream:
            stream.write(json.dumps(row)+'\n'); stream.flush(); os.fsync(stream.fileno())
        print(json.dumps(row), flush=True)

    @contextlib.contextmanager
    def stage(self, name):
        self.emit('BEGIN', name)
        try:
            yield
        except BaseException:
            self.emit('ERROR', name); raise
        else:
            self.emit('END', name)


def prepare(out):
    assert not out.exists(), 'Never overwrite a frozen bundle'
    assert sha(ORIGIN/'manifest.json') == ORIGIN_SHA
    origin = json.loads((ORIGIN/'manifest.json').read_text())
    for row in origin['files']:
        assert sha(ORIGIN/row['path']) == row['sha256']
    out.mkdir(parents=True)
    for name in ('baseline.py', 'candidate.py'):
        shutil.copyfile(ORIGIN/'compile'/name, out/name)
    shutil.copyfile(Path(__file__), out/'remote-helper.py')
    plan = dict(schema='GLM53_FP8_SCALE_NATIVE_V1', runtime=RUNTIME, seed=573,
                origin_manifest_sha256=ORIGIN_SHA, remote_helper_sha256=sha(out/'remote-helper.py'),
                component_scope='Synthetic per-route gate/up; no installed/default changes or full-model qualification',
                source_inventory=json.loads((ORIGIN/'compile/compile.json').read_text())['source_pins'],
                modules={name:sha(out/name) for name in ('baseline.py','candidate.py')},
                memory=dict(max_allocated_bytes=MAX_MEMORY, max_reserved_bytes=MAX_MEMORY,
                            weight_bytes=64*1024*4096, flush_bytes=256*1024*1024,
                            torch_accounting_only=True),
                bounds=dict(fixture_seconds=600, guardian_seconds=630, parent_seconds=660),
                timing=dict(rows=[1,2,4,8], experts=64, n=1024, k=4096, topk=8, repetitions=16,
                            patterns=['uniform64','shared8'], cache_modes=['warm','flushed256MiB'],
                            ordering='AB/BA alternates per pair; flush once before each kernel, outside events'),
                nan_policy=NAN_POLICY,
                quality_status='NATIVE_NOT_RUN', hardware_counters=False, model_requests=False,
                isolation='Campaign lease and strict idle only; no exclusive fleet or hardware-activity claim',
                cache_boundary='Warm means no deliberate flush; 256MiB read-only pressure is not proven DRAM-cold')
    atom(out/'plan.json', plan)
    cpu = cpu_check(plan, out)
    atom(out/'cpu.json', cpu)
    return plan


def verify(plan, bundle):
    if sha(Path(__file__)) != plan['remote_helper_sha256']:
        raise RuntimeError('Frozen helper checksum mismatch')
    if plan['runtime'] != RUNTIME or plan['schema'] != 'GLM53_FP8_SCALE_NATIVE_V1':
        raise RuntimeError('Unsupported runtime/plan')
    if plan['memory']['max_allocated_bytes'] != MAX_MEMORY or plan['memory']['max_reserved_bytes'] != MAX_MEMORY:
        raise RuntimeError('Unsupported memory bounds')
    if (plan['seed'] != 573 or plan['bounds'] != dict(fixture_seconds=600, guardian_seconds=630, parent_seconds=660)
            or plan['hardware_counters'] is not False or plan['model_requests'] is not False
            or plan['nan_policy'] != NAN_POLICY):
        raise RuntimeError('Unsupported execution contract')
    if set(plan['modules']) != {'baseline.py', 'candidate.py'} or len(plan['source_inventory']) != 2:
        raise RuntimeError('Incomplete source inventory')
    expected_sources = {
        RUNTIME+'/lib/python3.13/site-packages/sglang/kernels/ops/moe/fused_moe_triton_kernels.py':
            '446a841ec1e25df0ebe3b88f2778c469d5479d8beca014f00f25708f12505ded',
        RUNTIME+'/lib/python3.13/site-packages/sglang/kernels/ops/quantization/fp8_utils.py':
            '67dfe9869f2e79250f8cef9a14f1c32cb93cf8f02807f42841411990848881e6',
    }
    if {r['path']:r['sha256'] for r in plan['source_inventory']} != expected_sources:
        raise RuntimeError('Installed source checksum inventory mismatch')
    if plan['memory'] != dict(max_allocated_bytes=MAX_MEMORY,max_reserved_bytes=MAX_MEMORY,
                              weight_bytes=64*1024*4096,flush_bytes=256*1024*1024,torch_accounting_only=True):
        raise RuntimeError('Unsupported memory payload')
    if plan['timing'] != dict(rows=[1,2,4,8], experts=64, n=1024, k=4096, topk=8, repetitions=16,
                            patterns=['uniform64','shared8'], cache_modes=['warm','flushed256MiB'],
                            ordering='AB/BA alternates per pair; flush once before each kernel, outside events'):
        raise RuntimeError('Unsupported timing geometry')
    for row in plan['source_inventory']:
        if sha(row['path']) != row['sha256']:
            raise RuntimeError('Installed source checksum mismatch')
    for name, expected in plan['modules'].items():
        if name not in ('baseline.py','candidate.py') or sha(bundle/name) != expected:
            raise RuntimeError('Frozen module checksum mismatch')


def cpu_check(plan, bundle):
    # No torch/triton import: immutable source proof and planned allocation bound.
    verify(plan, bundle)
    baseline=(bundle/'baseline.py').read_text(); candidate=(bundle/'candidate.py').read_text()
    old='tl.sum(tl.where(groups == g, scales_a, 0), axis=0)'
    new='tl.sum(tl.gather(scales_a, tl.full((1,), g, tl.int32), axis=0), axis=0)\n            if KG > 1:\n                scale_a = scale_a + 0.0'
    # Compare only the actual kernel, separate from the diagnostic scale helper.
    left=baseline.split('@triton.jit\ndef scale_probe')[0]
    right=candidate.split('@triton.jit\ndef scale_probe')[0]
    assert left.count(old)==1 and left.replace(old,new)==right
    payload=plan['memory']['weight_bytes']+plan['memory']['flush_bytes']
    assert payload < MAX_MEMORY*0.6
    return dict(status='CPU_SOURCE_AND_REFERENCE_PASS', torch_imported=False, GPU_run=False,
                GPU_initialized=False, original_candidate_one_expression_difference=True,
                declared_large_payload_bytes=payload, native_status='NOT_RUN',
                origin_cpu_sha256=sha(ORIGIN/'cpu/cpu.json'),
                limits=['Source checks and earlier CPU interpretation only; no generated GPU equality or timing claim.'])


def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def compare(torch, reference, candidate):
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        raise ValueError('Comparison shape/dtype mismatch')
    if reference.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError('Comparison supports BF16 and FP32 only')
    a=reference.detach().cpu(); b=candidate.detach().cpu()
    an=torch.isnan(a); bn=torch.isnan(b); nan_match=torch.equal(an,bn)
    bits_dtype=torch.int16 if a.dtype==torch.bfloat16 else torch.int32
    ab=a.view(bits_dtype); bb=b.view(bits_dtype)
    finite_mask=~an & ~bn
    finite_different=int((ab[finite_mask]!=bb[finite_mask]).sum())
    return dict(non_nan_bits_exact=finite_different==0, non_nan_differing_elements=finite_different,
                nan_positions_exact=nan_match, nan_count=int(an.sum()),
                nan_payload_differing_elements=int((ab[an & bn]!=bb[an & bn]).sum()),
                accepted=finite_different==0 and nan_match)


def memory(torch):
    return dict(allocated_bytes=torch.cuda.memory_allocated(0), reserved_bytes=torch.cuda.memory_reserved(0),
                max_allocated_bytes=torch.cuda.max_memory_allocated(0), max_reserved_bytes=torch.cuda.max_memory_reserved(0))


def check_memory(torch):
    row=memory(torch)
    if row['max_allocated_bytes']>=MAX_MEMORY or row['max_reserved_bytes']>=MAX_MEMORY:
        raise RuntimeError('Measured Torch memory exceeded declared1GiB allocation/reservation bound')
    return row


def initialize(torch):
    torch.set_num_threads(1)
    torch.cuda.init()  # allocator initialization must precede reset_peak_memory_stats(0)
    props=torch.cuda.get_device_properties(0)
    arch=props.gcnArchName.split(':')[0]
    if arch!='gfx1151' or torch.cuda.device_count()!=1:
        raise RuntimeError('Only single visible gfx1151 supported')
    torch.cuda.reset_peak_memory_stats(0)
    return arch


def correctness(torch, modules, report, progress, output):
    def launch(module,a,w,c,asc,ws,ids,routes,topk,mul=False,skip=False):
        n,k=w.shape[1:];kg=min(16,k//128)
        module._gfx1151_fp8_moe_gemv[(n//2,ids.numel())](
            a,w,c,asc,ws,ids,routes,n,k,asc.stride(0),asc.stride(1),topk,mul,2,kg,skip,
            num_warps=4,num_stages=1)
    edge=[0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,
          0x3f800000,0xbf800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,
          0x7fc00000,0xffc00000,0x7f800001,0xff800001]
    for kg in (1,2,4,8,16):
        with progress.stage('scale-edges-KG'+str(kg)):
            for start in range(0,len(edge),kg):
                codes=(edge[start:start+kg]+edge)[:kg]
                s=torch.tensor([x if x<2**31 else x-2**32 for x in codes],dtype=torch.int32,device='cuda').view(torch.float32)
                a=torch.empty(kg,device='cuda');b=torch.empty_like(a)
                modules[0].scale_probe[(1,)](s,a,kg,False)
                modules[1].scale_probe[(1,)](s,b,kg,True)
                row=compare(torch,a,b);row.update(kind='scale_edges',kg=kg,input_bits=codes)
                report['correctness'].append(row)
    with progress.stage('wrong-index-control'):
        s=torch.arange(1,17,dtype=torch.float32,device='cuda');a=torch.empty_like(s);b=torch.empty_like(s)
        modules[0].scale_probe[(1,)](s,a,16,False)
        modules[1].scale_probe[(1,)](s,b,16,True,True)
        row=compare(torch,a,b);assert not row['accepted'] and row['non_nan_differing_elements']==16
        report['wrong_index_rejected']=True
    generator=torch.Generator(device='cpu').manual_seed(573)
    for name,k,n,strided,mul,skip in [('all_finite_FN',4096,256,True,False,False),
                                     ('all_FN_including_NaNs',128,128,False,False,False),
                                     ('nan_weight',512,128,False,False,False),
                                     ('scale_edges',4096,128,False,False,False),
                                     ('route_and_invalid',512,256,True,True,False),
                                     ('skip_zero_route',512,128,False,False,True),
                                     ('signed_zero',128,128,False,False,False),
                                     ('cancellation_and_rounding',4096,128,False,False,False)]:
        with progress.stage('projection-'+name):
            e,m,topk=2,2,2;groups=k//128;arows=m*topk if mul else m
            pattern=torch.arange(256,dtype=torch.int32).to(torch.uint8)
            if name!='all_FN_including_NaNs':pattern[127]=0;pattern[255]=128
            raw=pattern.repeat((e*n*k+255)//256)[:e*n*k].reshape(e,n,k)
            ar=pattern.roll(17).repeat((arows*k+255)//256)[:arows*k].reshape(arows,k)
            if name=='nan_weight':raw[1,0,0]=127
            if name=='signed_zero':raw.fill_(128);ar.fill_(0)
            if name=='cancellation_and_rounding':
                raw.fill_(56);raw[:,:,1::2]=184;ar.fill_(56);ar[:,0]=57
            w=raw.to('cuda').view(torch.float8_e4m3fn);a=ar.to('cuda').view(torch.float8_e4m3fn)
            storage=(torch.rand(arows,groups*(2 if strided else 1),generator=generator)*0.01+0.001).to('cuda')
            asc=storage[:,::2] if strided else storage
            ws=(torch.rand(e,n//128,groups,generator=generator)*0.01+0.001).to('cuda')
            if name=='cancellation_and_rounding':asc.fill_(1.0);ws.fill_(1.00390625)
            if name=='scale_edges':
                signed=[x if x<2**31 else x-2**32 for x in edge]
                scales=torch.tensor((signed*4)[:groups],dtype=torch.int32,device='cuda').view(torch.float32)
                asc.copy_(scales);ws.copy_(scales.roll(1))
            ids=torch.tensor([[0,1],[0,-1]],dtype=torch.int32,device='cuda')
            routes=torch.tensor([[0.25,0.0],[-0.5,1.0]],device='cuda')
            buffers=[torch.full((m*topk*n+32,),-123.,dtype=torch.bfloat16,device='cuda') for _ in modules]
            outs=[x[16:-16].view(m*topk,n) for x in buffers]
            for module,c in zip(modules,outs):launch(module,a,w,c,asc,ws,ids,routes,1 if mul else topk,mul,skip)
            row=compare(torch,*outs);row.update(kind='projection',name=name,n=n,k=k,scale_strides=list(asc.stride()))
            assert all(bool((x[:16]==-123).all()) and bool((x[-16:]==-123).all()) for x in buffers)
            assert bool((outs[1][-1]==0).all())
            if skip:assert bool((outs[1][1]==0).all())
            if name=='cancellation_and_rounding':
                assert bool((outs[0][:3]==0.125).all()), 'Known BF16 round-to-even midpoint changed'
            row.update(canaries_exact=True,invalid_rows_zero=True)
            # Independently dequantized FP64 reference, outside timing and GPU memory.
            if name!='scale_edges' and bool(torch.isfinite(w.float()).all()) and bool(torch.isfinite(a.float()).all()):
                wc=w.cpu().double();ac=a.cpu().double();sc=asc.cpu().double();sw=ws.cpu().double();ref=torch.zeros(m*topk,n,dtype=torch.float64)
                for slot,expert in enumerate(ids.cpu().reshape(-1).tolist()):
                    if expert<0 or (skip and slot==1):continue
                    index=slot if mul else slot//topk
                    adeq=(ac[index].reshape(groups,128)*sc[index,:,None]).reshape(k)
                    wdeq=(wc[expert].reshape(n//128,128,groups,128)*sw[expert,:,None,:,None]).reshape(n,k)
                    ref[slot]=wdeq@adeq
                    if mul:ref[slot]*=routes.cpu().reshape(-1)[slot].double()
                error=outs[1].cpu().double()-ref
                row['fp64_reference']=dict(finite=bool(torch.isfinite(ref).all()),max_absolute_error=float(error.abs().max()),
                                           relative_l2_error=float(error.norm()/ref.norm()) if ref.norm()>0 else None)
            report['correctness'].append(row)
            if name=='all_finite_FN':
                # Capture both warmed kernels. Change contents without changing pointers.
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for module,c in zip(modules,outs):launch(module,a,w,c,asc,ws,ids,routes,topk)
                for turn in range(2):
                    a.view(torch.uint8).fill_(56+turn);asc.fill_(0.00390625*(turn+1));graph.replay()
                    eager=torch.empty_like(outs[0]);launch(modules[0],a,w,eager,asc,ws,ids,routes,topk)
                    result=compare(torch,eager,outs[1]);result.update(kind='graph_replay',turn=turn,changed_inputs=True,changed_scales=True)
                    report['correctness'].append(result)
            report['memory']['current']=check_memory(torch);atom(output,report)
    return launch


def timings(torch,modules,report,progress,output,launch,plan):
    with progress.stage('timing-allocation'):
        # Direct finite byte generation avoids a whole-weight FP32 temporary.
        w=torch.randint(0,127,(64,1024,4096),dtype=torch.uint8,device='cuda').view(torch.float8_e4m3fn)
        ws=torch.full((64,8,32),0.001,device='cuda')
        flush=torch.ones(256*1024*1024//4,device='cuda',dtype=torch.float32)
        check_memory(torch)
    for m in plan['timing']['rows']:
        for pattern in plan['timing']['patterns']:
            a=torch.full((m,4096),32,dtype=torch.uint8,device='cuda').view(torch.float8_e4m3fn)
            asc=torch.full((m,32),0.01,device='cuda');routes=torch.full((m,8),0.125,device='cuda')
            selected=torch.randperm(64,generator=torch.Generator(device='cpu').manual_seed(573+m))
            ids=(selected[:m*8].reshape(m,8) if pattern=='uniform64' else selected[:8].repeat(m,1)).to('cuda',dtype=torch.int32)
            outs=[torch.empty(m*8,1024,dtype=torch.bfloat16,device='cuda') for _ in modules]
            jobs=[lambda i=i:launch(modules[i],a,w,outs[i],asc,ws,ids,routes,8) for i in range(2)]
            with progress.stage('timing-warm-M'+str(m)+'-'+pattern):
                for job in jobs:
                    for _ in range(3):job()
                torch.cuda.synchronize()
                equality=compare(torch,*outs);assert equality['accepted']
            for mode in plan['timing']['cache_modes']:
                with progress.stage('timing-'+mode+'-M'+str(m)+'-'+pattern):
                    records=[]
                    for rep in range(plan['timing']['repetitions']):
                        pair={}
                        for i in ((0,1) if rep%2==0 else (1,0)):
                            if mode=='flushed256MiB':flush.sum()  # outside start/end events
                            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                            start.record();jobs[i]();end.record();pair[i]=(start,end)
                        records.append(pair)
                    torch.cuda.synchronize()
                    samples=[[pair[i][0].elapsed_time(pair[i][1])*1000 for i in (0,1)] for pair in records]
                    report['timings'].append(dict(rows=m,routing=pattern,cache_mode=mode,
                        expert_allocation=64,unique_experts=m*8 if pattern=='uniform64' else 8,
                        repetitions=len(samples),baseline_candidate_pairs_us=samples,
                        baseline_median_us=statistics.median(p[0] for p in samples),
                        candidate_median_us=statistics.median(p[1] for p in samples),
                        candidate_minus_baseline_pairs_us=[p[1]-p[0] for p in samples],
                        median_paired_delta_us=statistics.median(p[1]-p[0] for p in samples),
                        timing_scope='HIP-event elapsed bracketing warmed eager Triton launches; may include host enqueue/stream-starvation gaps. Read-only256MiB pressure outside events. Cache boundary unproven; no isolated-kernel, full-model or fleet-exclusivity claim.'))
                    # Same-kernel controls quantify pair ordering/cache noise.
                    duplicate=[]
                    for _ in range(4):
                        pair=[]
                        for _ in range(2):
                            if mode=='flushed256MiB':flush.sum()
                            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                            start.record();jobs[0]();end.record();pair.append((start,end))
                        duplicate.append(pair)
                    torch.cuda.synchronize()
                    report['timings'][-1]['baseline_duplicate_pairs_us']=[
                        [a.elapsed_time(b)*1000 for a,b in pair] for pair in duplicate]
                    report['timings'][-1]['duplicate_second_minus_first_us']=[
                        p[1]-p[0] for p in report['timings'][-1]['baseline_duplicate_pairs_us']]
                    report['memory']['current']=check_memory(torch);atom(output,report)


def gpu_run(plan,bundle,output):
    progress=Progress(output);progress.emit('START','runner')
    faulthandler.dump_traceback_later(60,repeat=True)
    report=dict(status='RUNNING',component_scope='UNVERIFIED_CONFIGURATION',nan_policy=NAN_POLICY,
                correctness=[],timings=[],wrong_index_rejected=False,memory={},model_requests=False,hardware_counters=False)
    try:
        with progress.stage('source-verification'):
            verify(plan,bundle)
            report['component_scope']=plan['component_scope']
        with progress.stage('torch-import'):
            import torch
        with progress.stage('cuda-initialization'):
            report['gpu_arch']=initialize(torch);torch.manual_seed(plan['seed']);report['memory']['startup']=check_memory(torch)
        with progress.stage('module-load'):
            modules=[load(bundle/name,'fp8_scale_'+name[:-3]) for name in ('baseline.py','candidate.py')]
        launch=correctness(torch,modules,report,progress,output)
        report['native_exactness_status']='PASS' if report['wrong_index_rejected'] and all(r['accepted'] for r in report['correctness']) else 'FAIL'
        if report['native_exactness_status']=='PASS':timings(torch,modules,report,progress,output,launch,plan)
        else:report['timing_status']='SKIPPED_NATIVE_EXACTNESS_FAILURE'
        report['memory']['final']=check_memory(torch)
        report['status']='NATIVE_COMPONENT_EXACTNESS_AND_TIMINGS_COMPLETE' if report['native_exactness_status']=='PASS' else 'NATIVE_COMPONENT_EXACTNESS_FAILED'
        report['model_numerical_quality']='UNASSESSED';atom(output,report);progress.emit('COMPLETE','runner')
        return report
    except BaseException as error:
        report.update(status='ERROR',error_type=type(error).__name__)
        if 'torch' in locals() and torch.cuda.is_initialized():report['memory']['failed']=memory(torch)
        atom(output,report);atom(output.parent/'failure.json',dict(error_type=type(error).__name__,last_progress=json.loads(progress.output.read_text())))
        raise
    finally:faulthandler.cancel_dump_traceback_later()


def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--out',type=Path,required=True)
    for name in ('cpu','run'):
        p=sub.add_parser(name);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
        if name=='run':p.add_argument('--campaign-lock-held',action='store_true',required=True)
    args=ap.parse_args()
    if args.action=='prepare':prepare(args.out);return 0
    plan=json.loads(args.plan.read_text());bundle=args.plan.parent
    if args.action=='cpu':atom(args.out,cpu_check(plan,bundle));return 0
    report=gpu_run(plan,bundle,args.out)
    return 0 if report['native_exactness_status']=='PASS' else 3


if __name__=='__main__':raise SystemExit(main())
