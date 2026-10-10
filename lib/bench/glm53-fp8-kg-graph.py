#!/usr/bin/env python3
"""Prepare or run an original-KG16 versus original-KG8 captured component control."""
from __future__ import annotations
import argparse
import faulthandler
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ORIGIN = G/'prefill/codex/fp8-scale-graph-fixture-v1'
ORIGIN_SHA = 'f591d8e106b7140fd80303577a67ed4f157b56500d267412e98d4c0902c4f628'
OFFLINE = G/'prefill/codex/fp8-distinct-u32-offline-v1'
RUNTIME = '/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20'
BASELINE_SHA = '16a8fb2fe2ba67117f48a815ec42d71e091659dc7d030ed29c140c26ccd89e8e'
COPIES = {'remote-helper.py':'graph-v1-helper.py', 'plan.json':'graph-v1-plan.json',
          'native-v5-helper.py':'native-v5-helper.py', 'native-v5-plan.json':'native-v5-plan.json',
          'baseline.py':'baseline.py', 'candidate.py':'candidate.py'}
MODULES = set(COPIES.values()) | {'kg-cpu.json', 'kg-ir-review.json'}
BOUNDS = dict(fixture_seconds=600, guardian_seconds=630, parent_seconds=660,
              max_allocated_bytes_exclusive=1<<30, max_reserved_bytes_exclusive=1<<30)
TIMING = dict(rows=[1,2,4,8], experts=64, n=1024, k=4096, topk=8,
              repetitions=16, duplicate_pairs=4, empty_controls=4,
              patterns=['uniform64','shared8'], cache_modes=['warm','flushed256MiB'])
EVENTS = dict(external=True, enable_timing=True, keep_graph=True,
              read_each_replay_before_reuse=True, node_types=dict(kernel=0,event_record=7),
              empty_graph_nodes=2, single_graph_nodes=3, four_launch_graph_nodes=6)
NUMERICS = dict(original_cases=47, full32_group_scale_cases=32, direct_k4096_cases=12,
                total_cases=91, gather=False, KG=[16,8], BLOCK_N=2,
                policy='Exact non-NaN bits AND NaN positions/sign/payload; no tolerance before timing')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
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
    protected=[ORIGIN,ORIGIN.with_name('fp8-scale-native-fixture-v5'),OFFLINE,Path('/nix/store')]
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
def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def prepare(out):
    out=fresh_output(out)
    assert sha(ORIGIN/'manifest.json') == ORIGIN_SHA
    for name,pin in json.loads((ORIGIN/'manifest.json').read_text())['files'].items():
        assert sha(ORIGIN/name)==pin
    out.mkdir(mode=0o700)
    for before,after in COPIES.items(): shutil.copyfile(ORIGIN/before,out/after)
    for before,after in [('kg-cpu.json','kg-cpu.json'),('kg-ir-review-v2.json','kg-ir-review.json')]:
        shutil.copyfile(OFFLINE/before,out/after)
    shutil.copyfile(__file__,out/'remote-helper.py')
    old=json.loads((ORIGIN/'plan.json').read_text())
    plan=dict(schema='GLM53_FP8_KG_CAPTURED_EVENTS_V1',runtime=RUNTIME,
              origin_manifest_sha256=ORIGIN_SHA,remote_helper_sha256=sha(out/'remote-helper.py'),
              modules={name:sha(out/name) for name in sorted(MODULES)},API_sources=old['API_sources'],
              bounds=BOUNDS,timing=TIMING,events=EVENTS,numerics=NUMERICS,
              same_baseline_source_both_lanes=BASELINE_SHA,
              unused_candidate_source='candidate.py is retained only for unmodified native-v5 source verification; never loaded/executed',
              model_requests=False,hardware_counters=False,
              scope='Captured external-event elapsed for original KG16 versus original KG8. Graph/event/device scheduling remains; no empty subtraction, physical DRAM, roofline, fleet-exclusivity or model performance claim.',
              status='GPU_NOT_RUN')
    fresh_json(out/'plan.json',plan);fresh_json(out/'cpu.json',cpu(plan,out));return plan


def verify(plan,bundle):
    if sha(__file__)!=plan['remote_helper_sha256']: raise RuntimeError('Frozen KG helper mismatch')
    if (plan['schema']!='GLM53_FP8_KG_CAPTURED_EVENTS_V1' or plan['runtime']!=RUNTIME
            or plan['origin_manifest_sha256']!=ORIGIN_SHA): raise RuntimeError('Unsupported KG plan')
    for key,expected in [('bounds',BOUNDS),('timing',TIMING),('events',EVENTS),('numerics',NUMERICS)]:
        if plan[key]!=expected: raise RuntimeError('Unsupported '+key+' contract')
    if plan['same_baseline_source_both_lanes']!=BASELINE_SHA or sha(bundle/'baseline.py')!=BASELINE_SHA:
        raise RuntimeError('Original baseline source required for both lanes')
    if set(plan['modules'])!=MODULES: raise RuntimeError('Incomplete KG source inventory')
    for name,pin in plan['modules'].items():
        if sha(bundle/name)!=pin: raise RuntimeError('Frozen KG dependency mismatch')
    graph=load(bundle/'graph-v1-helper.py','kg_graph_verify')
    old=json.loads((bundle/'graph-v1-plan.json').read_text())
    graph.verify(old,bundle)
    if plan['API_sources']!=old['API_sources']: raise RuntimeError('Changed HIP/Torch API sources')
    if plan['model_requests'] is not False or plan['hardware_counters'] is not False:
        raise RuntimeError('Unsupported experiment scope')


def cpu(plan,bundle):
    verify(plan,bundle)
    graph=load(bundle/'graph-v1-helper.py','kg_graph_cpu')
    graph.cpu(json.loads((bundle/'graph-v1-plan.json').read_text()),bundle)
    result=json.loads((bundle/'kg-cpu.json').read_text())
    if (result['status']!='CPU_INTERPRETER_EXACT_FOR_TESTED_CASES_GPU_UNTESTED'
            or result['gpu_initialized'] is not False or result['source_sha256']!=BASELINE_SHA
            or len(result['scale_cases'])!=32 or len(result['projection_cases'])!=12):
        raise RuntimeError('Incomplete offline direct KG comparison')
    for row in result['scale_cases']+result['projection_cases']:
        if not row['non_nan_bits_exact'] or not row['nan_positions_exact'] or row['nan_payload_bit_differences']:
            raise RuntimeError('Offline KG equality failure')
    if not result['masked_negative_zero_becomes_positive_zero']:
        raise RuntimeError('Missing signed-zero source control')
    if sum(bool(r.get('negative_group_order_rejected')) for r in result['projection_cases'])!=3:
        raise RuntimeError('Missing cancellation group-order negative controls')
    review=json.loads((bundle/'kg-ir-review.json').read_text())
    if review['status']!='CPU_SOURCE_IR_ISA_FEASIBLE_NATIVE_UNTESTED' or review['gpu_initialized'] is not False:
        raise RuntimeError('Missing source/IR feasibility audit')
    return dict(status='CPU_SOURCE_AND_REFERENCE_PASS',GPU_initialized=False,GPU_run=False,
                original_kernel_source_same=True,gather_OFF_both_lanes=True,
                paired_interpreter_cases=44,native_direct_cases_required=91,
                runtime_graph_support='UNMEASURED',
                limits=['No native KG16/KG8 equality or performance proof yet.',
                        'Static VGPR decrease does not prove occupancy or timing benefit.'])


class KernelLane:
    def __init__(self,kernel,kg): self.kernel=kernel;self.kg=kg
    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            if len(args)!=16: raise RuntimeError('Unexpected original-kernel arguments')
            values=list(args);k=values[8]
            if k not in (128,512,4096) or values[13]!=2 or values[14]!=min(16,k//128):
                raise RuntimeError('Unexpected original KG or128-dot geometry')
            values[14]=min(self.kg,k//128)
            if (k//128)%values[14]: raise RuntimeError('Unsupported partial K-group tile')
            if kwargs!=dict(num_warps=4,num_stages=1): raise RuntimeError('Changed kernel launch policy')
            return self.kernel[grid](*values,**kwargs)
        return launch


class ScaleLane:
    def __init__(self,kernel,kg): self.kernel=kernel;self.kg=kg
    def __getitem__(self,grid):
        if grid!=(1,): raise RuntimeError('Unexpected scalar diagnostic grid')
        def launch(s,out,kg,gather,wrong_index=False):
            if kg not in (1,2,4,8,16): raise RuntimeError('Unexpected scale group extent')
            if wrong_index:
                # Deliberately wrong legacy diagnostic only; never a positive lane.
                return self.kernel[grid](s,out,kg,True,True)
            tile=min(self.kg,kg)
            for start in range(0,kg,tile):
                self.kernel[grid](s[start:start+tile],out[start:start+tile],tile,False)
        return launch


class Lane:
    def __init__(self,original,kg):
        if kg not in (16,8): raise RuntimeError('Unsupported KG lane')
        self.kg=kg
        self._gfx1151_fp8_moe_gemv=KernelLane(original._gfx1151_fp8_moe_gemv,kg)
        self.scale_probe=ScaleLane(original.scale_probe,kg)


def direct_checks(torch,native,modules,report,progress,out,launch):
    edge=[0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,
          0x3f800000,0xbf800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,
          0x7fc00000,0xffc00000,0x7f800001,0xff800001]
    with progress.stage('direct-full32-scale-edges'):
        for shift in range(32):
            raw=[edge[(i+shift)%len(edge)] for i in range(32)]
            s=torch.tensor([x if x<2**31 else x-2**32 for x in raw],dtype=torch.int32,device='cuda').view(torch.float32)
            outputs=[torch.empty(32,device='cuda') for _ in modules]
            for module,dst in zip(modules,outputs):
                for start in (0,16): module.scale_probe[(1,)](s[start:start+16],dst[start:start+16],16,False)
            row=native.compare(torch,*outputs);row.update(kind='direct_full32_scale_edges',shift=shift,input_bits=raw)
            report['correctness'].append(row)
    generator=torch.Generator(device='cpu').manual_seed(538)
    for kind in ('random_finite','all_finite_fn_codes','fn_nan_codes','cancel_group_order'):
        for mul,skip in ((False,False),(True,False),(False,True)):
            with progress.stage('direct-'+kind+'-mul'+str(int(mul))+'-skip'+str(int(skip))):
                e,n,k,m,topk=2,128,4096,2,2;groups=32;arows=m*topk if mul else m
                a=(torch.randn(arows,k,generator=generator)*.25).to(torch.float8_e4m3fn)
                w=(torch.randn(e,n,k,generator=generator)*.25).to(torch.float8_e4m3fn)
                scales=(torch.rand(arows,groups*2,generator=generator)+.01)[:,::2]
                ws=torch.rand(e,n//128,groups,generator=generator)+.01
                if kind in ('all_finite_fn_codes','fn_nan_codes'):
                    codes=torch.arange(256,dtype=torch.int32).to(torch.uint8)
                    if kind=='all_finite_fn_codes': codes=codes[(codes!=127)&(codes!=255)]
                    a=codes.repeat((arows*k+len(codes)-1)//len(codes))[:arows*k].reshape(arows,k).view(torch.float8_e4m3fn)
                    w=codes.flip(0).repeat((e*n*k+len(codes)-1)//len(codes))[:e*n*k].reshape(e,n,k).view(torch.float8_e4m3fn)
                    scales.fill_(.125);ws.fill_(.125)
                elif kind=='cancel_group_order':
                    a.fill_(1);w.fill_(1);scales.fill_(1);ws.zero_()
                    ws[...,0]=2**17;ws[...,1]=-(2**17);ws[...,2]=1/128
                # Recreate the strided CUDA scale view, not a compact .to() copy.
                storage=torch.empty(arows,groups*2,device='cuda');asc=storage[:,::2];asc.copy_(scales)
                a=a.to('cuda');w=w.to('cuda');ws=ws.to('cuda')
                ids=torch.tensor([[0,1],[0,-1]],dtype=torch.int32,device='cuda')
                routes=torch.tensor([[.25,0],[-.5,1]],device='cuda')
                buffers=[torch.full((m*topk*n+16,),-123.,dtype=torch.bfloat16,device='cuda') for _ in modules]
                outputs=[buf[8:-8].reshape(m*topk,n) for buf in buffers]
                for module,dst in zip(modules,outputs):
                    dst.fill_(float('nan'));launch(module,a,w,dst,asc,ws,ids,routes,1 if mul else topk,mul,skip)
                row=native.compare(torch,*outputs)
                row.update(kind='direct_k4096_projection',name=kind,mul_route=mul,skip_zero=skip,
                           KG=[16,8],n=n,k=k,activation_scale_strides=list(asc.stride()))
                assert all(bool((buf[:8]==-123).all()) and bool((buf[-8:]==-123).all()) for buf in buffers)
                assert bool((outputs[0][-1]==0).all()) and bool((outputs[1][-1]==0).all())
                if skip: assert bool((outputs[0][1]==0).all()) and bool((outputs[1][1]==0).all())
                row.update(canaries_exact=True,invalid_rows_zero=True)
                if kind!='fn_nan_codes':
                    ac=a.cpu().double();wc=w.cpu().double();sc=asc.cpu().double();sw=ws.cpu().double()
                    ref=torch.zeros(m*topk,n,dtype=torch.float64)
                    for slot,expert in enumerate(ids.cpu().reshape(-1).tolist()):
                        if expert<0 or (skip and slot==1): continue
                        ar=slot if mul else slot//topk
                        av=ac[ar].reshape(groups,128)*sc[ar,:,None]
                        bv=wc[expert].reshape(n,groups,128)*sw[expert,0][None,:,None]
                        ref[slot]=bv.reshape(n,k)@av.reshape(k)
                        if mul: ref[slot]*=routes.cpu().reshape(-1)[slot].double()
                    assert bool(torch.isfinite(ref).all()) and bool(torch.isfinite(outputs[0]).all())
                    error=outputs[0].cpu().double()-ref
                    row['fp64_reference']=dict(finite=True,max_absolute_error=float(error.abs().max()),
                                               relative_l2_error=float(error.norm()/ref.norm()) if ref.norm()>0 else None)
                if kind=='cancel_group_order':
                    assert bool((outputs[0][0]==(.25 if mul else 1)).all())
                    bad_scales=ws.clone();bad_scales[...,1]=ws[...,2];bad_scales[...,2]=ws[...,1]
                    wrong=torch.empty_like(outputs[0]);launch(modules[1],a,w,wrong,asc,bad_scales,ids,routes,1 if mul else topk,mul,skip)
                    if native.compare(torch,outputs[0],wrong)['accepted']: raise RuntimeError('Changed group-order control was not rejected')
                    row['negative_group_order_rejected']=True
                report['correctness'].append(row);report['memory']['current']=native.check_memory(torch);atom(out,report)


def require_exactness(report):
    rows=report['correctness']
    kinds=[r['kind'] for r in rows]
    expected={'scale_edges':37,'projection':8,'graph_replay':2,
              'direct_full32_scale_edges':32,'direct_k4096_projection':12}
    if len(rows)!=91 or any(kinds.count(k)!=v for k,v in expected.items()) or set(kinds)!=set(expected):
        raise RuntimeError('Incomplete native KG comparison coverage')
    if not report['wrong_index_rejected'] or any(not r['accepted'] or r['nan_payload_differing_elements'] for r in rows):
        raise RuntimeError('Native direct KG equality gate failed')
    direct=[r for r in rows if r['kind']=='direct_k4096_projection']
    if sum(bool(r.get('negative_group_order_rejected')) for r in direct)!=3:
        raise RuntimeError('Missing native cancellation-order controls')


def run(plan,bundle,out):
    out=run_outputs(out,bundle)
    verify(plan,bundle)
    fresh_json(out,dict(status='OWNED_NEW_KG_OUTPUT_GPU_NOT_INITIALIZED'))
    graph=load(bundle/'graph-v1-helper.py','kg_graph_run')
    native=load(bundle/'native-v5-helper.py','kg_native_run')
    # Numerical/capture source bytes remain unchanged. Route their JSON writes
    # through this wrapper's unique exclusive temp writer, and claim the append
    # log before Progress can open it. No predictable inherited .tmp is opened.
    graph.atom=atom;native.atom=atom
    log=out.parent/'progress.jsonl'
    fd=os.open(log,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600);os.close(fd)
    progress=native.Progress(out);progress.emit('START','kg-captured-runner')
    faulthandler.dump_traceback_later(60,repeat=True)
    report=dict(status='RUNNING',correctness=[],timings=[],graph_controls=[],wrong_index_rejected=False,
                memory={},scope=plan['scope'],gather_OFF_both_lanes=True,KG=[16,8],
                model_requests=False,hardware_counters=False,nan_policy=NUMERICS['policy'])
    try:
        with progress.stage('KG-source-verification'): verify(plan,bundle)
        with progress.stage('torch-import'):
            import torch
        with progress.stage('cuda-initialization'):
            report['gpu_arch']=native.initialize(torch);torch.manual_seed(573);report['memory']['startup']=native.check_memory(torch)
        with progress.stage('same-original-module-load'):
            original=native.load(bundle/'baseline.py','kg_original_baseline')
            modules=[Lane(original,kg) for kg in (16,8)]
        launch=native.correctness(torch,modules,report,progress,out)
        direct_checks(torch,native,modules,report,progress,out,launch)
        require_exactness(report);report['native_exactness_status']='PASS_ALL91_DIRECT_COMPARISONS'
        atom(out,report)
        graph.graph_timings(torch,native,modules,launch,plan,report,progress,out)
        report.update(status='KG_CAPTURED_EVENT_COMPONENT_COMPLETE',timing_status='CAPTURED_EXTERNAL_EVENTS_SUPPORTED',
                      model_numerical_quality='UNASSESSED')
        report['memory']['final']=native.check_memory(torch);atom(out,report);progress.emit('COMPLETE','kg-captured-runner');return 0
    except BaseException as error:
        report.update(graph.error_receipt(error))
        if 'torch' in locals() and torch.cuda.is_initialized(): report['memory']['failed']=native.memory(torch)
        atom(out,report);atom(out.parent/'failure.json',dict(error_type=type(error).__name__,last_progress=json.loads(progress.output.read_text())))
        if isinstance(error,graph.Unsupported): return 3
        raise
    finally: faulthandler.cancel_dump_traceback_later()


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--out',type=Path,required=True)
    for name in ('cpu','run'):
        p=sub.add_parser(name);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
        if name=='run': p.add_argument('--campaign-lock-held',action='store_true',required=True)
    args=parser.parse_args()
    if args.action=='prepare': prepare(args.out);return 0
    plan=json.loads(args.plan.read_text())
    if args.action=='cpu':
        out=fresh_output(args.out,args.plan.parent)
        fresh_json(out,cpu(plan,args.plan.parent));return 0
    return run(plan,args.plan.parent,args.out)
if __name__=='__main__': raise SystemExit(main())
