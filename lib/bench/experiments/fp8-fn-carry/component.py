#!/usr/bin/env python3
"""Prepare or run an original versus carry-decoder BLOCK_N2 captured component control."""
from __future__ import annotations
import argparse
from collections import Counter
import faulthandler
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import uuid

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ORIGIN = G/'prefill/codex/fp8-route-transpose-graph-fixture-v1'
ORIGIN_SHA = 'b954155bd0d77764614c968b5d1a0c8ffc1206544d39a10baf0a09370da61e3f'
OFFLINE = G/'codex/fp8-fn-carry-offline-v2'
FEASIBILITY = Path(__file__).parent/'offline-result.json'
FEASIBILITY_SHA = '1d6434b145cfcad4fcae1f021f8f0a98a97fed211ed980ace7cab3768d2be765'
CARRY = Path(__file__).parent/'candidate.py'
CONTRACT = Path(__file__).parent/'source-contract.py'
CARRY_SHA = '7b59b8356d7bde41f52409e39daa3f42c14f7e24dcbd6fa1ed334b6c35ec4885'
CONTRACT_SHA = '191eba8d8ceb9b46f47ff63648175e3b3aec35133b4c20cd624a710ba4f296e1'
AXES = dict(route=[1,1],N=[0,0])
RUNTIME = '/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20'
BASELINE_SHA = '16a8fb2fe2ba67117f48a815ec42d71e091659dc7d030ed29c140c26ccd89e8e'
COPIES = {'graph-v1-helper.py':'graph-v1-helper.py', 'graph-v1-plan.json':'graph-v1-plan.json',
          'native-v5-helper.py':'native-v5-helper.py', 'native-v5-plan.json':'native-v5-plan.json',
          'baseline.py':'baseline.py', 'candidate.py':'candidate.py'}
MODULES = set(COPIES.values()) | {'carry-feasibility.json','carry.py','carry-contract.py','decoder-probe.py','expected-bits.json'}
BOUNDS = dict(fixture_seconds=600, guardian_seconds=630, parent_seconds=660,
              max_allocated_bytes_exclusive=1<<30, max_reserved_bytes_exclusive=1<<30)
TIMING = dict(rows=[1,2,4,8], experts=64, n=1024, k=4096, topk=8,
              repetitions=16, duplicate_pairs=4, empty_controls=4,
              patterns=['uniform64','shared8'], cache_modes=['warm','flushed256MiB'])
EVENTS = dict(external=True, enable_timing=True, keep_graph=True,
              read_each_replay_before_reuse=True, node_types=dict(kernel=0,event_record=7),
              empty_graph_nodes=2, single_graph_nodes=3, four_launch_graph_nodes=6)
NUMERICS = dict(original_cases=47, full32_group_scale_cases=32, direct_k4096_cases=12,
                full_gate_up_geometry_cases=4,total_cases=95, gather=False, KG=[16,16], BLOCK_N=[2,2],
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
    if sha(FEASIBILITY)!=FEASIBILITY_SHA: raise RuntimeError('Reviewed BLOCK_N feasibility receipt mismatch')
    shutil.copyfile(FEASIBILITY,out/'carry-feasibility.json')
    if sha(CARRY)!=CARRY_SHA or sha(CONTRACT)!=CONTRACT_SHA: raise RuntimeError('Transpose source/contract mismatch')
    shutil.copyfile(CARRY,out/'carry.py');shutil.copyfile(CONTRACT,out/'carry-contract.py')
    for name in ('decoder-probe.py','expected-bits.json'): shutil.copyfile(Path(__file__).parent/name,out/name)
    shutil.copyfile(__file__,out/'remote-helper.py')
    old=json.loads((ORIGIN/'graph-v1-plan.json').read_text())
    plan=dict(schema='GLM53_FP8_FN_CARRY_CAPTURED_EVENTS_V1',runtime=RUNTIME,
              origin_manifest_sha256=ORIGIN_SHA,remote_helper_sha256=sha(out/'remote-helper.py'),
              modules={name:sha(out/name) for name in sorted(MODULES)},API_sources=old['API_sources'],
              bounds=BOUNDS,timing=TIMING,events=EVENTS,numerics=NUMERICS,program_ID_axes=AXES,
              baseline_source_sha256=BASELINE_SHA,carry_source_sha256=CARRY_SHA,source_contract_sha256=CONTRACT_SHA,feasibility_sha256=FEASIBILITY_SHA,
              unused_candidate_source='candidate.py is retained only for unmodified native-v5 source verification; never loaded/executed',
              model_requests=False,hardware_counters=False,
              scope='Captured external-event elapsed for original FN decoder versus carry FN decoder, BN2/KG16/original grid and gather OFF in both lanes. Graph/event/device scheduling remains; no empty subtraction, physical DRAM, roofline, fleet-exclusivity or model performance claim.',
              status='GPU_NOT_RUN')
    # Returned preparation data must not alias the verifier's contract globals.
    plan=json.loads(json.dumps(plan))
    fresh_json(out/'plan.json',plan);fresh_json(out/'cpu.json',cpu(plan,out));return plan


def verify(plan,bundle):
    if sha(__file__)!=plan['remote_helper_sha256']: raise RuntimeError('Bound transpose helper mismatch')
    if (plan['schema']!='GLM53_FP8_FN_CARRY_CAPTURED_EVENTS_V1' or plan['runtime']!=RUNTIME
            or plan['origin_manifest_sha256']!=ORIGIN_SHA): raise RuntimeError('Unsupported transpose plan')
    for key,expected in [('bounds',BOUNDS),('timing',TIMING),('events',EVENTS),('numerics',NUMERICS),('program_ID_axes',AXES)]:
        if plan[key]!=expected: raise RuntimeError('Unsupported '+key+' contract')
    if any(type(axis) is not int for values in plan['program_ID_axes'].values() for axis in values):
        raise RuntimeError('Integer physical program-ID axes required')
    if plan['baseline_source_sha256']!=BASELINE_SHA or sha(bundle/'baseline.py')!=BASELINE_SHA:
        raise RuntimeError('Original baseline source required')
    if (plan['carry_source_sha256']!=CARRY_SHA or sha(bundle/'carry.py')!=CARRY_SHA
            or plan['source_contract_sha256']!=CONTRACT_SHA or sha(bundle/'carry-contract.py')!=CONTRACT_SHA):
        raise RuntimeError('Exact transpose kernel/contract source required')
    load(bundle/'carry-contract.py','transpose_kernel_source_contract').source_contract((bundle/'baseline.py').read_text(),(bundle/'carry.py').read_text())
    if set(plan['modules'])!=MODULES: raise RuntimeError('Incomplete BLOCK_N source inventory')
    for name,pin in plan['modules'].items():
        if sha(bundle/name)!=pin: raise RuntimeError('Frozen BLOCK_N dependency mismatch')
    if (plan['feasibility_sha256']!=FEASIBILITY_SHA
            or sha(bundle/'carry-feasibility.json')!=FEASIBILITY_SHA):
        raise RuntimeError('Reviewed BLOCK_N feasibility receipt mismatch')
    graph=load(bundle/'graph-v1-helper.py','transpose_graph_verify')
    old=json.loads((bundle/'graph-v1-plan.json').read_text())
    graph.verify(old,bundle)
    if plan['API_sources']!=old['API_sources']: raise RuntimeError('Changed HIP/Torch API sources')
    if plan['model_requests'] is not False or plan['hardware_counters'] is not False:
        raise RuntimeError('Unsupported experiment scope')


def cpu(plan,bundle):
    verify(plan,bundle)
    graph=load(bundle/'graph-v1-helper.py','transpose_graph_cpu')
    graph.cpu(json.loads((bundle/'graph-v1-plan.json').read_text()),bundle)
    review=json.loads((bundle/'carry-feasibility.json').read_text())
    if sha(bundle/'carry-feasibility.json')!=FEASIBILITY_SHA or plan['feasibility_sha256']!=FEASIBILITY_SHA:
        raise RuntimeError('Reviewed BLOCK_N feasibility receipt mismatch')
    if (review['status']!='CPU_ALL256_EXACT_FP32_BITS' or review['compile_status']!='OFFLINE_COMPILE_NATIVE_UNTESTED'
            or review['GPU_initialized'] is not False or review['Triton_driver_selected'] is not False
            or review['baseline_sha256']!=BASELINE_SHA or review['candidate_sha256']!=CARRY_SHA
            or review['codes']!=256 or review['mismatches']!=0 or review['other_module_AST_identical'] is not True):
        raise RuntimeError('Incomplete carry decoder CPU/offline compile receipt')
    refs=json.loads((bundle/'expected-bits.json').read_text())
    if refs['bits']!=review['reference_bits'] or refs['bits_sha256']!=review['result_bits_sha256'] or refs['native_executed'] is not False:
        raise RuntimeError('Changed all256 original FP32 bit reference')
    return dict(status='CPU_SOURCE_AND_REFERENCE_PASS',GPU_initialized=False,GPU_run=False,
                source_change='Only per-route FN widening helper; kernel and scalar scale diagnostic unchanged',
                program_ID_axes=AXES,gather_OFF_both_lanes=True,KG=[16,16],BLOCK_N=[2,2],
                native_decoder_bit_codes_required=256,native_direct_cases_required=95,runtime_graph_support='UNMEASURED',
                limits=['CPU exact decoder bits and static compile are not native equality or performance proof.'])



class KernelLane:
    """Transpose only the physical launch grid; preserve all16 legacy arguments."""
    def __init__(self,kernel,route_axis):
        if type(route_axis) is not int or route_axis not in (1,0): raise RuntimeError('Unsupported route axis')
        self.kernel=kernel;self.route_axis=route_axis;self.block_n=2;self.dispatches={}
    def __getitem__(self,grid):
        def launch(*args,**kwargs):
            if len(args)!=16: raise RuntimeError('Unexpected original-kernel arguments')
            n,k=args[7:9]
            if (type(n) is not int or n<=0 or n%128 or type(k) is not int or k not in (128,512,4096)
                    or type(args[13]) is not int or args[13]!=2
                    or type(args[14]) is not int or args[14]!=min(16,k//128)):
                raise RuntimeError('Unexpected original BN2/KG or128-dot geometry')
            routes=args[5].numel()
            if (type(routes) is not int or routes<=0 or grid!=(n//2,routes)
                    or type(args[11]) is not int or args[11]<=0
                    or type(args[12]) is not bool or type(args[15]) is not bool):
                raise RuntimeError('Unexpected legacy launch grid or route policy')
            if kwargs!=dict(num_warps=4,num_stages=1): raise RuntimeError('Changed kernel launch policy')
            actual_grid=(routes,n//2) if self.route_axis==0 else grid
            # Kernel source swaps both program IDs; logical route/N addresses,
            # pointer identities, masks, strides and all arithmetic args survive.
            result=self.kernel[actual_grid](*args,**kwargs)
            shared=result.metadata.shared
            if type(shared) is not int or shared<0:
                raise RuntimeError('Missing compiled shared-memory metadata')
            if n==1024 and k==4096 and shared!=128:
                raise RuntimeError('Unexpected compiled shared-memory metadata for BN2')
            key=(n,k,routes,args[9],args[10],args[11],args[12],args[15],shared)
            self.dispatches[key]=self.dispatches.get(key,0)+1
            return result
        return launch
    def receipt(self):
        return [dict(n=n,k=k,routes=routes,activation_scale_strides=[asm,ask],topk=topk,
                     mul_route=mul,skip_zero=skip,BLOCK_N=2,KG=min(16,k//128),route_axis=self.route_axis,N_axis=1-self.route_axis,
                     caller_grid=[n//2,routes],dispatched_grid=[routes,n//2] if self.route_axis==0 else [n//2,routes],calls=count,
                     num_warps=4,num_stages=1,compiled_shared_bytes=shared,
                     count_scope='Host JIT submissions/capture-time calls; not per-replay GPU execution counts')
                for (n,k,routes,asm,ask,topk,mul,skip,shared),count in sorted(self.dispatches.items())]


class ScaleLane:
    def __init__(self,kernel): self.kernel=kernel
    def __getitem__(self,grid):
        if grid!=(1,): raise RuntimeError('Unexpected scalar diagnostic grid')
        def launch(s,out,kg,gather,wrong_index=False):
            if kg not in (1,2,4,8,16): raise RuntimeError('Unexpected scale group extent')
            if wrong_index:
                # Deliberately wrong legacy diagnostic only; never a positive lane.
                return self.kernel[grid](s,out,kg,True,True)
            return self.kernel[grid](s,out,kg,False)
        return launch


class Lane:
    def __init__(self,module,route_axis):
        self.route_axis=route_axis;self.block_n=2
        self._gfx1151_fp8_moe_gemv=KernelLane(module._gfx1151_fp8_moe_gemv,route_axis)
        self.scale_probe=ScaleLane(module.scale_probe)


def dispatch_receipts(modules,timing=False):
    if len(modules)!=2 or [m.route_axis for m in modules]!=[1,1]:
        raise RuntimeError('Original and axis-transposed BN2 lanes required')
    rows=[m._gfx1151_fp8_moe_gemv.receipt() for m in modules]
    for route_axis,lane in zip((1,1),rows):
        if not lane or {r['k'] for r in lane}!={128,512,4096}:
            raise RuntimeError('Missing actual native dispatch geometry')
        for row in lane:
            if (row['BLOCK_N']!=2 or row['KG']!=min(16,row['k']//128)
                    or type(row['route_axis']) is not int or row['route_axis']!=route_axis
                    or type(row['N_axis']) is not int or row['N_axis']!=1-route_axis
                    or row['dispatched_grid']!=([row['routes'],row['n']//2] if route_axis==0 else [row['n']//2,row['routes']])
                    or row['caller_grid']!=[row['n']//2,row['routes']] or row['calls']<1
                    or row['num_warps']!=4 or row['num_stages']!=1
                    or (row['n']==1024 and row['k']==4096 and row['compiled_shared_bytes']!=128)):
                raise RuntimeError('Incorrect actual axis-transposed dispatch')
        full=[r for r in lane if r['n']==1024 and r['k']==4096 and r['topk']==8]
        required={8,16,32,64} if timing else {32,64}
        if not required<={r['routes'] for r in full}:
            raise RuntimeError('Missing actual gate/up dispatch geometry')
    return rows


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
                           KG=[16,16],BLOCK_N=[2,2],n=n,k=k,activation_scale_strides=list(asc.stride()))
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


def gate_up_checks(torch,native,modules,report,progress,out,launch):
    """Untimed full-N controls, with distinguishable expert and128-row scales."""
    with progress.stage('full-gate-up-control-allocation'):
        w=torch.full((64,1024,4096),56,dtype=torch.uint8,device='cuda').view(torch.float8_e4m3fn)
        expert=torch.tensor([1<<(i%4) for i in range(64)],dtype=torch.float32,device='cuda')
        row_scale=torch.tensor([1<<i for i in range(8)],dtype=torch.float32,device='cuda')
        factors=expert[:,None]*row_scale[None,:]
        ws=torch.zeros((64,8,32),device='cuda')
        ws[...,0]=factors*(2**17);ws[...,1]=-factors*(2**17);ws[...,2]=factors/128
        native.check_memory(torch)
    for m in (4,8):
        for pattern in ('uniform64','shared8'):
            with progress.stage('full-gate-up-control-M'+str(m)+'-'+pattern):
                a=torch.full((m,4096),56,dtype=torch.uint8,device='cuda').view(torch.float8_e4m3fn)
                storage=torch.ones((m,64),device='cuda');asc=storage[:,::2]
                selected=torch.randperm(64,generator=torch.Generator(device='cpu').manual_seed(573+m))
                picked=selected[:m*8].reshape(m,8) if pattern=='uniform64' else selected[:8].repeat(m,1)
                ids=picked.to('cuda',dtype=torch.int32);ids[-1,-1]=-1
                routes=torch.full((m,8),.125,device='cuda');routes[0,1]=0
                buffers=[torch.full((m*8*1024+16,),-123.,dtype=torch.bfloat16,device='cuda') for _ in modules]
                outputs=[buf[8:-8].reshape(m*8,1024) for buf in buffers]
                expected=factors[ids.reshape(-1).clamp_min(0).long()].repeat_interleave(128,dim=1).bfloat16()
                expected[-1]=0;expected[1]=0
                for module,dst in zip(modules,outputs):
                    dst.fill_(float('nan'));launch(module,a,w,dst,asc,ws,ids,routes,8,False,True)
                row=native.compare(torch,*outputs)
                if any(not native.compare(torch,dst,expected)['accepted'] for dst in outputs):
                    raise RuntimeError('Known full gate/up cancellation output changed')
                if not all(bool((buf[:8]==-123).all()) and bool((buf[-8:]==-123).all()) for buf in buffers):
                    raise RuntimeError('Full gate/up output canary changed')
                wrong=torch.empty_like(outputs[0])
                launch(modules[1],a,w,wrong,asc,ws.roll(1,dims=1),ids,routes,8,False,True)
                if native.compare(torch,outputs[0],wrong)['accepted']:
                    raise RuntimeError('Weight-scale128-row index negative was not rejected')
                bad=ws.clone();bad[...,1]=ws[...,2];bad[...,2]=ws[...,1]
                launch(modules[1],a,w,wrong,asc,bad,ids,routes,8,False,True)
                if native.compare(torch,outputs[0],wrong)['accepted']:
                    raise RuntimeError('Full gate/up group-order negative was not rejected')
                rejected=0
                for repeat in range(m):
                    s=torch.arange(1,17,dtype=torch.float32,device='cuda')*(repeat+1)
                    correct=torch.empty_like(s);incorrect=torch.empty_like(s)
                    modules[0].scale_probe[(1,)](s,correct,16,False)
                    modules[1].scale_probe[(1,)](s,incorrect,16,True,True)
                    control=native.compare(torch,correct,incorrect)
                    if control['accepted'] or control['non_nan_differing_elements']!=16:
                        raise RuntimeError('Repeated scale-index negative was not rejected')
                    rejected+=1
                row.update(kind='full_gate_up_geometry',rows=m,routing=pattern,n=1024,k=4096,topk=8,
                           KG=[16,16],BLOCK_N=[2,2],activation_scale_strides=list(asc.stride()),
                           mul_route=False,skip_zero=True,canaries_exact=True,invalid_rows_zero=True,
                           known_cancellation_output_exact=True,negative_weight_scale_row_index_rejected=True,
                           negative_group_order_rejected=True,repeated_scalar_wrong_index_rejected=rejected,
                           negative_inputs='Roll128-row weight scales and swap K groups1/2; separate deliberate input perturbations, not positive lanes')
                report['correctness'].append(row);report['memory']['current']=native.check_memory(torch);atom(out,report)


def case_identity(row):
    kind=row['kind']
    if kind=='scale_edges': return (kind,row['kg'],tuple(row['input_bits']))
    if kind=='projection': return (kind,row['name'],row['n'],row['k'])
    if kind=='graph_replay': return (kind,row['turn'])
    if kind=='direct_full32_scale_edges': return (kind,row['shift'])
    if kind=='direct_k4096_projection': return (kind,row['name'],row['mul_route'],row['skip_zero'])
    if kind=='full_gate_up_geometry': return (kind,row['rows'],row['routing'])
    raise RuntimeError('Unknown native comparison identity')


def decoder_bit_gate(actual, references):
    """Require the native original and candidate to match every CPU reference bit."""
    expected=references['bits']
    if (len(expected)!=256 or any(type(v) is not int or not 0<=v<2**32 for v in expected)
            or hashlib.sha256(struct.pack('<256I',*expected)).hexdigest()!=references['bits_sha256']):
        raise RuntimeError('Invalid all256 decoder reference')
    if len(actual)!=2 or any(len(row)!=256 or row!=expected for row in actual):
        raise RuntimeError('Native all256 FN decoder FP32 bits differ')
    return dict(status='PASS_NATIVE_ALL256_FP32_BITS',codes=256,mismatches=0,
                signed_zeros=[0,128],half_subnormal_codes=list(range(1,8))+list(range(129,136)),
                signed_nan_codes=[127,255],signed_nan_payload_bits=[expected[127],expected[255]],
                signed_zero_exact=True,half_subnormals_exact=True,signed_nan_payloads_exact=True,
                reference_bits_sha256=references['bits_sha256'])


def decoder_bits_check(torch,native,bundle,modules,report,progress,out):
    with progress.stage('native-all256-FN-decoder-bits'):
        probe=native.load(bundle/'decoder-probe.py','carry_native_decoder_probe')
        references=json.loads((bundle/'expected-bits.json').read_text())
        codes=torch.arange(256,dtype=torch.int16).to(torch.uint8).to('cuda').view(torch.float8_e4m3fn)
        buffers=[torch.full((256,),-123,dtype=torch.int32,device='cuda') for _ in modules]
        for module,dst in zip(modules,buffers):
            probe.decoder_bits[(1,)](codes,dst,module.widen_e4m3fn_to_fp32,num_warps=4,num_stages=1)
        actual=[[int(v)&0xffffffff for v in dst.cpu().tolist()] for dst in buffers]
        report['decoder_bits']=decoder_bit_gate(actual,references)
        report['memory']['current']=native.check_memory(torch);atom(out,report)


def require_exactness(report):
    edge=[0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,0x00800000,0x80800000,
          0x3f800000,0xbf800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,
          0x7fc00000,0xffc00000,0x7f800001,0xff800001]
    expected=[('scale_edges',kg,tuple((edge[start:start+kg]+edge)[:kg]))
              for kg in (1,2,4,8,16) for start in range(0,len(edge),kg)]
    expected += [('projection',name,n,k) for name,n,k in (
        ('all_finite_FN',256,4096),('all_FN_including_NaNs',128,128),('nan_weight',128,512),
        ('scale_edges',128,4096),('route_and_invalid',256,512),('skip_zero_route',128,512),
        ('signed_zero',128,128),('cancellation_and_rounding',128,4096))]
    expected += [('graph_replay',i) for i in range(2)]
    expected += [('direct_full32_scale_edges',i) for i in range(32)]
    expected += [('direct_k4096_projection',kind,mul,skip)
                 for kind in ('random_finite','all_finite_fn_codes','fn_nan_codes','cancel_group_order')
                 for mul,skip in ((False,False),(True,False),(False,True))]
    expected += [('full_gate_up_geometry',m,pattern) for m in (4,8) for pattern in ('uniform64','shared8')]
    rows=report['correctness']
    if len(rows)!=95 or Counter(map(case_identity,rows))!=Counter(expected):
        raise RuntimeError('Incomplete native BLOCK_N comparison identities')
    if report['wrong_index_rejected'] is not True:
        raise RuntimeError('Missing native wrong-index control')
    for row in rows:
        if (any(row.get(key) is not True for key in ('accepted','non_nan_bits_exact','nan_positions_exact'))
                or any(type(row.get(key)) is not int or row[key]!=0
                       for key in ('non_nan_differing_elements','nan_payload_differing_elements'))):
            raise RuntimeError('Native direct BLOCK_N equality gate failed')
        if row['kind'] in ('projection','direct_k4096_projection','full_gate_up_geometry'):
            if row.get('canaries_exact') is not True or row.get('invalid_rows_zero') is not True:
                raise RuntimeError('Missing native row/canary controls')
        if row['kind']=='graph_replay' and (row.get('changed_inputs') is not True or row.get('changed_scales') is not True):
            raise RuntimeError('Missing changed-input/scales replay control')
        if row['kind']=='direct_k4096_projection':
            if (row.get('KG')!=[16,16] or row.get('BLOCK_N')!=[2,2] or row.get('n')!=128
                    or row.get('k')!=4096 or row.get('activation_scale_strides')!=[64,2]):
                raise RuntimeError('Changed native full-K/strided-scale geometry')
            if row['name']=='cancel_group_order' and row.get('negative_group_order_rejected') is not True:
                raise RuntimeError('Missing native cancellation-order control')
        if row['kind']=='full_gate_up_geometry':
            if (row.get('KG')!=[16,16] or row.get('BLOCK_N')!=[2,2] or row.get('n')!=1024
                    or row.get('k')!=4096 or row.get('topk')!=8 or row.get('activation_scale_strides')!=[64,2]
                    or row.get('mul_route') is not False or row.get('skip_zero') is not True
                    or any(row.get(key) is not True for key in ('known_cancellation_output_exact',
                        'negative_weight_scale_row_index_rejected','negative_group_order_rejected'))
                    or row.get('repeated_scalar_wrong_index_rejected')!=row['rows']):
                raise RuntimeError('Missing full gate/up geometry/negative controls')
        if 'fp64_reference' in row:
            reference=row['fp64_reference']
            if (reference.get('finite') is not True
                    or not math.isfinite(reference['max_absolute_error'])
                    or (reference['relative_l2_error'] is not None and not math.isfinite(reference['relative_l2_error']))):
                raise RuntimeError('Nonfinite independent reference/error report')


def run(plan,bundle,out):
    out=run_outputs(out,bundle)
    verify(plan,bundle)
    fresh_json(out,dict(status='OWNED_NEW_BLOCK_N_OUTPUT_GPU_NOT_INITIALIZED'))
    graph=load(bundle/'graph-v1-helper.py','transpose_graph_run')
    native=load(bundle/'native-v5-helper.py','transpose_native_run')
    # Numerical/capture source bytes remain unchanged. Route their JSON writes
    # through this wrapper's unique exclusive temp writer, and claim the append
    # log before Progress can open it. No predictable inherited .tmp is opened.
    graph.atom=atom;native.atom=atom
    log=out.parent/'progress.jsonl'
    fd=os.open(log,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600);os.close(fd)
    progress=native.Progress(out);progress.emit('START','carry-captured-runner')
    faulthandler.dump_traceback_later(60,repeat=True)
    report=dict(status='RUNNING',correctness=[],timings=[],graph_controls=[],wrong_index_rejected=False,
                memory={},scope=plan['scope'],gather_OFF_both_lanes=True,KG=[16,16],BLOCK_N=[2,2],program_ID_axes=AXES,
                model_requests=False,hardware_counters=False,nan_policy=NUMERICS['policy'])
    try:
        with progress.stage('carry-source-verification'): verify(plan,bundle)
        with progress.stage('torch-import'):
            import torch
        with progress.stage('cuda-initialization'):
            report['gpu_arch']=native.initialize(torch);torch.manual_seed(573);report['memory']['startup']=native.check_memory(torch)
        with progress.stage('baseline-and-carry-module-load'):
            original=native.load(bundle/'baseline.py','transpose_original_baseline')
            carry=native.load(bundle/'carry.py','fn_carry_candidate')
            modules=[Lane(original,1),Lane(carry,1)]
        decoder_bits_check(torch,native,bundle,(original,carry),report,progress,out)
        launch=native.correctness(torch,modules,report,progress,out)
        direct_checks(torch,native,modules,report,progress,out,launch)
        gate_up_checks(torch,native,modules,report,progress,out,launch)
        require_exactness(report);report['actual_dispatches']=dispatch_receipts(modules)
        report['native_exactness_status']='PASS_ALL95_DIRECT_COMPARISONS'
        atom(out,report)
        graph.graph_timings(torch,native,modules,launch,plan,report,progress,out)
        report['actual_dispatches']=dispatch_receipts(modules,timing=True)
        report.update(status='FN_CARRY_CAPTURED_EVENT_COMPONENT_COMPLETE',timing_status='CAPTURED_EXTERNAL_EVENTS_SUPPORTED',
                      model_numerical_quality='UNASSESSED')
        report['memory']['final']=native.check_memory(torch);atom(out,report);progress.emit('COMPLETE','carry-captured-runner');return 0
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
