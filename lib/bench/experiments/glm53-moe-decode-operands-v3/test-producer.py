#!/usr/bin/env python3
"""Actual installed AST/callback fixtures with CPU tensor surrogates, never GPU math."""
import argparse
from array import array
import ast
import copy
from contextlib import nullcontext
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SANDBOX_CHECK = False

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def forbidden(event, args):
    if event == 'open' and SANDBOX_CHECK and isinstance(args[0], (str,bytes)):
        name=os.fsdecode(args[0])
        assert not name.startswith('/models/') and '/artifacts/glm53-campaign/' not in name, 'Impure installed qualification read'
    if event == 'import' and args[0].split('.')[0] in ('torch', 'triton'):
        raise AssertionError('Real GPU library import forbidden')
    if event in ('ctypes.dlopen', 'socket.connect', 'os.system'):
        raise AssertionError('GPU/native/network call forbidden')
    if event == 'subprocess.Popen':
        assert Path(args[0]).name == 'patch' and '--fuzz=0' in args[1]

sys.addaudithook(forbidden)

class Poison:
    def __getattr__(self, name):
        raise AssertionError('Disabled observer touched an argument')

class Tensor:
    def __init__(self, shape, dtype, raw=None, device='cuda', strides=None):
        self.shape = tuple(shape); self.dtype = dtype; self.device = NS(type=device)
        self.ndim = len(shape); self.raw = raw
        steps, n = [], 1
        for dim in reversed(shape):
            steps.append(n); n *= dim
        self.strides = tuple(reversed(steps)) if strides is None else tuple(strides)
    def __len__(self): return self.shape[0]
    def numel(self):
        result = 1
        for dim in self.shape: result *= dim
        return result
    def stride(self, axis=None): return self.strides if axis is None else self.strides[axis]
    def is_contiguous(self): return True
    def detach(self): return self
    def contiguous(self): return self
    def reshape(self, *shape): return self
    def view(self, dtype):
        assert dtype == 'torch.uint8' and self.raw is not None
        return Tensor((len(self.raw),), dtype, self.raw)
    def cpu(self):
        assert self.dtype == 'torch.uint8'
        return Tensor(self.shape, self.dtype, self.raw, 'cpu')
    def numpy(self):
        assert self.device.type == 'cpu'
        return NS(tobytes=lambda: self.raw)
    def tolist(self):
        assert self.device.type == 'cpu' and self.dtype in ('torch.int32','torch.int64')
        return [r[0] for r in struct.iter_unpack('<q' if self.dtype=='torch.int64' else '<i', self.raw)]

def zeros(shape, dtype):
    n = 1
    for dim in shape: n *= dim
    size = {'torch.bfloat16':2, 'torch.float8_e4m3fn':1, 'torch.float32':4, 'torch.int32':4, 'torch.int64':8}[dtype]
    return Tensor(shape, dtype, b'\0'*(n*size))

def integers(values, dtype='torch.int64', device='cuda'):
    code = '<q' if dtype == 'torch.int64' else '<i'
    return Tensor((len(values),), dtype, b''.join(struct.pack(code, v) for v in values), device)

def GPU_fail(*args, **kwargs): raise AssertionError('GPU init/selection/synchronization forbidden')

TORCH = NS(Tensor=Tensor, **{n:'torch.'+n for n in ('bfloat16','float8_e4m3fn','float32','int32','int64','uint8')},
    cuda=NS(is_current_stream_capturing=lambda:False, init=GPU_fail, set_device=GPU_fail, synchronize=GPU_fail),
    compiler=NS(is_compiling=lambda:False), empty=lambda shape, dtype, device:zeros(shape,dtype),
    empty_like=lambda t:zeros(t.shape,t.dtype), cat=lambda chunks:Tensor((sum(t.numel() for t in chunks),),
        'torch.uint8', b''.join(t.raw for t in chunks)))

def functions(path):
    return {n.name:n for n in ast.parse(Path(path).read_text()).body if isinstance(n, ast.FunctionDef)}

def execute(nodes, namespace):
    module = ast.Module(body=[ast.parse('from __future__ import annotations').body[0]]+nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), '<installed-source-CPU-fixture>', 'exec'), namespace)

def refused(call):
    try: call()
    except (AssertionError, ValueError, TypeError): return
    raise AssertionError('Negative control was accepted')

def hook_surfaces(source, mod):
    # Actual operator function, with mocked quantizer and launch. Its generic
    # branches are retained and must not execute for this eligible gate/up call.
    moe = source/'kernels/ops/moe/fused_moe_triton_kernels.py'
    grouped = functions(source/'kernels/ops/moe/glm53_moe_grouped.py')
    group_ns = dict(os=NS(environ={'SGLANG_GLM53_MOE_GROUPED':'1'}), LIMIT_ROWS=32)
    nodes = [copy.deepcopy(grouped[n]) for n in ('enabled','min_rows','shape_min_rows','serves')]
    for node in nodes: node.decorator_list=[]
    execute(nodes, group_ns)
    assert group_ns['serves'](4,16,1024,4096) is False
    assert group_ns['serves'](1,16,4096,512) is True
    calls=[]
    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                a,b,c,as_,bs,ids,weights,n,k,asm,ask,topk,mul,bn,kg,skip=args
                assert grid == (512, ids.numel())
                assert (n,k,topk,mul,bn,kg,skip) == (1024,4096,8,False,2,16,True)
                assert kwargs == dict(num_warps=4,num_stages=1)
                calls.append('unchanged_GEMV_launch')
            return launch
    def quantize(a, block):
        assert a.dtype == 'torch.bfloat16' and block == 128
        calls.append('original_quantizer_call')
        return zeros(a.shape,'torch.float8_e4m3fn'), zeros((len(a),32),'torch.float32')
    namespace=dict(torch=TORCH,tl=NS(bfloat16='torch.bfloat16'),triton=NS(cdiv=lambda n,d:(n+d-1)//d),
        _glm53_moe_operands=mod,_gfx1151_fp8_widen=NS(value=True),_GLM53_MOE_GEMV_MAX_ROWS=16,
        _GLM53_MOE_SKIP_ZERO_ROUTES=True,_glm53_moe_wmma=NS(applies=lambda *a:True),
        _glm53_moe_grouped=NS(SHAPES={(1024,4096),(4096,512)},serves=group_ns['serves']),
        _is_cuda=False, should_enable_swap_ab=lambda *a:False, per_token_group_quant_fp8=quantize,
        _gfx1151_fp8_moe_gemv=Kernel())
    original=functions(moe)['invoke_fused_moe_kernel']; execute([copy.deepcopy(original)],namespace)
    invoke=namespace['invoke_fused_moe_kernel']
    # Actual sequence prefix through first gate/up invoke; activation/down are
    # source-preservation checked, not executed or numerically simulated here.
    seq=copy.deepcopy(functions(source/'srt/layers/moe/moe_runner/triton_utils/fused_moe.py')['_fused_moe_kernel_sequence'])
    cut=next(i for i,n in enumerate(seq.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
             and isinstance(n.value.func,ast.Name) and n.value.func.id=='invoke_fused_moe_kernel')
    seq.body=seq.body[:cut+1]
    seq_ns=dict(torch=TORCH,tl=NS(bfloat16='torch.bfloat16',float16='torch.float16'),
        _glm53_moe_operands=mod,invoke_fused_moe_kernel=invoke,
        get_exec=lambda:NS(moe=NS(enable_fused_moe_sum_all_reduce=False)),
        use_symmetric_memory=lambda *a,**k:nullcontext(),get_tp_group=lambda:None,is_allocation_symmetric=lambda:False)
    execute([seq],seq_ns); prefix=seq_ns['_fused_moe_kernel_sequence']
    # Execute the actual patched with-block and prepare tail, preserving hook
    # argument ordering and real @property semantics, without model execution.
    tree=ast.parse((source/'srt/models/glm5_next.py').read_text())
    context=next(n for n in ast.walk(tree) if isinstance(n,ast.With) and n.items
        and isinstance(n.items[0].context_expr,ast.Name) and n.items[0].context_expr.id=='_mlp_ctx')
    tail=next(n for n in ast.walk(ast.parse((source/'srt/model_executor/forward_batch_info.py').read_text()))
        if isinstance(n,ast.If) and isinstance(n.test,ast.Attribute) and isinstance(n.test.value,ast.Name)
        and n.test.value.id=='_glm53_moe_operands' and n.test.attr=='ENABLED')
    def prepare(batch,forward,runner):
        execute([copy.deepcopy(tail)],dict(_glm53_moe_operands=mod,batch=batch,ret=forward,model_runner=runner))
        return forward.glm53_moe_decode_operands
    def run(layer, forward, hidden, ids, weights):
        b=Tensor((288,1024,4096),'torch.float8_e4m3fn')
        bs=Tensor((288,8,32),'torch.float32')
        def mlp(h, f, allocator):
            prefix(hidden_states=h,w1=b,w2=Tensor((288,4096,512),'torch.float8_e4m3fn'),
                topk_weights=weights,topk_ids=ids,sorted_token_ids=integers(list(range(ids.numel())),'torch.int32'),
                expert_ids=integers([0],'torch.int32'),num_tokens_post_padded=integers([ids.numel()],'torch.int32'),
                config={'BLOCK_SIZE_M':16,'BLOCK_SIZE_N':32},down_config=None,
                down_moe_use_tma=False,up_moe_use_tma=False,w1_scale=bs,w2_scale=None,
                use_fp8_w8a8=True,block_shape=[128,128], b1=None,b2=None,
                use_int8_w8a8=False,use_int8_w8a16=False,use_int4_w4a16=False,
                per_channel_quant=False,w1_zp=None,w2_zp=None,a1_scale=None,a2_scale=None,
                activation='silu',is_gated=True,no_combine=False,inplace=True,
                apply_router_weight_on_input=False,routed_scaling_factor=None,
                gemm1_alpha=None,gemm1_limit=None,filter_expert=False)
            return h
        execute([copy.deepcopy(context)],dict(_mlp_ctx=nullcontext(),_glm53_moe_operands=mod,
            nullcontext=nullcontext,self=NS(layer_id=layer,mlp=mlp),forward_batch=forward,
            hidden_states=hidden,gemm_output_zero_allocator=None))
    return prepare,run,calls

def bound(plan, root):
    plan=copy.deepcopy(plan);plan['capture_root']=str(root/'capture');Path(plan['capture_root']).mkdir()
    fixture=root/'requests.json';fixture.write_text('{}\n')
    plan['request_fixture']=dict(path=str(fixture),sha256=sha(fixture))
    batches={}
    for case in plan['cohorts']:
        peers,reqs=[],[]
        for i in range(case['actual_M']):
            rid='moe-CPU-'+case['label']+'-'+str(i);salt=rid+'-cache'
            origin=array('i' if i%2 else 'q',[11+i,21+i,31+i])
            lo=14500 if case['label'].startswith('14k') else (115000 if i==0 else 7587)
            peers.append(dict(rid_sha256=hashlib.sha256(rid.encode()).hexdigest(),origin_sha256=hashlib.sha256(
                json.dumps(list(origin),sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                origin_tokens=3,cache_salt_sha256=hashlib.sha256(salt.encode()).hexdigest(),seq_len_range=[lo,lo+10]))
            reqs.append(NS(rid=rid,cache_salt=salt,origin_input_ids=origin,
                kv=NS(req_pool_idx=i+1,mamba_last_track_idx=None,mamba_last_track_seqlen=0)))
        case['peers']=peers;batches[case['label']]=NS(reqs=reqs,spec_algorithm=NS(is_none=lambda:True))
    return plan,batches

def forward(case, step):
    m=case['actual_M'];lengths=[p['seq_len_range'][0]+step for p in case['peers']]
    return NS(batch_size=m,seq_lens_cpu=integers(lengths,device='cpu'),
        input_ids=integers([100+i+step for i in range(m)]),positions=integers([n-1 for n in lengths]),
        req_pool_indices=integers(list(range(1,m+1))),spec_info=None,
        forward_mode=NS(is_decode=lambda:True),can_run_tbo=False,attn_tp_sequence_sharded=False)

def main():
    global SANDBOX_CHECK
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path);p.add_argument('--installed',action='store_true')
    p.add_argument('--fixture-out',type=Path)
    args=p.parse_args();gen=load(HERE/'prepare-producer.py','moe_producer_generator')
    SANDBOX_CHECK=args.installed
    if args.fixture_out is not None:
        assert args.fixture_out.is_absolute() and not args.fixture_out.exists()
        args.fixture_out.mkdir()
    source=args.source or gen.RUNTIME/'lib/python3.13/site-packages/sglang'
    unbound=json.loads((HERE/'runtime-plan-unbound.json').read_text())
    off=load(HERE/'producer.py','moe_disabled')
    assert not off.ENABLED and 'torch' not in sys.modules
    poison=Poison();assert off.prepare(poison,poison,poison) is None
    with off.layer_context(poison,poison): pass
    off.before_gate(*([poison]*9));off.before_kernel(*([poison]*15));off.after_kernel(poison,poison,poison)
    assert off._writer is None
    refused(lambda:off.validate_plan(unbound));off.validate_plan(unbound,require_bound=False)
    for values in ([True],[1.5],array('d',[1.0]),poison):refused(lambda v=values:off.cpu_integer_sequence(v))
    assert off.cpu_integer_sequence(array('i',[1,2]))==off.cpu_integer_sequence(array('q',[1,2]))==[1,2]
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory);candidate=root/'candidate/sglang';candidate.mkdir(parents=True)
        if args.installed:
            assert {name:sha(source/name) for name in unbound['source_sha256']}==unbound['source_sha256']
            baseline=root/'baseline/lib/python3.13/site-packages/sglang';baseline.mkdir(parents=True)
            for name in unbound['source_sha256']:
                if name=='srt/managers/glm53_moe_decode_operands.py':continue
                target=baseline/name;target.parent.mkdir(parents=True,exist_ok=True)
                text=(source/name).read_text()
                for before,after in reversed(gen.EDITS.get(name,[])):
                    assert text.count(after)==1;text=text.replace(after,before)
                target.write_text(text)
            runtime=baseline.parents[3]
        else:runtime=source.parents[3]
        old,new,patch,plan,build=gen.generate(runtime,checked_contract=args.installed)
        assert patch==(HERE/'producer.patch').read_text() and plan==unbound
        for name in plan['source_sha256']:
            if name in new:continue
            target=candidate/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,target)
        for name,text in old.items():
            target=candidate/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(text)
        result=subprocess.run([shutil.which('patch'),'--batch','--fuzz=0','-p1','-d',str(candidate.parent)],
            input=patch,text=True,capture_output=True,check=True)
        assert 'offset' not in result.stdout and 'fuzz' not in result.stdout
        assert {name:sha(candidate/name) for name in plan['source_sha256']}==plan['source_sha256']
        # Actual annotation/assignment and property contracts, not invented Req fields.
        schedule=ast.parse((source/'srt/managers/schedule_batch.py').read_text())
        req=next(n for n in schedule.body if isinstance(n,ast.ClassDef) and n.name=='Req')
        init=next(n for n in req.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
        origin_arg=next(a for a in init.args.args if a.arg=='origin_input_ids')
        assert ast.unparse(origin_arg.annotation)=='array[int]'
        assignment=next(n for n in ast.walk(init) if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Attribute) and t.attr=='origin_input_ids' for t in n.targets))
        origin=array('i',[1,2]);self=NS();execute([assignment],dict(self=self,origin_input_ids=origin));assert self.origin_input_ids is origin
        fwd_tree=ast.parse((source/'srt/model_executor/forward_batch_info.py').read_text())
        prop=next(n for n in ast.walk(fwd_tree) if isinstance(n,ast.FunctionDef) and n.name=='can_run_tbo')
        assert any(isinstance(n,ast.Name) and n.id=='property' for n in prop.decorator_list)
        real_prop=copy.deepcopy(prop);real_prop.decorator_list=[];ns={};execute([real_prop],ns)
        assert ns['can_run_tbo'](NS(tbo_split_seq_index=None)) is False
        assert ns['can_run_tbo'](NS(tbo_split_seq_index=0)) is True
        topology=ast.parse((source/'srt/distributed/parallel_state_wrapper.py').read_text())
        ps_class=next(n for n in topology.body if isinstance(n,ast.ClassDef) and n.name=='ParallelState')
        ps_fields={n.target.id for n in ps_class.body if isinstance(n,ast.AnnAssign)}
        assert {'tp_rank','tp_size','attn_tp_size','pp_size','dp_size','attn_dp_size',
                'attn_dcp_size','moe_ep_size','moe_dp_size','attn_cp_size'}<=ps_fields
        mod=load(candidate/'srt/managers/glm53_moe_decode_operands.py','moe_enabled')
        bound_plan,batches=bound(plan,args.fixture_out or root);mod.validate_plan(bound_plan)
        mod.PLAN_PATH=str(root/'plan.json');Path(mod.PLAN_PATH).write_text(json.dumps(bound_plan));mod.ENABLED=True
        # Source inventory has already been checked byte for byte. The CPU
        # surrogate exercises callbacks after plan validation; it cannot attest
        # live checkpoint payloads and must not read models in a Nix sandbox.
        if args.installed:mod._plan=bound_plan
        bad=copy.deepcopy(bound_plan);bad['cohorts'][1]['peers'][0]['rid_sha256']=bad['cohorts'][0]['peers'][0]['rid_sha256'];refused(lambda:mod.validate_plan(bad))
        bad=copy.deepcopy(bound_plan);bad['cohorts'][0]['peers'][0]['seq_len_range'][0]=True;refused(lambda:mod.validate_plan(bad))
        sys.modules['torch']=TORCH
        runner=NS(server_args=NS(disable_cuda_graph=True),is_draft_worker=False,
            ps=NS(tp_rank=0,tp_size=4,attn_tp_size=4,pp_size=1,dp_size=1,attn_dp_size=1,attn_dcp_size=1,moe_ep_size=1,moe_dp_size=1,attn_cp_size=1),
            model_config=NS(dtype='torch.bfloat16',hf_text_config=NS(mhc=True,hidden_size=4096,num_hidden_layers=45,hc_mult=4)))
        GPU_cpu_mirror=integers([14500]);refused(lambda:mod.cpu_lengths(GPU_cpu_mirror))
        assert mod.cpu_lengths(integers([14500],'torch.int32',device='cpu'))==[14500]
        wrong_runner=copy.deepcopy(runner);wrong_runner.server_args.disable_cuda_graph=False
        refused(lambda:mod.prepare(batches['14k-c1'],forward(bound_plan['cohorts'][0],0),wrong_runner))
        for name,value in [('origin_input_ids',array('i',[11,21,32])),('cache_salt','changed')]:
            changed=copy.deepcopy(batches['14k-c1']);setattr(changed.reqs[0],name,value)
            refused(lambda:mod.prepare(changed,forward(bound_plan['cohorts'][0],0),runner))
        assert mod._steps=={}
        prepare,run,calls=hook_surfaces(candidate,mod)
        eager=load(HERE/'check-eager-copy.py','moe_actual_eager_copy_regression')
        first_packet=None;eager_report=None;eager_forwards=0
        for case in bound_plan['cohorts']:
            for step in range(4):
                fwd=forward(case,step);packet=prepare(batches[case['label']],fwd,runner)
                if first_packet is None:first_packet=packet
                assert packet['step']==step and packet['M']==case['actual_M']
                copied_report,fwd=eager.check(candidate,packet=packet,prepared_forward=fwd,observer=mod)
                if eager_report is None:eager_report=copied_report
                eager_forwards+=1
                for layer in range(3,45):
                    m=case['actual_M'];ids=integers(list(range(256,256+m*8)),'torch.int32');ids.shape=(m,8);ids.ndim=2;ids.strides=(8,1)
                    weights=Tensor((m,8),'torch.float32',struct.pack('<f',.125)*(m*8))
                    run(layer,fwd,zeros((m,4096),'torch.bfloat16'),ids,weights)
                if step==3:assert prepare(batches[case['label']],forward(case,step),runner) is None
        w=mod._writer
        assert w.complete and w.raw.closed and w.records.closed and w.seen==w.required
        assert w.transfers==784 and w.bytes==3564480 and w.bytes+w.record_bytes<mod.MAX_BYTES
        records=[json.loads(line) for line in (w.out/'records.jsonl').read_text().splitlines()]
        assert sum(r['kind']=='capture_complete' for r in records)==1
        assert sum(r['kind']=='semantic' for r in records)==sum(r['kind']=='step' for r in records)==16
        assert sum(r['kind']=='routes' for r in records)==672
        assert sum(r['kind']=='operand_baseline' for r in records)==48
        assert sum(r['kind']=='operand_quantized' for r in records)==48
        assert sum(r['kind']=='operand_routes' for r in records)==672
        assert sum(r['kind']=='dispatch' for r in records)==sum(r['kind']=='gate_complete' for r in records)==672
        assert all(r['unique_experts']==(32 if r['cohort'].endswith('c4') else 8)
                   for r in records if r['kind']=='routes')
        assert len(records)==2818
        # The complete writer ran with actual 64-hex identity fields, all 2016
        # marks and maximum distinct experts. Only the source PID/birth decimal
        # widths vary across local reruns; bound those explicitly for a stable
        # proof of this fixture's complete file budget.
        bounded_records=copy.deepcopy(records)
        assert 0 < records[0]['producer_pid'] <= 2**31-1
        assert 0 < records[0]['producer_birth'] <= 2**64-1
        bounded_records[0]['producer_pid']=2**31-1
        bounded_records[0]['producer_birth']=2**64-1
        metadata_bound=sum(len((json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())
                           for r in bounded_records)
        assert w.record_bytes<=metadata_bound and w.bytes+metadata_bound<mod.MAX_BYTES
        assert calls==['original_quantizer_call','unchanged_GEMV_launch']*672
        # Closure/stale/missing branch, wrong slot, nonfinite and budget refusal.
        refused(lambda:w.mark(first_packet,3,'routes'))
        fwd=forward(bound_plan['cohorts'][0],0);fwd.glm53_moe_decode_operands=first_packet
        def missing_branch():
            with mod.layer_context(3,fwd):
                # Actual down call has top_k=1. It must remain unobserved,
                # without satisfying or consuming the required gate/up mark.
                args=[poison]*15;args[7]=1
                mod.before_kernel(*args);mod.after_kernel(poison,1,poison)
        refused(missing_branch);assert mod._frame.get() is None
        token=mod._frame.set(dict(stale=True))
        refused(missing_branch);mod._frame.reset(token)
        TORCH.cuda.is_current_stream_capturing=lambda:True
        refused(missing_branch);TORCH.cuda.is_current_stream_capturing=lambda:False
        bad_packet=dict(first_packet,plan=copy.deepcopy(bound_plan),rank=1,semantic_done=False)
        bad_packet['plan']['capture_root']=str(root/'negative');Path(bad_packet['plan']['capture_root']).mkdir()
        test_writer=mod.Writer(bad_packet)
        mod._writer=test_writer;fwd.glm53_moe_decode_operands=bad_packet;fwd.req_pool_indices=integers([2])
        refused(missing_branch);assert mod._frame.get() is None
        nan=Tensor((1,),'torch.float32',struct.pack('<f',float('nan')))
        refused(lambda:test_writer.append(bad_packet,3,'operand',dict(bad=nan)))
        test_writer.record_bytes=mod.MAX_BYTES;refused(lambda:test_writer.emit(dict(kind='overflow')))
        test_writer.raw.close();test_writer.records.close()
        if args.fixture_out is not None:
            # Same actual patched callback fixture on every rank, with fresh
            # producer state. No source records or payloads are fabricated.
            for rank_id in range(1,4):
                other=load(candidate/'srt/managers/glm53_moe_decode_operands.py','moe_rank_'+str(rank_id))
                other.PLAN_PATH=mod.PLAN_PATH;other.ENABLED=True;runner.ps.tp_rank=rank_id
                if args.installed:other._plan=bound_plan
                prepare_other,run_other,calls_other=hook_surfaces(candidate,other)
                for case in bound_plan['cohorts']:
                    for step in range(4):
                        fwd=forward(case,step);prepare_other(batches[case['label']],fwd,runner)
                        for layer in range(3,45):
                            m=case['actual_M'];ids=integers(list(range(256,256+m*8)),'torch.int32')
                            ids.shape=(m,8);ids.ndim=2;ids.strides=(8,1)
                            weights=Tensor((m,8),'torch.float32',struct.pack('<f',.125)*(m*8))
                            run_other(layer,fwd,zeros((m,4096),'torch.bfloat16'),ids,weights)
                assert other._writer.complete and other._writer.transfers==784
                assert calls_other==['original_quantizer_call','unchanged_GEMV_launch']*672
            (args.fixture_out/'bound-plan.json').write_text(json.dumps(bound_plan,sort_keys=True,indent=2)+'\n')
            stat=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
            identity=dict(pid=os.getpid(),birth=int(stat[19]),boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
            (args.fixture_out/'identities.json').write_text(json.dumps(dict(schema='GLM53_MOE_OPERAND_EXPECTED_PRODUCERS_V1',
                ranks={str(i):identity for i in range(4)}),sort_keys=True,indent=2)+'\n')
        print(json.dumps(dict(schema='GLM53_MOE_DECODE_OPERAND_CPU_SOURCE_V3',status='PASS_CPU_SOURCE_ONLY',groups=8,
            source_mode='installed' if args.installed else 'baseline_patch_in_temp',source_sha256=plan['source_sha256'],
            installed_sandbox_external_reads_forbidden=args.installed,
            checkpoint_provenance='Committed checked hashes; live payload identity UNASSESSED',
            patch_sha256=hashlib.sha256(patch.encode()).hexdigest(),producer_sha256=sha(HERE/'producer.py'),
            disabled_no_Torch_IO=True,unbound_prelease_refusal=True,zero_fuzz_offset=True,
            actual_Req_array_and_forward_property=True,actual_patched_hook_arguments_and_quantizer_launch_order=True,
            actual_eager_copy_regression=eager_report,eager_copied_selected_forwards=eager_forwards,
            eager_copy_test_sha256=sha(HERE/'check-eager-copy.py'),
            full_16_step_42_layer_writer_budget=True,blocking_surrogate_transfers=784,payload_bytes=3564480,
            complete_records=2818,required_marks=2016,max_distinct_experts_C4=32,
            metadata_bytes_upper_bound=metadata_bound,total_file_bytes_upper_bound=3564480+metadata_bound,
            file_cap_bytes=mod.MAX_BYTES,remaining_file_bytes=mod.MAX_BYTES-3564480-metadata_bound,
            duplicate_domain_nonfinite_and_budget_refusal=True,GPU_or_network_or_native_math=False,
            numerical_graph_model_quality='UNASSESSED'),sort_keys=True,indent=2))

if __name__=='__main__':main()
