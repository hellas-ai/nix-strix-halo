#!/usr/bin/env python3
"""Execute actual patched route-dispatch AST with CPU metadata/launch stand-ins."""
import argparse
import ast
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).parent
BASE = Path('/nix/store/0wm0d9hfnj9fz6kkr3l18a6hir5h5z47-sglang-rocm-gfx1151-moe-operands-0.5.20/lib/python3.13/site-packages/sglang')
REL = 'kernels/ops/moe/fused_moe_triton_kernels.py'
PREFIX = 'sglang.kernels.ops.moe'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    obj = importlib.util.module_from_spec(spec); spec.loader.exec_module(obj)
    return obj


def expect_error(job):
    try: job()
    except (AssertionError, ValueError): return
    raise AssertionError('negative accepted')


class Tensor:
    serial = 1000
    def __init__(self,shape,dtype='torch.float32',device=None,strides=None,contiguous=True,pointer=None):
        self.shape=shape; self.dtype=dtype; self.device=device or SimpleNamespace(type='cuda',index=0)
        self._strides=strides; self.contiguous=contiguous
        self.ndim=len(shape)
        Tensor.serial+=1000; self.pointer=pointer if pointer is not None else Tensor.serial
    def is_contiguous(self): return self.contiguous
    def numel(self): return math.prod(self.shape)
    def stride(self,index):
        return self._strides[index] if self._strides else math.prod(self.shape[index+1:])
    def untyped_storage(self): return SimpleNamespace(data_ptr=lambda:self.pointer)
    def record_stream(self,stream): EVENTS.append(('record_stream',stream))
    def __getitem__(self,key): raise AssertionError('CPU_TENSOR_VALUE_READ')
    def item(self): raise AssertionError('CPU_TENSOR_VALUE_READ')
    def cpu(self): raise AssertionError('CPU_TENSOR_TRANSFER')


EVENTS=[]
STREAM=object()


class Kernel:
    def __init__(self,name): self.name=name
    def __getitem__(self,grid):
        def call(*args,**kwargs): EVENTS.append((self.name,grid,args,kwargs,STREAM))
        return call


def tensors(m=4,n=1024,k=4096,topk=8):
    a_rows=m*8//topk
    return [Tensor((a_rows,k),'torch.float8_e4m3fn'),Tensor((288,n,k),'torch.float8_e4m3fn'),
        Tensor((m*8,n),'torch.bfloat16'),Tensor((a_rows,k//128)),Tensor((288,n//128,k//128)),
        Tensor((m,8),'torch.int32'),Tensor((m,8))]


def route_if(text):
    tree=ast.parse(text)
    def kernel_call(n):
        return isinstance(n,ast.Call) and isinstance(n.func,ast.Subscript) and isinstance(n.func.value,ast.Name) and n.func.value.id=='_gfx1151_fp8_moe_gemv'
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='invoke_fused_moe_kernel']
    assert len(functions)==1
    matches=[n for n in functions[0].body if isinstance(n,ast.If) and any(kernel_call(c) for c in ast.walk(n))]
    assert len(matches)==1
    return matches[0]


def execute_route(text, dispatch, values, topk=8, mul=False, skip=True, observer=False):
    A,B,C,As,Bs,Ids,Route=values
    calls=SimpleNamespace(ENABLED=observer,before_kernel=lambda *a:EVENTS.append(('before',)),after_kernel=lambda *a:EVENTS.append(('after',)))
    scope=dict(A=A,B=B,C=C,A_scale=As,B_scale=Bs,topk_ids=Ids,topk_weights=Route,
        _gfx1151_fp8_widen=SimpleNamespace(value=True), use_fp8_w8a8=True,
        torch=SimpleNamespace(float8_e4m3fn='torch.float8_e4m3fn',bfloat16='torch.bfloat16',float32='torch.float32'),
        block_shape=[128,128],_GLM53_MOE_GEMV_MAX_ROWS=16,top_k=topk,mul_routed_weight=mul,
        compute_type='tl.bfloat16',tl=SimpleNamespace(bfloat16='tl.bfloat16'),bias=None,B_zp=None,
        _GLM53_MOE_SKIP_ZERO_ROUTES=skip,_gfx1151_fp8_moe_gemv=Kernel('baseline'),
        _glm53_moe_operands=calls,_glm53_moe_expert_pair=dispatch,
        **{name:False for name in ('no_combine','a_use_tma','b_use_tma','c_sorted','fuse_sum_all_reduce',
            'fuse_add_to_output','mask_output','lora_preserve_base','fuse_swiglu','swap_ab')})
    node=route_if(text)
    # Preserve the whole installed guard/body; only replace the final function
    # return because this one actual subtree is executed at module scope.
    assert isinstance(node.body[-1],ast.Return)
    node.body[-1]=ast.Pass(lineno=node.body[-1].lineno,col_offset=node.body[-1].col_offset)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(BASE/REL),'exec'),scope)


def run(source):
    plan=json.loads((HERE/'plan.json').read_text())
    for rel,pin in plan['patched_source_sha256'].items(): assert sha(source/rel)==pin
    assert sha(HERE/'baseline-route.py')==plan['baseline_route_source_sha256']
    baseline=(HERE/'baseline-route.py').read_text(); patched=(source/REL).read_text()
    # Remove precisely the new import and unwrap only the original kernel-call
    # branch. All baseline module/function AST is otherwise identical.
    new=ast.parse(patched)
    imports=[n for n in new.body if isinstance(n,ast.ImportFrom) and any(a.asname=='_glm53_moe_expert_pair' for a in n.names)]
    assert len(imports)==1; new.body.remove(imports[0])
    wrapper=next(n for n in ast.walk(new) if isinstance(n,ast.If) and isinstance(n.test,ast.UnaryOp)
        and '_glm53_moe_expert_pair' in ast.unparse(n.test))
    parent=next(n for n in ast.walk(new) if hasattr(n,'body') and isinstance(n.body,list) and wrapper in n.body)
    assert not wrapper.orelse
    index=parent.body.index(wrapper); parent.body[index:index+1]=wrapper.body
    assert hashlib.sha256(ast.dump(new,include_attributes=False).encode()).hexdigest()==plan['baseline_module_AST_sha256']
    for name,proto in [('glm53_moe_expert_pair_kernels.py','pair-kernel.py'),('glm53_moe_expert_pair_launch.py','launch.py')]:
        assert sha(source/'kernels/ops/moe'/name)==plan['prototype_source_sha256'][proto]
    with contextlib.ExitStack() as stack:
        saved=os.environ.get('SGLANG_GLM53_MOE_EXPERT_PAIR')
        def restore_env():
            if saved is None: os.environ.pop('SGLANG_GLM53_MOE_EXPERT_PAIR',None)
            else: os.environ['SGLANG_GLM53_MOE_EXPERT_PAIR']=saved
        stack.callback(restore_env)
        os.environ.pop('SGLANG_GLM53_MOE_EXPERT_PAIR',None)
        dispatch=load(PREFIX+'.glm53_moe_expert_pair_dispatch',source/'kernels/ops/moe/glm53_moe_expert_pair_dispatch.py')
        assert dispatch.ENABLED is False
        for value,wanted in [('0',False),('1',True)]: assert dispatch.parse_flag(value) is wanted
        for value in ('','2','-1','true','01',' 1','1\n',None,1): expect_error(lambda value=value:dispatch.parse_flag(value))
        replacements={}
        for name in ('torch','sglang','sglang.kernels','sglang.kernels.ops',PREFIX,
                     PREFIX+'.glm53_moe_expert_pair_kernels',PREFIX+'.glm53_moe_expert_pair_launch'):
            replacements[name]=sys.modules.get(name)
        def restore_modules():
            for name,value in replacements.items():
                if value is None: sys.modules.pop(name,None)
                else: sys.modules[name]=value
        stack.callback(restore_modules)
        fake_torch=ModuleType('torch'); allocations=[]
        def empty(shape,dtype,device):
            EVENTS.append(('empty',shape,dtype,device)); p=Tensor(shape,dtype,device); allocations.append(p); return p
        fake_torch.empty=empty; fake_torch.int32='torch.int32'
        fake_torch.cuda=SimpleNamespace(current_stream=lambda device:STREAM)
        sys.modules['torch']=fake_torch
        for name in ('sglang','sglang.kernels','sglang.kernels.ops',PREFIX):
            package=ModuleType(name); package.__path__=[]; sys.modules[name]=package
            if '.' in name:
                parent,child=name.rsplit('.',1); setattr(sys.modules[parent],child,package)
        kernels=ModuleType(PREFIX+'.glm53_moe_expert_pair_kernels')
        kernels.pair_original_routes32=Kernel('metadata'); kernels._gfx1151_fp8_moe_gemv_pair2=Kernel('paired')
        sys.modules[kernels.__name__]=kernels
        sys.modules[PREFIX+'.glm53_moe_expert_pair_launch']=load(PREFIX+'.glm53_moe_expert_pair_launch',source/'kernels/ops/moe/glm53_moe_expert_pair_launch.py')
        values=tensors()
        EVENTS.clear(); execute_route(patched,dispatch,values)
        assert [r[0] for r in EVENTS]==['baseline'] and not allocations
        original_call=EVENTS[0]
        EVENTS.clear(); execute_route(baseline,dispatch,values)
        assert EVENTS==[original_call]
        dispatch.ENABLED=True
        EVENTS.clear(); execute_route(patched,dispatch,values)
        assert [r[0] for r in EVENTS]==['empty','metadata','paired','record_stream']
        first=allocations[-1]
        assert first.numel()*4==256
        assert EVENTS[1][1]==(1,) and EVENTS[2][1]==(512,32)
        assert EVENTS[2][2][8:]==(1024,4096,32,1,8,False,2,16,True)
        assert all(EVENTS[i][3]==dict(num_warps=4,num_stages=1) for i in (1,2))
        assert EVENTS[1][-1] is EVENTS[2][-1] is EVENTS[3][1] is STREAM
        execute_route(patched,dispatch,values); assert allocations[-1] is not first
        # Exact actual fallback call tuples, not two hand-written dispatch maps.
        for args,opts in [(tensors(1),{}),(tensors(2),{}),(tensors(3),{}),(tensors(8),{}),
                          (tensors(4,4096,512,1),{'topk':1}),(tensors(4,1024,4096,1),{'topk':1}),
                          (tensors(),{'mul':True}),(tensors(),{'skip':False}),(tensors(),{'observer':True})]:
            EVENTS.clear(); execute_route(baseline,dispatch,args,**opts); expected=list(EVENTS)
            EVENTS.clear(); execute_route(patched,dispatch,args,**opts); assert EVENTS==expected
            assert not any(r[0] in ('empty','metadata','paired') for r in EVENTS)
        strided=tensors(); strided[3]._strides=(1,4); strided[3].contiguous=False
        EVENTS.clear(); execute_route(patched,dispatch,strided)
        assert EVENTS[2][2][10:12]==(1,4)
        for alteration in ('device','dtype','shape','contiguous','aliased_scales','stride_bound'):
            bad=tensors()
            if alteration=='device': bad[0].device=SimpleNamespace(type='cpu',index=0)
            elif alteration=='dtype': bad[5].dtype='torch.int64'
            elif alteration=='shape': bad[3].shape=(4,31)
            elif alteration=='contiguous': bad[5].contiguous=False
            elif alteration=='aliased_scales': bad[3]._strides=(1,1)
            else: bad[3]._strides=(4096,1)
            assert dispatch.eligible(*bad,1024,4096,16,8,False,True) is False
        # A malicious allocator stand-in reusing a live input storage refuses
        # before either GPU launch. Real torch.empty owns fresh storage.
        fake_torch.empty=lambda shape,dtype,device:Tensor(shape,dtype,device,pointer=values[0].pointer)
        EVENTS.clear(); expect_error(lambda:execute_route(patched,dispatch,values)); assert not EVENTS
    assert 'triton' not in sys.modules
    return dict(schema='GLM53_MOE_EXPERT_PAIR_RUNTIME_CPU_V1',status='PASS_SOURCE_FLAG_ACTUAL_DISPATCH_AND_API_ONLY',
        patched_source_hashes_checked=True,source_sha256=plan['patched_source_sha256'],
        plan_sha256=sha(HERE/'plan.json'),test_source_sha256=sha(Path(__file__)),
        groups=['patch_AST_only_import_and_kernel_call_guard','prototype_kernel_and_API_byte_identity',
                'strict_default_off_flag','actual_M4_allocation_launch_order_grid_scalars_same_stream',
                'actual_baseline_fallback_C1_otherM_down_TOPK_mul_skip_observer',
                'strided_scales_storage_scope_and_fresh_nonalias_workspace'],
        GPU_or_native_imports=False,native_numerical_or_model_qualification=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--source',type=Path)
    parser.add_argument('--installed',action='store_true'); parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    assert not args.installed or args.source is not None
    if args.source:
        result=run(args.source)
    else:
        with tempfile.TemporaryDirectory(prefix='glm53-pair-cpu-') as td:
            root=Path(td); target=root/'sglang'/REL; target.parent.mkdir(parents=True)
            target.write_bytes((BASE/REL).read_bytes())
            patch=subprocess.run(['patch','--batch','--fuzz=0','-p1','-d',str(root)],
                input=(HERE/'pair.patch').read_bytes(),capture_output=True,check=True)
            assert b'offset' not in patch.stdout.lower() and b'fuzz' not in patch.stdout.lower()
            result=run(root/'sglang')
    if args.out:
        assert args.out.is_absolute() and not args.out.exists()
        with args.out.open('x') as f: json.dump(result,f,indent=2,sort_keys=True); f.write('\n')
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__': main()
