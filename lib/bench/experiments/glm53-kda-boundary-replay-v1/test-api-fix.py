#!/usr/bin/env python3
"""Exact installed Python API controls for the failed replay; no native import."""
import ast
import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
RUNTIME=Path('/nix/store/9ffm10babqis2nc1kiazn7yql7126jvr-sglang-rocm-gfx1151-kda-cache-boundary-0.5.20')
PACKAGE=RUNTIME/'lib/python3.13/site-packages/sglang'
spec=importlib.util.spec_from_file_location('fixed_kda_component',HERE/'component.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)


class TensorMeta:
    """Source-shaped CPU metadata; never a tensor or a numerical substitute."""
    def __init__(self,shape,strides=None):
        self.shape=tuple(shape);self.ndim=len(shape);self.device=NS(type='cuda')
        if strides is None:
            strides=[];stride=1
            for n in reversed(shape):strides.insert(0,stride);stride*=n
        self.strides=tuple(strides)
    def stride(self,axis=None):return self.strides if axis is None else self.strides[axis]
    def size(self,axis=None):return self.shape if axis is None else self.shape[axis]
    def dim(self):return self.ndim
    def __len__(self):return self.shape[0]
    def unsqueeze(self,axis):
        axis=axis if axis>=0 else axis+self.ndim+1
        stride=self.strides[axis]*self.shape[axis] if axis<self.ndim else 1
        return TensorMeta(self.shape[:axis]+(1,)+self.shape[axis:],self.strides[:axis]+(stride,)+self.strides[axis:])
    def squeeze(self,axis):
        axis=axis if axis>=0 else axis+self.ndim
        assert self.shape[axis]==1
        return TensorMeta(self.shape[:axis]+self.shape[axis+1:],self.strides[:axis]+self.strides[axis+1:])
    def new_empty(self,*shape):return TensorMeta(shape)
    def contiguous(self):return TensorMeta(self.shape)
    def float(self):return self
    def sigmoid(self):return self


def function(path,name,namespace,prelude=False):
    tree=ast.parse(path.read_text())
    nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(nodes)==1
    n=copy.deepcopy(nodes[0]);n.decorator_list=[];n.returns=None
    for arg in [*n.args.posonlyargs,*n.args.args,*n.args.kwonlyargs]:arg.annotation=None
    if n.args.vararg:n.args.vararg.annotation=None
    if n.args.kwarg:n.args.kwarg.annotation=None
    if prelude:
        allocation=next(i for i,s in enumerate(n.body) if isinstance(s,ast.Assign)
            and isinstance(s.value,ast.Call) and isinstance(s.value.func,ast.Attribute)
            and isinstance(s.value.func.value,ast.Name) and s.value.func.value.id=='torch'
            and s.value.func.attr=='empty_like')
        n.body=n.body[:allocation]+[ast.Return(value=ast.Call(func=ast.Name(id='locals',ctx=ast.Load()),args=[],keywords=[]))]
    module=ast.fix_missing_locations(ast.Module(body=[n],type_ignores=[]))
    exec(compile(module,str(path),'exec'),namespace)
    return namespace[name]


class Launch:
    def __init__(self):self.calls=[]
    def __getitem__(self,grid):
        def call(*args,**kwargs):self.calls.append(dict(grid=grid,args=args,kwargs=kwargs))
        return call


def conv_kwargs():
    node=next(n for n in ast.parse((HERE/'component.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='conv_lane')
    call=next(n for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='update')
    idx=TensorMeta([1])
    return idx,{k.arg:eval(compile(ast.Expression(k.value),'actual_component_update_keywords','eval'),{'idx':idx}) for k in call.keywords}


class ApiFix(unittest.TestCase):
    def test_exact_installed_validation_omission_positive_and_negative(self):
        C.verify_sources(C.source_plan(),PACKAGE)
        path=PACKAGE/'kernels/ops/mamba/causal_conv1d_triton.py'
        f=function(path,'causal_conv1d_update',dict(PAD_SLOT_ID=-1),prelude=True)
        x=TensorMeta([1,6144]);history=TensorMeta([3,6144,3],[9*6144,1,6144]);weight=TensorMeta([6144,4])
        idx,kwargs=conv_kwargs()
        old=dict(kwargs);old.pop('intermediate_state_indices')
        with self.assertRaises(AssertionError):f(x,history,weight,**old)
        actual=f(x,history,weight,**kwargs)
        self.assertIs(actual['conv_state_indices'],idx)
        self.assertIs(actual['intermediate_state_indices'],idx)
        self.assertEqual((actual['batch'],actual['dim'],actual['seqlen'],actual['state_len']),(1,6144,1,3))
        self.assertTrue(actual['validate_data'])
        self.assertTrue(all(actual[n] is None for n in ('intermediate_conv_window','num_accept_tokens','retrieve_next_token','retrieve_next_sibling','retrieve_parent_token','cache_seqlens')))
        with self.assertRaises(AssertionError):f(x,history,weight,**dict(kwargs,intermediate_state_indices=TensorMeta([2])))
        with self.assertRaises(AssertionError):f(x,TensorMeta([3,6144,3],[9*6144,3,1]),weight,**kwargs)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)

    def test_full_python_frontends_keep_intermediate_tree_and_verify_disabled(self):
        conv_path=PACKAGE/'kernels/ops/mamba/causal_conv1d_triton.py'
        conv_launch=Launch();pow2=lambda n:1<<(n-1).bit_length()
        triton=NS(next_power_of_2=pow2,cdiv=lambda a,b:(a+b-1)//b)
        conv=function(conv_path,'causal_conv1d_update',dict(PAD_SLOT_ID=-1,triton=triton,
            torch=NS(empty_like=lambda x:TensorMeta(x.shape)),is_arch_support_pdl=lambda:False,
            _causal_conv1d_update_kernel=conv_launch))
        idx,kwargs=conv_kwargs()
        output=conv(TensorMeta([1,6144]),TensorMeta([3,6144,3],[9*6144,1,6144]),TensorMeta([6144,4]),**kwargs)
        self.assertEqual(output.shape,(1,6144));self.assertEqual(len(conv_launch.calls),1)
        call=conv_launch.calls[0]
        self.assertIs(call['args'][5],idx);self.assertIs(call['args'][8],idx)
        self.assertTrue(call['kwargs']['IS_CONTINUOUS_BATCHING'])
        self.assertTrue(call['kwargs']['SILU_ACTIVATION'])
        for key in ('SAVE_INTERMEDIATE','IS_SPEC_DECODING','HAS_EAGLE_TREE_CUSTOM_ATTN_MASK'):self.assertFalse(call['kwargs'][key])
        tree=ast.parse(conv_path.read_text())
        kernel=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_causal_conv1d_update_kernel')
        loads=[n for n in ast.walk(kernel) if isinstance(n,ast.If) and isinstance(n.test,ast.Name)
               and n.test.id=='SAVE_INTERMEDIATE' and 'intermediate_state_indices_ptr' in ast.unparse(n)]
        self.assertEqual(len(loads),1)
        rec_launch=Launch()
        fused=function(PACKAGE/'kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py',
            'fused_sigmoid_gating_delta_rule_update',dict(triton=triton,is_arch_support_pdl=lambda:False,
                fused_sigmoid_gating_delta_rule_update_kernel=rec_launch))
        backend=PACKAGE/'srt/layers/attention/linear/kernels/kda_triton.py'
        decode=function(backend,'decode',dict(fused_sigmoid_gating_delta_rule_update=fused))
        q,k,v=[TensorMeta([1,1,16,128]) for _ in range(3)]
        state=TensorMeta([3,16,128,128],[3*16*128*128,128*128,128,1])
        result=decode(None,q,k,v,TensorMeta([1,1,16,128]),TensorMeta([1,1,16]),
            A_log=TensorMeta([1,1,16,1]),dt_bias=TensorMeta([2048]),ssm_states=state,
            cache_indices=idx,query_start_loc=TensorMeta([2]),lower_bound=-5.)
        self.assertEqual(result.shape,(1,1,16,128));kw=rec_launch.calls[0]['kwargs']
        self.assertIs(kw['h0_source'],state);self.assertIs(kw['h0_indices'],idx)
        self.assertEqual(kw['stride_h0_source'],3*16*128*128)
        self.assertTrue(kw['USE_INITIAL_STATE']);self.assertTrue(kw['USE_LOWER_BOUND']);self.assertTrue(kw['IS_VARLEN'])
        for key in ('DISABLE_STATE_UPDATE','CACHE_INTERMEDIATE_STATES','HAS_EAGLE_TREE_CUSTOM_ATTN_MASK','CACHE_RING'):self.assertFalse(kw[key])
        forwarded=[]
        chunk=function(PACKAGE/'kernels/ops/attention/fla/kda.py','chunk_kda',dict(l2norm_fwd=lambda x:x,
            chunk_kda_fwd=lambda **kw:forwarded.append(kw) or ('output','intermediate')))
        extend=function(backend,'extend',dict(chunk_kda=chunk))
        suffix=[TensorMeta([1,253,16,128]) for _ in range(4)]
        self.assertEqual(extend(None,*suffix,TensorMeta([1,253,16]),ssm_states=state,
            cache_indices=idx,query_start_loc=TensorMeta([2]),A_log=TensorMeta([1,1,16,1]),dt_bias=TensorMeta([2048]),
            lower_bound=-5.,beta_is_raw=True,return_intermediate_states=True),('output','intermediate'))
        self.assertIs(forwarded[0]['initial_state'],state);self.assertIs(forwarded[0]['initial_state_indices'],idx)
        self.assertTrue(forwarded[0]['output_intermediate_states'])
        self.assertIsNone(forwarded[0]['track_state']);self.assertIsNone(forwarded[0]['track_chunk_idx'])


if __name__=='__main__':unittest.main(verbosity=2)
