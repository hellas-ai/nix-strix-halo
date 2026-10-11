#!/usr/bin/env python3
"""Local stdlib source/contracts and real checkpoint-byte controls; no Torch."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest import mock

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('kda_boundary_replay',HERE/'component.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
P=C.source_plan();PACKAGE=Path(P['source_baseline_runtime'])/'lib/python3.13/site-packages/sglang'


def function(path,name,namespace):
    nodes=[n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(nodes)==1
    node=copy.deepcopy(nodes[0]);node.decorator_list=[];node.returns=None
    for argument in [*node.args.posonlyargs,*node.args.args,*node.args.kwonlyargs]:argument.annotation=None
    if node.args.vararg:node.args.vararg.annotation=None
    if node.args.kwarg:node.args.kwarg.annotation=None
    module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]));exec(compile(module,str(path),'exec'),namespace)
    return namespace[name]


class View:
    def __init__(self,data,start=0,end=None):self.data=data;self.start=start;self.end=len(data) if end is None else end
    def split(self,n,dim=-1):return tuple(View(self.data,a,min(a+n,self.end)) for a in range(self.start,self.end,n))
    def clone(self):return View(list(self.data[self.start:self.end]))
    def unflatten(self,*a):return self
    def unsqueeze(self,*a):return self
    def data_ptr(self):return id(self.data)


class Tests(unittest.TestCase):
    def test_exact_reference_bodies_and_analytic_orientation(self):
        base=Path(P['reference_source']['original_helper'])
        self.assertEqual(C.file_sha(base),P['reference_source']['original_helper_sha256'])
        original={n.name:n for n in ast.parse(base.read_text()).body if isinstance(n,ast.FunctionDef)}
        saved={n.name:n for n in ast.parse((HERE/'reference.py').read_text()).body if isinstance(n,ast.FunctionDef)}
        for name in ('reference_step','fp64_delta_step'):
            self.assertEqual(ast.dump(original[name],include_attributes=False),ast.dump(saved[name],include_attributes=False))
        result,out=C.reference().fp64_delta_step([[100.,3.],[-7.,20.],[2.,-1.]],[1.,0.],[1.,0.],[1.,2.,3.],[0.,0.],0.,0.,[0.,0.])
        self.assertEqual((len(result),len(result[0]),len(out)),(3,2,3))
        self.assertTrue(all(__import__('math').isfinite(v) for row in result for v in row))
    def test_actual_h6_decode_extend_and_native_chunk_selector_arguments(self):
        C.verify_sources(P,PACKAGE);calls=[]
        old=Path(P['reviewed_arithmetic_reuse']['reviewed_runtime'])/'lib/python3.13/site-packages/sglang'
        for row in P['reviewed_arithmetic_reuse']['modules']:
            self.assertEqual((old/row['module']).read_bytes(),(PACKAGE/row['module']).read_bytes())
            self.assertTrue(row['byte_identical'] and row['AST_identical'])
        def captured(**kwargs):calls.append(kwargs);return 'out','h'
        path=PACKAGE/'srt/layers/attention/linear/kernels/kda_triton.py'
        decode=function(path,'decode',dict(fused_sigmoid_gating_delta_rule_update=captured))
        extend=function(path,'extend',dict(chunk_kda=captured))
        args=[object() for _ in range(5)]
        decode(None,*args,A_log=1,dt_bias=2,ssm_states=3,cache_indices=4,query_start_loc=5,lower_bound=-5.)
        extend(None,*args,A_log=1,dt_bias=2,ssm_states=3,cache_indices=4,query_start_loc=5,lower_bound=-5.,beta_is_raw=True,return_intermediate_states=True)
        self.assertTrue(calls[0]['is_kda']);self.assertTrue(calls[0]['use_qk_l2norm_in_kernel'])
        self.assertEqual(calls[0]['lower_bound'],-5.);self.assertTrue(calls[1]['beta_is_raw']);self.assertTrue(calls[1]['output_intermediate_states'])
        chunk_calls=[];q=NS(shape=(1,253,16,128));v=object();h=object()
        def intra(**kw):chunk_calls.append(kw);return 1,2,3,4,5,6
        namespace=dict(prepare_chunk_indices=lambda *a:NS(shape=(4,)),RCP_LN2=1.4426950216293335,
            kda_gate_chunk_cumsum=lambda *a,**kw:object(),chunk_local_cumsum=lambda *a,**kw:object(),
            triton=NS(cdiv=lambda a,b:(a+b-1)//b),chunk_kda_fwd_intra=intra,
            chunk_gated_delta_rule_fwd_h=lambda **kw:(h,object()),chunk_gla_fwd_o_gk=lambda **kw:kw['o'])
        f=function(PACKAGE/'kernels/ops/attention/fla/kda.py','chunk_kda_fwd',namespace)
        out,got_h=f(q,q,v,object(),object(),128**-.5,object(),object(),cu_seqlens=object(),A_log=object(),dt_bias=object(),lower_bound=-5.,output_intermediate_states=True)
        self.assertIs(out,v);self.assertIs(got_h,h)
        self.assertTrue(chunk_calls[0]['fuse_diagonal']);self.assertTrue(chunk_calls[0]['fuse_recompute']);self.assertTrue(chunk_calls[0]['safe_gate'])
        self.assertEqual(chunk_calls[0]['chunk_size'],64)
    def test_qkv_clones_separate_mutation_and_observer_restored(self):
        source=View(list(range(6144)));q,k,v=C.independent_qkv(source)
        self.assertEqual(len({q.data_ptr(),k.data_ptr(),v.data_ptr(),source.data_ptr()}),4)
        v.data[0]=-1;self.assertEqual(source.data[4096],4096);self.assertEqual(k.data[0],2048);self.assertEqual(q.data[0],0)
        called=[]
        def original(**kw):called.append(kw);return kw['v']
        module=NS(chunk_kda_fwd_intra=original);records=[]
        kwargs=dict(q=NS(shape=(1,253,16,128)),v=v,chunk_indices=NS(shape=(4,)),safe_gate=True,chunk_size=64,fuse_diagonal=True,fuse_recompute=True)
        with C.observe_fusion(module,records):self.assertIs(module.chunk_kda_fwd_intra(**kwargs),v)
        self.assertIs(module.chunk_kda_fwd_intra,original);self.assertIs(called[0]['q'],kwargs['q']);self.assertIs(called[0]['v'],v)
        with self.assertRaisesRegex(ValueError,'NATIVE_SMALL_GRID_SELECTOR'):
            with C.observe_fusion(module,records):module.chunk_kda_fwd_intra(**dict(kwargs,fuse_recompute=False))
        self.assertIs(module.chunk_kda_fwd_intra,original)
    def test_real_trained_all_four_tp_shards_and_wrong_slice_refusal(self):
        values=[C.parameter_bytes(P,r) for r in range(4)]
        self.assertEqual(sum(len(v) for row in values for v in row.values()),229632)
        for suffix in values[0]:
            records=[r for r in P['parameter_source']['records'] if r['suffix']==suffix]
            self.assertEqual([r['selected_byte_range'][0] for r in records],list(range(0,sum(r['selected_bytes'] for r in records),records[0]['selected_bytes'])))
            self.assertTrue(all(C.sha(values[i][suffix])==records[i]['selected_sha256'] for i in range(4)))
        bad=copy.deepcopy(P);bad['parameter_source']['records'][0]['selected_byte_range']=[64,128]
        with self.assertRaisesRegex(ValueError,'TP_SELECTED_BYTES_PIN'):C.parameter_bytes(bad,0)
    def test_actual_snapshot_durability_bound_and_partial_failure(self):
        class Frozen:
            shape=(2,);dtype='torch.bfloat16'
            def __init__(self,raw):self.raw=raw
            def detach(self):return self
            def cpu(self):return self
            def contiguous(self):return self
            def view(self,*a):return self
            def numpy(self):return NS(tobytes=lambda:self.raw)
        torch=NS(uint8='uint8')
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'replay.bin';writer=C.SnapshotWriter(path)
            try:
                value=Frozen(b'\x00\x80\xc1\x7f');record=writer.save(torch,value,lane='CPU-negative')
                value.raw=b'changed';self.assertEqual(path.read_bytes(),b'\x00\x80\xc1\x7f')
                self.assertEqual(record['sha256'],C.sha(path.read_bytes()))
                with mock.patch.object(C.os,'write',return_value=0):
                    with self.assertRaisesRegex(ValueError,'SNAPSHOT_WRITE'):writer.save(torch,Frozen(b'1234'))
                self.assertEqual(writer.offset,4);self.assertEqual(len(writer.inventory),1)
                with mock.patch.object(C,'RAW_LIMIT',4):
                    with self.assertRaisesRegex(ValueError,'RAW_SNAPSHOT_BOUND'):writer.save(torch,Frozen(b'12'))
            finally:writer.close()
            with self.assertRaises(FileExistsError):C.SnapshotWriter(path)
    def test_shared_budget_unbound_refusal_and_complete_scope_counts(self):
        with self.assertRaisesRegex(ValueError,'UNBOUND_REPLAY_REFUSED'):C.require_bindings(P)
        zero={k:0 for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}
        self.assertEqual(C.check_budget(time.monotonic()+1.,lambda:zero),zero)
        with self.assertRaisesRegex(ValueError,'SHARED_REPLAY_DEADLINE'):C.check_budget(time.monotonic()-1.,lambda:zero)
        with self.assertRaisesRegex(ValueError,'STRICT_ALLOCATED_RESERVED_MEMORY_BOUND'):
            C.check_budget(time.monotonic()+1.,lambda:dict(zero,max_memory_reserved=1<<30))
        with contextlib.redirect_stdout(io.StringIO()),mock.patch.object(sys,'argv',['component']):C.main()
        self.assertEqual(len(C.cohorts()),6);self.assertEqual(P['expected']['raw_snapshot_count_per_rank'],92)
        self.assertEqual(len(C.contrasts()),10);self.assertEqual(len(set(C.contrasts())),10)
        self.assertEqual(P['expected']['raw_snapshot_bytes_per_rank'],137822208)
        self.assertEqual(P['bounds']['fixture_seconds'],600)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)
    def test_conv_api_keywords_and_input_clones_match_pinned_signature(self):
        path=PACKAGE/'kernels/ops/mamba/causal_conv1d_triton.py';tree=ast.parse(path.read_text())
        update=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='causal_conv1d_update')
        names={n.arg for n in update.args.args+update.args.kwonlyargs}
        own=ast.parse((HERE/'component.py').read_text())
        fn=next(n for n in own.body if isinstance(n,ast.FunctionDef) and n.name=='conv_lane')
        call=next(n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='update')
        self.assertTrue({n.arg for n in call.keywords}<=names)
        self.assertIn('conv_state_indices',{n.arg for n in call.keywords})
        self.assertNotIn('cache_indices',{n.arg for n in call.keywords})
        self.assertTrue(isinstance(call.args[0],ast.Call) and isinstance(call.args[0].func,ast.Attribute) and call.args[0].func.attr=='clone')


if __name__=='__main__':unittest.main()
