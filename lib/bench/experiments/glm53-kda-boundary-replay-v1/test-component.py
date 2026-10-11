#!/usr/bin/env python3
"""Local stdlib source/contracts and real checkpoint-byte controls; no Torch."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import struct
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


class PackedFrontend(unittest.TestCase):
    """Source-shaped CPU bytes/metadata only, no native numerical oracle."""
    @classmethod
    def setUpClass(cls):
        path=HERE.parent/'glm53-kda-cache-boundary-reader-v1/test-reader.py'
        spec=importlib.util.spec_from_file_location('packed_replay_metadata_helpers',path)
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        helper.PACKED_PRODUCER_SHA='a'*64
        cls.helper=helper;cls.reader=C.packed_reader();cls.temp=tempfile.TemporaryDirectory()
        package=Path(cls.temp.name);cls.plan=helper.make_packed_plan(package,package/'capture')
        cls.data=dict(rank=0,identity=dict(pid=101,birth=202,boot='00000000-0000-0000-0000-000000000001'),
                      packets={},summary=dict(packet_count=18,positive_packet_count=15,record_count=20))
        cls.data['source_record']=dict(kind='source',rank=0,plan_sha256=cls.reader.digest(cls.plan),
            source_sha256=cls.plan['applied_source_sha256']|cls.plan['context_source_sha256'],
            producer_identity=cls.data['identity'],scope='Immediate consuming-stream D2H; timing and model quality unassessed.')
        cls.zeros={};transfer=0
        def field(shape,dtype='torch.bfloat16',raw=None,slot=None):
            size=math.prod(shape)*cls.reader.SIZES[dtype]
            if raw is None:raw=cls.zeros.setdefault(size,bytes(size))
            stride=[];s=1
            for n in reversed(shape):stride.insert(0,s);s*=n
            base=0x300000000 if dtype=='torch.float32' else 0x400000000
            offset=0 if slot is None else slot*size
            return dict(raw=raw,meta=dict(dtype=dtype,shape=list(shape),stride=stride,data_ptr=base+offset,
                storage_base=base,storage_offset_bytes=offset,storage_nbytes=(16 if slot is not None else 1)*size,addressed_span_bytes=size))
        def index(values,dtype='torch.int64'):
            fmt={'torch.int64':'q','torch.int32':'i','torch.bool':'?'}[dtype]
            return field((len(values),),dtype,struct.pack('<'+fmt*len(values),*values))
        for phase,range_,invocation,target_peer in (('A',[3072,3328],1,1),('A',[3328,3869],2,2),('B',[3072,3869],3,0)):
            ctx,ids,positions,slots=helper.packed_context(cls.plan,phase,range_,invocation,target_peer)
            key=(ctx['selection']['case'],tuple(range_));target=ctx['peers'][target_peer]
            starts=[p['row_start'] for p in ctx['peers']]+[1024]
            indexes=dict(query_start_loc=index(starts,'torch.int32'),mamba_cache_indices=index(slots),
                         has_initial_state=index([p['prefix']>0 for p in ctx['peers']],'torch.bool'))
            absent={name:'absent' for name in (*cls.reader.INDEX_NAMES,'has_initial_state') if name not in indexes}
            seeds={name+'_'+str(i):field(shape,dtype,slot=slot) for i,slot in enumerate(slots)
                   for name,shape,dtype in (('state',(1,16,128,128),'torch.float32'),('history',(1,3,6144),'torch.bfloat16'))}
            for stage in cls.reader.PACKED_STAGES:
                extra=None
                if stage=='projection':
                    fields={name:field((1024,width)) for name,width in (('qkv',6144),('beta',16),('forget',2048))}
                    fields.update(input_ids=index(ids),positions=index(positions))
                elif stage=='initial_indices':fields=indexes;extra=dict(absent_or_empty=absent)
                elif stage in ('initial','final'):fields=seeds;extra=dict(slots=slots,ranges=[p['range'] for p in ctx['peers']])
                elif stage=='conv_output':fields={'conv_output':field((1024,6144))}
                else:fields={'core':field((1,1024,16,128))}
                transfer+=1
                cls.data['packets'][*key,stage]=dict(fields=fields,peer=target,
                    record=dict(context=ctx,rank=0,invocation=invocation,transfer=transfer,extra=extra))
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_all_peer_dynamic_spec_budget_and_private_remap(self):
        inputs=C.packed_replay_inputs(self.data,self.plan)
        self.assertEqual([v['target']['peer'] for v in inputs.values()],[1,2,0])
        self.assertEqual([v['target']['extend'] for v in inputs.values()],[256,541,797])
        maps={key:[9,4,13,5] for key in inputs}
        remapped=C.packed_replay_inputs(self.data,self.plan,slot_maps=maps)
        for value in remapped.values():
            self.assertEqual(value['private_cache_indices'],[9,4,13,5])
            self.assertEqual(value['private_state_pool_shape'],[15,16,128,128])
            self.assertEqual(len(value['initial']),8)
            self.assertTrue(value['own_initial_for_every_repetition'])
            self.assertEqual(value['context']['physical_tokens'],1088)
        spec=C.declared_spec(self.plan,self.data)
        self.assertEqual(spec['snapshot_count'],100);self.assertEqual(spec['snapshot_bytes'],244203520)
        self.assertLess(spec['snapshot_bytes'],C.RAW_LIMIT)
        self.assertEqual(len({r['key'] for r in spec['snapshots']}),100)
        self.assertTrue(all(v is None for v in spec['bindings'].values()))
        self.assertTrue(spec['native_implemented']);self.assertFalse(spec['original_physical_padding_replayed'])
        self.assertEqual(spec['snapshot_bytes'],sum(r['bytes'] for r in spec['snapshots']))
        with self.assertRaisesRegex(ValueError,'UNBOUND_PACKED_REPLAY_REFUSED'):C.require_packed_bindings(spec)
        bound=copy.deepcopy(spec);bound['bindings']={k:'CPU_NOT_AUTHORITY' for k in bound['bindings']};bound['trained_parameter_binding']='CPU_NOT_PARAMETERS'
        self.assertTrue(C.require_packed_bindings(bound))
        json.dumps(spec,allow_nan=False)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)
    def test_missing_or_wrong_peer_range_and_gpu_starts_refused(self):
        for mutate in (
            lambda d:d['packets'].pop(next(iter(d['packets']))),
            lambda d:next(iter(d['packets'].values()))['record']['context']['peers'][0].update(rid_sha256='f'*64),
            lambda d:next(iter(d['packets'].values()))['record']['context']['peers'][0].update(range=[0,1]),
            lambda d:d['packets']['forced-A',(3072,3328),'initial_indices']['fields']['query_start_loc'].update(raw=struct.pack('<iiiii',0,1,2,3,1024))):
            data=copy.deepcopy(self.data);mutate(data)
            with self.assertRaises(ValueError):C.packed_replay_inputs(data,self.plan)
        inputs=C.packed_replay_inputs(self.data,self.plan);bad={key:[0,0,2,3] for key in inputs}
        with self.assertRaisesRegex(ValueError,'DISTINCT_BOUNDED_PRIVATE_STATE_SLOTS'):C.packed_replay_inputs(self.data,self.plan,slot_maps=bad)
        with self.assertRaisesRegex(ValueError,'EXACT_PRIVATE_SLOT_MAP_INVENTORY'):C.packed_replay_inputs(self.data,self.plan,slot_maps={})
    def test_own_seed_chain_and_source_binding_refusals(self):
        data=copy.deepcopy(self.data);entry=data['packets']['forced-A',(3328,3869),'initial']
        # Change only the second invocation's selected seed bytes, not its
        # context or any other peer. This is a protocol loss, not an oracle.
        entry['fields']=copy.deepcopy(entry['fields']);entry['fields']['state_2']['raw']=b'\x01'+entry['fields']['state_2']['raw'][1:]
        with self.assertRaisesRegex(ValueError,'SELECTED_SPLIT_TARGET_EXACT_STATE_CHAIN'):C.packed_replay_inputs(data,self.plan)
        data=copy.deepcopy(self.data);data['source_record']['source_sha256']={}
        with self.assertRaisesRegex(ValueError,'PACKED_REPLAY_PRODUCER_SOURCE_BINDING'):C.packed_replay_inputs(data,self.plan)
        data=copy.deepcopy(self.data);entry=data['packets']['forced-B',(3072,3869),'projection'];entry['fields']=copy.deepcopy(entry['fields'])
        entry['fields']['qkv']['raw']=b''
        with self.assertRaisesRegex(ValueError,'PACKED_REPLAY_FIELD_BYTE_EXTENT'):C.packed_replay_inputs(data,self.plan)


class NativeMeta:
    """CPU metadata/byte plumbing only; no floating point kernel substitute."""
    def __init__(self,shape,dtype='torch.bfloat16',raw=None,values=None,strides=None,pool=None,layer=None,slots=None):
        self.shape=tuple(shape);self.dtype=dtype;self.raw=raw;self.values=values
        self.pool=pool;self.layer=layer;self.slots=slots
        if strides is None:
            strides=[];s=1
            for n in reversed(shape):strides.insert(0,s);s*=n
        self.strides=tuple(strides)
    @property
    def ndim(self):return len(self.shape)
    def dim(self):return self.ndim
    def numel(self):return math.prod(self.shape)
    def size(self,i=None):return self.shape if i is None else self.shape[i]
    def stride(self,i=None):return self.strides if i is None else self.strides[i]
    def clone(self):return NativeMeta(self.shape,self.dtype,self.bytes(),copy.deepcopy(self.values))
    def to(self,*a):return self
    def cpu(self):return self
    def detach(self):return self
    def contiguous(self):return self
    def data_ptr(self):return id(self)
    def tolist(self):return self.values
    def reshape(self,*shape):
        if len(shape)==1 and isinstance(shape[0],(tuple,list)):shape=shape[0]
        return NativeMeta(shape,self.dtype,self.bytes(),self.values)
    def unflatten(self,axis,sizes):
        axis=axis%self.ndim;return self.reshape(self.shape[:axis]+tuple(sizes)+self.shape[axis+1:])
    def unsqueeze(self,axis):
        axis=axis if axis>=0 else axis+self.ndim+1
        return self.reshape(self.shape[:axis]+(1,)+self.shape[axis:])
    def transpose(self,a,b):
        a%=self.ndim;b%=self.ndim;shape=list(self.shape);stride=list(self.strides)
        shape[a],shape[b]=shape[b],shape[a];stride[a],stride[b]=stride[b],stride[a]
        return NativeMeta(shape,self.dtype,self.bytes(),self.values,stride,self.pool,self.layer,self.slots)
    def narrow(self,axis,start,count):
        shape=list(self.shape);shape[axis]=count
        assert axis==0
        width=math.prod(self.shape[1:])*self.itemsize()
        return NativeMeta(shape,self.dtype,self.bytes()[start*width:(start+count)*width])
    def split(self,count,dim=-1):
        shape=list(self.shape);shape[dim]=count
        assert dim in (-1,self.ndim-1)
        row_bytes=self.shape[-1]*self.itemsize();chunk_bytes=count*self.itemsize();raw=self.bytes()
        return tuple(NativeMeta(shape,self.dtype,b''.join(raw[start+i*chunk_bytes:start+(i+1)*chunk_bytes]
            for start in range(0,len(raw),row_bytes))) for i in range(self.shape[-1]//count))
    def bytes(self):
        if self.pool is not None and self.layer is not None and self.slots is not None:
            return b''.join(self.pool.get((self.layer,s),bytes(math.prod(self.shape[1:])*self.itemsize())) for s in self.slots)
        return self.raw if self.raw is not None else bytes(self.numel()*self.itemsize())
    def itemsize(self):return {'torch.bool':1,'torch.bfloat16':2,'torch.float32':4,'torch.int32':4,'torch.int64':8}[self.dtype]
    def copy_(self,other):
        assert self.pool is not None and len(self.slots)==1
        self.pool[self.layer,self.slots[0]]=other.bytes();return self
    def __getitem__(self,key):
        assert self.pool is not None
        if self.layer is None:
            layers=[key] if type(key) is int else key
            if type(key) is int:return NativeMeta(self.shape[1:],self.dtype,pool=self.pool,layer=key)
            return MetaCanary(not any(l in layers for l,s in self.pool))
        slots=list(range(self.shape[0]))[key] if isinstance(key,slice) else key
        if isinstance(slots,list) and not isinstance(key,slice):return MetaCanary(not any((self.layer,s) in self.pool for s in slots))
        if not isinstance(slots,list):slots=[slots]
        return NativeMeta((len(slots),*self.shape[1:]),self.dtype,pool=self.pool,layer=self.layer,slots=slots)


class MetaCanary:
    def __init__(self,ok):self.ok=ok
    def __eq__(self,value):return self
    def all(self):return self.ok


class MetaTorch:
    bfloat16='torch.bfloat16';float32='torch.float32';int32='torch.int32';int64='torch.int64';bool='torch.bool'
    @staticmethod
    def tensor(values,*,device,dtype):return NativeMeta((len(values),),dtype,values=copy.deepcopy(values))
    @staticmethod
    def full(shape,value,*,device,dtype):return NativeMeta(shape,dtype,pool={})
    @staticmethod
    def cat(values,dim):
        shape=list(values[0].shape);shape[dim]=sum(v.shape[dim] for v in values)
        assert dim==0 or dim==1 and values[0].shape[0]==1
        return NativeMeta(shape,values[0].dtype,b''.join(v.bytes() for v in values))


class IntegerMeta(NativeMeta):
    """Integer-vector operations for the actual installed chunk-index helper."""
    def __init__(self,values,dtype='torch.int64'):
        shape=(len(values),len(values[0])) if values and isinstance(values[0],list) else (len(values),)
        super().__init__(shape,dtype,values=values)
    def __getitem__(self,key):return IntegerMeta(self.values[key],self.dtype)
    def __sub__(self,other):return IntegerMeta([a-b for a,b in zip(self.values,other.values)] if isinstance(other,IntegerMeta) else [a-other for a in self.values],self.dtype)
    def eq(self,value):return IntegerMeta([int(a==value) for a in self.values],self.dtype)
    def cumsum(self,axis):
        total=0;values=[]
        for value in self.values:total+=value;values.append(total)
        return IntegerMeta(values,self.dtype)
    def to(self,other):return IntegerMeta(copy.deepcopy(self.values),other.dtype)


class PackedNative(unittest.TestCase):
    """Execute the real adapter with CPU API/metadata stubs, never a numeric oracle."""
    @classmethod
    def setUpClass(cls):
        PackedFrontend.setUpClass();cls.data=PackedFrontend.data;cls.plan=PackedFrontend.plan;cls.reader=PackedFrontend.reader
        cls.runtime=Path('/nix/store/0hi60l7y8vfbzffg6a0z0a6rd69kq8mm-sglang-rocm-gfx1151-nsr2-kda-cache-boundary-0.5.20')
        cls.package=cls.runtime/'lib/python3.13/site-packages/sglang'
        cls.parameters=C.parameter_bytes(P,0)
    @classmethod
    def tearDownClass(cls):PackedFrontend.tearDownClass()
    def prepared(self):
        legacy=copy.deepcopy(P);legacy['bindings']={k:'CPU_METADATA_FIXTURE_NOT_AUTHORITY' for k in P['bindings']}
        legacy['bindings']['execution_runtime']=str(self.runtime)
        with mock.patch.object(C,'source_plan',return_value=legacy):spec=C.declared_spec(self.plan,self.data)
        spec['bindings']=copy.deepcopy(legacy['bindings']);spec['trained_parameter_binding']=legacy['bindings']['trained_parameters']
        return legacy,spec
    def pipeline(self):
        launches=[];queries=[]
        class Launch:
            def __getitem__(self,grid):
                def call(*args,**kw):launches.append(dict(args=args,kwargs=kw,grid=grid))
                return call
        triton=NS(cdiv=lambda a,b:(a+b-1)//b,next_power_of_2=lambda n:1<<(n-1).bit_length())
        conv=function(self.package/'kernels/ops/mamba/causal_conv1d_triton.py','causal_conv1d_fn',
            dict(torch=NS(empty_like=lambda x:NativeMeta(x.shape,x.dtype,strides=x.strides)),triton=triton,
                 PAD_SLOT_ID=-1,_causal_conv1d_fwd_kernel=Launch()))
        index_path=self.package/'kernels/ops/attention/fla/index.py'
        lens=function(index_path,'prepare_lens',{})
        actual_chunks=function(index_path,'prepare_chunk_indices',dict(prepare_lens=lens,
            triton=NS(cdiv=lambda values,size:IntegerMeta([(n+size-1)//size for n in values.tolist()],values.dtype)),
            torch=NS(arange=lambda n:IntegerMeta(list(range(n))),
                cat=lambda values:IntegerMeta([n for v in values for n in v.tolist()]),
                stack=lambda values,axis:IntegerMeta([list(row) for row in zip(*(v.tolist() for v in values))]))))
        def chunks(query,size):return actual_chunks(IntegerMeta(query.tolist(),query.dtype),size)
        def intra(**kw):queries.append(kw);return (1,2,3,4,5,6)
        module=NS(chunk_kda_fwd_intra=intra)
        namespace=dict(prepare_chunk_indices=chunks,RCP_LN2=1.4426950216293335,triton=triton,
            kda_gate_chunk_cumsum=lambda g,**kw:g,chunk_local_cumsum=lambda g,**kw:g,
            chunk_kda_fwd_intra=lambda **kw:module.chunk_kda_fwd_intra(**kw),
            chunk_gated_delta_rule_fwd_h=lambda **kw:(NativeMeta((1,1,16,128,128)),1),chunk_gla_fwd_o_gk=lambda **kw:kw['o'])
        fwd=function(self.package/'kernels/ops/attention/fla/kda.py','chunk_kda_fwd',namespace)
        extend=function(self.package/'srt/layers/attention/linear/kernels/kda_triton.py','extend',dict(chunk_kda=lambda **kw:fwd(
            kw['q'],kw['k'],kw['v'],kw['g'],kw['beta'],128**-.5,kw['initial_state'],kw['initial_state_indices'],
            cu_seqlens=kw['cu_seqlens'],A_log=kw['A_log'],dt_bias=kw['dt_bias'],lower_bound=kw['lower_bound'],
            output_intermediate_states=kw['output_intermediate_states'])))
        return conv,NS(extend=lambda *a,**kw:extend(None,*a,**kw)),module,launches,queries
    def run_metadata_body(self,*,mutate=None,writer_limit=None,rank_data=None):
        legacy,spec=self.prepared();conv,kernel,module,launches,queries=self.pipeline();report={};persisted=[]
        class Writer:
            def __init__(self):self.inventory=[];self.offset=0
            def save(self,torch,value,**meta):
                size=math.prod(value.shape)*value.itemsize()
                if writer_limit is not None and len(self.inventory)>=writer_limit:raise ValueError('CPU_PARTIAL_WRITE_CONTROL')
                record=dict(**meta,shape=list(value.shape),dtype=value.dtype,offset=self.offset,bytes=size,sha256='0'*64)
                self.offset+=size;self.inventory.append(record);return record
            def receipt(self):return dict(inventory=list(self.inventory),bytes=self.offset,maximum_bytes=C.RAW_LIMIT,file='CPU_METADATA_ONLY',sha256='0'*64)
        writer=Writer();trained={n:NativeMeta(shape,'torch.float32') for n,shape in (('conv',(6144,4)),('A_log',(1,1,16,1)),('dt_bias',(2048,)))}
        zero={k:0 for k in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved')}
        if mutate:mutate(spec)
        with mock.patch.object(C,'source_plan',return_value=legacy),mock.patch.object(C,'load_trained',return_value=trained),\
             mock.patch.object(C,'tensor',side_effect=lambda torch,f:NativeMeta(f['meta']['shape'],f['meta']['dtype'],f['raw'])),\
             mock.patch.object(C,'raw_tensor',side_effect=lambda torch,v:v.bytes()):
            try:
                C.native_packed_cases(MetaTorch(),kernel,module,conv,None,self.reader,self.data if rank_data is None else rank_data,self.plan,self.parameters,
                    NS(stage=lambda *a,**kw:contextlib.nullcontext()),report,lambda v:persisted.append(v['status']),writer,
                    lambda:zero,time.monotonic()+60.,replay_plan=spec)
            except ValueError:return report,writer,launches,queries,persisted,sys.exc_info()[1]
        return report,writer,launches,queries,persisted,None
    def test_actual_body_dynamic_inventory_own_seeds_carry_and_source_frontends(self):
        report,writer,launches,queries,persisted,error=self.run_metadata_body()
        self.assertIsNone(error);self.assertEqual(report['status'],C.PACKED_COMPLETE_STATUS)
        self.assertFalse(report['numerical_pass']);self.assertEqual(len(writer.inventory),100);self.assertEqual(writer.offset,244203520)
        self.assertEqual((len(launches),len(queries),len(report['fusion_dispatch']),len(report['arguments']),len(report['memory'])),(18,18,18,14,14))
        self.assertIn('CAPTURED conv_output',report['primitive_scope'])
        self.assertTrue(all(row['canaries']=='UNCHANGED' for row in report['arguments']))
        self.assertEqual([r['tokens'] for r in report['fusion_dispatch'][6:]],[797,256,541]*4)
        self.assertTrue(all(q['safe_gate'] and q['chunk_size']==64 for q in queries))
        self.assertTrue(all(r['query_start_loc_dtype']=='torch.int32' for r in report['fusion_dispatch']))
        self.assertTrue(all(r['chunk_indices_dtype']==r['query_start_loc_dtype'] for r in report['fusion_dispatch']))
        for row in report['arguments']:
            for name in ('history_pool','state_pool'):
                self.assertIn('original physical pool layout is not replicated',row[name]['private_layout'])
                self.assertEqual(set(row[name]['source_seed_views']),set(row[name]['source_seed_sha256']))
        for row in report['arguments'][:6]:
            self.assertEqual(row['convolution']['has_initial_state'],row['original_gpu_indices']['has_initial_state'])
        for row in report['arguments'][6:]:
            self.assertEqual(row['range'],[3072,3869])
            self.assertEqual(len(row['QKV']),2 if row['lane']=='split' else 1)
            if row['lane']=='split':self.assertTrue(row['carry_uses_same_pools'])
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)
    def test_captured_core_uses_captured_conv_bytes_not_replayed_conv(self):
        data=copy.deepcopy(self.data)
        for key,packet in data['packets'].items():
            if key[-1]=='conv_output':
                field=packet['fields']['conv_output'];field['raw']=b'\x80\x3f'+field['raw'][2:]
        report,_,_,_,_,error=self.run_metadata_body(rank_data=data)
        self.assertIsNone(error)
        for row in report['arguments'][:6]:
            expected=data['packets'][row['case'],tuple(row['range']),'conv_output']['fields']['conv_output']
            value=NativeMeta(expected['meta']['shape'],expected['meta']['dtype'],expected['raw'])
            before=[C.sha(x.bytes()) for x in C.independent_qkv(value)]
            self.assertEqual(row['QKV']['input_QKV_before'],before)
    def test_pre_tensor_null_source_dynamic_and_partial_refusals(self):
        class Poison:
            def __getattr__(self,name):raise AssertionError('CPU_GUARD_TOUCHED_NATIVE')
        with self.assertRaisesRegex(ValueError,'PACKED_REPLAY_SCHEMA'):
            C.native_packed_cases(Poison(),None,None,None,None,None,None,None,None,None,None,None,None,None,None)
        legacy,spec=self.prepared();spec['bindings']['execution_runtime']='wrong'
        with mock.patch.object(C,'source_plan',return_value=legacy):
            with self.assertRaisesRegex(ValueError,'PACKED_BOUND_LEGACY_REFERENCE_MATCH'):
                C.native_packed_cases(Poison(),None,None,None,None,None,None,None,None,None,None,None,None,None,None,replay_plan=spec)
        for mutate in (lambda p:p.update(snapshot_count=99),lambda p:p['arithmetic_source_sha256'].update({'changed':'x'})):
            _,writer,launches,_,_,error=self.run_metadata_body(mutate=mutate)
            self.assertIsInstance(error,ValueError);self.assertEqual(writer.inventory,[]);self.assertEqual(launches,[])
        report,writer,_,_,_,error=self.run_metadata_body(writer_limit=1)
        self.assertEqual(str(error),'CPU_PARTIAL_WRITE_CONTROL');self.assertEqual(len(writer.inventory),1)
        self.assertEqual(report['status'],'FAILED_PACKED_REPLAY_WITH_PARTIAL_EVIDENCE')
    def test_native_observer_forward_identity_refusal_restore_and_pool_canary(self):
        _,_,module,_,_=self.pipeline();original=module.chunk_kda_fwd_intra;records=[]
        starts=[0,1,2,3,1024];chunks=[[i,k] for i,(a,b) in enumerate(zip(starts,starts[1:])) for k in range((b-a+63)//64)]
        q=NativeMeta((1,1024,16,128));query=NativeMeta((5,),'torch.int32',values=starts);chunk=NativeMeta((len(chunks),2),'torch.int32',values=chunks)
        kwargs=dict(q=q,k=q,v=q,cu_seqlens=query,chunk_indices=chunk,safe_gate=True,chunk_size=64,fuse_diagonal=False,fuse_recompute=False)
        with C.observe_packed_fusion(module,records,starts,{'lane':'CPU_METADATA_CONTROL'}):module.chunk_kda_fwd_intra(**kwargs)
        self.assertIs(module.chunk_kda_fwd_intra,original);self.assertFalse(records[0]['fuse_diagonal'])
        with self.assertRaisesRegex(ValueError,'PACKED_ACTUAL_NATIVE_SELECTOR'):
            with C.observe_packed_fusion(module,records,starts,{}):module.chunk_kda_fwd_intra(**dict(kwargs,fuse_recompute=True))
        self.assertIs(module.chunk_kda_fwd_intra,original)
        with self.assertRaisesRegex(ValueError,'PACKED_ACTUAL_NATIVE_QUERY_CHUNK_GEOMETRY'):
            with C.observe_packed_fusion(module,records,starts,{}):module.chunk_kda_fwd_intra(**dict(kwargs,chunk_indices=NativeMeta(chunk.shape,'torch.int64',values=chunks)))
        self.assertIs(module.chunk_kda_fwd_intra,original)
        field=self.data['packets']['forced-A',(3072,3328),'initial']['fields']['state_0']
        with mock.patch.object(C,'tensor',side_effect=lambda torch,f:NativeMeta(f['meta']['shape'],f['meta']['dtype'],f['raw'])),\
             mock.patch.object(C,'raw_tensor',side_effect=lambda torch,v:v.bytes()):
            backing,values,receipt=C.packed_native_pool(MetaTorch(),{'state_0':field},'state',[9])
            self.assertTrue(receipt['own_initial_readback_exact']);C.packed_native_canary(backing,values,[9],'state')
            backing.pool[0,0]=b'poison'
            with self.assertRaisesRegex(ValueError,'PACKED_UNADDRESSED_LAYER_SLOT_CANARY'):C.packed_native_canary(backing,values,[9],'state')
        with mock.patch.object(C,'tensor',side_effect=lambda torch,f:NativeMeta(f['meta']['shape'],f['meta']['dtype'],f['raw'])),\
             mock.patch.object(C,'raw_tensor',return_value=b'incorrect seed copy'):
            with self.assertRaisesRegex(ValueError,'PACKED_NATIVE_SEED_READBACK'):C.packed_native_pool(MetaTorch(),{'state_0':field},'state',[9])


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
