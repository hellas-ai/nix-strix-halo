"""Actual installed source + CPU tensor-protocol controls; never native/GPU proof."""
import ast
import dataclasses
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace as NS
from typing import Optional
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
PACKAGE=Path('/nix/store/v9qq6lj0i3ypcwn7hydlm1756j6470ay-sglang-rocm-gfx1151-0.5.20/lib/python3.13/site-packages/sglang')
SOURCE_PINS={
    'srt/layers/attention/mamba/mamba2_metadata.py':'fa39011b6539be7c4f174515d193472a68b58f8b409556d78b110ab1023e2369',
    'srt/layers/attention/hybrid_linear_attn_backend.py':'59c07e19bc63f7300f5aea03cef348ad956cfa24cbcb79a7e274c479384e6e13',
    'srt/layers/attention/linear/kda_backend.py':'314aea6fa5b845db41aa91e953fc848c4d7427b3fe749083fba9a3f0a44241e6',
}


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


class Tensor:
    """CPU lists/struct only; advertised CUDA device tests the writer protocol."""
    def __init__(self,data,dtype='torch.int64',shape=None,device='cuda'):
        self.data=list(data);self.dtype=dtype;self.shape=shape or (len(self.data),)
        assert math.prod(self.shape)==len(self.data)
        self.device=NS(type=device)
    def numel(self):return len(self.data)
    def stride(self):return tuple(math.prod(self.shape[i+1:]) for i in range(len(self.shape)))
    def detach(self):return self
    def contiguous(self):return self
    def reshape(self,*_):return Tensor(self.data,self.dtype)
    def view(self,dtype):
        formats={'torch.int32':'i','torch.int64':'q','torch.bool':'?','torch.float32':'f','torch.uint8':'B'}
        raw=b''.join(struct.pack('<'+formats[self.dtype],v) for v in self.data)
        assert dtype=='torch.uint8';return Tensor(raw,dtype)
    def cpu(self):FAKE.copies+=1;return self
    def numpy(self):return NS(tobytes=lambda:bytes(self.data))
    def to(self,*args,**_):
        dtype=args[0] if args and str(args[0]).startswith('torch.') else self.dtype
        return Tensor(self.data,dtype,self.shape)
    def __getitem__(self,key):
        if isinstance(key,Tensor):
            data=[v for v,yes in zip(self.data,key.data,strict=True) if yes] if key.dtype=='torch.bool' else [self.data[i] for i in key.data]
        elif isinstance(key,slice):data=self.data[key]
        else:return self.data[key]
        return Tensor(data,self.dtype)
    def __setitem__(self,key,value):
        indices=key.data if isinstance(key,Tensor) else list(range(len(self.data)))[key]
        for i,v in zip(indices,value.data,strict=True):self.data[i]=v
    def op(self,other,fn,dtype=None):
        b=other.data if isinstance(other,Tensor) else [other]*len(self.data)
        return Tensor([fn(a,v) for a,v in zip(self.data,b,strict=True)],dtype or self.dtype)
    def __sub__(self,b):return self.op(b,lambda a,b:a-b)
    def __add__(self,b):return self.op(b,lambda a,b:a+b)
    def __floordiv__(self,b):return self.op(b,lambda a,b:a//b)
    def __mod__(self,b):return self.op(b,lambda a,b:a%b)
    def __eq__(self,b):return self.op(b,lambda a,b:a==b,'torch.bool')
    def __invert__(self):return Tensor([not v for v in self.data],'torch.bool')
    def nonzero(self,as_tuple=False):
        result=Tensor([i for i,v in enumerate(self.data) if v])
        assert as_tuple;return (result,)


class TorchProtocol:
    Tensor=Tensor
    bfloat16='torch.bfloat16';float32='torch.float32';int32='torch.int32'
    int64='torch.int64';bool='torch.bool';uint8='torch.uint8'
    cuda=NS(is_current_stream_capturing=lambda:False)
    compiler=NS(is_compiling=lambda:False)
    def __init__(self):self.copies=self.cats=0
    def cat(self,chunks):
        self.cats+=1;return Tensor([v for chunk in chunks for v in chunk.data],self.uint8)
    def zeros_like(self,t):return Tensor([0]*t.numel(),t.dtype,t.shape)
    def full(self,shape,value,dtype):return Tensor([value]*math.prod(shape),dtype,shape)
    def cumsum(self,t,dim):
        assert dim==0;total=0;values=[]
        for v in t.data:total+=v;values.append(total)
        return Tensor(values,t.dtype)


FAKE=TorchProtocol()
HELPER=load('capture_empty_current',HERE/'experiments/glm53-layer-input-capture.py')
READER=load('capture_empty_reader_v4',HERE/'glm53-layer-input-capture-read-v4.py')


def writer(module):
    obj=module.Writer.__new__(module.Writer)
    packet=dict(rank=0,plan={'CPU_TENSOR_PROTOCOL_FIXTURE':True},samples=[],mode='EXTEND',
        batch_size=1,logical_tokens=1,physical_tokens=1,peers=[])
    obj.rank=0;obj.plan_sha=module.digest(packet['plan']);obj.raw=io.BytesIO();obj.records=io.StringIO()
    obj.bytes=obj.transfers=obj.nonfinite_fields=0;obj.complete=False;obj.seen=set()
    obj.required={('UNSATISFIED_CPU_FIXTURE_IDENTITY',)}
    return obj,packet


class EmptyMetadata(unittest.TestCase):
    def test_actual_constructor_and_installed_aligned_track_method(self):
        self.assertEqual({n:hashlib.sha256((PACKAGE/n).read_bytes()).hexdigest() for n in SOURCE_PINS},SOURCE_PINS)
        paths={'metadata':PACKAGE/'srt/layers/attention/mamba/mamba2_metadata.py',
               'hybrid':PACKAGE/'srt/layers/attention/hybrid_linear_attn_backend.py',
               'kda':PACKAGE/'srt/layers/attention/linear/kda_backend.py'}
        trees={name:ast.parse(path.read_text()) for name,path in paths.items()}
        node=next(n for n in trees['metadata'].body if isinstance(n,ast.ClassDef) and n.name=='ForwardMetadata')
        scope={'torch':FAKE,'Optional':Optional,'dataclass':dataclasses.dataclass,'__name__':__name__}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(paths['metadata']),'exec'),scope)
        metadata=scope['ForwardMetadata'](query_start_loc=Tensor([0,1024]),mamba_cache_indices=Tensor([3]))
        self.assertIsNone(metadata.conv_states_mask_indices);self.assertIsNone(metadata.track_ssm_h_src)
        self.assertIs(metadata.has_mamba_track_mask,False)
        cls=next(n for n in trees['hybrid'].body if isinstance(n,ast.ClassDef) and n.name=='MambaAttnBackendBase')
        function=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_init_track_ssm_indices')
        scope.update(ForwardBatch=object,Mamba2AttnBackend=type('OtherBackend',(),{}))
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(paths['hybrid']),'exec'),scope)
        batch=NS(mamba_track_mask=Tensor([True],FAKE.bool),extend_seq_lens=Tensor([1024]),
            mamba_track_indices=Tensor([9]),mamba_track_seqlens=Tensor([1024]),extend_prefix_lens=Tensor([0]))
        values=scope['_init_track_ssm_indices'](NS(mamba_chunk_size=64,device='cpu'),Tensor([3]),batch)
        self.assertEqual(values[1].shape,(0,));self.assertEqual(values[2].shape,(0,))
        self.assertEqual(values[4].data,[3]);self.assertEqual(values[5].data,[9])
        # Compile the actual KDA override with a CPU base supplying this real
        # dataclass. A false mask leaves conv indices absent; true creates IDs.
        class Base:
            def init_forward_metadata(self,_):self.forward_metadata=metadata
        cls=next(n for n in trees['kda'].body if isinstance(n,ast.ClassDef) and n.name=='KDAAttnBackend')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='init_forward_metadata')
        small=ast.ClassDef(name='ActualKDAInit',bases=[ast.Name(id='Base',ctx=ast.Load())],keywords=[],body=[method],decorator_list=[])
        scope['Base']=Base;exec(compile(ast.fix_missing_locations(ast.Module(body=[small],type_ignores=[])),str(paths['kda']),'exec'),scope)
        kda=scope['ActualKDAInit']();kda.init_forward_metadata(batch)
        self.assertIsNone(kda.forward_metadata.conv_states_mask_indices)
        metadata.has_mamba_track_mask=True;kda.init_forward_metadata(batch)
        self.assertEqual(kda.forward_metadata.conv_states_mask_indices.data,[9])

    def test_old_failure_typed_empty_absent_mixed_offsets_and_no_empty_transfers(self):
        old=load('capture_empty_preserved_v3',PACKAGE/'srt/managers/glm53_layer_input_capture.py')
        self.assertEqual(hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest(),
            '5ce2768cbb00b4d16889e9471f280a51dcdbc0defe51fcacb5b465d8feaaf9ab')
        FAKE.copies=FAKE.cats=0
        with patch.dict(sys.modules,{'torch':FAKE}):
            obj,packet=writer(old)
            with self.assertRaises(AssertionError):obj.append(packet,'kda_cache_metadata',0,{'empty':(Tensor([]),0)},row_axis=None)
            obj,packet=writer(HELPER)
            obj.append(packet,'kda_cache_metadata',0,{'a':(Tensor([7],FAKE.int32),0),
                'empty':(Tensor([],shape=(0,3)),0),'none':(None,0),'b':(Tensor([True],FAKE.bool),0)},row_axis=None)
            obj.append(packet,'kda_cache_metadata',1,{'empty':(Tensor([]),0),'none':(None,0)},row_axis=None)
            obj.append(packet,'kda_cache_metadata',2,{'none':(None,0)},row_axis=None)
            obj.append(packet,'kda_cache_metadata',3,{'last':(Tensor([8],FAKE.int64),0)},row_axis=None)
        rows=[json.loads(line) for line in obj.records.getvalue().splitlines()]
        self.assertEqual([(r['offset'],r['bytes'],r['transfer'],r['blocking_transfer']) for r in rows],
            [(0,5,1,True),(5,0,1,False),(5,0,1,False),(5,8,2,True)])
        self.assertEqual((obj.bytes,obj.transfers,FAKE.copies,FAKE.cats),(13,2,2,2))
        self.assertEqual(obj.raw.getvalue(),struct.pack('<i?q',7,True,8))
        empty=rows[0]['fields'][1];absent=rows[0]['fields'][2]
        self.assertTrue(empty['empty']);self.assertNotIn('absent',empty)
        self.assertTrue(absent['absent']);self.assertNotIn('empty',absent)
        self.assertEqual(empty['sha256'],hashlib.sha256(b'').hexdigest());self.assertTrue(empty['finite'])
        for record in rows:
            raw=obj.raw.getvalue()[record['offset']:record['offset']+record['bytes']];end=0
            for field in record['fields']:
                if field.get('absent'):continue
                self.assertEqual(field['packet_byte_offset'],end)
                value=READER.field_bytes(raw,field,metadata=True);end+=len(value)
            self.assertEqual(end,record['bytes'])
        with self.assertRaises(AssertionError):READER.field_bytes(b'',rows[1]['fields'][0])
        bad=dict(rows[1]['fields'][0],empty=False)
        with self.assertRaises(AssertionError):READER.field_bytes(b'',bad,metadata=True)
        for change in ({'sha256':'0'*64}, {'selected_shape':[1]}, {'original_shape':[1]},
                       {'dtype':'torch.float32'}, {'finite':False}):
            bad=dict(rows[1]['fields'][0],**change)
            with self.assertRaises(AssertionError):READER.field_bytes(b'',bad,metadata=True)

    def test_retained_device_dtype_size_sample_and_transfer_budget_refusals(self):
        with patch.dict(sys.modules,{'torch':FAKE}):
            for tensor in (Tensor([],device='cpu'),Tensor([],dtype='wrong'),Tensor([0]*65),
                           Tensor([],dtype=FAKE.float32),Tensor([],dtype=FAKE.bfloat16)):
                obj,packet=writer(HELPER)
                with self.assertRaises(AssertionError):obj.append(packet,'kda_cache_metadata',0,{'bad':(tensor,0)},row_axis=None)
            obj,packet=writer(HELPER);packet['samples']=[dict(case='x',position=1023,physical_row=0)]
            with self.assertRaises(AssertionError):obj.append(packet,'layer_entry',0,{'hidden':(Tensor([],shape=(1,0)),0)},row_axis=True)
            obj,packet=writer(HELPER);obj.transfers=HELPER.MAX_TRANSFERS
            obj.append(packet,'kda_cache_metadata',0,{'empty':(Tensor([]),0)},row_axis=None)
            self.assertEqual(obj.transfers,HELPER.MAX_TRANSFERS)
            with self.assertRaises(AssertionError):obj.append(packet,'kda_cache_metadata',1,{'x':(Tensor([1]),0)},row_axis=None)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)


if __name__=='__main__':unittest.main()
