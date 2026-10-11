"""Actual-source CPU contracts. Tensor/stream stand-ins do not execute a GPU."""
import ast
from array import array
import copy
import dataclasses
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module


G=load('focused_capture_generator',HERE/'generate.py')
P=load('focused_capture_producer',HERE/'producer.py')
PLAN=json.loads((HERE/'plan.json').read_bytes())


class Tensor:
    """CPU byte storage with CUDA-labelled test metadata, never a CUDA tensor."""
    number=0
    SIZES={'torch.bfloat16':2,'torch.float32':4,'torch.int32':4,'torch.int64':8,'torch.bool':1,'torch.uint8':1}
    def __init__(self,raw,shape,dtype,storage=None,offset=0,stride=None):
        self.shape=tuple(shape);self.dtype=dtype;self.device=N(type='cuda');self._offset=offset
        if storage is None:
            Tensor.number+=1;storage=N(raw=bytearray(raw),base=0x100000000+Tensor.number*0x10000000)
        self._storage=storage
        strides=[];size=1
        for n in reversed(shape):strides.append(size);size*=n
        self._stride=tuple(reversed(strides)) if stride is None else tuple(stride)
    def numel(self):return math.prod(self.shape)
    def element_size(self):return self.SIZES[self.dtype]
    def stride(self):return self._stride
    def data_ptr(self):return self._storage.base+self._offset*self.element_size()
    def storage_offset(self):return self._offset
    def untyped_storage(self):return N(data_ptr=lambda:self._storage.base,nbytes=lambda:len(self._storage.raw))
    def raw(self):
        size=self.numel()*self.element_size();start=self._offset*self.element_size()
        return bytes(self._storage.raw[start:start+size])
    def narrow(self,axis,start,count):
        assert 0<=start and start+count<=self.shape[axis]
        shape=list(self.shape);shape[axis]=count
        return Tensor(b'',shape,self.dtype,self._storage,self._offset+start*self._stride[axis],self._stride)
    def detach(self):return self
    def contiguous(self):return Tensor(self.raw(),self.shape,self.dtype)
    def reshape(self,*shape):
        if shape==(-1,):shape=(self.numel(),)
        assert math.prod(shape)==self.numel()
        return Tensor(b'',shape,self.dtype,self._storage,self._offset)
    def view(self,dtype):return Tensor(self.raw(),(len(self.raw()),),dtype)
    def cpu(self):return self
    def numpy(self):return N(tobytes=lambda:self.raw())


def tensor(shape,dtype='torch.bfloat16',value=0):
    formats={'torch.bfloat16':'<H','torch.float32':'<f','torch.int32':'<i','torch.int64':'<q','torch.bool':'<?'}
    raw=struct.pack(formats[dtype],value)*math.prod(shape)
    return Tensor(raw,shape,dtype)


def vector(values,dtype='torch.int32'):
    return Tensor(b''.join(struct.pack({'torch.int32':'<i','torch.int64':'<q','torch.bool':'<?'}[dtype],v) for v in values),(len(values),),dtype)


TORCH=N(**{name:'torch.'+name for name in ('bfloat16','float32','int32','int64','bool','uint8')},
        cat=lambda chunks:Tensor(b''.join(v.raw() for v in chunks),(sum(v.numel() for v in chunks),),'torch.uint8'),
        cuda=N(is_current_stream_capturing=lambda:False,current_stream=lambda:N(cuda_stream=91)),
        compiler=N(is_compiling=lambda:False))


def spy_writer():
    class Spy:
        def __init__(self,packet):self.rows=[]
        def append(self,case,stage,context,tensors,extra=None):
            result={n:(t.raw(),t.dtype) for n,t in tensors.items()}
            self.rows.append(dict(case=case,stage=stage,context=copy.deepcopy(context),extra=extra,fields=result))
            return result
    return Spy


def actual_function(text,name,namespace):
    node=copy.deepcopy(next(n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.FunctionDef) and n.name==name))
    node.decorator_list=[];node.returns=None
    for arg in (*node.args.posonlyargs,*node.args.args,*node.args.kwonlyargs):arg.annotation=None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<actual-pinned-'+name+'>','exec'),namespace)
    return namespace[name]


class Contracts(unittest.TestCase):
    def setUp(self):P._plan=copy.deepcopy(PLAN);P._writer=None;P._invocation=0;P._tracked_requests={};P.ENABLED=True

    def test_default_off_and_full_source_patch_identity(self):
        original,changed=G.sources()
        for n in original:
            self.assertEqual(G.sha(original[n].encode()),PLAN['original_source_sha256'][n])
            self.assertEqual(ast.dump(G.Strip().visit(ast.parse(changed[n])),include_attributes=False),ast.dump(ast.parse(original[n]),include_attributes=False))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'sglang'
            for n,body in original.items():path=root/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(body)
            result=subprocess.run(['patch','--fuzz=0','-p1','--batch','-i',str(HERE/'capture.patch')],cwd=directory,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertNotIn('offset',result.stdout);self.assertNotIn('fuzz',result.stdout)
            self.assertEqual({n:G.sha((root/n).read_bytes()) for n in changed},PLAN['applied_source_sha256'])
            for n in PLAN['context_source_sha256']:
                path=root/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((G.PACKAGE/n).read_bytes())
            installed=subprocess.run([sys.executable,str(HERE/'installed-cpu.py'),'--package',str(root)],capture_output=True,text=True)
            self.assertEqual(installed.returncode,0,installed.stderr)
            self.assertEqual(json.loads(installed.stdout)['status'],'PASS_INSTALLED_SOURCE_DEFAULT_OFF_CPU_ONLY')
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)
        with patch.dict(os.environ,{},clear=True):disabled=load('focused_disabled',HERE/'producer.py')
        self.assertFalse(disabled.ENABLED);self.assertIsNone(disabled.prepare(None,None,None))
        self.assertNotIn('torch',sys.modules)

    def test_real_parallelstate_and_exact_selected_CPU_request(self):
        module=load('focused_actual_ps',G.PACKAGE/'srt/distributed/parallel_state_wrapper.py')
        ps=module.ParallelState.trivial(tp_size=4,attn_tp_size=4)
        request=load('focused_actual_requests',Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/packed1024-construction-check-v1.py'))
        parser=request.load('focused_request_parser',request.PARSER,request.M.PARSER_SHA)
        row=next(r for r in request.plan()['requests'] if r['label']=='partial-packed1024-cached')
        _,body=request.body(row,'scores','A','0',request.sealed(),parser)
        req=N(rid=body['rid'],origin_input_ids=array('q',body['input_ids']),cache_salt=body['cache_salt'],
              kv=N(req_pool_idx=2,mamba_last_track_seqlen=None),mamba_branching_seqlen=None)
        batch=N(reqs=[req],decoding_reqs=[],spec_algorithm=N(is_none=lambda:True))
        mode=N(is_extend=lambda:True,is_target_verify=lambda:False,is_draft_extend_v2=lambda:False)
        forward=N(forward_mode=mode,spec_info=None,can_run_tbo=False,attn_tp_sequence_sharded=False,
                  extend_prefix_lens_cpu=[1024],extend_seq_lens_cpu=[253],extend_num_tokens=253,input_ids=body['input_ids'][1024:])
        runner=N(ps=ps,model_config=N(hf_text_config=N(mhc=True,hidden_size=4096,num_hidden_layers=45,hc_mult=4),dtype='torch.bfloat16'))
        with patch.object(P,'Writer',spy_writer()):
            packet=P.prepare(batch,forward,runner)
            self.assertEqual(packet['peers'][0]['case'],'partial-packed1024-cached');self.assertEqual(P.target_peers(packet)[0]['extend'],253)
            req.origin_input_ids[0]+=1
            with self.assertRaises(AssertionError):P.prepare(batch,forward,runner)
            req.origin_input_ids[0]-=1;runner.ps=dataclasses.replace(ps,moe_ep_size=2)
            with self.assertRaises(AssertionError):P.prepare(batch,forward,runner)

    def test_actual_declared_field_survives_both_eager_replace_lanes(self):
        original,changed=G.sources();name='srt/model_executor/forward_batch_info.py'
        def fb(text):
            cls=next(n for n in ast.parse(text).body if isinstance(n,ast.ClassDef) and n.name=='ForwardBatch')
            names=[n.target.id for n in cls.body if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name)]
            return dataclasses.make_dataclass('CPUForwardBatch',[(n,object,dataclasses.field(default=None)) for n in names])
        code=(G.PACKAGE/'srt/model_executor/runner/eager_runner.py').read_text()
        registry_code=(G.PACKAGE/'srt/model_executor/cuda_graph_buffer_registry.py').read_text()
        flag=N(get=lambda:True);registry=N(_slots={},fill_from=lambda *a,**k:None)
        extract=actual_function(registry_code,'extract_buffer',{})
        registry.extract_buffer=lambda **kwargs:extract(registry,**kwargs)
        load_batch=actual_function(code,'load_batch',dict(envs=N(SGLANG_EAGER_INPUT_NO_COPY=flag),replace=dataclasses.replace))
        runner=N(_eager_registry=registry);packet=object()
        for text,expected in ((original[name],False),(changed[name],True)):
            batch=fb(text)();batch.batch_size=1;batch.input_ids=N(shape=(253,));batch.glm53_kda_cache_boundary=packet
            for no_copy in (True,False):
                flag.get=lambda:no_copy
                result=load_batch(runner,batch)
                self.assertEqual(getattr(result,'glm53_kda_cache_boundary',None) is packet,expected)

    def test_actual_deferred_copy_hook_before_index_clear(self):
        _,sources=G.sources();copy_events=[]
        class Hybrid:pass
        pool=Hybrid();pool.mamba_ckpt_pool=None
        pool.translate_mamba_indices=lambda x:x
        pool.copy_mamba_state=lambda src,dst:copy_events.append(('copy',src,dst))
        forward=N(forward_mode=N(is_extend=lambda:True,is_target_verify=lambda:False,is_draft_extend_v2=lambda:False),
                  mamba_clear_indices=None,mamba_cow_src_indices=[7],mamba_cow_dst_indices=[3])
        probe=N(ENABLED=True,restored=lambda fb,p:copy_events.append(('restored',list(fb.mamba_cow_src_indices),list(fb.mamba_cow_dst_indices))))
        fn=actual_function(sources['srt/model_executor/model_runner.py'],'_maybe_execute_deferred_mamba_cow_and_clear',
                           dict(HybridReqToTokenPool=Hybrid,_glm53_boundary=probe))
        fn(N(req_to_token_pool=pool,is_draft_worker=False),forward)
        self.assertEqual(copy_events,[('copy',[7],[3]),('restored',[7],[3])])
        self.assertIsNone(forward.mamba_cow_src_indices);self.assertIsNone(forward.mamba_cow_dst_indices)
        class BeforeConv(Exception):pass
        class Prefix:
            def __gt__(self,other):return [True]
        events=[]
        cache=N(conv=[N(transpose=lambda *axes:'ACTUAL_CONV_VIEW')],temporal='ACTUAL_FP32_POOL')
        pool=N(mamba2_layer_cache=lambda layer:cache)
        metadata=N(query_start_loc='GPU_STARTS',mamba_cache_indices='GPU_SLOTS',has_mamba_track_mask=True)
        def before(layer,fb,fm,p):
            self.assertIs(fm,metadata);self.assertIs(p,pool);events.append('initial');raise BeforeConv()
        extend=actual_function(sources['srt/layers/attention/linear/kda_backend.py'],'forward_extend',
            dict(_glm53_capture=N(ENABLED=False),_glm53_boundary=N(ENABLED=True,initial=before),
                 _GLM53_KDA_NOSYNC='1',causal_conv1d_fn=lambda *a,**k:events.append('conv')))
        forward=N(forward_mode=N(is_target_verify=lambda:False),extend_prefix_lens=Prefix(),extend_seq_lens_cpu=[253])
        with self.assertRaises(BeforeConv):
            extend(N(forward_metadata=metadata,req_to_token_pool=pool),N(layer_id=0),forward,N(shape=(253,6144)),None,None)
        self.assertEqual(events,['initial'])

    def test_frozen_byte_packet_addresses_before_mutation_and_hard_limits(self):
        writer=object.__new__(P.Writer);writer.rank=0;writer.plan=PLAN;writer.bytes=writer.transfers=0
        writer.seen=set();writer.nonfinite=0;writer.complete=False;writer.raw=io.BytesIO();writer.records=io.StringIO()
        value=tensor((1,16,128,128),'torch.float32',1.0)
        with patch.dict(sys.modules,{'torch':TORCH}):
            writer.append('partial-fresh-a','initial',{'test':'CPU_FAKE_ONLY'},{'state':value})
            saved=writer.raw.getvalue();value._storage.raw[:4]=struct.pack('<f',2.0)
            self.assertEqual(saved[:4],struct.pack('<f',1.0));self.assertNotEqual(saved[:4],value.raw()[:4])
            record=json.loads(writer.records.getvalue());field=record['fields'][0]
            self.assertEqual(field['data_ptr'],field['storage_base']+field['storage_offset_bytes'])
            self.assertEqual(field['addressed_span_bytes'],1048576);self.assertTrue(field['finite'])
            with self.assertRaises(AssertionError):writer.append('partial-fresh-a','initial',{}, {'state':value})
            writer.bytes=P.MAX_BYTES
            with self.assertRaises(AssertionError):writer.append('partial-aligned-cached','initial',{}, {'state':value})

    def test_tracked_invocation_retained_and_actual_donation_hook_precedes_ownership(self):
        Spy=spy_writer();P._writer=Spy({})
        case=next(c for c in PLAN['cases'] if c['label']=='partial-aligned-seed1024')
        peer=dict(case=case['label'],rid_sha256=case['rid_sha256'],origin_input_ids_sha256=case['origin_input_ids_sha256'],
                  origin_tokens=case['origin_tokens'],cache_salt_sha256=case['cache_salt_sha256'],prefix=0,extend=1024,
                  peer=0,row_start=0,req_slot=2,raw_checkpoint_depth=1024,branching_depth=None)
        packet=dict(plan=PLAN,rank=0,invocation=9,peers=[peer],logical_tokens=1024,physical_tokens=1024,mode='EXTEND')
        state=N(temporal=tensor((8,16,128,128),'torch.float32'),conv=[tensor((8,3,6144))])
        pool=N(mamba_ckpt_pool=None,mamba_v2p_table=None,mamba2_layer_cache=lambda layer:state,
               get_mamba_ping_pong_keep_idx=lambda req:0,translate_mamba_indices=lambda ids:ids)
        forward=N(glm53_kda_cache_boundary=packet,mamba_track_indices=vector([3]),mamba_track_mask=vector([True],'torch.bool'))
        P.tracked(0,forward,pool);peer['extend']=999;packet['invocation']=10
        self.assertEqual(P._tracked_requests[case['rid_sha256']]['extend'],1024)
        self.assertEqual(P._tracked_requests[case['rid_sha256']]['invocation'],9)
        request=load('focused_donation_requests',Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/packed1024-construction-check-v1.py'))
        parser=request.load('focused_donation_parser',request.PARSER,request.M.PARSER_SHA)
        row=next(r for r in request.plan()['requests'] if r['label']==case['label'])
        _,body=request.body(row,'scores','A','0',request.sealed(),parser)
        # Only the tiny ping-pong indexing surface is modeled; the actual
        # prepare_for_caching_req body selects it and calls the real producer.
        slot=vector([3]);slot.unsqueeze=lambda axis:slot;slot.clone=lambda:slot
        req=N(rid=body['rid'],origin_input_ids=array('q',body['input_ids']),cache_salt=body['cache_salt'],
              kv=N(mamba_last_track_seqlen=1024,mamba_ping_pong_track_buffer=[slot],mamba_pool_idx=slot))
        component=N(cache=N(enable_mamba_extra_buffer=True,req_to_token_pool=pool),int8_ckpt_pool=None)
        _,sources=G.sources();fn=actual_function(sources['srt/mem_cache/unified_cache/components/mamba.py'],
            'prepare_for_caching_req',dict(_glm53_boundary=P,glm53_cache_depth_diagnostic=N(ENABLED=False)))
        insert=N(mamba_value=None);self.assertEqual(fn(component,req,insert,1024,True),1024)
        self.assertIs(insert.mamba_value,slot)
        self.assertEqual([r['stage'] for r in P._writer.rows],['track_indices','tracked','donor_indices','donor'])
        self.assertEqual(P._writer.rows[-1]['context']['invocation'],9)
        self.assertEqual(P._writer.rows[-1]['extra']['slot'],3)
        bad=copy.copy(req);bad.kv=copy.copy(req.kv);bad.kv.mamba_ping_pong_track_buffer=[vector([4])]
        with self.assertRaises(AssertionError):P.donor(component,bad,1024,True,1024)


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        receipt=dict(schema='GLM53_KDA_CACHE_BOUNDARY_SOURCE_CPU_V1',status='PASS_SOURCE_CPU_CONTRACTS_ONLY',groups=result.testsRun,
                     plan_sha256=G.sha((HERE/'plan.json').read_bytes()),patch_sha256=G.sha((HERE/'capture.patch').read_bytes()),
                     source_pins={p.name:G.sha(p.read_bytes()) for p in (HERE/'producer.py',HERE/'generate.py',HERE/'test.py',HERE/'installed-cpu.py')},
                     installed_gate_copied_source_files=26,
                     actual_gpu_or_model=False,native_library_imported=False,
                     tensor_checks='Explicit CPU byte-storage/stream stand-ins; no actual device execution or numerical equivalence.')
        (HERE/'cpu.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
