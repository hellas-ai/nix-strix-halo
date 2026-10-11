#!/usr/bin/env python3
"""CPU protocol and corruption controls using the actual pinned producer Writer."""
import argparse
import contextlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest import mock

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('kda_boundary_reader_cpu',HERE/'read.py')
R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)
PRODUCER_SHA='8a8ee1e95c85b89e948a30508b4918e1e4e87382c9b273364ba9a643eccfb91a'
PRODUCER=None
PACKED_PRODUCER=None
PACKED_PRODUCER_SHA=None


class ByteTensor:
    """Frozen CPU bytes; numeric device addresses are protocol fixtures only."""
    def __init__(self,raw,dtype,shape,*,base=0x100000000,offset=0,storage=None):
        self.raw=bytes(raw);self.dtype=dtype;self.shape=tuple(shape);self.device=NS(type='cuda')
        self.base,self.offset=base,offset;self.storage=storage or len(self.raw)
    def stride(self):
        result=[];current=1
        for dimension in reversed(self.shape):result.append(current);current*=dimension
        return tuple(reversed(result))
    def numel(self):return math.prod(self.shape)
    def element_size(self):return R.SIZES.get(self.dtype,1)
    def untyped_storage(self):return NS(data_ptr=lambda:self.base,nbytes=lambda:self.storage)
    def data_ptr(self):return self.base+self.offset
    def storage_offset(self):return self.offset//self.element_size()
    def detach(self):return self
    def contiguous(self):return self
    def reshape(self,*shape):return ByteTensor(self.raw,self.dtype,(self.numel(),))
    def view(self,dtype):return ByteTensor(self.raw,dtype,(len(self.raw),))
    def cpu(self):return self
    def numpy(self):return NS(tobytes=lambda:self.raw)


def tensor(shape,dtype='torch.bfloat16',*,raw=None,base=0x200000000,offset=0,storage=None):
    raw=bytes(math.prod(shape)*R.SIZES[dtype]) if raw is None else raw
    return ByteTensor(raw,dtype,shape,base=base,offset=offset,storage=storage)


def index_tensor(values,dtype='torch.int64'):
    fmt={'torch.int64':'q','torch.int32':'i','torch.bool':'?'}[dtype]
    return tensor((len(values),),dtype,raw=struct.pack('<'+fmt*len(values),*values))


def state(slot):
    return {'state':tensor((1,16,128,128),'torch.float32',base=0x300000000,offset=slot*1048576,storage=16*1048576),
            'history':tensor((1,3,6144),base=0x400000000,offset=slot*36864,storage=16*36864)}


def peer(plan,name,prefix,length,*,slot=100):
    c=next(c for c in plan['cases'] if c['label']==name)
    return {k:c[k] for k in ('rid_sha256','origin_input_ids_sha256','origin_tokens','cache_salt_sha256')}|dict(
        case=name,prefix=prefix,extend=length,peer=0,row_start=0,req_slot=slot,
        raw_checkpoint_depth=1024 if prefix<1024 else None,branching_depth=1024 if prefix==1024 else None)


def context(plan,name,invocation,prefix,length):
    p=peer(plan,name,prefix,length)
    peers=[p]
    if prefix==1024:
        peers.append(dict(rid_sha256=R.sha(b'UNMARKED'),origin_input_ids_sha256=R.digest([3]*17),origin_tokens=17,
            cache_salt_sha256=None,case=None,prefix=0,extend=17,peer=1,row_start=253,req_slot=200,
            raw_checkpoint_depth=None,branching_depth=None))
    total=sum(p['extend'] for p in peers)
    return dict(plan=None,rank=0,invocation=invocation,mode='EXTEND',peers=peers,logical_tokens=total,physical_tokens=total)


def make_plan(package,root):
    suffix=list(range(253));prefix=[7]*1024;ids=prefix+suffix
    cases=[]
    for name in R.CASES:
        seed={'partial-cached-branch':'partial-seed','partial-aligned-cached':'partial-aligned-seed1024',
              'partial-packed1024-cached':'partial-packed1024-seed'}.get(name,name)
        tokens=ids if name in R.TARGETS else (prefix+[8]*576 if name=='partial-seed' else prefix)
        cases.append(dict(label=name,role='target' if name in R.TARGETS else 'seed',donor=name in R.DONORS,
            rid_sha256=R.sha(name.encode()),origin_input_ids_sha256=R.digest(tokens),origin_tokens=len(tokens),
            cache_salt_sha256=R.sha(seed.encode())))
    config=package/'config.json';config.write_text('{}')
    context_source=package/'context.py';context_source.write_text('CPU_PROTOCOL_ONLY=True\n')
    return dict(schema='GLM53_KDA_CACHE_BOUNDARY_PLAN_V1',cases=cases,capture_root=str(root),
        max_payload_bytes=R.MAX_BYTES,max_packet_bytes=R.MAX_PACKET,max_blocking_D2H=64,
        budgets=dict(required_positive_packets=27,expected_total_blocking_packets=42,
                     fixed_positive_payload_bytes=R.POSITIVE_BYTES,index_metadata_upper_bytes=65536),
        suffix_semantic_range=[1024,1277],suffix_input_ids_sha256=R.digest(suffix),semantic_prefix1024_sha256=R.digest(prefix),
        model_config_path=str(config),model_config_sha256=R.file_sha(config),
        applied_source_sha256={'srt/managers/glm53_kda_cache_boundary.py':PRODUCER_SHA},
        context_source_sha256={'context.py':R.file_sha(context_source)})


def refresh_fetch(directory):
    records=json.loads((directory/'fetch.json').read_bytes()) if (directory/'fetch.json').exists() else dict(
        rank=0,source_stable_during_copy=True,files={},
        scope='Bounded file snapshot; producer PID identity is not attested by file contents.')
    for name in ('samples.bin','samples.jsonl'):
        path=directory/name;records['files'][name]=dict(bytes=path.stat().st_size,sha256=R.file_sha(path),
                                                      source_identity=[1,123+len(name),path.stat().st_size,10])
    (directory/'fetch.json').write_text(json.dumps(records))


def generate(root):
    package=root/'sglang';module_path=package/'srt/managers/glm53_kda_cache_boundary.py';module_path.parent.mkdir(parents=True)
    shutil.copyfile(PRODUCER,module_path);capture=root/'capture';capture.mkdir();plan=make_plan(package,capture)
    spec=importlib.util.spec_from_file_location('actual_cpu_boundary_producer',module_path)
    P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
    fake=NS(**{n:'torch.'+n for n in ('bfloat16','float32','int32','int64','bool','uint8')})
    fake.cuda=NS(is_current_stream_capturing=lambda:False,current_stream=lambda:NS(cuda_stream=0))
    fake.compiler=NS(is_compiling=lambda:False)
    fake.cat=lambda chunks:ByteTensor(b''.join(c.raw for c in chunks),'torch.uint8',(sum(c.numel() for c in chunks),))
    writer=P.Writer(dict(rank=0,plan=plan));invocation=0
    try:
        with mock.patch.dict(sys.modules,{'torch':fake}):
            for slot,name in enumerate(R.DONORS):
                invocation+=1;pfx=576 if name=='partial-seed' else 0
                ctx=context(plan,name,invocation,pfx,1024)
                writer.append(name,'track_indices',ctx,dict(indices=index_tensor([slot]),mask=index_tensor([True],'torch.bool')))
                writer.append(name,'tracked',ctx,state(slot),extra=dict(slot=slot,depth=1024,boundary='after_forward_track_copy_before_return'))
                donor=dict(ctx['peers'][0],invocation=invocation,tracked_slot=slot,finished=False,raw_depth=1024,effective_depth=1024,key_floor=1024,keep_index=0)
                writer.append(name,'donor_indices',donor,dict(slot=index_tensor([slot])))
                writer.append(name,'donor',donor,state(slot),extra=dict(slot=slot,depth=1024))
            for i,name in enumerate(R.TARGETS):
                invocation+=1;slot=8+i;ctx=context(plan,name,invocation,1024,253)
                if name!='partial-fresh-a':
                    src={'partial-aligned-cached':2,'partial-cached-branch':1,'partial-packed1024-cached':3}[name]
                    writer.append(name,'restore_indices',ctx,dict(src=index_tensor([src]),dst=index_tensor([slot]),addressed=index_tensor([slot,15])))
                    writer.append(name,'restored',ctx,{**{'source_'+n:t for n,t in state(src).items()},**{'restored_'+n:t for n,t in state(slot).items()}},
                                  extra=dict(source_slot=src,restored_slot=slot,prefix=1024))
                projection={n:tensor((253,width)) for n,width in (('qkv',6144),('beta',16),('forget',2048),('norm_gate',2048))}
                projection.update(input_ids=index_tensor(list(range(253))),positions=index_tensor(list(range(1024,1277))))
                writer.append(name,'projection',ctx,projection)
                writer.append(name,'initial_indices',ctx,dict(query_start_loc=index_tensor([0,253,270],'torch.int32'),mamba_cache_indices=index_tensor([slot,15])),
                              extra={'absent_or_empty':{n:'absent' for n in R.INDEX_NAMES if n not in ('query_start_loc','mamba_cache_indices')}})
                writer.append(name,'initial',ctx,state(slot),extra=dict(slot=slot,raw_depth=None,prefix=1024))
                writer.append(name,'conv_output',ctx,dict(conv_output=tensor((253,6144))))
                writer.append(name,'core',ctx,dict(core=tensor((1,253,16,128))))
    finally:writer.raw.close();writer.records.close()
    directory=capture/'rank-0';refresh_fetch(directory)
    records=[json.loads(line) for line in (directory/'samples.jsonl').read_text().splitlines()]
    return directory,plan,records[0]['producer_identity']


@contextlib.contextmanager
def modified(original,operation):
    with tempfile.TemporaryDirectory() as root:
        destination=Path(root)/'rank-0';shutil.copytree(original,destination)
        records=[json.loads(line) for line in (destination/'samples.jsonl').read_text().splitlines()]
        operation(records,destination)
        (destination/'samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records));refresh_fetch(destination)
        yield destination


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if PRODUCER is None or R.file_sha(PRODUCER)!=PRODUCER_SHA:raise ValueError('PINNED_PRODUCER_REQUIRED')
        cls.temporary=tempfile.TemporaryDirectory();cls.directory,cls.plan,cls.identity=generate(Path(cls.temporary.name))
    @classmethod
    def tearDownClass(cls):cls.temporary.cleanup()
    def read(self,path):return R.read_rank(path,self.plan,0,self.identity)
    def test_actual_writer_complete_packet_and_all_comparison_closure(self):
        data=self.read(self.directory);report=R.analyze_rank(data,self.plan)
        self.assertEqual(data['summary']['positive_payload_bytes'],56892864)
        self.assertEqual(data['summary']['packet_count'],42)
        self.assertEqual(report['lifecycle_join_count'],26);self.assertTrue(report['lifecycle_joins_exact'])
        self.assertEqual(len(report['all_pairwise_target_boundary_comparisons']),24)
        self.assertEqual(sum(len(c['fields']) for c in report['all_pairwise_target_boundary_comparisons']),60)
        self.assertEqual(len(report['all_pairwise_donor_comparisons']),6)
        self.assertTrue(any(p['case'] is None for v in report['observed_invocations'] for p in v['context']['peers']))
    def test_missing_complete_duplicate_or_rebound_producer_refused(self):
        for mutate in (lambda r,d:r.pop(),lambda r,d:r.insert(2,r[1])):
            with modified(self.directory,mutate) as path:
                with self.assertRaisesRegex(ValueError,'EXACT_RECORD_COUNT'):self.read(path)
        different=dict(self.identity,birth=self.identity['birth']+1)
        with self.assertRaisesRegex(ValueError,'INDEPENDENT_PRODUCER_SOURCE_BINDING'):
            R.read_rank(self.directory,self.plan,0,different)
    def test_wrong_invocation_and_unmarked_peer_and_finite_claim_refused(self):
        def donor(r,d):next(p for p in r if p.get('stage')=='donor')['context']['invocation']+=100
        def unmarked(r,d):
            p=next(p for p in r if p.get('stage')=='initial');p['context']['peers'][1]['origin_input_ids_sha256']='a'*64
        def finite(r,d):next(p for p in r if p.get('stage')=='tracked')['fields'][0]['finite']=False
        def index(r,d):
            record=next(p for p in r if p.get('stage')=='donor_indices');field=record['fields'][0]
            rawpath=d/'samples.bin';raw=bytearray(rawpath.read_bytes());start=record['offset']+field['offset']
            struct.pack_into('<q',raw,start,4);rawpath.write_bytes(raw)
            field['sha256']=R.sha(raw[start:start+field['bytes']])
            record['sha256']=R.sha(raw[record['offset']:record['offset']+record['bytes']])
        for mutation,code in ((donor,'DONOR_METADATA_CONTEXT_JOIN'),(unmarked,'COMPLETE_INVOCATION_CONTEXT_AND_STREAM_JOIN'),
                              (finite,'FINITE_FLAG_RECOMPUTATION'),(index,'DONOR_ADDRESSED_SLOT')):
            with modified(self.directory,mutation) as path:
                with self.assertRaisesRegex(ValueError,code):self.read(path)
    def test_matching_slots_do_not_imply_matching_addresses_or_state_values(self):
        def address(r,d):
            f=next(p for p in r if p.get('stage')=='donor')['fields'][0];f['data_ptr']+=4;f['storage_offset_bytes']+=4
        with modified(self.directory,address) as path:
            result=R.analyze_rank(self.read(path),self.plan)
            bad=[j for j in result['lifecycle_joins'] if not j['required_join_exact']]
            self.assertTrue(bad);self.assertTrue(all(j['difference']['bits_exact'] for j in bad))
            self.assertFalse(result['lifecycle_joins_exact']);self.assertEqual(len(result['all_pairwise_target_boundary_comparisons']),24)
        def nan(r,d):
            record=next(p for p in r if p.get('stage')=='donor');f=record['fields'][0]
            rawpath=d/'samples.bin';raw=bytearray(rawpath.read_bytes());start=record['offset']+f['offset']
            struct.pack_into('<I',raw,start,0x7fc00001);rawpath.write_bytes(raw)
            f['sha256']=R.sha(raw[start:start+f['bytes']]);f['finite']=False
            record['sha256']=R.sha(raw[record['offset']:record['offset']+record['bytes']]);r[-1]['nonfinite_fields']+=1
        with modified(self.directory,nan) as path:
            data=self.read(path);result=R.analyze_rank(data,self.plan)
            self.assertEqual(data['summary']['nonfinite_fields'],1);self.assertFalse(result['lifecycle_joins_exact'])
            bad=next(j for j in result['lifecycle_joins'] if not j['required_join_exact'])
            self.assertTrue(bad['address_equal']);self.assertEqual(bad['difference']['counts']['candidate_nan'],1)
    def test_special_values_and_signed_zero_are_retained_without_nan_json(self):
        def f(words):return {'raw':struct.pack('<'+'I'*len(words),*words),'meta':dict(dtype='torch.float32',shape=[len(words)])}
        result=R.difference(f([0x7fc00001,0x80000000,0x7f800000,0x3f800000]),f([0xffc00002,0,0,0x40000000]))
        self.assertEqual(result['counts']['bits_differing'],4)
        self.assertEqual(result['counts']['nan_payload_or_sign_differing'],1)
        self.assertEqual(result['counts']['signed_zero_bits_differing'],1)
        self.assertEqual(result['counts']['finite_pairs'],2)
        self.assertEqual(result['finite_max_abs_delta'],1)
        json.dumps(result,allow_nan=False)
    def test_default_unbound_and_output_guards(self):
        with mock.patch.object(sys,'argv',['reader']),mock.patch.object(R,'assess',side_effect=AssertionError('UNEXPECTED_DATA_READ')):
            with contextlib.redirect_stdout(__import__('io').StringIO()):R.main()
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'out.json';R.write_fresh(path,{},(HERE,))
            with self.assertRaisesRegex(ValueError,'FRESH_UNPROTECTED_OUTPUT_REQUIRED'):R.write_fresh(path,{},(HERE,))
            with self.assertRaisesRegex(ValueError,'FRESH_UNPROTECTED_OUTPUT_REQUIRED'):R.write_fresh(HERE/'fresh-reader-negative.json',{},(HERE,))
            link=Path(root)/'link';link.symlink_to(path)
            with self.assertRaisesRegex(ValueError,'PATH_SYMLINK_OR_TRAVERSAL'):R.write_fresh(link,{},(HERE,))
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)


def make_packed_plan(package,root):
    ids=[7]*3072+list(range(100,897));cases=[]
    for phase,ranges in (('A',[[3072,3328],[3328,3869]]),('B',[[3072,3869]])):
        cases.append(dict(label='forced-'+phase,phase=phase,rid_sha256=R.sha(('RID-'+phase).encode()),
            origin_input_ids_sha256=R.digest(ids),origin_tokens=3869,cache_salt_sha256=None,ranges=ranges))
    config=package/'config.json';config.write_text('{}')
    source=package/'context.py';source.write_text('CPU_PACKED_PROTOCOL_ONLY=True\n')
    plan=dict(schema=R.PACKED_PLAN,mode='packed_range',cases=cases,capture_root=str(root),
        max_payload_bytes=R.PACKED_LIMITS[0],max_packet_bytes=R.PACKED_LIMITS[1],max_blocking_D2H=32,
        max_forward_tokens=1024,max_peers=4,suffix_semantic_range=[3072,3869],suffix_input_ids_sha256=R.digest(ids[3072:]),
        range_input_ids_sha256={str(a)+':'+str(b):R.digest(ids[a:b]) for a,b in ((3072,3328),(3328,3869),(3072,3869))},
        model_config_path=str(config),model_config_sha256=R.file_sha(config),
        applied_source_sha256={'srt/managers/glm53_kda_cache_boundary.py':PACKED_PRODUCER_SHA},
        context_source_sha256={'context.py':R.file_sha(source)})
    bindings={}
    for phase,range_,invocation,selected in (('A',[3072,3328],1,1),('A',[3328,3869],2,2),('B',[3072,3869],3,0)):
        ctx,*_=packed_context(plan,phase,range_,invocation,selected)
        for peer in ctx['peers']:
            bound=bindings.setdefault(peer['rid_sha256'],dict(phase=phase,
                **{n:peer[n] for n in ('origin_input_ids_sha256','origin_tokens','cache_salt_sha256')},range_input_ids_sha256={}))
            bound['range_input_ids_sha256'][':'.join(map(str,peer['range']))]=peer['chunk_input_ids_sha256']
    plan['peer_bindings']=bindings;return plan


def packed_context(plan,phase,range_,invocation,selected_index):
    c=next(c for c in plan['cases'] if c['phase']==phase);length=range_[1]-range_[0]
    sizes=[(1024-length)//3]*3;sizes[-1]+=1024-length-sum(sizes)
    peers=[];ids=[];positions=[];slots=[];start=0;foreign=0
    for i in range(4):
        if i==selected_index:
            chunk=list(range(100+range_[0]-3072,100+range_[1]-3072));pfx=range_[0];slot=3 if phase=='A' else 7
            p={n:c[n] for n in ('rid_sha256','origin_input_ids_sha256','origin_tokens','cache_salt_sha256')}
            p.update(case=c['label'],req_slot=100 if phase=='A' else 200,raw_checkpoint_depth=3072,branching_depth=None)
        else:
            n=sizes[foreign];pfx=(0 if foreign==0 else 100)+(256 if invocation==2 else 0);slot=8+foreign
            chunk=[20+foreign]*n
            p=dict(rid_sha256=R.sha(('unselected-'+phase+'-'+str(foreign)).encode()),origin_input_ids_sha256=R.digest([20+foreign]*2000),
                origin_tokens=2000,cache_salt_sha256=None,case=None,req_slot=300+foreign,raw_checkpoint_depth=None,branching_depth=None)
            foreign+=1
        p.update(prefix=pfx,extend=len(chunk),peer=i,row_start=start,range=[pfx,pfx+len(chunk)],chunk_input_ids_sha256=R.digest(chunk))
        peers.append(p);ids.extend(chunk);positions.extend(range(pfx,pfx+len(chunk)));slots.append(slot);start+=len(chunk)
    return dict(plan=None,rank=0,invocation=invocation,mode='EXTEND',peers=peers,logical_tokens=1024,
                physical_tokens=1088,selection=dict(case=c['label'],range=range_)),ids,positions,slots


def marked_state(slot,marker):
    result=state(slot)
    result['state'].raw=struct.pack('<f',float(marker))+result['state'].raw[4:]
    result['history'].raw=struct.pack('<H',0x3f80 if marker else 0)+result['history'].raw[2:]
    return result


def generate_packed(root,*,peer_order=None,slot_bias=0,stream_handle=9):
    package=root/'sglang';module=package/'srt/managers/glm53_kda_cache_boundary.py';module.parent.mkdir(parents=True)
    shutil.copyfile(PACKED_PRODUCER,module);capture=root/'capture';capture.mkdir();plan=make_packed_plan(package,capture)
    spec=importlib.util.spec_from_file_location('actual_cpu_packed_producer',module)
    P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P);P.validate_packed_plan(plan)
    fake=NS(**{n:'torch.'+n for n in ('bfloat16','float32','int32','int64','bool','uint8')})
    fake.cuda=NS(is_current_stream_capturing=lambda:False,current_stream=lambda:NS(cuda_stream=stream_handle))
    fake.compiler=NS(is_compiling=lambda:False)
    fake.cat=lambda chunks:ByteTensor(b''.join(c.raw for c in chunks),'torch.uint8',(sum(c.numel() for c in chunks),))
    writer=P.Writer(dict(rank=0,plan=plan))
    try:
        with mock.patch.dict(sys.modules,{'torch':fake}):
            for phase,range_,invocation,selected in (('A',[3072,3328],1,1),('A',[3328,3869],2,2),('B',[3072,3869],3,0)):
                ctx,ids,positions,slots=packed_context(plan,phase,range_,invocation,selected);name=ctx['selection']['case']
                slots=[slot+slot_bias for slot in slots]
                for peer in ctx['peers']:peer['req_slot']+=slot_bias
                if peer_order is not None:
                    old=ctx['peers'];ids=[v for i in peer_order for v in ids[old[i]['row_start']:old[i]['row_start']+old[i]['extend']]]
                    positions=[v for i in peer_order for v in positions[old[i]['row_start']:old[i]['row_start']+old[i]['extend']]]
                    slots=[slots[i] for i in peer_order];ctx['peers']=[old[i] for i in peer_order];start=0
                    for i,peer in enumerate(ctx['peers']):
                        peer['peer']=i;peer['row_start']=start;start+=peer['extend']
                    selected=next(p['peer'] for p in ctx['peers'] if p['case']==name)
                operands={}
                for field,width in (('qkv',6144),('beta',16),('forget',2048)):
                    # Distinct foreign rows make a wrong target-row selection observable.
                    raw=b''.join(struct.pack('<H',0x3f00+(v%32))*width for v in ids)
                    operands[field]=tensor((1024,width),raw=raw)
                operands.update(input_ids=index_tensor(ids),positions=index_tensor(positions))
                writer.append(name,'projection',ctx,operands)
                starts=[p['row_start'] for p in ctx['peers']]+[1024]
                indexes=dict(query_start_loc=index_tensor(starts,'torch.int32'),mamba_cache_indices=index_tensor(slots),
                             has_initial_state=index_tensor([p['prefix']>0 for p in ctx['peers']],'torch.bool'))
                absent={n:'absent' for n in (*R.INDEX_NAMES,'has_initial_state') if n not in indexes}
                writer.append(name,'initial_indices',ctx,indexes,extra=dict(absent_or_empty=absent))
                for stage in ('initial','conv_output','core','final'):
                    if stage in ('initial','final'):
                        fields={}
                        marker=1 if stage=='final' or invocation==2 else 0
                        for i,slot in enumerate(slots):
                            fields.update({n+'_'+str(i):t for n,t in marked_state(slot,marker if i==selected else 0).items()})
                        writer.append(name,stage,ctx,fields,extra=dict(slots=slots,ranges=[p['range'] for p in ctx['peers']]))
                    else:
                        width=6144 if stage=='conv_output' else 2048
                        raw=b''.join(struct.pack('<H',0x3e00+(v%32))*width for v in ids)
                        shape=(1024,6144) if stage=='conv_output' else (1,1024,16,128)
                        writer.append(name,stage,ctx,{stage:tensor(shape,raw=raw)})
    finally:writer.raw.close();writer.records.close()
    directory=capture/'rank-0';refresh_fetch(directory)
    records=[json.loads(line) for line in (directory/'samples.jsonl').read_text().splitlines()]
    return directory,plan,records[0]['producer_identity']


class PackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if PACKED_PRODUCER is None and PACKED_PRODUCER_SHA is None:raise unittest.SkipTest('Packed producer not supplied')
        if PACKED_PRODUCER is None or not R.hex64(PACKED_PRODUCER_SHA) or R.file_sha(PACKED_PRODUCER)!=PACKED_PRODUCER_SHA:
            raise ValueError('PINNED_PACKED_PRODUCER_REQUIRED')
        cls.temporary=tempfile.TemporaryDirectory();cls.directory,cls.plan,cls.identity=generate_packed(Path(cls.temporary.name))
    @classmethod
    def tearDownClass(cls):cls.temporary.cleanup()
    def read(self,path):return R.read_rank(path,self.plan,0,self.identity)
    def test_actual_packed_writer_complete_and_semantic_row_selection(self):
        data=self.read(self.directory);result=R.analyze_rank(data,self.plan)
        self.assertEqual(data['summary']['packet_count'],18);self.assertEqual(data['summary']['record_count'],20)
        self.assertEqual(data['summary']['positive_payload_bytes'],126861312)
        self.assertGreater(data['summary']['payload_bytes'],64*1024**2);self.assertLess(data['summary']['payload_bytes'],128*1024**2)
        self.assertTrue(result['required_state_chain_joins_exact']);self.assertEqual(result['state_chain_join_count'],2)
        self.assertEqual(len(result['all_peer_initial_final_address_checks_and_updates']),24)
        for row in result['selected_split_versus_whole_semantic_comparisons']:
            self.assertTrue(all(d['bits_exact'] for d in row['fields'].values()))
        self.assertEqual([v['context']['peers'][i]['row_start'] for v,i in zip(result['observed_invocations'],(1,2,0))],[256,322,0])
        self.assertNotIn('torch',sys.modules);self.assertNotIn('triton',sys.modules)
    def test_packed_missing_duplicate_source_identity_and_budget_refused(self):
        for mutate in (lambda r,d:r.pop(),lambda r,d:r.insert(2,r[1])):
            with modified(self.directory,mutate) as path:
                with self.assertRaisesRegex(ValueError,'EXACT_RECORD_COUNT'):self.read(path)
        with self.assertRaisesRegex(ValueError,'INDEPENDENT_PRODUCER_SOURCE_BINDING'):
            R.read_rank(self.directory,self.plan,0,dict(self.identity,birth=self.identity['birth']+1))
        for key,value in (('max_payload_bytes',64*1024**2),('max_packet_bytes',21*1024**2),('max_blocking_D2H',64)):
            with self.assertRaisesRegex(ValueError,'PACKED_PLAN_BUDGETS'):R.validate_packed_plan(dict(self.plan,**{key:value}))
    def test_packed_semantic_gpu_indices_and_invocation_corruption_refused(self):
        def positions(records,directory):
            record=next(p for p in records if p.get('stage')=='projection')
            field=next(f for f in record['fields'] if f['name']=='positions');rewrite_word(records,directory,record,field,'q',1)
        def slot(records,directory):
            record=next(p for p in records if p.get('stage')=='initial_indices')
            field=next(f for f in record['fields'] if f['name']=='mamba_cache_indices');rewrite_word(records,directory,record,field,'q',15)
        def unknown(records,directory):next(p for p in records if p.get('stage')=='projection')['context']['peers'][0]['rid_sha256']='a'*64
        def phase(records,directory):
            peer=next(p for p in records if p.get('stage')=='projection')['context']['peers'][0]
            peer['rid_sha256']=R.sha(b'unselected-B-0')
        def range_(records,directory):
            peer=next(p for p in records if p.get('stage')=='projection')['context']['peers'][0]
            peer['prefix']+=1;peer['range']=[v+1 for v in peer['range']]
        def invocation(records,directory):next(p for p in records if p.get('stage')=='final')['invocation']+=1
        def finite(records,directory):next(p for p in records if p.get('stage')=='initial')['fields'][0]['finite']=False
        for mutation,code in ((positions,'ALL_PACKED_PEER_TOKEN_POSITION_HASHES'),(slot,'ALL_ADDRESSED_STATE_SLOT_RANGE_JOIN'),
                              (invocation,'PACKED_INVOCATION_KEY_JOIN'),(finite,'FINITE_FLAG_RECOMPUTATION'),
                              (unknown,'PACKED_INDEPENDENT_PEER_RANGE_BINDING'),(phase,'PACKED_INDEPENDENT_PEER_RANGE_BINDING'),
                              (range_,'PACKED_INDEPENDENT_PEER_RANGE_BINDING')):
            with modified(self.directory,mutation) as path:
                with self.assertRaisesRegex(ValueError,code):self.read(path)
    def test_packed_state_and_history_chain_losses_and_address_changes_retained(self):
        def field(records):
            record=next(p for p in records if p.get('stage')=='initial' and p['invocation']==2)
            return record,next(f for f in record['fields'] if f['name']=='state_2')
        def change_state(records,directory):
            record,f=field(records);rewrite_word(records,directory,record,f,'I',0x7fc00001);f['finite']=False;records[-1]['nonfinite_fields']+=1
        def change_history(records,directory):
            record=next(p for p in records if p.get('stage')=='initial' and p['invocation']==2)
            f=next(f for f in record['fields'] if f['name']=='history_2');rewrite_word(records,directory,record,f,'H',0)
        def address(records,directory):
            _,f=field(records);f['data_ptr']+=4;f['storage_offset_bytes']+=4
        def reqslot(records,directory):
            for record in records:
                if record.get('invocation')==2:record['context']['peers'][2]['req_slot']+=1
        for mutation in (change_state,change_history,address,reqslot):
            with modified(self.directory,mutation) as path:
                result=R.analyze_rank(self.read(path),self.plan)
                self.assertFalse(result['required_state_chain_joins_exact'])
                self.assertTrue(any(not j['required_join_exact'] for j in result['state_chain_joins']))
                self.assertEqual(len(result['selected_split_versus_whole_semantic_comparisons']),3)
                json.dumps(result,allow_nan=False)
    def test_packed_full_phase_chronology_rejects_B_before_A2(self):
        def reorder(records,directory):
            groups=[records[1:7],records[7:13],records[13:19]]
            ordered=groups[0]+groups[2]+groups[1]
            raw=(directory/'samples.bin').read_bytes();offset=0
            clock=max(record['capture_monotonic_ns'] for record in ordered)
            with (directory/'samples.bin').open('wb') as stream:
                for transfer,record in enumerate(ordered,1):
                    piece=raw[record['offset']:record['offset']+record['bytes']]
                    stream.write(piece);record['offset']=offset;offset+=len(piece)
                    record['transfer']=transfer;record['capture_monotonic_ns']=clock+transfer
            records[1:-1]=ordered
        with modified(self.directory,reorder) as path:
            with self.assertRaisesRegex(ValueError,'PACKED_PHASE_FORWARD_CHRONOLOGY'):self.read(path)
        self.assertEqual(len(self.read(self.directory)['invocations']),3)
    def test_packed_selected_invocation_ordinals_refuse_wrong_or_shifted_values(self):
        def replace(records,directory,shift=False):
            for record in records:
                if 'invocation' not in record:continue
                ordinal=record['invocation']
                updated=ordinal+1 if shift else (4 if ordinal==2 else ordinal)
                record['invocation']=record['context']['invocation']=updated
        for shift in (False,True):
            with modified(self.directory,lambda records,directory:replace(records,directory,shift)) as path:
                with self.assertRaisesRegex(ValueError,'SELECTED_INVOCATION_ORDINALS'):self.read(path)
    def test_packed_common_TP_geometry_refuses_peer_order_or_physical_rows(self):
        # Reorder valid peer chunks through the actual producer Writer, not a
        # fabricated reader result. Target identity/ranges and raw joins survive.
        with tempfile.TemporaryDirectory() as temporary:
            alternate,plan,identity=generate_packed(Path(temporary),peer_order=[1,0,2,3])
            self.assertTrue(R.analyze_rank(R.read_rank(alternate,plan,0,identity),plan)['required_state_chain_joins_exact'])
            with self.four_rank_fixture(rank1=alternate) as inputs:
                with self.assertRaisesRegex(ValueError,'COMMON_TP_CPU_PACKING_GEOMETRY'):R.assess(*inputs)
        with tempfile.TemporaryDirectory() as temporary:
            local,_,_=generate_packed(Path(temporary),slot_bias=1,stream_handle=17)
            with self.four_rank_fixture(rank1=local) as inputs:
                result=R.assess(*inputs)
                self.assertTrue(result['common_tp_cpu_packing_geometry'])
                self.assertTrue(result['required_state_chain_joins_exact'])
        def padding(records):
            for record in records:
                if 'context' in record:record['context']['physical_tokens']=1152
        with self.four_rank_fixture(alter=padding) as inputs:
            with self.assertRaisesRegex(ValueError,'COMMON_TP_CPU_PACKING_GEOMETRY'):R.assess(*inputs)

    @contextlib.contextmanager
    def four_rank_fixture(self,*,rank1=None,alter=None):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);capture=root/'captures';capture.mkdir()
            for index in range(4):
                directory=capture/('rank-'+str(index));directory.mkdir()
                original=rank1 if index==1 and rank1 is not None else self.directory
                (directory/'samples.bin').hardlink_to(original/'samples.bin')
                records=[json.loads(line) for line in (original/'samples.jsonl').read_text().splitlines()]
                for record in records:
                    record['rank']=index
                    if record['kind']=='source':record['plan_sha256']=R.digest(self.plan)
                    if 'context' in record:record['context']['rank']=index
                if alter is not None and index==1:alter(records)
                (directory/'samples.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
                refresh_fetch(directory)
                fetch=json.loads((directory/'fetch.json').read_text());fetch['rank']=index
                (directory/'fetch.json').write_text(json.dumps(fetch))
            planpath=root/'plan.json';planpath.write_text(json.dumps(self.plan))
            identities=root/'identities.json';identities.write_text(json.dumps(dict(schema='GLM53_KDA_BOUNDARY_EXPECTED_PRODUCERS_V1',
                ranks={str(i):self.identity for i in range(4)})))
            yield (capture,planpath,R.file_sha(planpath),identities,R.file_sha(identities))

    def test_packed_four_rank_assess_schema_and_missing_rank_refusal(self):
        with self.four_rank_fixture() as inputs:
            capture=inputs[0]
            result=R.assess(*inputs)
            self.assertEqual(result['schema'],R.PACKED_SCHEMA)
            self.assertEqual(result['status'],'COMPLETE_PACKED_RANGE_COLLECTION_AND_EXACT_STATE_CHAIN')
            self.assertTrue(result['collection_complete']);self.assertTrue(result['required_state_chain_joins_exact'])
            self.assertNotIn('required_lifecycle_joins_exact',result);self.assertEqual(result['model_quality'],'UNASSESSED')
            self.assertEqual(len(result['ranks']),4);json.dumps(result,allow_nan=False)
            shutil.rmtree(capture/'rank-3')
            with self.assertRaisesRegex(ValueError,'FOUR_COMPLETE_RANK_DIRECTORIES'):
                R.assess(*inputs)
    def test_packed_raw_hash_and_selected_suffix_pin_are_not_self_attestations(self):
        def raw(records,directory):
            path=directory/'samples.bin'
            with path.open('r+b') as stream:stream.seek(0);stream.write(b'\xff')
        with modified(self.directory,raw) as path:
            with self.assertRaisesRegex(ValueError,'PACKET_BYTES_HASH'):self.read(path)
        changed=json.loads(json.dumps(self.plan));changed['range_input_ids_sha256']['3072:3328']='a'*64
        target=next(c for c in changed['cases'] if c['phase']=='A')
        changed['peer_bindings'][target['rid_sha256']]['range_input_ids_sha256']['3072:3328']='a'*64
        with modified(self.directory,lambda r,d:r[0].update(plan_sha256=R.digest(changed))) as path:
            with self.assertRaisesRegex(ValueError,'PACKED_INDEPENDENT_PEER_RANGE_BINDING'):R.read_rank(path,changed,0,self.identity)


def rewrite_word(records,directory,record,field,fmt,value):
    path=directory/'samples.bin';start=record['offset']+field['offset']
    with path.open('r+b') as stream:
        stream.seek(start);stream.write(struct.pack('<'+fmt,value))
        stream.seek(start);field['sha256']=R.sha(stream.read(field['bytes']))
        stream.seek(record['offset']);record['sha256']=R.sha(stream.read(record['bytes']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--producer',type=Path,required=True)
    parser.add_argument('--packed-producer',type=Path);parser.add_argument('--packed-producer-sha256')
    args,remaining=parser.parse_known_args();PRODUCER=args.producer
    PACKED_PRODUCER=args.packed_producer;PACKED_PRODUCER_SHA=args.packed_producer_sha256
    unittest.main(argv=[sys.argv[0],*remaining])
