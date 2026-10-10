#!/usr/bin/env python3
"""Execute actual metadata AST with integer CPU vectors; no floating output oracle/native work."""
import argparse
import ast
import builtins
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
from unittest.mock import patch
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent

class Array:
    def __init__(self,values,shape=None): self.values=list(values);self.shape=shape or (len(self.values),)
    def __getitem__(self,key):
        assert key in ((slice(None),None),(None,slice(None)))
        return Array(self.values,(len(self.values),1) if key[1] is None else (1,len(self.values)))
    def op(self,other,fn):
        if not isinstance(other,Array): return Array([fn(x,other) for x in self.values],self.shape)
        if self.shape==other.shape: return Array([fn(x,y) for x,y in zip(self.values,other.values,strict=True)],self.shape)
        a=(1,*self.shape) if len(self.shape)==1 else self.shape;b=(1,*other.shape) if len(other.shape)==1 else other.shape
        shape=tuple(max(x,y) for x,y in zip(a,b,strict=True));assert all(x==y or x==1 or y==1 for x,y in zip(a,b,strict=True))
        return Array([fn(self.values[(r%a[0])*a[1]+c%a[1]],other.values[(r%b[0])*b[1]+c%b[1]]) for r in range(shape[0]) for c in range(shape[1])],shape)
    def __eq__(self,o): return self.op(o,lambda a,b:a==b)
    def __ne__(self,o): return self.op(o,lambda a,b:a!=b)
    def __lt__(self,o): return self.op(o,lambda a,b:a<b)
    def __gt__(self,o): return self.op(o,lambda a,b:a>b)
    def __ge__(self,o): return self.op(o,lambda a,b:a>=b)
    def __and__(self,o): return self.op(o,lambda a,b:a&b)
    def __or__(self,o): return self.op(o,lambda a,b:a|b)
    def __invert__(self): return Array([not x for x in self.values],self.shape)
    def __mul__(self,o): return self.op(o,lambda a,b:a*b)
    def __add__(self,o): return self.op(o,lambda a,b:a+b)
    def to(self,dtype): assert dtype is int;return Array([int(x) for x in self.values],self.shape)

class Pointer:
    def __init__(self,values,offset=0): self.values=values;self.offset=offset
    def __add__(self,value):
        offset=value+self.offset if isinstance(value,Array) else self.offset+value
        return Pointer(self.values,offset)

class TL:
    int32=int
    @staticmethod
    def arange(a,b):return Array(range(a,b))
    @staticmethod
    def load(pointer):return Array([pointer.values[i] for i in pointer.offset.values],pointer.offset.shape)
    @staticmethod
    def store(pointer,values):
        for i,v in zip(pointer.offset.values,values.values,strict=True):pointer.values[i]=v
    @staticmethod
    def sum(array,axis):
        assert axis==1 and len(array.shape)==2; r,c=array.shape
        return Array([sum(array.values[i*c:(i+1)*c]) for i in range(r)])
    @staticmethod
    def min(array,axis):
        assert axis==1 and len(array.shape)==2;r,c=array.shape
        return Array([min(array.values[i*c:(i+1)*c]) for i in range(r)])
    @staticmethod
    def where(condition,a,b):
        left=condition.op(a,lambda flag,value:(flag,value));right=condition.op(b,lambda flag,value:value)
        return left.op(right,lambda flagval,other:flagval[1] if flagval[0] else other)

def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def ownership(ids,weights,pairs):
    assert len(ids)==len(weights)==len(pairs)==32
    owned=[];groups=0
    for i,(first,second) in enumerate(pairs):
        assert type(first) is type(second) is int and -1<=first<32 and -1<=second<32
        if first<0: assert second==-1;continue
        assert first==i;owned.append(first)
        active=ids[first]>=0 and weights[first]!=0
        if not active:assert second==-1;continue
        groups+=1
        if second>=0:
            assert second>first and ids[second]==ids[first] and ids[second]>=0 and weights[second]!=0
            owned.append(second)
    assert sorted(owned)==list(range(32)), 'ROUTE_OWNERSHIP_NOT_BIJECTIVE'
    expected=[(i,-1) if not(ids[i]>=0 and weights[i]!=0) else (-1,-1) for i in range(32)]
    for expert in sorted({e for e,w in zip(ids,weights,strict=True) if e>=0 and w!=0}):
        occurrences=[i for i,(e,w) in enumerate(zip(ids,weights,strict=True)) if e==expert and w!=0]
        for j in range(0,len(occurrences),2):
            expected[occurrences[j]]=(occurrences[j],occurrences[j+1] if j+1<len(occurrences) else -1)
    assert pairs==expected, 'PAIR_ORDER_CHANGED'
    counts={e:sum(x==e and w!=0 for x,w in zip(ids,weights,strict=True)) for e in set(ids) if e>=0}
    assert groups==sum((n+1)//2 for n in counts.values())
    return groups

class Rename(ast.NodeTransformer):
    def __init__(self,index):self.names={n:n+str(index) for n in ('a','a_row','dots','scales_a','scale_a','dot','acc','route')}
    def visit_Name(self,node):return ast.copy_location(ast.Name(id=self.names.get(node.id,node.id),ctx=node.ctx),node)

def dump(nodes):return ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False)
def refuse(job):
    try:job()
    except AssertionError:return
    raise AssertionError('MISSING_REFUSAL')

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args();assert args.out.is_absolute() and not args.out.exists()
    original=builtins.__import__
    def safe(name,*a,**kw):
        assert name.split('.')[0] not in ('torch','triton'), 'GPU_MODULE_IMPORT_FORBIDDEN'
        return original(name,*a,**kw)
    with patch('builtins.__import__',safe):
        profile=json.loads((HERE/'api-contract.json').read_text())
        assert all(v is None for v in profile['bindings'].values())
        assert all(sha((HERE/name).read_bytes())==pin for name,pin in profile['sources'].items())
        base=ast.parse((HERE/'baseline-kernel.py').read_text());new=ast.parse((HERE/'pair-kernel.py').read_text())
        def fn(tree,name):return next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(fn(base,'widen_e4m3fn_to_fp32'),include_attributes=False)==ast.dump(fn(new,'widen_e4m3fn_to_fp32'),include_attributes=False)
        assert (HERE/'baseline-kernel.py').read_bytes()==(HERE.with_name('glm53-moe-operand-route-axis-v4')/'baseline-kernel.py').read_bytes()
        original_loop=next(n for n in fn(base,'_gfx1151_fp8_moe_gemv').body if isinstance(n,ast.For))
        pair_loop=next(n for n in fn(new,'_gfx1151_fp8_moe_gemv_pair2').body if isinstance(n,ast.For))
        def rename(nodes,index):return [ast.fix_missing_locations(Rename(index).visit(copy.deepcopy(n))) for n in nodes]
        assert dump(pair_loop.body[:-1])==dump(rename(original_loop.body,0))
        second=[n for n in original_loop.body if not(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('k','b','scales_b') for t in n.targets))]
        assert dump(pair_loop.body[-1].body)==dump(rename(second,1))
        assert ast.dump(pair_loop.iter,include_attributes=False)==ast.dump(original_loop.iter,include_attributes=False)
        assert sum(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='b' for t in n.targets) for n in ast.walk(pair_loop))==1
        assert sum(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='scales_b' for t in n.targets) for n in ast.walk(pair_loop))==1
        old_body=fn(base,'_gfx1151_fp8_moe_gemv').body
        new_body=fn(new,'_gfx1151_fp8_moe_gemv_pair2').body
        old_skip=next(n for n in old_body if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='skip')
        new_skip=next(n for n in new_body if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='skip')
        assert dump([new_skip])==dump(rename([old_skip],0))
        old_store=old_body[-1]; assert isinstance(old_store,ast.Expr)
        assert dump([new_body[-2]])==dump(rename([old_store],0))
        assert dump([new_body[-1].body[-1]])==dump(rename([old_store],1))
        metadata=copy.deepcopy(fn(new,'pair_original_routes32'));metadata.decorator_list=[]
        ns={'tl':TL};exec(compile(ast.fix_missing_locations(ast.Module(body=[metadata],type_ignores=[])),'<actual metadata AST>','exec'),ns)
        def calculate(ids,weights):
            storage=[None]*64;ns['pair_original_routes32'](Pointer(ids),Pointer(weights),Pointer(storage))
            assert all(type(v) is int for v in storage)
            pairs=list(zip(storage[::2],storage[1::2],strict=True));ownership(ids,weights,pairs);return pairs
        launcher=load(HERE/'launch.py','pairs_launcher')
        calls=[]
        class Handle:
            def __init__(self,name):self.name=name
            def __getitem__(self,grid):
                def invoke(*args,**kwargs):calls.append((self.name,grid,args,kwargs))
                return invoke
        baseline,meta,paired=(Handle(n) for n in ('baseline','metadata','paired'))
        class Device:
            type='cuda'
        device=Device()
        class Tensor:
            def __init__(self,shape,dtype,strides=None):self.shape=shape;self.dtype=dtype;self.device=device;self.strides=strides
            def is_contiguous(self):return True
            def stride(self,i):return self.strides[i]
            def cpu(self):raise AssertionError('CPU_READBACK')
            def item(self):raise AssertionError('CPU_READBACK')
        def operands(m):
            shapes=((m,4096),(288,1024,4096),(m*8,1024),(m,32),(288,8,32),(m,8),(m,8))
            types=('torch.float8_e4m3fn','torch.float8_e4m3fn','torch.bfloat16','torch.float32','torch.float32','torch.int32','torch.float32')
            return [Tensor(shape,dtype,(1,m) if i==3 else None) for i,(shape,dtype) in enumerate(zip(shapes,types,strict=True))]
        workspace=Tensor((32,2),'torch.int32')
        component=load(HERE.with_name('glm53-moe-operand-route-axis-v3')/'component.py','pairs_component')
        reader=load(HERE.with_name('glm53-moe-decode-operands-v3')/'read-operands.py','pairs_reader')
        path=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/runs/codex-moe-operand-capture-v2/operand-plan.json')
        assert sha(path.read_bytes())=='cef8da227a31fb42375743a9e29f43410240e547176c0e60e4a21587cdbcbd01'
        assert sha(path.with_name('producer-identities.json').read_bytes())=='3cb50333892f218795f51fb0588c7e7f7dfbffc9d2556ab1370d08fc691659e7'
        contract=component.parse((HERE.with_name('glm53-moe-operand-route-axis-v3')/'plan-unbound.json').read_bytes());component.sources(contract)
        assert profile['baseline_installed_sources']==contract['installed_sources'] and profile['kernel_call']==contract['call']
        assert profile['runtime']==contract['runtime']
        plan=component.parse(path.read_bytes());identities=component.parse(path.with_name('producer-identities.json').read_bytes())
        structure=reader.capture(Path(plan['capture_root']),plan,identities);counts={'M1_preserved_baseline':0,'M4_actual_metadata_ownership':0}
        inputpins={'capture_plan':{'path':str(path),'sha256':sha(path.read_bytes())},'identities':{'path':str(path.with_name('producer-identities.json')),'sha256':sha(path.with_name('producer-identities.json').read_bytes())}}
        rank_counts=[]
        for rank in range(4):
            rank_before=dict(counts)
            packets=component.packet_table(Path(plan['capture_root']),plan,rank,reader,structure['ranks'][rank]['file_sha256'])
            for packet in packets:
                calls.clear(); tensors=operands(packet['M'])
                launcher.launch(baseline,meta,paired,*tensors,workspace)
                assert all(call[-1]=={'num_warps':4,'num_stages':1} for call in calls)
                if packet['M']==1:
                    assert [(c[0],c[1]) for c in calls]==[('baseline',(512,8))]
                    assert calls[0][2][:7]==tuple(tensors) and calls[0][2][7:]==(1024,4096,1,1,8,False,2,16,True)
                    assert len(packet['ids'])==8;counts['M1_preserved_baseline']+=1
                else:
                    assert packet['M']==4
                    assert [(c[0],c[1]) for c in calls]==[('metadata',(1,)),('paired',(512,32))]
                    assert calls[0][2]==(tensors[5],tensors[6],workspace)
                    assert calls[1][2][:8]==(*tensors,workspace) and calls[1][2][8:]==(1024,4096,1,4,8,False,2,16,True)
                    weights=[v[0] for v in struct.iter_unpack('<f',packet['fields']['topk_weights']['raw'])]
                    calculate(packet['ids'],weights);counts['M4_actual_metadata_ownership']+=1
            rank_counts.append({'rank':rank,**{k:counts[k]-rank_before[k] for k in counts}})
        assert counts=={'M1_preserved_baseline':96,'M4_actual_metadata_ownership':96}
        assert all(v['M1_preserved_baseline']==v['M4_actual_metadata_ownership']==24 for v in rank_counts)
        for ids,weights in (([-1]*32,[1.]*32),([5]*32,[0.]*32),([2]*5+list(range(10,37)),[1.]*32),
            ([3,3,3,3,3,-1,3]+list(range(10,35)),[1.,0.,1.,-0.,1.,1.,1.]+[1.]*25),
            ([7]*32,[1.]*32),(list(range(32)),[1.]*32),([1]*32,[float('nan')]*32)):
            calculate(ids,weights)
        calls.clear();refuse(lambda:launcher.launch(baseline,meta,paired,*operands(2),workspace));assert not calls
        calls.clear();refuse(lambda:launcher.launch(baseline,meta,paired,*operands(4)));assert not calls
        wrong=operands(4);wrong[3].strides=(1,1)
        calls.clear();refuse(lambda:launcher.launch(baseline,meta,paired,*wrong,workspace));assert not calls
        wrong=operands(4);wrong[5].dtype='torch.int64'
        calls.clear();refuse(lambda:launcher.launch(baseline,meta,paired,*wrong,workspace));assert not calls
        ids=[4]*32;w=[1.]*32;pairs=calculate(ids,w)
        bad=copy.deepcopy(pairs);bad[0]=(0,0);refuse(lambda:ownership(ids,w,bad))
        bad=copy.deepcopy(pairs);bad[0]=(0,-1);refuse(lambda:ownership(ids,w,bad))
        bad=copy.deepcopy(pairs);bad[1]=(1,2);refuse(lambda:ownership(ids,w,bad))
        bad=copy.deepcopy(pairs);bad[0]=(0,33);refuse(lambda:ownership(ids,w,bad))
        bad=copy.deepcopy(pairs);bad[1]=(-1,1);refuse(lambda:ownership(ids,w,bad))
        ids=list(range(32));w=[1.]*32;bad=calculate(ids,w);bad[0]=(0,1);bad[1]=(-1,-1)
        refuse(lambda:ownership(ids,w,bad))
        ids=[4]*32;w=[1.]*32;w[1]=0.;bad=calculate(ids,w);bad[0]=(0,1)
        refuse(lambda:ownership(ids,w,bad))
        ids=[4]*32;ids[1]=-1;w=[1.]*32;bad=calculate(ids,w);bad[0]=(0,1)
        refuse(lambda:ownership(ids,w,bad))
        printrow={'schema':'GLM53_MOE_EXPERT_PAIR_CPU_V1','status':'PASS_SOURCE_AND_METADATA_OWNERSHIP_ONLY',
            'source_pins':{n:sha((HERE/n).read_bytes()) for n in ('pair-kernel.py','baseline-kernel.py','launch.py','test-pairing.py','api-contract.json')},
            'saved_inputs':inputpins,'capture_file_hashes':[r['file_sha256'] for r in structure['ranks']],
            'reader_and_component_source_pins':{'reader':sha(Path(reader.__file__).read_bytes()),'component':sha(Path(component.__file__).read_bytes()),'source_contract':sha((Path(component.__file__).parent/'plan-unbound.json').read_bytes())},
            'actual_cases':counts,'per_rank_cases':rank_counts,'native_call_delta':'All192 metadata-only caller cases:96 M1 baseline-only;96 M4 metadata then paired, exact grids/argument order/no CPU values; shape/workspace/stride/dtype refusals',
            'controls':'Negative IDs/zero/signed-zero/odd/mixed/full-shared/distinct/NaN predicate; duplicate/missing/out-of-range/malformed/wrong-expert/zero-partner/negative-partner/order pair refusals',
            'arithmetic_AST':'Exact original first-route body; second body differs only by sharing B/Bs and renaming independent accumulator/A variables; FN decoder and32-group iteration exact.',
            'GPU_initialized':False,'GPU_modules_imported':False,'GPU_compile':False,
            'floatingpoint_output_oracle':'NONE','native_numerical_register_occupancy_performance':'UNASSESSED'}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:f.write(json.dumps(printrow,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':printrow['status'],'actual_cases':counts,'receipt_sha256':sha(args.out.read_bytes())},sort_keys=True))

if __name__=='__main__':main()
