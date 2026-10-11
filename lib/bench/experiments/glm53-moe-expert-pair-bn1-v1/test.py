#!/usr/bin/env python3
"""BN1 source/address and fake-call controls; no floating projection oracle."""
import argparse
import ast
import builtins
import copy
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
OLD=HERE.with_name('glm53-moe-expert-pair-v1')
COMP=HERE.with_name('glm53-moe-expert-pair-bn1-component-v1')
OLDC=HERE.with_name('glm53-moe-expert-pair-component-v1')
PARENT=HERE.with_name('glm53-moe-expert-pair-bn1-parent-v1')
OLDP=HERE.with_name('glm53-moe-expert-pair-parent-v1')


def sha(raw):return hashlib.sha256(raw).hexdigest()
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def refuse(job):
    try:job()
    except (AssertionError,ValueError,KeyError,TypeError):return
    raise AssertionError('MISSING_REFUSAL')


def assignments(tree,name):
    return [n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)]


def address_coverage(ids,weights,pairs,block_n,grid_n):
    """Source-proven integer address geometry only; never FP8 projection math."""
    assert block_n in (1,2) and grid_n*block_n==1024,'INCOMPLETE_N_GRID'
    assert len(ids)==len(weights)==len(pairs)==32
    writes=bytearray(32768);weight_rows=set();scale_rows=set();zero_routes=[]
    for first,second in pairs:
        if first<0:assert second==-1;continue
        assert 0<=first<32 and -1<=second<32
        active=ids[first]>=0 and weights[first]!=0
        if not active:assert second==-1;zero_routes.append(first)
        for pn in range(grid_n):
            for col in range(pn*block_n,(pn+1)*block_n):
                routes=[first]+([second] if active and second>=0 else [])
                for route in routes:
                    offset=route*1024+col
                    assert writes[offset]==0,'OUTPUT_ALIAS';writes[offset]+=1
                if active:
                    # Each row loads4096 B elements and all32 local scale groups.
                    # B starts expert*N*K+row*K; Bs expert*8*32+(row//128)*32.
                    weight_rows.add((ids[first],col))
                    scale_rows.add((ids[first],col//128))
    assert all(v==1 for v in writes),'MISSING_OR_EXTRA_OUTPUT_ADDRESS'
    return dict(output_addresses=len(writes),zero_routes=sorted(zero_routes),
        B_row_intervals=sorted((e*1024*4096+c*4096,4096) for e,c in weight_rows),
        Bs_group_intervals=sorted((e*8*32+c*32,32) for e,c in scale_rows))


def run():
    result={}
    original_import=builtins.__import__
    def guard(name,*args,**kw):
        assert name.split('.')[0] not in ('torch','triton'),'GPU_IMPORT_FORBIDDEN'
        return original_import(name,*args,**kw)
    with patch('builtins.__import__',guard),patch.object(ctypes,'CDLL',side_effect=AssertionError('NATIVE_LIBRARY_FORBIDDEN')),\
         patch.object(subprocess,'Popen',side_effect=AssertionError('CHILD_FORBIDDEN')):
        old=ast.parse((OLD/'pair-kernel.py').read_text());new=ast.parse((HERE/'pair-kernel.py').read_text())
        changes=0
        for node in ast.walk(old):
            if isinstance(node,ast.Compare) and isinstance(node.left,ast.Name) and node.left.id=='BLOCK_N':
                assert len(node.ops)==1 and isinstance(node.ops[0],ast.Eq) and node.comparators[0].value==2
                node.comparators[0].value=1;changes+=1
        assert changes==1 and ast.dump(old,include_attributes=False)==ast.dump(new,include_attributes=False)
        row_expr=assignments(new,'rows')[0].value
        assert ast.dump(row_expr,include_attributes=False)==ast.dump(ast.parse('tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)',mode='eval').body,include_attributes=False)
        pointers={name:ast.parse(expr,mode='eval').body for name,expr in (
            ('B','B + expert * N * K + rows[:, None] * K + k[None, :]'),
            ('Bs','Bs + expert * (N // 128) * (K // 128) + (rows // 128)[:, None] * (K // 128) + start + groups[None, :]'))}
        for name,expected_pointer in pointers.items():
            found=[n.args[0] for n in ast.walk(new) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                and n.func.attr=='load' and any(isinstance(v,ast.Name) and v.id==name for v in ast.walk(n.args[0]))]
            assert len(found)==1 and ast.dump(found[0],include_attributes=False)==ast.dump(expected_pointer,include_attributes=False)
        stores=[n.args[0] for n in ast.walk(new) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and n.func.attr=='store' and any(isinstance(v,ast.Name) and v.id=='C' for v in ast.walk(n.args[0]))]
        assert sorted(ast.dump(n,include_attributes=False) for n in stores)==sorted(ast.dump(ast.parse(expr,mode='eval').body,include_attributes=False)
            for expr in ('C + route0 * N + rows','C + route0 * N + rows','C + route1 * N + rows'))
        # Therefore decoder, metadata, every128-element reduction and both
        # 16-group ordered accumulation bodies are unchanged source AST.
        assert (HERE/'baseline-kernel.py').read_bytes()==(OLD/'baseline-kernel.py').read_bytes()
        old_launch=ast.parse((OLD/'launch.py').read_text());new_launch=ast.parse((HERE/'launch.py').read_text())
        fn=next(n for n in new_launch.body if isinstance(n,ast.FunctionDef))
        addition=next(n for n in fn.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='paired_scalar')
        expected=ast.parse('paired_scalar = (*scalar[:6],1,*scalar[7:])').body[0]
        assert ast.dump(addition,include_attributes=False)==ast.dump(expected,include_attributes=False);fn.body.remove(addition)
        call=next(n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Subscript)
            and isinstance(n.func.value,ast.Name) and n.func.value.id=='paired')
        assert [n.value for n in call.func.slice.elts]==[1024,32];call.func.slice.elts[0].value=512
        star=next(n for n in call.args if isinstance(n,ast.Starred));assert star.value.id=='paired_scalar';star.value.id='scalar'
        assert ast.dump(old_launch,include_attributes=False)==ast.dump(new_launch,include_attributes=False)
        for name in ('component.py','native.py','graph-timer.py','call-adapter.py','compiler-evidence.py','route-controls.py'):
            assert (COMP/name).read_bytes()==(OLDC/name).read_bytes(),name
        for name in ('remote-helper.py','remote-guardian.py'):assert (PARENT/name).read_bytes()==(OLDP/name).read_bytes()
        expected=(OLDP/'parent.py').read_text().replace("COMPONENT = HERE.parent/'glm53-moe-expert-pair-component-v1/component.py'",
            "COMPONENT = HERE.parent/'glm53-moe-expert-pair-bn1-component-v1/component.py'")
        assert (PARENT/'parent.py').read_text()==expected
        result['exact_only_BN_assert_grid_and_paired_scalar_AST_delta_with_unchanged_native_lifecycle']='PASS'

        component=load(COMP/'component.py','bn1_component');generator=load(COMP/'prepare.py','bn1_generate')
        parent=load(PARENT/'parent.py','bn1_parent');calls=load(COMP/'call-adapter.py','bn1_calls')
        launch=load(COMP/'launch.py','bn1_launch');controls=load(COMP/'route-controls.py','bn1_controls')
        plan=component.parse((COMP/'plan-unbound.json').read_bytes());assert plan==generator.make()
        component.sources(plan)
        original=component.parse((OLDC/'plan-unbound.json').read_bytes())
        for name in ('runtime','installed_sources','call','graph_api_sources','graph_events','pairing','compiler_evidence',
            'synthetic_route_controls','timing','bindings','device_working_bytes_limit','full_expert_slots','selected_layers','packets_per_rank'):
            assert plan[name]==original[name],name
        assert plan['call']['BLOCK_N']==2 and plan['paired_call']=={**plan['call'],'BLOCK_N':1}
        assert all(v is None for v in plan['bindings'].values())
        for candidate in (False,True):refuse(lambda:component.preflight(plan,candidate=candidate))
        refuse(lambda:parent.bound(SimpleNamespace(plan=None,plan_sha256=None,label=None)))
        bad=copy.deepcopy(plan);bad['paired_call']['BLOCK_N']=2;refuse(lambda:component.sources(bad))
        result['exact_plan_source_pins_unbound_before_native_or_lease_and_BN2_A_C1']='PASS'

        dev=SimpleNamespace(type='cuda');records=[]
        class Tensor:
            def __init__(self,shape,dtype,strides=None):self.shape=shape;self.dtype=dtype;self.device=dev;self.strides=strides
            def is_contiguous(self):return True
            def stride(self,i):return self.strides[i]
        class Handle:
            def __init__(self,role):self.role=role
            def __getitem__(self,grid):
                def call(*args,**kw):records.append((self.role,grid,args,kw))
                return call
        handles=[Handle(s) for s in ('baseline','metadata','paired')]
        B=Tensor((288,1024,4096),'torch.float8_e4m3fn');Bs=Tensor((288,8,32),'torch.float32')
        def tensors(m):return (Tensor((m,4096),'torch.float8_e4m3fn'),Tensor((m,32),'torch.float32',(1,m)),
            Tensor((m,8),'torch.int32'),Tensor((m,8),'torch.float32'),Tensor((32,2),'torch.int32') if m==4 else None,
            Tensor((m*8,1024),'torch.bfloat16'))
        candidate=calls.CandidateCall(launch.launch,*handles)
        for m in (1,4):
            records.clear();ts=tensors(m);candidate(dict(M=m),ts,B,Bs)
            if m==1:
                assert [(r[0],r[1]) for r in records]==[('baseline',(512,8))]
                assert records[0][2][-9:]==(1024,4096,1,1,8,False,2,16,True)
            else:
                assert [(r[0],r[1]) for r in records]==[('metadata',(1,)),('paired',(1024,32))]
                assert records[0][2]==(ts[2],ts[3],ts[4])
                assert records[1][2][-9:]==(1024,4096,1,4,8,False,1,16,True)
            assert all(r[3]==dict(num_warps=4,num_stages=1) for r in records)
        bad=tensors(4);bad[4].shape=(31,2);refuse(lambda:candidate(dict(M=4),bad,B,Bs))
        result['actual_CandidateCall_fake_handles_exact_BN1_grid_args_and_C1_baseline']='PASS'

        # Actual completed reader/preflight provides source-bound integer routes,
        # not GPU results for this untested specialization.
        origin=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/moe-observer-build-v2/expert-pair-bound-plan-v1.json')
        assert sha(origin.read_bytes())=='3b7286ded9390ab5a3dd29642176a4a06fc938faea348661d3e867c11a3f666a'
        oldcomponent=load(OLDC/'component.py','reviewed_BN2_capture_preflight')
        actual=oldcomponent.preflight(component.parse(origin.read_bytes()))
        packet_counts=[];casepins=[]
        for rank,packets in enumerate(actual['packets']):
            counts=dict(rank=rank,C1=0,C4=0)
            for packet in packets:
                counts['C1' if packet['M']==1 else 'C4']+=1
                if packet['M']==1:
                    assert calls.expected_evidence(packet)['mode']=='C1_BASELINE_NO_METADATA';continue
                ids=packet['ids'];weights=[v[0] for v in struct.iter_unpack('<f',packet['fields']['topk_weights']['raw'])]
                pairs=calls.expected_pairs(ids,weights)
                a=address_coverage(ids,weights,pairs,2,512);b=address_coverage(ids,weights,pairs,1,1024)
                assert a==b
                #32 K groups are unchanged ordered16-group chunks; As uses
                # the original captured strides and independent route rows.
                order=[start+g for start in range(0,32,16) for g in range(16)];assert order==list(range(32))
                assert len({(start+g)*128+k for start in (0,16) for g in range(16) for k in range(128)})==4096
                component.stride(4,packet['dispatch']['A_scale_stride'])
                casepins.append(dict(rank=rank,key=packet['key'],route_metadata=calls.expected_evidence(packet),
                    BN2_BN1_equal_output_address_count=b['output_addresses'],integer_address_contract_sha256=sha(json.dumps(b,sort_keys=True).encode())))
            packet_counts.append(counts)
            for packet in controls.make(next(p for p in packets if p['M']==4)):
                ids=packet['ids'];weights=[v[0] for v in struct.iter_unpack('<f',packet['fields']['topk_weights']['raw'])]
                pairs=calls.expected_pairs(ids,weights)
                assert address_coverage(ids,weights,pairs,2,512)==address_coverage(ids,weights,pairs,1,1024)
                refuse(lambda:address_coverage(ids,weights,pairs,1,512))
                broken=copy.deepcopy(pairs);broken[0]=[0,0];refuse(lambda:address_coverage(ids,weights,broken,1,1024))
        assert packet_counts==[dict(rank=r,C1=24,C4=24) for r in range(4)] and len(casepins)==96
        result['actual192_packet_scope_96_C4_output_weight_scale_addresses_and_16_cloned_controls']=packet_counts
        assert not any(m in sys.modules for m in ('torch','triton'))
    return dict(schema='GLM53_MOE_EXPERT_PAIR_BN1_CPU_SOURCE_V1',status='PASS_CPU_SOURCE_AND_INTEGER_ADDRESS_ONLY',groups=result,
        prototype_source_sha256={p.name:sha(p.read_bytes()) for p in sorted(HERE.iterdir()) if p.is_file()},
        component_source_sha256={p.name:sha(p.read_bytes()) for p in sorted(COMP.iterdir()) if p.is_file()},
        parent_source_sha256={p.name:sha(p.read_bytes()) for p in sorted(PARENT.iterdir()) if p.is_file()},
        reviewed_source_sha256={str(p):sha(p.read_bytes()) for p in (OLD/'pair-kernel.py',OLD/'launch.py',OLDC/'plan-unbound.json',OLDP/'parent.py')},
        completed_source_geometry_plan=dict(path=str(origin),sha256=sha(origin.read_bytes())),
        completed_capture_structure=actual['structure'],C4_integer_address_cases=casepins,
        GPU_module_import=False,native_library_load=False,GPU_execution=False,compile_performed=False,
        numerical_equivalence='UNASSESSED; no FP projection CPU oracle',compiled_register_spill_or_occupancy='UNASSESSED',
        performance='UNASSESSED; doubled projection CTAs may lose',execution_bindings='ALL_NULL')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    assert args.out.is_absolute() and not args.out.exists();receipt=run()
    with args.out.open('x') as f:f.write(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=receipt['status'],groups=len(receipt['groups']),sha256=sha(args.out.read_bytes()))))

if __name__=='__main__':main()
