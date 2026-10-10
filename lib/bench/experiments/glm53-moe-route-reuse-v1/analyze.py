#!/usr/bin/env python3
"""Saved-only logical route/address reuse; no native imports, scheduling or traffic claims."""
import argparse
import ast
import builtins
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import struct
import sys
from unittest.mock import patch
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
COMPONENT = EXPERIMENTS / 'glm53-moe-operand-route-axis-v3'
READER = EXPERIMENTS / 'glm53-moe-decode-operands-v3/read-operands.py'
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
PLAN = G / 'runs/codex-moe-operand-capture-v2/operand-plan.json'
IDENTITIES = PLAN.with_name('producer-identities.json')
PLAN_SHA = 'cef8da227a31fb42375743a9e29f43410240e547176c0e60e4a21587cdbcbd01'
IDS_SHA = '3cb50333892f218795f51fb0588c7e7f7dfbffc9d2556ab1370d08fc691659e7'
N, K, BN, TOPK, TILES = 1024, 4096, 2, 8, 512
WEIGHT_BYTES = N * K
SCALE_BYTES = (N // 128) * (K // 128) * 4

def sha(raw): return hashlib.sha256(raw).hexdigest()
def ref(path): return {'path':str(path),'sha256':sha(path.read_bytes())}
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def stats(values):
    if not values: return {'count':0,'min':None,'median':None,'mean':None,'p95':None,'max':None}
    values=sorted(values)
    return {'count':len(values),'min':values[0],'median':statistics.median(values),'mean':statistics.mean(values),
            'p95':values[(95*len(values)+99)//100-1],'max':values[-1]}

def traversal(ids, weights, baseline):
    # Explicit thought experiment: dimension0 varies fastest. Actual GPU block
    # scheduling/order, cache behavior and concurrent residency are UNOBSERVED.
    total=len(ids); previous_b={}; previous_a={}; b_distance=[]; a_distance=[]; active_visits=0
    iterator=((route,tile) for route in range(total) for tile in range(TILES)) if baseline else ((route,tile) for tile in range(TILES) for route in range(total))
    for position,(route,tile) in enumerate(iterator):
        e=ids[route]
        if e < 0 or weights[route] == 0: continue
        active_visits += 1; b_key=(e,tile); a_key=route//TOPK
        if b_key in previous_b: b_distance.append(position-previous_b[b_key])
        if a_key in previous_a: a_distance.append(position-previous_a[a_key])
        previous_b[b_key]=position; previous_a[a_key]=position
    assert active_visits==sum(e>=0 and w!=0 for e,w in zip(ids,weights,strict=True))*TILES
    return {'weight_tile_duplicate_distance_CTA_slots':stats(b_distance),
            'A_row_duplicate_distance_CTA_slots':stats(a_distance),
            'distinct_weight_tiles':len(previous_b),'distinct_A_rows':len(previous_a)}

def summary(rows):
    route_total=sum(r['active_routes'] for r in rows); expert_total=sum(r['distinct_experts'] for r in rows)
    pair_total=sum(r['two_route_expert_groups'] for r in rows)
    return {'pair_shared_weight_reference_reduction':1-pair_total/route_total,'packets':len(rows),'active_routes':stats([r['active_routes'] for r in rows]),
            'distinct_experts':stats([r['distinct_experts'] for r in rows]),
            'route_reference_weights_MiB_mean':route_total*WEIGHT_BYTES/len(rows)/2**20,
            'expert_union_weights_MiB_mean':expert_total*WEIGHT_BYTES/len(rows)/2**20,
            'route_reference_useful_scales_bytes_mean':route_total*SCALE_BYTES/len(rows),
            'expert_union_scales_bytes_mean':expert_total*SCALE_BYTES/len(rows),
            'logical_weight_union_reuse_fraction':1-expert_total/route_total,
            'baseline_duplicate_tile_distance_per_packet_medians':stats([r['baseline']['weight_tile_duplicate_distance_CTA_slots']['median'] for r in rows if r['baseline']['weight_tile_duplicate_distance_CTA_slots']['count']]),
            'candidate_duplicate_tile_distance_per_packet_medians':stats([r['candidate']['weight_tile_duplicate_distance_CTA_slots']['median'] for r in rows if r['candidate']['weight_tile_duplicate_distance_CTA_slots']['count']]),
            'baseline_A_distance_per_packet_means':stats([r['baseline']['A_row_duplicate_distance_CTA_slots']['mean'] for r in rows]),
            'candidate_A_distance_per_packet_means':stats([r['candidate']['A_row_duplicate_distance_CTA_slots']['mean'] for r in rows])}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    assert args.out.is_absolute() and not args.out.exists()
    original=builtins.__import__
    def safe(name,*rest,**kwargs):
        assert name.split('.')[0] not in ('torch','triton'), 'NATIVE_IMPORT_FORBIDDEN'
        return original(name,*rest,**kwargs)
    with patch('builtins.__import__',safe):
        c=load(COMPONENT/'component.py','route_component');r=load(READER,'route_reader')
        assert sha(PLAN.read_bytes())==PLAN_SHA and sha(IDENTITIES.read_bytes())==IDS_SHA
        plan=c.parse(PLAN.read_bytes()); identities=c.parse(IDENTITIES.read_bytes())
        contract=c.parse((COMPONENT/'plan-unbound.json').read_bytes());c.sources(contract)
        package=Path(contract['runtime'])/'lib/python3.13/site-packages/sglang'
        assert all(sha((package/name).read_bytes())==pin for name,pin in plan['source_sha256'].items())
        structure=r.capture(Path(plan['capture_root']),plan,identities)
        assert structure['status']=='PASS_SAVED_OPERAND_STRUCTURE', 'INCOMPLETE_CAPTURE'
        b=ast.parse((COMPONENT/'baseline-kernel.py').read_text());q=ast.parse((COMPONENT/'candidate-kernel.py').read_text())
        def kernel(tree): return next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_gfx1151_fp8_moe_gemv')
        q=kernel(q);axes=[]
        for node in ast.walk(q):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='program_id':
                axes.append(node.args[0].value);node.args[0].value=1-node.args[0].value
        assert axes==[0,1] and ast.dump(q,include_attributes=False)==ast.dump(kernel(b),include_attributes=False)
        ranks=[]; geometry_hashes=[]; logical_geometries={}
        for rank in range(4):
            packets=c.packet_table(Path(plan['capture_root']),plan,rank,r,structure['ranks'][rank]['file_sha256'])
            assert len(packets)==48
            rows=[]
            for p in packets:
                ids=p['ids'];w=[v[0] for v in struct.iter_unpack('<f',p['fields']['topk_weights']['raw'])]
                assert len(ids)==TOPK*p['M'] and len(w)==len(ids)
                active=[e for e,weight in zip(ids,w,strict=True) if e>=0 and weight!=0]; experts=set(active)
                assert len(active)==p['route_geometry']['active_slots'] and sorted(experts)==p['expert_ids']
                baseline=traversal(ids,w,True);candidate=traversal(ids,w,False)
                assert baseline['distinct_weight_tiles']==candidate['distinct_weight_tiles']==len(experts)*TILES
                assert baseline['weight_tile_duplicate_distance_CTA_slots']['count']==candidate['weight_tile_duplicate_distance_CTA_slots']['count']==(len(active)-len(experts))*TILES
                # Both axes issue exactly the same source address multiset.
                raw={'weights':len(active)*WEIGHT_BYTES,
                     'B_scales':len(active)*TILES*BN*(K//128)*4,
                     'FP8_A':len(active)*TILES*K,'A_scales':len(active)*TILES*(K//128)*4}
                union={'weights':len(experts)*WEIGHT_BYTES,'B_scales':len(experts)*SCALE_BYTES,
                       'FP8_A':baseline['distinct_A_rows']*K,'A_scales':baseline['distinct_A_rows']*(K//128)*4}
                rows.append({'key':p['key'],'M':p['M'],'total_route_slots':len(ids),'active_routes':len(active),'distinct_experts':len(experts),
                     'route_ids':ids,'route_multiplicities':p['route_geometry']['expert_multiplicity'],
                     'two_route_expert_groups':sum((n+1)//2 for e,n in p['route_geometry']['expert_multiplicity']),
                     'route_reference_useful_weight_plus_scale_bytes':len(active)*(WEIGHT_BYTES+SCALE_BYTES),
                     'distinct_expert_union_weight_plus_scale_bytes':len(experts)*(WEIGHT_BYTES+SCALE_BYTES),
                     'program_logical_load_address_bytes':raw,'ideal_unique_address_bytes':union,
                     'baseline':baseline,'candidate':candidate,'captured_C_sha256':sha(p['fields']['baseline_gate_up']['raw'])})
            geometry_hashes.append(c.digest([{k:p[k] for k in ('key','route_ids','route_multiplicities')} for p in rows]))
            ranks.append({'rank':rank,'file_sha256':structure['ranks'][rank]['file_sha256'],'geometry_sha256':geometry_hashes[-1],
              'cohorts':{case['label']:summary([p for p in rows if p['key'][0]==case['label']]) for case in plan['cohorts']},'packets':[{'key':v['key'],'logical_geometry_sha256':c.digest({k:x for k,x in v.items() if k!='captured_C_sha256'}),
                              'captured_C_sha256':v['captured_C_sha256']} for v in rows]})
            for v in rows:
                geometry={k:x for k,x in v.items() if k!='captured_C_sha256'}
                logical_geometries[c.digest(geometry)]=geometry
        receipt={'schema':'GLM53_MOE_ROUTE_REUSE_SAVED_V1','status':'PASS_COMPLETE_CAPTURE_LOGICAL_CALCULATION_ONLY',
          'source':ref(Path(__file__).resolve()),'inputs':{'capture_plan':ref(PLAN),'identities':ref(IDENTITIES),
          'reader':ref(READER),'component':ref(COMPONENT/'component.py'),'source_contract':ref(COMPONENT/'plan-unbound.json'),
          'baseline':ref(COMPONENT/'baseline-kernel.py'),'candidate':ref(COMPONENT/'candidate-kernel.py'),'native_grid_and_call':ref(COMPONENT/'native.py')},
          'arithmetic_and_address_multiset_unchanged':True,'actual_rank_geometry_all_identical':len(set(geometry_hashes))==1,
          'units':{'bytes_per_expert_weight':WEIGHT_BYTES,'bytes_per_expert_unique_scales':SCALE_BYTES,'bytes_per_weight_tile':BN*K,
                   'source_B_scale_bytes_per_CTA':BN*(K//128)*4,'unique_B_scale_bytes_per_CTA':(K//128)*4,'tile_CTA_count_per_route':TILES},
          'ranks':ranks,'logical_geometries':logical_geometries,'legend':{'route_reference_useful_bytes':'One full local expert weight/unique scale range per active route; duplicates counted again.',
             'program_logical_load_address_bytes':'Source load addresses counted per CTA/group before any cache/coalescing/compiler reuse. Not DRAM.',
             'ideal_unique_address_bytes':'Distinct useful storage addresses required for this packet, excluding cache-line granularity and other phases.',
             'reuse_distance':'CTA position difference under explicit dimension0-fast enumeration, including skipped slots. Not actual scheduler order.'},
          'candidate':{'status':'SOURCE_AND_ROUTE_DATA_JUSTIFY_COMPONENT_EXPERIMENT_ONLY',
             'proposal':'GPU metadata pairs original route slots with identical experts; one BN2/KG16 CTA loads B/Bs once and computes two independent original-order FP32 accumulators, storing each original C row. Use only captured all-active C4; preserve C1 baseline.',
             'requirements':['GPU-only grouping; no CPU tensor readback or route-count policy.', 'Keep exact FN decoder, all32 KG groups, original route/A/scale/output identities; all192 captured baseline and candidate bitwise gates.',
                'Measure metadata cost and single-route groups; added kernel/extra registers/occupancy costs UNMEASURED.', 'Existing repeat16 axis-only graph control should finish before another candidate is promoted.']},
          'limits':['Only48 selected packets/rank, layers3/24/44, four steps/cohort; no full42-layer representativeness claim.',
             'GPU scheduler/cache/DRAM, DPM and whole-model/OMP performance are UNASSESSED.',
             'No native imports, GPU or fleet calls. Source memory references may hit cache.']}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:f.write(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':receipt['status'],'sha256':sha(args.out.read_bytes()),'rank_geometry_all_identical':receipt['actual_rank_geometry_all_identical'],
        'rank0_cohorts':ranks[0]['cohorts']},sort_keys=True))

if __name__=='__main__':main()
