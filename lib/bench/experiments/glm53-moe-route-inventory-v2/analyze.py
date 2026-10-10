#!/usr/bin/env python3
"""Saved-only per-rank route inventory, after the pinned complete operand reader."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OPERANDS = HERE.parent/'glm53-moe-decode-operands-v3'
PINS = {
    'producer.py':'a85695c8c51c54a7102ce5d3bb1db09de9ba6cda34eac913192135547707a1d5',
    'read-operands.py':'3d8e897ad2cc9b6cc3a6633efbe406ec250f4493eece02d788fa730636902661',
    'runtime-plan-unbound.json':'ff3d8a97a7c7f930ee1d4fa952cbdea493ae8254f49b5ee3ca1a4adb7b76470e',
}
STORAGE_SHA = '5d438835ca2020f61b7e2b888f6be50b3f997cd1692bdf61c65a95bd01a1e6e1'
SCOPE = 'Conditional logical expert-storage/reference inventories; never physical DRAM traffic, bandwidth, roofline or speed'

def sha(raw): return hashlib.sha256(raw).hexdigest()
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def dependencies():
    assert all(sha((OPERANDS/n).read_bytes()) == h for n,h in PINS.items()), 'Operand reader/producer/template source changed'
    raw=(HERE/'storage-contract.json').read_bytes();assert sha(raw) == STORAGE_SHA
    return load(OPERANDS/'read-operands.py','route_inventory_strict_reader'),json.loads(raw)

def storage(count,contract):
    assert type(count) is int and count >= 0
    return dict(expert_references=count,
        gate_up_FP8_weight_bytes=count*contract['matrices']['gate_up']['weight_bytes_per_expert'],
        gate_up_FP32_scale_bytes=count*contract['matrices']['gate_up']['scale_bytes_per_expert'],
        down_FP8_weight_bytes=count*contract['matrices']['down']['weight_bytes_per_expert'],
        down_FP32_scale_bytes=count*contract['matrices']['down']['scale_bytes_per_expert'],
        total_bytes=count*contract['per_expert']['total_bytes'])

def forward_routes(record,binary,peers,contract):
    def decode(name,code):
        field=next(f for f in record['fields'] if f['name']==name)
        start=record['offset']+field['offset'];raw=binary[start:start+field['bytes']]
        return [v[0] for v in struct.iter_unpack(code,raw)]
    ids=decode('topk_ids','<i');weights=decode('topk_weights','<f')
    per_peer=[];counts=Counter();uses={}
    for row,peer in enumerate(peers):
        ei=ids[row*8:(row+1)*8];ew=weights[row*8:(row+1)*8]
        active=[e for e,w in zip(ei,ew,strict=True) if e>=0 and w!=0]
        counts.update(active)
        for e in set(active):uses.setdefault(e,set()).add(peer['rid_sha256'])
        per_peer.append(dict(rid_sha256=peer['rid_sha256'],req_slot=peer['req_slot'],seq_len=peer['seq_len'],
            topk_ids=ei,nonzero_weight_mask=[w!=0 for w in ew],active_experts=active,
            active_slots=len(active),unique_experts=len(set(active)),
            negative_id_slots=sum(e<0 for e in ei),zero_weight_slots=sum(w==0 for w in ew)))
    union=set(counts)
    shared=sorted(e for e,rids in uses.items() if len(rids)>=2)
    intersections=[]
    for i,a in enumerate(per_peer):
        for b in per_peer[i+1:]:
            intersections.append(dict(rid_pair=[a['rid_sha256'],b['rid_sha256']],
                experts=sorted(set(a['active_experts'])&set(b['active_experts']))))
    return dict(cohort=record['cohort'],step=record['step'],layer=record['layer'],actual_M=len(peers),
        active_slots=sum(counts.values()),unique_experts=len(union),expert_multiplicity=sorted(map(list,counts.items())),
        shared_across_request_experts=shared,shared_across_request_count=len(shared),
        experts_with_repeated_slots=sorted(e for e,n in counts.items() if n>=2),
        request_count_per_expert=[[e,len(uses[e])] for e in sorted(uses)],pairwise_request_intersections=intersections,
        peers=per_peer,payload_field_sha256={f['name']:f['sha256'] for f in record['fields'] if f['name'] in ('topk_ids','topk_weights')},
        conditional_distinct_storage=storage(len(union),contract),
        conditional_no_reuse_per_active_slot_reference=storage(sum(counts.values()),contract))

def windows(forwards,contract):
    result=[]
    for label in ('14k-c1','14k-c4','long-c1','long-c4'):
        for layer in range(3,45):
            rows=sorted((r for r in forwards if r['cohort']==label and r['layer']==layer),key=lambda r:r['step'])
            assert [r['step'] for r in rows] == list(range(4))
            sets=[set(e for e,n in r['expert_multiplicity']) for r in rows]
            peer_sets=[{p['rid_sha256']:set(p['active_experts']) for p in r['peers']} for r in rows]
            adjacent=[]
            for step in range(1,4):
                previous,current=sets[step-1],sets[step]
                adjacent.append(dict(from_step=step-1,to_step=step,intersection=sorted(previous&current),
                    new_experts=sorted(current-previous),dropped_experts=sorted(previous-current),
                    per_peer=[dict(rid_sha256=rid,intersection=sorted(peer_sets[step-1][rid]&peer_sets[step][rid]),
                        new_experts=sorted(peer_sets[step][rid]-peer_sets[step-1][rid])) for rid in sorted(peer_sets[step])]))
            union=set().union(*sets);multiplicity=Counter()
            for r in rows:multiplicity.update(dict(r['expert_multiplicity']))
            result.append(dict(cohort=label,layer=layer,union_experts=sorted(union),union_count=len(union),
                steps_present_per_expert=[[e,sum(e in s for s in sets)] for e in sorted(union)],
                active_slots_by_step=[r['active_slots'] for r in rows],unique_experts_by_step=[len(s) for s in sets],
                active_slot_multiplicity_across_steps=sorted(map(list,multiplicity.items())),adjacent_steps=adjacent,
                conditional_union_storage=storage(len(union),contract),
                conditional_no_cross_step_reuse_reference=storage(sum(map(len,sets)),contract),
                conditional_no_reuse_per_active_slot_reference=storage(sum(multiplicity.values()),contract)))
    return result

def analyze(root,plan_raw,identities_raw,*,original_plan_sha256,identities_sha256):
    """Caller supplies independently attested identities; never infer them from capture records."""
    reader,contract=dependencies()
    assert reader.contract.hex64(original_plan_sha256) and reader.contract.hex64(identities_sha256)
    assert isinstance(plan_raw,bytes) and isinstance(identities_raw,bytes)
    assert len(plan_raw)<=65536 and len(identities_raw)<=4096
    assert sha(plan_raw)==original_plan_sha256 and sha(identities_raw)==identities_sha256, 'Caller-pinned input byte mismatch'
    plan=reader.parse(plan_raw);identities=reader.parse(identities_raw)
    reader.keys(identities,'schema ranks')
    assert identities['schema']=='GLM53_MOE_OPERAND_EXPECTED_PRODUCERS_V1' and set(identities['ranks'])=={'0','1','2','3'}
    assert contract['schema']=='GLM53_MOE_ROUTE_STORAGE_CONTRACT_V1'
    assert plan['checkpoint']['header_archive_sha256']==contract['checkpoint']['header_archive']['sha256']
    assert plan['checkpoint']['header_revision']==contract['checkpoint']['revision']
    assert all(plan['source_sha256'][p]==h for p,h in contract['source_proof']['source_sha256'].items() if p in plan['source_sha256'])
    root=Path(root)
    assert root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents))
    assert {p.name for p in root.iterdir()}=={'rank-'+str(i) for i in range(4)}
    # Preserve the original plan byte binding and capture_root even for a fetched snapshot path.
    qualification=[reader.rank(root/('rank-'+str(i)),plan,identities['ranks'][str(i)],i) for i in range(4)]
    assert all(q['semantics']==qualification[0]['semantics'] for q in qualification), 'Cross-rank semantic mismatch'
    ranks=[]
    for i,q in enumerate(qualification):
        raw={n:reader.regular(root/('rank-'+str(i))/n) for n in ('operands.bin','records.jsonl')}
        assert {n:sha(v) for n,v in raw.items()}==q['file_sha256'], 'Saved inputs changed after strict qualification'
        peers={};forwards=[]
        for line in raw['records.jsonl'].splitlines():
            record=reader.parse(line)
            if record['kind']=='step':peers[(record['cohort'],record['step'])]=record['peers']
            elif record['kind']=='operand_routes':
                forwards.append(forward_routes(record,raw['operands.bin'],peers[(record['cohort'],record['step'])],contract))
        assert len(forwards)==672 and len({(r['cohort'],r['step'],r['layer']) for r in forwards})==672
        window=windows(forwards,contract)
        totals=[]
        for label in reader.contract.LABELS:
            fr=[r for r in forwards if r['cohort']==label];wr=[r for r in window if r['cohort']==label]
            totals.append(dict(cohort=label,forward_layer_records=len(fr),
                sum_active_slots=sum(r['active_slots'] for r in fr),
                sum_per_forward_unique_experts=sum(r['unique_experts'] for r in fr),
                distinct_layer_expert_pairs_across_four_steps=sum(r['union_count'] for r in wr),
                shared_expert_count_summed_per_forward=sum(r['shared_across_request_count'] for r in fr),
                conditional_distinct_layer_expert_storage=storage(sum(r['union_count'] for r in wr),contract),
                conditional_no_cross_step_reuse_reference=storage(sum(r['unique_experts'] for r in fr),contract),
                conditional_no_reuse_per_active_slot_reference=storage(sum(r['active_slots'] for r in fr),contract)))
        q=dict(q);del q['semantics']
        ranks.append(dict(rank=i,strict_qualification=q,forwards=forwards,four_step_windows=window,cohort_totals=totals))
    return dict(schema='GLM53_MOE_ROUTE_INVENTORY_V2',status='COMPLETE_QUALIFIED_SAVED_ROUTE_INVENTORY',
        original_plan_raw_sha256=original_plan_sha256,original_plan_canonical_sha256=reader.contract.digest(plan),
        expected_identities_raw_sha256=identities_sha256,original_capture_namespace=plan['capture_root'],
        snapshot_root=str(root),request_fixture_binding=plan['request_fixture'],
        analyzer_sha256=sha(Path(__file__).read_bytes()),dependency_sha256=PINS,storage_contract_sha256=STORAGE_SHA,
        storage_per_expert=contract['per_expert'],scope=SCOPE,
        qualifications=['Independent producer identities supplied by caller; their upstream attestation is not inferred here',
            'All four complete ranks qualified before aggregation; same request semantics, route equality not required',
            'Active means expert ID >=0 and FP32 router weight !=0; negative ID and zero weight excluded',
            'Sharing uses distinct request identities, not duplicate slots within one request',
            'Same expert number at different layers is a different tensor; window totals count (layer,expert) pairs',
            'Down/storage sizing is conditional on the separately pinned standard source/header layout; loaded down tensors not captured',
            'Inventory is not actual memory transactions or realized cache reuse; no fixed model byte contribution is added'],
        numerical_model_graph_performance_equivalence='UNASSESSED',GPU_or_network_or_native_execution=False,ranks=ranks)

def fresh_output(path,root):
    path=Path(path);root=Path(root)
    assert path.is_absolute() and not path.exists() and not path.is_symlink(), 'Output must be fresh'
    assert path.parent.is_dir() and not any(p.is_symlink() for p in (path,*path.parents)), 'Symlink output path'
    for protected in (HERE,OPERANDS,root,Path('/nix/store'),Path('/models')):
        assert not path.is_relative_to(protected), 'Output inside protected source/input tree'
    return path

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--analyze',action='store_true')
    for name in ('root','plan','identities','out'):parser.add_argument('--'+name,type=Path)
    parser.add_argument('--plan-sha256');parser.add_argument('--identities-sha256')
    args=parser.parse_args()
    if not args.analyze:
        assert all(v is None for k,v in vars(args).items() if k!='analyze')
        dependencies()
        print(json.dumps(dict(schema='GLM53_MOE_ROUTE_INVENTORY_LOCAL_PLAN_V2',actual_namespace=None,
            required_inputs='Completed capture snapshot, exact original plan bytes and caller-supplied independently attested PID/birth/boot identities, each SHA pinned',
            forward_records=2688,layers=42,steps=4,cohorts=4,ranks=4,scope=SCOPE,GPU_or_network_or_native_execution=False),sort_keys=True))
        return
    assert all(v is not None for k,v in vars(args).items() if k!='analyze'), 'Explicit complete inputs required'
    reader,_=dependencies();output=fresh_output(args.out,args.root)
    plan_raw=reader.regular(args.plan,65536);identity_raw=reader.regular(args.identities,4096)
    assert sha(plan_raw)==args.plan_sha256 and sha(identity_raw)==args.identities_sha256, 'Caller-pinned input byte mismatch'
    result=analyze(args.root,plan_raw,identity_raw,
        original_plan_sha256=sha(plan_raw),identities_sha256=sha(identity_raw))
    encoded=(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    with output.open('xb') as file:file.write(encoded)
    print(json.dumps(dict(status=result['status'],out=str(output),sha256=sha(encoded),rank_records=[len(r['forwards']) for r in result['ranks']]),sort_keys=True))

if __name__=='__main__':main()
