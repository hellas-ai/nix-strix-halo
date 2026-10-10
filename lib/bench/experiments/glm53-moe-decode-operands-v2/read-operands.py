#!/usr/bin/env python3
"""Strict saved-only structural reader. No Torch, numerical kernels or live IO."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
from uuid import UUID

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('operand_contract', HERE/'producer.py')
contract = importlib.util.module_from_spec(spec); spec.loader.exec_module(contract)

def sha(value):
    return hashlib.sha256(value).hexdigest()

def keys(value, names):
    assert isinstance(value, dict) and set(value) == set(names.split()), 'Unexpected record schema'

def integer(value, minimum=0):
    return contract.integer(value, minimum)

def unique_pairs(items):
    result = {}
    for key, value in items:
        assert key not in result, 'Duplicate JSON key'
        result[key] = value
    return result

def parse(data):
    def reject(value): raise ValueError('Nonfinite JSON value')
    return json.loads(data, object_pairs_hook=unique_pairs, parse_constant=reject)

def regular(path, limit=contract.MAX_BYTES):
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), 'Nonregular capture path'
    assert path.stat().st_size <= limit, 'Saved file byte cap exceeded'
    return path.read_bytes()

def rank(path, plan, identity, rank_id):
    contract.validate_plan(plan)
    checked = parse(regular(HERE/'runtime-plan-unbound.json'))
    assert set(plan) == set(checked)
    assert plan['source_sha256'] == checked['source_sha256'] and plan['checkpoint'] == checked['checkpoint']
    assert plan['source_sha256']['srt/managers/glm53_moe_decode_operands.py'] == sha((HERE/'producer.py').read_bytes())
    assert all(set(c) == {'label','actual_M','steps','peers'} for c in plan['cohorts'])
    assert path.name == 'rank-'+str(integer(rank_id)) and 0 <= rank_id < 4
    keys(identity, 'pid birth boot')
    assert integer(identity['pid'], 1) <= 2**31-1 and integer(identity['birth'], 1) <= 2**64-1
    assert isinstance(identity['boot'], str) and str(UUID(identity['boot'])) == identity['boot']
    assert path.is_dir() and not path.is_symlink()
    assert {p.name for p in path.iterdir()} == {'operands.bin', 'records.jsonl'}, 'Unexpected rank files'
    binary = regular(path/'operands.bin'); encoded = regular(path/'records.jsonl')
    assert 0 < len(binary)+len(encoded) <= contract.MAX_BYTES
    assert encoded.endswith(b'\n') and len(encoded.splitlines()) == 2818, 'Incomplete or extra records'
    lines = encoded.splitlines(keepends=True)
    rows = [parse(line) for line in lines]
    cursor = offset = transfer = 0
    def take(kind, case=None, step=None, layer=None):
        nonlocal cursor
        assert cursor < len(rows), 'Missing record'
        record = rows[cursor]; cursor += 1
        assert isinstance(record, dict) and record.get('kind') == kind, 'Record order or kind mismatch'
        if case is not None:
            assert record.get('cohort') == case['label'] and type(record.get('step')) is int and record['step'] == step
        if layer is not None:
            assert type(record.get('layer')) is int and record['layer'] == layer
        return record
    source = take('source')
    keys(source, 'kind rank plan_sha256 producer_pid producer_birth producer_boot source_sha256 scope synchronization')
    assert type(source['rank']) is int and source['rank'] == rank_id
    integer(source['producer_pid'],1);integer(source['producer_birth'],1)
    assert {k:source['producer_'+k] for k in ('pid','birth','boot')} == identity
    assert source['plan_sha256'] == contract.digest(plan) and source['source_sha256'] == plan['source_sha256']
    assert source['scope'] == plan['scope']
    assert source['synchronization'] == 'Blocking diagnostic D2H; no model timing claim'
    def packet(kind, case, step, layer, layout):
        nonlocal offset, transfer
        record = take(kind, case, step, layer)
        keys(record, 'kind cohort step layer offset bytes sha256 transfer fields')
        assert integer(record['offset']) == offset and integer(record['transfer'], 1) == transfer+1
        size = integer(record['bytes'], 1); assert size <= 131072 and offset+size <= len(binary)
        raw = binary[offset:offset+size]
        assert contract.hex64(record['sha256']) and sha(raw) == record['sha256'], 'Packet hash mismatch'
        assert isinstance(record['fields'], list) and len(record['fields']) == len(layout)
        field_offset = 0; values = {}; descriptions = {}
        for field, (name, dtype, shape, stride) in zip(record['fields'], layout, strict=True):
            keys(field, 'name dtype shape stride offset bytes sha256')
            assert field['name'] == name and field['dtype'] == dtype and field['shape'] == shape
            assert all(type(n) is int and n > 0 for n in field['shape'])
            assert isinstance(field['stride'], list) and len(field['stride']) == len(shape)
            assert all(type(n) is int and n > 0 for n in field['stride'])
            if stride is not None: assert field['stride'] == stride
            elements = 1
            for n in shape: elements *= n
            width = {'torch.int32':4,'torch.int64':8,'torch.bfloat16':2,'torch.float32':4,'torch.float8_e4m3fn':1}[dtype]
            count = elements*width
            assert integer(field['offset']) == field_offset and integer(field['bytes'], 1) == count
            data = raw[field_offset:field_offset+count]
            assert len(data) == count and contract.hex64(field['sha256']) and sha(data) == field['sha256']
            if dtype == 'torch.float32':
                values[name] = [v[0] for v in struct.iter_unpack('<f', data)]
                assert all(abs(v) < float('inf') for v in values[name]), 'Nonfinite FP32 operand'
            elif dtype == 'torch.bfloat16':
                assert all((v[0]&0x7f80) != 0x7f80 for v in struct.iter_unpack('<H', data)), 'Nonfinite BF16 operand'
            elif dtype == 'torch.float8_e4m3fn':
                assert all((v&0x7f) != 0x7f for v in data), 'NaN FP8 operand'
            else: values[name] = [v[0] for v in struct.iter_unpack('<q' if width==8 else '<i', data)]
            descriptions[name] = field
            field_offset += count
        assert field_offset == size, 'Unaccounted packet bytes'
        offset += size; transfer += 1
        return values, descriptions
    cases = {c['label']:c for c in plan['cohorts']}; steps = {k:0 for k in cases}; semantics = {}; previous = {}
    for unused in range(16):
        assert isinstance(rows[cursor], dict) and rows[cursor].get('cohort') in cases
        case = cases[rows[cursor]['cohort']]; step = steps[case['label']]; assert step < 4
        m = case['actual_M']; key = case['label']+'/'+str(step)
        semantic, _ = packet('semantic', case, step, -1,
            [(n,'torch.int64',[m],[1]) for n in ('input_ids','positions','req_pool_indices')])
        record = take('step', case, step)
        keys(record, 'kind cohort step M peers'); assert type(record['M']) is int and record['M'] == m
        assert isinstance(record['peers'], list) and len(record['peers']) == m
        expected = {p['rid_sha256']:p for p in case['peers']}; observed = []
        for peer in record['peers']:
            keys(peer, 'rid_sha256 origin_sha256 origin_tokens cache_salt_sha256 seq_len req_slot keep_buffer_index checkpoint_depth')
            rid = peer['rid_sha256']; assert rid in expected and rid not in observed; observed.append(rid)
            bound = expected[rid]
            for name in ('origin_sha256','origin_tokens','cache_salt_sha256'): assert peer[name] == bound[name]
            integer(peer['origin_tokens'], 1)
            assert bound['seq_len_range'][0] <= integer(peer['seq_len'], 1) <= bound['seq_len_range'][1]
            integer(peer['req_slot'], 1)
            if rid in previous:
                assert peer['seq_len'] > previous[rid]['seq_len'] and peer['req_slot'] == previous[rid]['req_slot']
            previous[rid] = peer
            for name in ('keep_buffer_index','checkpoint_depth'):
                if peer[name] is not None: integer(peer[name])
        assert len({p['req_slot'] for p in record['peers']}) == m
        assert semantic['positions'] == [p['seq_len']-1 for p in record['peers']]
        assert semantic['req_pool_indices'] == [p['req_slot'] for p in record['peers']]
        assert all(0 <= n < 154880 for n in semantic['input_ids'])
        semantics[key] = dict(input_ids=semantic['input_ids'],positions=semantic['positions'],
            peers=[{k:v for k,v in p.items() if k not in ('req_slot','keep_buffer_index','checkpoint_depth')} for p in record['peers']])
        for layer in contract.LAYERS:
            layout = [('topk_ids','torch.int32',[m,8],[8,1]),('topk_weights','torch.float32',[m,8],[8,1])]
            if layer in contract.SAMPLED: layout.append(('BF16_input','torch.bfloat16',[m,4096],[4096,1]))
            routes, _ = packet('operand_routes', case, step, layer, layout)
            ids, weights = routes['topk_ids'], routes['topk_weights']
            assert all(-1 <= e < 288 for e in ids) and all(w >= 0 for w in weights)
            active = [e for e,w in zip(ids,weights,strict=True) if e >= 0 and w != 0]
            union = sorted(set(active))
            record = take('routes', case, step, layer)
            keys(record, 'kind cohort step layer active_slots unique_experts expert_multiplicity')
            assert integer(record['active_slots']) == len(active) and integer(record['unique_experts']) == len(union)
            assert record['expert_multiplicity'] == [[e,active.count(e)] for e in union]
            assert all(type(n) is int for pair in record['expert_multiplicity'] for n in pair)
            scale_stride = None
            if layer in contract.SAMPLED:
                quant, desc = packet('operand_quantized', case, step, layer,
                    [('FP8_input','torch.float8_e4m3fn',[m,4096],[4096,1]),
                     ('activation_scales','torch.float32',[m,32],None)])
                assert all(v >= 0 for v in quant['activation_scales'])
                scale_stride = desc['activation_scales']['stride']
            record = take('dispatch', case, step, layer)
            keys(record, 'kind cohort step layer actual_M A_scale_stride pre_quant output_shape branch')
            assert type(record['actual_M']) is int and record['actual_M'] == m
            assert type(record['pre_quant']) is bool
            assert record['output_shape'] == [m*8,1024] and all(type(n) is int for n in record['output_shape'])
            assert isinstance(record['A_scale_stride'], list) and len(record['A_scale_stride']) == 2
            assert all(type(n) is int and n > 0 for n in record['A_scale_stride'])
            if scale_stride is not None: assert record['A_scale_stride'] == scale_stride
            assert record['branch'] == 'gfx1151_fp8_moe_gemv_BN2_KG16'
            if layer in contract.SAMPLED:
                packet('operand_baseline', case, step, layer,
                       [('baseline_gate_up','torch.bfloat16',[m*8,1024],[1024,1])])
            record = take('gate_complete', case, step, layer); keys(record, 'kind cohort step layer')
        steps[case['label']] += 1
    complete = take('capture_complete')
    keys(complete, 'kind required_records blocking_D2H payload_bytes metadata_bytes numerical_equivalence graph_equivalence performance')
    assert all(v == 4 for v in steps.values()) and cursor == len(rows)
    assert offset == len(binary) == integer(complete['payload_bytes']) == 3564480
    assert transfer == integer(complete['blocking_D2H']) == contract.MAX_TRANSFERS
    assert integer(complete['required_records']) == 2016
    assert integer(complete['metadata_bytes']) == sum(len(line) for line in lines[:-1])
    assert all(complete[k] == 'UNASSESSED' for k in ('numerical_equivalence','graph_equivalence','performance'))
    return dict(rank=rank_id, status='COMPLETE_SAVED_OPERAND_STRUCTURE', records=len(rows), transfers=transfer,
        payload_bytes=len(binary),metadata_bytes=len(encoded),
        file_sha256={n:sha(regular(path/n)) for n in ('operands.bin','records.jsonl')},
        producer_identity=identity, semantics=semantics)

def capture(root, plan, identities):
    assert root == Path(plan['capture_root']) and root.is_dir() and not root.is_symlink()
    assert {p.name for p in root.iterdir()} == {'rank-'+str(i) for i in range(4)}
    keys(identities, 'schema ranks'); assert identities['schema'] == 'GLM53_MOE_OPERAND_EXPECTED_PRODUCERS_V1'
    assert set(identities['ranks']) == {'0','1','2','3'}
    reports = [rank(root/('rank-'+str(i)),plan,identities['ranks'][str(i)],i) for i in range(4)]
    assert all(r['semantics'] == reports[0]['semantics'] for r in reports), 'Cross-rank request/position mismatch'
    for report in reports: del report['semantics']
    return dict(schema='GLM53_MOE_SAVED_OPERANDS_STRUCTURE_V2',status='PASS_SAVED_OPERAND_STRUCTURE',
        plan_sha256=contract.digest(plan),ranks=reports,reader_source_sha256=sha(Path(__file__).read_bytes()),
        expected_identity_scope='Caller-supplied identity binding; evidence trust belongs to the root arm',
        numerical_graph_model_performance_equivalence='UNASSESSED',GPU_or_network_or_native_execution=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--identities',type=Path,required=True)
    args=p.parse_args();raw_plan=regular(args.plan,65536);raw_id=regular(args.identities,4096)
    plan=parse(raw_plan);report=capture(Path(plan['capture_root']),plan,parse(raw_id))
    report['input_sha256']={str(args.plan):sha(raw_plan),str(args.identities):sha(raw_id)}
    print(json.dumps(report,sort_keys=True,indent=2))

if __name__ == '__main__':main()
