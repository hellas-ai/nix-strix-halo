#!/usr/bin/env python3
"""Actual complete CPU writer fixture and saved-file corruption controls."""
import argparse
from contextlib import redirect_stdout
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent

def load(name, file):
    spec=importlib.util.spec_from_file_location(name,HERE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path);parser.add_argument('--installed',action='store_true')
    args=parser.parse_args();reader=load('saved_operand_reader','read-operands.py');fixture=load('actual_writer_fixture','test-producer.py')
    refused=[]
    with tempfile.TemporaryDirectory(prefix='glm53-MoE-reader-CPU-') as directory:
        out=Path(directory)/'fixture';argv=sys.argv
        sys.argv=['test-producer.py','--fixture-out',str(out)]
        if args.source:sys.argv.extend(['--source',str(args.source)])
        if args.installed:sys.argv.append('--installed')
        try:
            with redirect_stdout(io.StringIO()) as stream:fixture.main()
        finally:sys.argv=argv
        producer=json.loads(stream.getvalue());plan=reader.parse((out/'bound-plan.json').read_bytes())
        identities=reader.parse((out/'identities.json').read_bytes());root=Path(plan['capture_root'])
        report=reader.capture(root,plan,identities)
        assert report['status']=='PASS_SAVED_OPERAND_STRUCTURE' and len(report['ranks'])==4
        assert all(r['records']==2818 and r['transfers']==784 for r in report['ranks'])
        path=root/'rank-0';raw=(path/'operands.bin').read_bytes();encoded=(path/'records.jsonl').read_bytes()
        rows=[reader.parse(line) for line in encoded.splitlines()]
        def failure(name, changed_rows=None, changed_raw=None, changed_identity=None, raw_json=None):
            try:
                if changed_rows is not None:
                    # Preserve exact complete counters after changing a fixture
                    # field: rejection must be semantic, not a stale line size.
                    lines=[json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in changed_rows]
                    if changed_rows and changed_rows[-1].get('kind')=='capture_complete':
                        changed_rows[-1]['metadata_bytes']=sum(len(v.encode()) for v in lines[:-1])
                    (path/'records.jsonl').write_text(''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in changed_rows))
                if raw_json is not None:(path/'records.jsonl').write_bytes(raw_json)
                if changed_raw is not None:(path/'operands.bin').write_bytes(changed_raw)
                try:reader.rank(path,plan,changed_identity or identities['ranks']['0'],0)
                except (AssertionError,ValueError,TypeError):refused.append(name)
                else:raise AssertionError('Corruption was accepted: '+name)
            finally:
                (path/'operands.bin').write_bytes(raw);(path/'records.jsonl').write_bytes(encoded)
        failure('missing_record',copy.deepcopy(rows[:-1]))
        failure('extra_record',copy.deepcopy(rows)+[dict(kind='unknown')])
        changed=copy.deepcopy(rows);changed[8]=copy.deepcopy(changed[7]);failure('duplicate_record',changed)
        changed=copy.deepcopy(rows);changed[3],changed[4]=changed[4],changed[3];failure('record_order',changed)
        failure('partial_payload',changed_raw=raw[:-1])
        changed_raw=bytearray(raw);changed_raw[0]^=1;failure('payload_hash',changed_raw=bytes(changed_raw))
        changed=copy.deepcopy(rows);changed[0]['source_sha256'][next(iter(plan['source_sha256']))]='0'*64;failure('producer_source_binding',changed)
        changed=copy.deepcopy(rows);changed[0]['producer_pid']=float(changed[0]['producer_pid']);failure('producer_identity_domain',changed)
        changed=copy.deepcopy(rows);changed[2]['peers'][0]['origin_sha256']='0'*64;failure('peer_origin_binding',changed)
        changed=copy.deepcopy(rows);changed[2]['peers'][0]['req_slot']=2;failure('semantic_slot_mapping',changed)
        def rehash(changed, changed_raw, record, field):
            start=record['offset']+field['offset'];field['sha256']=reader.sha(changed_raw[start:start+field['bytes']])
            record['sha256']=reader.sha(changed_raw[record['offset']:record['offset']+record['bytes']])
        changed=copy.deepcopy(rows);changed_raw=bytearray(raw);record=changed[1];field=record['fields'][1]
        struct.pack_into('<q',changed_raw,record['offset']+field['offset'],1);rehash(changed,changed_raw,record,field)
        failure('rehashed_semantic_position',changed,bytes(changed_raw))
        for dtype,value,kind,fieldname in [('torch.float32',struct.pack('<f',float('nan')),'operand_quantized','activation_scales'),
            ('torch.bfloat16',struct.pack('<H',0x7f80),'operand_baseline','baseline_gate_up'),
            ('torch.float8_e4m3fn',b'\x7f','operand_quantized','FP8_input')]:
            changed=copy.deepcopy(rows);changed_raw=bytearray(raw)
            record=next(r for r in changed if r['kind']==kind);field=next(f for f in record['fields'] if f['name']==fieldname)
            start=record['offset']+field['offset'];changed_raw[start:start+len(value)]=value
            rehash(changed,changed_raw,record,field);failure('rehashed_nonfinite_'+dtype,changed,bytes(changed_raw))
        for name,value,fieldname in [('route_id_domain',struct.pack('<i',288),'topk_ids'),
                                     ('route_weight_domain',struct.pack('<f',-1.),'topk_weights')]:
            changed=copy.deepcopy(rows);changed_raw=bytearray(raw)
            record=next(r for r in changed if r['kind']=='operand_routes');field=next(f for f in record['fields'] if f['name']==fieldname)
            start=record['offset']+field['offset'];changed_raw[start:start+len(value)]=value
            rehash(changed,changed_raw,record,field);failure('rehashed_'+name,changed,bytes(changed_raw))
        changed=copy.deepcopy(rows);record=next(r for r in changed if r['kind']=='dispatch');record['A_scale_stride']=[1,1]
        failure('dispatch_scale_correspondence',changed)
        changed=copy.deepcopy(rows);record=next(r for r in changed if r['kind']=='operand_baseline');record['fields'][0]['shape']=[1,8,1024]
        failure('baseline_output_structure',changed)
        changed=copy.deepcopy(rows);changed[1]['fields'][0]['offset']=1;failure('noncontiguous_offsets',changed)
        changed=copy.deepcopy(rows);changed[1]['fields'][0]['extra']=True;failure('unknown_field',changed)
        failure('duplicate_JSON_key',raw_json=encoded.replace(b'"rank":0',b'"rank":0,"rank":0',1))
        for name,mutate in [('source_contract_drift',lambda p:p['source_sha256'].__setitem__('srt/managers/glm53_moe_decode_operands.py','0'*64)),
                            ('unknown_plan_field',lambda p:p.__setitem__('unknown',True))]:
            changed=copy.deepcopy(plan);mutate(changed)
            try:reader.rank(path,changed,identities['ranks']['0'],0)
            except AssertionError:refused.append(name)
            else:raise AssertionError('Changed plan contract was accepted')
        try:reader.capture(root,plan,dict(schema=identities['schema'],ranks={'0':identities['ranks']['0']}))
        except AssertionError:refused.append('missing_rank_identity')
        else:raise AssertionError('Missing rank identity was accepted')
        extra=root/'extra';extra.write_text('fixture')
        try:reader.capture(root,plan,identities)
        except AssertionError:refused.append('extra_capture_file')
        else:raise AssertionError('Extra file was accepted')
        extra.unlink();assert (path/'operands.bin').read_bytes()==raw and (path/'records.jsonl').read_bytes()==encoded
        print(json.dumps(dict(schema='GLM53_MOE_SAVED_OPERAND_READER_CPU_V2',status='PASS_CPU_SAVED_READER',
            actual_complete_writer_ranks=4,records_per_rank=2818,transfers_per_rank=784,
            writer_source_mode=producer['source_mode'],source_pin_count=len(plan['source_sha256']),
            corruption_controls=refused,control_count=len(refused),reader_sha256=reader.sha((HERE/'read-operands.py').read_bytes()),
            test_sha256=reader.sha(Path(__file__).read_bytes()),producer_sha256=reader.sha((HERE/'producer.py').read_bytes()),
            preserved_fixture_after_controls=True,CPU_only=True,numerical_graph_model_performance_equivalence='UNASSESSED'),sort_keys=True,indent=2))

if __name__=='__main__':main()
