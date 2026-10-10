#!/usr/bin/env python3
"""Fresh v4 reader: typed empty metadata; no GPU, network or model requests."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

RANKS={'strix-3':0,'strix-4':1,'strix-2':2,'strix-1':3}
SIZES={'torch.bfloat16':2,'torch.float32':4,'torch.int32':4,'torch.int64':8,'torch.bool':1}
STAGES=['layer_entry','attn_input','kda_projection_rows','kda_core_rows','attn_output','mlp_input','mlp_output','layer_exit']


def sha(raw):return hashlib.sha256(raw).hexdigest()
def digest(value):return sha(json.dumps(value,sort_keys=True,separators=(',',':')).encode())


def values(raw,dtype):
    if dtype=='torch.bfloat16':
        return (struct.unpack('<f',struct.pack('<I',v[0]<<16))[0] for v in struct.iter_unpack('<H',raw))
    return (v[0] for v in struct.iter_unpack({'torch.float32':'<f','torch.int32':'<i','torch.int64':'<q','torch.bool':'<?'}[dtype],raw))


def field_bytes(packet,field,*,metadata=False):
    assert field['dtype'] in SIZES
    start,size=field['packet_byte_offset'],field['bytes']
    assert type(start) is int and type(size) is int and start>=0 and size>=0 and start+size<=len(packet)
    empty=size==0
    if empty:
        assert metadata and field['sample'] is None and field.get('absent') is not True
        assert field.get('empty') is True and field['dtype'] in ('torch.int32','torch.int64','torch.bool')
    else:
        assert field.get('empty',False) is False
    shape=field['selected_shape']
    assert shape and all(type(n) is int and n>=(0 if empty else 1) for n in shape)
    assert math.prod(shape)*SIZES[field['dtype']]==size
    assert len(field['original_shape'])==len(field['original_stride'])==len(shape)
    assert all(type(n) is int and n>=(0 if empty else 1) for n in field['original_shape'])
    if empty:assert field['original_shape']==shape
    assert all(type(n) is int and n>=0 for n in field['original_stride'])
    raw=packet[start:start+size]
    assert sha(raw)==field['sha256']
    finite=all(math.isfinite(v) for v in values(raw,field['dtype']))
    assert type(field['finite']) is bool and field['finite']==finite
    return raw


def required(plan):
    keys=set()
    for case in plan['cases']:
        for pos in case['positions']:
            for name in ('input_id','position'):keys.add((case['label'],pos,-1,'semantic_gpu_rows',name))
            for layer in range(45):
                for kind in plan['required_stages']:keys.add((case['label'],pos,layer,kind,'hidden'))
            for layer in plan['kda_layer_ids']:
                for name in ('qkv','beta','forget','norm_gate'):keys.add((case['label'],pos,layer,'kda_projection_rows',name))
                keys.add((case['label'],pos,layer,'kda_core_rows','core'))
    assert len(keys)==3536
    return keys


def read_rank(directory,plan,rank):
    assert not any(p.is_symlink() for p in (directory,*directory.parents))
    assert {p.name for p in directory.iterdir()}=={'samples.bin','samples.jsonl','fetch.json'}
    raw_path,log_path=directory/'samples.bin',directory/'samples.jsonl'
    assert raw_path.is_file() and log_path.is_file() and not raw_path.is_symlink() and not log_path.is_symlink()
    assert 0<raw_path.stat().st_size<=plan['max_payload_bytes'] and 0<log_path.stat().st_size<=16*1024**2
    fetch=json.loads((directory/'fetch.json').read_bytes())
    assert fetch['rank']==rank and fetch['source_stable_during_copy'] is True
    assert not (directory/'fetch.json').is_symlink()
    assert fetch['files']['samples.bin']['bytes']==raw_path.stat().st_size
    assert fetch['files']['samples.jsonl']['bytes']==log_path.stat().st_size
    assert fetch['files']['samples.bin']['sha256']==sha(raw_path.read_bytes())
    assert fetch['files']['samples.jsonl']['sha256']==sha(log_path.read_bytes())
    fields,metadata,invocations={},{},{};offset=transfers=nonfinite=0;complete=None;source=None
    cases={r['label']:r for r in plan['cases']};by_rid={r['rid_sha256']:r for r in plan['cases']}
    with raw_path.open('rb') as raw_stream,log_path.open() as log:
        for count,line in enumerate(log,1):
            assert count<=4096 and len(line)<=256*1024 and complete is None
            record=json.loads(line);kind=record['kind']
            if count==1:
                assert kind=='source' and record['rank']==rank and record['plan_sha256']==digest(plan)
                assert record['applied_source_sha256']==plan['applied_source_sha256']
                assert record['context_source_sha256']==plan['context_source_sha256']
                assert record['model_config_sha256']==plan['model_config_sha256']
                source=record;continue
            if kind=='capture_complete':
                assert record['rank']==rank and record['plan_sha256']==digest(plan)
                assert record['required_sample_fields']==3536 and record['payload_bytes']==offset
                assert record['blocking_transfers']==transfers and record['nonfinite_fields']==nonfinite
                complete=record;continue
            assert record['rank']==rank and record['offset']==offset
            size=record['bytes'];assert type(size) is int and 0<=size<=plan['max_packet_bytes']
            if size==0:assert kind in ('forward_gpu_metadata','kda_cache_metadata')
            blocking=record.get('blocking_transfer',True)
            assert type(blocking) is bool and blocking==(size>0)
            packet=raw_stream.read(size);assert len(packet)==size and sha(packet)==record['sha256']
            offset+=size;transfers+=blocking;assert record['transfer']==transfers<=plan['max_blocking_D2H']
            context=record['context'];peers=context['peers']
            assert context['mode']=='EXTEND' and len(peers)==context['batch_size']<=4
            assert all(type(p['prefix']) is int and p['prefix']>=0 and type(p['extend']) is int and p['extend']>0 for p in peers)
            assert sum(p['extend'] for p in peers)==context['logical_tokens']>0
            assert context['physical_tokens']>=context['logical_tokens']
            for peer in peers:
                if peer['rid_sha256'] in by_rid:
                    case=by_rid[peer['rid_sha256']]
                    assert peer['origin_sha256']==case['origin_input_ids_sha256'] and peer['origin_tokens']==case['origin_tokens']
                    assert peer['cache_salt_sha256']==case['cache_salt_sha256']
            names=[f['name'] for f in record['fields']]
            selected_count=sum(p['prefix']<=pos<p['prefix']+p['extend'] for p in peers if p['rid_sha256'] in by_rid for pos in by_rid[p['rid_sha256']]['positions'])
            expected_names={'layer_entry':('hidden','residual'),'layer_exit':('hidden','residual'),
                'attn_input':('hidden','residual','h_res','h_post'),'mlp_input':('hidden','residual','h_res','h_post'),
                'attn_output':('hidden',),'mlp_output':('hidden',),'kda_projection_rows':('qkv','beta','forget','norm_gate'),
                'kda_core_rows':('core',),'semantic_gpu_rows':('input_id','position'),
                'forward_gpu_metadata':('req_pool_indices','mamba_track_indices','mamba_track_mask','mamba_track_seqlens'),
                'kda_cache_metadata':('query_start_loc','mamba_cache_indices','track_chunk_idx','track_ssm_h_src','track_ssm_h_dst','track_conv_indices','conv_states_mask_indices')}
            assert kind in expected_names
            assert names==list(expected_names[kind])*(1 if kind in ('forward_gpu_metadata','kda_cache_metadata') else selected_count)
            end=0;decoded={}
            for field in record['fields']:
                if kind in ('layer_entry','layer_exit') and field['name']=='residual':assert field.get('absent') is True
                if field.get('absent'):
                    assert (kind in ('layer_entry','layer_exit') and field['name']=='residual') or kind in ('forward_gpu_metadata','kda_cache_metadata')
                    continue
                assert field['packet_byte_offset']==end
                raw=field_bytes(packet,field,metadata=kind in ('forward_gpu_metadata','kda_cache_metadata'))
                end+=len(raw);nonfinite+=not field['finite']
                sample=field['sample']
                if sample is None:
                    assert kind in ('forward_gpu_metadata','kda_cache_metadata')
                    assert math.prod(field['selected_shape'])<=64 and field['dtype'] in ('torch.int32','torch.int64','torch.bool')
                    decoded[field['name']]=list(values(raw,field['dtype']));continue
                assert kind in (*STAGES,'semantic_gpu_rows') and sample['case'] in cases
                case=cases[sample['case']];assert sample['position'] in case['positions']
                peer=peers[sample['peer']];assert peer['rid_sha256']==case['rid_sha256']
                assert (sample['prefix'],sample['extend'])==(peer['prefix'],peer['extend'])
                row=sum(p['extend'] for p in peers[:sample['peer']])+sample['position']-peer['prefix']
                assert peer['prefix']<=sample['position']<peer['prefix']+peer['extend'] and sample['physical_row']==row
                axis=1 if kind=='kda_core_rows' else 0
                assert field['original_shape'][axis]==context['physical_tokens']
                expected_shape=list(field['original_shape']);expected_shape[axis]=1
                assert field['selected_shape']==expected_shape
                if kind=='semantic_gpu_rows':
                    assert field['dtype'] in ('torch.int32','torch.int64') and len(raw)==SIZES[field['dtype']]
                    actual=next(values(raw,field['dtype']))
                    expected=sample['position'] if field['name']=='position' else case['sample_input_ids'][str(sample['position'])]
                    assert actual==field['actual']==expected
                else:
                    assert field['dtype']==('torch.float32' if field['name'] in ('h_res','h_post') else 'torch.bfloat16')
                key=(sample['case'],sample['position'],record['layer'],kind,field['name'])
                assert key not in fields
                fields[key]=dict(raw=raw,field=field,context=context)
            assert end==size
            if kind=='forward_gpu_metadata':
                assert decoded['req_pool_indices']==[p['req_slot'] for p in peers]
                invocation=digest(context);assert invocation not in invocations
                invocations[invocation]=dict(context=context,forward_gpu_indices=decoded)
            if kind=='kda_cache_metadata':
                assert type(record['backend_host_flags']['has_mamba_track_mask']) is bool
                assert {'query_start_loc','mamba_cache_indices'}<=set(decoded)
                expected_starts=[0]
                for peer in peers:expected_starts.append(expected_starts[-1]+peer['extend'])
                assert decoded['query_start_loc']==expected_starts and len(decoded['mamba_cache_indices'])==len(peers)
                for peer in peers:
                    if peer['rid_sha256'] not in by_rid:continue
                    case=by_rid[peer['rid_sha256']]
                    for pos in case['positions']:
                        if peer['prefix']<=pos<peer['prefix']+peer['extend']:
                            key=(case['label'],pos,record['layer'])
                            assert key not in metadata
                            metadata[key]=dict(gpu_indices=decoded,host_flags=record['backend_host_flags'])
        assert raw_stream.read(1)==b'' and offset==raw_path.stat().st_size
    assert source is not None and complete is not None and required(plan)<=set(fields)
    assert transfers<=plan['max_blocking_D2H'] and offset<=plan['max_payload_bytes']
    assert all(digest(f['context']) in invocations for f in fields.values())
    assert {(case['label'],pos,layer) for case in plan['cases'] for pos in case['positions'] for layer in plan['kda_layer_ids']}==set(metadata)
    return dict(fields=fields,metadata=metadata,invocations=invocations,summary=dict(rank=rank,payload_bytes=offset,transfers=transfers,
        required_fields=3536,actual_sample_fields=len(fields),nonfinite_fields=nonfinite,fetch=fetch,
        raw_sha256=sha(raw_path.read_bytes()),log_sha256=sha(log_path.read_bytes())))


def delta(left,right):
    assert left['field']['dtype']==right['field']['dtype'] and left['field']['selected_shape']==right['field']['selected_shape']
    dtype=left['field']['dtype'];a,b=left['raw'],right['raw']
    finite=left['field']['finite'] and right['field']['finite']
    if not finite:return dict(bits_exact=a==b,finite=False)
    peak=squares=reference=0.;count=0
    for x,y in zip(values(a,dtype),values(b,dtype),strict=True):
        d=float(y)-float(x);peak=max(peak,abs(d));squares+=d*d;reference+=float(x)**2;count+=1
    return dict(bits_exact=a==b,finite=True,max_abs_delta=peak,rms_delta=math.sqrt(squares/count),
        relative_l2=math.sqrt(squares/reference) if reference else (0. if not squares else None))


def compare(data,plan):
    fields=data['fields'];result={}
    groups={1023:['partial-seed','partial-aligned-seed1024','partial-packed1024-seed'],
            1276:['partial-cached-branch','partial-aligned-cached','partial-packed1024-cached']}
    for position,targets in groups.items():
        pairs={}
        for target in targets:
            layers={};first=None
            keys=sorted((k for k in fields if k[0]=='partial-fresh-a' and k[1]==position and k[2]>=0),
                key=lambda k:(k[2],STAGES.index(k[3]),k[4]))
            for key in keys:
                partner=(target,*key[1:]);assert partner in fields
                difference=delta(fields[key],fields[partner])
                layer=layers.setdefault(key[2],dict(layer=key[2],different_fields=[],max_abs_delta=0.,all_finite=True))
                layer['all_finite'] &= difference['finite']
                if difference.get('max_abs_delta') is not None:layer['max_abs_delta']=max(layer['max_abs_delta'],difference['max_abs_delta'])
                if not difference['bits_exact']:
                    layer['different_fields'].append(key[3]+':'+key[4])
                    if first is None:
                        first=dict(layer=key[2],stage=key[3],name=key[4],delta=difference,
                            cold_geometry=fields[key]['context'],target_geometry=fields[partner]['context'],
                            cold_original_shape=fields[key]['field']['original_shape'],target_original_shape=fields[partner]['field']['original_shape'],
                            cold_kda_metadata=data['metadata'].get((key[0],position,key[2])),
                            target_kda_metadata=data['metadata'].get((target,position,key[2])))
            pairs[target]=dict(all_sampled_fields_bitexact=first is None,first_difference=first,layers=list(layers.values()))
        result[str(position)]=pairs
    return result


def assess(root,plan):
    ranks={};all_finite=True
    for host,rank in RANKS.items():
        data=read_rank(root/host,plan,rank)
        all_finite &= data['summary']['nonfinite_fields']==0
        ranks[host]=dict(summary=data['summary'],recorded_invocations=list(data['invocations'].values()),
            kda_cache_metadata=[dict(case=k[0],position=k[1],layer=k[2],**v) for k,v in data['metadata'].items()],
            separate_row_localization=compare(data,plan))
    return dict(status='CAPTURE_BYTES_COMPLETE_LOCALIZED' if all_finite else 'CAPTURE_BYTES_COMPLETE_NONFINITE',
        all_finite=all_finite,plan_sha256=digest(plan),ranks=ranks,
        numerical_equivalence='UNASSESSED',component_cause='UNASSIGNED',timing_claim=False,
        scope='Four bounded archives verified. Native producer/lease/health rely on the separately reviewed parent evidence; this reader does not authenticate a producer PID. Prefix1023 and final1276 are separate localization comparisons; matching row geometry does not prove matching GEMM tiles or preceding KDA state/inputs.')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();plan=json.loads(args.plan.read_bytes())
    result=assess(args.root,plan)
    assert not any(p.is_symlink() for p in (args.out,*args.out.parents))
    with args.out.open('x') as stream:json.dump(result,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=result['status'],all_finite=result['all_finite'],ranks=4),sort_keys=True))
    return int(not result['all_finite'])


if __name__=='__main__':raise SystemExit(main())
