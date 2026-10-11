#!/usr/bin/env python3
"""CPU-only exact references for predeclared captured changed/unchanged channels."""
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import struct

HERE=Path(__file__).resolve().parent
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
P=load(HERE/'component.py','reduction_reference_component')
COMPARISON=HERE.parent/'bf16-projection-placement-binding-v1/compare-rows.py'
COMPARISON_SHA='2889f851bc1e6b81b501ba790f9f841966f04722a201754035ec463a7ff00415'
PACKET=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/bf16-projection-placement-root-terminal-packet-v1.json')
PACKET_SHA='36014e09a4580ec7b66a951bdf7c16baf314f0adff4c1db77aa3742620068a9c'
SAVED_COMPARISON=HERE.parents[1]/'results/glm53-bf16-projection-capture-comparison-v1.json'
SAVED_COMPARISON_SHA='cb2ad1ac6932c2770b03cfcf35048c5875813f0b4ef99f241b780c10b61a7b7a'


def references():
    P.checked(COMPARISON,COMPARISON_SHA);C=load(COMPARISON,'reduction_saved_comparison')
    _,_,reader,_=C.sources();refs,evidence=C.captured_rows(reader)
    evidence.update(C.completed(C.G/'runs/codex-bf16-projection-placement-v1',C.G/'codex/bf16-projection-placement-owned-fixture-v1',PACKET,PACKET_SHA))
    comparison=json.loads(P.checked(SAVED_COMPARISON,SAVED_COMPARISON_SHA))
    P.need(comparison['status']=='SAVED_ROWS_COMPARED_WITHOUT_NUMERICAL_PASS'
           and all(all(value is True for key,value in row.items() if key!='saved_cold_vs_seed_full_QKV')
                   for row in comparison['rank_summary'].values()),'SAVED_NATIVE_CAPTURE_ASSOCIATIONS')
    base=P.base();input_raw=base.input_bytes();x=[P.bf16_fraction(w[0]) for w in struct.iter_unpack('<H',input_raw)]
    ranks=[]
    for rank in range(4):
        weight,receipt=base.segment_bytes(base.MODEL,rank)
        selected=P.channel_selection(refs[(rank,'cold')]['raw'],refs[(rank,'seed')]['raw'])
        for channel in selected:
            row=weight[channel['channel']*P.K*2:(channel['channel']+1)*P.K*2]
            w=[P.bf16_fraction(word[0]) for word in struct.iter_unpack('<H',row)]
            exact=sum((a*b for a,b in zip(x,w,strict=True)),Fraction())
            channel.update(checkpoint_weight_row_sha256=P.sha(row),exact_numerator=exact.numerator,exact_denominator=exact.denominator,
                exact_dot_float64=float(exact),exact_dyadic_round_BF16_word=P.exact_round_bf16(exact),
                cold_matches_exact_round=channel['cold_word']==P.exact_round_bf16(exact),
                seed_matches_exact_round=channel['seed_word']==P.exact_round_bf16(exact))
        ranks.append(dict(rank=rank,weight_receipt=receipt,channels=selected))
        del weight
    total=sum(P.M*len(row['channels'])*2+P.N*2*2 for row in ranks)*6
    changed=[c for row in ranks for c in row['channels'] if c['role']=='captured_cold_seed_changed']
    return dict(schema='GLM53_BF16_PROJECTION_EXACT_CHANNELS_V1',status='PREDECLARED_SOURCE_CPU_REFERENCES_WITHOUT_NATIVE_CONTROL',
        generator_sha256=P.sha(Path(__file__).read_bytes()),component_sha256=P.sha((HERE/'component.py').read_bytes()),
        comparison_source=dict(path=str(COMPARISON),sha256=COMPARISON_SHA),evidence_sha256=evidence,
        input_sha256=base.INPUT_SHA,ranks=ranks,planned_raw_snapshot_bytes=total,
        previous_native_row_association=dict(path=str(SAVED_COMPARISON),sha256=SAVED_COMPARISON_SHA),
        previous_native_changed_channel_exact_round_matches=dict(changed_channels=len(changed),
            M1024_row1023=sum(c['cold_matches_exact_round'] for c in changed),
            M1024_row447=sum(c['seed_matches_exact_round'] for c in changed),
            M448_row447=sum(c['seed_matches_exact_round'] for c in changed)),
        selection='All original cold/seed changed QKV channels plus nine unchanged channels: per segment hints0,1024,2047, advance only if changed/already selected.',
        arithmetic='Exact sum of dyadic BF16 products as rational integers, then nearest-even BF16; no GPU reduction emulation.',
        actual_model_weights_and_BLAS_solution='UNOBSERVED',performance_or_quality='UNASSESSED',GPU_or_network_action=False)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    need=lambda value:P.need(value,'FRESH_REFERENCE_OUTPUT')
    need(not args.out.exists() and not args.out.is_symlink() and '..' not in args.out.parts
         and not any(p.is_symlink() for p in args.out.parents))
    need(not args.out.resolve().is_relative_to('/nix/store') and not args.out.resolve().is_relative_to(PACKET.parent))
    value=references()
    with args.out.open('x') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':value['status'],'selected_channels':[len(r['channels']) for r in value['ranks']],
                      'raw_snapshot_bytes':value['planned_raw_snapshot_bytes']}))
