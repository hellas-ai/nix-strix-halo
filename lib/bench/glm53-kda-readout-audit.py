#!/usr/bin/env python3
"""Pinned safe-gate-v4 readout audit: stdlib/source/saved JSON only; no live calls."""
import argparse
import ast
import hashlib
import json
import math
import random
import struct
from pathlib import Path

G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
FIXTURE = G/'prefill/codex/safe-gate-fixture-v4'
RUN = G/'runs/codex-safe-gate-recurrence-v4'
MANIFEST_SHA = 'e4201d9f5f2f9c82f388568797045c4c672dba397cb4af3b35da34ef7d4b7399'
GPU_REPORT_SHA = 'fe1261443986b3568328d3f09d12c4c212ce286c5b84792dc73476db83146751'
RUNTIME = '/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fp32(value):
    return struct.unpack('<f',struct.pack('<f',value))[0]


def bf16(value):
    """Finite binary32 -> BF16 round-to-nearest, ties-to-even, as a Python float."""
    assert math.isfinite(value)
    bits=struct.unpack('<I',struct.pack('<f',value))[0]
    bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',bits))[0]


def illustration():
    """One unchanged state, two readout precisions; not a Triton/WMMA emulator."""
    assert bf16(1+1/256)==1 and bf16(1+3/256)==1+2/128
    assert bf16(-1-1/256)==-1
    rng=random.Random(593128)
    raw_q=[bf16(rng.gauss(0,1)) for _ in range(128)]
    norm=math.sqrt(math.fsum(value*value for value in raw_q)+1e-6)
    q=[fp32(fp32(value/norm)*128**-.5) for value in raw_q]
    for index in range(8192):
        state=[fp32(rng.gauss(0,32)) for _ in range(128)]
        exact_read=fp32(math.fsum(fp32(x*y) for x,y in zip(state,q,strict=True)))
        narrow_read=fp32(math.fsum(fp32(bf16(x)*y) for x,y in zip(state,q,strict=True)))
        outputs=[bf16(exact_read),bf16(narrow_read)]
        if abs(outputs[0]-outputs[1])==.0625:
            assert 8<=abs(outputs[0])<16 and 8<=abs(outputs[1])<16
            return {'kind':'CPU_ARITHMETIC_ILLUSTRATION_ONLY','seed':593128,'row_index':index,
                'K':128,'state_scale':32,'state_identical':True,'state_updated':False,
                'same_FP32_query':True,'sole_varied_site':'FP32 state versus BF16-rounded readout copy',
                'state_bytes_sha256':hashlib.sha256(struct.pack('<128f',*state)).hexdigest(),
                'unrounded_readouts':[exact_read,narrow_read],'BF16_outputs':outputs,
                'BF16_gap':abs(outputs[0]-outputs[1]),'BF16_ULPs':1,
                'limitations':'Different synthetic data from v4; math.fsum of FP32 products is not the GPU reduction, dot, FMA or compiler implementation. No recurrence/cache/model/ISA emulation.'}
    raise AssertionError('No unchanged-state readout illustration found')


def sites(root,relative,function,anchors):
    path=root/relative;text=path.read_text();tree=ast.parse(text)
    nodes=[node for node in ast.walk(tree) if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name==function]
    assert len(nodes)==1,(relative,function)
    node=nodes[0];lines=text.splitlines();result=[]
    for anchor in anchors:
        matches=[i for i in range(node.lineno-1,node.end_lineno) if anchor in lines[i]]
        assert matches,(relative,function,anchor)
        result.append({'line':matches[0]+1,'source':lines[matches[0]].strip()})
    return {'relative_path':relative,'sha256':digest(path),'function':function,'sites':result}


def audit(fixture,run,interpretation):
    assert digest(fixture/'manifest.json')==MANIFEST_SHA
    manifest=json.loads((fixture/'manifest.json').read_text())
    for name,expected in manifest['files'].items():assert digest(fixture/name)==expected,name
    plan=json.loads((fixture/'plan.json').read_text());assert plan['runtime']==RUNTIME
    assert digest(fixture/'plan.json')==manifest['plan_sha256']
    assert digest(fixture/'remote-helper.py')==manifest['helper_sha256']
    root=Path(RUNTIME)/'lib/python3.13/site-packages/sglang'
    for name,row in plan['source_inventory'].items():assert digest(root/name)==row['sha256'],name
    copied=json.loads((run/'frozen-sha256.json').read_text())
    for name,expected in copied.items():
        if name.startswith('fixture/'):assert digest(run/name)==expected,name
    assert digest(run/'gpu.json')==GPU_REPORT_SHA
    observed=json.loads((run/'gpu.json').read_text());assert observed['runtime']==RUNTIME
    review=json.loads(interpretation.read_text())
    assert review['input_sha256']['gpu.json']==GPU_REPORT_SHA
    assert review['frozen_manifest_sha256']==MANIFEST_SHA
    assert review['coverage']=='COMPLETE' and review['reported_positive_and_negative_comparison_finiteness']=='ALL_REPORTED_FINITE'
    assert review['same_arithmetic_checkpoint_bits']=='EXACT'
    reports=[]
    for row in observed['generic_reference_reports']:
        first=row['per_prefix'][0];ext=row['extend_prefixes'][0]
        assert first['prefix']==ext['prefix']==1
        state=ext['state_extend_vs_FP64'];out=ext['output_extend_vs_FP64']
        assert state['finite'] and out['finite'] and state['elements']==16*128*128
        assert all(ext[key]['different_bits']==0 for key in ('conv_extend_vs_update','conv_history_extend_vs_update'))
        # All reported output/reference values are below 16 in magnitude, so
        # a BF16 RNE store contributes at most 0.03125 absolute rounding error.
        assert out['reference_max_abs']+out['max_abs']<16
        final_store_bound=.03125
        lower=max(0,out['max_abs']-final_store_bound)
        assert lower>state['max_abs']
        reports.append({'layer':row['layer'],'raw_gate_dtype':row['raw_gate_dtype'],
            'state_extend_vs_generic_relative_l2':ext['state_extend_vs_generic_common_QKV']['relative_l2'],
            'state_extend_vs_FP64_max_abs':state['max_abs'],
            'output_extend_vs_generic_max_abs':ext['output_extend_vs_generic_common_QKV']['max_abs'],
            'output_generic_vs_FP64_max_abs':first['common_QKV_generic_output_vs_FP64']['max_abs'],
            'output_extend_vs_FP64_max_abs':out['max_abs'],
            'pure_final_BF16_RNE_store_error_bound':final_store_bound,
            'minimum_pre_store_output_error_vs_FP64':lower,
            'same_normalized_query_readout_error_from_compared_state_alone_upper_bound':state['max_abs'],
            'bound_derivation':'For each state[V,K] row: |deltaH dot q / sqrt(K)| <= max(abs(deltaH)), since ||q||2<=1. Triangle inequality removes at most 0.03125 BF16 RNE store error. This hypothetical same-query final-state readout is not the actual extend readout.',
            'conv_outputs_and_history_exact':True,'model_state_sample':False})
    assert {(row['layer'],row['raw_gate_dtype']) for row in reports}=={(0,'torch.bfloat16'),(0,'torch.float32'),(22,'torch.bfloat16'),(44,'torch.bfloat16')}
    prefix='kernels/ops/attention/fla/'
    source_sites=[
        sites(root,'srt/layers/attention/linear/kernels/kda_triton.py','decode',['use_qk_l2norm_in_kernel=True','lower_bound=lower_bound']),
        sites(root,'srt/layers/attention/linear/kernels/kda_triton.py','extend',['use_qk_l2norm_in_kernel=True','beta_is_raw=beta_is_raw']),
        sites(root,prefix+'fused_sigmoid_gating_recurrent.py','fused_sigmoid_gating_delta_rule_update_kernel',[
            'b_q = tl.load(p_q','b_h += tl.load(p_h0','b_q = b_q /','b_q = b_q * scale',
            'b_h *= tl.exp(b_g[:, None])','b_v -= tl.sum','b_h += b_k[:, None]','b_o = tl.sum','tl.store(p_o']),
        sites(root,prefix+'fused_sigmoid_gating_recurrent.py','fused_sigmoid_gating_delta_rule_update',[
            'scale = k.shape[-1] ** -0.5','o = q.new_empty']),
        sites(root,prefix+'l2norm.py','l2norm_fwd',['y = torch.empty_like(x)','D <= 512']),
        sites(root,prefix+'l2norm.py','l2norm_fwd_kernel',['b_y = b_x /','tl.store(p_y']),
        sites(root,prefix+'kda.py','chunk_kda',['q = l2norm_fwd','k = l2norm_fwd','beta = beta.float().sigmoid()']),
        sites(root,prefix+'kda.py','chunk_kda_fwd',['_small_grid =','fuse_diagonal=_small_grid','use_exp2=True','o=v']),
        sites(root,prefix+'chunk_delta_h.py','chunk_gated_delta_rule_fwd_h',['h = k.new_empty','v_new = torch.empty_like(u)']),
        sites(root,prefix+'chunk_delta_h.py','chunk_gated_delta_rule_fwd_kernel_h_blockdim64',[
            'tl.store(p_h1','b_v = tl.dot','tl.store(p_v, b_v.to','b_h1 += tl.trans','tl.store(p_ht']),
        sites(root,prefix+'kda.py','chunk_gla_fwd_kernel_o',[
            'b_q = (b_q * scale).to(b_q.dtype)','b_qg = (b_q * exp2(b_g)).to(b_q.dtype)',
            'tl.dot(b_qg, tl.trans(b_h).to(b_qg.dtype))','b_A = tl.where','b_o += tl.dot(b_A','tl.store(p_o']),
        sites(root,prefix+'chunk_intra.py','chunk_kda_fwd_intra',['Aqk = torch.zeros','w = torch.empty_like(k)','u = torch.empty_like(v)']),
        sites(root,prefix+'chunk_intra.py','chunk_kda_fwd_kernel_inter_solve_fused',[
            'b_Ai00_h = b_Ai00.to','b_vb0 =','b_kb0 =','tl.store(p_u0','tl.store(p_w0']),
        sites(root,prefix+'kda.py','kda_gate_chunk_cumsum_vector_kernel',['b_gate = lower_bound','b_o = tl.cumsum','b_o *= scale']),
    ]
    helper=sites(fixture,'remote-helper.py','recurrent_run',['seed=random','kernel=TritonKDAKernel()','result=kernel.decode','out,_=kernel.extend'])
    gates=sites(fixture,'remote-helper.py','controlled_gates',['gates=torch.tensor','betas=torch.tensor'])
    return {'schema':1,'scope':'Installed-source arithmetic audit plus saved synthetic-fixture metrics; not captured model state, PM4 proof, numerical tolerance pass or GPU attribution experiment',
        'runtime':RUNTIME,'GPU_imported_or_initialized':False,'SSH_API_service_calls':False,
        'input_hashes':{'manifest':MANIFEST_SHA,'plan':manifest['plan_sha256'],'helper':manifest['helper_sha256'],
            'gpu.json':GPU_REPORT_SHA,'root_interpretation':digest(interpretation)},
        'all_frozen_files_and_20_installed_sources_verified':len(plan['source_inventory'])==20,
        'source_inventory':plan['source_inventory'],'source_sites':source_sites,'fixture_sites':[helper,gates],
        'observed_prefix1':reports,'first_beta_from_frozen_control':1/(1+math.exp(10)),
        'source_derived_conclusion':'Extend output uses BF16 chunk-entry h and multiply-rounded BF16 q, not the final FP32 pool state that the fixture compares. Generic decode keeps normalized/scaled q and recurrent state FP32 until the BF16 output store.',
        'data_derived_conclusion':'Prefix1 extend-vs-FP64 errors exceed the pure final BF16 RNE-store bound and exceed a hypothetical same-query readout error from the compared final FP32 states. This establishes additional pre-store arithmetic difference in this fixture; individual-site contributions are unmeasured.',
        'remaining_source_differences':['BF16 normalized k and w/u/Aqk/v_new materialization','FP32 gate cumsum in log2 space plus exp2 versus direct exp','Matrix-dot and split intra/inter output accumulation versus recurrent FP32 reduction; exact compiler/ISA rounding and association not audited'],
        'no_elementwise_one_ULP_claim_from_saved_maxima':True,
        'illustration':illustration(),
        'next_discriminating_control_proposal':'If parent later authorizes a separate fixture, preserve final states and expose FP32 pre-store output; ablate chunk-entry h rounding and q normalization/scale/gate rounding separately, keeping the other operands fixed. Quantize the saved FP64 reference to BF16 for a final-store-only comparator. No runtime patch or default change is proposed here.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture',type=Path,default=FIXTURE)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--interpretation',type=Path,default=G/'codex/safe-gate-v4-root-interpretation.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=audit(args.fixture,args.run,args.interpretation)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'source_and_input_hashes':'PASS','prefix1_reports':len(result['observed_prefix1']),
        'illustration_BF16_gap':result['illustration']['BF16_gap'],'output':str(args.output),'GPU':False,'live_calls':False}))


if __name__=='__main__':main()
