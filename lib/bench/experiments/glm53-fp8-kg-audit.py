#!/usr/bin/env python3
"""Audit already saved CPU-target IR/ISA; never imports Torch or contacts a node."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

RUNTIME=Path('/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20')
OTHER=Path('/nix/store/zm7d3v2fi4wn4xswc0b5pxsj8wy896gx-sglang-rocm-gfx1151-0.5.20')
BASE=Path('lib/python3.13/site-packages/sglang')
FILES={
    'kernels/ops/moe/fused_moe_triton_kernels.py':'446a841ec1e25df0ebe3b88f2778c469d5479d8beca014f00f25708f12505ded',
    'kernels/ops/moe/glm53_moe_grouped.py':'e369e043c5f8c724c5af2b62ca46fa34fe85e06c6aadb810a1c4f824b5b2c4e3',
    'kernels/ops/quantization/fp8_utils.py':'67dfe9869f2e79250f8cef9a14f1c32cb93cf8f02807f42841411990848881e6',
}
BASELINE_SHA='16a8fb2fe2ba67117f48a815ec42d71e091659dc7d030ed29c140c26ccd89e8e'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def function(path,name):
    text=path.read_text();nodes=[n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name]
    assert len(nodes)==1
    node=nodes[0];first=min([node.lineno]+[d.lineno for d in node.decorator_list])
    return '\n'.join(text.splitlines()[first-1:node.end_lineno])+'\n'


def ir_contract(text,kg):
    layouts=[line for line in text.splitlines() if line.startswith('#blocked')]
    assert '#blocked5 = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 1, 32], warpsPerCTA = [1, 1, 4], order = [2, 1, 0]}>' in layouts
    loop=re.search(r'%acc = scf.for %start = %c0_i32 to %c32_i32 step %c(\d+)_i32 iter_args\(%(\w+) =',text)
    assert loop and int(loop[1])==kg
    dot=re.search(r'%dots_\d+ = "tt.reduce"\([^\n]+\) <\{axis = 2 : i32\}> \(\{(.*?)\}\) : \(tensor<2x(\d+)x128xf32, #blocked5>\)',text,re.S)
    assert dot and int(dot[2])==kg and 'arith.addf' in dot[1] and 'tt.reduce.return' in dot[1]
    constants={m[1]:int(m[2]) for m in re.finditer(r'(%\w+) = arith.constant dense<(\d+)> : tensor<2x1xi32, #blocked>',text)}
    indices=[constants[m[1]] for m in re.finditer(r'%dot_\d+ = tt.gather %dot\[(%\w+)\] \{axis = 1',text)]
    assert indices==list(range(kg)), 'Dot gather order changed'
    add_chain=[(m[1],m[2]) for m in re.finditer(r'(%acc_\d+) = arith.addf (%acc_\d+), %acc_\d+ : tensor<2xf32, #linear>',text)]
    assert len(add_chain)==kg and add_chain[0][1]=='%'+loop[2]
    assert all(add_chain[i][1]==add_chain[i-1][0] for i in range(1,kg)), 'Accumulator was reassociated'
    assert 'scf.yield '+add_chain[-1][0] in text
    return dict(KG=kg,dot_extent=128,dot_axis=2,dot_layout=layouts[-1],
                ordered_local_group_gathers=indices,serial_accumulator_steps=kg,
                global_group_order=list(range(32)),loop_trips=32//kg,
                scale_mask_reduction_extent=kg,layouts=layouts)


def stats(lines):
    instructions=[line.strip() for line in lines if line.strip() and not line.strip().startswith(('.', ';'))
                  and not line.strip().endswith(':')]
    ops=[line.split()[0] for line in instructions]
    return dict(valu_instruction_bundles=sum(x.startswith('v_') for x in ops),
                salu_instructions=sum(x.startswith('s_') for x in ops),
                lds_instructions=sum(x.startswith('ds_') for x in ops),
                vmem_load_instructions=sum(x.startswith(('global_load','buffer_load')) for x in ops),
                scratch_instructions=sum('scratch_' in x for x in ops))


def isa_contract(text,kg):
    lines=text.splitlines();head=[(i,re.match(r'(\.LBB\w+):',line)[1]) for i,line in enumerate(lines) if 'Inner Loop Header' in line]
    assert len(head)==1
    first,label=head[0];ends=[i for i,line in enumerate(lines) if i>first and re.search(r'\bs_cbranch_\w+ '+re.escape(label)+r'$',line)]
    assert len(ends)==1
    body='\n'.join(lines[first:ends[0]+1]);count=stats(body.splitlines())
    # Accumulator register is written by the final ordered FMA before backedge.
    fmas=re.findall(r'v_(?:dual_)?fma\w*_f32(?:_\w+)?\s+(v\d+)',body)
    accumulator=fmas[-1];acc_count=fmas.count(accumulator)
    assert acc_count==kg and len(fmas)-acc_count==2*kg
    for field in ('vgpr_count','sgpr_count','vgpr_spill_count','private_segment_fixed_size','group_segment_fixed_size'):
        match=re.search(r'\.'+field+r':\s*(\d+)',text);assert match
        count[field]=int(match[1])
    assert count['scratch_instructions']==count['vgpr_spill_count']==count['private_segment_fixed_size']==0
    compiler={}
    for key in ('codeLenInByte','NumVgprs','TotalNumSgprs','VGPRBlocks','SGPRBlocks','NumVGPRsForWavesPerEU','NumSGPRsForWavesPerEU','Occupancy'):
        match=re.search(r'^; '+key+r'\s*[:=]\s*(\d+)',text,re.M);assert match
        compiler[key]=int(match[1])
    body_counts={k:v for k,v in count.items() if k.endswith(('instructions','bundles'))}
    return dict(body_start_line=first+1,backedge_line=ends[0]+1,loop_trips=32//kg,
                static_loop_body=body_counts,body_instruction_count_times_trips={k:v*(32//kg) for k,v in body_counts.items()},
                metadata={k:v for k,v in count.items() if k not in body_counts},
                compiler_resource_report=compiler,
                occupancy_scope='Compiler-reported static occupancy limit, not measured achieved occupancy or performance.',
                accumulator_FMA_per_trip=acc_count,accumulator_FMA_all32groups=acc_count*(32//kg),
                dot_FMA_per_trip=len(fmas)-acc_count,dot_FMA_all32groups=(len(fmas)-acc_count)*(32//kg),
                denominator_scope='ISA main-body instruction bundles times exact32-group trip count for non-skipped routes; not measured dynamic execution, instruction latency, occupancy or bandwidth.')


def audit(p):
    assert sha(p/'baseline.py')==BASELINE_SHA
    source_pins=[]
    for relative,pin in FILES.items():
        for runtime in (RUNTIME,OTHER):
            path=runtime/BASE/relative;assert sha(path)==pin
            source_pins.append(dict(path=str(path),sha256=pin))
    common='import triton\nimport triton.language as tl\n\n'+function(RUNTIME/BASE/'kernels/ops/quantization/fp8_utils.py','widen_e4m3fn_to_fp32')+'\n'
    kernel=function(RUNTIME/BASE/'kernels/ops/moe/fused_moe_triton_kernels.py','_gfx1151_fp8_moe_gemv')
    assert (p/'baseline.py').read_text().startswith(common+kernel)
    contracts={}
    for name,kg in (('baseline',16),('kg8',8)):
        contracts[name]=dict(ir=ir_contract((p/(name+'.ttgir')).read_text(),kg),isa=isa_contract((p/(name+'.s')).read_text(),kg))
    assert contracts['baseline']['ir']['layouts']==contracts['kg8']['ir']['layouts']
    compiled=json.loads((p/'compile.json').read_text());kg8=json.loads((p/'kg8-compile.json').read_text())
    assert compiled['GPU_initialized'] is False and kg8['GPU_initialized'] is False
    assert compiled['target']==kg8['target']=='hip/gfx1151/wave32'
    assert compiled['options']==kg8['options']==dict(num_warps=4,num_stages=1)
    original=next(r for r in compiled['results'] if r['name']=='baseline')
    packed=next(r for r in compiled['results'] if r['name']=='packed')
    assert original['source_sha256']==kg8['source_sha256']==BASELINE_SHA
    for name,record in [('baseline',original),('kg8',kg8),('packed',packed)]:
        assert sha(p/(name+'.s'))==record['asm_sha256']
    return dict(schema='GLM53_FP8_KG_SOURCE_IR_ISA_V1',status='CPU_SOURCE_IR_ISA_FEASIBLE_NATIVE_UNTESTED',
                gpu_initialized=False,source_pins=source_pins,source_same_both_KG_lanes=BASELINE_SHA,
                contracts=contracts,compile_target='hip/gfx1151/wave32',compile_options=compiled['options'],
                packed_loader=dict(status='DISCARDED_NO_NATIVE_RUN',original_static=original,candidate_static=packed,
                    reason='Same50 static VMEM loads; VGPR102→130 and VALU1072→1093. Duplicated word addresses remain in the unchanged sparse K layout.',
                    hazards=['uint32 base/row alignment and full4-byte in-bounds access','Little-endian code-byte extraction','Reinterpretation alias/dtype contract','Do not extend to arbitrary strides/masked tails']),
                pins={name:sha(p/name) for name in ('baseline.py','packed.py','compile.py','compile-kg8.py','compile.json','kg8-compile.json','kg-check.py','kg-cpu.json',
                    'baseline.s','baseline.ttgir','baseline.ttir','baseline.llir','kg8.s','kg8.ttgir','kg8.ttir','kg8.llir','packed.s','packed.ttgir','packed.llir')},
                limits=['Identical dot128 source/IR context and ascending group chain are necessary but not generated native bitwise proof.',
                        'KG16 combines each scale with15 positive zeros; KG8 combines with7. Both normalize negative zero; NaN payload behavior needs native comparison.',
                        'FP8 finite products are exactly representable in FP32; scale multiplication and accumulator FMAs must still be qualified directly.',
                        'Register decrease93 versus102 may help allocation; actual occupancy/cache/stalls and latency are unmeasured.',
                        '228GB/s is inherited PLAN.md streaming evidence whose raw trace was not independently requalified;205/241.5 are unqualified alternate references. No physical-ceiling percentage asserted.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();assert not args.out.exists(),'Never overwrite completed evidence'
    report=audit(args.artifacts);args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],sha256=sha(args.out))))
if __name__=='__main__':main()
