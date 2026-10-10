#!/usr/bin/env python3
"""Inspect saved BLOCK_N CPU-target IR/ISA without importing Torch or Triton."""
import argparse,collections,hashlib,json,pathlib,re,sys
sys.dont_write_bytecode=True
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def need(condition,message):
    if not condition:raise ValueError(message)

def ir_contract(text,bn):
    layouts=dict(re.findall(r'^(#\w+) = (#ttg\.blocked<[^\n]+>)$',text,re.M))
    dot=re.search(r'%dots_\d+ = "tt.reduce"\([^\n]+\) <\{axis = 2 : i32\}> \(\{(.*?)\}\) : \(tensor<'+str(bn)+r'x16x128xf32, (#\w+)>\)',text,re.S)
    need(dot is not None and 'arith.addf' in dot[1] and 'tt.reduce.return' in dot[1],'Changed dot128 extent/reducer')
    expected='#ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 1, 32], warpsPerCTA = [1, 1, 4], order = [2, 1, 0]}>'
    need(layouts[dot[2]]==expected,'Changed K128 lane/warp grouping')
    loop=re.search(r'%acc = scf.for %start = %c0_i32 to %c32_i32 step %c16_i32 iter_args\(%(\w+) =',text)
    need(loop is not None,'Changed KG16 ascending loop')
    constants={m[1]:int(m[2]) for m in re.finditer(r'(%\w+) = arith.constant dense<(\d+)> : tensor<'+str(bn)+r'x1xi32, #\w+>',text)}
    indices=[constants[m[1]] for m in re.finditer(r'%dot_\d+ = tt.gather %dot\[(%\w+)\] \{axis = 1',text)]
    need(indices==list(range(16)),'Changed group gather order')
    chain=[(m[1],m[2]) for m in re.finditer(r'(%acc_\d+) = arith.addf (%acc_\d+), %acc_\d+ : tensor<'+str(bn)+r'xf32, #\w+>',text)]
    need(len(chain)==16 and chain[0][1]=='%'+loop[1] and all(chain[i][1]==chain[i-1][0] for i in range(1,16)) and 'scf.yield '+chain[-1][0] in text,'Reassociated group accumulator')
    need('fastmath<' not in text,'Unsupported arithmetic flags')
    return dict(dot_extent=128,dot_axis=2,dot_K_layout=expected,group_order=list(range(32)),KG=16,loop_trips=2,serial_accumulator_steps_per_trip=16,
                output_layouts=layouts,scope='Source/TTGIR logical reduction structure; not native bitwise equivalence')

def llvm_contract(text,bn):
    locations={m[1]:(int(m[2]),int(m[3]),re.search(r'inlinedAt: (!\d+)',m[0])) for m in re.finditer(r'(!\d+) = !DILocation\(line: (\d+), column: (\d+),[^\n]*',text)}
    def origin(tag):
        seen=set()
        while tag in locations and tag not in seen:
            seen.add(tag);line,column,next_tag=locations[tag]
            if next_tag:tag=next_tag[1]
            else:return line,column
        return None
    counts=collections.Counter();dpp_float=[];dpp_int=[];acc=[]
    for line in text.splitlines():
        tag=re.search(r'!dbg (!\d+)',line)
        if tag is None:continue
        point=origin(tag[1])
        if point not in ((57,23),(57,16),(70,23),(74,13),(74,20),(74,27)):continue
        op=re.search(r'= (fmul|fadd|load|bitcast)\b',line)
        if op:counts[str(point)+':'+op[1]]+=1
        need(re.search(r'= (?:fmul|fadd) (?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn)\b',line) is None,'Changed LLVM arithmetic flags')
        if point==(57,16) and 'update.dpp.' in line:
            m=re.search(r'@llvm.amdgcn.update.dpp.(f32|i32)\((?:float|i32) poison, (?:float|i32) %[^,]+, i32 (\d+), i32 (\d+), i32 (\d+), i1 (\w+)\)',line)
            need(m is not None,'Unknown dot shuffle format')
            (dpp_float if m[1]=='f32' else dpp_int).append(tuple(m.groups()[1:]))
        if point==(74,13):
            m=re.search(r'(%[-.\w]+) = fadd float (%[-.\w]+), (%[-.\w]+)',line)
            if m:acc.append(tuple(m.groups()))
    need(counts['(57, 23):fmul']==16*bn and counts['(57, 16):fadd']==112*bn,'Changed dot multiply/seven-add structure')
    expected_f=[(str(control),'15','15','true') for control in (280,276,274,273)]
    expected_i=[(str(control),'15','15','true') for control in (354,353)]
    need(dpp_float==expected_f*(16*bn) and dpp_int==expected_i*(16*bn),'Changed warp/interwarp shuffle sequence')
    need(all(counts[str(point)+':'+op]==16 for point,op in (((74,27),'fmul'),((74,20),'fmul'),((74,13),'fadd'))),'Changed scale multiplication/accumulation association')
    need(len(acc)==16 and all(acc[i][1]==acc[i-1][0] for i in range(1,16)),'Changed LLVM serial accumulator chain')
    return dict(dot_products_per_loop=16*bn,dot_adds_per_loop=112*bn,adds_per_dot=7,warp_DPP_sequence=expected_f,interwarp_DPP_sequence=expected_i,
                ordered_scale_multiply_dot_multiply_add_steps=16,accumulator_previous_value_is_left_operand=True,
                origin_instruction_counts=dict(counts),scope='Lowering structure/masks/counts and serial accumulator validated; LDS-address equivalence not fully symbolically proven; native exactness still required')

def isa_contract(text,bn):
    lines=text.splitlines();headers=[(i,re.match(r'(\.LBB\w+):',line)[1]) for i,line in enumerate(lines) if 'Inner Loop Header' in line]
    need(len(headers)==1,'Changed loop structure');start,label=headers[0]
    ends=[i for i,line in enumerate(lines) if i>start and re.search(r'\bs_cbranch_\w+ '+re.escape(label)+r'$',line)]
    need(len(ends)==1,'Changed loop backedge');body='\n'.join(lines[start:ends[0]+1])
    ops=[line.strip().split()[0] for line in body.splitlines() if line.strip() and not line.strip().startswith(('.', ';')) and not line.strip().endswith(':')]
    count=dict(VALU_bundles=sum(op.startswith('v_') for op in ops),SALU_instructions=sum(op.startswith('s_') for op in ops),LDS_instructions=sum(op.startswith('ds_') for op in ops),VMEM_load_instructions=sum(op.startswith(('global_load','buffer_load')) for op in ops),scratch_instructions=sum('scratch_' in op for op in ops))
    fma=re.findall(r'v_(?:dual_)?fma\w*_f32(?:_\w+)?\s+(v\d+)',body)
    need(len(fma)==16*(bn+1) and fma.count(fma[-1])==16,'Changed generated accumulation/dot FMA structure')
    need(count['scratch_instructions']==0,'Scratch instructions in candidate')
    return dict(main_body=count,trip_count=2,main_body_counts_times2={k:2*v for k,v in count.items()},static_bundle_counts_per_output={k:2*v/bn for k,v in count.items()},
                VMEM_opcode_counts=dict(collections.Counter(op for op in ops if op.startswith(('global_load','buffer_load')))),accumulator_FMAs_per_trip=16,dot_FMAs_per_trip=16*bn,
                scope='Static main-body instructions with two trips, normalized by tile outputs; predicates/wave execution and dynamic traffic are unmeasured')

def audit(p):
    compiled=json.loads((p/'compile.json').read_text())
    need(compiled['GPU_initialized'] is False and compiled['target']=='hip/gfx1151/wave32' and compiled['options']==dict(num_warps=4,num_stages=1) and compiled['KG']==16 and compiled['gather'] is False,'Unsupported compile scope')
    need(sha(p/'baseline.py')==compiled['source_sha256']=='16a8fb2fe2ba67117f48a815ec42d71e091659dc7d030ed29c140c26ccd89e8e','Original FN/GEMV source changed')
    metadata={}
    for path in (p/'compiler-cache').rglob('_gfx1151_fp8_moe_gemv.json'):
        asm=path.with_suffix('.amdgcn')
        if asm.exists():metadata[sha(asm)]=(path,json.loads(path.read_text()))
    rows=[]
    for record in compiled['records']:
        bn=record['BLOCK_N'];need(bn in (1,2,4,8),'Unexpected tile')
        for name,pin in record['artifacts'].items():need(sha(p/name)==pin,'Saved compiled bytes changed')
        need(record['metadata']['vgpr_spill_count']==record['metadata']['sgpr_spill_count']==record['metadata']['private_segment_fixed_size']==0,'Compiler spill/private memory present')
        mpath,m=metadata[record['artifacts'][f'blockn{bn}.s']]
        rows.append(dict(BLOCK_N=bn,ir=ir_contract((p/f'blockn{bn}.ttgir').read_text(),bn),LLVM=llvm_contract((p/f'blockn{bn}.llir').read_text(),bn),ISA=isa_contract((p/f'blockn{bn}.s').read_text(),bn),
            compiler=record['compiler'],metadata=record['metadata'],dynamic_shared_bytes=m['shared'],compiler_metadata_pin=dict(path=str(mpath),sha256=sha(mpath)),artifacts=record['artifacts'],
            logical_geometry=dict(workgroups_per_route=1024//bn,weight_bytes_per_workgroup=bn*4096,weight_bytes_per_route=1024*4096,activation_bytes_per_workgroup=4096,activation_reads_bytes_per_route_before_cache=4096*1024//bn,scope='Logical array reads and workgroups; not DRAM transactions or measured cache traffic')))
    need([r['BLOCK_N'] for r in rows]==[1,2,4,8],'Incomplete compile sweep')
    return dict(schema='GLM53_FP8_BLOCK_N_OFFLINE_FEASIBILITY_V1',status='STRUCTURAL_CONTRACTS_PRESERVED_NATIVE_UNTESTED',live_actions=False,GPU_initialized=False,
        artifacts=str(p),compile_receipt_sha256=sha(p/'compile.json'),compile_source_sha256=sha(p/'compile.py'),original_source_sha256=sha(p/'baseline.py'),records=rows,
        recommendation=dict(first_candidate_BLOCK_N=4,KG=16,gather=False,reason='Halves workgroups and logical repeated activation reads versus2; preserves inspected dot128 and serial group structure, no spills, smaller resource increase than8.',
            deferred_BLOCK_N1='Doubles workgroups and logical activation reads; larger static main-body work per output despite lower register count.',
            deferred_BLOCK_N8='220VGPRs, compiler occupancy6 and29332-byte code; limited extra normalized instruction savings versus4. Not proven slower; do not advance before4.',
            native_gate='Direct original2 versus original4 finite and NaN-bit exactness before captured timing; declared source/IR checks are not generated native bit proof'),
        limits=['No GPU/native timing or achieved occupancy','LDS-address equivalence not fully symbolically proven','Logical/read instruction counts are not physical DRAM or hardware ceiling','No official288-expert routing capture, model quality, fleet isolation or performance claim'])

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--artifacts',type=pathlib.Path,required=True);parser.add_argument('--out',type=pathlib.Path,required=True);args=parser.parse_args()
    report=audit(args.artifacts)
    with args.out.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(status=report['status'],sha256=sha(args.out),first_candidate_BLOCK_N=4)))
if __name__=='__main__':main()
