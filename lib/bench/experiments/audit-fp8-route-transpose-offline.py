#!/usr/bin/env python3
"""Review saved CPU-target transpose compilation, without Torch or Triton."""
import argparse,hashlib,importlib.util,json,pathlib,re,sys
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).parent
PRIOR_SHA='312a38dd9a230bec00ed2eaeeedda88a29284bf2983a530a2e5670618046737e'
CPU_PROBE_SHA='a5586f557335cdc7a867dbde9444f210b8eeede81f59a5d7e92e1dad2c8d02b1'
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def need(value,message):
    if not value:raise ValueError(message)
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def matching_IR(original,candidate,path,stage):
    """Undo only axes and source filename; require the entire IR to match."""
    candidate=candidate.replace(str(path/'transposed.py'),str(path/'baseline.py')).replace('filename: "transposed.py"','filename: "baseline.py"')
    if stage in ('ttir','ttgir'):
        need(candidate.count('tt.get_program_id x')==candidate.count('tt.get_program_id y')==1,'Changed MLIR program ID coverage')
        candidate=candidate.replace('tt.get_program_id x','tt.get_program_id __route_axis__').replace('tt.get_program_id y','tt.get_program_id x').replace('tt.get_program_id __route_axis__','tt.get_program_id y')
    elif stage=='llir':
        need(candidate.count('llvm.amdgcn.workgroup.id.x')==candidate.count('llvm.amdgcn.workgroup.id.y')==2,'Changed LLVM workgroup intrinsic coverage')
        candidate=candidate.replace('llvm.amdgcn.workgroup.id.x','llvm.amdgcn.workgroup.id.__route_axis__').replace('llvm.amdgcn.workgroup.id.y','llvm.amdgcn.workgroup.id.x').replace('llvm.amdgcn.workgroup.id.__route_axis__','llvm.amdgcn.workgroup.id.y')
    else:raise ValueError('Unsupported IR level')
    need(original==candidate,'IR changed beyond the two axes/debug source filename')
    return dict(level=stage,status='COMPLETE_IR_EQUAL_AFTER_ONLY_AXIS_FILENAME_NORMALIZATION',normalized_sha256=hashlib.sha256(original.encode()).hexdigest())

def audit(path):
    prior_path=HERE/'audit-fp8-blockn-offline.py'
    need(sha(prior_path)==PRIOR_SHA,'Reviewed structural IR/ISA auditor changed')
    prior=load(prior_path,'transpose_prior_ir_audit');contract=load(HERE/'glm53-fp8-route-transpose-contract.py','transpose_local_source_contract')
    need(sha(HERE/'glm53-fp8-blockn-offline.py')==CPU_PROBE_SHA,'Reviewed CPU metadata extraction source changed')
    cpu_probe=load(HERE/'glm53-fp8-blockn-offline.py','transpose_saved_assembly_summary')
    compiled=json.loads((path/'compile.json').read_text())
    need(compiled['status']=='OFFLINE_COMPILE_COMPLETE_NATIVE_UNTESTED' and compiled['GPU_initialized'] is False and compiled['Triton_driver_selected'] is False,'Not a CPU-only compile')
    need(compiled['target']=='hip/gfx1151/wave32' and compiled['options']==dict(num_warps=4,num_stages=1),'Changed compiler target/options')
    need(compiled['geometry']==dict(N=1024,K=4096,AS_M=32,AS_K=1,TOP_K=8,MUL_ROUTE=False,BLOCK_N=2,KG=16,SKIP_ZERO_ROUTE=False),'Changed original BN2/KG16 geometry')
    need(sha(path/'compile.py')==compiled['script_sha256'] and sha(path/'source-contract.py')==compiled['source_contract_sha256']==sha(HERE/'glm53-fp8-route-transpose-contract.py'),'CPU/source-contract source pins changed')
    source=contract.source_contract((path/'baseline.py').read_text(),(path/'transposed.py').read_text())
    need(source==compiled['source_contract'],'Copied source contract changed')
    rows=[];cache={}
    for meta_path in (path/'compiler-cache').rglob('_gfx1151_fp8_moe_gemv.json'):
        assembly=meta_path.with_suffix('.amdgcn')
        if assembly.exists():cache[sha(assembly)]=(meta_path,json.loads(meta_path.read_text()))
    need([r['lane'] for r in compiled['records']]==['baseline','transposed'],'Wrong compile lanes')
    for record in compiled['records']:
        name=record['lane'];need(sha(path/(name+'.py'))==record['source_sha256'],'Kernel source changed')
        for name_,pin in record['artifacts'].items():need(sha(path/name_)==pin,'Saved IR/ISA changed')
        actual=cpu_probe.assembly_summary((path/(name+'.s')).read_text())
        need(all(record[key]==actual[key] for key in actual),'Resource/instruction receipt differs from actual ISA')
        mpath,m=cache[record['artifacts'][name+'.s']]
        need(type(m['shared']) is int and m['shared']==record['dynamic_shared_bytes'],'Actual compiled metadata shared bytes differ')
        need(record['metadata']['vgpr_spill_count']==record['metadata']['sgpr_spill_count']==record['metadata']['private_segment_fixed_size']==0,'Native target compile spills')
        rows.append(dict(lane=name,compiler=record['compiler'],metadata=record['metadata'],dynamic_shared_bytes=record['dynamic_shared_bytes'],
                         TTGIR=prior.ir_contract((path/(name+'.ttgir')).read_text(),2),LLVM=prior.llvm_contract((path/(name+'.llir')).read_text(),2),
                         ISA=prior.isa_contract((path/(name+'.s')).read_text(),2),whole_function_static_instruction_counts=record['whole_function_static_instruction_counts'],artifacts=record['artifacts'],
                         compiler_metadata_pin=dict(path=str(mpath),sha256=sha(mpath))))
    equality=[matching_IR((path/('baseline.'+stage)).read_text(),(path/('transposed.'+stage)).read_text(),path,stage) for stage in ('ttir','ttgir','llir')]
    for key in ('NumVgprs','VGPRBlocks','Occupancy','codeLenInByte'):
        need(rows[0]['compiler'][key]==rows[1]['compiler'][key],'Changed selected compiler resource')
    need(rows[0]['dynamic_shared_bytes']==rows[1]['dynamic_shared_bytes']==128,'Changed compiled dynamic shared memory')
    need(rows[0]['ISA']==rows[1]['ISA'] and rows[0]['whole_function_static_instruction_counts']==rows[1]['whole_function_static_instruction_counts'],'Changed static instruction structure/counts')
    return dict(schema='GLM53_FP8_ROUTE_TRANSPOSE_OFFLINE_FEASIBILITY_V1',status='AXES_ONLY_SOURCE_AND_COMPLETE_IR_CONTRACTS_NATIVE_UNTESTED',
                artifacts=str(path),compile_receipt_sha256=sha(path/'compile.json'),compile_script_sha256=sha(path/'compile.py'),source_contract_sha256=sha(path/'source-contract.py'),
                reviewed_IR_ISA_auditor_sha256=PRIOR_SHA,source_contract=source,complete_IR=equality,records=rows,
                mappings=[contract.mapping_contract(n,m*8) for n in (128,256,1024,4096) for m in (1,2,4,8)],
                GPU_initialized=False,Triton_driver_selected=False,live_actions=False,native_equivalence='UNMEASURED',performance='UNMEASURED',
                recommendation='Bounded original BN2 versus axis-transposed BN2 native95 and captured16-group control; gather OFF and KG16 remain separate unchanged variables',
                unchanged_logical_work=dict(tile_outputs=2,workgroups_per_route=512,weight_bytes_per_route=4194304,scope='N1024/K4096 logical weights/workgroups; not physical transactions'),
                limits=['SGPR54→52 compiler allocation difference is not a measured bottleneck or performance cause',
                        'No hardware workgroup dispatch order, cache locality, dynamic traffic or occupancy claim',
                        'Compile covers one declared compact-scale/skipOFF gate-up specialization; native95 covers other required masks/strides and shapes',
                        'Permutation independence requires nonaliasing outputs versus read inputs',
                        'Complete normalized IR equality is not actual native bit equality or timing',
                        'No installed/runtime/default change, full-model numerical quality, end-to-end gain or physical roofline'])

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--artifacts',type=pathlib.Path,required=True);parser.add_argument('--out',type=pathlib.Path,required=True);args=parser.parse_args()
    report=audit(args.artifacts)
    with args.out.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=report['status'],sha256=sha(args.out))))
if __name__=='__main__':main()
