#!/usr/bin/env python3
"""Compile original gather-OFF KG16 BLOCK_N geometry with an explicit CPU target."""
import argparse,hashlib,importlib.util,json,os,pathlib,re,shutil,sys
sys.dont_write_bytecode=True
G=pathlib.Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SOURCE=G/'prefill/codex/fp8-kg-graph-fixture-v2'
BASELINE_SHA='16a8fb2fe2ba67117f48a815ec42d71e091659dc7d030ed29c140c26ccd89e8e'
HELPER_SHA='73498cf50f38a385ac9b1fd5f9bac57ed400e9afc2f7c9d7fa797e079489dfdc'
OPTIONS=dict(num_warps=4,num_stages=1)
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def forbid_gpu(torch):
    assert not torch.cuda.is_initialized()
    def forbidden(*args,**kwargs):raise RuntimeError('GPU initialization/selection forbidden during offline compile')
    for name in ('init','_lazy_init','set_device','is_available'):setattr(torch.cuda,name,forbidden)

def assembly_summary(text):
    keys=('codeLenInByte','NumVgprs','TotalNumSgprs','VGPRBlocks','SGPRBlocks','NumVGPRsForWavesPerEU','NumSGPRsForWavesPerEU','Occupancy')
    compiler={}
    for key in keys:
        match=re.search(r'^; '+key+r'\s*[:=]\s*(\d+)',text,re.M)
        if match:compiler[key]=int(match[1])
    fields={}
    for key in ('vgpr_count','sgpr_count','vgpr_spill_count','sgpr_spill_count','private_segment_fixed_size','group_segment_fixed_size'):
        match=re.search(r'\.'+key+r':\s*(\d+)',text)
        fields[key]=int(match[1]) if match else None
    ops=[line.strip().split()[0] for line in text.splitlines() if line.strip() and not line.strip().startswith(('.', ';')) and not line.strip().endswith(':')]
    instructions=dict(VALU_bundles=sum(s.startswith('v_') for s in ops),SALU_instructions=sum(s.startswith('s_') for s in ops),LDS_instructions=sum(s.startswith('ds_') for s in ops),VMEM_load_instructions=sum(s.startswith(('global_load','buffer_load')) for s in ops),scratch_instructions=sum('scratch_' in s for s in ops))
    return dict(compiler=compiler,metadata=fields,whole_function_static_instruction_counts=instructions,occupancy_scope='Compiler static report only; achieved occupancy and timing unmeasured')

def compile_all(out):
    assert sha(SOURCE/'baseline.py')==BASELINE_SHA and sha(SOURCE/'remote-helper.py')==HELPER_SHA
    guards=load(SOURCE/'remote-helper.py','blockn_output_guards');out=guards.fresh_output(out)
    out.mkdir(mode=0o700);shutil.copyfile(SOURCE/'baseline.py',out/'baseline.py');shutil.copyfile(__file__,out/'compile.py')
    os.environ['TRITON_CACHE_DIR']=str(out/'compiler-cache')
    import torch
    forbid_gpu(torch)
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    kernel=load(out/'baseline.py','original_blockn_offline')
    records=[]
    for block_n in (1,2,4,8):
        const=dict(N=1024,K=4096,AS_M=32,AS_K=1,TOP_K=8,MUL_ROUTE=False,BLOCK_N=block_n,KG=16,SKIP_ZERO_ROUTE=False)
        signature=dict(A='*fp8e4nv',B='*fp8e4nv',C='*bf16',As='*fp32',Bs='*fp32',Ids='*i32',Route='*fp32')
        signature.update({key:'constexpr' for key in const})
        result=triton.compile(ASTSource(kernel._gfx1151_fp8_moe_gemv,signature,constexprs=const),target=GPUTarget('hip','gfx1151',32),options=OPTIONS)
        pins={}
        for suffix,key in (('s','amdgcn'),('ttgir','ttgir'),('ttir','ttir'),('llir','llir')):
            p=out/('blockn'+str(block_n)+'.'+suffix);p.write_text(result.asm[key]);pins[p.name]=sha(p)
        assert not torch.cuda.is_initialized()
        record=dict(BLOCK_N=block_n,geometry=const,artifacts=pins,**assembly_summary(result.asm['amdgcn']))
        records.append(record)
        print(json.dumps(record),flush=True)
    report=dict(schema='GLM53_FP8_BLOCK_N_CPU_TARGET_COMPILE_V1',status='OFFLINE_COMPILE_COMPLETE_NATIVE_UNTESTED',GPU_initialized=False,target='hip/gfx1151/wave32',options=OPTIONS,gather=False,KG=16,source_sha256=BASELINE_SHA,compile_script_sha256=sha(__file__),records=records,limits=['No native execution or timing','Instruction totals must account for tile work and loop trips','Compiler occupancy is not achieved occupancy','No physical bandwidth or model-performance claim'])
    guards.fresh_json(out/'compile.json',report)
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=pathlib.Path,required=True);args=parser.parse_args()
    compile_all(args.out)
if __name__=='__main__':main()
