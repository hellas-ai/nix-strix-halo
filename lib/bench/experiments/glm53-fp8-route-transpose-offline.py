#!/usr/bin/env python3
"""Explicit gfx1151 CPU compile; device initialization or driver access aborts."""
import argparse,hashlib,importlib.util,json,os,pathlib,shutil,sys
sys.dont_write_bytecode=True
HERE=pathlib.Path(__file__).parent
G=pathlib.Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F=G/'prefill/codex/fp8-blockn-graph-fixture-v1'
HELPER_SHA='4e9240710415d61ed95031fea0ebad6bc8e2cd1111cc42b3e91bf2991a0ca4df'
PRIOR_SHA='a5586f557335cdc7a867dbde9444f210b8eeede81f59a5d7e92e1dad2c8d02b1'
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def forbid_driver(config):
    if config._active is not None or config._default is not None:raise RuntimeError('Device driver already selected')
    def forbidden(*args,**kwargs):raise RuntimeError('Device driver access forbidden during CPU-target compile')
    type(config).active=property(forbidden);type(config).default=property(forbidden)

def compile_both(out):
    if sha(F/'remote-helper.py')!=HELPER_SHA or sha(HERE/'glm53-fp8-blockn-offline.py')!=PRIOR_SHA:
        raise RuntimeError('Reviewed CPU probe/output guards changed')
    contract=load(HERE/'glm53-fp8-route-transpose-contract.py','transpose_source_contract')
    source=contract.source_contract((F/'baseline.py').read_text(),(HERE/'glm53-fp8-route-transposed-kernel.py').read_text())
    guards=load(F/'remote-helper.py','transpose_output_guards');out=guards.fresh_output(out)
    out.mkdir(mode=0o700)
    for old,new in ((F/'baseline.py',out/'baseline.py'),(HERE/'glm53-fp8-route-transposed-kernel.py',out/'transposed.py'),
                    (pathlib.Path(__file__),out/'compile.py'),(HERE/'glm53-fp8-route-transpose-contract.py',out/'source-contract.py')):
        shutil.copyfile(old,new)
    os.environ['TRITON_CACHE_DIR']=str(out/'compiler-cache')
    prior=load(HERE/'glm53-fp8-blockn-offline.py','transpose_prior_cpu_probe')
    import torch
    prior.forbid_gpu(torch)
    import triton
    from triton.runtime import driver
    forbid_driver(driver)
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    constants=dict(N=1024,K=4096,AS_M=32,AS_K=1,TOP_K=8,MUL_ROUTE=False,BLOCK_N=2,KG=16,SKIP_ZERO_ROUTE=False)
    signature=dict(A='*fp8e4nv',B='*fp8e4nv',C='*bf16',As='*fp32',Bs='*fp32',Ids='*i32',Route='*fp32')
    signature.update({key:'constexpr' for key in constants})
    records=[]
    for name in ('baseline','transposed'):
        module=load(out/(name+'.py'),'offline_route_'+name)
        result=triton.compile(ASTSource(module._gfx1151_fp8_moe_gemv,signature,constexprs=constants),target=GPUTarget('hip','gfx1151',32),options=prior.OPTIONS)
        pins={}
        for suffix,key in (('s','amdgcn'),('ttgir','ttgir'),('ttir','ttir'),('llir','llir')):
            path=out/(name+'.'+suffix);path.write_text(result.asm[key]);pins[path.name]=sha(path)
        assert not torch.cuda.is_initialized() and driver._active is None and driver._default is None
        record=dict(lane=name,source_sha256=sha(out/(name+'.py')),artifacts=pins,dynamic_shared_bytes=result.metadata.shared,
                    **prior.assembly_summary(result.asm['amdgcn']))
        records.append(record);print(json.dumps(record),flush=True)
    report=dict(schema='GLM53_FP8_ROUTE_TRANSPOSE_CPU_TARGET_COMPILE_V1',status='OFFLINE_COMPILE_COMPLETE_NATIVE_UNTESTED',
                GPU_initialized=False,Triton_driver_selected=False,device_access_traps='Torch initialization/selection and Triton active/default driver properties',
                target='hip/gfx1151/wave32',options=prior.OPTIONS,geometry=constants,source_contract=source,records=records,
                script_sha256=sha(__file__),source_contract_sha256=sha(HERE/'glm53-fp8-route-transpose-contract.py'),reviewed_CPU_probe_sha256=PRIOR_SHA,
                performance='UNMEASURED',hardware_workgroup_order='UNMEASURED',cache_effect='UNMEASURED')
    guards.fresh_json(out/'compile.json',report);return report

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=pathlib.Path,required=True);args=parser.parse_args();compile_both(args.out)
if __name__=='__main__':main()
