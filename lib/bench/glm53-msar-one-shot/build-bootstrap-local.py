#!/usr/bin/env python3
"""Compile a host executable against pinned MSCCL++; never execute it."""
import argparse,hashlib,importlib.util,json,os,subprocess,sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SRC=Path('/nix/store/ipfjfbhlpa730gp1g040mfqsx8fwvmw3-source')
LIB_SHA='3e1bba1908ea467c756bec7a2f07d96e2ac7a61a550d7f648fb55c12f19505a8'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    assert sha(HERE/'build-local.py')=='deac7874d42761c41712a4d01293042a18db73cdfeadd42b950bb8e9ca0e68a9'
    spec=importlib.util.spec_from_file_location('msar_original_cpu_builder',HERE/'build-local.py')
    b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    assert sha(b.MSCCLPP/'lib/libmscclpp.so.0')==LIB_SHA
    out=args.out.resolve();out.mkdir(exist_ok=False)
    compiler=b.ROCM/'bin/therock-hip-clang++'
    command=[str(compiler),'-x','hip','--cuda-host-only','-std=c++17','-O2','-D__HIP_PLATFORM_AMD__=1',
        f'-I{b.MSCCLPP}/include',f'-I{b.ROCM}/include',str(HERE/'tcp-bootstrap.cpp'),
        '-o',str(out/'tcp-bootstrap'),'-Wl,--export-dynamic',f'-L{b.MSCCLPP}/lib','-lmscclpp',
        f'-L{b.ROCM}/lib','-lamdhip64','-ldl',f'-Wl,-rpath,{b.MSCCLPP}/lib',
        f'-Wl,-rpath,{b.ROCM}/lib',f'-Wl,-rpath,{b.RDMA}/lib']
    env=dict(os.environ,HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',ROCP_TOOL_LIBRARIES='',PYTHONDONTWRITEBYTECODE='1')
    with (out/'compile.log').open('wb')as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env)
    assert result.returncode==0,'HOST_COMPILE_FAILED'
    assert b'__hipRegisterFatBinary' not in (out/'tcp-bootstrap').read_bytes()
    receipt={'schema':'GLM53_MSAR_TCP_BOOTSTRAP_CPU_COMPILE_V1','status':'PASS_CPU_COMPILE_ONLY',
        'sources':{n:sha(HERE/n)for n in ('tcp-bootstrap.cpp','bootstrap-records.py','build-bootstrap-local.py')},
        'outputs':{'tcp-bootstrap':sha(out/'tcp-bootstrap')},'compiler_sha256':sha(compiler),
        'library':str(b.MSCCLPP/'lib/libmscclpp.so.0'),'library_sha256':LIB_SHA,
        'producer_sources':{str(SRC/n):sha(SRC/n)for n in ('src/core/bootstrap/bootstrap.cc',
            'src/core/bootstrap/socket.cc','src/core/errors.cc','src/core/unix_socket.cc')},
        'command':command,'generated_outputs_executed':False,'no_device_code_registration_in_executable':True,
        'peer_connectivity':'UNASSESSED','gpu_rdma_correctness':'UNASSESSED','performance':'UNMEASURED'}
    (out/'compile-receipt.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'out':str(out),'receipt_sha256':sha(out/'compile-receipt.json'),'status':receipt['status']},sort_keys=True))
if __name__=='__main__':main()
