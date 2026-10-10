#!/usr/bin/env python3
"""Compile a host-only discriminator against the pinned patched library; never run it."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROCM=Path('/nix/store/53gwy1bpnnfy0zkwqjd2q7s8klrky4lx-therock-rocm-sdk-gfx1151-10.0.0')
RDMA=Path('/nix/store/0nh7cq00nq607dyfh909ldfzj48xhnpi-rdma-core-usb4-64.0')
READELF=Path('/nix/store/zyqqinydzjhydl58dr5gpw2s5adqcmsc-binutils-wrapper-2.46/bin/readelf')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    profile=json.loads((HERE/'library-profile.json').read_text());library=Path(profile['library'])
    assert sha(library/'lib/libmscclpp.so.0')==profile['library_sha256']
    assert sha(profile['derivation'])==profile['derivation_sha256']
    assert all(sha(n)==pin for n,pin in profile['patches'].items())
    src=Path(profile['source']);out=args.out.resolve();out.mkdir(exist_ok=False)
    compiler=ROCM/'bin/therock-hip-clang++'
    command=[str(compiler),'-x','hip','--cuda-host-only','-std=c++17','-O2','-D__HIP_PLATFORM_AMD__=1',
        f'-I{library}/include',f'-I{ROCM}/include',str(HERE/'tcp-bootstrap.cpp'),
        '-o',str(out/'tcp-bootstrap'),'-Wl,--export-dynamic',f'-L{library}/lib','-lmscclpp',
        f'-L{ROCM}/lib','-lamdhip64','-ldl',f'-Wl,-rpath,{library}/lib',
        f'-Wl,-rpath,{ROCM}/lib',f'-Wl,-rpath,{RDMA}/lib']
    env=dict(os.environ,HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',ROCP_TOOL_LIBRARIES='',PYTHONDONTWRITEBYTECODE='1')
    with (out/'compile.log').open('wb')as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env)
    assert result.returncode==0,'HOST_COMPILE_FAILED'
    assert b'__hipRegisterFatBinary' not in (out/'tcp-bootstrap').read_bytes()
    elf={}
    for name,path in [('executable',out/'tcp-bootstrap'),('library',library/'lib/libmscclpp.so.0')]:
        data=subprocess.check_output([str(READELF),'-d',str(path)])
        (out/(name+'-dynamic.txt')).write_bytes(data);elf[name]={'path':str(path),'sha256':sha(path),'dynamic_sha256':sha(out/(name+'-dynamic.txt'))}
    references=subprocess.check_output(['nix-store','-q','--requisites',str(library)]).decode().splitlines()
    receipt={'schema':'GLM53_MSAR_TCP_BOOTSTRAP_CPU_COMPILE_V3','status':'PASS_CPU_COMPILE_ONLY',
        'sources':{n:sha(HERE/n)for n in ('tcp-bootstrap.cpp','bootstrap-records.py','build-bootstrap-local.py','library-profile.json')},
        'outputs':{'tcp-bootstrap':sha(out/'tcp-bootstrap')},'compiler_sha256':sha(compiler),
        'library':str(library/'lib/libmscclpp.so.0'),'library_sha256':profile['library_sha256'],
        'producer_sources':{str(src/n):sha(src/n)for n in ('src/core/bootstrap/bootstrap.cc',
            'src/core/bootstrap/socket.cc','src/core/errors.cc','src/core/unix_socket.cc')},
        'library_build_profile':profile,'elf_dynamic':elf,'library_closure_store_paths':sorted(references),
        'header_pins':{str(p.relative_to(library)):sha(p) for p in sorted((library/'include').rglob('*')) if p.is_file()},
        'command':command,'generated_outputs_executed':False,'no_device_code_registration_in_executable':True,
        'peer_connectivity':'UNASSESSED','gpu_rdma_correctness':'UNASSESSED','performance':'UNMEASURED'}
    (out/'compile-receipt.json').write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'out':str(out),'receipt_sha256':sha(out/'compile-receipt.json'),'status':receipt['status']},sort_keys=True))
if __name__=='__main__':main()
