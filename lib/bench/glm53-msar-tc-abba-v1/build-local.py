#!/usr/bin/env python3
"""Compile only the TC-selectable bench; retain the proven two-shot library."""
import argparse, hashlib, json, os, shutil, subprocess
from pathlib import Path
HERE = Path(__file__).resolve().parent
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE = G/'codex/msar-native-b61p-offline-build-v2'
BASE_RECEIPT = '6c71c981eace5df36654d4f399c3f98bccda28b11df2276fabba05e3f8fa28b2'
ROCM = Path('/nix/store/53gwy1bpnnfy0zkwqjd2q7s8klrky4lx-therock-rocm-sdk-gfx1151-10.0.0')
READELF = '/nix/store/zyqqinydzjhydl58dr5gpw2s5adqcmsc-binutils-wrapper-2.46/bin/readelf'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--out',required=True,type=Path);args=a.parse_args()
    out=args.out.absolute();assert not out.exists() and not any(p.is_symlink() for p in (out,*out.parents))
    assert not out.is_relative_to(HERE) and not out.is_relative_to(Path('/nix/store'))
    assert sha(BASE/'compile-receipt.json')==BASE_RECEIPT
    old=json.loads((BASE/'compile-receipt.json').read_text())
    assert old['status']=='PASS_CPU_COMPILE_ONLY' and old['generated_outputs_executed'] is False
    assert sha(BASE/'baseline.so')==old['outputs']['baseline.so']
    assert sha(HERE/'baseline.hip.cpp')==old['sources']['baseline.hip.cpp']
    assert sha(HERE/'proxy-affinity.h')==old['sources']['proxy-affinity.h']
    profile=json.loads((HERE/'library-profile.json').read_text());assert profile==old['library_build_profile']
    assert all(sha(p)==v for p,v in profile['patches'].items())
    library=Path(profile['library']);assert sha(library/'lib/libmscclpp.so.0')==profile['library_sha256']
    assert sha(profile['derivation'])==profile['derivation_sha256']
    compiler=ROCM/'bin/therock-hip-clang++';out.mkdir()
    common=[str(compiler),'-x','hip','-std=c++17','-O2',f'-DMSAR_MSCCLPP_SO="{library}/lib/libmscclpp.so.0"',
        f'-DMSAR_MSCCLPP_SHA="{profile["library_sha256"]}"']
    commands=[common+['--cuda-host-only','-fsyntax-only',str(HERE/'paired-native.hip.cpp')],
        common+['--offload-arch=gfx1151',str(HERE/'paired-native.hip.cpp'),'-o',str(out/'paired-native'),
            f'-L{ROCM}/lib','-lamdhip64','-ldl',f'-Wl,-rpath,{ROCM}/lib']]
    # Compiler processes only. No generated HIP/native output is executed.
    env=dict(os.environ,HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
        ROCP_TOOL_LIBRARIES='',ROCP_TOOL_ATTACH='')
    for key in ('LD_PRELOAD','LD_LIBRARY_PATH','PYTHONPATH'):env.pop(key,None)
    for i,command in enumerate(commands):
        with (out/f'compile-{i}.log').open('xb') as log:
            p=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
        assert p.returncode==0,'CPU_COMPILE_FAILED'
    shutil.copyfile(BASE/'baseline.so',out/'baseline.so')
    elf={}
    for name in ('baseline.so','paired-native'):
        data=subprocess.check_output([READELF,'-d',str(out/name)],timeout=30)
        (out/(name+'.dynamic.txt')).write_bytes(data)
        elf[name]={'path':str(out/name),'sha256':sha(out/name),'dynamic_sha256':sha(out/(name+'.dynamic.txt'))}
    assert str(library).encode() in (out/'baseline.so.dynamic.txt').read_bytes()
    receipt={'schema':'GLM53_MSAR_TC_CPU_COMPILE_V1','status':'PASS_CPU_COMPILE_ONLY',
        'baseline_proven_compile_sha256':BASE_RECEIPT,'baseline_proven_compile_path':str(BASE/'compile-receipt.json'),
        'compiler':{'path':str(compiler),'sha256':sha(compiler)},'commands':commands,
        'library_build_profile':profile,'header_pins':old['header_pins'],'producer_sources':old['producer_sources'],
        'sources':{n:sha(HERE/n) for n in ('baseline.hip.cpp','paired-native.hip.cpp','proxy-affinity.h',
            'shape-profile.json','library-profile.json','build-local.py')},
        'outputs':{n:sha(out/n) for n in ('baseline.so','paired-native')},'elf_dynamic':elf,
        'dependencies':old['dependencies'],'host_syntax_controls_passed':1,
        'generated_outputs_executed':False,'GPU_initialized':False,'max_payload_bytes':131072,
        'requested_ib_traffic_classes':[0,106], 'shapes':{'hidden':4096,'rows':[1,2,3,4],'dtypes':['bf16','f32']},
        'gpu_correctness':'UNASSESSED','performance':'UNMEASURED'}
    (out/'compile-receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':receipt['status'],'receipt_sha256':sha(out/'compile-receipt.json'),'out':str(out)}))
if __name__=='__main__':main()
