#!/usr/bin/env python3
"""Compile the component locally; never execute the generated libraries/bench."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

BASE_SHA = 'fbfc86e322dd0c2a09b3ae7ed56ddea7af93b6ff2fb815ec9869788fe288fb09'
ROCM = Path('/nix/store/53gwy1bpnnfy0zkwqjd2q7s8klrky4lx-therock-rocm-sdk-gfx1151-10.0.0')
MSCCLPP = Path('/nix/store/xfcs6p2a4aqfimb8i2nxb358ak0zmic8-mscclpp-gfx1151-0.9.0')
RDMA = Path('/nix/store/0nh7cq00nq607dyfh909ldfzj48xhnpi-rdma-core-usb4-64.0')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    assert sha(here / 'baseline.hip.cpp') == BASE_SHA
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    compiler = ROCM / 'bin/therock-hip-clang++'
    common = [str(compiler), '-x', 'hip', '--offload-arch=gfx1151', '-std=c++17', '-O2']
    linking = [f'-L{MSCCLPP}/lib', '-lmscclpp', f'-L{ROCM}/lib', '-lamdhip64',
               f'-Wl,-rpath,{MSCCLPP}/lib', f'-Wl,-rpath,{ROCM}/lib', f'-Wl,-rpath,{RDMA}/lib']
    commands = []
    for name, source, extra in [
        ('baseline.so', 'baseline.hip.cpp', []),
        ('one-shot.so', 'one-shot.hip.cpp', []),
        ('one-shot-delay.so', 'one-shot.hip.cpp', ['-DMSAR_TEST_DELAY_TICKS=500000']),
    ]:
        commands.append((name, common + ['-fPIC', '-shared', f'-I{MSCCLPP}/include',
            f'-DMSAR_IBV_SO="{RDMA}/lib/libibverbs.so.1"'] + extra +
            [str(here / source), '-o', str(out / name)] + linking))
    commands.append(('paired-native', common + [str(here / 'paired-native.hip.cpp'),
        '-o', str(out / 'paired-native'), f'-L{ROCM}/lib', '-lamdhip64', '-ldl',
        f'-Wl,-rpath,{ROCM}/lib']))
    env = dict(os.environ, HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
               PYTHONDONTWRITEBYTECODE='1', ROCP_TOOL_LIBRARIES='')
    for name, command in commands:
        with (out / (name + '.compile.log')).open('wb') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            raise SystemExit(f'compile failed: {name}; see its compile.log')
    receipt = {
        'schema': 'GLM53_MSAR_ONE_SHOT_CPU_COMPILE_V1',
        'status': 'PASS_CPU_COMPILE_ONLY',
        'compiler': {'path': str(compiler), 'sha256': sha(compiler)},
        'dependencies': {'rocm': str(ROCM), 'mscclpp': str(MSCCLPP), 'rdma': str(RDMA)},
        'sources': {p.name: sha(p) for p in sorted(here.iterdir()) if p.is_file()},
        'outputs': {name: sha(out / name) for name, _ in commands},
        'commands': [command for _, command in commands],
        'generated_outputs_executed': False,
        'gpu_correctness': 'UNASSESSED', 'performance': 'UNMEASURED',
    }
    (out / 'compile-receipt.json').write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
    print(json.dumps({'status': receipt['status'], 'out': str(out),
                      'receipt_sha256': sha(out / 'compile-receipt.json')}, sort_keys=True))

if __name__ == '__main__':
    main()
