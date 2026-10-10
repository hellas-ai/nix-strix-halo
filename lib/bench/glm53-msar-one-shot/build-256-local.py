#!/usr/bin/env python3
"""Compile only the exact 256-thread derivative; never execute its output."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BUILDER_SHA = 'deac7874d42761c41712a4d01293042a18db73cdfeadd42b950bb8e9ca0e68a9'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path); args = p.parse_args()
    assert sha(HERE / 'build-local.py') == BUILDER_SHA
    spec = importlib.util.spec_from_file_location('msar_original_builder', HERE / 'build-local.py')
    b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
    original = (HERE / 'one-shot.hip.cpp').read_bytes()
    variant = (HERE / 'one-shot-256.hip.cpp').read_bytes()
    old, new = b'constexpr int kThreads = 1024;', b'constexpr int kThreads = 256;'
    assert original.count(old) == 1 and variant == original.replace(old, new)
    out = args.out.resolve(); out.mkdir(exist_ok=False)
    compiler = b.ROCM / 'bin/therock-hip-clang++'
    command = [str(compiler), '-x', 'hip', '--offload-arch=gfx1151', '-std=c++17', '-O2',
        '-fPIC', '-shared', f'-I{b.MSCCLPP}/include',
        f'-DMSAR_IBV_SO="{b.RDMA}/lib/libibverbs.so.1"', str(HERE / 'one-shot-256.hip.cpp'),
        '-o', str(out / 'one-shot-256.so'), f'-L{b.MSCCLPP}/lib', '-lmscclpp',
        f'-L{b.ROCM}/lib', '-lamdhip64', f'-Wl,-rpath,{b.MSCCLPP}/lib',
        f'-Wl,-rpath,{b.ROCM}/lib', f'-Wl,-rpath,{b.RDMA}/lib']
    env = dict(os.environ, HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
        PYTHONDONTWRITEBYTECODE='1', ROCP_TOOL_LIBRARIES='')
    with (out / 'one-shot-256.so.compile.log').open('wb') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    assert result.returncode == 0, 'CPU_COMPILE_FAILED'
    receipt = {'schema': 'GLM53_MSAR_256_CPU_COMPILE_V1', 'status': 'PASS_CPU_COMPILE_ONLY',
        'sources': {name: sha(HERE / name) for name in
            ('build-local.py', 'build-256-local.py', 'one-shot.hip.cpp', 'one-shot-256.hip.cpp')},
        'only_kernel_source_delta': {'from': old.decode(), 'to': new.decode()},
        'outputs': {'one-shot-256.so': sha(out / 'one-shot-256.so')},
        'compiler': {'path': str(compiler), 'sha256': sha(compiler)},
        'dependencies': {'rocm': str(b.ROCM), 'mscclpp': str(b.MSCCLPP), 'rdma': str(b.RDMA)},
        'command': command, 'generated_outputs_executed': False,
        'gpu_correctness': 'UNASSESSED', 'performance': 'UNMEASURED'}
    (out / 'compile-receipt.json').write_text(json.dumps(receipt, sort_keys=True, indent=2) + '\n')
    print(json.dumps({'status': receipt['status'], 'out': str(out),
        'receipt_sha256': sha(out / 'compile-receipt.json')}, sort_keys=True))

if __name__ == '__main__': main()
