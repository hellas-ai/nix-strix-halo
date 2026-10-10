#!/usr/bin/env python3
"""Compile the archived helper for gfx1151; never load or execute its output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'glm53-phase-clock-v1/glm53_phase_clock.hip.cpp'
SOURCE_SHA = '62a79d6c8ab3197fe6dcb60bf705c6d703a0250d595dbf4dd3504f326c5716ab'
SDK = Path('/nix/store/53gwy1bpnnfy0zkwqjd2q7s8klrky4lx-therock-rocm-sdk-gfx1151-10.0.0')
COMPILER = SDK / 'bin/therock-hip-clang++'
READELF = Path('/nix/store/zyqqinydzjhydl58dr5gpw2s5adqcmsc-binutils-wrapper-2.46/bin/readelf')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    out = p.parse_args().out.absolute()
    if '..' in out.parts or out.exists() or any(q.is_symlink() for q in (out, *out.parents)):
        raise RuntimeError('Fresh nonsymlink output required')
    if out.is_relative_to(HERE.parent) or out.is_relative_to(Path('/nix/store')):
        raise RuntimeError('Protected source output')
    assert sha(SOURCE) == SOURCE_SHA
    out.mkdir(mode=0o700)
    env = dict(os.environ, HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
               ROCP_TOOL_LIBRARIES='', ROCP_TOOL_ATTACH='', PYTHONDONTWRITEBYTECODE='1')
    for key in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYTHONPATH'):
        env.pop(key, None)
    common = [str(COMPILER), '-x', 'hip', '-std=c++17', '-O2']
    commands = [common + ['--cuda-host-only', '-fsyntax-only', str(SOURCE)],
        common + ['--offload-arch=gfx1151', '-fPIC', '-shared', '-MD', '-MF', str(out/'headers.d'),
                  str(SOURCE), '-o', str(out/'phase-clock.so'), f'-L{SDK}/lib', '-lamdhip64',
                  f'-Wl,-rpath,{SDK}/lib']]
    for command, name in zip(commands, ('host-syntax.log', 'gfx1151-compile.log')):
        with (out/name).open('xb') as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        if result.returncode:
            raise RuntimeError(name + '_COMPILE_FAILED')
    headers = sorted(set(Path(p) for p in (out/'headers.d').read_text().replace('\\\n', ' ').split()[1:]
                         if p.startswith('/nix/store/') and Path(p).is_file()))
    for flag, name in (('-d', 'elf-dynamic.txt'), ('-Ws', 'elf-symbols.txt'), ('-S', 'elf-sections.txt')):
        with (out/name).open('xb') as log:
            subprocess.run([str(READELF), flag, str(out/'phase-clock.so')], stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=30)
    symbols = (out/'elf-symbols.txt').read_text()
    exports = ['create', 'stamp', 'select', 'snapshot', 'host', 'khz', 'destroy']
    assert all('glm53_clock_' + name in symbols for name in exports)
    dynamic = (out/'elf-dynamic.txt').read_text()
    assert 'libamdhip64' in dynamic and str(SDK/'lib') in dynamic
    receipt = dict(schema='GLM53_PHASE_CLOCK_OFFLINE_BUILD_V1', status='PASS_OFFLINE_COMPILE_ONLY',
        source=dict(path=str(SOURCE), sha256=sha(SOURCE), archived_commit='4eb6c33c9e26c4e19197b9c6547f390e11704f99'),
        compiler=dict(path=str(COMPILER), sha256=sha(COMPILER),
                      clang_path=str((SDK/'lib/llvm/bin/clang++').resolve()), sha256_clang=sha(SDK/'lib/llvm/bin/clang++')),
        sdk=str(SDK), target='gfx1151', commands=commands, header_pins={str(p):sha(p) for p in headers},
        linked_HIP_runtime=dict(path=str(SDK/'lib/libamdhip64.so'), sha256=sha(SDK/'lib/libamdhip64.so')),
        products={p.name:dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size)
                  for p in sorted(out.iterdir()) if p.is_file()}, exports=exports,
        generated_outputs_loaded=False, generated_outputs_executed=False, GPU_initialized=False,
        hardware_counters=False, performance='UNMEASURED', native_correctness='UNASSESSED')
    with (out/'compile-receipt.json').open('x') as f:
        json.dump(receipt,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps(dict(status=receipt['status'],out=str(out),receipt_sha256=sha(out/'compile-receipt.json'))))


if __name__ == '__main__':
    main()
