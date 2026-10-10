#!/usr/bin/env python3
"""Host checks then offline gfx1151 compilation; never execute the outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROCM = Path('/nix/store/53gwy1bpnnfy0zkwqjd2q7s8klrky4lx-therock-rocm-sdk-gfx1151-10.0.0')
RDMA = Path('/nix/store/0nh7cq00nq607dyfh909ldfzj48xhnpi-rdma-core-usb4-64.0')
READELF = Path('/nix/store/zyqqinydzjhydl58dr5gpw2s5adqcmsc-binutils-wrapper-2.46/bin/readelf')
BASELINE = 'fbfc86e322dd0c2a09b3ae7ed56ddea7af93b6ff2fb815ec9869788fe288fb09'
CANDIDATE = '738c8ea2db16ecb8ecb74b4062f23c7e6661667c714f16156e63da2586d193a0'
OBSERVERS = '''
// Bench-only configuration observation; collective kernels are unchanged.
int msar_ib_traffic_class() { return (int)mscclpp::env()->ibTrafficClass; }
const char* msar_env_library_path() {
  Dl_info info{};
  return dladdr((void*)&mscclpp::env, &info) ? info.dli_fname : nullptr;
}
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.absolute()
    assert not out.exists() and not any(p.is_symlink() for p in (out, *out.parents))
    assert not out.is_relative_to(HERE) and not out.is_relative_to(Path('/nix/store'))
    profile = json.loads((HERE / 'library-profile.json').read_bytes())
    library = Path(profile['library'])
    assert sha(library / 'lib/libmscclpp.so.0') == profile['library_sha256']
    assert sha(profile['derivation']) == profile['derivation_sha256']
    assert all(sha(path) == pin for path, pin in profile['patches'].items())
    for source, pin in (('baseline.hip.cpp', BASELINE), ('one-shot.hip.cpp', CANDIDATE)):
        text = (HERE / source).read_text()
        assert text.count(OBSERVERS) == 1
        original = text.replace('#include <mscclpp/env.hpp>\n#include <dlfcn.h>\n', '').replace(OBSERVERS, '')
        assert hashlib.sha256(original.encode()).hexdigest() == pin
    out.mkdir()
    compiler = ROCM / 'bin/therock-hip-clang++'
    common = [str(compiler), '-x', 'hip', '-std=c++17', '-O2', f'-I{library}/include',
              f'-DMSAR_IBV_SO="{RDMA}/lib/libibverbs.so.1"',
              f'-DMSAR_MSCCLPP_SO="{library}/lib/libmscclpp.so.0"',
              f'-DMSAR_MSCCLPP_SHA="{profile["library_sha256"]}"']
    env = dict(os.environ, HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
               PYTHONDONTWRITEBYTECODE='1', ROCP_TOOL_LIBRARIES='', ROCP_TOOL_ATTACH='')
    for key in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYTHONPATH'):
        env.pop(key, None)
    commands = []
    for source in ('baseline.hip.cpp', 'one-shot.hip.cpp', 'paired-native.hip.cpp'):
        command = common + ['--cuda-host-only', '-fsyntax-only', str(HERE / source)]
        commands.append(command)
        with (out / (source + '.host-check.log')).open('xb') as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        assert result.returncode == 0, source + '_HOST_COMPILE_FAILED'
    linking = [f'-L{library}/lib', '-lmscclpp', f'-L{ROCM}/lib', '-lamdhip64',
               f'-Wl,-rpath,{library}/lib', f'-Wl,-rpath,{ROCM}/lib', f'-Wl,-rpath,{RDMA}/lib']
    products = []
    for name, source, extra in (('baseline.so', 'baseline.hip.cpp', []),
                              ('one-shot.so', 'one-shot.hip.cpp', []),
                              ('one-shot-delay.so', 'one-shot.hip.cpp', ['-DMSAR_TEST_DELAY_TICKS=500000'])):
        command = common + ['--offload-arch=gfx1151', '-fPIC', '-shared', *extra,
                            str(HERE / source), '-o', str(out / name), *linking]
        products.append((name, command))
    products.append(('paired-native', common + ['--offload-arch=gfx1151', str(HERE / 'paired-native.hip.cpp'),
        '-o', str(out / 'paired-native'), f'-L{ROCM}/lib', '-lamdhip64', '-ldl', f'-Wl,-rpath,{ROCM}/lib']))
    for name, command in products:
        commands.append(command)
        with (out / (name + '.compile.log')).open('xb') as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        assert result.returncode == 0, name + '_OFFLINE_COMPILE_FAILED'
    elf = {}
    for name, path in [(name, out / name) for name, _ in products] + [('libmscclpp', library / 'lib/libmscclpp.so.0')]:
        data = subprocess.check_output([str(READELF), '-d', str(path)], timeout=30)
        (out / (name + '.dynamic.txt')).write_bytes(data)
        elf[name] = {'path': str(path), 'sha256': sha(path),
                     'dynamic_sha256': sha(out / (name + '.dynamic.txt'))}
        if name.endswith('.so'):
            assert b'libmscclpp.so' in data and str(library).encode() in data
    receipt = {'schema': 'GLM53_MSAR_NATIVE_B61P_CPU_COMPILE_V1', 'status': 'PASS_CPU_COMPILE_ONLY',
        'compiler': {'path': str(compiler), 'sha256': sha(compiler)},
        'library_build_profile': profile,
        'header_pins': {str(p.relative_to(library)): sha(p) for p in sorted((library / 'include').rglob('*')) if p.is_file()},
        'producer_sources': {str(Path(profile['source']) / name): sha(Path(profile['source']) / name)
            for name in ('src/core/bootstrap/bootstrap.cc', 'src/core/bootstrap/socket.cc', 'src/core/errors.cc', 'src/core/unix_socket.cc', 'src/core/env.cpp')},
        'sources': {name: sha(HERE / name) for name in ('baseline.hip.cpp', 'one-shot.hip.cpp',
            'paired-native.hip.cpp', 'proxy-affinity.h', 'library-profile.json', 'build-local.py')},
        'outputs': {name: sha(out / name) for name, _ in products}, 'elf_dynamic': elf,
        'dependencies': {'rocm': str(ROCM), 'rdma': str(RDMA), 'mscclpp': str(library)},
        'commands': commands, 'host_syntax_controls_passed': 3,
        'generated_outputs_executed': False, 'GPU_initialized': False,
        'gpu_correctness': 'UNASSESSED', 'performance': 'UNMEASURED', 'max_payload_bytes': 131072,
        'kernel_sources_before_bench_environment_observers': {'baseline.hip.cpp': BASELINE, 'one-shot.hip.cpp': CANDIDATE},
        'requested_ib_traffic_class': 106, 'traffic_class_scope': 'env()->ibTrafficClass and resolved library path; on-wire classification UNASSESSED'}
    with (out / 'compile-receipt.json').open('x') as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True); stream.write('\n')
    print(json.dumps({'status': receipt['status'], 'receipt_sha256': sha(out / 'compile-receipt.json'), 'out': str(out)}))


if __name__ == '__main__':
    main()
