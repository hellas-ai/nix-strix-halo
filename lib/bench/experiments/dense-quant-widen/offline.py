#!/usr/bin/env python3
"""Explicit gfx1151 quantizer lowering; GPU initialization/selection is trapped."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUNTIME = Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20')
REUSED = HERE.parent/'fp8-fn-carry/offline.py'
PINS = {'quant-original.py': 'cfa52b3c3c53bfc43b74b97c929225d6d644775d9d057d1dedcd9ac92e7231ad',
        'quant-candidate.py': 'b20fb652d9f090bad373c1410444689e234a47e9b2402211850e63f310fea599'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def main(out):
    out = Path(os.path.abspath(out))
    if out.exists() or not out.parent.is_dir() or '..' in out.parts:
        raise ValueError('Fresh output under an existing parent required')
    if any(p.is_symlink() or (p/'manifest.json').exists() for p in (out, *out.parents)) or out.is_relative_to('/nix/store'):
        raise ValueError('Symlink, frozen fixture or installed output refused')
    for name, pin in PINS.items():
        assert sha(HERE/name) == pin
    out.mkdir(mode=0o700)
    for source, name in [(HERE/name, name) for name in PINS] + [(REUSED, 'reused-assembly.py'), (Path(__file__), 'offline.py')]:
        shutil.copyfile(source, out/name)
    os.environ['TRITON_CACHE_DIR'] = str(out/'compiler-cache')
    import torch
    assert not torch.cuda.is_initialized()
    def forbidden(*args, **kwargs):
        raise RuntimeError('GPU initialization or selection forbidden during offline compilation')
    for name in ('init', '_lazy_init', 'set_device', 'is_available', 'current_device', 'device_count'):
        setattr(torch.cuda, name, forbidden)
    import triton
    from triton.runtime import driver
    assert driver._active is None and driver._default is None
    type(driver).active = property(forbidden); type(driver).default = property(forbidden)
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    reuse = load(out/'reused-assembly.py', 'dense_reused_assembly')
    records = []
    for lane, output_type in [('original', '*fp8e4nv'), ('candidate', '*fp16')]:
        module = load(out/('quant-'+lane+'.py'), 'dense_quant_offline_'+lane)
        signature = dict(y_ptr='*bf16', y_q_ptr=output_type, y_s_ptr='*fp32',
                         y_stride='i32', N='i32', eps='fp32', bit8_min='fp32', bit8_max='fp32', BLOCK='constexpr')
        attrs = {(i,): [['tt.divisibility', 16], ['tt.pointer_range', 32]] for i in range(3)}
        attrs.update({(i,): [['tt.divisibility', 16]] for i in (3, 4)})
        kernel = triton.compile(ASTSource(module._per_token_group_quant_8bit, signature,
                               constexprs={'BLOCK': 128}, attrs=attrs),
                               target=GPUTarget('hip', 'gfx1151', 32), options={'num_warps': 1, 'num_stages': 1})
        artifacts = {}
        for suffix, key in [('s', 'amdgcn'), ('llir', 'llir'), ('ttgir', 'ttgir'), ('ttir', 'ttir')]:
            path = out/(lane+'.'+suffix); path.write_text(kernel.asm[key]); artifacts[path.name] = sha(path)
        assert not torch.cuda.is_initialized() and driver._active is None and driver._default is None
        record = dict(lane=lane, source_sha256=PINS['quant-'+lane+'.py'], output_type=output_type,
                      dynamic_shared_bytes=kernel.metadata.shared, artifacts=artifacts,
                      **reuse.assembly(kernel.asm['amdgcn']))
        records.append(record)
        print(json.dumps({k:v for k,v in record.items() if k != 'opcodes'}), flush=True)
    result = dict(schema='GLM53_DENSE_QUANT_WIDEN_OFFLINE_V1', status='OFFLINE_COMPILE_NATIVE_UNTESTED',
                  runtime=str(RUNTIME), runtime_wrapper_sha256=sha(RUNTIME/'bin/sglang-python'),
                  torch_version=torch.__version__, triton_version=triton.__version__, target='hip/gfx1151/wave32',
                  options={'num_warps': 1, 'num_stages': 1}, constexprs={'BLOCK': 128},
                  specialization_scope='Aligned tensor pointers within 32-bit byte range; stride/N divisible by16; scalars remain dynamic',
                  script_sha256=sha(__file__), reused_assembly_sha256=sha(REUSED), records=records,
                  GPU_initialized=False, Triton_driver_selected=False, native_bit_identity=False, performance='UNMEASURED',
                  static_counts_scope='Whole-function opcode sites; not executed cycles, achieved occupancy or physical traffic')
    with (out/'result.json').open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); main(args.out)
