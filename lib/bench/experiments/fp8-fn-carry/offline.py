#!/usr/bin/env python3
"""CPU decoder proof and explicit gfx1151 compile; never selects a device."""
import argparse
import ast
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).parent
BASELINE = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/fp8-blockn-graph-fixture-v1/baseline.py')
BASELINE_SHA = '16a8fb2fe2ba67117f48a815ec42d71e091659dc7d030ed29c140c26ccd89e8e'
RUNTIME = Path('/nix/store/ixij0z28hx9j656rk2vw6l71aj4hi94d-sglang-rocm-gfx1151-0.5.20')
CONSTANTS = dict(N=1024, K=4096, AS_M=32, AS_K=1, TOP_K=8,
                 MUL_ROUTE=False, BLOCK_N=2, KG=16, SKIP_ZERO_ROUTE=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Scalar:
    """IEEE scalar execution of the actual two decoder AST bodies, without Torch."""
    def __init__(self, value, dtype='int32'):
        self.value, self.dtype = value, dtype

    def to(self, dtype, bitcast=False):
        formats = dict(int8='b', uint8='B', int16='h', uint16='H', int32='i', uint32='I', float16='e', float32='f')
        if bitcast:
            value = struct.unpack('<'+formats[dtype], struct.pack('<'+formats[self.dtype], self.value))[0]
        elif dtype.startswith(('int', 'uint')):
            width = int(re.search(r'\d+', dtype)[0])
            value = int(self.value) & ((1 << width)-1)
            if dtype.startswith('int') and value >= 1 << (width-1):
                value -= 1 << width
        else:
            value = struct.unpack('<'+formats[dtype], struct.pack('<'+formats[dtype], float(self.value)))[0]
        return Scalar(value, dtype)

    def op(self, other, function):
        other = other.value if isinstance(other, Scalar) else other
        value = function(self.value, other)
        return Scalar(value, 'float32' if isinstance(value, float) else self.dtype)

    def __and__(self, x): return self.op(x, lambda a, b: a & b)
    def __or__(self, x): return self.op(x, lambda a, b: a | b)
    def __ror__(self, x): return self.__or__(x)
    def __xor__(self, x): return self.op(x, lambda a, b: a ^ b)
    def __lshift__(self, x): return self.op(x, lambda a, b: a << b)
    def __add__(self, x): return self.op(x, lambda a, b: a+b)
    def __mul__(self, x): return self.op(x, lambda a, b: a*b).to('float32')
    def __lt__(self, x): return self.value < x
    def __eq__(self, x): return self.value == x


class Language:
    int8='int8'; uint8='uint8'; int16='int16'; uint32='uint32'
    float16='float16'; float32='float32'

    @staticmethod
    def where(condition, yes, no):
        value = yes if condition else no
        return value if isinstance(value, Scalar) else Scalar(value)


def decoder(source):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                and n.name == 'widen_e4m3fn_to_fp32')
    node.decorator_list = []
    scope = dict(tl=Language)
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<actual-decoder>', 'exec'), scope)
    return scope[node.name]


def proof():
    if sha(BASELINE) != BASELINE_SHA:
        raise ValueError('Original component source changed')
    before = BASELINE.read_text(); after = (HERE/'candidate.py').read_text()
    installed = RUNTIME/'lib/python3.13/site-packages/sglang'
    pins = {}
    for rel, name in [('kernels/ops/quantization/fp8_utils.py', 'widen_e4m3fn_to_fp32'),
                      ('kernels/ops/moe/fused_moe_triton_kernels.py', '_gfx1151_fp8_moe_gemv')]:
        path = installed/rel; pins[rel] = sha(path)
        actual = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
        original = next(n for n in ast.parse(before).body if isinstance(n, ast.FunctionDef) and n.name == name)
        assert ast.dump(actual) == ast.dump(original), 'Installed function differs from original component'
    a, b = ast.parse(before), ast.parse(after)
    for tree in (a, b):
        tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name == 'widen_e4m3fn_to_fp32')]
    assert ast.dump(a) == ast.dump(b), 'Additional kernel/module edits'
    original, candidate = decoder(before), decoder(after)
    bits = []
    for code in range(256):
        x = Scalar(code, 'uint8')
        reference = original(x).to('uint32', bitcast=True).value
        result = candidate(x).to('uint32', bitcast=True).value
        assert reference == result, (code, reference, result)
        bits.append(reference)
    return dict(status='CPU_ALL256_EXACT_FP32_BITS', codes=256, mismatches=0, reference_bits=bits,
                signed_zero_bits=[bits[0], bits[128]], signed_nan_bits=[bits[127], bits[255]],
                result_bits_sha256=hashlib.sha256(struct.pack('<256I', *bits)).hexdigest(),
                proof_scope='Actual decoder AST bodies with CPU IEEE scalar casts; not native conversion proof',
                smallest_intermediate_half=2**-17, runtime=str(RUNTIME), installed_source_pins=pins,
                baseline_sha256=BASELINE_SHA, candidate_sha256=sha(HERE/'candidate.py'),
                other_module_AST_identical=True)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def assembly(text):
    compiler = {}
    for name in ('codeLenInByte', 'NumVgprs', 'TotalNumSgprs', 'Occupancy'):
        match = re.search(r'^; '+name+r'\s*[:=]\s*(\d+)', text, re.M)
        compiler[name] = int(match[1]) if match else None
    metadata = {}
    for name in ('vgpr_spill_count', 'sgpr_spill_count', 'private_segment_fixed_size',
                 'group_segment_fixed_size', 'float_denorm_mode_16_64', 'float_denorm_mode_32'):
        match = re.search(r'(?:\.'+name+r':|\.amdhsa_'+name+r')\s*(\d+)', text)
        metadata[name] = int(match[1]) if match else None
    ops = Counter(line.strip().split()[0] for line in text.splitlines()
                  if line.strip() and not line.strip().startswith(('.', ';')) and not line.strip().endswith(':'))
    return dict(compiler=compiler, metadata=metadata,
                whole_function_static=dict(VALU_bundles=sum(v for k,v in ops.items() if k.startswith('v_')),
                    SALU=sum(v for k,v in ops.items() if k.startswith('s_')),
                    LDS=sum(v for k,v in ops.items() if k.startswith('ds_')),
                    VMEM_loads=sum(v for k,v in ops.items() if k.startswith(('global_load', 'buffer_load'))),
                    scratch=sum(v for k,v in ops.items() if 'scratch_' in k)), opcodes=dict(sorted(ops.items())))


def compile_pair(out):
    out = Path(os.path.abspath(out))
    if '..' in out.parts or any(p.is_symlink() for p in (out, *out.parents)):
        raise ValueError('Output path must have no traversal/symlink')
    if out.exists() or not out.parent.is_dir() or out.is_relative_to('/nix/store'):
        raise ValueError('Fresh output under an existing writable parent required')
    if any((p/'manifest.json').exists() for p in out.parents):
        raise ValueError('Output beneath a frozen fixture refused')
    report = proof()
    out.mkdir(mode=0o700)
    for source, name in ((BASELINE, 'baseline.py'), (HERE/'candidate.py', 'candidate.py'),
                         (HERE/'decoder-probe.py', 'decoder-probe.py'), (Path(__file__), 'offline.py')):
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
    signature = dict(A='*fp8e4nv', B='*fp8e4nv', C='*bf16', As='*fp32', Bs='*fp32', Ids='*i32', Route='*fp32')
    signature.update({key:'constexpr' for key in CONSTANTS})
    records = []; probes = []
    probe = load(out/'decoder-probe.py', 'carry_decoder_probe')
    for lane in ('baseline', 'candidate'):
        module = load(out/(lane+'.py'), 'carry_offline_'+lane)
        compiled = triton.compile(ASTSource(module._gfx1151_fp8_moe_gemv, signature, constexprs=CONSTANTS),
                                  target=GPUTarget('hip', 'gfx1151', 32), options=dict(num_warps=4, num_stages=1))
        artifacts = {}
        for suffix, key in [('s', 'amdgcn'), ('llir', 'llir'), ('ttgir', 'ttgir'), ('ttir', 'ttir')]:
            path = out/(lane+'.'+suffix); path.write_text(compiled.asm[key]); artifacts[path.name] = sha(path)
        assert not torch.cuda.is_initialized() and driver._active is None and driver._default is None
        records.append(dict(lane=lane, dynamic_shared_bytes=compiled.metadata.shared,
                            artifacts=artifacts, **assembly(compiled.asm['amdgcn'])))
        print(json.dumps({k:v for k,v in records[-1].items() if k != 'opcodes'}), flush=True)
        compiled_probe = triton.compile(ASTSource(probe.decoder_bits,
            dict(X='*fp8e4nv', Y='*i32', WIDEN='constexpr'),
            constexprs=dict(WIDEN=module.widen_e4m3fn_to_fp32)),
            target=GPUTarget('hip', 'gfx1151', 32), options=dict(num_warps=4, num_stages=1))
        artifacts = {}
        for suffix, key in [('s', 'amdgcn'), ('llir', 'llir')]:
            path = out/(lane+'-decoder-probe.'+suffix); path.write_text(compiled_probe.asm[key]); artifacts[path.name] = sha(path)
        probes.append(dict(lane=lane, artifacts=artifacts, **assembly(compiled_probe.asm['amdgcn'])))
        assert not torch.cuda.is_initialized() and driver._active is None and driver._default is None
    report.update(schema='GLM53_PER_ROUTE_FN_CARRY_OFFLINE_V1', compile_status='OFFLINE_COMPILE_NATIVE_UNTESTED',
                  GPU_initialized=False, Triton_driver_selected=False, target='hip/gfx1151/wave32',
                  options=dict(num_warps=4, num_stages=1), geometry=CONSTANTS, records=records, decoder_probes=probes,
                  script_sha256=sha(__file__), native_bit_identity=False, performance='UNMEASURED',
                  static_counts_scope='Whole function opcode sites; loops, predicates, VOPD components and executed waves differ from cycles')
    with (out/'result.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    print(json.dumps(compile_pair(args.out) if args.out else proof(), indent=2))
