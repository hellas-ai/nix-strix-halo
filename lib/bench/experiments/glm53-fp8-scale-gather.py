#!/usr/bin/env python3
"""Offline candidate probe; never initializes a GPU or changes installed code.

Materializes the exact installed expert vector GEMV and a one-expression
candidate in an output directory. CPU interpretation checks scale edge cases
and routed projections; explicit-target compilation reports gfx1151 ISA.
Neither mode launches a GPU kernel. This is not package integration.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re

RUNTIME = Path("/nix/store/96558ww9zkpjw9igr00m6lhabva6xjj2-sglang-rocm-gfx1151-0.5.20")
BASE = Path("lib/python3.13/site-packages/sglang")
FILES = {
    "kernels/ops/moe/fused_moe_triton_kernels.py": "446a841ec1e25df0ebe3b88f2778c469d5479d8beca014f00f25708f12505ded",
    "kernels/ops/quantization/fp8_utils.py": "67dfe9869f2e79250f8cef9a14f1c32cb93cf8f02807f42841411990848881e6",
}
OLD = "tl.sum(tl.where(groups == g, scales_a, 0), axis=0)"
NEW = "tl.sum(tl.gather(scales_a, tl.full((1,), g, tl.int32), axis=0), axis=0)"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_function(path, name):
    source = path.read_text()
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(nodes) == 1, name
    n = nodes[0]
    first = min([n.lineno] + [d.lineno for d in n.decorator_list])
    return "\n".join(source.splitlines()[first - 1 : n.end_lineno]) + "\n"


def materialize(runtime, out):
    pins = []
    for relative, expected in FILES.items():
        p = runtime / BASE / relative
        got = digest(p)
        assert expected is None or got == expected, (relative, got)
        pins.append({"path": str(p), "sha256": got})
    helper = source_function(runtime / BASE / "kernels/ops/quantization/fp8_utils.py", "widen_e4m3fn_to_fp32")
    kernel = source_function(runtime / BASE / "kernels/ops/moe/fused_moe_triton_kernels.py", "_gfx1151_fp8_moe_gemv")
    assert kernel.count(OLD) == 1
    # KG>1's masked sum combines the selected scale with positive zero.
    # Retain that operation, including negative-zero and NaN behavior.
    replacement = NEW + "\n            if KG > 1:\n                scale_a = scale_a + 0.0"
    candidate = kernel.replace(OLD, replacement)
    common = "import triton\nimport triton.language as tl\n\n" + helper + "\n"
    extra = '''
@triton.jit
def scale_probe(S, C, KG: tl.constexpr, GATHER: tl.constexpr, WRONG_INDEX: tl.constexpr = False):
    groups = tl.arange(0, KG)
    scales_a = tl.load(S + groups)
    for g in tl.static_range(KG):
        if GATHER:
            index = (g + 1) % KG if WRONG_INDEX else g
            scale_a = tl.sum(tl.gather(scales_a, tl.full((1,), index, tl.int32), axis=0), axis=0)
            if KG > 1:
                scale_a = scale_a + 0.0
        else:
            scale_a = tl.sum(tl.where(groups == g, scales_a, 0), axis=0)
        tl.store(C + g, scale_a)
'''
    # Every execution gets a new receipt directory; never overwrite an archive.
    assert not out.exists(), str(out)
    out.mkdir(parents=True)
    paths = []
    for name, body in (("baseline", kernel), ("candidate", candidate)):
        p = out / (name + ".py")
        p.write_text(common + body + extra)
        paths.append(p)
    return pins, paths


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prohibit_device_initialization(torch):
    assert not torch.cuda.is_initialized()
    def forbidden(*args, **kwargs):
        raise AssertionError("GPU initialization or selection is forbidden in this offline probe")
    torch.cuda.init = forbidden
    torch.cuda._lazy_init = forbidden
    torch.cuda.set_device = forbidden
    torch.cuda.is_available = forbidden


def cpu_check(paths):
    os.environ["TRITON_INTERPRET"] = "1"
    import torch
    prohibit_device_initialization(torch)
    baseline, candidate = (load(p, "scale_" + p.stem) for p in paths)
    scale_cases = []
    raw_bits = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x807FFFFF,
                0x00800000, 0x80800000, 0x3F800000, 0xBF800000,
                0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000,
                0x7FC00000, 0xFFC00000, 0x7F800001, 0xFF800001]
    for kg in (1, 2, 4, 8, 16):
        for start in range(0, len(raw_bits), kg):
            b = (raw_bits[start:start + kg] + raw_bits)[:kg]
            signed = [x if x < 2**31 else x - 2**32 for x in b]
            scales = torch.tensor(signed, dtype=torch.int32).view(torch.float32)
            a = torch.empty(kg, dtype=torch.float32)
            c = torch.empty_like(a)
            baseline.scale_probe[(1,)](scales, a, kg, False)
            candidate.scale_probe[(1,)](scales, c, kg, True)
            finite_equal = torch.equal(a.view(torch.int32)[~torch.isnan(a)], c.view(torch.int32)[~torch.isnan(a)])
            nan_equal = torch.equal(torch.isnan(a), torch.isnan(c))
            assert finite_equal and nan_equal, (kg, b, a, c)
            scale_cases.append({"kg": kg, "input_bitpatterns": b,
                                "non_nan_bits_exact": finite_equal, "nan_positions_exact": nan_equal,
                                "all_bits_exact": torch.equal(a.view(torch.int32), c.view(torch.int32))})
    torch.manual_seed(573)
    control_scales = torch.arange(1, 17, dtype=torch.float32)
    control_good = torch.empty(16, dtype=torch.float32)
    control_bad = torch.empty_like(control_good)
    baseline.scale_probe[(1,)](control_scales, control_good, 16, False)
    candidate.scale_probe[(1,)](control_scales, control_bad, 16, True, True)
    assert not torch.equal(control_good.view(torch.int32), control_bad.view(torch.int32))
    assert torch.equal(control_bad, torch.roll(control_good, -1))
    projection_cases = []
    for k, kg in ((128, 1), (512, 4), (4096, 16)):
        e, n, m, topk = 2, 128, 2, 2
        groups = k // 128
        w = (torch.randn(e, n, k) * 0.25).to(torch.float8_e4m3fn)
        ws = torch.rand(e, n // 128, groups) + 0.01
        ids = torch.tensor([[0, 1], [0, -1]], dtype=torch.int32)
        routes = torch.tensor([[0.25, 0.0], [-0.5, 1.0]], dtype=torch.float32)
        for mul_route, skip_zero in ((False, False), (True, False), (False, True)):
            arows = m * topk if mul_route else m
            a = (torch.randn(arows, k) * 0.25).to(torch.float8_e4m3fn)
            # Noncontiguous scale rows are supported by the actual kernel.
            scale_storage = torch.rand(arows, groups * 2) + 0.01
            scales = scale_storage[:, ::2]
            outputs = []
            for module in (baseline, candidate):
                c = torch.full((m * topk, n), float("nan"), dtype=torch.bfloat16)
                module._gfx1151_fp8_moe_gemv[(n // 2, m * topk)](
                    a, w, c, scales, ws, ids, routes, n, k,
                    scales.stride(0), scales.stride(1), 1 if mul_route else topk,
                    mul_route, 2, kg, skip_zero, num_warps=4, num_stages=1)
                outputs.append(c)
            assert torch.equal(outputs[0].view(torch.int16), outputs[1].view(torch.int16))
            assert torch.equal(outputs[1][-1], torch.zeros(n, dtype=torch.bfloat16))
            if skip_zero:
                assert torch.equal(outputs[1][1], torch.zeros(n, dtype=torch.bfloat16))
            # Independent float64 dequantized dot reference. Its error is
            # reported, not used as a permissive candidate equality test.
            ref = torch.zeros_like(outputs[1], dtype=torch.float64)
            for slot, expert in enumerate(ids.reshape(-1).tolist()):
                if expert < 0 or (skip_zero and routes.reshape(-1)[slot] == 0):
                    continue
                arow = slot if mul_route else slot // topk
                adeq = (a[arow].double().reshape(groups, 128)
                        * scales[arow].double()[:, None]).reshape(k)
                wdeq = (w[expert].double().reshape(n // 128, 128, groups, 128)
                        * ws[expert].double()[:, None, :, None]).reshape(n, k)
                ref[slot] = wdeq @ adeq
                if mul_route:
                    ref[slot] *= routes.reshape(-1)[slot].double()
            error = outputs[1].double() - ref
            assert torch.isfinite(ref).all() and torch.isfinite(outputs[1]).all()
            projection_cases.append({"k": k, "kg": kg, "mul_route": mul_route,
                                     "skip_zero": skip_zero, "scale_strides": list(scales.stride()),
                                     "bf16_bits_exact": True, "invalid_rows_zero": True,
                                     "fp64_reference_finite": True,
                                     "fp64_max_absolute_error": error.abs().max().item(),
                                     "fp64_relative_l2_error": (error.norm() / ref.norm()).item()})
    assert not torch.cuda.is_initialized()
    return {"scale_cases": scale_cases, "projection_cases": projection_cases,
            "negative_control": {"wrong_scale_index_rejected": True,
                                 "different_scalar_positions": int((control_good != control_bad).sum())},
            "status": "CPU_INTERPRETER_EXACT_FOR_TESTED_CASES", "gpu_initialized": False,
            "limits": ["The interpreter is not generated gfx1151 code; GPU bitwise proof remains required.",
                       "NaN positions are required; NaN payload equality is reported separately."]}


def isa_summary(asm):
    instructions = [line.strip().split()[0] for line in asm.splitlines()
                    if line.strip() and not line.strip().startswith((".", ";"))
                    and not line.strip().endswith(":" )]
    counters = {"valu": sum(x.startswith("v_") for x in instructions),
                "lds": sum(x.startswith("ds_") for x in instructions),
                "global_load": sum(x.startswith(("global_load", "buffer_load")) for x in instructions),
                "scratch": sum("scratch_" in x for x in instructions)}
    for name in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "group_segment_fixed_size", "private_segment_fixed_size"):
        match = re.search(r"\." + name + r":\s*(\d+)", asm)
        counters[name] = int(match.group(1)) if match else None
    return counters


def compile_check(paths, out):
    import torch
    prohibit_device_initialization(torch)
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    target = GPUTarget("hip", "gfx1151", 32)
    results = []
    for p in paths:
        module = load(p, "compile_" + p.stem)
        for n, k, topk, mul_route in ((1024, 4096, 8, False), (4096, 512, 1, True)):
            sig = {"A": "*fp8e4nv", "B": "*fp8e4nv", "C": "*bf16", "As": "*fp32", "Bs": "*fp32",
                   "Ids": "*i32", "Route": "*fp32"}
            const = dict(N=n, K=k, AS_M=k // 128, AS_K=1, TOP_K=topk, MUL_ROUTE=mul_route,
                         BLOCK_N=2, KG=min(16, k // 128), SKIP_ZERO_ROUTE=False)
            sig.update({x: "constexpr" for x in const})
            compiled = triton.compile(ASTSource(module._gfx1151_fp8_moe_gemv, sig, constexprs=const),
                                     target=target, options={"num_warps": 4, "num_stages": 1})
            asm_path = out / f"{p.stem}-{n}-{k}.s"
            asm_path.write_text(compiled.asm["amdgcn"])
            results.append({"variant": p.stem, "n": n, "k": k, "asm_path": str(asm_path),
                            "asm_sha256": digest(asm_path), **isa_summary(compiled.asm["amdgcn"])})
    assert not torch.cuda.is_initialized()
    return {"status": "EXPLICIT_TARGET_CPU_COMPILE_ONLY", "gpu_initialized": False, "kernels": results,
            "limits": ["Counts are static whole-function instruction counts, not dynamic cost or timings."]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("materialize", "cpu", "compile"))
    ap.add_argument("--runtime", type=Path, default=RUNTIME)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    pins, paths = materialize(args.runtime, args.out)
    result = {"source_pins": pins, "materialized_modules": [{"path": str(p), "sha256": digest(p)} for p in paths]}
    if args.mode == "cpu":
        result.update(cpu_check(paths))
    elif args.mode == "compile":
        result.update(compile_check(paths, args.out))
    else:
        result.update(status="MATERIALIZED_NO_TORCH_IMPORT")
    target = args.out / (args.mode + ".json")
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"result": str(target), "sha256": digest(target), "status": result["status"]}))


if __name__ == "__main__":
    main()
