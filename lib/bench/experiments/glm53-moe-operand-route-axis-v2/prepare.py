#!/usr/bin/env python3
"""Freeze source contracts only; all live operand/identity bindings remain None."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OBS = HERE.parent / "glm53-moe-decode-operands-v3"
WEIGHTS = HERE.parent / "glm53-moe-weight-reconstruction-v2"
RUNTIME = Path("/nix/store/0wm0d9hfnj9fz6kkr3l18a6hir5h5z47-sglang-rocm-gfx1151-moe-operands-0.5.20")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def function(path, name):
    text = path.read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return node, ast.get_source_segment(text, node)


def normalized(node):
    node = copy.deepcopy(node); node.decorator_list = []
    return ast.dump(node, include_attributes=False)


def make():
    package = RUNTIME / "lib/python3.13/site-packages/sglang"
    kernel = package / "kernels/ops/moe/fused_moe_triton_kernels.py"
    decoder = package / "kernels/ops/quantization/fp8_utils.py"
    b, bs = function(kernel, "_gfx1151_fp8_moe_gemv")
    f, fs = function(decoder, "widen_e4m3fn_to_fp32")
    prototype = OBS / "gate-up-route-axis.py"
    c, cs = function(prototype, "_gfx1151_fp8_moe_gemv")
    cf, unused = function(prototype, "widen_e4m3fn_to_fp32")
    assert normalized(f) == normalized(cf), "FN_DECODER_CHANGED"
    reverted = copy.deepcopy(c); axes = []
    for node in ast.walk(reverted):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "program_id":
            assert len(node.args) == 1 and type(node.args[0].value) is int and node.args[0].value in (0, 1)
            axes.append(node.args[0].value); node.args[0].value = 1 - node.args[0].value
    assert axes == [0, 1] and normalized(reverted) == normalized(b), "NON_AXIS_KERNEL_CHANGE"
    prefix = "import triton\nimport triton.language as tl\n\n@triton.jit\n"
    modules = {"baseline-kernel.py": prefix + fs + "\n\n@triton.jit\n" + bs + "\n",
               "candidate-kernel.py": prefix + fs + "\n\n@triton.jit\n" + cs + "\n"}
    for name, text in modules.items():
        with (HERE / name).open("x") as file:
            file.write(text)
    deps = {"reader": OBS / "read-operands.py", "producer": OBS / "producer.py",
            "capture_template": OBS / "runtime-plan-unbound.json",
            "weight_loader": WEIGHTS / "reconstruct.py", "weight_plan": WEIGHTS / "observer-plan.json",
            "candidate_prototype": prototype}
    plan = {"schema": "GLM53_MOE_CAPTURED_ROUTE_AXIS_COMPONENT_V1", "runtime": str(RUNTIME),
      "dependencies": {k: {"path": str(p.relative_to(HERE.parent)), "sha256": sha(p.read_bytes())} for k, p in deps.items()},
      "installed_sources": {str(p.relative_to(package)): sha(p.read_bytes()) for p in (kernel, decoder)},
      "kernel_modules": {k: sha(v.encode()) for k, v in modules.items()},
      "component_sources": {k: sha((HERE / k).read_bytes()) for k in ("component.py", "native.py")},
      "kernel_ast_sha256": {"baseline": sha(normalized(b).encode()), "candidate": sha(normalized(c).encode()),
                            "decoder": sha(normalized(f).encode())},
      "call": {"N": 1024, "K": 4096, "TOP_K": 8, "MUL_ROUTE": False, "BLOCK_N": 2,
               "KG": 16, "SKIP_ZERO_ROUTE": True, "num_warps": 4, "num_stages": 1},
      "full_expert_slots": 288, "selected_layers": [3, 24, 44], "packets_per_rank": 48,
      "device_working_bytes_limit": 2147483648,
      "timing": {"quartets_per_condition": 8, "order": ["A", "B", "B", "A"],
                 "conditions": ["warm", "flush256MiB"], "warmup_launches": 16,
                 "same_kernel_AA_pairs": 4, "empty_event_pairs": 4, "flush_bytes": 268435456,
                 "native_seconds_limit": 450},
      "bindings": {"capture_plan": None, "identities": None, "scope_attestation": None,
                   "native_environment": None, "baseline_all_ranks": None},
      "scope": "Eager gate/up component only; no OMP/model/graph/physical-DRAM equivalence"}
    with (HERE / "plan-unbound.json").open("x") as file:
        file.write(json.dumps(plan, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    make()
