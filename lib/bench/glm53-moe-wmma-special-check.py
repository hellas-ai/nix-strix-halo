#!/usr/bin/env python3
"""Check every e4m3fn encoding through widening and every finite operand pair through gfx1151 WMMA.

Run with the candidate runtime's sglang-python on an idle GPU under the campaign cluster lock.
The single nonzero K coordinate isolates conversion and subnormal products from summation order.
"""
import argparse
import importlib.util
import sys
from pathlib import Path
import torch

p = argparse.ArgumentParser()
p.add_argument("--cpu", action="store_true", help="prove all 256 integer half constructions without GPU access")
p.add_argument("--module", type=Path, help="standalone candidate glm53_moe_wmma.py")
args = p.parse_args()

# Independent Torch e4m3 conversion is the reference for all finite values; NaN payloads may differ.
u = torch.arange(256, dtype=torch.int16)
s = u.to(torch.int8).to(torch.int16)
h = ((s ^ ((s + 1) & 0x80)) << 7).to(torch.int16)
actual_cpu = h.view(torch.float16)
expected_cpu = u.to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float16) / 256.0
finite_cpu = ~torch.isnan(expected_cpu)
assert torch.equal(h[finite_cpu], expected_cpu[finite_cpu].view(torch.int16))
assert torch.equal(torch.isnan(actual_cpu), torch.isnan(expected_cpu))
assert torch.equal(h & -32768, (u & 0x80) << 8)
print("PASS: CPU all 256 scaled half bits, subnormals, signed zeros and both signed NaNs")
if args.cpu:
    raise SystemExit(0)

if args.module:
    spec = importlib.util.spec_from_file_location("glm53_moe_candidate", args.module)
    mw = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mw
    spec.loader.exec_module(mw)
else:
    from sglang.kernels.ops.moe import glm53_moe_wmma as mw

dev = "cuda"
fp8 = torch.float8_e4m3fn
values = torch.arange(256, device=dev, dtype=torch.uint8).view(fp8)
expected = values.to(torch.float16)
actual = mw.widen(values)
finite = ~torch.isnan(expected)
assert torch.equal(actual[finite].view(torch.int16), expected[finite].view(torch.int16))
assert torch.equal(torch.isnan(actual), torch.isnan(expected))
print("PASS: all 256 encodings, finite bits including signed zero, both NaNs")

n, k, m = 256, 128, 254
a = torch.zeros((m, k), device=dev, dtype=torch.float16)
a[:, 0] = expected[finite]
w8 = torch.zeros((1, n, k), device=dev, dtype=torch.uint8)
w8[0, :, 0] = torch.arange(256, device=dev, dtype=torch.uint8)
w = w8.view(fp8)
scales = torch.ones((m, 1), device=dev)
w_scales = torch.ones((1, 2, 1), device=dev)
sorted_ids = torch.full((256,), m, device=dev, dtype=torch.int32)
sorted_ids[:m] = torch.arange(m, device=dev, dtype=torch.int32)
experts = torch.zeros((16,), device=dev, dtype=torch.int32)
padded = torch.tensor([256], device=dev, dtype=torch.int32)
routes = torch.ones((m, 1), device=dev)
c = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
ref = (a[:, :1].float() * expected[None, :].float()).to(torch.bfloat16)
for bk in (32, 64, 128):
    mw.moe_gemm(a, scales, w, w_scales, c, routes, sorted_ids, experts, padded,
                False, 1, m, 16, 64, 4, 1, 1, bk, num_tokens=m)
    torch.cuda.synchronize()
    finite_ref = ~torch.isnan(ref)
    assert torch.equal(torch.isnan(c), torch.isnan(ref)), f"NaN propagation failed at BK={bk}"
    assert torch.equal(c[finite_ref], ref[finite_ref]), f"finite WMMA products failed at BK={bk}"
    print(f"PASS: BK={bk}, all 254 x 254 finite operand pairs plus NaN propagation")
