#!/usr/bin/env python3
"""Check every e4m3fn encoding through widening and every finite operand pair through gfx1151 WMMA.

Run with the candidate runtime's sglang-python on an idle GPU under the campaign cluster lock.
The single nonzero K coordinate isolates conversion and subnormal products from summation order.
"""
import torch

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
