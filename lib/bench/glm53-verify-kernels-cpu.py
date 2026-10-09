#!/usr/bin/env python3
"""CPU interpreter safety checks for GLM-5.3 verify kernels, without taking a cluster GPU.

Run with the candidate runtime's sglang-python. Small projection shapes verify FP8 block scales,
split-K, scattered route-major output, repeated experts spanning two tiles, invalid graph-padding
ids and sparse attention with a fully masked query. GPU checks and model qualification are still required.
"""
import os

os.environ['TRITON_INTERPRET'] = '1'
os.environ['HIP_VISIBLE_DEVICES'] = ''
os.environ['ROCR_VISIBLE_DEVICES'] = ''

import torch
from sglang.kernels.ops.gemm import glm53_wmma_gemv as dense
from sglang.kernels.ops.moe import glm53_moe_grouped as moe
from sglang.kernels.ops.attention.dsa import glm53_sparse_mla as mla

torch.set_num_threads(1)
torch.manual_seed(23)

# All 256 E4M3 bytes: finite values exact, signed zero preserved, both NaNs propagate.
codes = torch.arange(256, dtype=torch.uint8)
finite = (codes & 127) != 127
x = codes.view(torch.float8_e4m3fn)
y_half = dense.widen(x)
y = y_half.float() * 256
assert torch.equal(y[finite], x.float()[finite])
assert torch.equal(torch.isnan(y), ~finite)
assert torch.equal(torch.signbit(y), torch.signbit(x.float()))
reference_bits = ((codes.to(torch.int16) & 127) << 7) | ((codes.to(torch.int16) & 128) << 8)
reference_bits = (reference_bits | torch.where(finite, 0, 0x4000)).to(torch.int16)
assert torch.equal(y_half.view(torch.int16), reference_bits)
print('All 256 E4M3 half-bit results exact, including signed zero and both NaNs', flush=True)

# Check the GPU-built mapping separately from the projections, including duplicate slots and invalid ids.
ids = torch.arange(256, dtype=torch.int32).reshape(32, 8) % 12
ids[::7] = -1
ids[1, :2] = 999
counts, slots = moe.route_groups(ids, 12)
flat = ids.reshape(-1)
leaders = {}
for slot, expert in enumerate(flat.tolist()):
    expert = expert if 0 <= expert < 12 else -1
    leaders.setdefault(expert, []).append(slot)
for selected in leaders.values():
    assert int(counts[selected[0]]) == len(selected)
    assert slots[selected[0], :len(selected)].tolist() == selected
    assert bool((counts[selected[1:]] == 0).all())
print('Route map covers every slot exactly once, invalid ids included', flush=True)

# A shared expert spanning two 16-row tiles; invalid ids must overwrite stale output with zero.
e, n, k, topk, m = 3, 128, 256, 1, 20
w = (torch.randn(e, n, k) * 0.5).to(torch.float8_e4m3fn)
ws = torch.rand(e, n // 128, k // 128) * 0.01 + 0.001
wd = (w.double().reshape(e, n // 128, 128, k // 128, 128) * ws.double()[:, :, None, :, None]).reshape(e, n, k)
a = (torch.randn(m, k) * 2).to(torch.float8_e4m3fn)
as_ = torch.rand(m, k // 128) * 0.05 + 0.01
ad = (a.double().reshape(m, k // 128, 128) * as_.double()[:, :, None]).reshape(m, k)
ids = torch.zeros(m, topk, dtype=torch.int32)
ids[-2:] = -1
route = torch.rand(m, topk)
for mul_route in (False, True):
    out = torch.full((m, n), 123, dtype=torch.bfloat16)
    moe.grouped_gemv(a, as_, w, ws, out, ids, route, mul_route, topk, config=(64, 64, 4, 1, 2))
    ref = ad @ wd[0].T
    if mul_route:
        ref *= route.double()
    ref[-2:] = 0
    error = (out.double() - ref).norm() / ref.norm()
    assert error < 0.005, float(error)
    assert bool((out[-2:] == 0).all())
    print(f'Grouped projection route={mul_route}: rel L2 {float(error):.3e}', flush=True)

q = torch.randn(2, 16, 512, dtype=torch.float16) * 0.3
kv = torch.randn(64, 1, 512, dtype=torch.float16) * 0.3
idx = torch.full((2, 1, 32), -1, dtype=torch.int32)
idx[0, 0, :19] = torch.randperm(64)[:19].to(torch.int32)
out = mla.sparse_mla(q, kv, idx, 512 ** -0.5, splits=2)[0]
selected = kv[idx[0, 0, :19].long(), 0].double()
ref = torch.softmax(q[0].double() @ selected.T * 512 ** -0.5, -1) @ selected
error = (out[0].double() - ref).norm() / ref.norm()
assert error < 0.005, float(error)
assert bool((out[1] == 0).all())
print(f'Sparse MLA: rel L2 {float(error):.3e}, fully masked query is zero', flush=True)

# Weight loaders can mutate .data without incrementing the parameter's version counter.
# The explicit post-load refresh must update the copy in place, preserving captured pointers.
os.environ['SGLANG_GLM53_WMMA_PAD_WEIGHTS'] = '1'
dense.padded_weights_enabled.cache_clear()
w = torch.nn.Parameter(torch.zeros(1024, 4096, dtype=torch.float8_e4m3fn), requires_grad=False)
cached = dense.prepare_padded_weight(w)
pointer = cached.data_ptr()
version = w._version
w.data.copy_(torch.ones(w.shape).to(w.dtype))
assert w._version == version
refreshed = dense.prepare_padded_weight(w, force_refresh=True)
assert refreshed.data_ptr() == pointer
assert torch.equal(refreshed.view(torch.int8), w.view(torch.int8))
print('Post-load refresh handles data aliases without changing the cached pointer', flush=True)
print('PASS', flush=True)
