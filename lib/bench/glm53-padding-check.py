#!/usr/bin/env python3
"""GPU qualification for opt-in 0034 zero-route skipping and 0035 cached row padding.

Verifies all dense shapes, graph pointer stability, mutation/refresh, weak cache ownership,
and zero-weight HIP padding with a valid expert ID. Run with the candidate sglang-python.
"""
import gc
import os
import weakref

os.environ['SGLANG_GLM53_WMMA_GEMV'] = '1'
os.environ['SGLANG_GLM53_WMMA_GEMV_TUNED'] = '1'
os.environ['SGLANG_GLM53_WMMA_GEMV_MIN_ROWS'] = '1'
os.environ['SGLANG_GLM53_WMMA_GEMV_MAX_ROWS'] = '32'
os.environ['SGLANG_GLM53_WMMA_PAD_WEIGHTS'] = '1'
os.environ['SGLANG_GLM53_MOE_SKIP_ZERO_ROUTES'] = '1'

import torch
from sglang.kernels.ops.gemm import glm53_wmma_gemv as wg
from sglang.kernels.ops.moe import glm53_moe_grouped as mg
from sglang.kernels.ops.moe import fused_moe_triton_kernels as fmk
from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8

torch.manual_seed(43)

def set_padding(enabled):
    os.environ['SGLANG_GLM53_WMMA_PAD_WEIGHTS'] = str(int(enabled))
    wg.padded_weights_enabled.cache_clear()

for n, k in sorted(wg.SHAPES):
    w = torch.nn.Parameter((torch.randn(n, k, device='cuda') * 0.1).to(torch.float8_e4m3fn), requires_grad=False)
    ws = torch.rand(n // 128, k // 128, device='cuda') * 0.01 + 0.001
    padded = wg.prepare_padded_weight(w)
    if k == 4096:
        assert padded.stride(0) == k + 256
        assert torch.equal(padded.view(torch.int8), w.view(torch.int8))
    cfg = wg.POLICY[n, k]
    for m in (1, 4, 16, 32):
        x = (torch.randn(m, k, device='cuda') * 0.1).to(torch.float8_e4m3fn)
        xs = torch.rand(m, k // 128, device='cuda') * 0.01 + 0.001
        set_padding(False)
        reference = wg.wmma_gemv(x, xs, w, ws, config=cfg)
        set_padding(True)
        actual = wg.wmma_gemv(x, xs, w, ws, config=cfg)
        assert torch.equal(actual, reference), (n, k, m)
    # Capture at 32 rows, replay, then mutate the original and refresh the cache outside capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = wg.wmma_gemv(x, xs, w, ws, config=cfg)
    graph.replay()
    assert torch.equal(graph_output, actual)
    old_ptr = padded.data_ptr()
    w.copy_((w.float() * 0.75).to(w.dtype))
    refreshed = wg.prepare_padded_weight(w)
    assert refreshed.data_ptr() == old_ptr
    set_padding(False)
    expected = wg.wmma_gemv(x, xs, w, ws, config=cfg)
    set_padding(True)
    graph.replay()
    assert torch.equal(graph_output, expected), 'graph must see the refreshed weight copy'
    print(f'dense N={n} K={k}: M=1,4,16,32 bitwise, graph replay and in-place mutation/refresh PASS', flush=True)

# A cached copy must not hold its original alive or survive identity reuse.
w = torch.zeros(1024, 4096, device='cuda', dtype=torch.float8_e4m3fn)
key = id(w)
ref = weakref.ref(w)
wg.prepare_padded_weight(w)
del w
gc.collect()
assert ref() is None and key not in wg._PADDED_WEIGHTS
print('Weak cache ownership PASS', flush=True)

m, e, topk = 4, 288, 8
ids = torch.stack([torch.randperm(e, device='cuda')[:topk] for _ in range(m)]).to(torch.int32)
ids[0, 0] = 0
ids[-1] = 0  # HIP graph padding uses a valid expert, rather than -1.
route = torch.rand(m, topk, device='cuda')
route[-1] = 0
for n, k in ((1024, 4096), (4096, 512)):
    down = n == 4096
    rows = m * topk if down else m
    a, asc = per_token_group_quant_fp8(torch.randn(rows, k, device='cuda', dtype=torch.bfloat16), 128)
    w = (torch.randn(e, n, k, device='cuda') * 0.05).to(torch.float8_e4m3fn)
    ws = torch.rand(e, n // 128, k // 128, device='cuda') * 0.01 + 0.001
    out = torch.full((m * topk, n), 111, device='cuda', dtype=torch.bfloat16)
    reference = torch.empty_like(out)
    tk = 1 if down else topk
    kg = min(16, (k // 128) & -(k // 128))
    def vector(destination, skip):
        fmk._gfx1151_fp8_moe_gemv[(n // 2, m * topk)](
            a, w, destination, asc, ws, ids, route, n, k, asc.stride(0), asc.stride(1), tk, down, 2, kg,
            skip, num_warps=4, num_stages=1)
    vector(reference, False)
    vector(out, True)
    assert torch.equal(out[:24], reference[:24]) and bool((out[24:] == 0).all())
    os.environ['SGLANG_GLM53_MOE_SKIP_ZERO_ROUTES'] = '0'; mg.skip_zero_routes.cache_clear()
    mg.grouped_gemv(a, asc, w, ws, reference, ids, route, down, tk)
    os.environ['SGLANG_GLM53_MOE_SKIP_ZERO_ROUTES'] = '1'; mg.skip_zero_routes.cache_clear()
    mg.grouped_gemv(a, asc, w, ws, out, ids, route, down, tk)
    assert torch.equal(out[:24], reference[:24]) and bool((out[24:] == 0).all())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mg.grouped_gemv(a, asc, w, ws, out, ids, route, down, tk)
    route[-1] = 0.2
    graph.replay()
    mg.grouped_gemv(a, asc, w, ws, reference, ids, route, down, tk)
    assert torch.equal(out, reference)
    route[-1] = 0
    graph.replay()
    assert bool((out[24:] == 0).all())
    print(f'MoE N={n} K={k}: active slots bitwise, valid-id zero routes and dynamic graph mask PASS', flush=True)
print('PASS', flush=True)
