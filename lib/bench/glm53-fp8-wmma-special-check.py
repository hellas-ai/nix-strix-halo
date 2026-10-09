#!/usr/bin/env python3
"""0037 FP8 conversion and nonfinite projection checks. CPU mode is the default.

Run candidate sglang-python SCRIPT --gpu ONLY in a supervised cluster.lock slot.
GPU mode uses actual dense/expert geometries and checks captured replay too.
Every finite FP8 byte keeps its half bits; both NaN encodings propagate through
FP8 A, pre-widened FP16 A, and W, while invalid/zero-route rows remain zero.
"""
import argparse
import importlib.util
import os
import statistics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", action="store_true")
parser.add_argument("--baseline-dense-source", help="Optional prior dense module for finite bitwise/timing comparison")
args = parser.parse_args()
if not args.gpu:
    os.environ["TRITON_INTERPRET"] = "1"
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ["SGLANG_GLM53_WMMA_GEMV_TUNED"] = "1"
os.environ["SGLANG_GLM53_WMMA_GEMV_MIN_ROWS"] = "1"
os.environ["SGLANG_GLM53_WMMA_GEMV_MAX_ROWS"] = "32"
os.environ["SGLANG_GLM53_WMMA_PAD_WEIGHTS"] = "1"
os.environ["SGLANG_GLM53_MOE_SKIP_ZERO_ROUTES"] = "1"

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.gemm import glm53_wmma_gemv as dense
from sglang.kernels.ops.moe import glm53_moe_grouped as moe
from sglang.kernels.ops.moe.glm53_moe_grouped import _e4m3_to_f16_scaled as grouped_widen

torch.set_num_threads(1)
torch.manual_seed(73)
device = "cuda" if args.gpu else "cpu"
baseline = None
if args.baseline_dense_source:
    if not args.gpu:
        parser.error("Baseline timing is only available with --gpu")
    spec = importlib.util.spec_from_file_location("prior_dense", args.baseline_dense_source)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)


def matched_times(first, second):
    # Paired alternating order, independent 128 MiB read-only cache flushes,
    # separate events for each call. Report timing, never infer a hardware ceiling.
    scratch = torch.empty(128 * 2**20 // 4, device=device)
    pairs = [[], []]
    first()
    second()
    torch.cuda.synchronize()
    for repeat in range(12):
        for index in ((0, 1) if repeat % 2 == 0 else (1, 0)):
            scratch.sum()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            (first, second)[index]()
            end.record()
            pairs[index].append((start, end))
    torch.cuda.synchronize()
    return [statistics.median(start.elapsed_time(end) * 1000 for start, end in events) for events in pairs]


@triton.jit
def _grouped_widen_probe(X, Y, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    tl.store(Y + i, grouped_widen(tl.load(X + i)))


codes = torch.arange(256, dtype=torch.uint8, device=device)
finite = (codes & 127) != 127
reference = (((codes.to(torch.int16) & 127) << 7) | ((codes.to(torch.int16) & 128) << 8)
    | torch.where(finite, 0, 0x4000)).to(torch.int16)
x = codes.view(torch.float8_e4m3fn)
out_dense = dense.widen(x)
out_grouped = torch.empty_like(out_dense)
_grouped_widen_probe[(1,)](x.view(torch.int8), out_grouped, 256)
for name, out in (("dense", out_dense), ("grouped", out_grouped)):
    assert torch.equal(out.view(torch.int16), reference), name
    assert torch.equal(torch.isnan(out), ~finite), name
    assert torch.equal(torch.signbit(out), torch.signbit(x.float())), name
    assert torch.equal(out.float()[finite] * 256, x.float()[finite]), name
print("dense/grouped: all 256 half-bit results exact, signed zero and NaNs preserved", flush=True)


def dequant_a(a, scale):
    return (a.double().reshape(a.shape[0], a.shape[1] // 128, 128) * scale.double()[:, :, None]).reshape(a.shape)


def dequant_w(w, scale):
    if w.ndim == 2:
        n, k = w.shape
        return (w.double().reshape(n // 128, 128, k // 128, 128) * scale.double()[:, None, :, None]).reshape(w.shape)
    e, n, k = w.shape
    return (w.double().reshape(e, n // 128, 128, k // 128, 128) * scale.double()[:, :, None, :, None]).reshape(w.shape)


def check(actual, reference, name):
    assert torch.equal(torch.isnan(actual), torch.isnan(reference)), name + " NaN mask"
    finite = torch.isfinite(reference)
    assert bool(torch.isfinite(actual[finite]).all()), name + " finite mask"
    error = (actual.double()[finite] - reference[finite]).norm() / reference[finite].norm().clamp_min(1e-20)
    assert error < .005, (name, float(error))
    print(f"{name}: NaN mask exact, finite relative L2 {float(error):.3e}", flush=True)


shapes = [(128, 256)] if not args.gpu else [(1024, 4096), (4096, 512), (6144, 4096)]
for n, k in shapes:
    m = 3
    a = (torch.randn(m, k, device=device) * .2).to(torch.float8_e4m3fn)
    w = (torch.randn(n, k, device=device) * .2).to(torch.float8_e4m3fn)
    asc = torch.rand(m, k // 128, device=device) * .03 + .01
    wsc = torch.rand(n // 128, k // 128, device=device) * .01 + .001
    config = dense.policy(n, k) if args.gpu else (64, 2, 64, 4, 1)
    reference = dequant_a(a, asc) @ dequant_w(w, wsc).T
    finite_out = dense.wmma_gemv(a, asc, w, wsc, config=config)
    check(finite_out, reference, f"dense finite {n}x{k}")
    if baseline is not None:
        prior_out = baseline.wmma_gemv(a, asc, w, wsc, config=config)
        assert torch.equal(prior_out, finite_out), f"dense finite baseline bits {n}x{k}"
        times = matched_times(lambda: baseline.wmma_gemv(a, asc, w, wsc, out=prior_out, config=config),
            lambda: dense.wmma_gemv(a, asc, w, wsc, out=finite_out, config=config))
        print(f"dense finite baseline bits exact {n}x{k}: prior {times[0]:.2f} us, carry {times[1]:.2f} us", flush=True)
    # A single NaN makes its entire output row NaN; a W NaN makes its output column NaN.
    a.view(torch.uint8)[0, 17] = 0x7f
    a.view(torch.uint8)[1, k - 1] = 0xff
    w.view(torch.uint8)[9, 27] = 0xff
    reference = dequant_a(a, asc) @ dequant_w(w, wsc).T
    # The padded weight's version refresh must see the in-place byte edit.
    for widened in (False, True):
        operand = dense.widen(a) if widened else a
        check(dense.wmma_gemv(operand, asc, w, wsc, config=config), reference,
              f"dense NaN {n}x{k} widened={widened}")

e, n, k = (3, 128, 256) if not args.gpu else (3, 4096, 512)
m, top_k = 20, 1
a = (torch.randn(m, k, device=device) * .2).to(torch.float8_e4m3fn)
w = (torch.randn(e, n, k, device=device) * .2).to(torch.float8_e4m3fn)
asc = torch.rand(m, k // 128, device=device) * .03 + .01
wsc = torch.rand(e, n // 128, k // 128, device=device) * .01 + .001
ids = torch.zeros((m, 1), device=device, dtype=torch.int32)
ids[-2, 0] = -1
ids[-1, 0] = 999
route = torch.ones((m, 1), device=device)
route[-3, 0] = 0
a.view(torch.uint8)[0, 17] = 0x7f
a.view(torch.uint8)[1, k - 1] = 0xff
a.view(torch.uint8)[-3:, 0] = 0x7f
w.view(torch.uint8)[0, 9, 27] = 0xff
reference = dequant_a(a, asc) @ dequant_w(w, wsc)[0].T
reference[-3:] = 0
config = (64, 64, 4, 1, 2)
for widened in (False, True):
    for route_mul in (False, True):
        operand = dense.widen(a) if widened else a
        out = torch.full((m, n), 123, device=device, dtype=torch.bfloat16)
        moe.grouped_gemv(operand, asc, w, wsc, out, ids, route, route_mul, top_k, config=config)
        check(out, reference, f"grouped NaN widened={widened} route_mul={route_mul}")
        assert bool((out[-3:] == 0).all())

if args.gpu:
    # The same conversion executes inside a captured graph and propagates input changes.
    n, k = 1024, 4096
    a = torch.zeros((20, k), device=device, dtype=torch.float8_e4m3fn)
    w = torch.ones((n, k), device=device).to(a.dtype)
    asc = torch.ones((20, k // 128), device=device)
    wsc = torch.ones((n // 128, k // 128), device=device)
    out = dense.wmma_gemv(a, asc, w, wsc)
    pointer = out.data_ptr()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dense.wmma_gemv(a, asc, w, wsc, out=out)
    a.view(torch.uint8)[0, 0] = 0xff
    graph.replay()
    torch.cuda.synchronize()
    assert out.data_ptr() == pointer
    assert bool(torch.isnan(out[0]).all()) and bool((out[1:] == 0).all())
    print("captured 20-row dense replay: pointer stable, NaN input mutation propagated", flush=True)
print("PASS", flush=True)
