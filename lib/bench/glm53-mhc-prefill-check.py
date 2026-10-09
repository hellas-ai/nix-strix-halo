#!/usr/bin/env python3
"""GLM-5.3-Flash prefill mHC pre (hc_mult 4, hidden 4096) on gfx1151: the eager torch path of _mhc_pre_hip (FP32 copy,
square, mean, FP32 BLAS projection to 24 mixes, Sinkhorn, cast/mul/sum for the layer input) against patch 0017
(SGLANG_GLM53_MHC_PREFILL=1: one split-K pass over the BF16 residual for the projections and the sum of squares, and
hc_combine for the layer input). Prints times and how far post/comb (FP32) and the BF16 layer input move. Run on a
free node GPU with the GLM runtime's sglang-python:

    glm53-mhc-prefill-check.py [rows ...]
"""
import importlib.util
import os
import statistics as st
import sys

import torch

if len(sys.argv) > 1 and sys.argv[1].endswith(".py"):
    # an edited mhc.py to test before it is packaged
    spec = importlib.util.spec_from_file_location("sglang.kernels.ops.layernorm.mhc", sys.argv.pop(1))
    mhc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mhc)
else:
    from sglang.kernels.ops.layernorm import mhc
TILES = [t for t in os.environ.get("TILES", "").split(";") if t]

dev = "cuda"
torch.manual_seed(0)
n, h = 4, 4096
fn = torch.randn(24, n * h, device=dev) * 0.01
hc_scale = torch.rand(3, device=dev) + 0.5
hc_base = torch.randn(24, device=dev) * 0.1


def timed(f, reps=20):
    f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        f()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return st.median(ts)


def run(res, on):
    os.environ["SGLANG_GLM53_MHC_PREFILL"] = "1" if on else "0"
    return mhc._mhc_pre_hip(res, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20)


ok = True
for s in [int(a) for a in sys.argv[1:]] or [64, 1024, 2048]:
    res = (torch.randn(s, n, h, device=dev) * torch.rand(s, n, 1, device=dev) * 4).to(torch.bfloat16)
    post0, comb0, li0 = run(res, False)
    post1, comb1, li1 = run(res, True)
    t0 = timed(lambda: run(res, False))
    t1 = timed(lambda: run(res, True))
    dpost = (post1 - post0).abs().max().item()
    dcomb = (comb1 - comb0).abs().max().item()
    nli = int((li1.view(torch.int16) != li0.view(torch.int16)).sum())
    # BF16 layer input: a different FP32 summation order may move a value by one ulp of its row's scale.
    dli = ((li1.float() - li0.float()).abs() / li0.float().abs().amax(-1, keepdim=True)).max().item()
    good = dpost < 1e-4 and dcomb < 1e-4 and dli < 2 ** -7
    ok &= good
    print(f"rows {s:5d}: torch {t0:6.3f} ms, fused {t1:6.3f} ms (x{t0 / t1:4.1f}); max |d post| {dpost:.2e} "
          f"|d comb| {dcomb:.2e}; layer input differs in {nli}/{li0.numel()} values (max {dli:.1e} of row max) "
          f"{'ok' if good else 'FAIL'}")
    for tiles in TILES:
        os.environ["SGLANG_GLM53_MHC_TILES"] = tiles
        try:
            t = timed(lambda: run(res, True))
            post_t, comb_t, li_t = run(res, True)
            dp = (post_t - post0).abs().max().item()
            dc = (comb_t - comb0).abs().max().item()
            dl = ((li_t.float() - li0.float()).abs() / li0.float().abs().amax(-1, keepdim=True)).max().item()
            good = dp < 1e-4 and dc < 1e-4 and dl < 2 ** -7
            ok &= good
        except Exception as e:  # noqa: BLE001 - tilings that do not compile are reported
            print(f"           tiles {tiles}: {type(e).__name__}")
            continue
        print(f"           tiles {tiles}: {t:6.3f} ms; max |d post| {dp:.2e} |d comb| {dc:.2e}; "
              f"layer input max {dl:.1e} of row max {'ok' if good else 'FAIL'}")
    os.environ.pop("SGLANG_GLM53_MHC_TILES", None)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
