#!/usr/bin/env python3
"""GPU check for sglang-glm53-rocm patch 0031: GLM-5.3 router logits (N=288 experts, K=4096) at 9..32 rows.

0014's one-pass Triton GEMV serves 1-8 rows; MTP/DFlash verify batches (up to 32 rows) fell back to
F.linear(x.float(), W_fp32) through hipBLASLt (~55 us per MoE layer in an eager verify profile at 16 rows, 42 layers).
0031 runs 9..32 rows as bf16 WMMA dots (exact products of the BF16 checkpoint weight, FP32 accumulation) over K splits
summed in a fixed order. Per row count this prints the cold-cache time (256 MB rewritten between calls) of F.linear
FP32, 0014's kernel where it applies, and the WMMA path, the max relative error against FP64, bitwise determinism and
row-count invariance (rows 0-8 of an M-row call == a 9-row call). Run on a node GPU with the GLM runtime's
sglang-python; an optional module path tests a candidate glm53_router_gemv.py.

    glm53-router-gemv-rows-check.py [rows csv] [module path]
"""
import importlib.util
import statistics as st
import sys

import torch
import torch.nn.functional as F

if len(sys.argv) > 2:
    spec = importlib.util.spec_from_file_location("rg", sys.argv[2])
    rg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rg)
else:
    from sglang.kernels.ops.gemm import glm53_router_gemv as rg

dev = "cuda"
torch.manual_seed(0)
ROWS = [int(r) for r in (sys.argv[1] if len(sys.argv) > 1 else "1,2,4,8,9,12,16,24,32").split(",")]
N, K = 288, 4096
w16 = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
w32 = w16.float()
scratch = torch.empty(256 * 2**20 // 4, device=dev, dtype=torch.float32)
floor = N * K * 2 / 205e9 * 1e6


def timed(fn, reps=40):
    # Every call follows a 256 MB read-only flush (decode streams ~150 MB between two uses of a weight; the on-die
    # cache is 32 MB and a dirty flush would add write-backs). All reps are queued without host syncs, so the GPU
    # never idles (clocks stay up, launch latency is hidden) and each call is timed by its own events.
    fn()
    torch.cuda.synchronize()
    evs = []
    for _ in range(reps):
        scratch.sum()
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        evs.append((a, b))
    torch.cuda.synchronize()
    return st.median(a.elapsed_time(b) for a, b in evs) * 1e3


ok = True
x32 = torch.randn(32, K, device=dev).to(torch.bfloat16)
for m in ROWS:
    x = x32[:m].contiguous()
    ref = x.double() @ w16.double().t()
    y = rg.skinny_gemv(x, w16, torch.float32)
    rel = ((y.double() - ref).abs().max() / ref.abs().max()).item()
    same = torch.equal(y, rg.skinny_gemv(x, w16, torch.float32))
    inv = torch.equal(rg.skinny_gemv(x[:9].contiguous(), w16, torch.float32), y[:9]) if m >= 9 else "-"
    ok &= same and inv is not False and rel < 1e-5
    t_lin = timed(lambda: F.linear(x.float(), w32))
    t_k = timed(lambda: rg.skinny_gemv(x, w16, torch.float32))
    path = "0014 GEMV" if m <= rg.MAX_ROWS else "0031 WMMA"
    print(f"M={m:2d}: F.linear fp32 {t_lin:6.1f} us | {path} {t_k:6.1f} us ({100 * floor / t_k:3.0f}% of the "
          f"{floor:.1f} us bf16 floor)  max rel err vs fp64 {rel:.1e}  deterministic {same}  rows 0-8 == M=9 {inv}",
          flush=True)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
