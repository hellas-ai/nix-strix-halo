#!/usr/bin/env python3
"""GPU check for sglang-glm53-rocm patch 0030: the WMMA block-FP8 GEMV (glm53_wmma_gemv.py) at 2..32 token rows.

MTP/DFlash verify batches run every dense FP8 projection (DSA attention, shared experts, dense MLP) on M = running
requests x verify width rows; beyond 0011's 8-row cap they fell to the generic Triton block-FP8 matmul (~1 ms per call
at 16 rows in an eager verify profile, against a ~25-125 us weight-read floor). For every GLM TP4 dense shape and row
count this prints:
  - relative L2 error of the WMMA result against an FP64 reference on the same quantised inputs, and against the
    generic kernel (w8a8_block_fp8_matmul_triton with the WMMA path off);
  - bitwise determinism (two calls) and row-count invariance (rows 0-2 of an M-row call == a 3-row call);
  - median cold-cache time (256 MB rewritten between calls; decode streams ~150 MB between two uses of a weight, the
    on-die cache is 32 MB) of the WMMA kernel and the generic kernel, and the WMMA kernel's % of the 205 GB/s floor.
Run on a node GPU with the GLM runtime's sglang-python. An optional module path tests a candidate glm53_wmma_gemv.py.

    glm53-wmma-gemv-rows-check.py [rows csv] [module path]
"""
import importlib.util
import os
import statistics as st
import sys

os.environ["SGLANG_GLM53_WMMA_GEMV"] = "0"  # the generic reference must not dispatch to the WMMA path
os.environ["SGLANG_GLM53_WMMA_GEMV_TUNED"] = "1"
import torch  # noqa: E402

from sglang.kernels.ops.quantization.fp8_kernel import w8a8_block_fp8_matmul_triton  # noqa: E402

if len(sys.argv) > 2:
    spec = importlib.util.spec_from_file_location("wg", sys.argv[2])
    wg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wg)
else:
    from sglang.kernels.ops.gemm import glm53_wmma_gemv as wg

dev = "cuda"
torch.manual_seed(0)
ROWS = [int(r) for r in (sys.argv[1] if len(sys.argv) > 1 else "1,2,3,4,6,8,12,16,24,32").split(",")]
scratch = torch.empty(256 * 2**20 // 4, device=dev, dtype=torch.float32)


def timed(fn, reps=30):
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


worst = 0.0
ok = True
for n, k in sorted(wg.SHAPES):
    w = (torch.randn(n, k, device=dev) * 0.5).to(torch.float8_e4m3fn)
    ws = torch.rand(n // 128, k // 128, device=dev) * 0.01 + 0.001
    wd = (w.double().view(n // 128, 128, k // 128, 128) * ws.double()[:, None, :, None]).view(n, k)
    cfg = wg.policy(n, k)
    floor = n * k / 205e9 * 1e6
    for m in ROWS:
        x = (torch.randn(m, k, device=dev) * 2).to(torch.float8_e4m3fn)
        xs = torch.rand(m, k // 128, device=dev) * 0.05 + 0.01
        ref = ((x.double().view(m, k // 128, 128) * xs.double()[:, :, None]).view(m, k)) @ wd.t()
        got = wg.wmma_gemv(x, xs, w, ws, config=cfg)
        gen = w8a8_block_fp8_matmul_triton(x, w, xs, ws, [128, 128], torch.bfloat16)
        rel = ((got.double() - ref).norm() / ref.norm()).item()
        rel_gen = ((got.double() - gen.double()).norm() / gen.double().norm()).item()
        same = torch.equal(got, wg.wmma_gemv(x, xs, w, ws, config=cfg))
        inv = torch.equal(got[:3], wg.wmma_gemv(x[:3].contiguous(), xs[:3].contiguous(), w, ws, config=cfg)) \
            if m >= 3 else True
        ok &= same and inv and rel < 1e-2
        worst = max(worst, rel)
        t_gen = timed(lambda: w8a8_block_fp8_matmul_triton(x, w, xs, ws, [128, 128], torch.bfloat16))
        t_got = timed(lambda: wg.wmma_gemv(x, xs, w, ws, config=cfg))
        print(f"N={n:5d} K={k:5d} M={m:2d}: rel L2 vs fp64 {rel:.2e} vs generic {rel_gen:.2e} deterministic {same} "
              f"row-invariant {inv} | generic {t_gen:7.1f} us  wmma {t_got:6.1f} us ({100 * floor / t_got:3.0f}% of "
              f"{floor:.0f} us floor, {t_gen / t_got:4.1f}x)", flush=True)
print(f"worst rel L2 vs fp64 {worst:.2e}; {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
