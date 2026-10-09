#!/usr/bin/env python3
"""Roofline table of GLM-5.3-Flash's speculative-verify kernel paths on gfx1151, per row count M.

A target-verify step runs every projection on M = running requests x verify width rows (2..32). For each weight-
streaming path, as SGLang dispatches it under the current environment (so before/after = the same script with the
opt-in flags off/on), this prints the median cold-cache time per call, the bytes it must read (weights once, plus
activations), the floor at 205 GB/s and the % of floor reached:

  dense   block-FP8 projections (DSA attention, shared experts, dense MLP) through triton_w8a8_block_fp8_linear
          (activation quant + GEMV/GEMM); BF16 shadow excluded (SGLANG_GLM53_BF16_SHADOW_MIN_M forced off)
  bf16    BF16 projections through F.linear / bmm (linear-attention q/k/v/b/f_a/g_a, o_proj, f_b/g_b, lm_head)
  router  FP32 router logits as MoEGate computes them (0014 Triton GEMV at <= its row cap, else F.linear in FP32)
  moe     routed experts (E=288, top-8, uniform random routing): gate_up and down through invoke_fused_moe_kernel
          with the shipped config, as fused_experts calls them; bytes = distinct experts x their weights

Cold cache: 256 MB are rewritten between timed calls (decode streams ~150 MB between two uses of a weight, the
on-die cache is 32 MB), and a GPU sleep is queued before each call so launch latency is hidden as in graph replay.
Run on a node GPU with the GLM runtime's sglang-python:

    glm53-verify-paths-check.py [rows,csv] [sections,csv]
"""
import os
import statistics as st
import sys

os.environ["SGLANG_GLM53_BF16_SHADOW_MIN_M"] = "0"
os.environ.setdefault("SGLANG_GLM53_WMMA_GEMV", "1")
os.environ.setdefault("SGLANG_GLM53_MOE_GEMV_MAX_ROWS", "16")
os.environ.setdefault("SGLANG_GLM53_ROUTER_GEMV", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

dev = "cuda"
torch.manual_seed(0)
BW = 205e9
ROWS = [int(r) for r in (sys.argv[1] if len(sys.argv) > 1 else "1,2,3,4,6,8,12,16,24,32").split(",")]
SECTIONS = (sys.argv[2] if len(sys.argv) > 2 else "dense,bf16,router,moe").split(",")
scratch = torch.empty(256 * 2**20 // 4, device=dev, dtype=torch.float32)
fp8 = torch.float8_e4m3fn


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


def shipped_configs(m):
    """The shipped fused_moe configs for M rows: nearest key of the gfx1151 JSON files, as get_moe_configs picks them
    (the SGLang lookup itself needs a running server's context)."""
    import json
    from pathlib import Path

    import sglang.srt.layers.moe.moe_runner.triton_utils as tu

    out = []
    for suffix in ("", "_down"):
        f = Path(tu.__file__).parent / "configs" / "triton_3_8_0" / (
            f"E=288,N=512,device_name=AMD_Radeon_8060S_Graphics,dtype=fp8_w8a8,block_shape=[128, 128]{suffix}.json")
        cfgs = {int(k): v for k, v in json.loads(f.read_text()).items()}
        cfg = dict(cfgs[min(cfgs, key=lambda x: abs(x - m))])
        cfg.pop("USE_TMA", None)
        out.append(cfg)
    up, down = out
    down["BLOCK_SIZE_M"] = up["BLOCK_SIZE_M"]  # one moe_align_block_size sort serves both GEMMs
    return up, down


def row(section, name, m, us, nbytes, extra=""):
    floor = nbytes / BW * 1e6
    print(f"{section:6s} {name:34s} M={m:2d}  {us:8.1f} us  {nbytes / 1e6:7.2f} MB  floor {floor:7.1f} us  "
          f"{100 * floor / us:5.1f}% {extra}", flush=True)


if "dense" in SECTIONS:
    from sglang.kernels.ops.gemm import glm53_wmma_gemv as wg
    from sglang.srt.layers.quantization.fp8_utils import triton_w8a8_block_fp8_linear

    for n, k in sorted(wg.SHAPES):
        w = (torch.randn(n, k, device=dev) * 0.5).to(fp8)
        ws = torch.rand(n // 128, k // 128, device=dev) * 0.01 + 0.001
        for m in ROWS:
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            us = timed(lambda: triton_w8a8_block_fp8_linear(x, w, [128, 128], ws))
            row("dense", f"fp8 N={n} K={k}", m, us, n * k + n * k // 16384 * 4 + m * (k + n) * 2)

if "bf16" in SECTIONS:
    for name, n, k in (("kda qkvbfg N=6416 K=4096", 6416, 4096), ("kda o_proj N=4096 K=2048", 4096, 2048),
                       ("lm_head N=38720 K=4096", 38720, 4096)):
        w = torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02
        for m in ROWS:
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            us = timed(lambda: F.linear(x, w))
            row("bf16", name, m, us, 2 * (n * k + m * (k + n)))
    wb = torch.randn(2, 128, 2048, device=dev, dtype=torch.bfloat16) * 0.02
    for m in ROWS:
        x = torch.randn(2, m, 128, device=dev, dtype=torch.bfloat16)
        us = timed(lambda: torch.bmm(x, wb))
        row("bf16", "kda f_b/g_b bmm 2x(2048x128)", m, us, 2 * (wb.numel() + 2 * m * (128 + 2048)))

if "router" in SECTIONS:
    from sglang.kernels.ops.gemm import glm53_router_gemv as rg

    w16 = (torch.randn(288, 4096, device=dev) * 0.02).to(torch.bfloat16)
    w32 = w16.float()
    for m in ROWS:
        x = torch.randn(m, 4096, device=dev, dtype=torch.bfloat16)
        if rg.router_enabled() and m <= rg.MAX_ROWS:
            us = timed(lambda: rg.skinny_gemv(x, w16, torch.float32))
            row("router", "router bf16 GEMV (0014)", m, us, w16.numel() * 2 + m * 4096 * 2)
        else:
            us = timed(lambda: F.linear(x.float(), w32))
            row("router", "router F.linear fp32", m, us, w32.numel() * 4 + m * 4096 * 4, "(fp32 weight)")

if "moe" in SECTIONS:
    import triton.language as tl

    from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size

    E, H, I, TOPK = 288, 4096, 512, 8
    w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(fp8)
    w1_s = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01 + 0.001
    w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(fp8)
    w2_s = torch.rand(E, H // 128, I // 128, device=dev) * 0.01 + 0.001
    for m in ROWS:
        g = torch.Generator(device=dev).manual_seed(m)
        topk_ids = torch.stack([torch.randperm(E, device=dev, generator=g)[:TOPK] for _ in range(m)]).to(torch.int32)
        topk_w = torch.softmax(torch.randn(m, TOPK, device=dev), dim=-1)
        uniq = int(torch.unique(topk_ids).numel())
        a1 = torch.randn(m, H, device=dev, dtype=torch.bfloat16)
        a2 = torch.randn(m * TOPK, I, device=dev, dtype=torch.bfloat16)
        c1 = torch.empty(m, TOPK, 2 * I, device=dev, dtype=torch.bfloat16)
        c2 = torch.empty(m, TOPK, H, device=dev, dtype=torch.bfloat16)
        cfg, dcfg = shipped_configs(m)

        def gate_up():
            st_ids, e_ids, n_pad = moe_align_block_size(topk_ids, cfg["BLOCK_SIZE_M"], E)
            invoke_fused_moe_kernel(a1, w1, None, c1, None, w1_s, None, topk_w, topk_ids, st_ids, e_ids, n_pad, False,
                                    TOPK, cfg, tl.bfloat16, True, False, False, False, False, block_shape=[128, 128])

        def down():
            st_ids, e_ids, n_pad = moe_align_block_size(topk_ids, cfg["BLOCK_SIZE_M"], E)
            invoke_fused_moe_kernel(a2, w2, None, c2, None, w2_s, None, topk_w, topk_ids, st_ids, e_ids, n_pad, True,
                                    1, dcfg, tl.bfloat16, True, False, False, False, False, block_shape=[128, 128])

        us = timed(gate_up)
        row("moe", "experts gate_up N=1024 K=4096", m, us, uniq * (2 * I * H + 2 * I * H // 16384 * 4) + m * H * 2,
            f"({uniq} experts)")
        us = timed(down)
        row("moe", "experts down N=4096 K=512", m, us, uniq * (H * I + H * I // 16384 * 4) + m * TOPK * (I + H) * 2,
            f"({uniq} experts)")
