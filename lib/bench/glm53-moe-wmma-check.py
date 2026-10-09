#!/usr/bin/env python3
"""GLM-5.3-Flash prefill MoE GEMM on gfx1151: SGLang's block-FP8 fused_moe_kernel against the patch-0016 kernel
(sglang/kernels/ops/moe/glm53_moe_wmma.py: FP8->FP16 conversion once per element, FP16 WMMA, same quantisation).

TP4 shapes per rank: E=288 experts, top-8, gate_up N=1024 K=4096, down N=4096 K=512, block [128, 128] FP8 weights,
per-token-group FP8 activations. For each M (tokens per chunk) it routes M tokens (uniform or skewed expert
popularity), runs gate_up and down through invoke_fused_moe_kernel (shipped config) and through the new kernel at
each BLOCK_M, and prints the times, effective expert-weight bandwidth, TFLOP/s, and how many output values differ
(the new kernel is designed to be bitwise identical: every row is computed from the same e4m3 values with the same
WMMA chain and epilogue). Run on a free node GPU with the GLM runtime's sglang-python:

    glm53-moe-wmma-check.py [--module path/to/glm53_moe_wmma.py] [--m 256,1024] [--bm 32,64] [--routing skewed]
    glm53-moe-wmma-check.py --interpret     # CPU: Triton interpreter, small shapes against a float64 reference
"""
import argparse
import importlib.util
import inspect
import json
import os
import statistics as st
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--module", help="glm53_moe_wmma.py to test (default: the runtime's sglang.kernels.ops.moe)")
ap.add_argument("--interpret", action="store_true")
ap.add_argument("--m", default="32,256,1024,2048")
ap.add_argument("--bm", default="0", help="comma list of BLOCK_M (routing alignment); 0 = the module's AUTO_BLOCK_M")
ap.add_argument("--bn", default="0", help="comma list; 0 = the module's AUTO_TILES")
ap.add_argument("--warps", default="0", help="comma list; 0 = the module's default")
ap.add_argument("--stages", default="1", help="comma list of software-pipelining stages")
ap.add_argument("--group-m", default="8", help="comma list of GROUP_SIZE_M")
ap.add_argument("--bk", default="0", help="comma list of K sub-block widths (32, 64, 128; 0 = auto)")
ap.add_argument("--prefetch", default="0", help="comma list: 0 plain loop, 1 manual double buffering")
ap.add_argument("--down-only", action="store_true")
ap.add_argument("--up-only", action="store_true")
ap.add_argument("--no-ref", action="store_true", help="skip the shipped kernel (timing sweeps)")
ap.add_argument("--routing", default="skewed", choices=("uniform", "skewed"))
ap.add_argument("--reps", type=int, default=10)
args = ap.parse_args()
if args.interpret:
    os.environ["TRITON_INTERPRET"] = "1"

import torch  # noqa: E402

if args.module:
    spec = importlib.util.spec_from_file_location("glm53_moe_wmma", args.module)
    mw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mw)
else:
    from sglang.kernels.ops.moe import glm53_moe_wmma as mw

fp8 = torch.float8_e4m3fn
torch.manual_seed(0)


def route(m, e, topk, kind, dev):
    if kind == "uniform":
        logits = torch.rand(m, e, device=dev)
    else:
        # Popularity skew similar to a trained router: per-expert log-popularity ~ N(0, 1).
        pop = torch.randn(e, device=dev)
        logits = pop[None, :] + torch.randn(m, e, device=dev) * 0.7
    ids = logits.topk(topk, dim=1).indices.to(torch.int32)
    w = torch.softmax(torch.randn(m, topk, device=dev), dim=-1)
    return ids, w


def align_py(topk_ids, bm, e):
    flat = topk_ids.flatten().cpu()
    sorted_ids, expert_ids = [], []
    for x in range(e):
        idx = (flat == x).nonzero().flatten().tolist()
        if not idx:
            continue
        pad = (-len(idx)) % bm
        sorted_ids += idx + [flat.numel()] * pad
        expert_ids += [x] * ((len(idx) + pad) // bm)
    dev = topk_ids.device
    return (torch.tensor(sorted_ids, dtype=torch.int32, device=dev), torch.tensor(expert_ids, dtype=torch.int32, device=dev),
            torch.tensor([len(sorted_ids)], dtype=torch.int32, device=dev))


def reference(a16, a_s, w, w_s, ids, topk_w, top_k, mul):
    """float64: out[r] = sum_kb (A[r // top_k, kb] . W[e, :, kb]) * a_s * w_s (* routed weight)."""
    wf = w.float().double()
    e, n, k = w.shape
    out = torch.zeros(ids.numel(), n, dtype=torch.float64)
    flat = ids.flatten()
    for r in range(flat.numel()):
        x = int(flat[r])
        a = a16[r // top_k].double()
        for kb in range(k // 128):
            sl = slice(kb * 128, kb * 128 + 128)
            part = wf[x][:, sl] @ a[sl]
            out[r] += part * a_s[r // top_k, kb].double() * w_s[x, :, kb].double().repeat_interleave(128)
        if mul:
            out[r] *= topk_w.flatten()[r].double()
    return out


def interpret_check():
    dev = "cpu"
    e, topk, m = 6, 2, 37
    ok = True
    for n, k in ((256, 384), (384, 256), (256, 512)):
        w = (torch.randn(e, n, k) * 0.05).to(fp8)
        w[0, 0, :8] = torch.tensor([0.0, 2.0**-9, -(2.0**-9), 3 * 2.0**-9, 448.0, -448.0, 2.0**-6, -0.0]).to(fp8)
        w_s = torch.rand(e, n // 128, k // 128) * 0.01 + 1e-3
        x = torch.randn(m, k).to(torch.bfloat16)
        x[3, :5] = torch.tensor([0.0, 1e-30, -3e4, 1e-3, 7.0])
        a16, a_s = mw.quant_widen(x)
        # Scales must match the per-token-group quantisation exactly, and every FP16 activation must be an e4m3 value.
        # (The values themselves are compared bitwise on the GPU: the interpreter's numpy FP32->FP8 cast mis-rounds
        # at binade boundaries, e.g. 124.3 -> 64.)
        s_ref = torch.clamp(x.float().view(m, -1, 128).abs().amax(-1), min=1e-10) / 448.0
        q_ref = torch.clamp(x.float().view(m, -1, 128) * (1.0 / s_ref)[..., None], -448, 448).to(fp8).float()
        ok &= torch.equal(a_s, s_ref) and torch.equal(a16.float().to(fp8).float(), a16.float())
        all_e4m3 = torch.arange(256, dtype=torch.uint8).view(fp8)
        widened = mw.widen(all_e4m3)
        finite = ~torch.isnan(all_e4m3.float())
        ok &= torch.equal(widened[finite].view(torch.int16), all_e4m3.to(torch.float16)[finite].view(torch.int16))
        ok &= torch.equal(torch.isnan(widened), torch.isnan(all_e4m3.float()))
        ok &= torch.equal(mw.widen(q_ref.view(m, k).to(fp8)).float(), q_ref.view(m, k))
        ids, topk_w = route(m, e, topk, "skewed", dev)
        for top_k, mul in ((topk, False), (1, True)):
            a_in, as_in = (a16, a_s) if top_k == topk else (a16.repeat_interleave(topk, 0), a_s.repeat_interleave(topk, 0))
            ref = reference(a_in, as_in, w, w_s, ids, topk_w, top_k, mul)
            for bm in (16, 32):
                st_ids, e_ids, n_pad = align_py(ids, bm, e)
                c = torch.full((m * topk, n), float("nan"), dtype=torch.bfloat16)
                mw.moe_gemm(a_in, as_in, w, w_s, c, topk_w, st_ids, e_ids, n_pad, mul, top_k, ids.numel(), bm, 128)
                err = (c.double() - ref).abs().max().item()
                rel = err / ref.abs().max().item()
                good = rel < 1e-2 and not torch.isnan(c).any()
                ok &= good
                print(f"interpret N={n} K={k} top_k={top_k} BLOCK_M={bm}: max |err| {err:.3e} (rel {rel:.2e}) {'ok' if good else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return st.median(ts)


def gpu_check():
    import triton.language as tl
    from pathlib import Path

    import sglang.srt.layers.moe.moe_runner.triton_utils as triton_utils
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
    from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size

    os.environ["SGLANG_GLM53_MOE_WMMA"] = "0"  # invoke_fused_moe_kernel = the shipped kernel
    dev = "cuda"
    E, H, I, TOPK = 288, 4096, 512, 8
    w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(fp8)
    w1_s = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01 + 0.001
    w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(fp8)
    w2_s = torch.rand(E, H // 128, I // 128, device=dev) * 0.01 + 0.001
    cfg_dir = Path(triton_utils.__file__).parent / "configs" / "triton_3_8_0"

    def shipped(m, down):
        f = cfg_dir / f"E={E},N={I},device_name=AMD_Radeon_8060S_Graphics,dtype=fp8_w8a8,block_shape=[128, 128]{'_down' if down else ''}.json"
        cfgs = json.loads(f.read_text())
        return cfgs[min(cfgs, key=lambda k: abs(int(k) - m))]

    for m in [int(v) for v in args.m.split(",")]:
        ids, topk_w = route(m, E, TOPK, args.routing, dev)
        active = int(torch.unique(ids).numel())
        x1 = torch.randn(m, H, device=dev).to(torch.bfloat16)
        x2 = (torch.randn(m * TOPK, I, device=dev) * 0.5).to(torch.bfloat16)
        for down, (x, w, w_s, n, k, top_k, mul) in ((False, (x1, w1, w1_s, 2 * I, H, TOPK, False)),
                                                    (True, (x2, w2, w2_s, H, I, 1, True))):
            if (down and args.up_only) or (not down and args.down_only):
                continue
            name = "down   " if down else "gate_up"
            wbytes = active * n * k
            flops = 2 * m * TOPK * n * k
            cfg = dict(shipped(m, down))
            st_ids, e_ids, n_pad = moe_align_block_size(ids, cfg["BLOCK_SIZE_M"], E)
            c_ref = torch.empty(m * TOPK, n, device=dev, dtype=torch.bfloat16)
            run_ref = lambda: invoke_fused_moe_kernel(  # noqa: E731
                x, w, None, c_ref, None, w_s, None, topk_w, ids, st_ids, e_ids, n_pad, mul, top_k, cfg,
                tl.bfloat16, True, False, False, False, False, block_shape=[128, 128])
            t_ref = float("nan") if args.no_ref else timed(run_ref, args.reps)
            if args.no_ref:
                run_ref()
            line = (f"M={m:5d} {name} active experts {active:3d}: shipped {t_ref:7.2f} ms "
                    f"({wbytes / t_ref / 1e6:4.0f} GB/s, {flops / t_ref / 1e9:5.1f} TFLOP/s) cfg BM{cfg['BLOCK_SIZE_M']}/BN{cfg['BLOCK_SIZE_N']}")
            print(line)
            q8, q8_s = per_token_group_quant_fp8(x, 128)
            for bm in [int(v) or mw.block_m(m) for v in args.bm.split(",")]:
                for bn, warps, stages, gm, bk, pf in [
                        (int(b), int(v), int(g), int(q), int(kk), int(f)) for b in args.bn.split(",")
                        for v in args.warps.split(",") for g in args.stages.split(",")
                        for q in args.group_m.split(",") for kk in args.bk.split(",") for f in args.prefetch.split(",")]:
                    st2, e2, n2 = moe_align_block_size(ids, bm, E)
                    c = torch.empty_like(c_ref)

                    def run_new():
                        a16, a_s = mw.quant_widen(x)
                        kwargs = {"num_tokens": m}
                        if "prefetch" in inspect.signature(mw.moe_gemm).parameters:
                            kwargs["prefetch"] = pf
                        elif pf:
                            raise ValueError("this module has no prefetch implementation")
                        mw.moe_gemm(a16, a_s, w, w_s, c, topk_w, st2, e2, n2, mul, top_k, ids.numel(), bm, bn, warps,
                                    stages, gm, bk, **kwargs)

                    try:
                        t = timed(run_new, args.reps)
                    except Exception as e:  # noqa: BLE001 - configs that do not compile are reported and skipped
                        print(f"            new BM{bm:3d}/BN{bn:3d}/W{warps}/S{stages}/G{gm}/K{bk}/P{pf}: {type(e).__name__}")
                        continue
                    a16, a_s = mw.quant_widen(x)
                    same_q = torch.equal(a_s, q8_s) and torch.equal(a16, q8.to(torch.float16))
                    diff = (c.float() - c_ref.float()).abs()
                    ndiff = int((c.view(torch.int16) != c_ref.view(torch.int16)).sum())
                    print(f"            new BM{bm:3d}/BN{bn:3d}/W{warps}/S{stages}/G{gm}/K{bk}/P{pf}: {t:7.2f} ms ({wbytes / t / 1e6:4.0f} GB/s, "
                          f"{flops / t / 1e9:5.1f} TFLOP/s) x{t_ref / t:4.2f}; activations identical {same_q}; "
                          f"outputs differing {ndiff}/{c.numel()} (max |d| {diff.max().item():.3g})")
            sys.stdout.flush()


if args.interpret:
    interpret_check()
else:
    gpu_check()
