#!/usr/bin/env python3
"""GPU check for sglang-glm53-rocm patch 0032: the expert-grouped WMMA GEMV for GLM-5.3-Flash's routed experts.

A speculative-verify step runs M = running requests x verify width rows (2..32) through each MoE layer: S = 8M
(token, expert) slots over 288 experts, ~105 distinct experts at M=16. The per-slot expert GEMV (0003/0004/0012)
streams an expert once per slot that chose it; glm53_moe_grouped streams it once per step. For gate_up (N=1024,
K=4096) and down (N=4096, K=512) at every row count, with uniform random routing and with "verify-like" routing (each
request's 4 draft rows share half of their experts), this prints:
  - relative L2 error against an FP64 reference (sampled slots) and against the per-slot GEMV;
  - bitwise determinism (two calls) and row-count invariance (the slots of the first 3 tokens of an M-row call ==
    a 3-row call), zero output for invalid (negative) expert ids;
  - median cold-cache time (256 MB rewritten between calls) of the per-slot GEMV, the shipped dispatch (GEMV to
    16 rows, fused_moe beyond) and the grouped kernel, against the floor of reading each distinct expert's slice once
    at 205 GB/s.
Run on a node GPU with the GLM runtime's sglang-python. An optional module path tests a candidate
glm53_moe_grouped.py.

    glm53-moe-grouped-check.py [rows csv] [module path]
"""
import importlib.util
import os
import statistics as st
import sys

os.environ["SGLANG_GLM53_MOE_GEMV_MAX_ROWS"] = "16"
os.environ["SGLANG_GLM53_MOE_GROUPED"] = "0"  # the shipped dispatch below must not take the grouped path
import torch  # noqa: E402
import triton.language as tl  # noqa: E402

from sglang.kernels.ops.moe import fused_moe_triton_kernels as fmk  # noqa: E402
from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8  # noqa: E402
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size  # noqa: E402

if len(sys.argv) > 2:
    spec = importlib.util.spec_from_file_location("mg", sys.argv[2])
    mg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mg)
else:
    from sglang.kernels.ops.moe import glm53_moe_grouped as mg

dev = "cuda"
torch.manual_seed(0)
ROWS = [int(r) for r in (sys.argv[1] if len(sys.argv) > 1 else "1,2,3,4,6,8,12,16,24,32").split(",")]
E, H, I, TOPK = 288, 4096, 512, 8
fp8 = torch.float8_e4m3fn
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


def routing(m, verify_like, g):
    ids = []
    for t in range(m):
        if verify_like and t % 4:
            # a draft row of the same request: half of the previous row's experts, half fresh
            prev = ids[-1][: TOPK // 2]
            rest = [e for e in torch.randperm(E, device=dev, generator=g).tolist() if e not in prev][: TOPK // 2]
            ids.append(prev + rest)
        else:
            ids.append(torch.randperm(E, device=dev, generator=g)[:TOPK].tolist())
    return torch.tensor(ids, dtype=torch.int32, device=dev)


w1 = (torch.randn(E, 2 * I, H, device=dev) * 0.05).to(fp8)
w1_s = torch.rand(E, 2 * I // 128, H // 128, device=dev) * 0.01 + 0.001
w2 = (torch.randn(E, H, I, device=dev) * 0.05).to(fp8)
w2_s = torch.rand(E, H // 128, I // 128, device=dev) * 0.01 + 0.001
ok = True
for verify_like in (False, True):
    for down, name in ((False, "gate_up N=1024 K=4096"), (True, "down N=4096 K=512")):
        w, ws, n, k, top_k = (w2, w2_s, H, I, 1) if down else (w1, w1_s, 2 * I, H, TOPK)
        per_expert = n * k * (1 + 4 / 16384)
        print(f"== {name}, {'verify-like' if verify_like else 'uniform'} routing")
        for m in ROWS:
            g = torch.Generator(device=dev).manual_seed(1000 + m)
            ids = routing(m, verify_like, g)
            tw = torch.softmax(torch.randn(m, TOPK, device=dev), dim=-1)
            rows = m * TOPK if down else m
            a, asc = per_token_group_quant_fp8(torch.randn(rows, k, device=dev, dtype=torch.bfloat16), 128)
            uniq = int(torch.unique(ids).numel())
            floor = uniq * per_expert / 205e9 * 1e6
            c = torch.empty(m * TOPK, n, device=dev, dtype=torch.bfloat16)
            ref = torch.empty_like(c)
            kg = min(16, (k // 128) & -(k // 128))

            def per_slot():
                fmk._gfx1151_fp8_moe_gemv[(n // 2, m * TOPK)](
                    a, w, ref, asc, ws, ids, tw, n, k, asc.stride(0), asc.stride(1), top_k, down, 2, kg,
                    num_warps=4, num_stages=1)

            def grouped():
                mg.grouped_gemv(a, asc, w, ws, c, ids, tw, down, top_k)

            cfg = shipped_configs(m)[1 if down else 0]
            c3 = torch.empty(m, TOPK, n, device=dev, dtype=torch.bfloat16)

            def shipped():
                st_ids, e_ids, n_pad = moe_align_block_size(ids, cfg["BLOCK_SIZE_M"], E)
                fmk.invoke_fused_moe_kernel(a, w, None, c3, asc, ws, None, tw, ids, st_ids, e_ids, n_pad, down,
                                            top_k, cfg, tl.bfloat16, True, False, False, False, False,
                                            block_shape=[128, 128])

            per_slot()
            grouped()
            c2 = c.clone()
            grouped()
            same = torch.equal(c, c2)
            rel_slot = ((c.float() - ref.float()).norm() / ref.float().norm()).item()
            errs = []
            for s in range(0, m * TOPK, max(1, m * TOPK // 5)):
                e = int(ids.view(-1)[s])
                arow = s if down else s // TOPK
                A = (a[arow].double().view(-1, 128) * asc[arow].double()[:, None]).view(-1)
                W = (w[e].double().view(n // 128, 128, k // 128, 128) * ws[e].double()[:, None, :, None]).view(n, k)
                r = W @ A * (float(tw.view(-1)[s]) if down else 1.0)
                errs.append(((c[s].double() - r).norm() / r.norm()).item())
            inv = True
            if m >= 3:
                s3 = 3 * TOPK
                c_small = torch.empty(s3, n, device=dev, dtype=torch.bfloat16)
                a3, asc3 = (a[:s3].contiguous(), asc[:s3].contiguous()) if down else (a[:3].contiguous(), asc[:3].contiguous())
                mg.grouped_gemv(a3, asc3, w, ws, c_small, ids[:3].contiguous(), tw[:3].contiguous(), down, top_k)
                inv = torch.equal(c_small, c[:s3])
            ok &= same and inv and max(errs) < 1e-2
            t_slot, t_grp, t_ship = timed(per_slot), timed(grouped), timed(shipped)
            print(f"  M={m:2d} {uniq:3d} experts: rel L2 vs fp64 {max(errs):.1e} vs per-slot {rel_slot:.1e} "
                  f"deterministic {same} row-invariant {inv} | per-slot {t_slot:7.1f} us ({100 * floor / t_slot:3.0f}%)"
                  f"  shipped {t_ship:7.1f} us ({100 * floor / t_ship:3.0f}%)  grouped {t_grp:7.1f} us "
                  f"({100 * floor / t_grp:3.0f}% of {floor:.0f} us floor)", flush=True)
# invalid ids (graph padding rows) are written as zeros
m = 4
ids = torch.stack([torch.randperm(E, device=dev)[:TOPK] for _ in range(m)]).to(torch.int32)
ids[3] = -1
a, asc = per_token_group_quant_fp8(torch.randn(m, H, device=dev, dtype=torch.bfloat16), 128)
c = torch.full((m * TOPK, 2 * I), 7.0, device=dev, dtype=torch.bfloat16)
mg.grouped_gemv(a, asc, w1, w1_s, c, ids, torch.rand(m, TOPK, device=dev), False, TOPK)
zero = bool((c[3 * TOPK:] == 0).all())
ok &= zero
# one expert chosen by every one of 32 rows (two 16-row tiles) against the per-slot GEMV
m = 32
ids = torch.stack([torch.randperm(E, device=dev)[:TOPK] for _ in range(m)]).to(torch.int32)
ids[:, 0] = 5
ids[:, 1:] = torch.where(ids[:, 1:] == 5, 6, ids[:, 1:])
a, asc = per_token_group_quant_fp8(torch.randn(m, H, device=dev, dtype=torch.bfloat16), 128)
tw = torch.rand(m, TOPK, device=dev)
c = torch.empty(m * TOPK, 2 * I, device=dev, dtype=torch.bfloat16)
ref = torch.empty_like(c)
mg.grouped_gemv(a, asc, w1, w1_s, c, ids, tw, False, TOPK)
fmk._gfx1151_fp8_moe_gemv[(2 * I // 2, m * TOPK)](a, w1, ref, asc, w1_s, ids, tw, 2 * I, H, asc.stride(0), asc.stride(1),
                                                   TOPK, False, 2, 16, num_warps=4, num_stages=1)
rel = ((c.float() - ref.float()).norm() / ref.float().norm()).item()
ok &= rel < 1e-2
# The route metadata is rebuilt inside each graph replay. Change routing in-place after capture,
# including a padded token, and compare every output with an eager call using the changed inputs.
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    mg.grouped_gemv(a, asc, w1, w1_s, c, ids, tw, False, TOPK)
ids[0] = -1
ids[1] = torch.arange(TOPK, device=dev, dtype=torch.int32)
graph.replay()
expected = torch.empty_like(c)
mg.grouped_gemv(a, asc, w1, w1_s, expected, ids, tw, False, TOPK)
graph_ok = torch.equal(c, expected) and bool((c[:TOPK] == 0).all())
ok &= graph_ok
print(f"invalid expert ids give zero rows: {zero}; 32 rows on one expert: rel L2 vs per-slot {rel:.1e}; "
      f"graph replay updates routing: {graph_ok}; "
      f"{'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
