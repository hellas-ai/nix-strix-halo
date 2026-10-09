#!/usr/bin/env python3
"""GPU check for sglang-glm53-rocm patch 0033: RDNA sparse MLA (glm53_sparse_mla.py) for decode and verify batches.

DSA attention on GLM-5.3 TP4: 16 heads per rank, 512-wide absorbed rows (no rope tail), BF16 KV, index_topk 2048.
SGLang's Triton sparse-MLA kernels spill heavily on gfx1151 (1,000-3,600 VGPRs per program). For 1..32 query tokens
and a short (300 selected rows, the rest -1) and a full (2048) selection this prints the relative error of the
SGLang kernels and of glm53_sparse_mla against FP64, bitwise determinism and the cold-cache time (256 MB read-only
flush between calls, calls queued without host syncs) of the shipped verify entry (triton_sparse_mla_fwd), the
shipped decode entry (triton_sparse_mla_decode_splitk) and glm53_sparse_mla, against the floor of reading the
selected KV rows once at 205 GB/s. Run on a node GPU with the GLM runtime's sglang-python; an optional module path
tests a candidate glm53_sparse_mla.py.

    glm53-sparse-mla-check.py [tokens csv] [module path]
"""
import importlib.util
import os
import statistics as st
import sys

os.environ["SGLANG_GLM53_SPARSE_MLA_RDNA"] = "0"  # the shipped entries below must keep their own kernels
import torch  # noqa: E402

from sglang.kernels.ops.attention.dsa import triton_sparse_mla as tsm  # noqa: E402
from sglang.kernels.ops.attention.dsa import triton_sparse_mla_decode as tsd  # noqa: E402

if len(sys.argv) > 2:
    spec = importlib.util.spec_from_file_location("smla", sys.argv[2])
    smla = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smla)
else:
    from sglang.kernels.ops.attention.dsa import glm53_sparse_mla as smla

dev = "cuda"
torch.manual_seed(0)
ROWS = [int(r) for r in (sys.argv[1] if len(sys.argv) > 1 else "1,2,3,4,6,8,12,16,24,32").split(",")]
H, DV, TOPK = 16, 512, 2048
POOL = 64 * 1024
scratch = torch.empty(256 * 2**20 // 4, device=dev, dtype=torch.float32)
kv = (torch.randn(POOL, 1, DV, device=dev) * 0.5).to(torch.bfloat16)
sm_scale = DV ** -0.5


def timed(fn, reps=30):
    fn()
    torch.cuda.synchronize()
    evs = []
    for _ in range(reps):
        scratch.sum()  # read-only flush; all calls queued without host syncs
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        evs.append((a, b))
    torch.cuda.synchronize()
    return st.median(a.elapsed_time(b) for a, b in evs) * 1e3


def reference(q, idx):
    out = torch.zeros(q.shape[0], H, DV, dtype=torch.float64, device=dev)
    for t in range(q.shape[0]):
        sel = idx[t, 0]
        sel = sel[sel >= 0]
        if sel.numel():
            k = kv[sel, 0].double()
            out[t] = torch.softmax((q[t].double() @ k.t()) * sm_scale, -1) @ k
    return out


ok = True
for ctx in (300, 2048):
    for t in ROWS:
        q = (torch.randn(t, H, DV, device=dev) * 0.5).to(torch.bfloat16)
        q_rope = q[:, :, :0]
        idx = torch.full((t, 1, TOPK), -1, dtype=torch.int32, device=dev)
        for i in range(t):
            idx[i, 0, :ctx] = torch.randperm(POOL, device=dev)[:ctx].to(torch.int32)
        ref = reference(q, idx)

        def err(out):
            return ((out[0].double() - ref).norm() / ref.norm()).item()

        e_fwd = err(tsm.triton_sparse_mla_fwd(q, q_rope, kv, idx, sm_scale, DV))
        e_dec = err(tsd.triton_sparse_mla_decode_splitk(q, q_rope, kv, idx, sm_scale, DV))
        out = smla.sparse_mla(q, kv, idx, sm_scale)
        e_new = err(out)
        same = torch.equal(out, smla.sparse_mla(q, kv, idx, sm_scale))
        ok &= same and e_new < 1e-2
        t_fwd = timed(lambda: tsm.triton_sparse_mla_fwd(q, q_rope, kv, idx, sm_scale, DV))
        t_dec = timed(lambda: tsd.triton_sparse_mla_decode_splitk(q, q_rope, kv, idx, sm_scale, DV))
        t_new = timed(lambda: smla.sparse_mla(q, kv, idx, sm_scale))
        kvb = t * ctx * DV * 2
        print(f"ctx {ctx:4d} tokens {t:2d}: rel err vs fp64 verify-entry {e_fwd:.1e} decode-entry {e_dec:.1e} rdna "
              f"{e_new:.1e} deterministic {same} | verify-entry {t_fwd:7.1f} us  decode-entry {t_dec:7.1f} us  rdna "
              f"{t_new:6.1f} us (splits {smla.default_splits(t, TOPK, smla.CONFIG[0])}; KV floor "
              f"{kvb / 205e9 * 1e6:.1f} us)", flush=True)
# A graph-padded query has no selected KV rows and must produce zeros rather than NaN or stale output.
q = torch.randn(4, H, DV, device=dev, dtype=torch.bfloat16)
idx = torch.full((4, 1, TOPK), -1, dtype=torch.int32, device=dev)
idx[:3, 0, :300] = torch.arange(300, device=dev, dtype=torch.int32)
zero = bool((smla.sparse_mla(q, kv, idx, sm_scale)[0, 3] == 0).all())
ok &= zero
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    graph_out = smla.sparse_mla(q, kv, idx, sm_scale)
idx.fill_(-1)
graph.replay()
graph_ok = bool((graph_out == 0).all())
ok &= graph_ok
print(f"graph-padded query is zero: {zero}; graph replay updates KV selection: {graph_ok}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
