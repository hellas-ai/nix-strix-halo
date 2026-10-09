"""Offline qualification of HIP sampling without acquiring a campaign GPU.

Run with the built runtime's sglang-python and TRITON_INTERPRET=1. Tests execute
the installed proposal/target transforms and rejection kernel, not a copy of
their implementations. Meta tensors exercise capture device placement.
"""
import ast
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Optional

os.environ["TRITON_INTERPRET"] = "1"
import torch
import sglang

torch.set_num_threads(1)
root = Path(sglang.__file__).parent


def functions(path, names, namespace):
    mod = ast.parse((root / path).read_text())
    selected = [n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(selected) == len(names)
    exec(compile(ast.Module(selected, []), str(path), "exec"), namespace)
    return namespace


# GPU capture metadata can be validated without a GPU by using meta tensors.
graph = ast.parse((root / "srt/speculative/eagle_draft_cuda_graph_runner.py").read_text())
metadata = next(
    n for n in ast.walk(graph)
    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "sampling_info" for t in n.targets)
)
env = {"torch": torch, "SamplingBatchInfo": SimpleNamespace, "num_seqs": 3,
       "self": SimpleNamespace(temperatures=torch.ones(3, 1, device="meta"),
                               model_runner=SimpleNamespace(model_config=SimpleNamespace(vocab_size=8)))}
exec(compile(ast.Module([metadata], []), "graph metadata", "exec"), env)
si = env["sampling_info"]
assert {si.temperatures.device.type, si.top_ps.device.type, si.top_ks.device.type, si.min_ps.device.type} == {"meta"}

spec = functions("srt/speculative/spec_utils.py", ["glm53_draft_temperatures", "fast_sample", "sample_draft_proposal"],
                 {"torch": torch, "_is_hip": False,
                  "envs": SimpleNamespace(SGLANG_OPT_USE_GUMBEL_SAMPLE=SimpleNamespace(get=lambda: True))})
assert spec["glm53_draft_temperatures"](si).device.type == "meta"
mixed = SimpleNamespace(temperatures=torch.tensor([[1.0], [0.7], [1.0]]), top_ks=torch.tensor([1, 100, 1]))
assert torch.equal(spec["glm53_draft_temperatures"](mixed), torch.tensor([[1e-5], [0.7], [1e-5]]))

# Deliberately divergent rank RNG: the broadcast replaces a non-root proposal
# before its probability is gathered. The returned q remains the actual draw q.
calls = []
fake_group = SimpleNamespace(world_size=4, broadcast=lambda token, src: (calls.append((token.clone(), src)), token.fill_(2)))
sys.modules["sglang.srt.distributed"] = SimpleNamespace(get_tp_group=lambda: fake_group)
spec["_is_hip"] = True
q, qx, x = spec["sample_draft_proposal"](torch.tensor([[1., 2., 3.]], dtype=torch.bfloat16), torch.ones(1, 1))
assert calls and calls[0][1] == 0 and x.item() == 2
assert q.dtype == torch.float32 and torch.equal(qx, q[:, 2:3])

target = functions("srt/speculative/eagle_utils.py", ["_glm53_hip_chain_target_probs"],
                   {"torch": torch, "SamplingBatchInfo": object})["_glm53_hip_chain_target_probs"]
sampler = functions("srt/layers/sampler.py", ["top_k_top_p_min_p_sampling_from_probs_torch"],
                    {"torch": torch, "Optional": Optional})["top_k_top_p_min_p_sampling_from_probs_torch"]
torch.manual_seed(43)
width = 4
logits = torch.randn(12, 31) * 3
si = SimpleNamespace(temperatures=torch.tensor([[1.0], [0.7], [1.0]]), top_ks=torch.tensor([31, 5, 1]),
                     top_ps=torch.tensor([0.95, 0.9, 1.0]), min_ps=torch.tensor([0., 0.15, 0.]),
                     need_top_k_sampling=True, need_top_p_sampling=True, need_min_p_sampling=True)
p = target(logits, si, width)
plain = torch.softmax(logits / si.temperatures.repeat_interleave(width, 0), -1)
_, weights, order, _ = sampler(plain, si.top_ks.repeat_interleave(width), si.top_ps.repeat_interleave(width),
                              si.min_ps.repeat_interleave(width), True, None, None, return_filtered_probs=True)
reference = torch.zeros_like(p).scatter_(1, order.long(), weights / weights.sum(-1, keepdim=True))
torch.testing.assert_close(p, reference)
assert torch.all(p[8:].amax(-1) == 1)

sys.modules["sglang.srt.speculative.eagle_utils"] = SimpleNamespace(_glm53_hip_chain_target_probs=target)
dflash = functions("srt/speculative/dflash_utils.py", ["build_dflash_verify_target_probs"],
                   {"torch": torch, "Any": object, "Optional": Optional, "is_hip": lambda: True})
torch.testing.assert_close(dflash["build_dflash_verify_target_probs"](
    next_token_logits=logits, sampling_info=si, draft_token_num=width, bs=3), p.view(3, width, -1))

# Run the actual Triton kernel on CPU. Analytically integrate its first output
# over every draft choice and accept/reject branch; the result must be p.
file = root / "kernels/ops/speculative/reject_sampling.py"
module_spec = importlib.util.spec_from_file_location("reject_sampling_cpu", file)
kernel = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(kernel)


def verify(candidates, probs, drafts, coins, finals):
    bs, w = candidates.shape
    retrieve = torch.arange(bs * w, dtype=torch.int32).view(bs, w)
    pred = torch.full((bs * w,), -1, dtype=torch.int32)
    index = torch.full((bs, w), -1, dtype=torch.int32)
    count = torch.empty(bs, dtype=torch.int32)
    kernel.chain_speculative_sampling_triton(pred, index, count, candidates, retrieve, retrieve, retrieve,
                                             coins, finals, probs, drafts, 1., 1., True)
    return pred.view(bs, w), index, count


for proposal in (torch.tensor([0., 1., 0., 0.]), torch.tensor([0.1, 0.4, 0.2, 0.3])):
    goal = torch.tensor([0.3, 0.1, 0.4, 0.2])
    cases, mass = [], []
    for x in range(4):
        qx = float(proposal[x])
        if not qx:
            continue
        accept = min(1., float(goal[x]) / qx)
        cases.append((x, accept / 2, 0.5, x))
        mass.append(qx * accept)
        if accept < 1:
            residual = (goal - proposal).clamp_min(0)
            residual /= residual.sum()
            prefix = 0.
            for token, probability in enumerate(residual.tolist()):
                if probability:
                    cases.append((x, (1 + accept) / 2, prefix + probability / 2, token))
                    mass.append(qx * (1 - accept) * probability)
                prefix += probability
    bs = len(cases)
    pred, _, _ = verify(torch.tensor([[0, x] for x, _, _, _ in cases]), goal.expand(bs, 2, 4).clone(),
                         proposal.expand(bs, 1, 4).clone(), torch.tensor([[c, 0] for _, c, _, _ in cases]),
                         torch.tensor([f for _, _, f, _ in cases]))
    expected = torch.tensor([token for _, _, _, token in cases])
    assert torch.equal(pred[:, 0], expected)
    emitted = torch.zeros(4).scatter_add_(0, pred[:, 0].long(), torch.tensor(mass))
    torch.testing.assert_close(emitted, goal)

# Vocab crosses a kernel tile; all drafts accepted and width-one bonus-only.
for w in (1, 2, 4, 8):
    vocab = 8193
    probs = torch.zeros(2, w, vocab)
    probs[:, :, 8192] = 1
    proposals = torch.zeros(2, max(w - 1, 1), vocab)
    proposals[:, :, 8192] = 1
    pred, idx, count = verify(torch.full((2, w), 8192, dtype=torch.int64), probs, proposals,
                              torch.full((2, w), 0.5), torch.full((2,), 0.9))
    assert torch.all(count == w - 1) and torch.all(pred == 8192)
    assert torch.equal(idx, torch.arange(2 * w, dtype=torch.int32).view(2, w))
print("PASS: capture devices, mixed greedy rows, HIP TP draft sync, target filtering, exact rejection mass, widths 1/2/4/8")
