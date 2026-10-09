#!/usr/bin/env python3
"""Qualify the opt-in BF16-exact mHC single-part specialization (0019).

--cpu --source path: cached eligibility, no warm-cache sync, all 90 checkpoint mHC weights.
GPU: compare single/three parts including nonfinite inputs, time both projection and full mHC pre.
"""
import argparse
import ast
import json
import os
from pathlib import Path
import statistics
import struct
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--cpu", action="store_true")
p.add_argument("--source", type=Path)
p.add_argument("--model", type=Path, default=Path("/models/GLM-5.3-Flash-FP8"))
p.add_argument("--rows", default="1024,4096")
p.add_argument("--reps", type=int, default=10)
args = p.parse_args()


def checkpoint_weights():
    idx = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    names = sorted(k for k in idx if k.endswith(("hc_attn_fn", "hc_ffn_fn")) and int(k.split(".layers.")[1].split(".")[0]) < 45)
    assert len(names) == 90, len(names)
    files = {}
    for name in names:
        f = args.model / idx[name]
        if f not in files:
            with f.open("rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                files[f] = (8 + n, json.loads(fh.read(n)))
        start, header = files[f]
        v = header[name]
        assert v["dtype"] == "BF16" and v["shape"] == [24, 16384], (name, v)
        a, b = v["data_offsets"]
        with f.open("rb") as fh:
            fh.seek(start + a)
            data = bytearray(fh.read(b - a))
        yield name, torch.frombuffer(data, dtype=torch.bfloat16).reshape(v["shape"]).float()


if args.cpu:
    assert args.source
    tree = ast.parse(args.source.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_glm53_mhc_weight_split")
    scope = {"torch": torch, "_GLM53_MHC_W_SPLITS": {}}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(args.source), "exec"), scope)
    split = scope["_glm53_mhc_weight_split"]
    os.environ["SGLANG_GLM53_MHC_SINGLE_PART"] = "1"
    torch.manual_seed(8)
    exact = torch.randn(24, 16384).bfloat16().float()
    first = split(exact)
    assert len(first) == 1 and torch.equal(first[0].float(), exact)
    item = torch.Tensor.item
    try:
        torch.Tensor.item = lambda self: (_ for _ in ()).throw(AssertionError("warm cache synchronized"))
        assert split(exact) is first
    finally:
        torch.Tensor.item = item
    general = torch.randn(24, 16384) * .01
    assert len(split(general)) == 3
    for value in (float("nan"), float("inf"), -float("inf")):
        w = exact.clone()
        w[0, 0] = value
        assert len(split(w)) == 3
    exact.add_(.0001)
    assert len(split(exact)) == 3
    os.environ["SGLANG_GLM53_MHC_SINGLE_PART"] = "0"
    assert len(split(first[0].float())) == 3
    os.environ["SGLANG_GLM53_MHC_SINGLE_PART"] = "1"
    count = 0
    for name, w in checkpoint_weights():
        parts = split(w)
        assert len(parts) == 1 and torch.equal(parts[0].float(), w), name
        count += 1
    print(f"PASS: cache eligibility, invalidation, nonfinite fallback, no warm-cache sync; {count} official weights finite BF16-exact")
    raise SystemExit(0)

from sglang.kernels.ops.layernorm import mhc

torch.manual_seed(8)
os.environ["SGLANG_GLM53_MHC_PREFILL"] = "1"
fn = next(checkpoint_weights())[1].cuda()
assert torch.isfinite(fn).all().item()
scale = (torch.rand(3, device="cuda") + .5)
base = (torch.randn(24, device="cuda") * .1)


def mode(single):
    os.environ["SGLANG_GLM53_MHC_SINGLE_PART"] = str(int(single))


def projection(x, single):
    mode(single)
    parts = mhc._glm53_mhc_weight_split(fn)
    assert len(parts) == (1 if single else 3)
    return mhc._mhc_project_prefill_hip(x.reshape(x.shape[0], -1), fn, 1e-6)


def pre(x, single):
    mode(single)
    return mhc._mhc_pre_hip(x, fn, scale, base, 1e-6, 1e-6, 1e-6, 2., 20)


def timed(f):
    f()
    torch.cuda.synchronize()
    vals = []
    for _ in range(args.reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        f()
        b.record()
        b.synchronize()
        vals.append(a.elapsed_time(b))
    return statistics.median(vals)


for rows in map(int, args.rows.split(",")):
    x = torch.randn(rows, 4, 4096, device="cuda").bfloat16()
    for tiles in ("32,32,64,4", "16,64,64,4"):
        os.environ["SGLANG_GLM53_MHC_TILES"] = tiles
        a, b = projection(x, False), projection(x, True)
        assert torch.equal(a, b), f"projection differs at {rows} {tiles}; max={(a-b).abs().max().item()}"
        aa, bb = pre(x, False), pre(x, True)
        assert all(torch.equal(a, b) for a, b in zip(aa, bb)), f"full mHC differs at {rows} {tiles}"
        results = {"rows": rows, "tiles": tiles}
        for label, f in (("projection", projection), ("pre", pre)):
            results[label + "_three_ms"] = timed(lambda: f(x, False))
            results[label + "_single_ms"] = timed(lambda: f(x, True))
        print(json.dumps(results), flush=True)

os.environ["SGLANG_GLM53_MHC_TILES"] = "32,32,64,4"
x = torch.randn(64, 4, 4096, device="cuda").bfloat16()
x[0, 0, 0] = float("inf")
x[1, 2, 512] = -float("inf")
x[2, 3, 1024] = float("nan")
a, b = projection(x, False), projection(x, True)
assert torch.allclose(a, b, rtol=0, atol=0, equal_nan=True)
assert torch.isnan(a[:3]).all().item() and torch.isnan(b[:3]).all().item()
print("PASS: official BF16-exact weights, bitwise projection/full mHC parity, Inf/NaN input parity", flush=True)
