"""sharded_state rank-state reader (0028): exact bytes, in-place fill, loud mismatches. CPU only."""
import ast
import json
import os
import queue
import struct
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict

import torch
from torch import nn

ROOT = Path(sys.argv[1])
LOADER = next(ROOT.glob("lib/python*/site-packages/sglang/srt/model_loader/loader.py"))
tree = ast.parse(LOADER.read_text())
wanted = {"_SAFETENSORS_DTYPES", "load_rank_state"}
body = [
    x
    for x in tree.body
    if getattr(x, "name", None) in wanted
    or (isinstance(x, ast.Assign) and any(getattr(t, "id", None) in wanted for t in x.targets))
]
assert len(body) == 2, [getattr(x, "name", x) for x in body]
ns = dict(os=os, json=json, struct=struct, queue=queue, threading=threading, torch=torch, nn=nn, Dict=Dict, Any=Any)
exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(LOADER), "exec"), ns)
load_rank_state, NAMES = ns["load_rank_state"], ns["_SAFETENSORS_DTYPES"]
IDENTITY = dict(model_class="Toy", tp_size=4, tp_rank=2, attn_tp_size=4, moe_tp_size=4, moe_ep_size=1, pp_size=1)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.empty(37, 129, dtype=torch.bfloat16), requires_grad=False)
        self.experts = nn.Parameter(torch.empty(3, 64, 33, dtype=torch.float8_e4m3fn), requires_grad=False)
        self.scale = nn.Parameter(torch.empty(3, 5, dtype=torch.float32), requires_grad=False)
        self.scalar = nn.Parameter(torch.empty((), dtype=torch.float32), requires_grad=False)
        self.k_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)  # constructed, never loaded
        self.alias = self.w.data.view(-1)  # e.g. RadixLinearAttention keeps views of its weights


def reference():
    g = torch.Generator().manual_seed(0)
    return {
        "w": torch.randn(37, 129, generator=g).to(torch.bfloat16),
        "experts": torch.randn(3, 64, 33, generator=g).to(torch.float8_e4m3fn),
        "scale": torch.rand(3, 5, generator=g),
        "scalar": torch.tensor(0.125),
    }


def write(path, tensors, meta, pad=b""):
    header, off, blobs = {}, 0, []
    for name, t in tensors.items():
        raw = t.contiguous().view(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {"dtype": NAMES[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        blobs.append(raw)
    body = json.dumps({"__metadata__": {k: str(v) for k, v in meta.items()}, **header}).encode()
    body += b" " * (-(8 + len(body)) % 4096)
    Path(path).write_bytes(struct.pack("<Q", len(body)) + body + b"".join(blobs) + pad)


def same(a, b):
    return torch.equal(a.contiguous().view(-1).view(torch.uint8), b.contiguous().view(-1).view(torch.uint8))


def expect_error(path, model, expected, text):
    try:
        load_rank_state(model, path, expected)
    except ValueError as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError(f"accepted a file that should fail with {text!r}")


with tempfile.TemporaryDirectory() as d:
    ref = reference()
    meta = dict(IDENTITY, unloaded=json.dumps(["k_scale"]))
    good = os.path.join(d, "good.safetensors")
    write(good, ref, meta)
    for chunk in (7, 1000, 64 << 20):
        m = Toy()
        storage = {n: p.data.data_ptr() for n, p in m.named_parameters()}
        load_rank_state(m, good, IDENTITY, chunk_bytes=chunk)
        for n, t in ref.items():
            assert same(getattr(m, n), t), (chunk, n)
        assert m.k_scale.item() == 1.0
        assert {n: p.data.data_ptr() for n, p in m.named_parameters()} == storage
        assert same(m.alias, ref["w"])

    expect_error(good, Toy(), dict(IDENTITY, tp_rank=1), "does not belong here")
    expect_error(good, Toy(), dict(IDENTITY, model_class="Other"), "does not belong here")
    bad = os.path.join(d, "bad.safetensors")
    write(bad, {k: v for k, v in ref.items() if k != "scale"}, meta)
    expect_error(bad, Toy(), IDENTITY, "missing ['scale']")
    write(bad, dict(ref, extra=torch.zeros(2)), meta)
    expect_error(bad, Toy(), IDENTITY, "unknown ['extra']")
    write(bad, dict(ref, w=ref["w"][:, :128].contiguous()), meta)
    expect_error(bad, Toy(), IDENTITY, "does not match parameter")
    write(bad, dict(ref, scale=ref["scale"].half()), meta)
    expect_error(bad, Toy(), IDENTITY, "does not match parameter")
    write(bad, ref, meta, pad=b"\0" * 4)
    expect_error(bad, Toy(), IDENTITY, "header covers")
    Path(bad).write_bytes(Path(good).read_bytes()[:-1])
    expect_error(bad, Toy(), IDENTITY, "header covers")
print("rank-state loader: exact in-place fill across chunk sizes; rank/layout/name/shape/dtype/size mismatches rejected")
