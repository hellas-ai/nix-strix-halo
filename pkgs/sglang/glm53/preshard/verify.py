"""Prove one rank's pre-sharded files equal what the stock loader leaves on that rank.

Rebuilds rank R's target and NextN draft models and runs the deployed path over
the original checkpoint: SGLang's safetensors_weights_iterator (pread backend)
feeding model.load_weights. As soon as a parameter has received its last
checkpoint tensor it is compared byte for byte with the pre-sharded file, then
released. The draft file is also read through the runtime's sharded_state
reader (load_rank_state) and compared with the stock draft.

    verify --source DIR --presharded DIR --contributors FILE --rank R
"""

import argparse
import collections
import json
import os
import struct
import time

import cpu_runtime as rt
import torch
from sglang.srt.model_loader.loader import load_rank_state
from sglang.srt.model_loader.weight_utils import safetensors_weights_iterator

_current = None


def stock_stream(paths):
    global _current
    for name, tensor in safetensors_weights_iterator(paths, disable_mmap=True):
        _current = name
        yield name, tensor


class Check:
    def __init__(self, model, path, planned, reference=None):
        self.model, self.path, self.planned = model, path, planned
        self.params = dict(model.named_parameters())
        self.reference = dict(reference.named_parameters()) if reference is not None else None
        self.fd = os.open(path, os.O_RDONLY)
        (n,) = struct.unpack("<Q", os.pread(self.fd, 8, 0))
        self.header = json.loads(os.pread(self.fd, n, 8))
        self.meta = self.header.pop("__metadata__")
        self.base = 8 + n
        self.remaining = {k: collections.Counter(v) for k, v in planned.items()}
        self.seen = collections.defaultdict(list)
        self.equal, self.different, self.bytes = [], [], 0
        rt.wrap_weight_loaders(model, self.on_call)

    def on_call(self, name, loader, args, kwargs):
        result = loader(*args, **kwargs)
        self.seen[name].append(_current)
        left = self.remaining.get(name)
        if left is None or left[_current] == 0:
            raise RuntimeError(f"{self.path}: unplanned load of {_current} into {name}")
        left[_current] -= 1
        if not +left:
            self.compare(name)
        return result

    def compare(self, name):
        p = self.params[name]
        mine = p.data.contiguous().view(-1).view(torch.uint8)
        a, b = self.header[name]["data_offsets"]
        stored = torch.frombuffer(bytearray(os.pread(self.fd, b - a, self.base + a)), dtype=torch.uint8)
        ok = b - a == mine.numel() and torch.equal(mine, stored)
        if self.reference is not None:
            ok = ok and torch.equal(mine, self.reference[name].data.view(-1).view(torch.uint8))
        (self.equal if ok else self.different).append(name)
        self.bytes += mine.numel()
        p.data = torch.empty(0, dtype=p.dtype)

    def report(self):
        unloaded = set(json.loads(self.meta["unloaded"]))
        problems = []
        if self.different:
            problems.append(f"bytes differ: {self.different[:8]}")
        if set(self.equal) != set(self.header):
            problems.append(f"not compared: {sorted(set(self.header) - set(self.equal))[:8]}")
        if unloaded != set(self.params) - set(self.header):
            problems.append("unloaded list differs from the stock path")
        if {k: collections.Counter(v) for k, v in self.seen.items()} != {
            k: collections.Counter(v) for k, v in self.planned.items()
        }:
            problems.append("loader calls differ from the recorded plan")
        order = dict(self.seen) == self.planned
        return dict(
            file=self.path,
            tensors=len(self.header),
            tensor_bytes=self.bytes,
            equal=len(self.equal),
            different=len(self.different),
            unloaded=sorted(unloaded),
            same_call_order=order,
            problems=problems,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--presharded", required=True)
    ap.add_argument("--contributors", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--tp", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    source = os.path.realpath(args.source)
    with open(os.path.join(source, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    files = sorted(set(weight_map.values()))
    with open(os.path.join(args.presharded, "manifest.json")) as f:
        manifest = json.load(f)
    with open(args.contributors) as f:
        record = json.load(f)
    server_args = rt.publish(source, args.tp)
    rt.set_rank(args.rank)
    identity = rt.parallel_identity()
    results = []
    for draft in (False, True):
        model = rt.build_model(server_args, draft)
        cls = type(model).__name__
        rel = os.path.join(f"rank{args.rank}", f"{cls}.safetensors")
        path = os.path.join(args.presharded, rel)
        reference = None
        if draft:
            reference = rt.build_model(server_args, True)
            load_rank_state(reference, path, dict(identity, model_class=cls))
        check = Check(model, path, record[rel]["contributors"], reference)
        if draft:
            prefix = f".layers.{model.config.num_hidden_layers}."
            paths = sorted({os.path.join(source, v) for k, v in weight_map.items() if prefix in k})
        else:
            paths = [os.path.join(source, f) for f in files]
        model.load_weights(stock_stream(paths))
        result = check.report()
        result.update(sha256=manifest["files"][rel]["sha256"], seconds=round(time.time() - t0))
        results.append(result)
        print(json.dumps(result), flush=True)
    if any(r["problems"] for r in results):
        raise SystemExit(f"rank {args.rank}: FAIL")
    print(f"rank {args.rank}: PASS in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
