"""Write per-rank tensor-parallel GLM-5.3 checkpoints for SGLang's sharded_state loader.

For every rank r of a TP launch this writes <out>/rank<r>/<ModelClass>.safetensors
holding exactly the parameters the stock loader leaves on that rank after
model.load_weights() (before post_load_weights and process_weights_after_loading),
in parameter order: the target model and the NextN draft.

The values are produced by SGLang's own weight loaders, unmodified. All ranks'
models live in this process; their parameters are mapped onto the output files,
so the loaders write straight into them. The checkpoint is read once, each
shard in large sequential reads that are also SHA-256 checked against the
staging record, and fanned out to one loader thread per rank and model.

    preshard --source DIR --out DIR --work DIR [--tp 4]
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import queue
import shutil
import struct
import threading
import time

import cpu_runtime as rt
import sglang
import torch

CHUNK = 64 << 20
ALIGN = 4096


def read_header(fd):
    (n,) = struct.unpack("<Q", os.pread(fd, 8, 0))
    return n, json.loads(os.pread(fd, n, 8))


def checkpoint_files(source):
    with open(os.path.join(source, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    return sorted(set(weight_map.values()))


def meta_shard(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        _, header = read_header(fd)
    finally:
        os.close(fd)
    return [
        (name, torch.empty(e["shape"], dtype=rt.DTYPES[e["dtype"]], device="meta"))
        for name, e in sorted(header.items())
        if name != "__metadata__"
    ]


def read_shard(path, sha256):
    """The whole shard in sequential reads, hashed; tensors are views in key order."""
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        os.posix_fadvise(fd, 0, size, os.POSIX_FADV_SEQUENTIAL)
        buf = torch.empty(size, dtype=torch.uint8)
        view = memoryview(buf.numpy())
        digest = hashlib.sha256()
        off = 0
        while off < size:
            n = os.preadv(fd, [view[off : off + CHUNK]], off)
            if n <= 0:
                raise IOError(f"short read at {off} in {path}")
            digest.update(view[off : off + n])
            off += n
        os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    if digest.hexdigest() != sha256:
        raise ValueError(f"{path}: sha256 {digest.hexdigest()} != staged {sha256}")
    (n,) = struct.unpack("<Q", bytes(view[:8]))
    header = json.loads(bytes(view[8 : 8 + n]))
    base = 8 + n
    tensors = []
    for name, e in sorted(header.items()):
        if name == "__metadata__":
            continue
        a, b = e["data_offsets"]
        tensors.append((name, buf[base + a : base + b].view(rt.DTYPES[e["dtype"]]).view(e["shape"])))
    return tensors


class Target:
    """One model of one rank: its output file, parameter mapping and loader thread."""

    def __init__(self, rank, model, out_dir):
        self.rank = rank
        self.model = model
        self.cls = type(model).__name__
        self.path = os.path.join(out_dir, f"rank{rank}", f"{self.cls}.safetensors")
        self.contributors = {}
        self.recording = True
        self.conversions = set()
        self.queue = queue.Queue(maxsize=2)
        self.error = None
        rt.wrap_weight_loaders(model, self.on_call)

    def on_call(self, name, loader, args, kwargs):
        self.contributors.setdefault(name, []).append(_current.name)
        if self.recording:
            return None
        param, loaded = args[0], args[1]
        if loaded.dtype != param.dtype:
            self.conversions.add((name, str(loaded.dtype), str(param.dtype)))
        return loader(*args, **kwargs)

    def load(self, shards):
        def stream():
            for shard in shards:
                for name, tensor in shard:
                    _current.name = name
                    yield name, tensor

        rt.set_rank(self.rank)
        self.model.load_weights(stream())

    def map_output(self, identity, source_meta):
        """Lay out the loaded parameters in parameter order and map them onto the file."""
        params = dict(self.model.named_parameters())
        loaded = [n for n in params if n in self.contributors]
        unloaded = [n for n in params if n not in self.contributors]
        header, off = {}, 0
        for n in loaded:
            p = params[n]
            size = p.numel() * p.element_size()
            header[n] = {"dtype": rt.DTYPE_NAMES[p.dtype], "shape": list(p.shape), "data_offsets": [off, off + size]}
            off += size
        meta = {k: str(v) for k, v in identity.items()}
        meta.update(model_class=self.cls, unloaded=json.dumps(unloaded), **source_meta)
        body = json.dumps({"__metadata__": meta, **header}, separators=(",", ":")).encode()
        body += b" " * (-(8 + len(body)) % ALIGN)
        self.base = 8 + len(body)
        self.size = self.base + off
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.write(fd, struct.pack("<Q", len(body)) + body)
            os.ftruncate(fd, self.size)
        finally:
            os.close(fd)
        mapped = torch.from_file(self.path, shared=True, size=self.size, dtype=torch.uint8)
        self.views = {}
        for n in loaded:
            a, b = header[n]["data_offsets"]
            p = params[n]
            p.data = mapped[self.base + a : self.base + b].view(p.dtype).view(p.shape)
            self.views[n] = p.data.data_ptr()
        self.header, self.unloaded = header, unloaded
        self.planned = {n: list(c) for n, c in self.contributors.items()}
        self.contributors = {}
        self.recording = False

    def check_mapping(self):
        params = dict(self.model.named_parameters())
        moved = [n for n, ptr in self.views.items() if params[n].data_ptr() != ptr]
        if moved:
            raise RuntimeError(f"{self.path}: loaders replaced parameter storage of {moved[:5]}")
        if self.contributors != self.planned:
            raise RuntimeError(f"{self.path}: loader calls differ from the dry run")


_current = threading.local()


def sha256_file(path):
    digest = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY)
    try:
        buf = bytearray(CHUNK)
        view = memoryview(buf)
        off = 0
        while n := os.preadv(fd, [view], off):
            digest.update(view[:n])
            off += n
        os.posix_fadvise(fd, 0, off, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return digest.hexdigest()


def holes(path, start):
    """Bytes of the data region never written (filesystem holes)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        end, total, off = os.fstat(fd).st_size, 0, start
        while off < end:
            hole = os.lseek(fd, off, os.SEEK_HOLE)
            if hole >= end:
                break
            try:
                data = os.lseek(fd, hole, os.SEEK_DATA)
            except OSError:
                data = end
            total += data - hole
            off = data
        return total
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True, help="where the per-parameter contributor record goes")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--readers", type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(8)
    source = os.path.realpath(args.source)
    with open(os.path.join(source, "_staging", "verified.json")) as f:
        staged = json.load(f)
    staged_sha = {e["path"]: e["checksum"] for e in staged["files"] if e["checksum_kind"] == "sha256"}
    files = checkpoint_files(source)
    source_meta = {"source_repository": staged["repository"], "source_revision": staged["revision"]}

    os.makedirs(args.out, exist_ok=True)
    if os.listdir(args.out):
        raise SystemExit(f"{args.out} is not empty; refusing to overwrite")
    for name in sorted(os.listdir(source)):
        src = os.path.join(source, name)
        if os.path.isfile(src) and not name.endswith(".safetensors") and name != "model.safetensors.index.json":
            shutil.copy2(src, os.path.join(args.out, name))

    server_args = rt.publish(source, args.tp)
    targets = []
    for rank in range(args.tp):
        rt.set_rank(rank)
        identity = rt.parallel_identity()
        assert identity["tp_rank"] == rank and identity["moe_ep_size"] == 1, identity
        for draft in (False, True):
            t = Target(rank, rt.build_model(server_args, draft), args.out)
            t.load([meta_shard(os.path.join(source, f)) for f in files])
            t.map_output(identity, source_meta)
            targets.append(t)
    print(f"planned {len(targets)} files in {time.time() - t0:.0f}s", flush=True)

    def run(t):
        try:
            t.load(iter(t.queue.get, None))
        except BaseException as e:  # keep draining so the reader never blocks
            t.error = e
            while t.queue.get() is not None:
                pass

    threads = [threading.Thread(target=run, args=(t,), daemon=True) for t in targets]
    for th in threads:
        th.start()
    read_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(args.readers) as pool:
        pending = [pool.submit(read_shard, os.path.join(source, f), staged_sha[f]) for f in files[: args.readers]]
        for i, f in enumerate(files):
            shard = pending[i].result()
            if i + args.readers < len(files):
                nxt = files[i + args.readers]
                pending.append(pool.submit(read_shard, os.path.join(source, nxt), staged_sha[nxt]))
            read_bytes += os.path.getsize(os.path.join(source, f))
            for t in targets:
                t.queue.put(shard)
            pending[i] = shard = None
            print(f"[{time.time() - t0:5.0f}s] {i + 1}/{len(files)} {f} {read_bytes / 1e9:.1f} GB", flush=True)
    for t in targets:
        t.queue.put(None)
    for th in threads:
        th.join()
    failed = [(t.path, repr(t.error)) for t in targets if t.error]
    if failed:
        raise SystemExit(f"loader failures: {failed}")
    for t in targets:
        t.check_mapping()
        t.model = None
    print(f"loaded in {time.time() - t0:.0f}s; syncing and hashing", flush=True)

    def finish(t):
        fd = os.open(t.path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return t, sha256_file(t.path), holes(t.path, t.base)

    manifest = {
        "format": "SGLang sharded_state: per-rank load-time parameters, parameter order",
        "source": {
            "path": source,
            "repository": staged["repository"],
            "revision": staged["revision"],
            "sha256": {f: staged_sha[f] for f in files},
        },
        "runtime": sglang.__file__.split("/lib/python")[0],
        "server_fields": dict(rt.SERVER_FIELDS, tp_size=args.tp),
        "environment": {"SGLANG_GLM53_FUSED_QKVBFG": os.environ.get("SGLANG_GLM53_FUSED_QKVBFG", "0")},
        "files": {},
    }
    record = {}
    with concurrent.futures.ThreadPoolExecutor(len(targets)) as pool:
        for t, digest, hole in pool.map(finish, targets):
            if hole:
                raise SystemExit(f"{t.path}: {hole} bytes of the data region were never written")
            rel = os.path.relpath(t.path, args.out)
            manifest["files"][rel] = {
                "rank": t.rank,
                "model_class": t.cls,
                "bytes": t.size,
                "tensor_bytes": t.size - t.base,
                "tensors": len(t.header),
                "unloaded": t.unloaded,
                "sha256": digest,
            }
            record[rel] = {"contributors": t.planned, "dtype_conversions": sorted(t.conversions)}
            print(f"{rel}: {t.size} B, {len(t.header)} tensors, sha256 {digest}", flush=True)
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    os.makedirs(args.work, exist_ok=True)
    with open(os.path.join(args.work, "contributors.json"), "w") as f:
        json.dump(record, f)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
