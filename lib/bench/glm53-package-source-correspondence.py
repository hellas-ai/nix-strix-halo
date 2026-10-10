#!/usr/bin/env python3
"""Read-only complete package comparison. Uses stdlib and GNU patch; no GPU imports."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import marshal
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import types


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            row = {"kind": "symlink", "target": str(path.readlink())}
        elif path.is_file():
            row = {"kind": "file", "bytes": path.stat().st_size, "sha256": sha(path.read_bytes())}
        else:
            continue
        row["mode"] = path.lstat().st_mode & 0o777
        result[str(path.relative_to(root))] = row
    return result


def delta(a, b):
    return {"added": sorted(b.keys() - a.keys()), "deleted": sorted(a.keys() - b.keys()),
            "changed": sorted(k for k in a.keys() & b.keys() if a[k] != b[k])}


def code_normalized(code, root):
    constants = tuple(code_normalized(c, root) if isinstance(c, types.CodeType) else c for c in code.co_consts)
    return code.replace(co_filename=code.co_filename.replace(str(root), "<RUNTIME>"), co_consts=constants)


def pyc_header(path, source):
    data = path.read_bytes()[:16]
    assert data[:4] == importlib.util.MAGIC_NUMBER
    flags = struct.unpack_from("<I", data, 4)[0]
    assert flags in (0, 1, 3)
    if flags & 1:
        valid = data[8:16] == importlib.util.source_hash(source.read_bytes())
        checked = bool(flags & 2)
    else:
        timestamp, size = struct.unpack_from("<II", data, 8)
        valid = timestamp == (int(source.stat().st_mtime) & 0xffffffff) and size == source.stat().st_size
        checked = True
    return {"header_hex": data.hex(), "flags": flags, "checked": checked, "matches_source": valid}


def elf(data):
    assert data[:6] == b"\x7fELF\x02\x01"
    shoff = struct.unpack_from("<Q", data, 40)[0]
    entsize, count, strings_index = struct.unpack_from("<HHH", data, 58)
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * entsize) for i in range(count)]
    h = headers[strings_index]
    names = data[h[4]:h[4] + h[5]]
    sections = {}
    for index, h in enumerate(headers):
        name = names[h[0]:].split(b"\0", 1)[0].decode()
        if name:
            sections[name] = {"index": index, "header": h, "data": data[h[4]:h[4] + h[5]] if h[1] != 8 else b""}
    return sections


def symbols(sections, name, uid=None):
    section = sections[name]
    linked = next(s for s in sections.values() if s["index"] == section["header"][6])
    strings = linked["data"]
    result = []
    for entry in struct.iter_unpack("<IBBHQQ", section["data"]):
        offset, *rest = entry
        label = strings[offset:].split(b"\0", 1)[0].decode()
        if uid:
            label = label.replace(uid, "<HIP_CUID>")
        result.append((label, *rest))
    return result


def gnu_hash(name):
    value = 5381
    for byte in name.encode():
        value = (value * 33 + byte) & 0xffffffff
    return value


def validate_symbol_hashes(sections):
    syms = symbols(sections, ".dynsym")
    if ".gnu.hash" in sections:
        data = sections[".gnu.hash"]["data"]
        nbuckets, first, bloom_count, shift = struct.unpack_from("<IIII", data)
        assert nbuckets and bloom_count
        bloom = struct.unpack_from("<" + "Q" * bloom_count, data, 16)
        offset = 16 + 8 * bloom_count
        buckets = struct.unpack_from("<" + "I" * nbuckets, data, offset)
        chains = struct.unpack_from("<" + "I" * ((len(data) - offset - 4 * nbuckets) // 4), data, offset + 4 * nbuckets)
        for expected in range(first, len(syms)):
            name = syms[expected][0]
            value = gnu_hash(name)
            mask = (1 << (value % 64)) | (1 << ((value >> shift) % 64))
            assert bloom[(value // 64) % bloom_count] & mask == mask
            index = buckets[value % nbuckets]
            assert first <= index <= expected
            for _ in range(len(syms)):
                item = chains[index - first]
                if item & ~1 == value & ~1 and syms[index][0] == name:
                    assert index == expected
                    break
                assert not item & 1
                index += 1
            else:
                raise AssertionError("Invalid GNU symbol hash table")
    if ".hash" in sections:
        data = sections[".hash"]["data"]
        buckets_count, chain_count = struct.unpack_from("<II", data)
        assert chain_count == len(syms)
        buckets = struct.unpack_from("<" + "I" * buckets_count, data, 8)
        chains = struct.unpack_from("<" + "I" * chain_count, data, 8 + 4 * buckets_count)
        for expected in range(1, len(syms)):
            value = 0
            for byte in syms[expected][0].encode():
                value = (value << 4) + byte
                high = value & 0xf0000000
                if high:
                    value ^= high >> 24
                value &= ~high
            index = buckets[value % buckets_count]
            for _ in range(chain_count):
                if index == expected:
                    break
                assert 0 < index < chain_count
                index = chains[index]
            else:
                raise AssertionError("Invalid SysV symbol hash table")


def relocations(sections, name, uid):
    section = sections[name]
    linked = next(s for s in sections.values() if s["index"] == section["header"][6])
    symbol_name = next(k for k, s in sections.items() if s is linked)
    syms = symbols(sections, symbol_name, uid)
    return sorted((address, syms[info >> 32], info & 0xffffffff, addend)
                  for address, info, addend in struct.iter_unpack("<QQq", section["data"]))


def device_bundle(data):
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    assert data.startswith(magic)
    count = struct.unpack_from("<Q", data, len(magic))[0]
    offset = len(magic) + 8
    descriptors = []
    for _ in range(count):
        start, size, name_length = struct.unpack_from("<QQQ", data, offset)
        offset += 24
        name = data[offset:offset + name_length].decode()
        offset += name_length
        descriptors.append((start, size, name))
    actual = [(start, size, name) for start, size, name in descriptors if size]
    assert len(actual) == 1 and "gfx1151" in actual[0][2]
    start, size, _ = actual[0]
    assert data[start:start + 4] == b"\x7fELF"
    return descriptors, data[start:start + size]


def compare_msar(a_bytes, b_bytes):
    a, b = elf(a_bytes), elf(b_bytes)
    assert a.keys() == b.keys()
    old_uid = re.findall(rb"__hip_cuid_([0-9a-f]{16})\0", a[".dynstr"]["data"])
    new_uid = re.findall(rb"__hip_cuid_([0-9a-f]{16})\0", b[".dynstr"]["data"])
    assert len(old_uid) == len(new_uid) == 1
    old_uid, new_uid = old_uid[0].decode(), new_uid[0].decode()
    assert old_uid != new_uid
    levels = []
    for level, aa, bb, ab, ba in (("host", a, b, a_bytes, b_bytes),):
        levels.append(compare_elf(level, aa, bb, ab, ba, old_uid, new_uid))
    da, ia = device_bundle(a[".hip_fatbin"]["data"])
    db, ib = device_bundle(b[".hip_fatbin"]["data"])
    assert da == db
    start, size, _ = next(row for row in da if row[1])
    assert a[".hip_fatbin"]["data"][:start] == b[".hip_fatbin"]["data"][:start]
    assert a[".hip_fatbin"]["data"][start + size:] == b[".hip_fatbin"]["data"][start + size:]
    levels.append(compare_elf("gfx1151", elf(ia), elf(ib), ia, ib, old_uid, new_uid))
    return {"byte_identical": False, "old_sha256": sha(a_bytes), "new_sha256": sha(b_bytes),
            "generated_hip_cuid": {"old": old_uid, "new": new_uid}, "levels": levels,
            "scope": "Instruction/data sections identical; generated CUID labels, symbol order, valid hash tables and relocated symbol identities checked. No execution qualification."}


def compare_elf(level, a, b, a_bytes, b_bytes, old_uid, new_uid):
    assert a.keys() == b.keys()
    assert all(a[k]["header"] == b[k]["header"] for k in a)
    permitted = {".gnu.hash", ".hash", ".dynstr", ".strtab", ".dynsym", ".rela.dyn", ".rela.plt", ".hip_fatbin"}
    changed = [k for k in a if a[k]["data"] != b[k]["data"]]
    assert set(changed) <= permitted
    for name in (".dynstr", ".strtab"):
        assert a[name]["data"] == b[name]["data"].replace(new_uid.encode(), old_uid.encode())
    for name in (".dynsym", ".symtab"):
        assert sorted(symbols(a, name, old_uid)) == sorted(symbols(b, name, new_uid))
    for name in (".rela.dyn", ".rela.plt"):
        if name in a:
            assert relocations(a, name, old_uid) == relocations(b, name, new_uid)
    validate_symbol_hashes(a); validate_symbol_hashes(b)
    # No unexplained ELF/program/section-header or inter-section bytes change.
    covered = bytearray(len(a_bytes))
    assert len(a_bytes) == len(b_bytes)
    for section in a.values():
        h = section["header"]
        if h[1] != 8:
            covered[h[4]:h[4] + h[5]] = b"\1" * h[5]
    assert all(x == y or covered[i] for i, (x, y) in enumerate(zip(a_bytes, b_bytes)))
    assert a[".text"]["data"] == b[".text"]["data"]
    return {"level": level, "changed_sections": changed, "text_sha256": sha(a[".text"]["data"]),
            "rodata_sha256": sha(a[".rodata"]["data"]), "text_and_rodata_identical": True,
            "canonical_symbol_and_relocation_identity_equal": True, "symbol_hash_tables_valid": True,
            "unexplained_changes": []}


def compare_wrappers(old, new, old_runtime, new_runtime):
    a, b = inventory(old), inventory(new)
    assert a.keys() == b.keys()
    rows = []
    for name in a:
        assert a[name]["kind"] == b[name]["kind"] == "file" and a[name]["mode"] == b[name]["mode"]
        first, second = (old / name).read_bytes(), (new / name).read_bytes()
        assert second.replace(str(new_runtime).encode(), str(old_runtime).encode()) == first
        rows.append({"path": name, "old_sha256": sha(first), "new_sha256": sha(second),
                     "byte_identical": first == second, "runtime_path_only_change": True})
    return rows


def main():
    if sys.flags.optimize:
        raise RuntimeError("Correspondence qualification requires unoptimized Python assertions")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline-runtime", "candidate-runtime", "baseline-serve", "candidate-serve", "patch", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    assert sys.version_info[:2] == (3, 13), "Installed pyc audit requires CPython 3.13"
    old, new = args.baseline_runtime.resolve(), args.candidate_runtime.resolve()
    relative = Path("lib/python3.13/site-packages/sglang")
    a_root, b_root = old / relative, new / relative
    a, b = inventory(a_root), inventory(b_root)
    source_a = {k: v for k, v in a.items() if not k.endswith((".pyc", ".so"))}
    source_b = {k: v for k, v in b.items() if not k.endswith((".pyc", ".so"))}
    changes = delta(source_a, source_b)
    patch_bytes = args.patch.read_bytes()
    paths = re.findall(r"^\+\+\+ b/sglang/(.+)$", patch_bytes.decode(), re.M)
    assert len(paths) == len(set(paths)) == 9
    assert changes["deleted"] == []
    assert changes["added"] == ["srt/managers/glm53_prefill_geometry_trace.py"]
    assert set(changes["added"] + changes["changed"]) == set(paths)
    assert len(changes["changed"]) == 8
    with tempfile.TemporaryDirectory(prefix="glm53-full-source-patch-") as scratch:
        for name in paths:
            if name in source_a:
                target = Path(scratch) / "sglang" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(a_root / name, target)
        result = subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(args.patch.resolve())],
                                cwd=scratch, capture_output=True, check=True)
        assert all((Path(scratch) / "sglang" / name).read_bytes() == (b_root / name).read_bytes() for name in paths)
    changed_rows = [{"path": name, "old": source_a.get(name), "new": source_b[name]} for name in sorted(paths)]
    pycs_a = {k: v for k, v in a.items() if k.endswith(".pyc")}
    pycs_b = {k: v for k, v in b.items() if k.endswith(".pyc")}
    assert pycs_a.keys() == pycs_b.keys()
    headers = []
    normalized = {}
    for name in sorted(pycs_a):
        first, second = (a_root / name).read_bytes(), (b_root / name).read_bytes()
        ac, bc = marshal.loads(first[16:]), marshal.loads(second[16:])
        aa, bb = marshal.dumps(code_normalized(ac, old)), marshal.dumps(code_normalized(bc, new))
        assert aa == bb, name
        normalized[name] = sha(aa)
        if first[:16] != second[:16]:
            headers.append({"path": name, "old_header_hex": first[:16].hex(), "new_header_hex": second[:16].hex()})
    cache_validation = []
    for name in changes["changed"]:
        for root in (a_root, b_root):
            source = root / name
            cached = Path(importlib.util.cache_from_source(str(source)))
            header = pyc_header(cached, source)
            assert header["checked"]
            if root == b_root:
                assert not header["matches_source"]
            cache_validation.append({"root": str(root), "source": name, **header})
    libraries = delta({k:v for k,v in a.items() if k.endswith(".so")}, {k:v for k,v in b.items() if k.endswith(".so")})
    msar = "srt/distributed/device_communicators/libdsv41_msar.so"
    assert libraries == {"added": [], "deleted": [], "changed": [msar]}
    native = compare_msar((a_root / msar).read_bytes(), (b_root / msar).read_bytes())
    protected = ("kernels/", "srt/layers/", "srt/models/", "srt/sampling/", "srt/speculative/")
    numerical = {k:v for k,v in source_a.items() if k.startswith(protected)}
    assert numerical == {k:v for k,v in source_b.items() if k.startswith(protected)}
    wrappers = compare_wrappers(old / "bin", new / "bin", old, new)
    launcher = compare_wrappers(args.baseline_serve, args.candidate_serve, old, new)
    assert len(launcher) == 1 and launcher[0]["path"] == "bin/glm53-serve"
    launch_text = (args.candidate_serve / "bin/glm53-serve").read_text()
    bootstrap = Path(re.search(r"export PYTHONPATH=(/nix/store/[^$\n]+)", launch_text).group(1))
    node = Path(re.search(r"exec bash (/nix/store/[^ ]+-glm53-node.sh)", launch_text).group(1))
    receipt = {"schema":"glm53-package-source-correspondence-v1", "status":"PASS_COMPLETE_SOURCE_CORRESPONDENCE",
        "baseline_runtime":str(old), "candidate_runtime":str(new),
        "baseline_serve":str(args.baseline_serve), "candidate_serve":str(args.candidate_serve),
        "auditor_sha256":sha(Path(__file__).read_bytes()), "patch_sha256":sha(patch_bytes), "python_optimize":sys.flags.optimize,
        "inventory":{"old_all_files":len(a),"new_all_files":len(b),"old_source_and_data_files":len(source_a),
            "new_source_and_data_files":len(source_b),"old_all_manifest_sha256":sha(canonical(a)),"new_all_manifest_sha256":sha(canonical(b)),
            "old_source_manifest_sha256":sha(canonical(source_a)),"new_source_manifest_sha256":sha(canonical(source_b)),
            "old_suffix_counts":dict(Counter(Path(k).suffix for k in a))},
        "source_delta":changes,"all_source_deltas":changed_rows,"zero_fuzz_patch_reproduces_every_changed_source":True,
        "unchanged_numerical_source":{"files":len(numerical),"manifest_sha256":sha(canonical(numerical)),"prefixes":list(protected),
            "sampler_sha256":source_a["srt/layers/sampler.py"]["sha256"],
            "forced_reference_sha256":source_a["srt/sampling/glm53_forced_decode_reference.py"]["sha256"]},
        "generated_bytecode":{"files":len(pycs_a),"normalized_code_manifest_sha256":sha(canonical(normalized)),
            "all_code_equal_after_only_co_filename_normalization":True,"changed_headers":headers,
            "all_candidate_edited_source_caches_checked_and_invalid":True,"edited_source_cache_validation":cache_validation},
        "shared_objects":{"files":len([k for k in a if k.endswith('.so')]),"delta":libraries,"rebuilt_msar":native},
        "runtime_entrypoints":wrappers,"launcher_entrypoints":launcher,
        "unchanged_launcher_dependencies":{"pm4_bootstrap":str(bootstrap),"pm4_bootstrap_inventory":inventory(bootstrap),
            "node_script":str(node),"node_script_sha256":sha(node.read_bytes())},
        "network_or_fleet_actions":False,"gpu_initialization_or_execution":False,"numerical_control_pass":False,"sampled_law_pass":False,
        "limits":["Source/artifact correspondence only; it does not prove model repeatability or runtime trace completeness.",
                  "The rebuilt MSCCL++ ELF has different generated identifiers/linker metadata and is not byte-identical."]}
    assert not args.out.exists(), "Refuse to overwrite a saved receipt"
    args.out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"status":receipt["status"],"receipt":str(args.out),"receipt_sha256":sha(args.out.read_bytes()),
        "source_files":len(source_b),"modified_sources":len(changes['changed']),"added_sources":len(changes['added']),
        "deleted_sources":len(changes['deleted']),"numerical_sources_unchanged":len(numerical)},sort_keys=True))


if __name__ == "__main__":
    main()
