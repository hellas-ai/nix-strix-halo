#!/usr/bin/env python3
"""CPU negative checks of the correspondence auditor; imports no GPU library."""
import argparse
import hashlib
import importlib.util
import json
import marshal
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def rejected(operation):
    try:
        operation()
    except AssertionError:
        return
    raise AssertionError("Unexpected artifact change accepted")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--auditor", type=Path, default=Path(__file__).with_name("glm53-package-source-correspondence.py"))
    p.add_argument("--baseline-runtime", type=Path, required=True)
    p.add_argument("--candidate-runtime", type=Path, required=True)
    args = p.parse_args()
    assert "torch" not in sys.modules
    spec = importlib.util.spec_from_file_location("correspondence_under_test", args.auditor)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    optimized = subprocess.run([sys.executable, "-O", str(args.auditor), "--help"], capture_output=True)
    assert optimized.returncode != 0 and b"requires unoptimized Python assertions" in optimized.stderr
    old, new = args.baseline_runtime, args.candidate_runtime
    before = compile("def f():\n return 1\n", str(old / "source.py"), "exec")
    after = compile("def f():\n return 1\n", str(new / "source.py"), "exec")
    changed = compile("def f():\n return 2\n", str(new / "source.py"), "exec")
    normalized = lambda code, root: marshal.dumps(audit.code_normalized(code, root))
    assert normalized(before, old) == normalized(after, new)
    assert normalized(before, old) != normalized(changed, new)
    # Only co_filename can be normalized; runtime paths in program constants
    # remain observable source changes.
    first = compile("x = " + repr(str(old)), str(old / "source.py"), "exec")
    second = compile("x = " + repr(str(new)), str(new / "source.py"), "exec")
    assert normalized(first, old) != normalized(second, new)
    relative = "lib/python3.13/site-packages/sglang/srt/distributed/device_communicators/libdsv41_msar.so"
    original, candidate = (old / relative).read_bytes(), (new / relative).read_bytes()
    audit.compare_msar(original, candidate)
    sections = audit.elf(candidate)
    def modified(offset, value=None):
        data = bytearray(candidate)
        if value is None:
            data[offset] ^= 1
        else:
            data[offset:offset + len(value)] = value
        return bytes(data)
    rejected(lambda: audit.compare_msar(original, modified(sections[".text"]["header"][4])))
    fat_offset = sections[".hip_fatbin"]["header"][4]
    descriptors, device = audit.device_bundle(sections[".hip_fatbin"]["data"])
    device_offset = next(row[0] for row in descriptors if row[1])
    text_offset = audit.elf(device)[".text"]["header"][4]
    rejected(lambda: audit.compare_msar(original, modified(fat_offset + device_offset + text_offset)))
    rejected(lambda: audit.compare_msar(original, modified(fat_offset + 512)))
    hash_offset = sections[".gnu.hash"]["header"][4]
    rejected(lambda: audit.compare_msar(original, modified(hash_offset + 16, b"\0" * 8)))
    rela_offset = sections[".rela.dyn"]["header"][4]
    addend = struct.unpack_from("<q", candidate, rela_offset + 16)[0]
    rejected(lambda: audit.compare_msar(original, modified(rela_offset + 16, struct.pack("<q", addend + 1))))
    rejected(lambda: audit.compare_msar(original, modified(0)))
    with tempfile.TemporaryDirectory(prefix="glm53-wrapper-correspondence-negative-") as scratch:
        a, b = Path(scratch) / "old", Path(scratch) / "new"
        a.mkdir(); b.mkdir()
        (a / "entry").write_text(str(old) + " --overlap=true\n")
        (b / "entry").write_text(str(new) + " --overlap=true\n")
        audit.compare_wrappers(a, b, old, new)
        (b / "entry").write_text(str(new) + " --overlap=false\n")
        rejected(lambda: audit.compare_wrappers(a, b, old, new))
        (b / "extra-entry").write_text("unexpected\n")
        rejected(lambda: audit.compare_wrappers(a, b, old, new))
    assert "torch" not in sys.modules
    print(json.dumps({"status":"PASS_CORRESPONDENCE_CPU_NEGATIVES", "auditor_sha256": hashlib.sha256(args.auditor.read_bytes()).hexdigest(),
        "test_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "checks":["filename-only code equivalence", "numerical constant and literal-path changes remain visible",
            "host instructions", "gfx1151 instructions", "bundle padding", "symbol hash corruption",
            "relocation identity", "ELF header corruption", "unauthorized wrapper settings", "extra entrypoint", "optimized qualification refused"],
        "gpu_library_imported":False,"network_or_fleet_actions":False},sort_keys=True))


if __name__ == "__main__":
    main()
