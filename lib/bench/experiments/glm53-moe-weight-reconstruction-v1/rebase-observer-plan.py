#!/usr/bin/env python3
"""Check the exact observer source delta before explicitly rebinding the plan."""
import argparse
import copy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
sys.dont_write_bytecode = True
from reconstruct import dumps, parse_json, sha, source_pins, source_root

BUILD_SHA = "1ab05cf6132bbc8a7e4a80d20b4048703f58194a2de62f7a529be4d111846f20"
PATCH_SHA = "408da61cd0465c825d0171c3df03254a2663ab6710bbb5a34c14175474da5e1c"
HELPER = "srt/managers/glm53_moe_decode_operands.py"
HELPER_SHA = "a85695c8c51c54a7102ce5d3bb1db09de9ba6cda34eac913192135547707a1d5"
HOOKS = {"srt/model_executor/forward_batch_info.py", "srt/models/glm5_next.py",
         "srt/layers/moe/moe_runner/triton_utils/fused_moe.py", "kernels/ops/moe/fused_moe_triton_kernels.py"}


def inventory(root):
    return {str(p.relative_to(root)): sha(p.read_bytes()) for p in sorted(root.rglob("*.py"))}


def rebase(plan, build, patch):
    assert build["status"] == "PASS_CPU_PACKAGE_BUILD_AND_SOURCE_PINS" and build["actual_build_exit"] == 0
    before, after = source_root(plan["runtime"]), source_root(build["runtime"])
    a, b = inventory(before), inventory(after)
    changed = {k: {"baseline": a[k], "observer": b[k]} for k in a.keys() & b.keys() if a[k] != b[k]}
    assert len(a) == 3739 and len(b) == 3740 and set(changed) == HOOKS
    assert b.keys() - a.keys() == {HELPER} and not a.keys() - b.keys()
    assert b[HELPER] == HELPER_SHA and changed == build["source_correspondence"]["changed"]
    assert source_pins(plan["runtime"]) == plan["source_pins"]
    for name, pin in build["source_correspondence"]["installed_source_pins"].items():
        assert b[name] == pin
    assert sha(patch.read_bytes()) == PATCH_SHA == build["patch"]["sha256"]
    # Reproduce the reviewed hook additions, with zero fuzz and no offsets.
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        for name in HOOKS:
            p = temp / "sglang" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes((before / name).read_bytes())
        proc = subprocess.run(["/run/current-system/sw/bin/patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch.resolve())],
                              cwd=temp, capture_output=True, check=True)
        assert b"offset" not in proc.stdout and b"fuzz" not in proc.stdout
        for name in HOOKS | {HELPER}:
            assert (temp / "sglang" / name).read_bytes() == (after / name).read_bytes()
    result = copy.deepcopy(plan)
    result["runtime"] = build["runtime"]
    result["source_pins"] = source_pins(build["runtime"])
    result["observer_rebase"] = {"build_receipt_sha256": BUILD_SHA,
       "baseline_runtime": plan["runtime"], "patch_sha256": PATCH_SHA,
       "installed_helper_sha256": HELPER_SHA, "weight_loader_and_postprocess_sources_unchanged": True}
    receipt = {"schema": "GLM53_MOE_WEIGHT_OBSERVER_SOURCE_REBASE_V1", "status": "PASS_EXACT_OBSERVER_REBASE",
        "baseline_runtime": plan["runtime"], "observer_runtime": build["runtime"],
        "build_receipt_sha256": BUILD_SHA, "patch_sha256": PATCH_SHA,
        "source_counts": {"baseline": len(a), "observer": len(b)},
        "inventories_sha256": {"baseline": sha(dumps(a).encode()), "observer": sha(dumps(b).encode())},
        "changed": changed, "added": {HELPER: b[HELPER]}, "deleted": [],
        "weight_loader_and_postprocess_sources_unchanged": all(a[k] == b[k] for k in
            ("srt/layers/quantization/fp8.py", "srt/layers/quantization/fp8_utils.py", "srt/layers/moe/fused_moe_triton/layer.py")),
        "reviewed_patch_reproduces_all_hook_files_and_helper": True,
        "source_pins": result["source_pins"], "live_weight_attested": False,
        "numerical_equivalence_attested": False}
    return result, receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-plan", type=Path, required=True)
    p.add_argument("--baseline-plan-sha256", required=True)
    p.add_argument("--build-receipt", type=Path, required=True)
    p.add_argument("--patch", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    a = p.parse_args()
    assert not a.out.exists() and not a.receipt.exists()
    assert sha(a.baseline_plan.read_bytes()) == a.baseline_plan_sha256
    assert sha(a.build_receipt.read_bytes()) == BUILD_SHA
    plan, receipt = rebase(parse_json(a.baseline_plan.read_bytes()), parse_json(a.build_receipt.read_bytes()), a.patch)
    receipt["baseline_plan_sha256"] = a.baseline_plan_sha256
    receipt["script_sha256"] = sha(Path(__file__).read_bytes())
    receipt["observer_plan_sha256"] = sha(dumps(plan).encode())
    with a.out.open("x") as f:
        f.write(dumps(plan))
    with a.receipt.open("x") as f:
        f.write(dumps(receipt))
    print(dumps({"observer_plan_sha256": receipt["observer_plan_sha256"], "receipt_sha256": sha(a.receipt.read_bytes())}), end="")


if __name__ == "__main__":
    main()
