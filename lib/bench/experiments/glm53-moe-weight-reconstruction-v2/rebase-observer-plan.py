#!/usr/bin/env python3
"""Fresh v3 observer source rebase; default is local plan and build unbound."""
import argparse
import copy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from reconstruct import dumps, parse_json, sha, source_pins, source_root

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent/'glm53-moe-decode-operands-v3'
BASELINE = HERE.parent/'glm53-moe-weight-reconstruction-v1/plan.json'
BASELINE_SHA = '162bdc686c0f305ee62eb62a06d419ae3777e4f3ef15f06e194bcfd755eaf642'
BUILD_SHA = '57681128f9c3cda58fe3ae47147fa410e21b66a7de8f2e3e08d0ed567d036c32'
BUILD_SCHEMA = 'GLM53_MOE_DECODE_OBSERVER_BUILD_V2'
RUNTIME = '/nix/store/0wm0d9hfnj9fz6kkr3l18a6hir5h5z47-sglang-rocm-gfx1151-moe-operands-0.5.20'
PATCH_SHA = '8de76e4a4876bdb359d0fc954e5099b90847d0b8c5fcab10c4152906858b1a96'
CAPTURE_TEMPLATE_SHA = 'ff3d8a97a7c7f930ee1d4fa952cbdea493ae8254f49b5ee3ca1a4adb7b76470e'
HELPER = 'srt/managers/glm53_moe_decode_operands.py'
HELPER_SHA = 'a85695c8c51c54a7102ce5d3bb1db09de9ba6cda34eac913192135547707a1d5'
HOOKS = {'srt/model_executor/forward_batch_info.py', 'srt/models/glm5_next.py',
         'srt/layers/moe/moe_runner/triton_utils/fused_moe.py', 'kernels/ops/moe/fused_moe_triton_kernels.py'}

def inventory(root):
    return {str(p.relative_to(root)): sha(p.read_bytes()) for p in sorted(root.rglob('*.py'))}

def rebase(plan, build, patch):
    assert isinstance(BUILD_SHA, str) and len(BUILD_SHA) == 64 and isinstance(BUILD_SCHEMA, str), 'UNBOUND_SUCCESSFUL_BUILD'
    assert isinstance(RUNTIME, str) and RUNTIME.startswith('/nix/store/'), 'UNBOUND_OBSERVER_RUNTIME'
    assert build['schema'] == BUILD_SCHEMA and build['runtime'] == RUNTIME
    assert build['status'] == 'PASS_CPU_PACKAGE_BUILD_AND_SOURCE_PINS' and type(build['actual_build_exit']) is int and build['actual_build_exit'] == 0
    assert build['capture_enabled_by_default'] is False and build['fleet_staging_or_activation_performed'] is False
    template_raw = (ASSETS/'runtime-plan-unbound.json').read_bytes()
    assert sha(template_raw) == CAPTURE_TEMPLATE_SHA
    template = parse_json(template_raw)
    expected = template['source_sha256']
    assert len(expected) == 24 and expected[HELPER] == HELPER_SHA
    assert build['source_correspondence']['installed_source_pins'] == expected
    before, after = source_root(plan['runtime']), source_root(build['runtime'])
    a, b = inventory(before), inventory(after)
    changed = {k: {'baseline': a[k], 'observer': b[k]} for k in a.keys() & b.keys() if a[k] != b[k]}
    assert len(a) == 3739 and len(b) == 3740 and set(changed) == HOOKS
    assert b.keys()-a.keys() == {HELPER} and not a.keys()-b.keys()
    assert b[HELPER] == HELPER_SHA and changed == build['source_correspondence']['changed']
    assert source_pins(plan['runtime']) == plan['source_pins']
    assert all(b[name] == pin for name, pin in expected.items())
    assert sha(patch.read_bytes()) == PATCH_SHA == build['patch']['sha256']
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        for name in HOOKS:
            p = temp/'sglang'/name;p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes((before/name).read_bytes())
        proc = subprocess.run([shutil.which('patch'), '--batch', '--fuzz=0', '-p1', '-i', str(patch.resolve())],
                              cwd=temp, capture_output=True, check=True)
        assert b'offset' not in proc.stdout and b'fuzz' not in proc.stdout
        for name in HOOKS | {HELPER}:
            assert (temp/'sglang'/name).read_bytes() == (after/name).read_bytes()
    result = parse_json((HERE/'observer-plan-unbound.json').read_bytes())
    assert result['runtime'] is None and result['observer_rebase']['build_receipt_sha256'] is None
    assert result['observer_rebase']['expected_observer_source_sha256'] == expected
    unchanged = source_pins(build['runtime']) == result['source_pins']
    assert unchanged, 'WEIGHT_RECONSTRUCTION_SOURCE_CHANGED'
    result['runtime'] = build['runtime']
    result['observer_rebase']['build_receipt_sha256'] = BUILD_SHA
    receipt = dict(schema='GLM53_MOE_WEIGHT_OBSERVER_SOURCE_REBASE_V2', status='PASS_EXACT_V3_OBSERVER_REBASE',
        baseline_runtime=plan['runtime'], observer_runtime=build['runtime'], build_receipt_sha256=BUILD_SHA,
        patch_sha256=PATCH_SHA, capture_template_sha256=CAPTURE_TEMPLATE_SHA,
        source_counts=dict(baseline=len(a), observer=len(b)), observer_source_pin_count=24,
        inventories_sha256=dict(baseline=sha(dumps(a).encode()), observer=sha(dumps(b).encode())),
        changed=changed, added={HELPER: b[HELPER]}, deleted=[], source_pins=result['source_pins'],
        weight_loader_and_postprocess_sources_unchanged=True,
        reviewed_v3_patch_reproduces_all_hook_files_and_helper=True,
        live_weight_attested=False, numerical_equivalence_attested=False)
    return result, receipt

def main():
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('--rebase', action='store_true')
    p.add_argument('--build-receipt', type=Path);p.add_argument('--out', type=Path);p.add_argument('--receipt', type=Path)
    args = p.parse_args()
    if not args.rebase:
        assert args.build_receipt is args.out is args.receipt is None
        print(dumps(dict(status='LOCAL_V3_SOURCE_PLAN_CAPTURE_IDENTITIES_NATIVE_UNBOUND', runtime=RUNTIME,
            build_receipt_sha256=BUILD_SHA, build_schema=BUILD_SCHEMA, observer_source_pins=24,
            capture_identity_output_and_native_bindings=None, GPU_or_fleet_or_package_build=False)), end='')
        return
    assert BUILD_SHA is not None and BUILD_SCHEMA is not None and RUNTIME is not None, 'UNBOUND_SUCCESSFUL_BUILD'
    assert args.build_receipt is not None and args.out is not None and args.receipt is not None
    for target in (args.out, args.receipt):
        assert target.is_absolute() and not target.exists() and not any(p.is_symlink() for p in (target, *target.parents))
        assert not target.is_relative_to(HERE.parent) and not target.is_relative_to(Path('/nix/store')) and not target.is_relative_to(Path('/models'))
    assert args.out != args.receipt
    raw = BASELINE.read_bytes();assert sha(raw) == BASELINE_SHA
    build_raw = args.build_receipt.read_bytes();assert sha(build_raw) == BUILD_SHA
    plan, receipt = rebase(parse_json(raw), parse_json(build_raw), ASSETS/'producer.patch')
    receipt.update(baseline_plan_sha256=BASELINE_SHA, script_sha256=sha(Path(__file__).read_bytes()), observer_plan_sha256=sha(dumps(plan).encode()))
    with args.out.open('x') as file:file.write(dumps(plan))
    with args.receipt.open('x') as file:file.write(dumps(receipt))
    print(dumps(dict(observer_plan_sha256=receipt['observer_plan_sha256'], receipt_sha256=sha(args.receipt.read_bytes()))), end='')

if __name__ == '__main__':
    main()
