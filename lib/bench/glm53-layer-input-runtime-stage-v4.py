#!/usr/bin/env python3
"""Fresh v4 closure staging over the unchanged reviewed v2 owned lifecycle."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
BENCH=Path(__file__).resolve().parent
V2=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench/glm53-layer-input-runtime-stage-v2.py')
V2_SHA='7f81ee4190eb1b9e83824502aa0c5baccd4ce5f598036ff30249511453bfb25c'
ARM=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/codex/glm53-layer-input-capture-stage-bindings-v4.py')
ARM_SHA='91643cf9ba85bf1b47472623d98a1802e61a243e14fd8aab13934f8640044aac'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def controller():
    assert hashlib.sha256(V2.read_bytes()).hexdigest()==V2_SHA
    assert hashlib.sha256(ARM.read_bytes()).hexdigest()==ARM_SHA
    arm=load('capture_stage_v4_bindings',ARM)
    module=load('capture_stage_v4_reviewed_v2',V2)
    module.__file__=__file__;module.COMPILE,module.COMPILE_SHA=arm.BUILD,arm.BUILD_SHA
    module.LABEL='codex-glm53-layer-input-runtime-stage-v4'
    module.REMOTE=module.REMOTE.replace('GLM53_LAYER_CAPTURE_STAGE_VERIFY_V2','GLM53_LAYER_CAPTURE_STAGE_VERIFY_V4')
    source=inspect.getsource(module.plan)
    add=" pins.update({str(site/n):v for n,v in c['topology_guard']['actual_installed_source_pins'].items()})\n"
    assert source.count(add)==1 and source.count('len(pins)==21')==1
    source=source.replace(add,add+" pins.update({str(site/n):v for n,v in c['request_metadata']['actual_installed_source_pins'].items()})\n")
    source=source.replace('GLM53_LAYER_INPUT_CAPTURE_BUILD_V2','GLM53_LAYER_INPUT_CAPTURE_BUILD_V4')
    source=source.replace('len(pins)==21','len(pins)==22')
    source=source.replace('GLM53_LAYER_CAPTURE_RUNTIME_STAGE_PLAN_V2','GLM53_LAYER_CAPTURE_RUNTIME_STAGE_PLAN_V4')
    exec(compile(source,'<capture-stage-v4-build-bindings>','exec'),module.__dict__)
    old_plan=module.plan
    def plan(require_frozen=False):
        pending=arm.binding_status(False)
        if pending['binding_pending']:
            if require_frozen: arm.build_binding()
            return dict(arm.local_plan(),**dict(schema='GLM53_LAYER_CAPTURE_RUNTIME_STAGE_PLAN_V4',
                label=module.LABEL,binding_pending=True,unbound_fields=pending['unbound_fields'],
                predecessor_stage_sha256=V2_SHA,arm_source_sha256=ARM_SHA,
                whole_root_outer_bound_seconds=1000,lease_or_child_opened=False))
        arm.local_contract()
        value=old_plan(require_frozen)
        assert value['runtime']==arm.RUNTIME and value['copy_store_path']==arm.SERVE
        value.update(predecessor_stage_sha256=V2_SHA,arm_source_sha256=ARM_SHA)
        return value
    module.plan=plan
    source=inspect.getsource(module.verified)
    assert source.count('GLM53_LAYER_CAPTURE_STAGE_VERIFY_V2')==1
    exec(compile(source.replace('GLM53_LAYER_CAPTURE_STAGE_VERIFY_V2','GLM53_LAYER_CAPTURE_STAGE_VERIFY_V4'),
        '<capture-stage-v4-row-schema>','exec'),module.__dict__)
    source=inspect.getsource(module.run)
    assert source.count('GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V2')==1
    changed=source.replace('GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V2','GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V4')
    module.reused_run_original,module.reused_run_source=source,changed
    exec(compile(changed,'<capture-stage-v4-unchanged-owned-body>','exec'),module.__dict__)
    return module


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');args=ap.parse_args()
    module=controller()
    if args.run:return module.run()
    print(json.dumps(module.plan(),sort_keys=True,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
