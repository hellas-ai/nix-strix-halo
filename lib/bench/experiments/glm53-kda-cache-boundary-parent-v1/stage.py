#!/usr/bin/env python3
"""Stage focused capture closure using unchanged reviewed v2 owned lifecycle."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench')
BASE=ROOT/'glm53-layer-input-runtime-stage-v2.py'
BASE_SHA='7f81ee4190eb1b9e83824502aa0c5baccd4ce5f598036ff30249511453bfb25c'
BUILD=ROOT/'results/glm53-kda-cache-boundary-nix-build-actual-v1.json'
BUILD_SHA='e9f8d20bf8aee272421fc442507985b1b83aba59a41965c211f44848da4acf92'
PLAN_SHA='23355aad7e094c0ba1f770900c1005362ed20392d7c9e82987737fbd205d43e5'
LABEL='codex-glm53-kda-cache-boundary-runtime-stage-v1'
SCHEMA='GLM53_KDA_BOUNDARY_RUNTIME_STAGE'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def controller():
    assert sha(BASE)==BASE_SHA
    spec=importlib.util.spec_from_file_location('focused_stage_reviewed_owned_v2',BASE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.__file__=__file__;module.COMPILE,module.COMPILE_SHA,module.LABEL=BUILD,BUILD_SHA,LABEL
    old='GLM53_LAYER_CAPTURE_STAGE_VERIFY_V2';new=SCHEMA+'_VERIFY_V1'
    assert module.REMOTE.count(old)==1
    module.REMOTE=module.REMOTE.replace(old,new)
    original=inspect.getsource(module.plan)
    replacements={
        "c['schema']=='GLM53_LAYER_INPUT_CAPTURE_BUILD_V2'":"c['schema']=='GLM53_KDA_CACHE_BOUNDARY_BUILD_V1'",
        "c['actual_build_exit']==0":"type(c['actual_build_exit']) is int and c['actual_build_exit']==0",
        " pins.update({str(site/n):v for n,v in c['topology_guard']['actual_installed_source_pins'].items()})\n":"",
        "len(pins)==21":"len(pins)==30",
        "GLM53_LAYER_CAPTURE_RUNTIME_STAGE_PLAN_V2":SCHEMA+'_PLAN_V1',
    }
    changed=original
    for before,after in replacements.items():
        assert changed.count(before)==1
        changed=changed.replace(before,after)
    exec(compile(changed,'<focused-stage-source-bindings>','exec'),module.__dict__)
    original_plan=module.plan
    def plan(require_frozen=False):
        if BUILD_SHA is None:
            assert not require_frozen,'ACTUAL_FOCUSED_BUILD_NOT_BOUND'
            return dict(schema=SCHEMA+'_PLAN_V1',status='LOCAL_PLAN_UNBOUND',binding_pending=True,
                unbound_fields=['BUILD_SHA'],label=LABEL,lease_or_child_opened=False)
        assert type(BUILD_SHA)is str and len(BUILD_SHA)==64 and sha(BUILD)==BUILD_SHA
        receipt=module.read(BUILD)
        assert receipt['plan']['sha256']==PLAN_SHA
        template=module.read(receipt['plan']['path'])
        assert template['schema']=='GLM53_KDA_CACHE_BOUNDARY_PLAN_V1'
        assert receipt['source_correspondence']['installed_source_pins']==template['applied_source_sha256']|template['context_source_sha256']
        assert len(receipt['source_correspondence']['installed_source_pins'])==26
        assert receipt['launcher_script']['path']==receipt['launcher']+'/bin/glm53-serve'
        assert receipt['native_msar']['path']==receipt['runtime']+'/lib/python3.13/site-packages/sglang/srt/distributed/device_communicators/libdsv41_msar.so'
        value=original_plan(require_frozen)
        value.update(predecessor_stage_sha256=BASE_SHA,binding_pending=False,
            qualification_scope='Package/source staging only; no capture activation, actual state, numerical, timing or model quality qualification')
        return value
    module.plan=plan
    source=inspect.getsource(module.verified);assert source.count(old)==1
    exec(compile(source.replace(old,new),'<focused-stage-row-schema>','exec'),module.__dict__)
    original=inspect.getsource(module.run);changed=original
    for before,after in {
        'GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V2':SCHEMA+'_RESULT_V1',
        'PINNED_LAYER_CAPTURE_RUNTIME_STAGED':'PINNED_KDA_BOUNDARY_RUNTIME_STAGED',
        'FAILED_LAYER_CAPTURE_RUNTIME_STAGE':'FAILED_KDA_BOUNDARY_RUNTIME_STAGE',
    }.items():
        assert before in changed;changed=changed.replace(before,after)
    module.reused_run_original,module.reused_run_source=original,changed
    exec(compile(changed,'<focused-stage-unchanged-owned-lifecycle>','exec'),module.__dict__)
    return module


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');args=ap.parse_args()
    value=controller()
    if args.run:return value.run()
    print(json.dumps(value.plan(),sort_keys=True,indent=2));return 0


if __name__=='__main__':raise SystemExit(main())
