#!/usr/bin/env python3
"""Fresh request-metadata capture bindings; default unbound local plan only."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
BENCH=Path(__file__).resolve().parent
ROOT_BENCH=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench')
V2=ROOT_BENCH/'glm53-layer-input-capture-arm-v2.py'
V2_SHA='ec10c4354233ed16cef789e1ee1681a0b86775305ca511ece4f4abfd21e507b2'
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
PLAN=ROOT_BENCH/'experiments/glm53-layer-input-capture-plan-v3.json'
BUILD=ROOT_BENCH/'results/glm53-layer-input-capture-build-v3.json'
STAGE=G/'runs/codex-glm53-layer-input-runtime-stage-v3/result.json'
# Root fills these from the actual new build and completed stage, never v2.
RUNTIME='/nix/store/v9qq6lj0i3ypcwn7hydlm1756j6470ay-sglang-rocm-gfx1151-0.5.20'
SERVE='/nix/store/74bpwrdqxh0f366n8rvcm3900sp7xqr7-glm53-serve'
SERVE_BIN_SHA='e7416504aa72e80d795881360eec03fa8faefe91650ce3f43c309684f59a4cc1'
PLAN_SHA='17cb3bd17d01c649753b8c67e1154ddf055d50437864bf3132b0d680e691f1d6'
BUILD_SHA='3672668875a334e75f1c27654b4dd21d21c7fa302c9fa0c77d0f290f92dddd39'
STAGE_SHA='41478d244d0602aab7010cf0baa49b18ddf7798d72db6c45a48cd7b1d9d6a768'
READER_SHA='221a65d98ee6fad592b1b0ed09aed2c86b173be37fdd926ac07409f7b6949f30'
CHECK_SHA='5daadf4eada5bbe240b0c2f58dd8a136ee2fe040ce6aee04b4453f855929762d'
REQUEST_SOURCE='srt/managers/schedule_batch.py'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def binding_status(require_stage=True):
    names=('RUNTIME','SERVE','SERVE_BIN_SHA','PLAN_SHA','BUILD_SHA')+(('STAGE_SHA',) if require_stage else ())
    return dict(binding_pending=any(globals()[n] is None for n in names),
                unbound_fields=[n for n in names if globals()[n] is None])


def build_binding():
    assert not binding_status(False)['binding_pending'], 'V3_ACTUAL_BUILD_BINDINGS_NOT_BOUND'
    assert all(isinstance(globals()[n],str) and len(globals()[n])==64 and
        all(c in '0123456789abcdef' for c in globals()[n]) for n in ('SERVE_BIN_SHA','PLAN_SHA','BUILD_SHA'))
    assert isinstance(RUNTIME,str) and isinstance(SERVE,str) and RUNTIME.startswith('/nix/store/') and SERVE.startswith('/nix/store/')
    assert sha(BUILD)==BUILD_SHA and sha(PLAN)==PLAN_SHA
    build=json.loads(BUILD.read_bytes())
    assert build['schema']=='GLM53_LAYER_INPUT_CAPTURE_BUILD_V3'
    assert build['status']=='PASS_CPU_PACKAGE_BUILD_AND_SOURCE_PINS' and build['actual_build_exit']==0
    assert build['capture_enabled_by_default'] is False and build['fleet_staging_or_activation_performed'] is False
    assert build['runtime']==RUNTIME and build['launcher']==SERVE
    assert Path(build['plan']['path']).resolve()==PLAN.resolve() and build['plan']['sha256']==PLAN_SHA
    assert build['launcher_script']['path']==SERVE+'/bin/glm53-serve' and build['launcher_script']['sha256']==SERVE_BIN_SHA
    return build


def local_contract():
    build=build_binding()
    assert sha(V2)==V2_SHA
    assert sha(ROOT_BENCH/'glm53-layer-input-capture-read.py')==READER_SHA
    assert sha(ROOT_BENCH/'glm53-layer-input-capture-check.py')==CHECK_SHA
    value=json.loads(PLAN.read_bytes());package=Path(RUNTIME)/'lib/python3.13/site-packages/sglang'
    pins=value['applied_source_sha256']|value['context_source_sha256']
    topology=value['topology_guard_sources_sha256'];request=value['request_metadata_source_sha256']
    assert len(pins)==15 and len(topology)==2 and set(request)=={REQUEST_SOURCE}
    assert build['source_correspondence']['installed_source_pins']==pins
    assert build['topology_guard']['actual_installed_source_pins']==topology
    assert build['request_metadata']['actual_installed_source_pins']==request
    assert len(pins|topology|request)==18
    assert {n:sha(package/n) for n in pins|topology|request}==pins|topology|request
    assert sha(Path(SERVE)/'bin/glm53-serve')==SERVE_BIN_SHA
    return value


def stage_binding():
    assert not binding_status()['binding_pending'], 'V3_ACTUAL_BUILD_AND_STAGE_BINDINGS_NOT_BOUND'
    assert isinstance(STAGE_SHA,str) and len(STAGE_SHA)==64 and all(c in '0123456789abcdef' for c in STAGE_SHA)
    assert sha(STAGE)==STAGE_SHA
    staged=json.loads(STAGE.read_bytes());value=local_contract()
    assert staged['schema']=='GLM53_LAYER_CAPTURE_RUNTIME_STAGE_RESULT_V3'
    assert staged['status']=='PINNED_LAYER_CAPTURE_RUNTIME_STAGED' and staged['failures']==[]
    assert staged['copy_store_path']==SERVE and staged['build_receipt_sha256']==BUILD_SHA
    assert staged['same_four_production_identities'] is True
    assert staged['owned_closure']['cleanup']['status']=='PASS'
    assert staged['owned_closure']['cleanup']['remaining_owned_descendants']==[]
    expected={str(Path(RUNTIME)/'lib/python3.13/site-packages/sglang'/n) for n in
        value['applied_source_sha256']|value['context_source_sha256']|value['topology_guard_sources_sha256']|value['request_metadata_source_sha256']}
    expected.add(SERVE+'/bin/glm53-serve')
    assert set(staged['verified_hosts'])=={'strix-1','strix-2','strix-3','strix-4'}
    assert all(len(row['files'])==22 and expected<=set(row['files']) and all(v is True for v in row['files'].values())
        for row in staged['verified_hosts'].values())


def arm(label):
    assert label.startswith('codex-layer-input-capture-v3')
    stage_binding()
    previous=load('capture_v3_reviewed_v2',V2)
    previous.RUNTIME,previous.SERVE,previous.SERVE_BIN_SHA=RUNTIME,SERVE,SERVE_BIN_SHA
    previous.PLAN,previous.PLAN_SHA,previous.STAGE,previous.STAGE_SHA=PLAN,PLAN_SHA,STAGE,STAGE_SHA
    previous.__file__=__file__;previous.stage_binding=stage_binding
    source=inspect.getsource(previous.arm)
    assert source.count("'codex-layer-input-capture-v2'")==1 and source.count('"len(row[\'files\'])==21"')==1
    assert source.count('    previous.PLAN_SHA,previous.STAGE,previous.STAGE_SHA=PLAN_SHA,STAGE,STAGE_SHA\n')==1
    changed=source.replace("'codex-layer-input-capture-v2'","'codex-layer-input-capture-v3'")
    changed=changed.replace('"len(row[\'files\'])==21"','"len(row[\'files\'])==22"')
    changed=changed.replace('    previous.PLAN_SHA,previous.STAGE,previous.STAGE_SHA=PLAN_SHA,STAGE,STAGE_SHA\n',
        '    previous.PLAN=PLAN\n    previous.PLAN_SHA,previous.STAGE,previous.STAGE_SHA=PLAN_SHA,STAGE,STAGE_SHA\n')
    exec(compile(changed,'<capture-v3-reviewed-v2-bindings>','exec'),previous.__dict__)
    parent=previous.arm(label)
    prepare=parent.prepare_capture
    def prepare_capture(out,args):
        prepare(out,args)
        import shutil
        shutil.copy2(V2,out/'src'/V2.name)
        shutil.copy2(BUILD,out/'src/runtime-build-result.json')
    parent.prepare_capture=prepare_capture
    return parent


def local_plan():
    assert sha(V2)==V2_SHA
    return dict(status='LOCAL_PLAN_ONLY',**binding_status(),runtime=RUNTIME,launcher=SERVE,
        launcher_sha256=SERVE_BIN_SHA,source_plan_path=str(PLAN),source_plan_sha256=PLAN_SHA,
        build_path=str(BUILD),build_sha256=BUILD_SHA,stage_path=str(STAGE),stage_sha256=STAGE_SHA,
        previous_parent_sha256=V2_SHA,producer_context_files=15,topology_source_files=2,
        request_metadata_source_files=1,stage_files_per_rank=22,capture_rows=8,required_fields_per_rank=3536,
        unchanged_reader_sha256=READER_SHA,unchanged_request_helper_sha256=CHECK_SHA,
        existing_owned_outer_seconds=3600,lease_network_model_service_actions=False,timing_claim=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true')
    ap.add_argument('--campaign-lock-held',action='store_true');ap.add_argument('--adaptive',choices=('0',),default='0')
    ap.add_argument('--label',default='codex-layer-input-capture-v3');args=ap.parse_args()
    if not args.run: print(json.dumps(local_plan(),sort_keys=True,indent=2));return 0
    assert args.campaign_lock_held
    return arm(args.label).execute(args)


if __name__=='__main__':raise SystemExit(main())
