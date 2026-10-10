#!/usr/bin/env python3
"""Fresh topology-corrected capture binding; default CPU plan, staging required."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode=True
BENCH=Path(__file__).resolve().parent
V1=BENCH/'glm53-layer-input-capture-arm.py'
V1_SHA='4ed6c31dfee2c901000f966fc67cad078eb906f8a7b97e161577756936013ac0'
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
RUNTIME='/nix/store/nn8f5jpxwwcvvrijhy41n8bxxrrzipmx-sglang-rocm-gfx1151-0.5.20'
SERVE='/nix/store/2cnkjdyi0rq67h1cs59kpy61mci9885h-glm53-serve'
SERVE_BIN_SHA='3e5b9df618835c43028eb0ebb5b5796cf6d2fe4407ee7eb704dfff9eda3c01a4'
PLAN=BENCH/'experiments/glm53-layer-input-capture-plan-v1.json'
PLAN_SHA='570870148396d07f58027491e218ec7912abf808aed69dde0d3fb98b98b961fa'
STAGE=G/'runs/codex-glm53-layer-input-runtime-stage-v2/result.json'
STAGE_SHA=None  # Root must bind the actual completed v2 staging bytes before --run.


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def local_contract():
    assert sha(V1)==V1_SHA and sha(PLAN)==PLAN_SHA
    assert sha(BENCH/'glm53-layer-input-capture-read.py')=='221a65d98ee6fad592b1b0ed09aed2c86b173be37fdd926ac07409f7b6949f30'
    assert sha(BENCH/'glm53-layer-input-capture-check.py')=='5daadf4eada5bbe240b0c2f58dd8a136ee2fe040ce6aee04b4453f855929762d'
    value=json.loads(PLAN.read_bytes());package=Path(RUNTIME)/'lib/python3.13/site-packages/sglang'
    pins=value['applied_source_sha256']|value['context_source_sha256']
    assert len(pins)==15 and {n:sha(package/n) for n in pins}==pins
    topology=value['topology_guard_sources_sha256']
    assert len(topology)==2 and {n:sha(package/n) for n in topology}==topology
    assert sha(Path(SERVE)/'bin/glm53-serve')==SERVE_BIN_SHA
    return value


def stage_binding():
    assert isinstance(STAGE_SHA,str) and len(STAGE_SHA)==64 and all(c in '0123456789abcdef' for c in STAGE_SHA), 'Completed v2 stage SHA is not bound'
    assert sha(STAGE)==STAGE_SHA
    staged=json.loads(STAGE.read_bytes())
    assert staged['copy_store_path']==SERVE, 'Stage must attest the new launcher closure'
    value=local_contract();expected={str(Path(RUNTIME)/'lib/python3.13/site-packages/sglang'/n)
        for n in value['applied_source_sha256']|value['context_source_sha256']|value['topology_guard_sources_sha256']}
    expected.add(SERVE+'/bin/glm53-serve')
    assert set(staged['verified_hosts'])=={'strix-1','strix-2','strix-3','strix-4'}
    assert all(len(row['files'])==21 and expected<=set(row['files']) and all(v is True for v in row['files'].values())
        for row in staged['verified_hosts'].values())


def arm(label):
    assert label.startswith('codex-layer-input-capture-v2')
    stage_binding()
    previous=load('capture_v2_pinned_parent',V1)
    previous.RUNTIME,previous.SERVE,previous.SERVE_BIN_SHA=RUNTIME,SERVE,SERVE_BIN_SHA
    previous.PLAN_SHA,previous.STAGE,previous.STAGE_SHA=PLAN_SHA,STAGE,STAGE_SHA
    previous.__file__=__file__
    # Only the staging file-count assertion changes in the reused validator.
    # The new local topology pins are checked above and in stage_binding.
    source=inspect.getsource(previous.capture_plan)
    assert source.count("len(row['files'])==19")==1
    exec(compile(source.replace("len(row['files'])==19","len(row['files'])==21"),
        '<capture-v2-stage-file-count>','exec'),previous.__dict__)
    parent=previous.arm(label)
    prepare=parent.prepare_capture
    def prepare_capture(out,args):
        prepare(out,args)
        shutil.copy2(V1,out/'src'/V1.name)
    parent.prepare_capture=prepare_capture
    return parent


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true')
    ap.add_argument('--campaign-lock-held',action='store_true');ap.add_argument('--adaptive',choices=('0',),default='0')
    ap.add_argument('--label',default='codex-layer-input-capture-v2')
    args=ap.parse_args();value=local_contract()
    if not args.run:
        print(json.dumps(dict(status='LOCAL_PLAN_ONLY',runtime=RUNTIME,launcher=SERVE,
            launcher_sha256=SERVE_BIN_SHA,source_plan_sha256=PLAN_SHA,previous_parent_sha256=V1_SHA,
            stage_path=str(STAGE),stage_sha256=STAGE_SHA,stage_binding_pending=STAGE_SHA is None,
            producer_context_files=15,topology_source_files=2,stage_files_per_rank=21,
            sealed_ids_sha256=value['sealed_output_ids_sha256'],capture_rows=8,required_fields_per_rank=3536,
            unchanged_reader_sha256='221a65d98ee6fad592b1b0ed09aed2c86b173be37fdd926ac07409f7b6949f30',
            unchanged_request_helper_sha256='5daadf4eada5bbe240b0c2f58dd8a136ee2fe040ce6aee04b4453f855929762d',
            existing_owned_outer_seconds=3600,lease_network_model_service_actions=False,timing_claim=False),sort_keys=True,indent=2));return 0
    assert args.campaign_lock_held
    return arm(args.label).execute(args)


if __name__=='__main__':raise SystemExit(main())
