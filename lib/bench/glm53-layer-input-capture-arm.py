#!/usr/bin/env python3
"""One instrumented packed-prefix lane; default is local source/plan only.

Root supplies the existing retained EX lease and owned 3600-second supervision.
The reviewed arm performs all launch, request, removal and health operations.
This derivative adds bounded numerical archives, never model timing claims.
"""
import argparse
import ast
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import shlex
import shutil
import sys

sys.dont_write_bytecode=True
BENCH=Path(__file__).resolve().parent
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE=G/'codex/packed1024-construction-arm-v1.py'
BASE_SHA='22b5eb409bdad337da73ab3ca65922f16b2835df8782a15b962c8c26414dc9d8'
CHECK=BENCH/'glm53-layer-input-capture-check.py'
CHECK_SHA='5daadf4eada5bbe240b0c2f58dd8a136ee2fe040ce6aee04b4453f855929762d'
READER=BENCH/'glm53-layer-input-capture-read.py'
READER_SHA='221a65d98ee6fad592b1b0ed09aed2c86b173be37fdd926ac07409f7b6949f30'
PLAN=BENCH/'experiments/glm53-layer-input-capture-plan-v1.json'
PLAN_SHA='f6e65c9b873ffe8e3c78b1f9a678a5b7106ccf46c4ba80d56cdcd4c0afbcc6d3'
STAGE=G/'runs/codex-glm53-layer-input-runtime-stage-v1/result.json'
STAGE_SHA='37b954c42e8c5d36bfa61b72a107f1a5994d0a67eec7c8b184f234469b39837e'
RUNTIME='/nix/store/0qbajpwva5yjqrbxw0gbcsds10zwnn8d-sglang-rocm-gfx1151-0.5.20'
SERVE='/nix/store/kvrcicfar7r068ckpanx2zbjashsbv28-glm53-serve'
SERVE_BIN_SHA='9be879d2ae1a956bd182868f361879ae748de76479fb733ef5b114f56214e760'
RANKS={'strix-3':0,'strix-4':1,'strix-2':2,'strix-1':3}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def capture_plan(out):
    assert sha(PLAN)==PLAN_SHA and sha(CHECK)==CHECK_SHA and sha(READER)==READER_SHA
    assert sha(STAGE)==STAGE_SHA
    staged=json.loads(STAGE.read_bytes())
    assert staged['status']=='PINNED_LAYER_CAPTURE_RUNTIME_STAGED' and staged['failures']==[]
    assert set(staged['verified_hosts'])==set(RANKS) and staged['same_four_production_identities'] is True
    assert staged['owned_closure']['cleanup']['status']=='PASS' and staged['owned_closure']['cleanup']['remaining_owned_descendants']==[]
    assert all(len(row['files'])==19 and all(v is True for v in row['files'].values()) for row in staged['verified_hosts'].values())
    value=json.loads(PLAN.read_bytes())
    package=Path(RUNTIME)/'lib/python3.13/site-packages/sglang'
    pins=value['applied_source_sha256']|value['context_source_sha256']
    assert len(pins)==15 and {name:sha(package/name) for name in pins}==pins
    assert sha(Path(SERVE)/'bin/glm53-serve')==SERVE_BIN_SHA
    value['capture_root']=str(out/'raw-capture')
    return value


def copy_capture(source,destination,rank,*,binary_limit=64*1024**2):
    """Bounded read-only source snapshot; called on the owning rank via old run_owned."""
    import hashlib,json,os
    from pathlib import Path
    assert type(binary_limit) is int and binary_limit in (64*1024**2,128*1024**2)
    source,destination=Path(source),Path(destination)
    assert not any(p.is_symlink() for p in (source,*source.parents,destination,*destination.parents))
    assert {p.name for p in source.iterdir()}=={'samples.bin','samples.jsonl'}
    destination.mkdir(mode=0o700)
    limits={'samples.bin':binary_limit,'samples.jsonl':16*1024**2}
    files={}
    for name,limit in limits.items():
        path=source/name;assert path.is_file() and not path.is_symlink()
        before=path.stat();assert 0<before.st_size<=limit
        digest=hashlib.sha256();size=0
        with path.open('rb') as stream,(destination/name).open('xb') as target:
            while True:
                chunk=stream.read(min(1024**2,limit+1-size))
                if not chunk:break
                size+=len(chunk);assert size<=limit
                digest.update(chunk);target.write(chunk)
            target.flush();os.fsync(target.fileno())
        after=path.stat()
        stable=lambda stat:(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
        assert stable(before)==stable(after) and size==before.st_size
        files[name]=dict(sha256=digest.hexdigest(),bytes=size,source_identity=list(stable(before)))
    result=dict(rank=rank,source_stable_during_copy=True,files=files,
        scope='Bounded file snapshot; producer PID identity is not attested by file contents.')
    with (destination/'fetch.json').open('x') as stream:
        json.dump(result,stream,sort_keys=True,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    print(json.dumps(dict(status='CAPTURE_ARCHIVE_COPIED',rank=rank,files=files),sort_keys=True))


def arm(label):
    assert label.startswith('codex-layer-input-capture-')
    assert sha(BASE)==BASE_SHA
    original=module('capture_original_packed_arm',BASE)
    parent=original.arm()
    # Evaluate the old pinned environment before rebinding its runtime globals.
    # Everything except the two store paths and diagnostic plan stays identical.
    baseline=parent.candidate_env('0')
    out=G/'runs'/label
    plan=capture_plan(out)
    parent.NUMERIC,parent.NUMERIC_SHA=CHECK,CHECK_SHA
    parent.RUNTIME,parent.SERVE,parent.SERVE_BIN_SHA=RUNTIME,SERVE,SERVE_BIN_SHA
    parent.__file__=__file__

    def candidate_env(adaptive):
        assert adaptive=='0'
        env=dict(baseline)
        env.update(GLM_RUNTIME=RUNTIME,GLM_SERVE_BIN=SERVE+'/bin/glm53-serve',
            SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN=str(out/'capture-plan.json'))
        return env

    def prepare_capture(actual_out,args):
        assert actual_out==out and args.label==label and args.adaptive=='0'
        assert not any(p.is_symlink() for p in (out,*out.parents))
        (out/'raw-capture').mkdir(mode=0o700)
        (out/'captures').mkdir(mode=0o700)
        with (out/'capture-plan.json').open('x') as stream:
            json.dump(plan,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
        for path in (BASE,PLAN,READER):shutil.copy2(path,out/'src'/path.name)
        shutil.copy2(STAGE,out/'src/runtime-stage-result.json')

    old_journals=parent.forced_journals

    def journals(run,helper,actual_out,since):
        assert actual_out==out
        covered=None;errors=[]
        try:covered=old_journals(run,helper,out,since)
        except BaseException as exc:errors.append(dict(phase='forced-and-host-geometry',error_type=type(exc).__name__))
        # Each owning node reads its rank files; preserve failed phases and still
        # attempt the other ranks. No raw journals or tensors go to stdout.
        source=inspect.getsource(copy_capture)
        for host,rank in RANKS.items():
            try:
                code=source+'\ncopy_capture('+repr(str(out/'raw-capture'/('rank-'+str(rank))))+','+repr(str(out/'captures'/host))+','+str(rank)+')\n'
                command=shlex.join(['sudo','-n',parent.PYTHON,'-B','-c',code])
                run([*parent.SSH,host,command],'capture-fetch-'+host+'.jsonl',90)
            except BaseException as exc:errors.append(dict(phase='capture-fetch-'+host,error_type=type(exc).__name__))
        if not any(r['phase'].startswith('capture-fetch-') for r in errors):
            try:
                run([parent.PYTHON,'-B',str(out/'src'/READER.name),'--root',str(out/'captures'),
                     '--plan',str(out/'capture-plan.json'),'--out',str(out/'capture-localization.json')],
                    'capture-read.jsonl',180)
                result=json.loads((out/'capture-localization.json').read_bytes())
                assert result['status']=='CAPTURE_BYTES_COMPLETE_LOCALIZED' and result['all_finite'] is True
                assert set(result['ranks'])==set(RANKS)
                if covered is not None:
                    covered.update(capture_status=result['status'],capture_localization_sha256=sha(out/'capture-localization.json'))
            except BaseException as exc:errors.append(dict(phase='capture-read',error_type=type(exc).__name__))
        helper.M.write(out/'capture-collection.json',dict(status='FAIL' if errors else 'PASS',errors=errors,
            numerical_equivalence='UNASSESSED',component_cause='UNASSIGNED',timing_claim=False))
        assert not errors,'Bounded capture/geometry collection failed; restoration remains mandatory'
        return covered

    parent.candidate_env,parent.forced_journals=candidate_env,journals
    # The lifecycle body changes by exactly one setup call. Launch, signal,
    # inherited EX, ownership, finally restoration and health code are reused.
    source=inspect.getsource(parent.execute)
    anchor='    expected = candidate_env(args.adaptive)\n'
    assert source.count(anchor)==1
    parent.prepare_capture=prepare_capture
    changed=source.replace(anchor,'    prepare_capture(out,args)\n'+anchor)
    parent.capture_execute_original,parent.capture_execute_source=source,changed
    exec(compile(changed,'<capture-arm-setup-only>','exec'),parent.__dict__)
    return parent


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true')
    ap.add_argument('--campaign-lock-held',action='store_true');ap.add_argument('--adaptive',choices=('0',),default='0')
    ap.add_argument('--label',default='codex-layer-input-capture-v1')
    args=ap.parse_args();parent=arm(args.label);helper=parent.module('capture_request_plan',CHECK)
    numeric=helper.plan();env=parent.candidate_env('0')
    if not args.run:
        print(json.dumps(dict(status='LOCAL_PLAN_ONLY',runtime=RUNTIME,launcher=SERVE,
            launcher_sha256=SERVE_BIN_SHA,installed_source_files=15,request_helper_sha256=CHECK_SHA,
            source_plan_sha256=PLAN_SHA,sealed_ids_sha256=numeric['sealed_ids_sha256'],threshold_policy=numeric['threshold_policy'],
            capture_cases=7,semantic_rows=8,required_sample_fields_per_rank=3536,archive_payload_bytes_per_rank=64*1024**2,
            archive_log_bytes_per_rank=16*1024**2,generate_requests=36,generate_http_calls=28,
            capture_env=env['SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN'],rank_map=RANKS,
            measurement_seconds=900,archive_fetch_seconds_per_rank=90,local_reader_seconds=180,
            existing_owned_outer_seconds=3600,staged_runtime_result_sha256=STAGE_SHA,
            restoration='Original declarative unit after removing99',
            lease_network_model_service_actions=False,timing_claim=False),sort_keys=True,indent=2));return 0
    assert args.campaign_lock_held,'Root must retain inherited EX and the existing owned outer (3600s)'
    return parent.execute(args)


if __name__=='__main__':raise SystemExit(main())
