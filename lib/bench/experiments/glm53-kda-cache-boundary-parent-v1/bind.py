#!/usr/bin/env python3
"""Local fresh source binding only; root confirms actual stage terminal first."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode=True
ROOT=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench')
G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SOURCE=ROOT/'experiments/glm53-kda-cache-boundary-parent-v1'
PARENT_SHA='d2c14ceecaf527dd1c964fd84af71580433ab033dd5e1ff6f151f311326d3cc5'
OUTER_SHA='b729e7172120f0c971266123058b6d6fc1b8edb3da7b370cdb3b5a1fb606f1f7'
BUILD=ROOT/'results/glm53-kda-cache-boundary-nix-build-actual-v1.json'
BUILD_SHA='e9f8d20bf8aee272421fc442507985b1b83aba59a41965c211f44848da4acf92'
STAGE=G/'runs/codex-glm53-kda-cache-boundary-runtime-stage-v1/result.json'
STAGE_SHA='06030eda505aa994cae69a1cbb3156bb0e6c7bb59ab71f4687ec45b71fd40a35'
STAGE_TOOL=26253
PLAN=ROOT/'experiments/glm53-kda-cache-boundary-v1/plan.json'
PLAN_SHA='23355aad7e094c0ba1f770900c1005362ed20392d7c9e82987737fbd205d43e5'
READER=ROOT/'experiments/glm53-kda-cache-boundary-reader-v1/read.py'
READER_SHA='7df89e2daa11dddbe6db4a30763c3eae5feb1805490bc7dcf68771748bfb2411'
DEFAULT_LABEL='codex-layer-input-capture-focused-kda-v1'


def sha(raw):return hashlib.sha256(raw).hexdigest()


def assign_names(node):
    return {n.id for target in node.targets for n in ast.walk(target) if isinstance(n,ast.Name)}


def stripped(source,allowed):
    tree=ast.parse(source)
    tree.body=[n for n in tree.body if not (isinstance(n,ast.Assign) and assign_names(n)<=allowed)]
    return ast.dump(tree,include_attributes=False)


def replace_bindings(source,replacements,allowed):
    """Only whole top-level assignments may change; all other AST must match."""
    lines=source.splitlines(keepends=True);changes=[];found=set()
    for node in ast.parse(source).body:
        if not isinstance(node,ast.Assign):continue
        names=assign_names(node)
        if names & set(replacements):
            assert names<=set(replacements),'CHAINED_BINDING_MUST_BE_COMPLETE'
            found|=names
            changes.append((node.lineno-1,node.end_lineno,
                ''.join(name+' = '+replacements[name]+'\n' for name in sorted(names))))
    assert found==set(replacements),'EXACT_BINDING_ASSIGNMENTS_REQUIRED'
    for begin,end,text in reversed(changes):lines[begin:end]=[text]
    result=''.join(lines)
    assert stripped(source,allowed)==stripped(result,allowed),'NONBINDING_AST_CHANGE'
    compile(result,'<fresh-bound-source>','exec')
    return result


def source_bytes():
    parent,outer=(p.read_bytes() for p in (SOURCE/'parent.py',SOURCE/'supervisor.py'))
    assert sha(parent)==PARENT_SHA and sha(outer)==OUTER_SHA
    assert sha(BUILD.read_bytes())==BUILD_SHA
    assert sha(PLAN.read_bytes())==PLAN_SHA and sha(READER.read_bytes())==READER_SHA
    return parent.decode(),outer.decode()


def fresh(path):
    assert path.is_absolute() and '..' not in path.parts
    assert not path.exists() and not any(p.is_symlink() for p in (path,*path.parents))


def write(path,raw):
    with path.open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    path.chmod(0o444)


def prepare(args):
    # This is the root caller's explicit terminal observation, not an inferred
    # status from a partially written stage result. Default main never reads it.
    assert args.root_confirmed_stage_exit==0 and args.stage_tool_session==STAGE_TOOL
    parent,outer=source_bytes()
    assert sha(STAGE.read_bytes())==STAGE_SHA
    stage=json.loads(STAGE.read_bytes());build=json.loads(BUILD.read_bytes());plan=json.loads(PLAN.read_bytes())
    assert stage['schema']=='GLM53_KDA_BOUNDARY_RUNTIME_STAGE_RESULT_V1'
    assert stage['status']=='PINNED_KDA_BOUNDARY_RUNTIME_STAGED' and stage['failures']==[]
    assert stage['build_receipt_sha256']==BUILD_SHA and stage['copy_store_path']==build['launcher']
    assert stage['same_four_production_identities'] is True
    cleanup=stage['owned_closure']['cleanup']
    assert cleanup['status']=='PASS' and cleanup['remaining_owned_descendants']==[]
    assert set(stage['verified_hosts'])=={'strix-1','strix-2','strix-3','strix-4'}
    source_pins=plan['applied_source_sha256']|plan['context_source_sha256']
    site=Path(build['runtime'])/'lib/python3.13/site-packages/sglang'
    required={str(site/n) for n in source_pins}|{build['launcher_script']['path']}
    assert len(source_pins)==26 and build['source_correspondence']['installed_source_pins']==source_pins
    assert all(len(v['files'])==30 and required<=set(v['files']) and all(x is True for x in v['files'].values())
        for v in stage['verified_hosts'].values())
    assert build['schema']=='GLM53_KDA_CACHE_BOUNDARY_BUILD_V1' and build['actual_build_exit']==0
    assert re.fullmatch(r'codex-layer-input-capture-[a-z0-9_-]+',args.label)
    lane=G/'runs'/args.label;fresh(lane);fresh(G/'runs'/(args.label+'-supervisor'))
    destination=args.out
    assert destination.parent==G/'codex' and destination.name.startswith('kda-cache-boundary-bound-')
    fresh(destination)
    values=dict(BENCH='Path('+repr(str(ROOT))+')',LABEL=repr(args.label),
        RUNTIME=repr(build['runtime']),SERVE=repr(build['launcher']),SERVE_BIN_SHA=repr(build['launcher_script']['sha256']),
        BUILD='Path('+repr(str(BUILD))+')',BUILD_SHA=repr(BUILD_SHA),
        STAGE='Path('+repr(str(STAGE))+')',STAGE_SHA=repr(STAGE_SHA),CAPTURE_ROOT=repr(str(lane/'raw-capture')))
    parent=replace_bindings(parent,values,set(values))
    outer=replace_bindings(outer,dict(PARENT_SHA=repr(sha(parent.encode()))),{'PARENT_SHA'})
    receipt=dict(schema='GLM53_KDA_BOUNDARY_LOCAL_SOURCE_BINDING_V1',
        scope='Local source binding only; no lease, staging, service, GPU or request action.',
        actual_stage_tool_session=STAGE_TOOL,root_confirmed_stage_tool_exit=0,
        stage_tool_observation_scope='Explicit root CLI attestation; raw tool terminal was independently checked by root.',
        stage_result=dict(path=str(STAGE),sha256=STAGE_SHA),build=dict(path=str(BUILD),sha256=BUILD_SHA),
        original_source_pins={'parent.py':PARENT_SHA,'supervisor.py':OUTER_SHA},
        plan=dict(path=str(PLAN),sha256=PLAN_SHA),reader=dict(path=str(READER),sha256=READER_SHA),
        label=args.label,capture_root=str(lane/'raw-capture'),BENCH=str(ROOT),
        all_function_class_and_nonbinding_AST_unchanged=True,
        parent_sha256=sha(parent.encode()),supervisor_sha256=sha(outer.encode()),binder_sha256=sha(Path(__file__).read_bytes()))
    destination.mkdir(mode=0o700)
    write(destination/'parent.py',parent.encode());write(destination/'supervisor.py',outer.encode())
    write(destination/'bindings.json',(json.dumps(receipt,sort_keys=True,indent=2)+'\n').encode())
    inventory={p.name:sha(p.read_bytes()) for p in destination.iterdir()}
    write(destination/'manifest.json',(json.dumps(dict(schema='GLM53_KDA_BOUNDARY_BOUND_SOURCE_FILES_V1',files=inventory),sort_keys=True,indent=2)+'\n').encode())
    print(json.dumps(dict(status='FRESH_LOCAL_BOUND_SOURCES_ONLY',out=str(destination),
        manifest_sha256=sha((destination/'manifest.json').read_bytes()),**{k:receipt[k] for k in ('parent_sha256','supervisor_sha256')}),sort_keys=True))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--root-confirmed-stage-exit',type=int);ap.add_argument('--stage-tool-session',type=int)
    ap.add_argument('--label',default=DEFAULT_LABEL)
    ap.add_argument('--out',type=Path,default=G/'codex/kda-cache-boundary-bound-parent-v1')
    args=ap.parse_args()
    if args.prepare:return prepare(args)
    source_bytes()
    print(json.dumps(dict(status='LOCAL_BINDING_RECIPE_ONLY',stage_result_not_read=True,
        required_root_confirmed_stage_exit=0,required_stage_tool_session=STAGE_TOOL,
        stage_path=str(STAGE),stage_sha256=STAGE_SHA,out=str(args.out),label=args.label,
        source_parent_sha256=PARENT_SHA,source_supervisor_sha256=OUTER_SHA,
        lease_or_child_opened=False,GPU_or_network_actions=False),sort_keys=True,indent=2))


if __name__=='__main__':raise SystemExit(main())
