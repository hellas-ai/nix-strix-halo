#!/usr/bin/env python3
"""CPU-only v2 recipe/pin rebinding; never prepare a fixture or run a parent."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import re

G=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ROOT_W=Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
HERE=Path(__file__).resolve().parent
EXPERIMENTS=HERE.parent
OLD=G/'codex/kda-boundary-replay-supervisor-root-v1.py'
OLD_SHA='24efdeceb8adbd8883917a39946de78e33df6f7cb1671c55ae80b298fc37d2a6'
OLD_MANIFEST=G/'codex/kda-boundary-replay-root-fixture-v1/manifest.json'
OLD_MANIFEST_SHA='e831f734cebee55d91c12a48337cb7c62c98748e2db6a9e8407e59682c628834'
NEW_COMPONENT_SHA='f3ff5a07dcf650a9d2a7766cbebc564bce784b9c7808bc2ac41ff44a8b949835'
PREPARE_SHA='706b8e39c57b2c2f599855f37d0946cbdcd97824161799ba30a96eb831cbebe3'
FIXTURE=G/'codex/kda-boundary-replay-root-fixture-v2'
PREPARATION=G/'codex/kda-boundary-replay-root-preparation-actual-v2.json'
SUPERVISOR=G/'codex/kda-boundary-replay-supervisor-root-v2.py'
LABEL='codex-kda-boundary-replay-v2'
PYTHON='/nix/store/wj1f56qky4pmjc7l0r6b6l7whnnw7hp6-python3-3.13.15/bin/python3.13'
SUPERVISOR_PYTHON='/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
KEYS={'FIXTURE','MANIFEST_SHA','PARENT_SHA','PLAN_SHA','LABEL','ROOT_PREPARATION','ROOT_PREPARATION_SHA'}


def need(value,code):
    if not value:raise ValueError(code)


def plain(path):
    p=Path(path)
    need('..' not in p.parts and not any(a.is_symlink() for a in (p,*p.parents)),'PLAIN_PATH_REQUIRED')
    return p.resolve()


def sha(path):
    h=hashlib.sha256()
    with plain(path).open('rb') as f:
        for part in iter(lambda:f.read(1024**2),b''):h.update(part)
    return h.hexdigest()


def pin(value):return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def expected_inventory():
    need(sha(OLD_MANIFEST)==OLD_MANIFEST_SHA,'ACTUAL_ORIGINAL_MANIFEST_PIN')
    original=json.loads(OLD_MANIFEST.read_bytes())
    need(original['schema']=='GLM53_KDA_BOUNDARY_REPLAY_PRIVATE_MANIFEST_V1'
         and isinstance(original['files'],dict) and original['files'],'ACTUAL_ORIGINAL_MANIFEST_SCHEMA')
    return set(original['files'])


def validate_inventory(manifest):
    need(manifest['schema']=='GLM53_KDA_BOUNDARY_REPLAY_PRIVATE_MANIFEST_V1'
         and isinstance(manifest['files'],dict) and set(manifest['files'])==expected_inventory(),
         'V2_COMPLETE_PRIVATE_INVENTORY')
    return len(manifest['files'])


def rebind(source,constants,session):
    """Only seven constant values and actual preparation-session literal vary."""
    need(set(constants)==KEYS and type(session) is int and session>0 and session!=12080,'FRESH_PREPARATION_BINDINGS')
    tree=ast.parse(source);lines=source.splitlines(keepends=True);starts=[];offset=0
    for line in lines:starts.append(offset);offset+=len(line)
    edits=[];found=set()
    for n in tree.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in KEYS:
            name=n.targets[0].id;found.add(name)
            text=('Path('+repr(constants[name])+')') if name in ('FIXTURE','ROOT_PREPARATION') else repr(constants[name])
            edits.append((starts[n.value.lineno-1]+n.value.col_offset,starts[n.value.end_lineno-1]+n.value.end_col_offset,text))
    need(found==KEYS,'EXACT_OLD_SUPERVISOR_CONSTANTS')
    for begin,end,text in sorted(edits,reverse=True):source=source[:begin]+text+source[end:]
    old="prepared['launch']['session_id'] == 12080"
    need(source.count(old)==1,'EXACT_PREPARATION_SESSION_SITE')
    source=source.replace(old,"prepared['launch']['session_id'] == "+str(session))
    restored=ast.parse(source)
    # AST preservation controls independently exclude only the allowed metadata.
    original_nodes={n.targets[0].id:n for n in tree.body if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
    for i,n in enumerate(restored.body):
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in KEYS:
            restored.body[i]=copy.deepcopy(original_nodes[n.targets[0].id])
        if isinstance(n,ast.FunctionDef) and n.name=='verify_sources':
            comparison=next(c for c in ast.walk(n) if isinstance(c,ast.Compare) and ast.unparse(c.left)=="prepared['launch']['session_id']")
            need(len(comparison.comparators)==1 and isinstance(comparison.comparators[0],ast.Constant)
                 and comparison.comparators[0].value==session,'ACTUAL_FRESH_PREPARATION_SESSION')
            comparison.comparators[0].value=12080
    need(ast.dump(tree,include_attributes=False)==ast.dump(restored,include_attributes=False),'ONLY_RECIPE_PIN_CHANGES')
    compile(source,'prospective_v2_supervisor','exec')
    return source


def source_recipe():
    prepare=ROOT_W/'lib/bench/experiments/glm53-kda-boundary-replay-owned-v1/prepare.py'
    binding=prepare.with_name('binding-source-proposal.json')
    return dict(schema='GLM53_KDA_BOUNDARY_REPLAY_V2_RECIPE_V1',status='LOCAL_SOURCE_ONLY_V2_RECIPE',
        corrected_component_sha256=NEW_COMPONENT_SHA,prepare=dict(path=str(prepare),sha256=PREPARE_SHA),
        unchanged_root_binding=str(binding),fixture=str(FIXTURE),label=LABEL,supervisor=str(SUPERVISOR),
        preparation_receipt=str(PREPARATION),preparation_receipt_sha256=None,preparation_actual_session=None,
        root_prepare_argv=[PYTHON,'-B',str(prepare),'--binding',str(binding),'--out',str(FIXTURE)],
        root_default_preview_argv=[SUPERVISOR_PYTHON,'-B',str(SUPERVISOR)],
        root_owned_live_argv=[SUPERVISOR_PYTHON,'-B',str(SUPERVISOR),'--run'],
        pin_changes=sorted(KEYS|{'verify_sources actual preparation session12080→fresh actual session'}),
        invariant_pins=dict(remote_helper_sha256='cc726fd7351627760bc1c058040d9077cfcf78ef00c561e7586e79a5ba991412',
            runtime_bound_guardian_sha256='06aed307aa8028c07543a6cfae09a122dd91dad285b4285b452128652c90a9e8',
            source_component_plan_sha256='bb232c96eb497203ebb92bee8b772d702011408b26ea320becc8c055a29bd5fe'),
        bounds=dict(native=600,guardian=630,SSH=660,fetch=180,outer_parent=2100),
        no_fixture_copy_or_native_or_network_or_lease_actions=True)


def emit(preparation_pin,out):
    need(pin(preparation_pin) and plain(out)==SUPERVISOR and not plain(out).exists(),'FRESH_V2_SUPERVISOR_ONLY')
    need(sha(OLD)==OLD_SHA and sha(PREPARATION)==preparation_pin,'ACTUAL_SOURCE_PREPARATION_PINS')
    prepared=json.loads(PREPARATION.read_bytes());terminal=prepared['terminal'];launch=prepared['launch']
    need(type(terminal['exit_code']) is int and terminal['exit_code']==0 and type(launch['session_id']) is int
         and launch['session_id']>0 and launch['session_id']!=12080,'ACTUAL_FRESH_PREPARATION_EXIT')
    proof=json.loads(terminal['output'])
    need(proof['status']=='PREPARED_LOCAL_ONLY_NATIVE_UNQUALIFIED' and proof['native_or_network_or_lease_actions'] is False
         and proof['bundle']==str(FIXTURE),'ACTUAL_V2_PREPARATION_OUTPUT')
    manifest=json.loads((FIXTURE/'manifest.json').read_bytes())
    validate_inventory(manifest)
    actual={str(p.relative_to(FIXTURE)) for p in FIXTURE.rglob('*') if p.is_file()}-{'manifest.json'}
    need(actual==set(manifest['files']) and all(pin(h) and sha(FIXTURE/p)==h for p,h in manifest['files'].items()),'V2_PRIVATE_FILE_BIJECTION_AND_PINS')
    need(manifest['files']['component/component.py']==NEW_COMPONENT_SHA,'CORRECTED_COMPONENT_REQUIRED')
    for name,key in (('manifest.json','manifest_sha256'),('parent-arm.py','parent_sha256'),('plan.json','plan_sha256'),('remote-helper.py','helper_sha256')):
        need(pin(proof[key]) and sha(FIXTURE/name)==proof[key],'ACTUAL_V2_OUTPUT_FILE_PINS')
    need(proof['helper_sha256']==source_recipe()['invariant_pins']['remote_helper_sha256']
         and sha(FIXTURE/'remote-guardian.py')==source_recipe()['invariant_pins']['runtime_bound_guardian_sha256'],'UNCHANGED_NATIVE_LIFECYCLE_ASSETS')
    constants=dict(FIXTURE=str(FIXTURE),MANIFEST_SHA=proof['manifest_sha256'],PARENT_SHA=proof['parent_sha256'],
        PLAN_SHA=proof['plan_sha256'],LABEL=LABEL,ROOT_PREPARATION=str(PREPARATION),ROOT_PREPARATION_SHA=preparation_pin)
    text=rebind(OLD.read_text(),constants,launch['session_id'])
    with plain(out).open('x') as f:f.write(text);f.flush();os.fsync(f.fileno())
    return dict(status='GENERATED_SOURCE_ONLY_V2_SUPERVISOR_NOT_EXECUTED',supervisor=dict(path=str(out),sha256=sha(out)),
                actual_preparation_session=launch['session_id'],constants=constants,native_or_network_or_lease_actions=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--preparation-sha256');p.add_argument('--out',type=Path);args=p.parse_args()
    if not args.preparation_sha256 and args.out is None:print(json.dumps(source_recipe(),indent=2,sort_keys=True));return 0
    need(args.preparation_sha256 is not None and args.out is not None,'ACTUAL_PREPARATION_PIN_AND_FRESH_SOURCE_REQUIRED')
    print(json.dumps(emit(args.preparation_sha256,args.out),indent=2,sort_keys=True));return 0


if __name__=='__main__':raise SystemExit(main())
