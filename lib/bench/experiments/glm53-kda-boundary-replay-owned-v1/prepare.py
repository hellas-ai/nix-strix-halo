#!/usr/bin/env python3
"""Root-callable local preparation, closed evidence required; no native or lease."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil

HERE=Path(__file__).resolve().parent
BASE=Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign/prefill/codex/kda-recompute-fixture-v1')
COMPONENT=HERE.parent/'glm53-kda-boundary-replay-v1'
READER=HERE.parent/'glm53-kda-cache-boundary-reader-v1/read.py'
TEMPLATE=HERE/'parent-template.py'
ROOT_SCHEMA='GLM53_KDA_BOUNDARY_REPLAY_ROOT_BINDING_V1'
PACKED_ROOT_SCHEMA='GLM53_KDA_PACKED_BOUNDARY_REPLAY_ROOT_BINDING_V2'
FIELDS={'schema','runtime','native_provider','HIP_library','completed_capture','capture_root','trained_parameters'}


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


O=module('kda_replay_prepare_owned',HERE/'owned.py')


def jwrite(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())


def checked(ref):
    O.need(set(ref)=={'path','sha256'} and Path(ref['path']).is_absolute() and O.pin(ref['sha256'])
           and O.sha(ref['path'])==ref['sha256'],'ROOT_INPUT_REFERENCE_PIN')
    return O.plain(ref['path'])


def ready(binding):
    extra={'original_serving_provider'} if 'original_serving_provider' in binding else set()
    O.need(set(binding)==FIELDS|extra and binding['schema'] in (ROOT_SCHEMA,PACKED_ROOT_SCHEMA)
           and all(binding[k] is not None for k in FIELDS-{'schema'}),'UNBOUND_ROOT_PREPARATION_REFUSED')
    packed=binding['schema']==PACKED_ROOT_SCHEMA
    O.need(not extra or packed,'ORIGINAL_SERVING_PACKED_ONLY')
    O.need(isinstance(binding['runtime'],str) and binding['runtime'].startswith('/nix/store/'),'RUNTIME_BINDING')
    refs=binding['completed_capture']
    expected={'packet','closure','terminal','chunks','bound_manifest','capture_plan','identities','reader_report'}
    O.need(set(refs)==expected,'CLOSED_INPUT_REF_KEYS')
    values={};mapped={}
    for name,ref in refs.items():
        p=checked(ref);O.need(p.stat().st_size<=O.JSON_LIMIT,'CLOSED_JSON_BOUND');values[name]=json.loads(p.read_bytes())
        mapped[name]=dict(path='closed/'+name+'.json',sha256=ref['sha256'],original_path=str(p))
    if packed:O.validate_closed(values,mapped,packed=True)
    else:O.validate_closed(values,mapped)
    packet=values['packet']
    identity_path=Path(packet['identities']['path']) if packed else Path(packet['run'])/'producer-identities.json'
    O.need(O.plain(binding['capture_root'])==O.plain(identity_path.parent/'captures'),'ORIGINAL_ROOT_CAPTURE_LOCATION')
    O.need(refs['identities']['path']==str(identity_path),'ORIGINAL_INDEPENDENT_IDENTITIES')
    provider=json.loads(checked(binding['native_provider']).read_bytes())
    O.need(provider['schema']=='GLM53_MOE_NATIVE_ENVIRONMENT_V1' and provider['architecture']=='gfx1151','PROVIDER_SCHEMA')
    checked(binding['HIP_library'])
    if extra:
        original=O.prove_original_serving_provider(binding['original_serving_provider'],values)
        O.need(binding['HIP_library']==original['HIP_library'],'ORIGINAL_SERVING_EXPLICIT_HIP_BINDING')
    # Rehash ALL closed evidence locally before copying a subset. The remote
    # helper verifies each private copied byte and independently reruns reader.
    for path,pin in values['closure']['evidence_file_sha256'].items():O.need(O.sha(path)==pin,'ORIGINAL_CLOSED_EVIDENCE_CHANGED')
    trained=binding['trained_parameters']
    O.need(trained==dict(attn_tp_rank_equals_capture_rank=True,component_plan_sha256=O.sha(COMPONENT/'plan.json')),
           'TRAINED_RANK_MAPPING_MUST_BE_ROOT_BOUND')
    reader=module('kda_replay_prepare_saved_reader',READER)
    report=reader.assess(binding['capture_root'],refs['capture_plan']['path'],refs['capture_plan']['sha256'],
                          refs['identities']['path'],refs['identities']['sha256'])
    O.need(report==values['reader_report'],'INDEPENDENT_ACTUAL_READER_MATCH_BEFORE_PREPARATION')
    component=module('kda_replay_prepare_component',COMPONENT/'component.py')
    replay=component.source_plan();component.verify_sources(replay,Path(binding['runtime'])/'lib/python3.13/site-packages/sglang')
    parameters=[component.parameter_bytes(replay,r) for r in range(4)]
    return values,mapped,provider,component,replay,parameters


def original_serving_assets(binding,values,out):
    original=O.prove_original_serving_provider(binding['original_serving_provider'],values)
    copied={}
    for name,filename in O.SERVING_PROVIDER_FILES.items():
        record=binding['original_serving_provider'][name]
        shutil.copyfile(checked(record),out/filename)
        copied[name]=dict(path=filename,sha256=O.sha(out/filename),original_path=record['path'])
    original['evidence']=copied;return original


def prepare(binding,out):
    values,mapped,provider,component,replay,parameters=ready(binding)
    out=O.plain(out)
    O.need(out.is_absolute() and not out.exists() and out.parent.is_dir()
           and not any(out.is_relative_to(O.plain(p)) for p in (HERE,BASE,COMPONENT,Path(binding['capture_root']))),'FRESH_PRIVATE_BUNDLE')
    source_refs=replay['reuse_owned_lifecycle']
    for name in ('parent-arm.py','remote-guardian.py'):
        expected=source_refs[name]['sha256']
        if expected is not None:O.need(O.sha(BASE/name)==expected,'REVIEWED_LIFECYCLE_SOURCE_PIN')
    out.mkdir(mode=0o700);(out/'closed').mkdir();(out/'component').mkdir();(out/'trained').mkdir()
    for name in ('owned.py','fetch.py','remote-helper.py','progress.py'):shutil.copyfile(HERE/name,out/name)
    shutil.copyfile(READER,out/'reader.py')
    for name in ('component.py','reference.py'):shutil.copyfile(COMPONENT/name,out/'component'/name)
    for name,ref in binding['completed_capture'].items():shutil.copyfile(checked(ref),out/mapped[name]['path'])
    shutil.copytree(O.plain(binding['capture_root']),out/'capture')
    # Preserve host/rank layout used by the source reader; component consumes
    # those same fetched files, including every original fetch.json proof.
    O.need({p.name for p in (out/'capture').iterdir()}==set(O.HOSTS),'SOURCE_CAPTURE_HOST_LAYOUT')
    trained_records=[]
    for original in replay['parameter_source']['records']:
        rank=original['rank'];suffix=original['suffix'];p=out/'trained'/('rank-'+str(rank))/(suffix+'.bin');p.parent.mkdir(exist_ok=True)
        with p.open('xb') as f:f.write(parameters[rank][suffix]);f.flush();os.fsync(f.fileno())
        trained_records.append(dict(rank=rank,suffix=suffix,path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=O.sha(p)))
    trained=dict(records=trained_records,source_binding=replay['parameter_source'])
    shutil.copyfile(checked(binding['native_provider']),out/'provider.json')
    provider_ref=dict(path='provider.json',sha256=O.sha(out/'provider.json'),original_path=binding['native_provider']['path'])
    replay['bindings']=dict(capture_terminal_packet=mapped['packet'],capture_plan=mapped['capture_plan'],capture_identities=mapped['identities'],
       capture_raw_inventory=mapped['reader_report'],execution_runtime=binding['runtime'],native_provider=provider_ref,trained_parameters=trained,
       owned_parent=dict(path='parent-arm.py'),private_manifest=dict(path='manifest.json'))
    jwrite(out/'component/plan.json',replay)
    guardian=(HERE/'remote-guardian.py').read_text().replace('RUNTIME=None','RUNTIME='+repr(binding['runtime']))
    (out/'remote-guardian.py').write_text(guardian)
    plan=json.loads((HERE/'plan-unbound.json').read_bytes());plan.update(runtime=binding['runtime'],status='ROOT_BOUND_SOURCE_INPUTS_ONLY',
      runtime_entry=dict(path=binding['runtime']+'/bin/sglang-python',sha256=O.sha(binding['runtime']+'/bin/sglang-python')),
      remote_helper_sha256=O.sha(out/'remote-helper.py'),HIP_library=binding['HIP_library'])
    plan['bindings']=dict(completed_capture=mapped,runtime=binding['runtime'],native_provider=provider_ref,trained_parameters=trained,root_completion_reference=mapped['packet'])
    if 'original_serving_provider' in binding:
        plan['original_serving_provider']=original_serving_assets(binding,values,out)
    if binding['schema']==PACKED_ROOT_SCHEMA:
        private_component=module('kda_replay_prepare_packed_component',out/'component/component.py')
        private_reader=module('kda_replay_prepare_packed_reader',out/'reader.py')
        specs,output=O.packed_bound_specs(private_component,private_reader,values,out)
        plan.update(schema=O.PACKED_SCHEMA,packed_replay=dict(capture_schema='GLM53_KDA_CACHE_BOUNDARY_PLAN_V2',per_rank=specs),output=output)
    plan['files']={str(p.relative_to(out)):O.sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    jwrite(out/'plan.json',plan)
    parent=(HERE/'parent-template.py').read_text().replace('BUNDLE=None','BUNDLE=Path('+repr(str(out))+')').replace('HELPER_SHA=None','HELPER_SHA='+repr(plan['remote_helper_sha256'])).replace('PLAN_SHA=None','PLAN_SHA='+repr(O.sha(out/'plan.json')))
    (out/'parent-arm.py').write_text(parent)
    jwrite(out/'cpu.json',dict(status='CPU_BOUND_CAPTURE_PROVIDER_REPLAY_INPUTS_PASS',native_run=False,lease=False))
    manifest={'schema':'GLM53_KDA_BOUNDARY_REPLAY_PRIVATE_MANIFEST_V1','files':{str(p.relative_to(out)):O.sha(p) for p in sorted(out.rglob('*')) if p.is_file()}}
    jwrite(out/'manifest.json',manifest)
    O.verify(out,plan)
    print(json.dumps(dict(status='PREPARED_LOCAL_ONLY_NATIVE_UNQUALIFIED',bundle=str(out),manifest_sha256=O.sha(out/'manifest.json'),
                         parent_sha256=O.sha(out/'parent-arm.py'),plan_sha256=O.sha(out/'plan.json'),helper_sha256=plan['remote_helper_sha256'],
                         native_or_network_or_lease_actions=False),sort_keys=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--binding',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if not any(vars(a).values()):
        print(json.dumps(dict(status='SOURCE_ONLY_UNBOUND',required_root_binding_fields=sorted(FIELDS),native_or_network_or_lease_actions=False)));return 0
    O.need(a.binding is not None and a.out is not None,'BINDING_AND_FRESH_OUTPUT_REQUIRED')
    binding=json.loads(O.plain(a.binding).read_bytes());prepare(binding,a.out);return 0


if __name__=='__main__':raise SystemExit(main())
