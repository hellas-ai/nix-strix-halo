#!/usr/bin/env python3
"""Focused layer0 capture bindings; default local plan, actual build/stage unbound."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import shlex
import shutil
import sys
from uuid import UUID

sys.dont_write_bytecode = True
BENCH = Path(__file__).resolve().parents[2]
ROOT = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline/lib/bench')
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
ASSETS = BENCH/'experiments/glm53-kda-cache-boundary-v1'
PLAN = ASSETS/'plan.json'
PLAN_SHA = '23355aad7e094c0ba1f770900c1005362ed20392d7c9e82987737fbd205d43e5'
V4 = ROOT/'glm53-layer-input-capture-arm-v4.py'
V4_SHA = '9b198f561debd73cf3b3b8d4ae1d185633a8a7845dbbccdf147e9c899b7c02af'
# The v4 chain reuses this exact lifecycle body. Its old binding validators are
# replaced, rather than made to accept a different producer/reader schema.
BASE = ROOT/'glm53-layer-input-capture-arm.py'
BASE_SHA = '4ed6c31dfee2c901000f966fc67cad078eb906f8a7b97e161577756936013ac0'
IDENTITY = ROOT/'glm53-moe-operand-capture-arm-v2.py'
IDENTITY_SHA = '93a8a199074d025669cc504de4d363efd5117c3b84a70040a73f3a5d47044799'
CHECK = ROOT/'glm53-layer-input-capture-check.py'
CHECK_SHA = '5daadf4eada5bbe240b0c2f58dd8a136ee2fe040ce6aee04b4453f855929762d'
RANKS = {'strix-3':0, 'strix-4':1, 'strix-2':2, 'strix-1':3}
ENV = 'SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN'
LABEL = 'codex-layer-input-capture-focused-kda-v1'
# Root binds actual successful package, completed staging, final VK reader and
# a fresh namespace. No old h6 build/stage receipt is a focused-runtime receipt.
RUNTIME = SERVE = SERVE_BIN_SHA = BUILD = BUILD_SHA = STAGE = STAGE_SHA = None
READER = str(ROOT/'experiments/glm53-kda-cache-boundary-reader-v1/read.py')
READER_SHA = '7df89e2daa11dddbe6db4a30763c3eae5feb1805490bc7dcf68771748bfb2411'
CAPTURE_ROOT = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def binding_status():
    names = ('RUNTIME','SERVE','SERVE_BIN_SHA','BUILD','BUILD_SHA','STAGE','STAGE_SHA',
             'READER','READER_SHA','CAPTURE_ROOT')
    missing = [n for n in names if globals()[n] is None]
    return dict(binding_pending=bool(missing), unbound_fields=missing)


def source_plan():
    for path, pin in ((PLAN,PLAN_SHA),(V4,V4_SHA),(BASE,BASE_SHA),
                      (IDENTITY,IDENTITY_SHA),(CHECK,CHECK_SHA)):
        assert sha(path) == pin
    plan = json.loads(PLAN.read_bytes())
    assert plan['schema'] == 'GLM53_KDA_CACHE_BOUNDARY_PLAN_V1'
    assert len(plan['applied_source_sha256'] | plan['context_source_sha256']) == 26
    assert plan['request_helper_sha256'] == 'a307f65afda19ef26942a81de59422fd4e32e0f9044bd5892137fafcfcc0d46a'
    assert plan['sealed_output_ids_sha256'] == '3604f9da8192d140aeb88dc16e7bf1717a1191d486e51bbcd1bd3009b9a16b0b'
    return plan


def local_contract():
    assert not binding_status()['binding_pending'], 'FOCUSED_BUILD_STAGE_READER_NAMESPACE_UNBOUND'
    plan = source_plan()
    assert all(type(globals()[n]) is str and len(globals()[n]) == 64 and
               all(c in '0123456789abcdef' for c in globals()[n])
               for n in ('SERVE_BIN_SHA','BUILD_SHA','STAGE_SHA','READER_SHA'))
    assert all(type(p) is str and p.startswith('/nix/store/') for p in (RUNTIME,SERVE))
    assert sha(BUILD) == BUILD_SHA and sha(STAGE) == STAGE_SHA and sha(READER) == READER_SHA
    build, stage = (json.loads(Path(p).read_bytes()) for p in (BUILD,STAGE))
    assert build['schema'] == 'GLM53_KDA_CACHE_BOUNDARY_BUILD_V1'
    assert build['status'] == 'PASS_CPU_PACKAGE_BUILD_AND_SOURCE_PINS' and type(build['actual_build_exit']) is int and build['actual_build_exit'] == 0
    assert build['capture_enabled_by_default'] is False and build['fleet_staging_or_activation_performed'] is False
    assert (build['runtime'],build['launcher']) == (RUNTIME,SERVE)
    assert build['plan']['sha256'] == PLAN_SHA and Path(build['plan']['path']).resolve() == PLAN.resolve()
    pins = plan['applied_source_sha256'] | plan['context_source_sha256']
    assert build['source_correspondence']['installed_source_pins'] == pins
    package = Path(RUNTIME)/'lib/python3.13/site-packages/sglang'
    assert {n:sha(package/n) for n in pins} == pins
    assert sha(Path(SERVE)/'bin/glm53-serve') == SERVE_BIN_SHA
    assert stage['schema'] == 'GLM53_KDA_BOUNDARY_RUNTIME_STAGE_RESULT_V1'
    assert stage['status'] == 'PINNED_KDA_BOUNDARY_RUNTIME_STAGED' and stage['failures'] == []
    assert stage['build_receipt_sha256'] == BUILD_SHA and stage['copy_store_path'] == SERVE
    assert stage['same_four_production_identities'] is True
    cleanup = stage['owned_closure']['cleanup']
    assert cleanup['status'] == 'PASS' and cleanup['remaining_owned_descendants'] == []
    required = {str(package/n) for n in pins} | {SERVE+'/bin/glm53-serve'}
    assert set(stage['verified_hosts']) == set(RANKS)
    assert all(len(v['files']) == 30 and required <= set(v['files']) and
               all(x is True for x in v['files'].values()) for v in stage['verified_hosts'].values())
    return plan


stage_binding = local_contract  # reviewed outer calls this before opening EX


def selected_environment(raw, expected):
    """Only fixed diagnostic/runtime keys; no arbitrary environment persistence."""
    import hashlib
    assert type(raw) is bytes and len(raw) <= 262144
    assert set(expected) == {'GLM_RUNTIME','SGLANG_GLM53_KDA_CACHE_BOUNDARY_PLAN',
        'SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN','SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN'}
    seen = {}
    for item in raw.split(b'\0'):
        key, sep, value = item.partition(b'=')
        if not sep or key.decode('ascii',errors='ignore') not in expected: continue
        name = key.decode('ascii'); assert name not in seen
        seen[name] = value
    return {k:dict(present=k in seen,
        matches_expected=(k not in seen if v is None else seen.get(k)==v.encode()),
        value_bytes=len(seen[k]) if k in seen else None,
        value_sha256=hashlib.sha256(seen[k]).hexdigest() if k in seen else None)
        for k,v in expected.items()}


def identities(rows, expected):
    assert set(rows) == set(RANKS)
    ranks = {}
    for host,rank in RANKS.items():
        row = rows[host]
        # Unchanged identity-query source retains its historical schema name.
        assert row['schema'] == 'GLM53_MOE_CANDIDATE_IDENTITY_V2' and type(row['rank']) is int and row['rank'] == rank
        assert str(UUID(row['boot'])) == row['boot']
        assert all(type(row[k]) is int and row[k] > 0 for k in ('main_pid','main_birth'))
        assert set(row['scheduler']) == {'pid','birth'} and all(type(v) is int and v > 0 for v in row['scheduler'].values())
        assert row['cgroup'] == '/system.slice/glm53-serve.service' and type(row['dropins']) is list
        assert set(row['scheduler_configuration']) == set(expected)
        for key,value in expected.items():
            actual = row['scheduler_configuration'][key]
            wanted = dict(present=value is not None,matches_expected=True,
                value_bytes=None if value is None else len(value.encode()),
                value_sha256=None if value is None else hashlib.sha256(value.encode()).hexdigest())
            assert actual == wanted, 'SCHEDULER_DIAGNOSTIC_CONFIGURATION_MISMATCH'
        ranks[str(rank)] = dict(**row['scheduler'],boot=row['boot'])
    return dict(schema='GLM53_KDA_BOUNDARY_EXPECTED_PRODUCERS_V1',ranks=ranks)


def arm(label):
    plan = local_contract()  # before any lease, output creation or owned child
    assert label == LABEL and CAPTURE_ROOT == str(G/'runs'/label/'raw-capture')
    previous = load('focused_reviewed_capture_lifecycle', BASE)
    previous.RUNTIME, previous.SERVE, previous.SERVE_BIN_SHA = RUNTIME,SERVE,SERVE_BIN_SHA
    previous.PLAN, previous.PLAN_SHA, previous.READER, previous.READER_SHA = PLAN,PLAN_SHA,Path(READER),READER_SHA
    previous.STAGE, previous.STAGE_SHA = Path(STAGE),STAGE_SHA
    previous.G = G
    previous.__file__ = __file__
    out = G/'runs'/label
    def capture_plan(actual):
        assert actual == out
        return dict(plan,capture_root=CAPTURE_ROOT,runtime=RUNTIME,launcher=SERVE,
                    build=dict(path=str(BUILD),sha256=BUILD_SHA),stage=dict(path=str(STAGE),sha256=STAGE_SHA))
    previous.capture_plan = capture_plan
    parent = previous.arm(label)
    parent.G = G
    old_env, prepare = parent.candidate_env,parent.prepare_capture
    def candidate_env(adaptive):
        env = old_env(adaptive)
        env.pop('SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN',None)
        env.pop('SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN',None)
        env[ENV] = str(out/'capture-plan.json')
        assert env['SGLANG_GLM53_ADAPTIVE_PREFILL'] == '0' and env['SGLANG_GLM53_FORCE_DECODE_REFERENCE'] == '1'
        return env
    expected = {'GLM_RUNTIME':RUNTIME,ENV:str(out/'capture-plan.json'),
        'SGLANG_GLM53_LAYER_INPUT_CAPTURE_PLAN':None,'SGLANG_GLM53_MOE_DECODE_OPERAND_PLAN':None}
    identity_source = inspect.getsource(load('focused_independent_identity_source',IDENTITY).identity_query)
    def candidate_snapshot(run,name):
        rows = {}
        for host,rank in RANKS.items():
            dest = out/(name+'-'+host+'.json')
            code = inspect.getsource(selected_environment)+'\n'+identity_source+'\nidentity_query('+repr(str(dest))+','+str(rank)+','+repr(expected)+')\n'
            run([*parent.SSH,host,shlex.join(['sudo','-n',parent.PYTHON,'-B','-c',code])],name+'-'+host+'.jsonl',15)
            rows[host] = json.loads(dest.read_bytes())
        identities(rows,expected)
        return rows
    def before_capture(run):
        parent.capture_candidate_before = candidate_snapshot(run,'candidate-before')
    def prepare_capture(actual,args):
        prepare(actual,args)
        for path in (V4,BASE,IDENTITY,Path(BUILD)):
            shutil.copy2(path,out/'src'/path.name)
    original = previous.module('focused_original_packed_journals',previous.BASE)
    old_journals = original.arm().forced_journals
    def collect(run,helper,actual,since):
        assert actual == out
        errors = []; covered = None
        try:
            after = candidate_snapshot(run,'candidate-after')
            assert after == parent.capture_candidate_before, 'CANDIDATE_PROCESS_IDENTITY_CHANGED'
            proof = identities(after,expected)
            with (out/'producer-identities.json').open('x') as stream:
                json.dump(proof,stream,sort_keys=True);stream.write('\n')
        except BaseException as exc:
            errors.append(dict(phase='candidate-identity',error_type=type(exc).__name__))
        try: covered = old_journals(run,helper,out,since)
        except BaseException as exc:
            errors.append(dict(phase='forced-and-host-geometry',error_type=type(exc).__name__))
        for host,rank in RANKS.items():
            try:
                code = inspect.getsource(previous.copy_capture)+'\ncopy_capture('+repr(str(Path(CAPTURE_ROOT)/('rank-'+str(rank))))+','+repr(str(out/'captures'/host))+','+str(rank)+')\n'
                run([*parent.SSH,host,shlex.join(['sudo','-n',parent.PYTHON,'-B','-c',code])],'capture-fetch-'+host+'.jsonl',90)
            except BaseException as exc:
                errors.append(dict(phase='capture-fetch-'+host,error_type=type(exc).__name__))
        if not errors:
            try:
                run([parent.PYTHON,'-B',str(out/'src'/Path(READER).name),
                    '--plan',str(out/'capture-plan.json'),'--plan-sha256',sha(out/'capture-plan.json'),
                    '--capture',str(out/'captures'),'--identities',str(out/'producer-identities.json'),
                    '--identities-sha256',sha(out/'producer-identities.json'),'--out',str(out/'capture-localization.json')],
                    'capture-read.jsonl',180)
                result = json.loads((out/'capture-localization.json').read_bytes())
                assert result['schema'] == 'GLM53_KDA_CACHE_BOUNDARY_SAVED_ANALYSIS_V1'
                assert result['status'] == 'COMPLETE_TYPED_COLLECTION_AND_EXACT_REQUIRED_JOINS'
                assert result['collection_complete'] is True and result['required_lifecycle_joins_exact'] is True
                covered.update(capture_status=result['status'],capture_localization_sha256=sha(out/'capture-localization.json'))
            except BaseException as exc:
                errors.append(dict(phase='capture-read',error_type=type(exc).__name__))
        helper.M.write(out/'capture-collection.json',dict(status='FAIL' if errors else 'PASS',errors=errors,
            numerical_equivalence='UNASSESSED',component_cause='UNASSIGNED',timing_claim=False))
        assert not errors, 'Focused capture collection failed; restoration remains mandatory'
        return covered
    parent.candidate_env,parent.prepare_capture,parent.forced_journals = candidate_env,prepare_capture,collect
    parent.before_capture = before_capture
    source = parent.capture_execute_source
    anchor = "        support.wait_idle(out / 'idle-candidate.json')\n"
    assert source.count(anchor) == 1
    source = source.replace(anchor,anchor+'        before_capture(run)\n')
    parent.focused_execute_source = source
    exec(compile(source,'<focused-before-measurement-identity-only>','exec'),parent.__dict__)
    return parent


def local_plan():
    plan = source_plan()
    return dict(status='LOCAL_PLAN_ONLY',**binding_status(),schema='GLM53_KDA_BOUNDARY_PARENT_PLAN_V1',
        label=LABEL,runtime=RUNTIME,launcher=SERVE,source_plan_sha256=PLAN_SHA,
        build_sha256=BUILD_SHA,stage_sha256=STAGE_SHA,reader=READER,reader_sha256=READER_SHA,
        source_files=26,stage_files_per_host=30,required_positive_packets=27,index_packets=15,
        fixed_positive_bytes_per_rank=plan['budgets']['fixed_positive_payload_bytes'],
        request_helper_sha256=CHECK_SHA,sealed_ids_sha256=plan['sealed_output_ids_sha256'],
        reviewed_v4_sha256=V4_SHA,reused_lifecycle_sha256=BASE_SHA,
        independent_identity_query_source_sha256=IDENTITY_SHA,
        measurement_seconds=900,fetch_seconds_per_host=90,reader_seconds=180,
        candidate_identity_seconds_per_host=15,owned_outer_seconds=4800,
        primary_command_bounds_seconds=3696,idle_gate_bounds_seconds=50,
        owned_command_cleanup_upper_seconds=608,declared_remaining_headroom_seconds=446,
        capture_root=CAPTURE_ROOT,lease_network_model_service_actions=False,timing_claim=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',action='store_true');ap.add_argument('--campaign-lock-held',action='store_true')
    ap.add_argument('--adaptive',choices=('0',),default='0');ap.add_argument('--label',default=LABEL)
    args = ap.parse_args()
    if not args.run: print(json.dumps(local_plan(),sort_keys=True,indent=2));return 0
    assert args.campaign_lock_held
    return arm(args.label).execute(args)


if __name__ == '__main__': raise SystemExit(main())
