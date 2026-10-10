#!/usr/bin/env python3
"""Local-only plan; root --run requires a reviewed, freshly frozen native bundle."""
import argparse, hashlib, importlib.util, json, os, re, sys
from pathlib import Path
sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F = Path(__file__).resolve().parent
LABEL = 'codex-msar-native-b61p-v1'
OUTER_LABEL = LABEL + '-supervisor'
OPS = G / 'codex/glm53-startup-ops-v1.py'
OPS_SHA = 'dac6077f8197146cc8562ab750f6795d335f0fafaff7056fa96b0a3ae77a32a0'
PARENT_SHA = '82eb4ff199f2951547263b04465de3a117d562ccca9ef04f8af0bd8bc82f25ff'
GUARDIAN_SHA = '278a1ef19bfe31736e83068c3881ba600afd73f8d73f0d5d512a4ba5ca3a7e75'
COMPILE = G / 'codex/msar-native-b61p-offline-build-v2/compile-receipt.json'
COMPILE_SHA = '6c71c981eace5df36654d4f399c3f98bccda28b11df2276fabba05e3f8fa28b2'
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
HOSTS = ('strix-3', 'strix-4', 'strix-2', 'strix-1')
OWNED = {'owned.py': 'da659f581e66a7646e03cb014e5328d0544cb66dc5d1ec359245d74a256cd9a7',
    'ownership.py': '8ce2e63d83d0681d2214a6c2ead9f10c3ecfb9ef72dfa029beeb9b75c9257da4'}
FILES = {'parent.py', 'remote-guardian.py', 'records.py', 'baseline.hip.cpp', 'one-shot.hip.cpp',
    'paired-native.hip.cpp', 'proxy-affinity.h', 'build-local.py', 'outer.py', 'library-profile.json'}
IDLE_KEYS = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens', 'num_used_tokens',
    'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')
CHECKS = {'unchanged_four_pid_birth_boot_dropins', 'exact42_stop', 'strict_seven_idle',
    'local_owned_zero', 'remote_owned_zero', 'normal_native_bits_and_timing', 'delayed_native_bits'}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def pin(v): return type(v) is str and re.fullmatch('[0-9a-f]{64}', v)
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def identity(v, boot=None):
    assert type(v) is dict and all(type(v[k]) is int and v[k] > 0 for k in ('pid', 'birth', 'pgid', 'session'))
    assert type(v['boot']) is str and re.fullmatch('[0-9a-f-]{36}', v['boot'])
    if boot is not None: assert v['boot'] == boot
    return {k: v[k] for k in ('pid', 'birth', 'boot')}

def zero(v):
    assert type(v) is dict and v['status'] == 'PASS' and v['remaining_owned_descendants'] == []

def ledger(directory, expected=None, boot=None):
    owners = {p.name.removesuffix('-owner.json') for p in directory.glob('*-owner.json')}
    certs = {p.name.removesuffix('-cleanup.json') for p in directory.glob('*-cleanup.json')}
    assert owners and owners == certs
    if expected is not None: assert owners == set(expected)
    values = {}
    for name in owners:
        owner = read(directory / (name + '-owner.json')); ident = identity(owner, boot)
        assert owner['pid'] == owner['pgid'] == owner['session']
        assert pin(owner['argv_sha256']) and owner['exec_gate'] == 'Command cannot execute before fsynced ownership receipt'
        certificate = read(directory / (name + '-cleanup.json')); zero(certificate)
        assert certificate['leader_reserved_until_cleanup'] is True
        births = read(directory / (name + '-descendants.json'))['births']
        assert type(births) is dict and births.get(str(owner['pid'])) == owner['birth']
        assert all(re.fullmatch('[1-9][0-9]*', k) and type(v) is int and v > 0 for k, v in births.items())
        values[name] = ident
    return values

def lease(v):
    assert v['same_open_description_EX'] is True and v['separate_shared_and_exclusive_opens_blocked'] is True
    assert all(type(v[k]) is int and v[k] > 0 for k in ('inherited_fd', 'device', 'inode'))

def idle(p):
    rows = read(p)['loads']; assert type(rows) is list and rows
    for row in rows:
        assert all(type(row[k]) is int and row[k] == 0 for k in IDLE_KEYS)

def checked(expected_manifest=None):
    assert sha(OPS) == OPS_SHA and sha(COMPILE) == COMPILE_SHA
    assert sha(F / 'parent.py') == PARENT_SHA and sha(F / 'remote-guardian.py') == GUARDIAN_SHA
    cpu=read(COMPILE)
    library=cpu['library_build_profile']
    assert sha(Path(library['library']) / 'lib/libmscclpp.so.0')==library['library_sha256']
    assert sha(library['derivation'])==library['derivation_sha256']
    P = load('native_frozen_parent', F / 'parent.py')
    _, _, _, plan = P.local_plan(argparse.Namespace(label=LABEL, bootstrap_only=False, include_256=False))
    assert plan['phases'] == ['normal','delayed'] and plan['rank_hosts'] == list(HOSTS)
    assert set(plan['binary_paths']) == {'baseline.so','one-shot.so','one-shot-delay.so','paired-native'}
    assert plan['binary_pins'] == cpu['outputs']
    assert plan['native_shapes'] == {'hidden':6144,'rows':[1,2,3,4],'dtypes':['bf16','f32'],'max_payload_bytes':131072}
    external = {str(OPS): OPS_SHA, str(COMPILE): COMPILE_SHA,
        **{str(COMPILE.parent/name):value for name,value in cpu['outputs'].items()},
        str(Path(library['library'])/'lib/libmscclpp.so.0'):library['library_sha256'],
        library['derivation']:library['derivation_sha256'],str(P.SUPPORT):P.SUPPORT_SHA,str(P.HEALTH):P.HEALTH_SHA}
    if expected_manifest is not None:
        m = P.reviewed_manifest(expected_manifest)
        assert set(m['files']) == FILES and m['external_pins'] == external
        assert m['files']['outer.py'] == sha(__file__)
    assert not (G / 'runs' / OUTER_LABEL).exists()
    return P, plan, {'schema': 'GLM53_MSAR_NATIVE_B61P_SUPERVISOR_PLAN_V1', 'status': 'LOCAL_ONLY_PLAN',
        'manifest_sha256': expected_manifest, 'source_sha256': sha(__file__),
        'parent_sha256': PARENT_SHA, 'guardian_sha256': GUARDIAN_SHA, 'external_pins':external,
        'compile_receipt_sha256': COMPILE_SHA, 'ops_sha256': OPS_SHA, 'parent_plan': plan,
        'outer_label': OUTER_LABEL, 'whole_parent_bound_seconds': 3000,
        'lease_owner': 'PINNED_PARENT', 'child_or_lease_opened': False}

def parent_reports(P, plan):
    out = Path(plan['out']); r = read(out / 'parent-result.json')
    assert r['status'] == 'PASS_NATIVE_COMPONENT' and r['failures'] == []
    assert r['cpu_bootstrap_only'] is False and r['gpu_rdma_correctness'] == 'UNASSESSED'
    assert set(r['checks']) == CHECKS and all(type(v) is bool and v for v in r['checks'].values())
    assert r['fd_closed_after_cleanup_attempts'] is True and r['production_service_changed'] is False
    assert read(out / 'source-plan.json') == plan
    before = read(out / 'before.json')
    assert set(before) == set(HOSTS)
    for row in before.values(): P.snapshot_row(row)
    assert read(out / 'after.json') == read(out / 'after-chat.json') == before
    assert read(out / 'normal-before-launch.json') == read(out / 'delayed-before-launch.json') == before
    for name in ('idle-before', 'normal-idle-before', 'delayed-idle-before', 'idle-after', 'idle-after-chat'): idle(out / (name + '.json'))
    choices = read(out / 'production-chat.json')['choices']
    assert len(choices) == 1 and choices[0]['message']['content'] == '42' and choices[0]['finish_reason'] == 'stop'
    leases = [read(out / 'lease-acquired.json'), read(out / 'owned-zero-and-retained-lease.json')['lease']]
    for value in leases: lease(value)
    assert all(value[k] == leases[0][k] for value in leases for k in ('inherited_fd', 'device', 'inode'))
    local = ledger(out / 'owned')
    controller = read(out / 'controller-owner.json'); identity(controller)
    assert controller['source_sha256'] == PARENT_SHA
    aggregate = read(out / 'owned-zero-and-retained-lease.json'); zero(aggregate['aggregate'])
    assert set(aggregate['individual_children']) == set(local) and len(aggregate['individual_children']) == len(local)
    R = load('native_frozen_records', F / 'records.py')
    expected_files = {**plan['binary_pins'], 'remote-guardian.py': GUARDIAN_SHA,
        'records.py': sha(F / 'records.py'), **OWNED}
    assert len(r['results']) == 8 and {(v['lane'],v['host']) for v in r['results']} == {
        (lane,host) for lane in ('normal','delayed') for host in HOSTS}
    evidence = {}
    for lane,rank,host in ((lane,rank,host) for lane in ('normal','delayed') for rank,host in enumerate(HOSTS)):
        key=lane+'-'+host
        e = out / (key + '-evidence'); p = read(e / 'plan.json')
        assert p == read(out / key / 'plan.json')
        assert p['schema'] == 'GLM53_MSAR_REMOTE_NATIVE_V1' and p['rank'] == rank and type(p['rank']) is int
        assert p['lane'] == lane and p['boot'] == before[host]['boot'] and p['seconds'] == 300
        assert p['bootstraps'] == plan['bootstraps'][lane] and p['files'] == expected_files
        assert all(sha(e / n) == value for n, value in p['files'].items())
        remote = read(e / 'remote-result.json'); launcher = read(e / 'launcher-result.json')
        assert remote['status'] == 'COMPLETE_NATIVE_RANK' and type(remote['exit']) is int and remote['exit'] == 0 and remote['failure'] is None
        assert remote['rank'] == rank and remote['lane'] == lane and remote['boot'] == p['boot']
        assert remote['plan_sha256'] == sha(e / 'plan.json')
        assert launcher['status'] == 'CLOSED_NATIVE_GUARDIAN' and type(launcher['exit']) is int and launcher['exit'] == 0 and launcher['failure'] is None
        assert pin(launcher['unknown_output_sha256']); zero(remote['cleanup']); zero(launcher['cleanup'])
        owners = ledger(e, expected={'guardian', 'native'}, boot=p['boot'])
        assert identity(read(e / 'guardian-controller.json'), p['boot']) == owners['guardian']
        identity(read(e / 'launcher-controller.json'), p['boot'])
        summary = R.complete(remote['records'], rank, lane=='delayed')
        saved = [json.loads(line) for line in (e / 'numeric.jsonl').read_text().splitlines()]
        numeric = []
        for row in saved:
            if row.get('phase') in ('environment','native_bits','timing','affinity','completed'):
                numeric.append(R.validate(row,rank,lane=='delayed'))
            else:
                assert set(row) == {'kind', 'bytes', 'sha256'} and row['kind'] == 'filtered_unknown'
                assert type(row['bytes']) is int and row['bytes'] >= 0 and pin(row['sha256'])
        assert numeric == remote['records']  # every typed row must survive transport
        entry = next(v for v in r['results'] if v['host'] == host and v['lane']==lane)
        assert entry['summary'] == summary
        assert entry['remote_result_sha256'] == sha(e / 'remote-result.json')
        evidence[key] = {'boot': p['boot'], 'remote_result_sha256': sha(e / 'remote-result.json'),
            'launcher_result_sha256': sha(e / 'launcher-result.json'), 'owner_identities': owners,'summary':summary}
    assert r['model_quality'] == r['physical_roofline'] == 'UNASSESSED'
    return {'parent_result_sha256': sha(out / 'parent-result.json'), 'local_children': len(local),
        'eight_remote_reports': evidence, 'scope': 'ISOLATED_NATIVE_BITS_AND_TIMING_NOT_MODEL_OR_PHYSICAL_ROOFLINE'}

def run(expected_manifest):
    assert expected_manifest is not None, 'EXPLICIT_MANIFEST_PIN_REQUIRED'
    P, plan, source = checked(expected_manifest)
    assert os.getpid() == os.getpgrp() == os.getsid(0), 'DEDICATED_OUTER_PROCESS_REQUIRED'
    assert sha(sys.executable) == sha(PYTHON)
    ops = load('native_pinned_ops', OPS); op = None; failures = []; proof = None; closure = None
    try:
        op = ops.Ops(OUTER_LABEL, exclusive=False)
        ops.S.durable(op.out / 'source-plan.json', source)
        op.run([PYTHON, '-B', str(F / 'parent.py'), '--label', LABEL, '--manifest-sha256',expected_manifest,'--run'],
            'native-parent', seconds=3000, record=False)
        proof = parent_reports(P, plan)
    except BaseException as error:
        failures.append({'type': type(error).__name__, 'sha256': hashlib.sha256(str(error).encode()).hexdigest()})
    finally:
        if op is not None:
            try:
                op.close(); zero(read(op.out / 'owned-zero.json')['cleanup'])
                assert read(op.out / 'owned-zero.json')['lease'] is None
                owners = ledger(op.owned, expected={'001-native-parent'})
                for row in owners.values():
                    current = ops.O.process(row['pid'])
                    assert current is None or identity(current) != row
                assert sha(__file__) == source['source_sha256'] and sha(OPS) == OPS_SHA
                assert sha(F / 'manifest.json') == expected_manifest
                assert all(sha(F / n) == value for n, value in read(F / 'manifest.json')['files'].items())
                closure = {'aggregate_sha256': sha(op.out / 'owned-zero.json'), 'owner_identities': owners}
            except BaseException as error:
                failures.append({'phase': 'outer-cleanup', 'type': type(error).__name__,
                    'sha256': hashlib.sha256(str(error).encode()).hexdigest()})
            result = {'schema': 'GLM53_MSAR_NATIVE_B61P_SUPERVISOR_RESULT_V1',
                'status': 'COMPLETE_NATIVE_COMPONENT_SUPERVISED' if not failures and proof and closure else 'FAILED_NATIVE_COMPONENT_SUPERVISED',
                'failures': failures, 'parent_reports': proof, 'local_owned_closure': closure,
                'source_sha256': sha(__file__), 'manifest_sha256': expected_manifest,
                'lease_owner_policy': 'PINNED_PARENT', 'parent_actual_EX_attested': proof is not None,
                'remote_closure_scope': 'EIGHT_COMPLETE_REMOTE_REPORTS' if proof else 'UNPROVEN',
                'native_component_bits': 'PASS' if proof else 'UNASSESSED', 'model_quality':'UNASSESSED',
                'physical_roofline':'UNASSESSED','on_wire_traffic_class':'UNASSESSED','initiating_original_cause':'UNASSIGNED'}
            ops.S.durable(op.out / 'result.json', result)
            print(json.dumps(result, sort_keys=True))
    return int(bool(failures) or proof is None or closure is None)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run', action='store_true')
    p.add_argument('--manifest-sha256'); args = p.parse_args()
    if args.run: raise SystemExit(run(args.manifest_sha256))
    print(json.dumps(checked(args.manifest_sha256)[2], sort_keys=True, indent=2))
