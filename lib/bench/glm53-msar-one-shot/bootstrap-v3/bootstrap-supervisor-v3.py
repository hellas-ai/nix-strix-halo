#!/usr/bin/env python3
"""Local-only plan by default; root --run supervises the pinned CPU bootstrap parent."""
import argparse, hashlib, importlib.util, json, os, re, sys
from pathlib import Path
sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
F = G / 'codex/msar-tcp-bootstrap-arm-v3'
LABEL = 'codex-msar-tcp-bootstrap-v3'
OUTER_LABEL = LABEL + '-supervisor'
OPS = G / 'codex/glm53-startup-ops-v1.py'
OPS_SHA = 'dac6077f8197146cc8562ab750f6795d335f0fafaff7056fa96b0a3ae77a32a0'
PARENT_SHA = 'afc8dc903368abfdeb319bf1515b3dcd3e35d58be9770f416391806c1a489b94'
GUARDIAN_SHA = 'c02f9b4934152abdf4a6fc07044653cb47c500df0e6d902778fc3b2c09691e58'
COMPILE = G / 'codex/msar-tcp-bootstrap-patched-offline-build-v1/compile-receipt.json'
COMPILE_SHA = '51fe17d867ee5362784425a1b7e87e07cbf07465e95b52a785f3767f42e38310'
EXE = COMPILE.parent / 'tcp-bootstrap'
EXE_SHA = '405bef435aa21a85f633e7653fb563aa8a021eed8f3121828f9dda7763f809b8'
PYTHON = '/nix/store/d64q19q1xjdwfhqx6czvrjgrhq0n3lcc-python3-3.14.7/bin/python3'
HOSTS = ('strix-3', 'strix-4', 'strix-2', 'strix-1')
OWNED = {'owned.py': 'da659f581e66a7646e03cb014e5328d0544cb66dc5d1ec359245d74a256cd9a7',
    'ownership.py': '8ce2e63d83d0681d2214a6c2ead9f10c3ecfb9ef72dfa029beeb9b75c9257da4'}
FILES = {'bootstrap-parent-v3.py', 'remote-guardian.py', 'records.py', 'bootstrap-records.py', 'tcp-bootstrap.cpp',
    'build-bootstrap-local.py', 'baseline.hip.cpp', 'one-shot.hip.cpp', 'paired-native.hip.cpp',
    'build-local.py', 'bootstrap-supervisor-v3.py', 'library-profile.json'}
IDLE_KEYS = ('num_running_reqs', 'num_waiting_reqs', 'num_waiting_uncached_tokens', 'num_used_tokens',
    'num_total_tokens', 'num_active_tokens', 'num_prealloc_ready_tokens')
CHECKS = {'unchanged_four_pid_birth_boot_dropins', 'exact42_stop', 'strict_seven_idle',
    'local_owned_zero', 'remote_owned_zero', 'cpu_bootstrap_payloads_and_phases'}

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
    assert sha(OPS) == OPS_SHA and sha(COMPILE) == COMPILE_SHA and sha(EXE) == EXE_SHA
    if expected_manifest is not None: assert pin(expected_manifest) and sha(F / 'manifest.json') == expected_manifest
    m = read(F / 'manifest.json')
    assert m['schema'] == 'GLM53_MSAR_TCP_BOOTSTRAP_FROZEN_V3' and set(m['files']) == FILES
    assert {str(p.relative_to(F)) for p in F.rglob('*') if p.is_file()} == FILES | {'manifest.json'}
    assert all(sha(F / n) == value for n, value in m['files'].items())
    assert sha(__file__) == m['files']['bootstrap-supervisor-v3.py']
    assert m['files']['bootstrap-parent-v3.py'] == PARENT_SHA and m['files']['remote-guardian.py'] == GUARDIAN_SHA
    cpu=read(COMPILE)
    library=cpu['library_build_profile']
    assert sha(cpu['library'])==cpu['library_sha256']
    assert sha(library['derivation'])==library['derivation_sha256']
    assert m['external_pins'] == {str(OPS): OPS_SHA, str(COMPILE): COMPILE_SHA, str(EXE): EXE_SHA,
        cpu['library']:cpu['library_sha256'],library['derivation']:library['derivation_sha256']}
    P = load('bootstrap_frozen_parent', F / 'bootstrap-parent-v3.py')
    _, _, _, plan = P.local_plan(argparse.Namespace(label=LABEL, bootstrap_only=True, include_256=False))
    assert plan['phases'] == ['bootstrap'] and plan['rank_hosts'] == list(HOSTS)
    assert set(plan['binary_paths']) == {'tcp-bootstrap'} and plan['binary_pins']['tcp-bootstrap'] == EXE_SHA
    assert plan['bootstraps'] == {'bootstrap': ['cx5fabric0:192.168.25.103:58621', 'cx5fabric0:192.168.25.103:58622']}
    assert not (G / 'runs' / OUTER_LABEL).exists()
    return P, plan, {'schema': 'GLM53_MSAR_TCP_BOOTSTRAP_SUPERVISOR_PLAN_V3', 'status': 'LOCAL_ONLY_PLAN',
        'manifest_sha256': sha(F / 'manifest.json'), 'source_sha256': sha(__file__),
        'parent_sha256': PARENT_SHA, 'guardian_sha256': GUARDIAN_SHA, 'executable_sha256': EXE_SHA,
        'compile_receipt_sha256': COMPILE_SHA, 'ops_sha256': OPS_SHA, 'parent_plan': plan,
        'outer_label': OUTER_LABEL, 'whole_parent_bound_seconds': 3000,
        'lease_owner': 'PINNED_PARENT', 'child_or_lease_opened': False}

def parent_reports(P, plan):
    out = Path(plan['out']); r = read(out / 'parent-result.json')
    assert r['status'] == 'PASS_CPU_BOOTSTRAP_COMPONENT' and r['failures'] == []
    assert r['cpu_bootstrap_only'] is True and r['gpu_rdma_correctness'] == 'UNASSESSED'
    assert set(r['checks']) == CHECKS and all(type(v) is bool and v for v in r['checks'].values())
    assert r['fd_closed_after_cleanup_attempts'] is True and r['production_service_changed'] is False
    assert read(out / 'source-plan.json') == plan
    before = read(out / 'before.json')
    assert set(before) == set(HOSTS)
    for row in before.values(): P.snapshot_row(row)
    assert read(out / 'after.json') == read(out / 'after-chat.json') == before
    assert read(out / 'bootstrap-before-launch.json') == before
    for name in ('idle-before', 'bootstrap-idle-before', 'idle-after', 'idle-after-chat'): idle(out / (name + '.json'))
    choices = read(out / 'production-chat.json')['choices']
    assert len(choices) == 1 and choices[0]['message']['content'] == '42' and choices[0]['finish_reason'] == 'stop'
    leases = [read(out / 'lease-acquired.json'), read(out / 'owned-zero-and-retained-lease.json')['lease']]
    for value in leases: lease(value)
    assert all(value[k] == leases[0][k] for value in leases for k in ('inherited_fd', 'device', 'inode'))
    listener = read(out / 'listener-precheck.json')
    assert set(listener) == {'host', 'source_sha256', 'observation', 'lease'} and listener['host'] == 'strix-3'
    assert listener['source_sha256'] == hashlib.sha256(P.LISTENER_PRECHECK.encode()).hexdigest()
    P.require_listener_clear(listener['observation']); lease(listener['lease'])
    assert all(listener['lease'][k] == leases[0][k] for k in ('inherited_fd', 'device', 'inode'))
    local = ledger(out / 'owned')
    controller = read(out / 'controller-owner.json'); identity(controller)
    assert controller['source_sha256'] == PARENT_SHA
    aggregate = read(out / 'owned-zero-and-retained-lease.json'); zero(aggregate['aggregate'])
    assert set(aggregate['individual_children']) == set(local) and len(aggregate['individual_children']) == len(local)
    R = load('bootstrap_frozen_records', F / 'bootstrap-records.py')
    expected_files = {'tcp-bootstrap': EXE_SHA, 'remote-guardian.py': GUARDIAN_SHA,
        'bootstrap-records.py': sha(F / 'bootstrap-records.py'), **OWNED}
    assert len(r['results']) == 4 and {v['host'] for v in r['results']} == set(HOSTS)
    evidence = {}
    for rank, host in enumerate(HOSTS):
        e = out / ('bootstrap-' + host + '-evidence'); p = read(e / 'plan.json')
        assert p == read(out / ('bootstrap-' + host) / 'plan.json')
        assert p['schema'] == 'GLM53_MSAR_REMOTE_NATIVE_V1' and p['rank'] == rank and type(p['rank']) is int
        assert p['lane'] == 'bootstrap' and p['boot'] == before[host]['boot'] and p['seconds'] == 300
        assert p['bootstraps'] == plan['bootstraps']['bootstrap'] and p['files'] == expected_files
        assert all(sha(e / n) == value for n, value in p['files'].items())
        remote = read(e / 'remote-result.json'); launcher = read(e / 'launcher-result.json')
        assert remote['status'] == 'COMPLETE_NATIVE_RANK' and type(remote['exit']) is int and remote['exit'] == 0 and remote['failure'] is None
        assert remote['rank'] == rank and remote['lane'] == 'bootstrap' and remote['boot'] == p['boot']
        assert remote['plan_sha256'] == sha(e / 'plan.json')
        assert launcher['status'] == 'CLOSED_NATIVE_GUARDIAN' and type(launcher['exit']) is int and launcher['exit'] == 0 and launcher['failure'] is None
        assert pin(launcher['unknown_output_sha256']); zero(remote['cleanup']); zero(launcher['cleanup'])
        owners = ledger(e, expected={'guardian', 'native'}, boot=p['boot'])
        assert identity(read(e / 'guardian-controller.json'), p['boot']) == owners['guardian']
        identity(read(e / 'launcher-controller.json'), p['boot'])
        summary = R.complete(remote['records'], rank)
        saved = [json.loads(line) for line in (e / 'numeric.jsonl').read_text().splitlines()]
        numeric = []
        for row in saved:
            if row.get('event') in ('step', 'poll', 'so_error', 'retry'): numeric.append(row)
            else:
                assert set(row) == {'kind', 'bytes', 'sha256'} and row['kind'] == 'filtered_unknown'
                assert type(row['bytes']) is int and row['bytes'] >= 0 and pin(row['sha256'])
        assert numeric == remote['records']  # every typed row must survive transport
        entry = next(v for v in r['results'] if v['host'] == host)
        assert entry['lane'] == 'bootstrap' and entry['summary'] == summary
        assert entry['remote_result_sha256'] == sha(e / 'remote-result.json')
        evidence[host] = {'boot': p['boot'], 'remote_result_sha256': sha(e / 'remote-result.json'),
            'launcher_result_sha256': sha(e / 'launcher-result.json'), 'owner_identities': owners}
    assert r['model_quality'] == r['physical_roofline'] == 'UNASSESSED'
    return {'parent_result_sha256': sha(out / 'parent-result.json'), 'local_children': len(local),
        'four_remote_reports': evidence, 'scope': 'CPU_TCP_ONLY_NO_GPU_RDMA_NUMERICAL_QUALIFICATION'}

def run(expected_manifest):
    assert expected_manifest is not None, 'EXPLICIT_MANIFEST_PIN_REQUIRED'
    P, plan, source = checked(expected_manifest)
    assert os.getpid() == os.getpgrp() == os.getsid(0), 'DEDICATED_OUTER_PROCESS_REQUIRED'
    assert sha(sys.executable) == sha(PYTHON)
    ops = load('bootstrap_pinned_ops', OPS); op = None; failures = []; proof = None; closure = None
    try:
        op = ops.Ops(OUTER_LABEL, exclusive=False)
        ops.S.durable(op.out / 'source-plan.json', source)
        op.run([PYTHON, '-B', str(F / 'bootstrap-parent-v3.py'), '--bootstrap-only', '--label', LABEL, '--run'],
            'bootstrap-parent', seconds=3000, record=False)
        proof = parent_reports(P, plan)
    except BaseException as error:
        failures.append({'type': type(error).__name__, 'sha256': hashlib.sha256(str(error).encode()).hexdigest()})
    finally:
        if op is not None:
            try:
                op.close(); zero(read(op.out / 'owned-zero.json')['cleanup'])
                assert read(op.out / 'owned-zero.json')['lease'] is None
                owners = ledger(op.owned, expected={'001-bootstrap-parent'})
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
            result = {'schema': 'GLM53_MSAR_TCP_BOOTSTRAP_SUPERVISOR_RESULT_V3',
                'status': 'PASS_CPU_BOOTSTRAP_SUPERVISED' if not failures and proof and closure else 'FAILED_CPU_BOOTSTRAP_SUPERVISED',
                'failures': failures, 'parent_reports': proof, 'local_owned_closure': closure,
                'source_sha256': sha(__file__), 'manifest_sha256': expected_manifest,
                'lease_owner_policy': 'PINNED_PARENT', 'parent_actual_EX_attested': proof is not None,
                'remote_closure_scope': 'FOUR_COMPLETE_REMOTE_REPORTS' if proof else 'UNPROVEN', 'gpu_rdma_correctness': 'UNASSESSED', 'initiating_original_cause': 'UNASSIGNED'}
            ops.S.durable(op.out / 'result.json', result)
            print(json.dumps(result, sort_keys=True))
    return int(bool(failures) or proof is None or closure is None)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run', action='store_true')
    p.add_argument('--manifest-sha256'); args = p.parse_args()
    if args.run: raise SystemExit(run(args.manifest_sha256))
    print(json.dumps(checked(args.manifest_sha256)[2], sort_keys=True, indent=2))
