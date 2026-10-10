#!/usr/bin/env python3
"""Focused local composite gate checks; old saved failure remains untouched."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

sys.dont_write_bytecode = True


def load(path):
    spec = importlib.util.spec_from_file_location('composite_cpu', path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def put(path, value):
    path.write_text(json.dumps(value)); path.chmod(0o600)


def checks(source):
    m = load(source)
    old = m.G / 'runs/codex-rank0-approved-continuation-v4-20261010T1255Z'
    holder_path = m.G / 'runs/codex-rank0-lease-continuation-v4-20261010T1255Z/result.json'
    holder = m.read(holder_path); root = Path(tempfile.mkdtemp(prefix='glm53-composite-gate-cpu-'))
    before = m.read(old / 'before.json'); prepared = json.loads(json.dumps(before))
    prepared['strix-3']['boot'] = 'f1bbcbaa-c62c-43bd-980d-318f404bc8fb'
    final = json.loads(json.dumps(prepared))
    for row in final.values(): row['active_state'] = 'active'; row['main'] = {'CPU_fixture': True}
    raw_source = (old / 'source.py').read_bytes(); (root / 'source.py').write_bytes(raw_source)
    for name, value in {'before-authorized-reboot.json': before, 'prepared.json': prepared, 'final.json': final,
            'restore-orchestration-source.py': (m.G / 'codex/root-post-reboot-restore-v2.py').read_text(),
            'cleanup.json': m.read(old / 'cleanup.json')}.items(): put(root / name, value)
    result = {'status': 'PASS_POST_REBOOT_PRODUCTION_RESTORE', 'failure': None,
        'controller_source_sha256': m.REBOOT_SOURCE, 'restore_orchestration_source_sha256': m.RESTORE_SOURCE,
        'actual_reboots_this_run': 0, 'authorized_reboot_attempt': str(old),
        'authorized_reboot_result_sha256': m.sha(old / 'result.json'), 'authorized_reboot_before_sha256': m.sha(old / 'before.json'),
        'lock_closed_after_cleanup': True, 'checks': {k: True for k in ('one_new_rank0_and_stable_peers', 'ready',
            'exact42_stop', 'strict_seven_integer_zero_idle', 'configuration_boot_and_GPU_client_scope', 'source_unchanged', 'owned_closure')}}
    result_path = root / 'restore-result.json'; put(result_path, result)
    args = SimpleNamespace(recovery_controller_sha256=m.REBOOT_SOURCE)
    original = {str(p): m.sha(p) for p in (old / 'result.json', old / 'before.json', holder_path)}

    def gate(value=result, holder_value=holder):
        pins = {}
        def bound(path, expected=None):
            raw = m.stable(path); pin = m.digest(raw)
            if expected is not None: m.need(pin == expected, 'TEST_BOUND_PIN')
            pins[str(path)] = pin; return json.loads(raw)
        return m.composite_recovery(args, result_path, holder_path, value, holder_value, bound, pins)

    proof = gate()
    assert proof['historical_reboot_status'] == 'FAIL_SINGLE_RANK0_REBOOT_RECOVERY'
    assert proof['historical_holder_status'] == 'HOLDER_ERROR'
    assert proof['recovery_kind'] == 'COMPLETED_RESTORE_AFTER_FAILED_AUTHORIZED_REBOOT'
    refused = []
    def refusal(label, fn):
        try: fn()
        except (ValueError, KeyError): refused.append(label); return
        raise AssertionError('Expected composite refusal: ' + label)

    refusal('restore-not-PASS', lambda: gate(dict(result, status='FAIL_POST_REBOOT_PRODUCTION_RESTORE')))
    wrong = dict(result, checks=dict(result['checks'], ready=False))
    refusal('missing-readiness', lambda: gate(wrong))
    refusal('extra-reboot', lambda: gate(dict(result, actual_reboots_this_run=1)))
    refusal('root-FD-not-closed', lambda: gate(dict(result, lock_closed_after_cleanup=False)))
    refusal('old-holder-relabelled-PASS', lambda: gate(holder_value=dict(holder, status='APPROVED_CONTROLLER_COMPLETED')))
    changed = json.loads(json.dumps(final)); changed['strix-1']['boot'] = final['strix-3']['boot']
    put(root / 'final.json', changed); refusal('peer-boot-changed', gate); put(root / 'final.json', final)
    put(root / 'restore-orchestration-source.py', 'wrong JSON source string')
    refusal('JSON-source-string-mismatch', gate)
    put(root / 'restore-orchestration-source.py', (m.G / 'codex/root-post-reboot-restore-v2.py').read_text())
    changed = m.read(root / 'cleanup.json'); changed['remote_errors'] = [{'CPU_fixture': True}]
    put(root / 'cleanup.json', changed); refusal('remote-closure-missing', gate)
    assert {p: m.sha(p) for p in original} == original
    return {'schema': 'GLM53_B4_COMPOSITE_RECOVERY_CPU_V1', 'status': 'PASS', 'source_sha256': m.sha(source),
        'test_sha256': m.sha(__file__), 'restore_helper_sha256': m.RESTORE_SOURCE, 'controller_sha256': m.REBOOT_SOURCE,
        'positive_scope': 'Synthetic completed restore with actual readonly old failed-reboot/holder bindings',
        'refusals': refused, 'old_saved_failure_hashes_unchanged': original,
        'Owned_or_bundle_or_numerical_policy_changed': False, 'lease_child_fleet_HTTP_GPU_or_service_calls': False,
        'actual_restore_or_numerical_PASS_claim': False, 'temporary_artifacts': str(root)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path(__file__).with_name('glm53-serial-prefix-v4-supervisor.py'))
    args = p.parse_args(); print(json.dumps(checks(args.source.absolute()), sort_keys=True, indent=2))
