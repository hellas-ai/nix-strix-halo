#!/usr/bin/env python3
"""Prospective typed preflight around frozen duplicate-DECODE control v2.

The frozen reference driver owns launch and restoration. This outer parent additionally
preserves benign runtime drop-ins and attempts every host's final snapshot.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
from types import SimpleNamespace

G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
SAFE = G / 'prefill/codex/safe-gate-fixture-v3'
SAFE_MANIFEST_SHA = '436ab874c9bb2bb7f436fd51d0d3e372759bc3396357fc21e30e2bfcad5b2fb0'
BASE_PARENT_SHA = 'd9288a31e473afd3c958113c72ecd62cf0a73dab98b1bd6e3253c3e41672a55f'
BUNDLE_SHA = 'aafd88434015ab17d9d640f21abdb83f62c6a14eecb305330ef24e0c09dcc1f8'
RECEIPT = 'duplicate-decode-receipt.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(path, manifest_name, expected):
    assert sha(path / manifest_name) == expected
    manifest = json.loads((path / manifest_name).read_text())
    for name, digest in manifest['files'].items():
        assert sha(path / name) == digest, name


def snapshots(safe, out, label):
    values, failures = {}, []
    for host in safe.HOSTS:
        try:
            argv = [*safe.SSH, host, shlex.join(['sudo', '-n', safe.PYTHON, '-c', safe.SNAPSHOT])]
            rows = safe.run(argv, out / f'{label}-{host}.log', 12, record_mode='snapshot')
            assert len(rows) == 1
            values[host] = rows[0]
        except Exception as error:
            failures.append({'host': host, 'error_type': type(error).__name__})
    safe.atom(out / f'{label}.json', {'nodes': values, 'failures': failures})
    return values, failures


def output_paths(label=None):
    label = 'codex-duplicate-decode-control-v2' if label is None else label
    if re.fullmatch(r'codex-[a-z0-9][a-z0-9_-]{0,63}', label) is None:
        raise ValueError('Output label must be a bounded codex- name using lowercase letters, digits, underscores and hyphens')
    out = G / 'runs' / label
    checks = G / 'runs' / (label + '-root-checks')
    for path in (out, checks):
        # Dangling symlinks reserve names too. Never reuse either archive.
        if os.path.lexists(path):
            raise FileExistsError('Output/checks name already exists: ' + path.name)
    return out, checks


@contextmanager
def exclusive_lease(lock_fd, driver, bundle):
    # Own only the newly opened/duplicated descriptor. An inherited caller's
    # open description stays locked after this wrapper returns.
    lease = ((G / 'cluster.lock').open('a') if lock_fd is None
             else os.fdopen(os.dup(lock_fd), 'a'))
    with lease:
        if lock_fd is None:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        q = driver.modules(bundle)[0]
        driver.require_exclusive_lease(q, lease.fileno(), G / 'cluster.lock')
        yield lease


def control_receipt(out, code):
    """Admit only complete restored controls, binding every sealed run file."""
    path = out / RECEIPT
    receipt = json.loads(path.read_bytes())
    assert receipt['bundle_sha256'] == BUNDLE_SHA
    assert receipt['restored'] is True
    status = receipt['status']
    assert status in ('PASS_DECODE_SELF_CONTROL', 'INCONCLUSIVE_CONTROL')
    assert type(code) is int and code == (0 if status == 'PASS_DECODE_SELF_CONTROL' else 1)
    for name in ('sampling_distribution_tested', 'thresholds_widened',
                 'normal_unforced_hook_preservation_assessed', 'candidate_quality_tested', 'extend_recollected'):
        assert receipt[name] is False
    inventory = receipt['files']
    required = {'forced-coverage.json', 'decode-control.json',
        'plain-arm/configuration.json', 'plain-arm/configuration-after.json',
        'plain-arm/reset-A.json', 'plain-arm/reset-B.json',
        *(f'plain/{pass_name}/{kind}.json' for pass_name in ('A', 'B') for kind in ('scores', 'full'))}
    assert isinstance(inventory, dict) and required <= inventory.keys()
    assert {str(p.relative_to(out)) for p in out.rglob('*') if p.is_file() and p != path} == set(inventory)
    for name, digest in inventory.items():
        relative = Path(name)
        assert not relative.is_absolute() and relative.parts and '..' not in relative.parts
        item = out / relative
        assert not item.is_symlink() and item.resolve().is_relative_to(out.resolve())
        assert isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest)
        assert sha(item) == digest
    assessment = json.loads((out / 'decode-control.json').read_bytes())
    assert assessment['status'] == status
    assert assessment['normal_unforced_hook_preservation_assessed'] is False
    assert assessment['sampling_distribution_tested'] is False and assessment['candidate_quality_tested'] is False
    initial = json.loads((out / 'plain-arm/configuration.json').read_bytes())
    final = json.loads((out / 'plain-arm/configuration-after.json').read_bytes())
    assert len(initial['nodes']) == 4 and final['nodes'] == initial['nodes']
    return {'valid_completed_control': True, 'status': status, 'restored': True,
            'receipt_sha256': sha(path), 'bundle_sha256': BUNDLE_SHA,
            'sealed_files_verified': len(inventory), 'sampled_law_pass': False,
            'normal_unforced_hook_preservation_assessed': False}


def cleanup_zero(checks):
    owners = {p.name.removesuffix('.owner.json') for p in checks.glob('*.owner.json')}
    receipts = {p.name.removesuffix('.cleanup.json'): p for p in checks.glob('*.cleanup.json')}
    if not owners or owners != receipts.keys(): return False
    return all((row := json.loads(path.read_text()))['status'] == 'PASS'
               and row['remaining_owned_descendants'] == [] for path in receipts.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', help='Fresh codex- output label; the checks directory gets a -root-checks suffix')
    parser.add_argument('--lock-fd', type=int, help='Optional already EX-locked cluster descriptor; never upgraded from SH or unlocked')
    args = parser.parse_args()
    output_paths(args.label)
    bundle = G / 'codex/forced-reference-arm-v2'
    verify(SAFE, 'manifest.json', SAFE_MANIFEST_SHA)
    verify(bundle, 'bundle.json', BUNDLE_SHA)
    safe = load(SAFE / 'parent-arm.py', 'root_snapshot_helpers')
    driver = load(bundle / 'src/lib/bench/glm53-forced-reference-arm-v2.py', 'frozen_duplicate_driver')
    parent_sha = sha(Path(__file__))
    with exclusive_lease(args.lock_fd, driver, bundle) as lease:
        # Repeat the namespace preflight under the actual cluster lease,
        # before snapshot helpers or the frozen driver can contact a node.
        out, checks = output_paths(args.label)
        checks.mkdir()
        safe.atom(checks / 'source.json', {'parent_sha256': parent_sha,
            'base_parent_sha256': BASE_PARENT_SHA, 'output_label': out.name,
            'lease_mode': 'self-acquired-exclusive' if args.lock_fd is None else 'inherited-exclusive',
            'safe_manifest_sha256': SAFE_MANIFEST_SHA, 'duplicate_bundle_sha256': BUNDLE_SHA})
        preflight_phase = 'strict-idle-before'
        try:
            safe.idle(checks / 'idle-before.json')
            preflight_phase = 'all-four-initial-snapshots'
            before, errors = snapshots(safe, checks, 'before')
            assert not errors and len(before) == 4, 'Initial production snapshots incomplete'
        except Exception as error:
            # No driver launch or model mutation has been attempted. Preserve
            # this consumed namespace with a typed result; never persist an
            # exception message, traceback, endpoint or environment dump.
            safe.atom(checks / 'result.json', {
                'status': 'FAIL_PREFLIGHT', 'phase': preflight_phase,
                'error_type': type(error).__name__, 'driver_started': False,
                'launch_attempted': False, 'outer_qualified': False,
                'qualified_control_status': None, 'inner_driver_exit': None,
                'wrapper_exit': 1, 'production_health_assessed': False,
                'restoration_assessed': False, 'sampled_law_pass': False,
                'parent_sha256': parent_sha, 'duplicate_bundle_sha256': BUNDLE_SHA})
            return 1
        result = 1
        try:
            result = driver.live(SimpleNamespace(bundle=bundle, out=out,
                lock_fd=lease.fileno(), url='http://strix-3:31041'))
        finally:
            after, errors = snapshots(safe, checks, 'after')
            preserved = len(after) == 4 and all(
                after[h]['boot'] == before[h]['boot'] and
                after[h]['dropins'] == before[h]['dropins'] for h in after)
            idle = False
            try:
                safe.wait_idle(checks / 'idle-after.json')
                idle = True
            except Exception as error:
                errors.append({'phase': 'idle-after', 'error_type': type(error).__name__})
            zero = False
            try:
                zero = cleanup_zero(checks)
            except Exception as error:
                errors.append({'phase': 'extra-owned-cleanup', 'error_type': type(error).__name__})
            verify(SAFE, 'manifest.json', SAFE_MANIFEST_SHA)
            verify(bundle, 'bundle.json', BUNDLE_SHA)
            assert sha(Path(__file__)) == parent_sha, 'Outer source changed during control'
            numeric = {'valid_completed_control': False, 'sampled_law_pass': False}
            try:
                numeric = control_receipt(out, result)
            except Exception as error:
                errors.append({'phase': 'inner-receipt', 'error_type': type(error).__name__})
            inner_exit = result
            outer_valid = not errors and preserved and idle and zero and numeric['valid_completed_control']
            if not outer_valid: result = 1
            safe.atom(checks / 'result.json', {'same_four_boots_and_benign_dropins': preserved,
                'final_active_99_absent': len(after) == 4, 'strict_idle': idle,
                'extra_owned_cleanup_zero': zero, 'failures': errors,
                'inner_driver_exit': inner_exit, 'wrapper_exit': result,
                'outer_qualified': outer_valid,
                'qualified_control_status': numeric.get('status') if outer_valid else None,
                'numeric_receipt': numeric,
                'scope': 'Additional production checks and sealed control receipt; no sampled-law or candidate-quality PASS'})
        return result


if __name__ == '__main__':
    raise SystemExit(main())
