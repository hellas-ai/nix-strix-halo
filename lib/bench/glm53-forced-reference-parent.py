#!/usr/bin/env python3
"""Root-owned health snapshots around the immutable forced-DECODE reference.

The frozen reference driver owns launch and restoration. This outer parent additionally
preserves benign runtime drop-ins and attempts every host's final snapshot.
"""
import argparse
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
BASE_PARENT_SHA = '014711f4f5892144edf9e0791788ac8cf472850f43e4b21c5c53c3e99d4a07b8'
BUNDLES = {'forced-reference': 'f2ab4b1c3d4d09686a0d72bcebe55932b3295a7f3879f79455f9c06f29720165'}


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


def output_paths(variant, label=None):
    label = 'codex-forced-reference-v1' if label is None else label
    if re.fullmatch(r'codex-[a-z0-9][a-z0-9_-]{0,63}', label) is None:
        raise ValueError('Output label must be a bounded codex- name using lowercase letters, digits, underscores and hyphens')
    out = G / 'runs' / label
    checks = G / 'runs' / (label + '-root-checks')
    for path in (out, checks):
        # Dangling symlinks reserve names too. Never reuse either archive.
        if os.path.lexists(path):
            raise FileExistsError('Output/checks name already exists: ' + path.name)
    return out, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', help='Fresh codex- output label; the checks directory gets a -root-checks suffix')
    args = parser.parse_args()
    args.variant = 'forced-reference'
    output_paths(args.variant, args.label)
    bundle = G / 'codex/forced-reference-arm-v1'
    verify(SAFE, 'manifest.json', SAFE_MANIFEST_SHA)
    verify(bundle, 'bundle.json', BUNDLES[args.variant])
    safe = load(SAFE / 'parent-arm.py', 'root_snapshot_helpers')
    driver = load(bundle / 'src/lib/bench/glm53-forced-reference-arm.py', 'frozen_reference_driver')
    with (G / 'cluster.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Repeat the namespace preflight under the actual cluster lease,
        # before snapshot helpers or the frozen driver can contact a node.
        out, checks = output_paths(args.variant, args.label)
        checks.mkdir()
        safe.atom(checks / 'source.json', {'parent_sha256': sha(Path(__file__)),
            'base_parent_sha256': BASE_PARENT_SHA, 'output_label': out.name, 'variant': args.variant,
            'safe_manifest_sha256': SAFE_MANIFEST_SHA, 'reference_bundle_sha256': BUNDLES[args.variant]})
        safe.idle(checks / 'idle-before.json')
        before, errors = snapshots(safe, checks, 'before')
        assert not errors and len(before) == 4, 'Initial production snapshots incomplete'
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
            cleanup = [json.loads(p.read_text()) for p in checks.glob('*.cleanup.json')]
            zero = bool(cleanup) and all(c['status'] == 'PASS' and
                c['remaining_owned_descendants'] == [] for c in cleanup)
            verify(SAFE, 'manifest.json', SAFE_MANIFEST_SHA)
            verify(bundle, 'bundle.json', BUNDLES[args.variant])
            safe.atom(checks / 'result.json', {'same_four_boots_and_benign_dropins': preserved,
                'final_active_99_absent': len(after) == 4, 'strict_idle': idle,
                'extra_owned_cleanup_zero': zero, 'failures': errors,
                'numeric_driver_exit': result, 'scope': 'Additional production checks; no numerical PASS'})
            if errors or not (preserved and idle and zero):
                result = 1
        return result


if __name__ == '__main__':
    raise SystemExit(main())
