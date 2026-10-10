#!/usr/bin/env python3
"""Exact local B4 -> B5 iterator-fix derivative; root --freeze writes fresh files."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shlex

G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE = G / 'codex/serial-prefix-control-arm-v4'
BASE_SHA = '14409b4f95a1c864363da0081182119012c1f7ee422034e3fd616a9a5483ef70'
OUT = G / 'codex/serial-prefix-control-arm-v5'
OLD = "str(next(sorted(self.out.glob('configuration-stage-*.json'), reverse=True)))"
NEW = "str(next(iter(sorted(self.out.glob('configuration-stage-*.json'), reverse=True))))"


def need(value, code):
    if not value: raise ValueError(code)


def digest(raw): return hashlib.sha256(raw).hexdigest()
def encoded(value): return (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()


def prepare(freeze=False):
    raw = (BASE / 'manifest.json').read_bytes(); need(digest(raw) == BASE_SHA, 'B4_MANIFEST_PIN')
    manifest = json.loads(raw); paths = list(BASE.rglob('*'))
    need(len(manifest['files']) == 53 and all(not p.is_symlink() for p in paths)
        and {str(p.relative_to(BASE)) for p in paths if p.is_file()} == set(manifest['files']) | {'manifest.json'}, 'B4_EXACT_CLOSURE')
    data = {p: (BASE / p).read_bytes() for p in manifest['files']}
    need(all(digest(raw) == manifest['files'][p] for p, raw in data.items()), 'B4_ALL_FILE_PINS')
    transport = data['src/transport.py'].decode(); need(transport.count(OLD) == 1, 'ONE_ITERATOR_FIX')
    data['src/transport.py'] = transport.replace(OLD, NEW).encode()
    need(data['src/transport.py'] == Path(__file__).with_name('transport.py').read_bytes(), 'REVIEWED_SOURCE_MATCH')
    arm = data['guards/glm_arm.sh'].decode(); old = 'G=' + shlex.quote(str(BASE / 'guards'))
    need(arm.count(old) == 1, 'ONE_PRIVATE_GUARD_PATH')
    data['guards/glm_arm.sh'] = arm.replace(old, 'G=' + shlex.quote(str(OUT / 'guards'))).encode()
    derivative = deepcopy(manifest)
    derivative['files'] = {p: digest(raw) for p, raw in data.items()}
    derivative['transport_derivative'] = {'base_bundle': str(BASE), 'base_manifest_sha256': BASE_SHA,
        'preparer_sha256': digest(Path(__file__).read_bytes()),
        'source_delta': 'next(sorted(...)) -> next(iter(sorted(...)))',
        'changed_files': ['guards/glm_arm.sh', 'src/transport.py'],
        'package_runtime_numeric_policy_dataset_phases_RIDs_and_bounds_unchanged': True,
        'prior_root_review_scope': 'Historical package/source binding; root separately reviews this transport-only derivative',
        'root_invocation_required_for_freeze': True, 'live_actions': False}
    result = {'status': 'SOURCE_DERIVATIVE_READY' if not freeze else 'ROOT_FROZEN_DERIVATIVE_NOT_EXECUTED',
        'out': str(OUT), 'base_manifest_sha256': BASE_SHA, 'manifest_sha256': digest(encoded(derivative)),
        'transport_sha256': derivative['files']['src/transport.py'], 'plan_sha256': derivative['plan_sha256'],
        'listed_files': 53, 'changed_files': ['guards/glm_arm.sh', 'src/transport.py'], 'live_actions': False}
    if freeze:
        need(not OUT.exists() and not any(p.is_symlink() for p in (OUT, *OUT.parents)), 'FRESH_B5_NAMESPACE')
        OUT.mkdir(mode=0o700)
        for name, raw in data.items():
            p = OUT / name; p.parent.mkdir(parents=True, exist_ok=True)
            with p.open('xb') as stream: stream.write(raw)
        with (OUT / 'manifest.json').open('xb') as stream: stream.write(encoded(derivative))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--freeze', action='store_true')
    args = p.parse_args(); print(json.dumps(prepare(args.freeze), sort_keys=True, indent=2))
