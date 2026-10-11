#!/usr/bin/env python3
"""Exact nsr2 store overlay and byte/source correspondence. No runtime imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
SITE = 'lib/python3.13/site-packages'
ADDED = 'sglang/srt/sampling/glm53_forced_decode_reference.py'
CHANGED = ('sglang/srt/layers/sampler.py',
           'sglang/srt/model_executor/model_runner.py',
           'sglang/srt/sampling/sampling_batch_info.py')
RECEIPTS = {'share/nsr2-forced-reference/correspondence.json',
            'share/nsr2-forced-reference/installed-cpu.json'}


def check(value, code):
    if not value:
        raise ValueError(code)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def inventory(root):
    rows = {}
    for item in sorted(root.rglob('*')):
        name = str(item.relative_to(root))
        if item.is_symlink():
            rows[name] = {'kind': 'symlink', 'target': os.readlink(item)}
        elif item.is_file():
            rows[name] = {'kind': 'file', 'sha256': digest(item.read_bytes()),
                          'executable': bool(item.stat().st_mode & 0o111)}
        else:
            check(item.is_dir(), 'UNEXPECTED_SPECIAL_FILE')
    return rows


def stale_bytecode(rows):
    result = set()
    for changed in CHANGED:
        source = Path(SITE) / changed
        prefix = str(source.parent / '__pycache__' / (source.stem + '.'))
        result.update(name for name in rows if name.startswith(prefix) and name.endswith('.pyc'))
    return result


def baseline(root, profile):
    check(str(root) == profile['baseline_runtime'], 'NOT_EXACT_NSR2_STORE_BASE')
    rows = inventory(root)
    check(len(rows) == profile['baseline_files'] and
          digest(canonical(rows)) == profile['baseline_tree_sha256'], 'BASELINE_TREE_CHANGED')
    check(sorted(stale_bytecode(rows)) == profile['stale_hook_bytecode'], 'BASELINE_BYTECODE_CHANGED')
    check(set(profile['wrappers']) == {name for name in rows if name.startswith('bin/')},
          'WRAPPER_CLOSURE_CHANGED')
    for name, pin in profile['wrappers'].items():
        check(rows[name]['kind'] == 'file' and rows[name]['sha256'] == pin['sha256'] and
              (root / name).read_bytes().count(str(root).encode()) == pin['old_root_occurrences'],
              'BASELINE_WRAPPER_CHANGED')
    return rows


def exact_patch(root, patch, reverse=False):
    result = subprocess.run(['patch', '--batch', '--fuzz=0', *(['--reverse'] if reverse else []),
        '-p1', '--input', str(patch)], cwd=root / SITE, capture_output=True, text=True)
    expected = ''.join('patching file ' + name + '\n' for name in
        (ADDED, CHANGED[2], CHANGED[1], CHANGED[0]))
    check(result.returncode == 0 and result.stdout == expected and result.stderr == '',
          'PATCH_NOT_ZERO_FUZZ_ZERO_OFFSET')


def construct(base, candidate, patch, profile):
    """Called by the Nix builder only. The installed store base is never modified."""
    baseline(base, profile)
    check(digest(patch.read_bytes()) == profile['patch_sha256'], 'PATCH_CHANGED')
    check(not candidate.exists(), 'CANDIDATE_EXISTS')
    shutil.copytree(base, candidate, symlinks=True)
    for directory in [candidate, *[p for p in candidate.rglob('*') if p.is_dir() and not p.is_symlink()]]:
        directory.chmod(directory.stat().st_mode | 0o200)
    for name in profile['wrappers']:
        target = candidate / name
        old = (base / name).read_bytes()
        target.chmod(target.stat().st_mode | 0o200)
        target.write_bytes(old.replace(str(base).encode(), str(candidate).encode()))
    for name in CHANGED:
        path = candidate / SITE / name
        path.chmod(path.stat().st_mode | 0o200)
    exact_patch(candidate, patch)
    for name in profile['stale_hook_bytecode']:
        (candidate / name).unlink()
    return correspondence(base, candidate, profile)


def correspondence(base, candidate, profile):
    old = baseline(base, profile)
    new = inventory(candidate)
    removed = set(profile['stale_hook_bytecode'])
    allowed_extra = RECEIPTS & new.keys()
    check(new.keys() - old.keys() == {SITE + '/' + ADDED} | allowed_extra,
          'UNEXPECTED_ADDED_PACKAGE_FILE')
    check(old.keys() - new.keys() == removed, 'UNEXPECTED_DELETED_PACKAGE_FILE')
    changed = {name for name in old.keys() & new.keys() if old[name] != new[name]}
    expected = {SITE + '/' + name for name in CHANGED} | set(profile['wrappers'])
    check(changed == expected, 'UNEXPECTED_PACKAGE_BYTE_CHANGE')
    for name, pin in profile['patched_sources'].items():
        check(new[SITE + '/sglang/' + name]['sha256'] == pin, 'PATCHED_SOURCE_CHANGED')
    for name in profile['wrappers']:
        raw = (base / name).read_bytes()
        check((candidate / name).read_bytes() == raw.replace(str(base).encode(), str(candidate).encode()),
              'WRAPPER_NOT_EXACT_SELF_PATH_REBASE')
        check(str(base).encode() not in (candidate / name).read_bytes(), 'OLD_MODULE_WRAPPER_REDIRECTION')
    python = [name for name in old if name.endswith('.py')]
    kernels = [name for name in old if '/kernels/' in name and not name.endswith('.pyc')]
    libraries = [name for name in old if name.endswith('.so')]
    check(all(old[name] == new[name] for name in python if name not in expected),
          'OTHER_MODEL_KERNEL_PYTHON_CHANGED')
    check(all(old[name] == new[name] for name in kernels + libraries), 'KERNEL_OR_ELF_CHANGED')
    return {'schema': 'GLM53_NSR2_FORCED_REFERENCE_PACKAGE_CORRESPONDENCE_V1',
        'status': 'PASS_EXACT_STORE_OVERLAY_SOURCE_AND_BYTE_CLOSURE',
        'baseline_runtime': str(base), 'candidate_runtime': str(candidate),
        'baseline_tree_sha256': profile['baseline_tree_sha256'],
        'candidate_tree_sha256': digest(canonical(new)),
        'baseline_files': len(old), 'candidate_files': len(new),
        'changed_python_files': sorted(SITE + '/' + name for name in CHANGED),
        'added_python_files': [SITE + '/' + ADDED],
        'other_python_files_byte_identical': len(python) - len(CHANGED),
        'kernel_source_files_byte_identical': len(kernels),
        'library_bytes_identical': {name: old[name]['sha256'] for name in libraries},
        'wrapper_rebase_only': {name: {'old_sha256': old[name]['sha256'],
            'new_sha256': new[name]['sha256'], **profile['wrappers'][name]} for name in profile['wrappers']},
        'removed_stale_hook_bytecode': sorted(removed),
        'unchanged_other_bytecode_retains_historical_co_filename': True,
        'additional_receipts': sorted(allowed_extra),
        'loaded_runtime_model_numerical_equivalence_assessed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('baseline', 'construct', 'installed'))
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--patch', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_bytes())
    if args.mode == 'baseline':
        rows = baseline(args.baseline, profile)
        result = {'status': 'PASS_BASELINE_BYTE_INVENTORY', 'files': len(rows),
                  'sha256': digest(canonical(rows))}
    else:
        check(args.candidate is not None, 'CANDIDATE_REQUIRED')
        result = construct(args.baseline, args.candidate, args.patch, profile) if args.mode == 'construct' \
            else correspondence(args.baseline, args.candidate, profile)
    data = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n'
    if args.out:
        with args.out.open('x') as stream:
            stream.write(data)
    else:
        print(data, end='')


if __name__ == '__main__':
    main()
