#!/usr/bin/env python3
"""Exact local B5 -> B6 journal-reader derivative; root --freeze writes fresh files."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shlex

G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
BASE = G / 'codex/serial-prefix-control-arm-v5'
BASE_SHA = 'b0ce72ef1ef724a83a14139b002edb429d9d837ab9c6eb07eadb37e26a6a5044'
OUT = G / 'codex/serial-prefix-control-arm-v6'
OLD_ARGS = "['journalctl','-u','glm53-serve.service'"
NEW_ARGS = "['journalctl','--all','-u','glm53-serve.service'"
OLD_FILTER = "  if 'GLM53_PREFILL_GEOMETRY ' not in message:continue"
NEW_FILTER = "  if not isinstance(message,str):continue\n" + OLD_FILTER
OLD_ARCHIVE_IMPORT = "'''import hashlib,importlib.util,json,os,subprocess\n"
NEW_ARCHIVE_IMPORT = "'''import hashlib,importlib.util,json,os,subprocess,sys\nsys.dont_write_bytecode=True\n"
OLD_TRANSFER_IMPORT = "'''import hashlib,importlib.util,json\n"
NEW_TRANSFER_IMPORT = "'''import hashlib,importlib.util,json,sys\nsys.dont_write_bytecode=True\n"


def need(value, code):
    if not value: raise ValueError(code)


def digest(raw): return hashlib.sha256(raw).hexdigest()
def encoded(value): return (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()


def prepare(freeze=False):
    raw = (BASE / 'manifest.json').read_bytes(); need(digest(raw) == BASE_SHA, 'B5_MANIFEST_PIN')
    manifest = json.loads(raw); paths = list(BASE.rglob('*'))
    need(len(manifest['files']) == 53 and not BASE.is_symlink()
        and all((BASE / p).is_file() and not (BASE / p).is_symlink()
                for p in manifest['files']), 'B5_MANIFEST_LISTED_SOURCE_FILES')
    extras = sorted(str(p.relative_to(BASE)) for p in paths if p.is_file()
                    and str(p.relative_to(BASE)) not in set(manifest['files']) | {'manifest.json'})
    data = {p: (BASE / p).read_bytes() for p in manifest['files']}
    need(all(digest(raw) == manifest['files'][p] for p, raw in data.items()), 'B5_ALL_FILE_PINS')
    transport = data['src/transport.py'].decode()
    need(transport.count(OLD_ARGS) == transport.count(OLD_FILTER) == 1, 'EXACT_TWO_JOURNAL_READER_EDITS')
    need(transport.count(OLD_ARCHIVE_IMPORT) == transport.count(OLD_TRANSFER_IMPORT) == 1,
         'EXACT_TWO_GENERATED_QUERY_BYTECODE_EDITS')
    data['src/transport.py'] = (transport.replace(OLD_ARGS, NEW_ARGS).replace(OLD_FILTER, NEW_FILTER)
        .replace(OLD_ARCHIVE_IMPORT, NEW_ARCHIVE_IMPORT).replace(OLD_TRANSFER_IMPORT, NEW_TRANSFER_IMPORT)).encode()
    need(data['src/transport.py'] == Path(__file__).with_name('transport.py').read_bytes(), 'REVIEWED_SOURCE_MATCH')
    arm = data['guards/glm_arm.sh'].decode(); old = 'G=' + shlex.quote(str(BASE / 'guards'))
    need(arm.count(old) == 1, 'ONE_PRIVATE_GUARD_PATH')
    data['guards/glm_arm.sh'] = arm.replace(old, 'G=' + shlex.quote(str(OUT / 'guards'))).encode()
    derivative = deepcopy(manifest)
    derivative['files'] = {p: digest(raw) for p, raw in data.items()}
    derivative['journal_reader_derivative'] = {'base_bundle': str(BASE), 'base_manifest_sha256': BASE_SHA,
        'preparer_sha256': digest(Path(__file__).read_bytes()),
        'source_delta': ['journalctl --all', 'skip non-string MESSAGE before prefix membership',
                         'disable bytecode before checker imports in archive and transfer queries'],
        'changed_files': ['guards/glm_arm.sh', 'src/transport.py'],
        'base_unlisted_files_informational_not_copied': extras,
        'package_runtime_numeric_policy_dataset_phases_RIDs_and_bounds_unchanged': True,
        'prior_root_review_scope': 'Inherited package/source binding; root separately reviews this journal-reader-only derivative',
        'root_invocation_required_for_freeze': True, 'live_actions': False}
    result = {'status': 'SOURCE_DERIVATIVE_READY' if not freeze else 'ROOT_FROZEN_DERIVATIVE_NOT_EXECUTED',
        'out': str(OUT), 'base_manifest_sha256': BASE_SHA, 'manifest_sha256': digest(encoded(derivative)),
        'transport_sha256': derivative['files']['src/transport.py'], 'plan_sha256': derivative['plan_sha256'],
        'listed_files': 53, 'changed_files': ['guards/glm_arm.sh', 'src/transport.py'],
        'base_unlisted_files_informational_not_copied': extras, 'live_actions': False}
    if freeze:
        need(not OUT.exists() and not any(p.is_symlink() for p in (OUT, *OUT.parents)), 'FRESH_B6_NAMESPACE')
        OUT.mkdir(mode=0o700)
        for name, raw in data.items():
            p = OUT / name; p.parent.mkdir(parents=True, exist_ok=True)
            with p.open('xb') as stream: stream.write(raw)
        with (OUT / 'manifest.json').open('xb') as stream: stream.write(encoded(derivative))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--freeze', action='store_true')
    args = p.parse_args(); print(json.dumps(prepare(args.freeze), sort_keys=True, indent=2))
