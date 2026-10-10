#!/usr/bin/env python3
"""Root-reviewed local freeze of the exact 0064 candidate; no live entrypoint."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shlex

G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
C = G / 'codex/serial-prefix-control-candidate-v4'
C_SHA = 'ae6ed4946e9eb3a5f8bc94328707337a51e9ff342eb42db1dbb82ecd1bc0a650'
PREPARATION_SHA = 'acf3f826787450bca95c2d9ccc2d55431f0b4bcae0c9757ccaf1d11add4edb70'
REVISION = '21027f04'

def check(v, code):
    if not v: raise ValueError(code)
def digest(raw): return hashlib.sha256(raw).hexdigest()
def encoded(v): return (json.dumps(v, indent=2, sort_keys=True) + '\n').encode()
def sha(p): return digest(Path(p).read_bytes())

def freeze(out, revision, preparation):
    check(len(revision) == 40 and all(c in '0123456789abcdef' for c in revision)
          and revision.startswith(REVISION), 'REVIEWED_ROOT_REVISION')
    check(sha(preparation) == PREPARATION_SHA, 'CANDIDATE_PREPARATION_PROOF')
    check(out.is_absolute() and out.parent == G / 'codex'
          and out.name == 'serial-prefix-control-arm-v4' and not out.exists()
          and not any(p.is_symlink() for p in (out, *out.parents)), 'FRESH_FINAL_NAMESPACE')
    check(sha(C / 'manifest.json') == C_SHA, 'EXACT_UNSEALED_CANDIDATE')
    check(not any(p.is_symlink() for p in (C, *C.parents, *C.rglob('*'))), 'CANDIDATE_SYMLINK')
    manifest = json.loads((C / 'manifest.json').read_bytes())
    check(manifest['status'] == 'UNSEALED_0064_SERIAL_CANDIDATE_ROOT_REVIEW_REQUIRED'
          and manifest['binding']['root_review_receipt'] is None
          and len(manifest['files']) == 49, 'UNSEALED_REVIEW_SCOPE')
    inventory = {str(p.relative_to(C)) for p in C.rglob('*') if p.is_file()}
    check(inventory == set(manifest['files']) | {'manifest.json'}, 'EXACT_INVENTORY')
    data = {}
    for name, pin in manifest['files'].items():
        p = Path(name)
        check(not p.is_absolute() and '..' not in p.parts, 'RELATIVE_CLOSURE')
        data[name] = (C / name).read_bytes()
        check(digest(data[name]) == pin, 'CANDIDATE_FILE_PIN')
    binding = deepcopy(manifest['binding'])
    check(len(binding['runtime_source_inventory']) == 21, 'SOURCE_PIN_COUNT')
    root = Path(binding['runtime']) / 'lib/python3.13/site-packages/sglang'
    for name, pin in binding['runtime_source_inventory'].items():
        check(sha(root / name) == pin, 'INSTALLED_SOURCE_PIN')
    check(sha(Path(binding['runtime']) / 'bin/sglang-python') == binding['runtime_wrapper_sha256']
          and sha(Path(binding['serve']) / 'bin/glm53-serve') == binding['launcher_sha256'], 'ENTRYPOINT_PINS')
    for row in manifest['interpreters'].values(): check(sha(row['path']) == row['sha256'], 'INTERPRETER_PIN')
    proposal = json.loads(data['migration-proposal.json'])
    check(proposal['original_numeric_policy_dataset_phase_order_RIDs_bounds_and_strict42_restoration_preserved'] is True,
          'NUMERIC_POLICY_PRESERVED')
    for row in proposal['proofs'].values(): check(sha(row['path']) == row['sha256'], 'REVIEW_DEPENDENCY_PIN')
    arm = data['guards/glm_arm.sh'].decode()
    old = 'G=' + shlex.quote(str(C / 'guards'))
    check(arm.count(old) == 1, 'FINAL_PRIVATE_GUARD_PATH')
    data['guards/glm_arm.sh'] = arm.replace(old, 'G=' + shlex.quote(str(out / 'guards'))).encode()
    data['historical/b3-root_review_receipt.json'] = data['root_review_receipt.json']
    data['historical/unsealed-v4-manifest.json'] = (C / 'manifest.json').read_bytes()
    data['proofs/candidate_preparation.json'] = Path(preparation).read_bytes()
    review = {
        'schema': 'glm53-serial-prefix-0064-root-binding-review-v1',
        'status': 'ROOT_PASS_SOURCE_CPU_INCREMENTAL_BINDING_REVIEW',
        'serial_runtime_source_binding': 'PASS_ROOT_INDEPENDENT_REVIEW',
        'reviewed_root_revision': revision, 'whole_build_revision_claim': False,
        'candidate_manifest_sha256': C_SHA, 'candidate_preparation_sha256': PREPARATION_SHA,
        'runtime': binding['runtime'], 'serve': binding['serve'],
        'runtime_wrapper_sha256': binding['runtime_wrapper_sha256'],
        'launcher_sha256': binding['launcher_sha256'],
        'installed_cpu_receipt_sha256': digest(data['installed_cpu_receipt.json']),
        'checker_sha256': digest(data['checker.py']),
        'runtime_source_inventory': binding['runtime_source_inventory'],
        'proof_dependencies': proposal['proofs'],
        'historical_B3_root_review_preserved': True,
        'original_numeric_policy_dataset_phase_order_RIDs_bounds_and_restoration_preserved': True,
        'root_review': 'Primary agent read the complete migration preparer, tests, scope receipt and candidate deltas; earlier actual installed CPU and complete package audits are separately bound.',
        'rebuilt_MSAR_ELF_byte_identity': False,
        'rebuilt_MSAR_host_and_gfx1151_text_rodata_identity': True,
        'GPU_initialized': False, 'GPU_execution': False, 'deployed': False,
        'actual_future_cache_class_observed': False,
        'trace_completeness_qualified': False, 'numerical_control_pass': False,
        'sampled_law_pass': False, 'model_quality_pass': False,
        'limits': ['Source/CPU binding permits the reviewed control experiment; it does not qualify its result.',
                   'The exclusive lease coordinates participating controllers; foreign fleet activity remains possible.']}
    data['root_review_receipt.json'] = encoded(review)
    binding.update(status='ROOT_REVIEWED_RUNTIME_SOURCE_BINDING', revision=revision,
        root_review_receipt={'path': str(out / 'root_review_receipt.json'), 'sha256': digest(data['root_review_receipt.json'])})
    for key in ('installed_cpu_receipt', 'source_binary_correspondence'):
        binding[key]['path'] = str(out / (key + '.json'))
    data['src/freeze-reviewed-v4.py'] = Path(__file__).read_bytes()
    manifest.update(status='ROOT_REVIEWED_RUNTIME_SOURCE_BOUND_NOT_EXECUTED', binding=binding,
        files={n: digest(b) for n, b in data.items()},
        root_promotion={'candidate_manifest_sha256': C_SHA, 'reviewed_root_revision': revision,
                        'freeze_source_sha256': sha(__file__), 'live_actions': False})
    out.mkdir(mode=0o700)
    for name, raw in data.items():
        p = out / name; p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as f: f.write(raw)
    with (out / 'manifest.json').open('xb') as f: f.write(encoded(manifest))
    return {'status': 'ROOT_FROZEN_SOURCE_BOUND_NOT_EXECUTED', 'path': str(out),
            'manifest_sha256': sha(out / 'manifest.json'), 'plan_sha256': manifest['plan_sha256'],
            'root_review_receipt_sha256': digest(data['root_review_receipt.json']),
            'listed_files': len(data), 'live_actions': False}

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--preparation', type=Path, required=True)
    a = p.parse_args(); print(json.dumps(freeze(a.out, a.revision, a.preparation), sort_keys=True))
