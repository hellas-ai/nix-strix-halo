#!/usr/bin/env python3
"""Read-only saved-source B4 handoff audit; no controller/module/live execution."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True
G = Path('/mnt/Home/src/nixos-config/artifacts/glm53-campaign')
OLD = G / 'codex/serial-prefix-control-arm-v3'
CANDIDATE = G / 'codex/serial-prefix-control-candidate-v4'
FINAL = G / 'codex/serial-prefix-control-arm-v4'
ROOT = Path('/mnt/Home/src/nix-strix-halo-glm53-roofline')
MANIFEST_SHA = '14409b4f95a1c864363da0081182119012c1f7ee422034e3fd616a9a5483ef70'


def need(value, code):
    if not value: raise ValueError(code)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())


def closure(directory, digest, count):
    need(sha(directory / 'manifest.json') == digest, 'MANIFEST_PIN')
    manifest = read(directory / 'manifest.json')
    paths = list(directory.rglob('*'))
    need(not any(p.is_symlink() for p in (directory, *directory.parents, *paths)), 'NO_LINKS')
    need(len(manifest['files']) == count and {str(p.relative_to(directory)) for p in paths if p.is_file()}
        == set(manifest['files']) | {'manifest.json'}, 'EXACT_CLOSURE')
    need(all(sha(directory / name) == pin for name, pin in manifest['files'].items()), 'EVERY_FILE_PIN')
    return manifest


def audit():
    old = closure(OLD, '1d61ecc25d69ee5c81f2c329c0e8f87c944a54da7d0ec35d8bad3e6a06be7549', 42)
    candidate = closure(CANDIDATE, 'ae6ed4946e9eb3a5f8bc94328707337a51e9ff342eb42db1dbb82ecd1bc0a650', 49)
    final = closure(FINAL, MANIFEST_SHA, 53)
    need(final['status'] == 'ROOT_REVIEWED_RUNTIME_SOURCE_BOUND_NOT_EXECUTED'
        and final['live_operations_performed'] is False and final['root_promotion']['live_actions'] is False, 'SOURCE_ONLY_FREEZE')
    changed = sorted(name for name, pin in candidate['files'].items() if final['files'][name] != pin)
    need(changed == ['guards/glm_arm.sh', 'root_review_receipt.json'], 'ONLY_REVIEW_AND_FINAL_GUARD_REWRITE')
    added = sorted(set(final['files']) - set(candidate['files']))
    need(added == ['historical/b3-root_review_receipt.json', 'historical/unsealed-v4-manifest.json',
        'proofs/candidate_preparation.json', 'src/freeze-reviewed-v4.py'], 'ONLY_EXPECTED_ADDITIONS')
    need((FINAL / 'guards/glm_arm.sh').read_bytes() == (CANDIDATE / 'guards/glm_arm.sh').read_bytes().replace(
        ('G=' + shlex.quote(str(CANDIDATE / 'guards'))).encode(), ('G=' + shlex.quote(str(FINAL / 'guards'))).encode()), 'EXACT_PRIVATE_G_REWRITE')
    need(sha(FINAL / 'historical/b3-root_review_receipt.json') == old['files']['root_review_receipt.json']
        and sha(FINAL / 'historical/b3-manifest.json') == sha(OLD / 'manifest.json')
        and sha(FINAL / 'historical/unsealed-v4-manifest.json') == sha(CANDIDATE / 'manifest.json'), 'HISTORICAL_PROOFS_PRESERVED')
    need(sha(FINAL / 'proofs/candidate_preparation.json') == 'acf3f826787450bca95c2d9ccc2d55431f0b4bcae0c9757ccaf1d11add4edb70', 'PREPARATION_PROOF')
    freeze = ROOT / 'lib/bench/glm53-serial-prefix-control/freeze-reviewed-v4.py'
    need(sha(freeze) == final['files']['src/freeze-reviewed-v4.py']
        == final['root_promotion']['freeze_source_sha256'], 'EXACT_ROOT_FREEZE_SOURCE')
    tree = ast.parse(freeze.read_text()); imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import): imports.update(x.name for x in node.names)
        if isinstance(node, ast.ImportFrom): imports.add(node.module)
    need(imports == {'argparse', 'copy', 'hashlib', 'json', 'pathlib', 'shlex'}, 'FREEZE_STANDARD_LIBRARY_SOURCE_ONLY')
    plan = read(FINAL / 'plan.json'); old_plan = read(OLD / 'plan.json')
    need(sha(FINAL / 'plan.json') == final['plan_sha256'] == '839714402ef0db59c9118144591594855575047b3dd37edefa8ede187f818abe', 'FINAL_PLAN_PIN')
    normalized = deepcopy(plan); normalized['runtime'] = old_plan['runtime']
    need(normalized == old_plan and final['bounds'] == old['bounds'], 'EXACT_NUMERIC_DATASET_PHASES_RIDS_AND_BOUNDS')
    env = read(FINAL / 'expected-env.json'); old_env = read(OLD / 'expected-env.json')
    normalized = deepcopy(env)
    for key in ('GLM_RUNTIME', 'GLM_SERVE_BIN'): normalized['plain'][key] = old_env['plain'][key]
    need(normalized == old_env, 'ONLY_RUNTIME_SERVE_ENV_DIFF')
    binding = final['binding']; cpu = read(FINAL / 'installed_cpu_receipt.json')
    expected_binding = deepcopy(candidate['binding'])
    expected_binding.update(status='ROOT_REVIEWED_RUNTIME_SOURCE_BINDING', revision=binding['revision'],
        root_review_receipt={'path': str(FINAL / 'root_review_receipt.json'), 'sha256': sha(FINAL / 'root_review_receipt.json')})
    for key in ('installed_cpu_receipt', 'source_binary_correspondence'):
        expected_binding[key]['path'] = str(FINAL / (key + '.json'))
    need(binding == expected_binding, 'ONLY_ROOT_REVIEW_AND_FINAL_RECEIPT_BINDING_DIFF')
    expected = dict(old['binding']['runtime_source_inventory']); expected.update(cpu['proposed_pins'])
    need(binding['runtime_source_inventory'] == expected and len(expected) == 21, 'EXACT_21_RUNTIME_SOURCE_PINS')
    source = Path(binding['runtime']) / 'lib/python3.13/site-packages/sglang'
    need(all(sha(source / name) == pin for name, pin in expected.items()), 'ACTUAL_INSTALLED_SOURCE_PINS')
    need('ENABLED = os.environ.get("SGLANG_GLM53_PREFILL_GEOMETRY_TRACE", "0") == "1"' in
        (source / 'srt/managers/glm53_prefill_geometry_trace.py').read_text(), 'OBSERVER_PACKAGE_DEFAULT_OFF')
    need(cpu['status'] == 'PASS_CPU_SOURCE_ENTRYPOINTS_NATIVE_UNTESTED' and cpu['source_mode'] == 'installed_candidate_reverse_patch'
        and cpu['installed_binding']['actual_candidate_method_bodies_executed'] is True, 'CPU_ACTUAL_METHOD_SCOPE')
    need(sha(Path(binding['runtime']) / 'bin/sglang-python') == binding['runtime_wrapper_sha256']
        and sha(Path(binding['serve']) / 'bin/glm53-serve') == binding['launcher_sha256'], 'ENTRYPOINT_BYTES')
    for row in final['interpreters'].values(): need(sha(row['path']) == row['sha256'], 'INTERPRETER_BYTES')
    need(final['interpreters'] == old['interpreters'], 'UNCHANGED_INTERPRETERS')
    for key in ('installed_cpu_receipt', 'root_review_receipt', 'checker', 'trace_source_receipt', 'source_binary_correspondence'):
        row = binding[key]; need(sha(row['path']) == row['sha256'], 'DEPENDENCY_' + key)
    for name, row in final['reference_sources'].items(): need(sha(row['path']) == row['sha256'], 'REFERENCE_SOURCE_' + name)
    for row in final['launcher_provenance'].values():
        if type(row) is dict: need(sha(row['path']) == row['sha256'], 'LAUNCHER_DEPENDENCY_PIN')
    review = read(FINAL / 'root_review_receipt.json'); proposal = read(FINAL / 'migration-proposal.json')
    need(review['status'] == 'ROOT_PASS_SOURCE_CPU_INCREMENTAL_BINDING_REVIEW'
        and review['serial_runtime_source_binding'] == 'PASS_ROOT_INDEPENDENT_REVIEW'
        and review['reviewed_root_revision'] == binding['revision'] == final['root_promotion']['reviewed_root_revision']
        and review['whole_build_revision_claim'] is False and review['runtime'] == binding['runtime'] and review['serve'] == binding['serve']
        and review['installed_cpu_receipt_sha256'] == binding['installed_cpu_receipt']['sha256']
        and review['checker_sha256'] == binding['checker']['sha256']
        and review['runtime_source_inventory'] == expected and review['proof_dependencies'] == proposal['proofs'], 'NEW_ROOT_REVIEW_PROVENANCE')
    need(all(review[k] is False for k in ('GPU_initialized','GPU_execution','deployed','actual_future_cache_class_observed',
        'trace_completeness_qualified','numerical_control_pass','sampled_law_pass','model_quality_pass')), 'NO_RESULT_QUALIFICATION')
    for row in proposal['proofs'].values(): need(sha(row['path']) == row['sha256'], 'PROOF_DEPENDENCY_PIN')
    correspondence = read(FINAL / 'source_binary_correspondence.json')
    need(correspondence['source_delta'] == {'added': [], 'changed': ['srt/mem_cache/unified_radix_cache.py'], 'deleted': []}
        and correspondence['unchanged_numerical_source']['files'] == 2088
        and correspondence['shared_objects']['all_elf_bytes_identical'] is False
        and correspondence['shared_objects']['all_host_and_available_gfx1151_text_rodata_identical'] is True,
        'INCREMENTAL_NUMERICAL_AND_SCOPED_ELF_BINDING')
    return {'schema': 'glm53-serial-prefix-v4-independent-source-handoff-v1', 'status': 'PASS_SAVED_SOURCE_BINDING_NO_LIVE_RUN',
        'auditor_sha256': sha(__file__), 'manifest_sha256': MANIFEST_SHA, 'plan_sha256': final['plan_sha256'],
        'exact_listed_files': 53, 'unlisted_files': [], 'old_B3_42_inventory_preserved': True,
        'candidate_to_final_changed': changed, 'candidate_to_final_added': added,
        'root_freeze_sha256': sha(freeze), 'root_review_sha256': binding['root_review_receipt']['sha256'],
        'root_review_revision_scope': {'revision': binding['revision'], 'whole_build_revision_claim': False},
        'runtime_source_pins_checked': 21, 'runtime': binding['runtime'], 'serve': binding['serve'],
        'pinned_local_python': final['interpreters']['local_python'],
        'live_entrypoint': {'path': str(FINAL / 'src/transport.py'), 'sha256': final['files']['src/transport.py'],
            'action': 'run', 'arguments': ['--bundle', str(FINAL), '--manifest-sha256', MANIFEST_SHA,
                '--out', str(G / 'runs/codex-serial-prefix-control-v4'), '--lock-fd', '9']},
        'planned_output_currently_absent': not (G / 'runs/codex-serial-prefix-control-v4').exists(),
        'numeric_policy_dataset_phases_RIDs_bounds_and_restoration_unchanged': True,
        'historical_B3_class_observation_and_CPU_actual_method_proofs_bound_separately': True,
        'observer_package_default_OFF': True, 'rebuilt_MSAR_ELF_byte_identity': False,
        'rebuilt_MSAR_host_gfx1151_text_rodata_identity': True,
        'scope': 'Exact saved-source closure/provenance and local installed pins; no new full package audit or runtime execution',
        'controller_or_live_entrypoint_executed': False, 'network_fleet_GPU_or_service_actions': False,
        'approval_prepared': False, 'future_cache_class_observed': False, 'trace_completeness_qualified': False,
        'numerical_control_pass': False, 'C4_qualified': False, 'NEXTN_qualified': False,
        'sampled_law_pass': False, 'model_quality_pass': False, 'fleet_exclusive': False}


if __name__ == '__main__': print(json.dumps(audit(), sort_keys=True, indent=2))
